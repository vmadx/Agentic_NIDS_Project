create extension if not exists vector with schema extensions;

create table if not exists public.nids_scans (
    job_id text primary key,
    filename text not null,
    status text not null,
    stage text not null,
    message text not null,
    progress integer not null default 0 check (progress between 0 and 100),
    rows_scanned bigint not null default 0,
    total_rows bigint not null default 0,
    agent_processed integer not null default 0,
    agent_total integer not null default 0,
    metrics jsonb,
    error text,
    raw_object_path text,
    raw_expires_at timestamptz,
    raw_deleted_at timestamptz,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

create table if not exists public.nids_alerts (
    alert_id text primary key,
    scan_job_id text references public.nids_scans(job_id) on delete set null,
    incident_id text not null,
    "timestamp" text,
    src_ip text not null,
    dst_ip text not null,
    detection_label text not null,
    confidence double precision not null,
    priority text not null check (priority in ('P1', 'P2', 'P3')),
    risk_score double precision not null,
    flow_count bigint not null default 1,
    status text not null,
    outcome text not null,
    incident_data jsonb not null,
    search_document tsvector generated always as (
        setweight(to_tsvector('simple', coalesce(detection_label, '')), 'A')
        || setweight(
            to_tsvector(
                'simple',
                coalesce(incident_id, '') || ' ' || coalesce(src_ip, '') || ' '
                || coalesce(dst_ip, '') || ' ' || coalesce(alert_id, '') || ' '
                || coalesce(priority, '')
            ),
            'B'
        )
    ) stored,
    updated_at timestamptz not null default now()
);

create table if not exists public.nids_audit_log (
    id bigint generated always as identity primary key,
    legacy_source_id text unique,
    incident_id text,
    scan_job_id text references public.nids_scans(job_id) on delete set null,
    action text not null,
    details jsonb not null default '{}'::jsonb,
    created_at timestamptz not null default now()
);

create table if not exists public.nids_knowledge (
    id text primary key,
    source text not null,
    content text not null,
    embedding extensions.vector(768) not null,
    metadata jsonb not null default '{}'::jsonb,
    updated_at timestamptz not null default now()
);

create index if not exists nids_alerts_scan_job_idx
    on public.nids_alerts (scan_job_id);
create index if not exists nids_alerts_incident_idx
    on public.nids_alerts (incident_id);
create index if not exists nids_alerts_priority_updated_idx
    on public.nids_alerts (priority, updated_at desc);
create index if not exists nids_scans_raw_expiry_idx
    on public.nids_scans (raw_expires_at)
    where raw_object_path is not null;
create index if not exists nids_alerts_search_idx
    on public.nids_alerts using gin (search_document);
create index if not exists nids_knowledge_embedding_idx
    on public.nids_knowledge using hnsw (embedding extensions.vector_cosine_ops);

grant usage on schema extensions to service_role;
alter table public.nids_scans enable row level security;
alter table public.nids_alerts enable row level security;
alter table public.nids_audit_log enable row level security;
alter table public.nids_knowledge enable row level security;

revoke all on public.nids_scans, public.nids_alerts,
    public.nids_audit_log, public.nids_knowledge from anon, authenticated;
grant all on public.nids_scans, public.nids_alerts,
    public.nids_audit_log, public.nids_knowledge to service_role;
grant usage, select on sequence public.nids_audit_log_id_seq to service_role;

insert into storage.buckets (
    id,
    name,
    public,
    file_size_limit,
    allowed_mime_types
)
values (
    'nids-raw-csv',
    'nids-raw-csv',
    false,
    '52428800',
    array['text/csv', 'application/vnd.ms-excel', 'application/csv']::text[]
)
on conflict (id) do update set
    public = false,
    file_size_limit = excluded.file_size_limit,
    allowed_mime_types = excluded.allowed_mime_types;

create or replace function public.match_nids_knowledge(
    query_embedding extensions.vector(768),
    match_threshold real default 0.25,
    match_count integer default 5
)
returns table (
    id text,
    source text,
    content text,
    metadata jsonb,
    similarity real
)
language sql
stable
set search_path = public, extensions
as $$
    select
        knowledge.id,
        knowledge.source,
        knowledge.content,
        knowledge.metadata,
        (1 - (knowledge.embedding <=> query_embedding))::real as similarity
    from public.nids_knowledge as knowledge
    where 1 - (knowledge.embedding <=> query_embedding) > match_threshold
    order by knowledge.embedding <=> query_embedding
    limit greatest(1, least(coalesce(match_count, 5), 20));
$$;

create or replace function public.query_nids_alerts(
    p_priority text default null,
    p_label text default null,
    p_search text default null,
    p_limit integer default 12
)
returns table (
    alert_id text,
    scan_job_id text,
    incident_id text,
    "timestamp" text,
    src_ip text,
    dst_ip text,
    detection_label text,
    confidence double precision,
    priority text,
    risk_score double precision,
    flow_count bigint,
    status text,
    outcome text,
    incident_data jsonb
)
language sql
stable
set search_path = public
as $$
    select
        alerts.alert_id,
        alerts.scan_job_id,
        alerts.incident_id,
        alerts."timestamp",
        alerts.src_ip,
        alerts.dst_ip,
        alerts.detection_label,
        alerts.confidence,
        alerts.priority,
        alerts.risk_score,
        alerts.flow_count,
        alerts.status,
        alerts.outcome,
        alerts.incident_data
    from public.nids_alerts as alerts
    where (p_priority is null or alerts.priority = p_priority)
      and (p_label is null or alerts.detection_label ilike '%' || p_label || '%')
      and (
          p_search is null
          or p_search = ''
          or alerts.search_document @@ websearch_to_tsquery('simple', p_search)
          or alerts.incident_id ilike '%' || p_search || '%'
          or alerts.alert_id ilike '%' || p_search || '%'
          or alerts.src_ip ilike '%' || p_search || '%'
          or alerts.dst_ip ilike '%' || p_search || '%'
      )
    order by alerts.updated_at desc, alerts.risk_score desc
    limit greatest(1, least(coalesce(p_limit, 12), 50));
$$;

create or replace function public.nids_summary()
returns jsonb
language sql
stable
set search_path = public
as $$
    select jsonb_build_object(
        'alert_groups', count(*),
        'scan_count', (select count(*) from public.nids_scans),
        'open_incidents', count(*) filter (where outcome = 'pending'),
        'priority_counts', jsonb_build_object(
            'P1', count(*) filter (where priority = 'P1'),
            'P2', count(*) filter (where priority = 'P2'),
            'P3', count(*) filter (where priority = 'P3')
        ),
        'detection_counts', coalesce((
            select jsonb_agg(
                jsonb_build_object('label', grouped.detection_label, 'count', grouped.total)
                order by grouped.total desc
            )
            from (
                select detection_label, count(*) as total
                from public.nids_alerts
                group by detection_label
                order by total desc
                limit 10
            ) as grouped
        ), '[]'::jsonb),
        'top_sources', coalesce((
            select jsonb_agg(
                jsonb_build_object('src_ip', grouped.src_ip, 'count', grouped.total)
                order by grouped.total desc
            )
            from (
                select src_ip, count(*) as total
                from public.nids_alerts
                group by src_ip
                order by total desc
                limit 10
            ) as grouped
        ), '[]'::jsonb),
        'recent_scans', coalesce((
            select jsonb_agg(
                jsonb_build_object(
                    'job_id', recent.job_id,
                    'filename', recent.filename,
                    'status', recent.status,
                    'progress', recent.progress,
                    'rows_scanned', recent.rows_scanned,
                    'total_rows', recent.total_rows,
                    'agent_processed', recent.agent_processed,
                    'agent_total', recent.agent_total,
                    'metrics', recent.metrics,
                    'updated_at', recent.updated_at
                )
                order by recent.created_at desc
            )
            from (
                select job_id, filename, status, progress, rows_scanned,
                    total_rows, agent_processed, agent_total, metrics,
                    created_at, updated_at
                from public.nids_scans
                order by created_at desc
                limit 5
            ) as recent
        ), '[]'::jsonb)
    )
    from public.nids_alerts;
$$;

revoke all on function public.match_nids_knowledge(
    extensions.vector, real, integer
) from public, anon, authenticated;
revoke all on function public.query_nids_alerts(
    text, text, text, integer
) from public, anon, authenticated;
revoke all on function public.nids_summary() from public, anon, authenticated;
grant execute on function public.match_nids_knowledge(
    extensions.vector, real, integer
) to service_role;
grant execute on function public.query_nids_alerts(
    text, text, text, integer
) to service_role;
grant execute on function public.nids_summary() to service_role;
