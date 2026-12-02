# Agentic NIDS backend

The local dashboard runs on Vite and the API runs on FastAPI. The API can use SQLite
locally or Supabase Postgres and Storage when Supabase environment variables are set.
Model retraining remains disabled.

## Enable Supabase and Gemini RAG

1. Use the Supabase project you created and connected to this GitHub repository.
2. In the Supabase SQL Editor, run
   [`supabase/migrations/20261126013230_nids_schema.sql`](supabase/migrations/20261126013230_nids_schema.sql).
   It creates the scan, alert, audit, and pgvector knowledge tables and a private
   `nids-raw-csv` bucket. Browser roles receive no table or bucket access.
3. Copy `.env.example` to `.env` in the repository root. Set `SUPABASE_URL`,
   `SUPABASE_SERVICE_ROLE_KEY` (or `SUPABASE_SECRET_KEY`) and `GOOGLE_API_KEY`.
   Keep these backend credentials out of the frontend and never paste them into chat.
4. Install dependencies, import the existing local incident and audit history,
   then start the API:

   ```powershell
   python -m pip install -r requirements.txt
   python import_legacy_history.py --dry-run
   python import_legacy_history.py
   python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
   ```

The import is safe to rerun: incidents are upserted by alert ID and audit records
by their SQLite row ID. It copies structured incident and audit history, not raw
CSV files. The dry run validates the local records without connecting to Supabase.
Run the import only after the migration and backend credentials are configured.

The migration is in the standard `supabase/migrations` directory at the repository
root. For Supabase GitHub Branching, set the integration working directory to `.`.
Migrations are applied by the integration only when that workflow is enabled for the
target branch; a local commit alone does not deploy them.

The API persists scan progress, grouped incidents, human decisions, and plan-revision
audit events in Supabase. Uploaded CSVs are
stored in the private bucket and scheduled for deletion after 30 days. Expired files
are removed at API startup and hourly while the API is running; if the API is offline
at expiry, cleanup happens at its next start. The local CSV working copy is still
deleted when scanning ends. CSVs larger than 6 MB use Supabase's resumable TUS upload
protocol in 6 MB chunks. If Supabase rejects the raw CSV with HTTP 413, the API scans
the local working copy and persists scan progress and threat details without the raw
file; the dashboard shows a warning for that scan. Other transient Storage upload
errors also do not block local scanning. Transient Windows socket errors during
Supabase scan and alert writes are retried; persistent database errors still fail
the request.

The console refreshes dashboard, alert, workflow, and approval data from the API.
Agent AI chat sessions are stored in the current browser; incident decisions and
replans are persisted, but response actions do not change a live network.

## View ADK agent runs

Install the requirements above and set `GOOGLE_API_KEY` in `agents/.env` (copy
`agents/.env.example` if needed). Keep the FastAPI backend on port 8000, then run
this command from the repository root in another terminal:

```powershell
adk web --no-reload --host 127.0.0.1 --port 8001 agents
```

Open `http://127.0.0.1:8001` to inspect and run the ADK agent interactively.
ADK Web is a separate, unauthenticated development UI bound to localhost; it does
not subscribe to FastAPI CSV-scan events. Use the dashboard's Workflow page to
inspect persisted backend incident traces.

The Alerts table's **Risk score** is a rule-based 0–100 triage value calculated
from attack-label severity, destination asset criticality, estimated impact,
threat-intelligence match, and model confidence. **Confidence** is the model's
probability for its predicted class. LITNET model labels such as `tcp_syn_f` now
have explicit severity mappings based on the
[LITNET-2020 attack taxonomy](https://www.mdpi.com/2079-9292/9/5/800); unknown
destination assets use a neutral criticality of 0.5. Previously stored alerts
keep their existing risk values until they are rescanned or explicitly recalculated.
The API and database retain the original model class IDs, while the dashboard shows
human-readable names (for example, `udp_f` as UDP Flood and `tcp_syn_f` as TCP SYN
Flood); hovering over the label reveals the original class ID. These are detector
predictions, not ground-truth confirmations. If an uploaded CSV contains recognized
target labels, the scan also reports aggregate classification metrics.

Agent AI first runs a Google ADK `LlmAgent`. It answers general questions directly and
calls its `retrieve_nids_context` tool for project-specific questions about saved scans,
incidents, playbooks, risk scoring, and indexed documents. That tool uses SQL for
incident summaries and matching alerts, plus pgvector for relevant knowledge. When local
knowledge is insufficient or current public information is needed, the assistant can use
Gemini's Google Search grounding and return cited web sources. The full uploaded CSV is
never sent to the model or web search; only the question and relevant retrieved context
are passed to the assistant.
Generated text streams through `POST /api/v1/assistant/stream`; evidence is kept in the
Context panel rather than repeated as document chips in chat, and Markdown answers are
formatted for readability. Web search sources are linked, and Google's required Search
suggestions are displayed in a sandboxed frame. The existing `POST /api/v1/assistant/query`
endpoint remains available for non-streaming callers. Set `GOOGLE_ADK_MODEL` to select
the assistant model, falling back to `GEMINI_MODEL`. General chat and web search can work
without Supabase; local project retrieval requires Supabase and Google API credentials.
Web search requires available Gemini Google Search grounding quota and may incur provider
charges. The backend reports provider quota errors rather than silently answering without
web evidence.

Put PDF knowledge documents under `rag_docs/`, then run:

```powershell
python ingest_rag_docs.py --dry-run
python ingest_rag_docs.py
```

The indexer extracts text by page, chunks it with overlap, embeds each chunk with
`RETRIEVAL_DOCUMENT`, and upserts it to Supabase `nids_knowledge`. Re-run it after adding
or updating PDFs; chunks retain document and page metadata for source attribution.

The scan worker still runs in the API process. Supabase preserves job and incident
records, but it does not restart a scan if the API process is terminated mid-job.
