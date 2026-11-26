# Agentic NIDS

The project combines a Vite dashboard, a FastAPI backend, and the HALCCon intrusion
detector. Incident decisions are human-gated and response actions run in simulation
mode; the application does not change a live network.

A detailed system walkthrough is available in the
[implementation manual](NIDS_Project_Implementation_Manual.pdf).

## Run locally (Windows PowerShell)

### Prerequisites

- Python (the HALCCon Conda environment uses Python 3.10) and Node.js/npm.
- The HALCCon checkout, trained checkpoint, and preprocessing artifacts described
  under [HALCCon model files](#halccon-model-files). Large datasets and model files
  are not included in this repository.

### 1. Install the backend dependencies

Run from the root of this repository:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Start the API

In the first terminal, from the repository root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Check that the API responds at `http://127.0.0.1:8000/api/v1/health`; interactive
API documentation is at `http://127.0.0.1:8000/docs`. The health response reports
whether credentials are configured; it does not verify that Gemini can answer a
request.

### 3. Start the frontend

In a second terminal:

```powershell
Set-Location .\frontend\Multi_Agent_IDS
npm.cmd ci
npm.cmd run dev -- --host 127.0.0.1
```

Open the Vite URL, normally `http://127.0.0.1:5173/`. Keep both terminals running.
The frontend calls the API at `http://localhost:8000`; start the API first if the
dashboard reports fetch or CORS errors.

Without Supabase credentials the API uses local SQLite for incident decisions and
audit history. Gemini and Supabase are optional for the dashboard; configure them
only when you want LLM chat and project-specific RAG.

## HALCCon model files

The root `.gitignore` excludes the separate `halccon-ids-reproducibility` checkout,
large datasets, processed tensors, and model checkpoints. By default, the detector
expects that checkout at the project root and these files:

- `results/halccon/best.ckpt`
- `02_data/processed/litnet_1pct/catboost_label__clean/feature_list.csv`
- `feature_scaler.csv`, `feature_encoder.joblib`, and `preprocess_metadata.json`
  in that same processed-artifact directory
- Either `label_mapping.csv` or `label_encoder.joblib` in that directory

If your files are elsewhere, set `HALCCON_PROJECT_DIR`,
`NIDS_MODEL_ARTIFACTS`, and `NIDS_MODEL_CHECKPOINT` in the backend `.env` to their
locations. The API can start without these assets, but CSV scans will fail until the
checkpoint and preprocessing files are available. Keep datasets, checkpoints, and
all `.env` files out of commits.

## Enable Supabase and Gemini RAG

1. Use the Supabase project you created and connected to this GitHub repository.
2. In the Supabase SQL Editor, run
   [`supabase/migrations/20261126013230_nids_schema.sql`](supabase/migrations/20261126013230_nids_schema.sql).
   It creates the scan, alert, audit, and pgvector knowledge tables and a private
   `nids-raw-csv` bucket. Browser roles receive no table or bucket access.
3. Copy `.env.example` to `.env` in the repository root and replace every placeholder.
   Set `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY` (or `SUPABASE_SECRET_KEY`) and
   `GOOGLE_API_KEY`. Keep these backend credentials out of the frontend and never
   paste them into chat.
4. Install dependencies, import the existing local incident and audit history,
   then start the API:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe import_legacy_history.py --dry-run
   .\.venv\Scripts\python.exe import_legacy_history.py
   .\.venv\Scripts\python.exe -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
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
file; the dashboard shows a warning for that scan. Other upload or database errors
still fail the request.

The console refreshes dashboard, alert, workflow, and approval data from the API.
Agent AI chat sessions are stored in the current browser; incident decisions and
replans are persisted, but response actions do not change a live network.

## View ADK agent runs

Install the requirements above and set `GOOGLE_API_KEY` in `agents/.env` (copy
`agents/.env.example` if needed). Keep the FastAPI backend on port 8000, then run
this command from the repository root in another terminal:

```powershell
.\.venv\Scripts\adk.exe web --no-reload --host 127.0.0.1 --port 8001 agents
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
calls its `retrieve_nids_context` tool only for project-specific questions about saved
scans, incidents, playbooks, or risk scoring. That tool uses SQL for incident summaries
and matching alerts, plus pgvector for relevant knowledge. The full uploaded CSV is never
sent to the model; only the question and any retrieved, relevant context are passed to it.
Generated text streams through `POST /api/v1/assistant/stream`; evidence is kept in the
Context panel rather than repeated as document chips in chat, and Markdown answers are
formatted for readability. The existing `POST /api/v1/assistant/query` endpoint remains
available for non-streaming callers. Set `GOOGLE_ADK_MODEL` to select the assistant model,
falling back to `GEMINI_MODEL`. General chat can work without Supabase; project-specific
retrieval requires Supabase and Google API credentials.

The scan worker still runs in the API process. Supabase preserves job and incident
records, but it does not restart a scan if the API process is terminated mid-job.

## Validate changes

Run the backend tests from the project root and build the frontend from its directory:

```powershell
.\.venv\Scripts\python.exe -m pip install pytest
.\.venv\Scripts\python.exe -m pytest -q
Set-Location .\frontend\Multi_Agent_IDS
npm.cmd run build
```
