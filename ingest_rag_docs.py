from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pypdf import PdfReader

from nids_rag import _client_from_environment
from nids_supabase import get_supabase_store


PROJECT_ROOT = Path(__file__).resolve().parent
RAG_DOCS_DIR = PROJECT_ROOT / "rag_docs"
CHUNK_SIZE = 1400
CHUNK_OVERLAP = 200
UPSERT_BATCH_SIZE = 50


def _chunk_text(text: str) -> list[str]:
    text = text.replace("\x00", " ")
    normalized = re.sub(r"\s+", " ", text).strip()
    chunks = []
    start = 0
    while start < len(normalized):
        end = min(start + CHUNK_SIZE, len(normalized))
        if end < len(normalized):
            boundary = normalized.rfind(" ", start, end)
            if boundary > start + CHUNK_SIZE // 2:
                end = boundary
        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(normalized):
            break
        start = max(start + 1, end - CHUNK_OVERLAP)
    return chunks


def _document_id(document: str, page: int, chunk: int) -> str:
    identity = f"{document}\0{page}\0{chunk}".encode("utf-8")
    return "ragdoc-" + hashlib.sha256(identity).hexdigest()[:32]


def _extract_document_records(document_path: Path) -> list[dict[str, Any]]:
    relative_path = document_path.relative_to(RAG_DOCS_DIR).as_posix()
    try:
        reader = PdfReader(str(document_path))
        if reader.is_encrypted:
            raise RuntimeError(f"PDF is encrypted: {relative_path}")
    except Exception as exc:
        if isinstance(exc, RuntimeError):
            raise
        raise RuntimeError(f"Could not read PDF {relative_path}.") from exc

    records = []
    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        for chunk_number, chunk in enumerate(_chunk_text(page_text), start=1):
            records.append({
                "id": _document_id(relative_path, page_number, chunk_number),
                "source": f"{relative_path} (page {page_number})",
                "content": chunk,
                "metadata": {
                    "type": "document",
                    "document": relative_path,
                    "page": page_number,
                    "chunk": chunk_number,
                },
            })
    if not records:
        raise RuntimeError(
            f"No extractable text found in {relative_path}; OCR scanned PDFs first."
        )
    return records


def load_documents() -> list[dict[str, Any]]:
    if not RAG_DOCS_DIR.is_dir():
        raise RuntimeError(f"RAG documents folder not found: {RAG_DOCS_DIR}")
    documents = sorted(RAG_DOCS_DIR.rglob("*.pdf"))
    if not documents:
        raise RuntimeError(f"No PDF documents found in {RAG_DOCS_DIR}")
    records = []
    for document_path in documents:
        records.extend(_extract_document_records(document_path))
    return records


def ingest_documents(records: list[dict[str, Any]]) -> int:
    store = get_supabase_store()
    if store is None:
        raise RuntimeError(
            "Configure SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY "
            "(or SUPABASE_SECRET_KEY) in the repository .env file."
        )
    client = _client_from_environment()
    pending = []
    for record in records:
        pending.append({
            **record,
            "embedding": client.embed(record["content"], "RETRIEVAL_DOCUMENT"),
        })
        if len(pending) >= UPSERT_BATCH_SIZE:
            store.save_knowledge(pending)
            pending = []
    if pending:
        store.save_knowledge(pending)
    return len(records)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract, chunk, embed, and index PDFs from rag_docs/."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Extract and count chunks without embedding or writing to Supabase.",
    )
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")
    records = load_documents()
    if args.dry_run:
        print(f"Found {len(records)} text chunks in {RAG_DOCS_DIR}.")
        return 0
    count = ingest_documents(records)
    document_count = len(list(RAG_DOCS_DIR.rglob("*.pdf")))
    print(f"Embedded and upserted {count} chunks from {document_count} PDFs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
