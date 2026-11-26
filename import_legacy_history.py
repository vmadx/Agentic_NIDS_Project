import argparse
from pathlib import Path

from dotenv import load_dotenv

from nids_supabase import SupabaseStore, get_supabase_store
from workflow.nids_workflow import DB_PATH


PROJECT_ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import local incident and audit history to Supabase."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate local history without connecting to or writing to Supabase.",
    )
    args = parser.parse_args()
    load_dotenv(PROJECT_ROOT / ".env")
    store = SupabaseStore(client=None) if args.dry_run else get_supabase_store()
    if store is None:
        raise RuntimeError("Configure Supabase credentials in the repository-root .env first.")

    if not args.dry_run:
        store.validate_schema()
    imported = store.import_legacy_history(DB_PATH, dry_run=args.dry_run)
    action = "Validated" if args.dry_run else "Imported"
    rerun_note = "" if args.dry_run else " The import is safe to rerun."
    print(
        f"{action} "
        f"{imported['incidents']} incidents and "
        f"{imported['audit_events']} audit events.{rerun_note}"
    )


if __name__ == "__main__":
    main()
