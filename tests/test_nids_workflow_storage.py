import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import workflow.nids_workflow as nids_workflow


class DatabaseConnectionTests(unittest.TestCase):
    def test_connection_commits_and_closes(self):
        with tempfile.TemporaryDirectory() as directory:
            database_path = Path(directory) / "test.db"
            with patch.object(nids_workflow, "DB_PATH", database_path):
                with nids_workflow._db_connection() as connection:
                    connection.execute("CREATE TABLE samples (value TEXT)")
                    connection.execute("INSERT INTO samples VALUES (?)", ("stored",))

                with self.assertRaises(sqlite3.ProgrammingError):
                    connection.execute("SELECT 1")

                check_connection = sqlite3.connect(database_path)
                try:
                    stored = check_connection.execute(
                        "SELECT value FROM samples"
                    ).fetchone()
                finally:
                    check_connection.close()

            self.assertEqual(stored, ("stored",))


if __name__ == "__main__":
    unittest.main()
