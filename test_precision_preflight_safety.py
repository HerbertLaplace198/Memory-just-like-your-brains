"""Publication-boundary regressions found by independent preflight review."""
from __future__ import annotations

import contextlib
import fcntl
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import precision_migration as migration
from neural_memory import HashEncoder, read_record, write_record
from precision_memory import PrecisionMemory


class MigrationPublicationSafetyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "memory"
        self.root.mkdir()
        sqlite3.connect(self.root / "memory.sqlite3").close()
        self.path = self.root / "vault/memories/f1.md"
        write_record(self.root / "vault/evidence/e1.md", {"id": "e1"}, "Source statement.")
        write_record(self.path, {"format": "neural-memory-record/v2", "id": "f1",
                     "status": "confirmed", "domain": "test", "created_at": "2026-07-20T11:12:13Z",
                     "evidence_path": "vault/evidence/e1.md", "concepts": []}, "Original statement.")
        self.memory = PrecisionMemory(self.root, HashEncoder(32))

    def tearDown(self):
        self.memory.close()
        self.temp.cleanup()

    def mutate_source(self):
        metadata, body = read_record(self.path)
        write_record(self.path, {**metadata, "status": "archived"}, body + "\nChanged during migration.")

    def test_entire_manifest_build_holds_the_shared_legacy_writer_lock(self):
        original = migration.make_manifest
        checked = []

        def inspect_lock(*args, **kwargs):
            with (self.root / ".write.lock").open("a+") as independent:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(independent, fcntl.LOCK_EX | fcntl.LOCK_NB)
            checked.append(True)
            return original(*args, **kwargs)

        with patch.object(migration, "make_manifest", inspect_lock):
            result = migration.import_snapshot(self.root, self.memory)
        self.assertEqual(checked, [True])
        self.assertTrue(result["canonical_unchanged"])

    def test_noncooperating_edit_between_read_and_hash_refuses_manifest(self):
        original = migration.read_record
        edited = []

        def read_then_change(path):
            result = original(path)
            if Path(path).resolve() == self.path.resolve() and not edited:
                self.mutate_source()
                edited.append(True)
            return result

        with patch.object(migration, "read_record", read_then_change):
            with self.assertRaisesRegex(ValueError, "changed while constructing"):
                migration.import_snapshot(self.root, self.memory)
        self.assertEqual(edited, [True])
        self.assertFalse((self.memory.backend / "policy.md").exists())
        self.assertFalse((self.memory.backend / "migration.md").exists())
        self.assertEqual(list(self.memory.events.glob("*.md")), [])

    def test_edit_after_manifest_before_append_does_not_publish_stale_status(self):
        original = self.memory.append

        def change_then_append(*args, **kwargs):
            self.mutate_source()
            return original(*args, **kwargs)

        with patch.object(self.memory, "append", change_then_append):
            with self.assertRaisesRegex(ValueError, "imported canonical source changed"):
                migration.import_snapshot(self.root, self.memory)
        self.assertEqual(list(self.memory.events.glob("*.md")), [])
        with contextlib.closing(sqlite3.connect(self.memory.db_path)) as db:
            self.assertFalse(db.execute("SELECT 1 FROM sqlite_master WHERE name='p_entities'").fetchone())

    def test_root_mismatch_cannot_publish_into_another_library(self):
        other = PrecisionMemory(Path(self.temp.name) / "other", HashEncoder(32))
        with self.assertRaisesRegex(ValueError, "root must be identical"):
            migration.import_snapshot(self.root, other)
        self.assertFalse(other.backend.exists())


if __name__ == "__main__":
    unittest.main()
