from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from neural_memory import HashEncoder, NeuralMemory, write_record
from precision_memory import PrecisionMemory
from precision_migration import canonical_hashes, import_snapshot, make_manifest, snapshot


class MigrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "memory"
        self.root.mkdir()
        sqlite3.connect(self.root / "memory.sqlite3").close()
        (self.root / "vault" / "memories").mkdir(parents=True)
        (self.root / "vault" / "evidence").mkdir(parents=True)
        for status in ("confirmed", "proposed", "archived"):
            write_record(self.root / f"vault/evidence/e-{status}.md", {"id": "e-" + status}, "original supporting evidence")
            write_record(self.root / f"vault/memories/f-{status}.md", {
                "format": "neural-memory-record/v2", "id": "f-" + status,
                "status": status, "domain": "test", "created_at": "2026-07-20T11:12:13Z",
                "evidence_path": f"vault/evidence/e-{status}.md", "concepts": ["test topic"]},
                "Original recorded statement " + status)
        self.memory = PrecisionMemory(self.root, HashEncoder(32))

    def tearDown(self):
        self.temp.cleanup()

    def test_import_preserves_all_bytes_time_and_status_not_adoption(self):
        before = canonical_hashes(self.root)
        result = import_snapshot(self.root, self.memory)
        self.assertTrue(result["canonical_unchanged"])
        self.assertEqual(before, canonical_hashes(self.root))
        for status, state in (("confirmed", "V"), ("proposed", "U"), ("archived", "U")):
            entity = self.memory.review_packet("f-" + status)["target"]
            self.assertEqual((entity["state"], entity["legacy_status"]), (state, status))
            self.assertEqual(entity["recorded_at"], "2026-07-20T11:12:13.000000+00:00")
            self.assertIsNone(entity["last_confirmed_used_at"])
        result = self.memory.retrieve("Original recorded statement confirmed", exact_identifier="f-confirmed")
        self.assertIsNone(result["known"])
        self.assertIn("relevant_fact_time_unknown", result["limitations"])
        self.assertNotIn("f-archived", [i["id"] for i in self.memory.inbox()["items"]])
        pending = {i["id"]: i["reason"] for i in self.memory.inbox()["items"]}
        self.assertEqual(pending["f-confirmed"], "time_unknown")
        health = self.memory.health_report()
        self.assertEqual(health["current_qualified_facts"], 0)
        self.assertEqual(health["imported_sources_verified"], 3)

    def test_import_is_idempotent_and_legacy_engine_is_blocked(self):
        import_snapshot(self.root, self.memory)
        self.assertTrue(import_snapshot(self.root, self.memory)["replayed"])
        with self.assertRaises(RuntimeError):
            NeuralMemory(self.root)

    def test_cutover_marker_blocks_new_legacy_writers_before_policy_publication(self):
        before = canonical_hashes(self.root)
        marker = self.root / ".neural-memory" / "precision" / "cutover-freeze"
        marker.parent.mkdir(parents=True)
        marker.write_text("Owner-authorized V2 cutover in progress")
        with self.assertRaises(RuntimeError):
            NeuralMemory(self.root)
        self.assertEqual(before, canonical_hashes(self.root))
        result = import_snapshot(self.root, self.memory)
        self.assertTrue(result["canonical_unchanged"])

    def test_tampered_canonical_or_manifest_blocks_publication(self):
        import_snapshot(self.root, self.memory)
        path = self.root / "vault/evidence/e-confirmed.md"
        path.write_text(path.read_text() + "tamper")
        with self.assertRaises(ValueError):
            self.memory.rebuild()
        self.assertEqual(self.memory.retrieve("anything")["status"], "index_unavailable")

    def test_import_cannot_be_forged_by_append(self):
        operation = make_manifest(self.root)["records"]["f-confirmed"]["operation"]
        import_snapshot(self.root, self.memory)
        with self.assertRaises(ValueError):
            self.memory.append([{**operation, "id": "forged"}], request_id="forged")

    def test_cache_reuses_unchanged_embeddings(self):
        import_snapshot(self.root, self.memory)
        self.memory.encoder.encode_many = lambda _: self.fail("unchanged content re-embedded")
        self.memory.rebuild()

    def test_unqualified_corpus_never_claims_semantic_absence(self):
        import_snapshot(self.root, self.memory)
        result = self.memory.retrieve("an unrelated paraphrase with no lexical overlap")
        self.assertIsNone(result["known"])
        self.assertIn("unqualified_semantic_coverage", result["limitations"])

    def test_snapshot_integrity_and_recovery(self):
        backup = Path(self.temp.name) / "backup"
        result = snapshot(self.root, backup)
        self.assertEqual(result["database_integrity"], "ok")
        self.assertEqual(canonical_hashes(self.root), canonical_hashes(backup / "memory"))
        restored = backup / "memory"
        import_snapshot(restored, PrecisionMemory(restored, HashEncoder(32)))
        self.assertFalse((self.root / ".neural-memory/precision/policy.md").exists())


if __name__ == "__main__":
    unittest.main()
