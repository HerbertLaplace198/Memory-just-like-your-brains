"""Qualification publication is tested only on throwaway local roots."""
from __future__ import annotations

import hashlib
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from neural_memory import HashEncoder, write_record
from precision_memory import PrecisionMemory, digest, scope_version
from precision_migration import canonical_hashes, import_snapshot
from precision_qualification import AUDIT_FORMAT, _legacy_topic_id, build_plan, publish_qualification


class QualificationPublishTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "memory"
        self.root.mkdir()
        sqlite3.connect(self.root / "memory.sqlite3").close()
        texts = {"f-a": "Read the actual template. Preserve useful note content. Previously preview before writing.",
                 "f-b": "The old release was published in July. It was version one.",
                 "f-pending": "An unconfirmed claim."}
        rows = []
        for entity_id, text in texts.items():
            record_path = f"vault/memories/{entity_id}.md"
            evidence_path = f"vault/evidence/e-{entity_id}.md"
            write_record(self.root / evidence_path, {"id": "e-" + entity_id}, text)
            write_record(self.root / record_path, {"format": "neural-memory-record/v2", "id": entity_id,
                         "status": "proposed" if entity_id == "f-pending" else "confirmed", "domain": "legacy",
                         "created_at": "2026-07-20T11:12:13Z", "evidence_path": evidence_path, "concepts": ["Workflow"]}, text)
            if entity_id == "f-pending":
                continue
            quote = "Read the actual template." if entity_id == "f-a" else "The old release was published in July."
            rows.append({"id": entity_id, "canonical_path": record_path,
                         "canonical_sha256": hashlib.sha256((self.root / record_path).read_bytes()).hexdigest(),
                         "evidence_path": evidence_path,
                         "evidence_sha256": hashlib.sha256((self.root / evidence_path).read_bytes()).hexdigest(),
                         "project": "Course" if entity_id == "f-a" else "Neural Memory",
                         "disposition": "ongoing" if entity_id == "f-a" else "historical_only",
                         "current_quotes": [quote] if entity_id == "f-a" else [], "basis_quote": quote,
                         "reason": "Existing prospective rule." if entity_id == "f-a" else "Dated historical release, not current state.",
                         "approved_topics": [{"label": "Workflow", "support_quote": quote}],
                         "topic_review_reason": "Independently reviewed quoted support for this directory membership."})
        self.audit = {"format": AUDIT_FORMAT, "reviewer": "test-reviewer", "records": rows,
                      "audit_summary": {"confirmed_records": 2}, "relationships": []}
        self.memory = PrecisionMemory(self.root, HashEncoder(32))
        import_snapshot(self.root, self.memory)

    def tearDown(self):
        self.memory.close()
        self.temp.cleanup()

    def plan(self, **kwargs):
        return build_plan(self.root, self.audit, memory=self.memory, **kwargs)

    def publish(self, **kwargs):
        return publish_qualification(self.root, self.audit, memory=self.memory, apply=True, **kwargs)

    def events(self):
        return self.memory._load_events()

    def entities(self):
        return self.memory._project(self.events())

    def test_default_dry_run_changes_no_files_and_prepares_two_events(self):
        before = {str(path.relative_to(self.root)): path.read_bytes() for path in self.root.rglob("*") if path.is_file()}
        result = publish_qualification(self.root, self.audit, memory=self.memory)
        after = {str(path.relative_to(self.root)): path.read_bytes() for path in self.root.rglob("*") if path.is_file()}
        self.assertEqual(before, after)
        self.assertEqual(result["mode"], "dry_run")
        self.assertEqual([phase["name"] for phase in result["phases"]], ["qualification", "directories"])
        self.assertEqual(len(result["phases"][0]["operations"]), 2)
        self.assertTrue(all(op["decision"] == "qualify" for op in result["phases"][0]["operations"]))

    def test_publication_is_two_events_preserves_raw_and_binds_final_scope(self):
        before = canonical_hashes(self.root)
        result = self.publish(expected_records=2)
        self.assertTrue(result["canonical_unchanged"])
        self.assertEqual(canonical_hashes(self.root), before)
        self.assertEqual(len(self.events()), 3)  # import + qualify + independently reviewed directories
        entities = self.entities()
        self.assertEqual(entities["f-a"]["input"]["temporal"], "ongoing")
        self.assertEqual(entities["f-b"]["input"]["temporal"], "historical_only")
        self.assertEqual(entities["f-pending"]["state"], "U")
        self.assertEqual(sum(e["kind"] == "fact" for e in entities.values()), 3)
        memberships = [e for e in entities.values() if e["kind"] == "membership"]
        self.assertEqual(len(memberships), 2)
        for membership in memberships:
            source = membership["input"]["source_id"]
            self.assertEqual(membership["state"], "V")
            self.assertEqual(membership["scope_versions"], {source: scope_version(entities[source])})
            self.assertEqual(membership["history"][-1]["expected_scope_versions"], membership["scope_versions"])

    def test_repeat_and_resume_after_first_event_are_idempotent(self):
        append = self.memory.append
        calls = 0
        def fail_second(operations, *, request_id):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("interrupted between publications")
            return append(operations, request_id=request_id)
        with patch.object(self.memory, "append", side_effect=fail_second):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.publish()
        self.assertEqual(len(self.events()), 2)
        resumed = self.publish()
        self.assertEqual(len(self.events()), 3)
        self.assertTrue(resumed["publications"][0]["replayed"])
        again = self.publish()
        self.assertTrue(all(result["replayed"] for result in again["publications"]))
        self.assertEqual(len(self.events()), 3)

    def test_resume_repairs_durable_unpublished_first_event(self):
        with patch.object(self.memory, "_rebuild", side_effect=RuntimeError("encoder interrupted")):
            with self.assertRaisesRegex(RuntimeError, "encoder interrupted"):
                self.publish()
        self.assertTrue(self.memory.dirty.exists())
        self.assertEqual(len(self.events()), 2)
        self.publish()
        self.assertFalse(self.memory.dirty.exists())
        self.assertEqual(len(self.events()), 3)

    def test_every_source_is_checked_before_first_publication(self):
        self.audit["records"][1]["canonical_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "SHA256"):
            self.publish()
        self.assertEqual(len(self.events()), 1)

    def test_pending_target_cannot_be_promoted_through_qualification(self):
        row = self.audit["records"][0]
        row["id"] = "f-pending"
        row["canonical_path"] = "vault/memories/f-pending.md"
        row["canonical_sha256"] = hashlib.sha256((self.root / row["canonical_path"]).read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, "confirmed target"):
            self.publish()
        self.assertEqual(len(self.events()), 1)

    def test_unsupported_or_excluded_quote_blocks_whole_plan(self):
        self.audit["records"][1]["approved_topics"][0]["support_quote"] = "Invented quote"
        with self.assertRaisesRegex(ValueError, "exact canonical"):
            self.publish()
        self.assertEqual(len(self.events()), 1)
        self.audit["records"][1]["approved_topics"][0]["support_quote"] = self.audit["records"][1]["basis_quote"]
        self.audit["records"][0]["approved_topics"][0]["support_quote"] = "Previously preview before writing."
        with self.assertRaisesRegex(ValueError, "qualified current excerpt"):
            self.publish()
        self.assertEqual(len(self.events()), 1)

    def test_cross_record_basis_is_cited_and_current_task_context_is_not_a_fact(self):
        self.audit["relationships"] = [
            {"new": "f-b", "old": ["f-a"], "basis": self.audit["records"][1]["basis_quote"], "scope": "Historical context only"},
            {"new": "current explicit user deployment authorization", "old": ["f-a"], "scope": "No automatic inferred new facts"}]
        plan = self.plan()
        first = plan["phases"][0]["operations"][0]
        self.assertEqual({c["id"] for c in first["citations"]}, {"f-a", "f-b"})
        self.assertIn("not a factual memory", first["reason"])
        self.assertEqual(len(plan["policy_context_not_facts"]), 1)
        self.assertTrue(all(op["op"] not in ("fact", "family") for phase in plan["phases"] for op in phase["operations"]))

    def test_canonical_rejected_topic_and_members_are_skipped_not_reversed(self):
        label = "Microeconomics"
        rejected_id = _legacy_topic_id(label)
        write_record(self.root / f".neural-memory/semantic-reviews/{rejected_id}.md",
                     {"format": "neural-memory-semantic-review/v1", "concept_id": rejected_id,
                      "status": "rejected", "member_ids": ["f-a"], "reviewed_at": "2026-07-20T12:00:00Z"}, "Explicit old human rejection.")
        self.audit["records"][0]["approved_topics"][0]["label"] = label
        result = self.publish()
        self.assertIn(rejected_id, result["legacy_rejected_ids_preserved"])
        self.assertTrue(any(s["reason"] == "canonical_legacy_rejection" and s["id"] == "f-a" for s in result["skipped"]))
        self.assertFalse(any(e["kind"] == "topic" and e["input"]["label"] == label for e in self.entities().values()))

    def test_canonical_aliases_share_one_topic_and_one_membership_per_fact(self):
        row = self.audit["records"][0]
        row["approved_topics"] = [{"label": "Neural Memory", "support_quote": row["basis_quote"]},
                                  {"label": "Memory System", "support_quote": row["basis_quote"]}]
        self.audit["records"][1]["approved_topics"][0]["label"] = "Memory System"
        self.publish()
        entities = self.entities()
        topics = [e for e in entities.values() if e["kind"] == "topic"]
        self.assertEqual(len(topics), 1)
        self.assertEqual(topics[0]["input"]["label"], "Memory System")
        self.assertEqual(sum(e["kind"] == "membership" for e in entities.values()), 2)

    def test_existing_topic_is_reused_and_existing_rejected_member_stays_rejected(self):
        operation = {"op": "topic", "id": "existing-topic", "label": "Workflow", "description": "Existing directory", "supports": ["f-a"]}
        citation = {"id": "f-a", "revision": self.entities()["f-a"]["revision"], "quote": self.audit["records"][0]["basis_quote"]}
        relation = {"op": "membership", "id": "rejected-member", "source_id": "f-a", "target_id": "existing-topic"}
        self.memory.append([operation,
                            {"op": "review", "target": operation["id"], "revision": digest(operation), "previous": "", "actor": "human", "reviewer": "owner", "decision": "confirm", "reason": "Existing approval", "citations": [citation]},
                            relation,
                            {"op": "review", "target": relation["id"], "revision": digest(relation), "previous": "", "actor": "human", "reviewer": "owner", "decision": "reject", "reason": "Do not connect", "citations": [citation]}], request_id="existing-structure")
        result = self.publish()
        entities = self.entities()
        self.assertEqual(sum(e["kind"] == "topic" for e in entities.values()), 1)
        self.assertEqual(entities["rejected-member"]["workflow"], "rejected")
        self.assertTrue(any(s["reason"] == "existing_v2_membership_rejection" for s in result["skipped"]))

    def test_missing_independent_topic_audit_blocks_qualification(self):
        self.audit["records"][0].pop("approved_topics")
        with self.assertRaisesRegex(ValueError, "approved_topics"):
            self.publish()
        self.assertEqual(len(self.events()), 1)

    def test_resume_does_not_overwrite_a_new_fact_scope_decision(self):
        self.publish()
        fact = self.entities()["f-a"]
        self.memory.append([{"op": "review", "target": "f-a", "revision": fact["revision"], "previous": fact["head"],
                            "actor": "human", "reviewer": "owner", "decision": "qualify", "reason": "Explicitly restrict applicability",
                            "scope": {"temporal": "unknown", "project": "Course", "current_quotes": []},
                            "citations": [{"id": "f-a", "revision": fact["revision"], "quote": self.audit["records"][0]["basis_quote"]}]}], request_id="later-human-scope")
        before = len(self.events())
        with self.assertRaisesRegex(ValueError, "qualification has changed"):
            self.publish()
        self.assertEqual(len(self.events()), before)

    def test_deployment_count_is_explicitly_checked(self):
        with self.assertRaisesRegex(ValueError, "record count"):
            self.publish(expected_records=50)
        self.assertEqual(len(self.events()), 1)

    def test_concurrent_scope_change_cannot_be_certified_by_second_event(self):
        append = self.memory.append
        changed = False
        def change_after_qualification(operations, *, request_id):
            nonlocal changed
            result = append(operations, request_id=request_id)
            if request_id.startswith("legacy-qualify-") and not changed:
                changed = True
                fact = self.entities()["f-a"]
                append([{"op": "review", "target": "f-a", "revision": fact["revision"], "previous": fact["head"],
                         "actor": "human", "reviewer": "owner", "decision": "qualify", "reason": "Concurrent scope restriction",
                         "scope": {"temporal": "unknown", "current_quotes": []},
                         "citations": [{"id": "f-a", "revision": fact["revision"], "quote": self.audit["records"][0]["basis_quote"]}]}], request_id="concurrent-restriction")
            return result
        with patch.object(self.memory, "append", side_effect=change_after_qualification):
            with self.assertRaisesRegex(ValueError, "stale endpoint scope"):
                self.publish()
        self.assertFalse(any(e["kind"] in ("topic", "membership") for e in self.entities().values()))
        self.assertEqual(self.entities()["f-a"]["input"]["temporal"], "unknown")


if __name__ == "__main__":
    unittest.main()
