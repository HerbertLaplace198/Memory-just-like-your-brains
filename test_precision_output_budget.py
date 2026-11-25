"""Bounded output stays useful without turning raw evidence into current truth."""
from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from neural_memory import HashEncoder
from precision_adapter import PrecisionAdapter
from precision_memory import PrecisionMemory, digest


class OutputBudgetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.time = "2026-10-02T12:00:00Z"
        self.memory = PrecisionMemory(self.root, HashEncoder(64), clock=lambda: self.time)
        self.memory.initialize(["user:test"])
        self.sequence = 0

    def tearDown(self):
        self.memory.close()
        self.temp.cleanup()

    def append(self, operations):
        self.sequence += 1
        return self.memory.append(operations, request_id=f"output-{self.sequence}")

    def review(self, fact, decision, **extra):
        packet = self.memory.review_packet(fact["id"])
        return {"op": "review", "target": fact["id"], "revision": digest(fact),
                "previous": packet["expected_previous"], "actor": "ai", "reviewer": "output-test",
                "decision": decision, "reason": "The exact source supports this bounded test decision.",
                "citations": [{"id": fact["id"], "revision": digest(fact), "quote": fact["text"]}], **extra}

    def create(self, text, *, evidence=None, quotes=None, temporal="ongoing"):
        fact = {"op": "fact", "id": "f1", "text": text, "evidence": evidence or text,
                "source": "user:test", "source_kind": "user_statement", "authorization": "Explicitly supplied by the user.",
                "project": "CourseNotes", "temporal": "unknown"}
        self.append([fact])
        self.append([self.review(fact, "confirm")])
        self.append([self.review(fact, "qualify", scope={"temporal": temporal,
                     "current_quotes": ([text] if quotes is None else quotes) if temporal == "ongoing" else []})])
        return fact

    def recall(self, **kwargs):
        return self.memory.retrieve("Course notes", exact_identifier="f1", **kwargs)

    def test_long_content_returns_exact_prefix_and_versioned_continuation(self):
        text = "Course notes.\n" + "Complete explanations must preserve assumptions and exceptions.\n" * 300
        fact = self.create(text)
        awareness = self.recall(awareness=True)
        result = self.recall(retrieval_id=awareness["retrieval_id"])
        self.assertTrue(result["known"])
        self.assertEqual(len(result["cards"]), 1)
        card = result["cards"][0]
        self.assertTrue(card["content_truncated"])
        self.assertGreater(len(card["text"]), 0)
        self.assertTrue(text.startswith(card["text"]))
        self.assertEqual(card["content_total_chars"], len(text))
        self.assertEqual(card["continuation"]["offset"], len(card["text"]))
        self.assertEqual(card["continuation"]["revision"], digest(fact))
        self.assertEqual(card["continuation"]["generation"], result["generation"])
        self.assertLessEqual(result["metrics"]["returned_tokens_estimate"], self.memory.config.token_budget)

    def test_long_evidence_does_not_displace_the_short_fact(self):
        text = "Course notes require precise definitions."
        evidence = text + "\n" + "Supporting source context and omitted historical clauses.\n" * 500
        self.create(text, evidence=evidence)
        result = self.recall(detail=True)
        self.assertTrue(result["known"])
        card = result["cards"][0]
        self.assertEqual(card["text"], text)
        self.assertFalse(card["content_truncated"])
        self.assertTrue(card["evidence_truncated"])
        self.assertEqual(card["evidence_usage"], "audit_only")
        self.assertEqual(card["evidence_continuation"]["offset"], len(card.get("evidence", "")))
        self.assertTrue(evidence.startswith(card.get("evidence", "")))
        self.assertLessEqual(result["metrics"]["returned_tokens_estimate"], self.memory.config.token_budget)

    def test_both_long_content_and_evidence_still_return_a_fact(self):
        text = "Course notes explanations.\n" * 700
        self.create(text, evidence=text + "\nAdditional evidence context.\n" * 600)
        result = self.recall(detail=True)
        self.assertTrue(result["known"])
        card = result["cards"][0]
        self.assertTrue(card["content_truncated"])
        self.assertTrue(card["evidence_truncated"])
        self.assertTrue(card["text"])
        self.assertEqual(card["evidence_continuation"]["part"], "evidence")
        self.assertLessEqual(result["metrics"]["returned_tokens_estimate"], self.memory.config.token_budget)

    def test_continuation_pages_reconstruct_only_selected_serving_text(self):
        keep1 = "Course notes retain the following details.\n" * 200
        omitted = "OMITTED obsolete rule: preview before every write."
        keep2 = "Course notes retain worked examples.\n" * 200
        self.create(keep1 + omitted + keep2, quotes=[keep1, keep2])
        card = self.recall()["cards"][0]
        collected = card["text"]
        pointer = {k: v for k, v in card["continuation"].items() if k not in ("tool", "id")}
        while pointer:
            page = self.memory.source_page("f1", **pointer, limit=2000)
            self.assertEqual(page["status"], "ok")
            self.assertEqual(page["usage"], "qualified_memory")
            self.assertNotIn(omitted, page["text"])
            self.assertLessEqual(len(page["text"]), 2000)
            collected += page["text"]
            if page["next_offset"] is None:
                break
            pointer["offset"] = page["next_offset"]
        self.assertEqual(collected, keep1 + "\n\n" + keep2)

    def test_evidence_page_is_explicit_audit_material_even_for_a_valid_fact(self):
        keep = "Course notes reuse existing concepts."
        omitted = "OLDCLAUSE preview before writing."
        self.create(keep + "\n" + omitted, quotes=[keep])
        page = self.memory.source_page("f1", part="evidence")
        self.assertIn(omitted, page["text"])
        self.assertEqual(page["usage"], "audit_only")
        self.assertIsNone(page["applicable_at"])
        self.assertIn("未纳入", page["warning"])
        current = self.memory.source_page("f1", part="content")
        self.assertEqual(current["text"], keep)
        self.assertNotIn(omitted, current["text"])

    def test_source_pages_reject_stale_generation_and_revision_without_text(self):
        fact = self.create("Course notes use complete explanations.")
        first = self.memory.source_page("f1", limit=10)
        self.append([self.review(fact, "erroneous")])
        stale = self.memory.source_page("f1", generation=first["generation"], revision=first["content_revision"])
        self.assertEqual(stale["reason"], "snapshot_changed")
        self.assertEqual(stale["text"], "")
        wrong_revision = self.memory.source_page("f1", revision="stale")
        self.assertEqual(wrong_revision["reason"], "source_revision_changed")
        self.assertEqual(wrong_revision["text"], "")
        audit = self.memory.source_page("f1")
        self.assertEqual(audit["route_state"], "E")
        self.assertEqual(audit["usage"], "audit_only")
        self.assertIsNone(audit["applicable_at"])

    def test_historical_and_unknown_historical_validity_do_not_become_current_pages(self):
        fact = self.create("Course notes historical snapshot.", temporal="historical_only")
        page = self.memory.source_page("f1", retrieval_mode="historical_records")
        self.assertEqual(page["usage"], "historical_context_only")
        self.assertIsNone(page["applicable_at"])
        current = self.memory.source_page("f1")
        self.assertEqual(current["usage"], "audit_only")
        self.append([self.review(fact, "qualify", scope={"temporal": "ongoing", "current_quotes": [fact["text"]]})])
        past = self.memory.source_page("f1", as_of="2020-01-01T00:00:00Z")
        self.assertEqual(past["usage"], "audit_only")

    def test_source_page_validates_bounds_and_temporal_combinations(self):
        self.create("Course notes.")
        for options in ({"offset": -1}, {"offset": True}, {"limit": 0}, {"limit": 4001}, {"limit": False},
                        {"part": "raw"}, {"retrieval_mode": "invalid"},
                        {"retrieval_mode": "historical_records", "as_of": "2020-01-01T00:00:00Z"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.memory.source_page("f1", **options)
        beyond = self.memory.source_page("f1", offset=500)
        self.assertNotEqual(beyond["status"], "ok")
        self.assertEqual(beyond["text"], "")

    def test_source_page_reads_no_audit_or_evidence_for_content_and_never_writes(self):
        self.create("Course notes use complete definitions.")
        before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in self.root.rglob("*") if p.is_file()}
        statements = []
        original = self.memory._readonly

        def traced():
            db = original()
            db.set_trace_callback(statements.append)
            return db

        with patch.object(self.memory, "_readonly", traced):
            page = self.memory.source_page("f1", limit=10)
        self.assertEqual(page["status"], "ok")
        self.assertFalse(any("p_audit" in sql or "p_evidence" in sql for sql in statements))
        after = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in self.root.rglob("*") if p.is_file()}
        self.assertEqual(before, after)

    def test_source_page_rechecks_expiry_at_delivery_before_returning_text(self):
        fact = self.create("Course notes currently require precise definitions.")
        self.append([self.review(fact, "correct_time", time={"temporal": "interval",
                     "valid_from": "2026-01-01T00:00:00Z", "valid_until": "2026-10-03T00:00:00Z"})])
        original = self.memory._health
        calls = []

        def expire_on_delivery(db):
            result = original(db)
            calls.append(True)
            if len(calls) == 2:
                self.time = "2026-10-03T00:00:00Z"
            return result

        with patch.object(self.memory, "_health", expire_on_delivery):
            page = self.memory.source_page("f1")
        self.assertEqual(page["reason"], "snapshot_changed")
        self.assertEqual(page["text"], "")

    def test_adapter_exposes_read_only_source_pagination_without_review_permission(self):
        self.create("Course notes require complete explanations.")
        adapter = PrecisionAdapter.__new__(PrecisionAdapter)
        adapter.notes_root = None
        adapter.memory, adapter.allow_review = self.memory, False
        tool = next(t for t in adapter.tools() if t["name"] == "memory_read_source")
        self.assertTrue(tool["annotations"]["readOnlyHint"])
        self.assertEqual(tool["inputSchema"]["properties"]["limit"]["maximum"], 4000)
        page = adapter.call_tool("memory_read_source", {"id": "f1", "offset": 0, "limit": 12})
        self.assertEqual(page["text"], "Course notes")

    def test_human_historical_scope_cannot_be_relaxed_by_ai(self):
        fact = self.create("Course notes previously required previews.")
        self.append([self.review(fact, "qualify", actor="human", reviewer="owner",
                     scope={"temporal": "historical_only", "current_quotes": []})])
        # Re-confirming unchanged content does not authorize broadening the
        # owner's separately restricted serving scope.
        self.append([self.review(fact, "confirm")])
        with self.assertRaises(ValueError):
            self.append([self.review(fact, "qualify", scope={"temporal": "ongoing", "current_quotes": [fact["text"]]})])
        self.assertIsNot(self.recall()["known"], True)

    def test_human_selected_scope_cannot_be_expanded_or_revoked_by_ai(self):
        keep, omitted = "Course notes reuse concepts.", "Preview every write."
        fact = self.create(keep + "\n" + omitted)
        self.append([self.review(fact, "qualify", actor="human", reviewer="owner",
                     scope={"temporal": "ongoing", "current_quotes": [keep]})])
        head = self.memory.review_packet("f1")["expected_previous"]
        for review in (self.review(fact, "qualify", scope={"temporal": "ongoing", "current_quotes": [fact["text"]]}),
                       self.review(fact, "revoke", revokes=head)):
            with self.subTest(decision=review["decision"]), self.assertRaises(ValueError):
                self.append([review])
        self.assertEqual(self.recall()["cards"][0]["text"], keep)


if __name__ == "__main__":
    unittest.main()
