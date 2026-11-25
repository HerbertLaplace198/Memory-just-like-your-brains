"""Reviewed relationships cannot silently follow a changed serving scope."""
from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from neural_memory import HashEncoder
from precision_adapter import PrecisionAdapter
from precision_memory import PrecisionMemory, digest


class ScopeRelationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.memory = PrecisionMemory(self.root, HashEncoder(64), clock=lambda: "2026-10-02T12:00:00Z")
        self.memory.initialize(["user:test"])
        self.sequence = 0
        self.first_quote = "Course notes require precise definitions."
        self.second_quote = "Course notes use complete worked examples."
        self.first = self.fact("first", self.first_quote + " Old sections required mandatory previews.")
        self.second = self.fact("second", self.second_quote + " Old exercises used short answers.")
        self.append([self.first, self.second])
        self.append([self.review(f["id"], "confirm", [f]) for f in (self.first, self.second)])
        for fact in (self.first, self.second):
            self.qualify(fact)
        self.topic = {"op": "topic", "id": "topic", "label": "Course notes precise definitions",
                      "description": "Directory for existing course-note statements.", "supports": ["first"]}
        self.member = {"op": "membership", "id": "member", "source_id": "first", "target_id": "topic"}
        self.edge = {"op": "edge", "id": "edge", "source_id": "first", "target_id": "second", "relation": "association"}
        self.append([self.topic, self.member, self.edge])
        self.append([self.review("topic", "confirm", [self.first]),
                     self.review("member", "confirm", [self.first]),
                     self.review("edge", "confirm", [self.first, self.second])])

    def tearDown(self):
        self.memory.close()
        self.temp.cleanup()

    def append(self, operations):
        self.sequence += 1
        return self.memory.append(operations, request_id=f"scope-relation-{self.sequence}")

    def fact(self, entity_id, text):
        return {"op": "fact", "id": entity_id, "text": text, "evidence": text,
                "source": "user:test", "source_kind": "user_statement", "authorization": "The user supplied this statement.",
                "project": "CourseNotes", "temporal": "unknown"}

    def review(self, entity_id, decision, cited, **extra):
        packet = self.memory.review_packet(entity_id)
        operation = {"op": "review", "target": entity_id, "revision": packet["expected_revision"],
                "previous": packet["expected_previous"], "actor": "ai", "reviewer": "scope-relation-fixture",
                "decision": decision, "reason": "The cited source and its selected scope support this exact object.",
                "citations": [{"id": f["id"], "revision": digest(f), "quote": f["text"]} for f in cited], **extra}
        if decision == "confirm" and packet["target"]["kind"] in ("membership", "edge"):
            operation.setdefault("expected_scope_versions", packet["expected_scope_versions"])
        return operation

    def qualify(self, fact, *, quotes=None, temporal="ongoing", project=None):
        scope = {"temporal": temporal, "current_quotes": (quotes if quotes is not None else [fact["text"]]) if temporal == "ongoing" else []}
        if project is not None:
            scope["project"] = project
        self.append([self.review(fact["id"], "qualify", [fact], scope=scope)])

    def index_relations(self):
        with sqlite3.connect(self.memory.db_path) as db:
            return {"members": db.execute("SELECT topic,fact FROM p_members ORDER BY topic,fact").fetchall(),
                    "edges": db.execute("SELECT source,target FROM p_edges ORDER BY source,target").fetchall()}

    def query(self, **kwargs):
        return self.memory.retrieve(self.first_quote, **kwargs)

    def origins(self, result):
        return {card["id"]: card["origin"] for card in result.get("cards", [])}

    def test_changed_serving_text_suspends_membership_and_edge_until_each_reconfirmed(self):
        baseline = self.query()
        self.assertEqual(self.origins(baseline).get("first"), "primary")
        self.assertEqual(self.origins(baseline).get("second"), "associative")
        old_member = self.memory.review_packet("member")["target"]
        self.qualify(self.first, quotes=[self.first_quote])
        self.assertEqual(self.index_relations(), {"members": [], "edges": []})
        changed = self.query()
        self.assertEqual(changed["routes"], [])
        self.assertEqual(self.origins(changed).get("first"), "rescued")
        self.assertNotEqual(self.origins(changed).get("second"), "associative")
        self.assertEqual(self.memory.review_packet("member")["target"]["scope_versions"], old_member["scope_versions"])
        # Re-confirming the fact and its directory is not membership/edge review.
        self.append([self.review("first", "confirm", [self.first]), self.review("topic", "confirm", [self.first])])
        self.assertEqual(self.index_relations(), {"members": [], "edges": []})
        self.append([self.review("member", "confirm", [self.first])])
        self.assertEqual(self.origins(self.query()).get("first"), "primary")
        self.assertEqual(self.index_relations()["edges"], [])
        self.assertNotEqual(self.origins(self.query()).get("second"), "associative")
        self.append([self.review("edge", "confirm", [self.first, self.second])])
        self.assertEqual(self.origins(self.query()).get("second"), "associative")

    def test_changed_project_cannot_reuse_old_membership_or_association_approval(self):
        self.qualify(self.first, project="OtherCourse")
        self.assertEqual(self.index_relations(), {"members": [], "edges": []})
        result = self.query(project="OtherCourse")
        self.assertEqual(result["routes"], [])
        self.assertEqual(self.origins(result).get("first"), "rescued")
        self.append([self.review("member", "confirm", [self.first])])
        restored = self.query(project="OtherCourse")
        self.assertEqual(self.origins(restored).get("first"), "primary")
        self.assertNotIn("second", self.origins(restored))
        self.assertEqual(self.index_relations()["edges"], [])

    def test_changed_temporal_mode_requires_new_membership_for_history_routes(self):
        self.qualify(self.first, temporal="historical_only")
        self.assertEqual(self.index_relations(), {"members": [], "edges": []})
        current = self.query(exact_identifier="first")
        self.assertNotIn("first", self.origins(current))
        historical = self.query(retrieval_mode="historical_records")
        self.assertEqual(historical["routes"], [])
        self.assertEqual(self.origins(historical).get("first"), "rescued")
        self.append([self.review("member", "confirm", [self.first])])
        historical = self.query(retrieval_mode="historical_records")
        self.assertEqual(self.origins(historical).get("first"), "primary")
        self.assertNotIn("second", self.origins(historical))
        self.assertEqual(historical["routes"][0]["support"], 1)

    def test_time_boundary_correction_changes_relation_scope_without_changing_content_revision(self):
        before = self.memory.review_packet("first")["expected_revision"]
        self.append([self.review("first", "correct_time", [self.first], time={
            "temporal": "interval", "valid_from": "2026-01-01T00:00:00Z", "valid_until": "2027-01-01T00:00:00Z"})])
        self.assertEqual(self.memory.review_packet("first")["expected_revision"], before)
        self.assertEqual(self.index_relations(), {"members": [], "edges": []})
        self.assertEqual(self.origins(self.query()).get("first"), "rescued")

    def test_target_scope_change_invalidates_only_edge_not_unchanged_primary_membership(self):
        before = self.memory.review_packet("edge")["target"]["scope_versions"]
        self.qualify(self.second, quotes=[self.second_quote])
        self.assertEqual(self.index_relations()["members"], [("topic", "first")])
        self.assertEqual(self.index_relations()["edges"], [])
        result = self.query()
        self.assertEqual(self.origins(result).get("first"), "primary")
        self.assertNotIn("second", self.origins(result))
        self.append([self.review("second", "confirm", [self.second]), self.review("member", "confirm", [self.first])])
        self.assertEqual(self.index_relations()["edges"], [])
        self.append([self.review("edge", "confirm", [self.first, self.second])])
        after = self.memory.review_packet("edge")["target"]["scope_versions"]
        self.assertEqual(before["first"], after["first"])
        self.assertNotEqual(before["second"], after["second"])
        self.assertEqual(self.origins(self.query()).get("second"), "associative")

    def test_same_scope_reconfirmation_and_adoption_do_not_needlessly_drop_relations(self):
        before = self.index_relations()
        versions = self.memory.review_packet("edge")["target"]["scope_versions"]
        self.append([self.review("first", "confirm", [self.first])])
        self.qualify(self.first)
        self.append([{"op": "use", "target": "first", "revision": digest(self.first), "actor": "user",
                      "used_at": "2026-10-02T11:00:00Z", "evidence": "The user explicitly used this current statement."}])
        self.assertEqual(self.index_relations(), before)
        self.assertEqual(self.memory.review_packet("edge")["target"]["scope_versions"], versions)
        self.assertEqual(self.origins(self.query()).get("second"), "associative")

    def test_rebuild_preserves_both_suspended_and_explicitly_refreshed_relationships(self):
        self.qualify(self.first, quotes=[self.first_quote])
        stale = self.index_relations()
        stale_head = self.memory.review_packet("member")["expected_previous"]
        self.memory.rebuild()
        self.assertEqual(self.index_relations(), stale)
        self.assertEqual(self.memory.review_packet("member")["expected_previous"], stale_head)
        self.append([self.review("member", "confirm", [self.first]), self.review("edge", "confirm", [self.first, self.second])])
        active = self.index_relations()
        origins = self.origins(self.query())
        self.memory.rebuild()
        self.assertEqual(self.index_relations(), active)
        self.assertEqual(self.origins(self.query()), origins)

    def test_rejected_membership_cannot_return_via_scope_or_fact_review(self):
        self.append([self.review("member", "reject", [self.first])])
        self.qualify(self.first, quotes=[self.first_quote])
        self.append([self.review("first", "confirm", [self.first])])
        self.memory.rebuild()
        self.assertEqual(self.index_relations()["members"], [])
        self.assertEqual(self.query()["routes"], [])

    def test_known_historical_only_id_is_no_current_match_not_unknown(self):
        self.qualify(self.first, temporal="historical_only")
        result = self.query(exact_identifier="first")
        self.assertFalse(result["known"])
        self.assertIsNotNone(result["known"])
        self.assertEqual(result["status"], "no_match")
        self.assertEqual(result["cards"], [])
        history = self.query(exact_identifier="first", retrieval_mode="historical_records")
        self.assertTrue(history["known"])

    def test_ongoing_known_id_at_unknown_historical_time_remains_incomplete(self):
        result = self.query(exact_identifier="first", as_of="2020-01-01T00:00:00Z")
        self.assertIsNone(result["known"])
        self.assertEqual(result["status"], "incomplete")
        self.assertIn("relevant_fact_time_unknown", result["limitations"])

    def test_member_confirmation_cannot_accept_a_scope_changed_after_packet_read(self):
        stale = self.review("member", "confirm", [self.first])
        original_head = stale["previous"]
        self.qualify(self.first, quotes=[self.first_quote])
        # The relation itself is unchanged; its ordinary revision/head checks
        # therefore cannot detect this independent endpoint update.
        self.assertEqual(self.memory.review_packet("member")["expected_previous"], original_head)
        with self.assertRaisesRegex(ValueError, "stale endpoint scope"):
            self.append([stale])
        self.assertEqual(self.index_relations()["members"], [])
        fresh = self.review("member", "confirm", [self.first])
        self.assertNotEqual(stale["expected_scope_versions"], fresh["expected_scope_versions"])
        self.append([fresh])
        self.assertEqual(self.index_relations()["members"], [("topic", "first")])

    def test_edge_confirmation_checks_both_endpoint_scope_versions(self):
        stale = self.review("edge", "confirm", [self.first, self.second])
        self.assertEqual(set(stale["expected_scope_versions"]), {"first", "second"})
        self.qualify(self.second, quotes=[self.second_quote])
        with self.assertRaisesRegex(ValueError, "stale endpoint scope"):
            self.append([stale])
        self.assertEqual(self.index_relations()["edges"], [])
        fresh = self.review("edge", "confirm", [self.first, self.second])
        self.assertEqual(stale["expected_scope_versions"]["first"], fresh["expected_scope_versions"]["first"])
        self.assertNotEqual(stale["expected_scope_versions"]["second"], fresh["expected_scope_versions"]["second"])
        self.append([fresh])
        self.assertEqual(self.origins(self.query()).get("second"), "associative")

    def test_ai_adapter_requires_reviewed_endpoint_map_and_does_not_fill_it_in(self):
        adapter = PrecisionAdapter.__new__(PrecisionAdapter)
        adapter.notes_root = None
        adapter.memory, adapter.allow_review = self.memory, True
        operation = self.review("member", "confirm", [self.first])
        arguments = {k: v for k, v in operation.items() if k not in ("op", "actor", "expected_scope_versions")}
        arguments["request_id"] = "adapter-scope-confirm"
        with self.assertRaisesRegex(ValueError, "expected_scope_versions"):
            adapter.call_tool("memory_submit_review", arguments)
        arguments["expected_scope_versions"] = operation["expected_scope_versions"]
        result = adapter.call_tool("memory_submit_review", arguments)
        self.assertFalse(result["replayed"])


if __name__ == "__main__":
    unittest.main()
