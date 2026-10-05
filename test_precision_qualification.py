"""Migration qualification contracts: select existing statements, invent no time.

These fixtures exercise cited index-scope reviews, not generation of new facts.
All canonical sources live in a temporary directory.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from neural_memory import HashEncoder, features
from precision_memory import PrecisionMemory, digest


class QualificationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.time = "2026-10-02T12:00:00Z"
        self.memory = PrecisionMemory(self.root, HashEncoder(64), clock=lambda: self.time)
        self.memory.initialize(["user:test"])
        self.seq = 0

    def tearDown(self):
        self.memory.close()
        self.temp.cleanup()

    def append(self, operations):
        self.seq += 1
        return self.memory.append(operations, request_id=f"qualification-{self.seq}")

    def fact(self, entity_id="f1", text="Course notes require precise definitions and complete explanations.", **extra):
        return {"op": "fact", "id": entity_id, "text": text, "evidence": text,
                "source": "user:test", "source_kind": "user_statement",
                "authorization": "The user explicitly supplied the recorded statement.",
                "project": "CourseNotes", "temporal": "unknown", **extra}

    def cite(self, fact, quote=None):
        return {"id": fact["id"], "revision": digest(fact), "quote": quote or fact["text"]}

    def review(self, entity_id, decision, citations, **extra):
        packet = self.memory.review_packet(entity_id)
        return {"op": "review", "target": entity_id, "revision": packet["expected_revision"],
                "previous": packet["expected_previous"], "actor": "ai",
                "reviewer": "qualification-contract-fixture", "reason": "The cited existing statement supports this bounded index decision.",
                "decision": decision, "citations": citations, **extra}

    def create(self, fact=None, *, confirmed=True):
        fact = fact or self.fact()
        self.append([fact])
        if confirmed:
            self.append([self.review(fact["id"], "confirm", [self.cite(fact)])])
        return fact

    def qualify(self, fact, temporal="ongoing", quotes=None, **scope_extra):
        scope = {"temporal": temporal, "current_quotes": [fact["text"]] if quotes is None else quotes, **scope_extra}
        operation = self.review(fact["id"], "qualify", [self.cite(fact)], scope=scope)
        self.append([operation])
        return operation

    def ids(self, result):
        return {card["id"] for card in result.get("cards", []) if card["origin"] != "conflict"}

    def canonical_bytes(self):
        return {str(path.relative_to(self.root)): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (self.root / "vault").rglob("*.md")}

    def test_ongoing_is_current_without_fabricating_start_or_adoption(self):
        fact = self.create()
        before = self.memory.review_packet(fact["id"])["target"]
        self.qualify(fact)
        result = self.memory.retrieve(fact["text"], exact_identifier=fact["id"])
        self.assertTrue(result["known"])
        card = result["cards"][0]
        self.assertEqual(card["route_state"], "V")
        self.assertIsNone(card["valid_from"])
        self.assertIsNone(card["last_confirmed_used_at"])
        self.assertEqual(card["recorded_at"], before["recorded_at"])
        self.assertEqual(card["content_revision"], digest(fact))
        self.assertIsNone(result["as_of"], "A current query's sampling time must not become a historical input.")
        self.assertTrue(result["evaluated_at"])

    def test_ongoing_does_not_invent_past_validity_even_for_exact_id(self):
        fact = self.create()
        self.qualify(fact)
        for at in ("2026-07-01T00:00:00Z", self.time, "2027-01-01T00:00:00Z"):
            with self.subTest(as_of=at):
                result = self.memory.retrieve(fact["text"], exact_identifier=fact["id"], as_of=at)
                self.assertNotIn(fact["id"], self.ids(result))
                self.assertIsNone(result["known"])
                self.assertEqual(result["status"], "incomplete")
                self.assertIn("relevant_fact_time_unknown", result["limitations"])

    def test_scope_review_leaves_raw_record_evidence_revision_and_time_intact(self):
        fact = self.create()
        files = self.canonical_bytes()
        before = self.memory.review_packet(fact["id"])["target"]
        self.qualify(fact, quotes=["precise definitions"])
        self.memory.rebuild()
        after = self.memory.review_packet(fact["id"])["target"]
        self.assertEqual(self.canonical_bytes(), files)
        for field in ("text", "evidence"):
            self.assertEqual(before["input"][field], after["input"][field])
        for field in ("revision", "recorded_at", "uses", "last_confirmed_used_at"):
            self.assertEqual(before[field], after[field])
        self.assertEqual(len(after["history"]), len(before["history"]) + 1)
        self.assertEqual(after["history"][-1]["decision"], "qualify")

    def test_mixed_record_serves_only_reviewed_verbatim_extracts(self):
        keep1 = "Reuse existing concept notes."
        obsolete = "OBSOLETEONLYTOKEN approval must precede every file write."
        keep2 = "Keep precise definitions and meaningful links."
        fact = self.create(self.fact(text="\n".join((keep1, obsolete, keep2))))
        self.qualify(fact, quotes=[keep1, keep2])
        result = self.memory.retrieve("Reuse existing concept notes", exact_identifier=fact["id"])
        self.assertTrue(result["known"])
        card = result["cards"][0]
        self.assertIn(keep1, card["text"])
        self.assertIn(keep2, card["text"])
        self.assertNotIn(obsolete, card["text"])
        self.assertEqual(card.get("content_scope"), "reviewed_extract", "A partial card must not look like the entire source was approved.")
        self.assertIn(obsolete, self.memory.review_packet(fact["id"])["target"]["input"]["text"])
        # Omitted claims cannot still create lexical matches or inflate the
        # source's vector/BM25 representation behind a safely clipped card.
        with sqlite3.connect(self.memory.db_path) as db:
            row = db.execute("SELECT tf FROM p_entities WHERE id=?", (fact["id"],)).fetchone()
            terms = json.loads(row[0])
        omitted_only = set(features("OBSOLETEONLYTOKEN")) - set(features(keep1 + " " + keep2))
        self.assertTrue(omitted_only)
        self.assertFalse(omitted_only & terms.keys())
        omitted_query = self.memory.retrieve("OBSOLETEONLYTOKEN")
        self.assertNotIn(fact["id"], self.ids(omitted_query))

    def test_multiple_quotes_need_exact_source_spans_not_composed_sentences(self):
        fact = self.create(self.fact(text="Use existing notes. Review changes after writing."))
        for quotes in (["Use fabricated notes."], ["Use existing notes and review changes after writing."], [""], [17]):
            with self.subTest(quotes=quotes):
                before = self.memory.review_packet(fact["id"])["expected_previous"]
                with self.assertRaises(ValueError):
                    self.qualify(fact, quotes=quotes)
                self.assertEqual(self.memory.review_packet(fact["id"])["expected_previous"], before)

    def test_ongoing_requires_nonempty_selected_content(self):
        fact = self.create()
        with self.assertRaises(ValueError):
            self.qualify(fact, quotes=[])

    def test_qualification_requires_target_citation_not_another_records_quote(self):
        fact = self.create()
        other = self.create(self.fact("f2", "An unrelated confirmed statement about another object."))
        operation = self.review(fact["id"], "qualify", [self.cite(other)],
                                scope={"temporal": "ongoing", "current_quotes": [fact["text"]]})
        with self.assertRaises(ValueError):
            self.append([operation])

    def test_each_selected_quote_must_be_covered_by_target_evidence(self):
        first, second = "Use precise definitions.", "Use fully explained examples."
        fact = self.create(self.fact(text=first + "\n" + second))
        operation = self.review(fact["id"], "qualify", [self.cite(fact, first)],
                                scope={"temporal": "ongoing", "current_quotes": [first, second]})
        with self.assertRaises(ValueError):
            self.append([operation])

    def test_qualification_checks_revision_previous_reason_and_target_kind(self):
        fact = self.create()
        good = self.review(fact["id"], "qualify", [self.cite(fact)],
                           scope={"temporal": "ongoing", "current_quotes": [fact["text"]]})
        for override in ({"revision": "stale"}, {"previous": "stale"}, {"reason": ""}, {"citations": []}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                self.append([{**good, **override}])
        self.append([good])
        with self.assertRaises(ValueError):
            self.append([good])

    def test_qualification_never_promotes_u_e_or_c_to_valid(self):
        for state, decision in (("U", None), ("E", "erroneous"), ("C", "conflict")):
            fact = self.create(self.fact("state-" + state), confirmed=False)
            if decision:
                self.append([self.review(fact["id"], decision, [self.cite(fact)])])
            with self.subTest(state=state):
                # Rejecting a premature qualification and recording a
                # non-promoting index review are both safe implementations.
                try:
                    self.qualify(fact)
                except ValueError:
                    pass
                self.assertEqual(self.memory.review_packet(fact["id"])["target"]["state"], state)
                result = self.memory.retrieve(fact["text"], exact_identifier=fact["id"])
                self.assertNotIn(fact["id"], self.ids(result))

    def test_human_veto_cannot_be_bypassed_by_qualification(self):
        fact = self.create()
        self.append([self.review(fact["id"], "reject", [self.cite(fact)], actor="human", reviewer="owner")])
        with self.assertRaises(ValueError):
            self.qualify(fact)
        self.assertNotIn(fact["id"], self.ids(self.memory.retrieve(fact["text"], exact_identifier=fact["id"])))

    def test_historical_records_only_retrieves_explicit_historical_context(self):
        current = self.create(self.fact("current", "Course notes currently use complete precise definitions."))
        history = self.create(self.fact("history", "Course notes snapshot: a previous policy required preview before writing."))
        self.qualify(current)
        self.qualify(history, "historical_only", quotes=[])
        current_result = self.memory.retrieve(current["text"], retrieval_mode="current")
        historical_result = self.memory.retrieve(history["text"], retrieval_mode="historical_records")
        self.assertIn(current["id"], self.ids(current_result))
        self.assertNotIn(history["id"], self.ids(current_result))
        self.assertIn(history["id"], self.ids(historical_result))
        self.assertNotIn(current["id"], self.ids(historical_result))
        card = next(c for c in historical_result["cards"] if c["id"] == history["id"])
        self.assertTrue(card.get("warning"), "Historical source text needs an explicit not-current warning.")
        self.assertEqual(card.get("usage"), "historical_context_only")
        self.assertIsNone(card["applicable_at"])
        self.assertIsNone(card["valid_from"])

    def test_historical_records_cannot_be_combined_with_as_of(self):
        fact = self.create()
        self.qualify(fact, "historical_only", quotes=[])
        try:
            result = self.memory.retrieve(fact["text"], retrieval_mode="historical_records", as_of="2026-07-01T00:00:00Z")
        except ValueError:
            return
        self.assertIsNot(result["known"], True)
        self.assertEqual(result.get("cards", []), [])

    def test_historical_mode_does_not_restore_errors_or_unconfirmed_records(self):
        fact = self.create()
        self.qualify(fact, "historical_only", quotes=[])
        self.append([self.review(fact["id"], "erroneous", [self.cite(fact)])])
        result = self.memory.retrieve(fact["text"], exact_identifier=fact["id"], retrieval_mode="historical_records")
        self.assertNotIn(fact["id"], self.ids(result))
        pending = self.create(self.fact("pending"), confirmed=False)
        result = self.memory.retrieve(pending["text"], exact_identifier=pending["id"], retrieval_mode="historical_records")
        self.assertNotIn(pending["id"], self.ids(result))

    def test_qualification_revoke_restores_unknown_and_invalidates_cached_answer(self):
        fact = self.create()
        self.qualify(fact)
        first = self.memory.retrieve(fact["text"], exact_identifier=fact["id"], awareness=True)
        self.assertTrue(first["known"])
        head = self.memory.review_packet(fact["id"])["expected_previous"]
        self.append([self.review(fact["id"], "revoke", [self.cite(fact)], revokes=head)])
        result = self.memory.retrieve(fact["text"], exact_identifier=fact["id"])
        self.assertNotIn(fact["id"], self.ids(result))
        self.assertIsNot(result["known"], True)
        stale = self.memory.retrieve(fact["text"], exact_identifier=fact["id"], retrieval_id=first["retrieval_id"])
        self.assertEqual(stale["reason"], "snapshot_changed")
        self.memory.rebuild()
        self.assertNotIn(fact["id"], self.ids(self.memory.retrieve(fact["text"], exact_identifier=fact["id"])))

    def test_later_error_invalidates_qualified_extract_and_revoke_restores_it(self):
        fact = self.create()
        self.qualify(fact, quotes=["precise definitions"])
        self.append([self.review(fact["id"], "erroneous", [self.cite(fact)])])
        self.assertNotIn(fact["id"], self.ids(self.memory.retrieve("precise definitions", exact_identifier=fact["id"])))
        head = self.memory.review_packet(fact["id"])["expected_previous"]
        self.append([self.review(fact["id"], "revoke", [self.cite(fact)], revokes=head)])
        result = self.memory.retrieve("precise definitions", exact_identifier=fact["id"])
        self.assertTrue(result["known"])
        self.assertEqual(result["cards"][0]["text"], "precise definitions")

    def test_scope_review_cannot_erase_preexisting_expiry(self):
        fact = self.create(self.fact(temporal="interval", valid_from="2026-01-01T00:00:00Z", valid_until="2026-10-03T00:00:00Z"))
        try:
            self.qualify(fact)
        except ValueError:
            # Requiring a separate cited temporal correction is also safe;
            # qualification must never silently erase explicit boundaries.
            pass
        target = self.memory.review_packet(fact["id"])["target"]
        self.assertEqual(target["input"]["valid_from"], fact["valid_from"])
        self.assertEqual(target["effective_end"], fact["valid_until"])
        self.assertIn(fact["id"], self.ids(self.memory.retrieve(fact["text"], exact_identifier=fact["id"])))
        self.time = "2026-10-03T00:00:00Z"
        self.assertNotIn(fact["id"], self.ids(self.memory.retrieve(fact["text"], exact_identifier=fact["id"])))

    def test_topics_and_members_use_the_same_temporal_view_as_facts(self):
        current = self.create(self.fact("current", "Course notes precise definitions current rule."))
        history = self.create(self.fact("history", "Course notes precise definitions historical snapshot."))
        self.qualify(current)
        self.qualify(history, "historical_only", quotes=[])
        topic = {"op": "topic", "id": "topic", "label": "Course notes precise definitions",
                 "description": "Directory for existing course-note records.", "supports": [current["id"], history["id"]]}
        members = [{"op": "membership", "id": "member-" + f["id"], "source_id": f["id"], "target_id": topic["id"]}
                   for f in (current, history)]
        self.append([topic, *members])
        self.append([self.review(topic["id"], "confirm", [self.cite(current), self.cite(history)]),
                     self.review(members[0]["id"], "confirm", [self.cite(current)]),
                     self.review(members[1]["id"], "confirm", [self.cite(history)])])
        for mode, expected in (("current", current), ("historical_records", history)):
            with self.subTest(mode=mode):
                result = self.memory.retrieve("Course notes precise definitions", retrieval_mode=mode)
                self.assertEqual(result["metrics"]["scoped_l1_scored"], 1)
                self.assertEqual(self.ids(result), {expected["id"]})
                route = next(r for r in result["routes"] if r["id"] == topic["id"])
                self.assertEqual(route["support"], 1)

    def test_mode_is_part_of_cache_identity(self):
        fact = self.create()
        self.qualify(fact, "historical_only", quotes=[])
        first = self.memory.retrieve(fact["text"], retrieval_mode="historical_records", awareness=True)
        self.assertTrue(first["known"])
        stale = self.memory.retrieve(fact["text"], retrieval_mode="current", retrieval_id=first["retrieval_id"])
        self.assertEqual(stale["reason"], "snapshot_changed")

    def test_reading_qualified_content_does_not_write_or_refresh_its_review(self):
        fact = self.create()
        self.qualify(fact)
        packet = self.memory.review_packet(fact["id"])
        before = {str(p.relative_to(self.root)): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in self.root.rglob("*") if p.is_file()}
        self.memory.retrieve(fact["text"], exact_identifier=fact["id"], awareness=True)
        self.memory.retrieve(fact["text"], exact_identifier=fact["id"], detail=True)
        after = {str(p.relative_to(self.root)): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in self.root.rglob("*") if p.is_file()}
        self.assertEqual(before, after)
        self.assertEqual(packet, self.memory.review_packet(fact["id"]))


if __name__ == "__main__":
    unittest.main()
