"""Frozen scoring profiles affect relevance, never factual eligibility."""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from precision_memory import PrecisionMemory, RetrievalConfig, digest


class ControlledEncoder:
    """A fixed cosine fixture; no model calls or holdout-specific text rules."""
    name = "controlled-profile-test"
    dimensions = 2

    def encode(self, text):
        similarity = .277 if "[low]" in text else 1.0
        return [similarity, math.sqrt(1 - similarity * similarity)]


class ScoringProfileTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        # Lexical-dominant scoring deliberately makes the unqualified low-
        # semantic candidate exceed all total-score gates. Only the separately
        # configured semantic floor can stop it in these path tests.
        self.config = RetrievalConfig(semantic_weight=0, bm25_weight=.85, lexical_weight=.15,
                                      semantic_floor=.60, direct_threshold=.20, rescue_threshold=.30,
                                      association_threshold=.20)
        self.memory = PrecisionMemory(self.root, ControlledEncoder(), self.config,
                                      clock=lambda: "2026-10-02T12:00:00Z")
        self.memory.initialize(["user:test"])
        self.sequence = 0

    def tearDown(self):
        self.memory.close()
        self.temp.cleanup()

    def append(self, operations):
        self.sequence += 1
        return self.memory.append(operations, request_id=f"profile-{self.sequence}")

    def fact(self, entity_id="f1", text="shared memory rule [low]", **extra):
        return {"op": "fact", "id": entity_id, "text": text, "evidence": text,
                "source": "user:test", "source_kind": "user_statement", "authorization": "The user supplied the exact statement.",
                "project": "Scoring", "temporal": "timeless", **extra}

    def review(self, entity_id, decision, cited, **extra):
        packet = self.memory.review_packet(entity_id)
        operation = {"op": "review", "target": entity_id, "revision": packet["expected_revision"],
                     "previous": packet["expected_previous"], "actor": "ai", "reviewer": "profile-test",
                     "decision": decision, "reason": "The source directly supports the test object.",
                     "citations": [{"id": f["id"], "revision": digest(f), "quote": f["text"]} for f in cited], **extra}
        if decision == "confirm" and packet["target"]["kind"] in ("membership", "edge"):
            operation["expected_scope_versions"] = packet["expected_scope_versions"]
        return operation

    def create(self, fact=None, *, confirmed=True):
        fact = fact or self.fact()
        self.append([fact])
        if confirmed:
            self.append([self.review(fact["id"], "confirm", [fact])])
        return fact

    def add_topic(self, fact):
        topic = {"op": "topic", "id": "topic", "label": "shared memory rule",
                 "description": "Directory for existing memory rules.", "supports": [fact["id"]]}
        member = {"op": "membership", "id": "member", "source_id": fact["id"], "target_id": "topic"}
        self.append([topic, member])
        self.append([self.review("topic", "confirm", [fact]), self.review("member", "confirm", [fact])])

    def origins(self, result):
        return {c["id"]: c["origin"] for c in result.get("cards", []) if c["origin"] != "conflict"}

    def query(self, **kwargs):
        return self.memory.retrieve("shared memory rule", **kwargs)

    def test_experimental_defaults_remain_unchanged(self):
        config = RetrievalConfig()
        self.assertEqual((config.semantic_weight, config.bm25_weight, config.lexical_weight), (.45, .45, .10))
        self.assertEqual(config.semantic_floor, 0)
        self.assertEqual((config.direct_threshold, config.rescue_threshold), (.30, .43))

    def test_frozen_qwen_profile_loads_without_retuning(self):
        path = Path(__file__).with_name("precision-qwen3-0.6b.json")
        config = RetrievalConfig(**json.loads(path.read_text()))
        self.assertEqual((config.semantic_weight, config.bm25_weight, config.lexical_weight), (.85, .10, .05))
        self.assertEqual((config.semantic_floor, config.direct_threshold, config.rescue_threshold,
                          config.association_threshold), (.60, .60, .68, .60))

    def test_invalid_weights_and_semantic_floors_are_rejected(self):
        bad_weights = [(-.1, .9, .2), (1.1, 0, -.1), (.4, .4, .1), (math.nan, .45, .1),
                       (math.inf, 0, 0), (.45, -math.inf, .55)]
        for weights in bad_weights:
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                RetrievalConfig(semantic_weight=weights[0], bm25_weight=weights[1], lexical_weight=weights[2])
        for floor in (-.01, 1.01, math.nan, math.inf, -math.inf):
            with self.subTest(floor=floor), self.assertRaises(ValueError):
                RetrievalConfig(semantic_floor=floor)

    def test_score_uses_the_explicit_profile_weights(self):
        self.memory.config = RetrievalConfig(**json.loads(Path(__file__).with_name("precision-qwen3-0.6b.json").read_text()))
        row = {"tf": json.dumps({"zh2:什么": 10}), "vector": json.dumps([.277, math.sqrt(1 - .277 ** 2)])}
        score = self.memory._score({"zh2:什么", "zh2:序号"}, [1, 0], row,
                                   {"n": 1000, "df": {"zh2:什么": 1}, "avgdl": 10})
        self.assertAlmostEqual(score["direct"], .85 * score["vector"] + .10 * score["bm25"] + .05 * score["lexical"])
        self.assertAlmostEqual(score["vector"], .277)
        self.assertGreater(score["bm25"], .5)
        self.assertFalse(self.memory._passes(score, self.memory.config.direct_threshold))

    def test_total_score_cannot_buy_semantic_floor_and_boundaries_are_inclusive(self):
        self.assertFalse(self.memory._passes({"direct": 1.0, "vector": .599999}, .20))
        self.assertTrue(self.memory._passes({"direct": .20, "vector": .60}, .20))
        self.assertFalse(self.memory._passes({"direct": .199999, "vector": 1.0}, .20))

    def test_primary_and_fallback_both_enforce_semantic_floor(self):
        fact = self.create()
        self.add_topic(fact)
        result = self.query()
        self.assertEqual(result["metrics"]["scoped_l1_scored"], 1)
        self.assertNotIn(fact["id"], self.origins(result))
        self.memory.config = replace(self.memory.config, semantic_floor=0)
        comparison = self.query()
        self.assertEqual(self.origins(comparison).get(fact["id"]), "primary")
        self.assertGreater(comparison["cards"][0]["score"]["direct"], self.config.direct_threshold)

    def test_indexed_rescue_also_enforces_semantic_floor(self):
        fact = self.create()
        result = self.query()
        self.assertEqual(result["routes"], [])
        self.assertGreater(result["metrics"]["rescue_l1_scored"], 0)
        self.assertNotIn(fact["id"], self.origins(result))
        self.memory.config = replace(self.memory.config, semantic_floor=0)
        comparison = self.query()
        self.assertEqual(self.origins(comparison).get(fact["id"]), "rescued")
        self.assertGreater(comparison["cards"][0]["score"]["direct"], self.config.rescue_threshold)

    def test_association_enforces_floor_after_a_valid_primary_seed(self):
        seed = self.create(self.fact("seed", "shared memory rule [high]"))
        neighbor = self.create(self.fact("neighbor", "shared memory supporting example [low]"))
        self.add_topic(seed)
        edge = {"op": "edge", "id": "edge", "source_id": seed["id"], "target_id": neighbor["id"], "relation": "association"}
        self.append([edge])
        self.append([self.review("edge", "confirm", [seed, neighbor])])
        result = self.query()
        self.assertEqual(self.origins(result).get("seed"), "primary")
        self.assertNotIn("neighbor", self.origins(result))
        self.memory.config = replace(self.memory.config, semantic_floor=0)
        comparison = self.query()
        self.assertEqual(self.origins(comparison).get("neighbor"), "associative")

    def test_exact_identifier_bypasses_relevance_floor_only_for_eligible_fact(self):
        fact = self.create()
        self.memory.config = RetrievalConfig(**json.loads(Path(__file__).with_name("precision-qwen3-0.6b.json").read_text()))
        result = self.query(exact_identifier=fact["id"])
        self.assertTrue(result["known"])
        self.assertEqual(self.origins(result).get(fact["id"]), "rescued")
        self.assertEqual(result["fallback_reason"], "exact_identifier")
        self.assertLess(result["cards"][0]["score"]["vector"], self.memory.config.semantic_floor)
        wrong_scope = self.query(exact_identifier=fact["id"], project="AnotherProject")
        self.assertNotIn(fact["id"], self.origins(wrong_scope))

    def test_exact_identifier_never_bypasses_state_or_time_qualification(self):
        for label, options, decision, confirmed in (
                ("pending", {}, None, False), ("erroneous", {}, "erroneous", True),
                ("conflicted", {}, "conflict", True), ("unknown-time", {"temporal": "unknown"}, None, True),
                ("future", {"temporal": "interval", "valid_from": "2026-10-03T00:00:00Z"}, None, True),
                ("expired", {"temporal": "interval", "valid_until": "2026-10-01T00:00:00Z"}, None, True)):
            with self.subTest(label=label):
                fact = self.create(self.fact(label, **options), confirmed=confirmed)
                if decision:
                    self.append([self.review(label, decision, [fact])])
                result = self.query(exact_identifier=label)
                self.assertNotIn(label, self.origins(result))
                self.assertIsNot(result["known"], True)

    def test_profile_change_invalidates_retrieval_snapshot_not_canonical_state(self):
        self.create()
        self.memory.config = replace(self.memory.config, semantic_floor=0)
        first = self.query(awareness=True)
        self.assertTrue(first["known"])
        generation = first["generation"]
        self.memory.config = replace(self.memory.config, semantic_floor=.60)
        stale = self.query(retrieval_id=first["retrieval_id"])
        self.assertEqual(stale["reason"], "snapshot_changed")
        current = self.query()
        self.assertEqual(current["generation"], generation)
        self.assertIsNot(current["known"], True)


if __name__ == "__main__":
    unittest.main()
