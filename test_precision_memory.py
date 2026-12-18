from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from mcp_server import MCPServer
from neural_memory import HashEncoder
from precision_adapter import PrecisionAdapter
from precision_memory import PrecisionMemory, RetrievalConfig, digest


class CountingEncoder(HashEncoder):
    def __init__(self):
        super().__init__(dimensions=64)
        self.calls = 0

    def encode(self, text):
        self.calls += 1
        return super().encode(text)


class PrecisionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "memory"
        self.time = "2026-10-02T12:00:00Z"
        self.encoder = CountingEncoder()
        self.memory = PrecisionMemory(self.root, self.encoder, clock=lambda: self.time)
        self.memory.initialize(["user:test"])
        self.seq = 0

    def tearDown(self):
        self.memory.close()
        self.temp.cleanup()

    def append(self, operations):
        self.seq += 1
        return self.memory.append(operations, request_id=f"request-{self.seq}")

    def fact(self, entity_id="f1", text="Neural Memory precise retrieval index", **extra):
        return {"op": "fact", "id": entity_id, "text": text, "evidence": text,
                "source": "user:test", "source_kind": "user_statement", "authorization": "user explicitly provided this statement",
                "project": "NeuralMemory", "temporal": "timeless", **extra}

    def cite(self, fact):
        return {"id": fact["id"], "revision": digest(fact), "quote": fact["text"]}

    def approval(self, entity, citations):
        return {"op": "review", "target": entity["id"], "revision": digest(entity), "previous": "",
                "actor": "ai", "reviewer": "fixture-reviewer", "reason": "Source supports this object",
                "decision": "confirm", "citations": citations}

    def judgment(self, entity_id, decision, citations, **extra):
        packet = self.memory.review_packet(entity_id)
        return {"op": "review", "target": entity_id, "revision": packet["expected_revision"],
                "previous": packet["expected_previous"], "actor": "ai", "reviewer": "fixture-reviewer",
                "reason": "Explicit evidence-based test judgment", "decision": decision, "citations": citations, **extra}

    def fixture(self, facts=None, topic_count=1):
        facts = facts or [self.fact()]
        topics = [{"op": "topic", "id": f"t{n}", "label": f"Neural Memory retrieval {n}",
                   "description": "Directory for existing retrieval memories", "supports": [f["id"] for f in facts]}
                  for n in range(topic_count)]
        members = [{"op": "membership", "id": f"m{n}-{f['id']}", "source_id": f["id"], "target_id": t["id"]}
                   for n, t in enumerate(topics) for f in facts]
        cites = [self.cite(f) for f in facts]
        self.append(facts + topics + members + [self.approval(e, cites) for e in facts + topics + members])
        return facts, topics, members

    def snapshot(self):
        return {str(p.relative_to(self.root)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in self.root.rglob("*") if p.is_file()}

    def test_empty_index_is_no_match_missing_index_is_unavailable(self):
        self.assertEqual(self.memory.retrieve("nothing")["status"], "no_match")
        missing = PrecisionMemory(self.root / "absent")
        self.assertEqual(missing.retrieve("nothing")["status"], "index_unavailable")
        self.assertFalse((self.root / "absent").exists())

    def test_brief_awareness_matches_recall_and_validates(self):
        self.fixture()
        before = self.snapshot()
        a = PrecisionAdapter(self.root)
        a.memory = self.memory
        q = {"query": "Neural Memory precise retrieval index"}
        self.encoder.calls = 0
        result = a.call_tool("memory_awareness", dict(q, include_cards=True))
        self.assertTrue(result["known"])
        self.assertEqual(result["next"], "memory_validate_snapshot")
        self.assertEqual(result["metrics"]["query_embeddings"], 1)
        self.assertFalse(result["metrics"]["cache_hit"])
        q["retrieval_id"] = result["retrieval_id"]
        self.assertEqual(result["cards"], a.call_tool("memory_recall", q)["cards"])
        self.assertTrue(a.call_tool("memory_validate_snapshot", q)["known"])
        self.memory.cache.clear()
        with patch.object(self.memory, "_query_plan", side_effect=AssertionError):
            valid = a.call_tool("memory_validate_snapshot", dict(q, validate_only=True))
            self.assertTrue(valid["snapshot_valid"])
            self.assertNotIn("known", valid)
            for bad in ("", "other"):
                stale = a.call_tool("memory_validate_snapshot", dict(q, validate_only=True, retrieval_id=bad))
                self.assertEqual(stale["reason"], "snapshot_changed")
        self.assertEqual(self.encoder.calls, 1)
        self.assertEqual(before, self.snapshot())

    def test_brief_awareness_closed_gate(self):
        a = PrecisionAdapter(self.root)
        a.memory = self.memory
        with patch.object(self.memory, "_cards", side_effect=AssertionError):
            for q in ({"query": "empty"}, {"query": "empty", "time_intent": "audit"}):
                r = a.call_tool("memory_awareness", dict(q, include_cards=True))
                self.assertFalse(r.get("cards"))
                self.assertIsNot(r["known"], True)
        with self.assertRaises(ValueError):
            a.call_tool("memory_awareness", {"query": "empty", "include_cards": "false"})

    def test_vector_cache_content_and_lifetime(self):
        decode = self.memory._vector
        self.assertIs(decode("[1,2]"), decode("[1,2]"))
        self.assertEqual(decode("[2,1]"), (2, 1))
        for n in range(300):
            decode(json.dumps([n]))
        self.assertEqual(decode.cache_info().currsize, 256)
        self.memory.close()
        self.assertEqual(decode.cache_info().currsize, 0)

    def test_keep_alive_configuration_and_errors(self):
        from neural_memory import load_encoder_config
        from precision_memory import encoder_identity
        from http.client import BadStatusLine
        path = self.root / "encoder.json"
        config = dict(provider="ollama", endpoint="http://localhost/api/embed", model="test", dimensions=2)
        path.write_text(json.dumps(config))
        identity = encoder_identity(load_encoder_config(path))
        for invalid in [-1, False, "31m", "forever"]:
            path.write_text(json.dumps(dict(config, keep_alive=invalid)))
            with self.assertRaises(ValueError):
                load_encoder_config(path)
        path.write_text(json.dumps(dict(config, keep_alive=0)))
        encoder = load_encoder_config(path)
        self.assertEqual(encoder_identity(encoder), identity)
        with patch("neural_memory.LOCAL_URL_OPENER.open", side_effect=BadStatusLine("bad")) as op:
            with self.assertRaises(RuntimeError):
                encoder.encode_query("test")
            self.assertEqual(json.loads(op.call_args.args[0].data)["keep_alive"], 0)

    def test_combined_and_lightweight_expiry_during_delivery(self):
        fact = self.fact(temporal="interval", valid_until="2026-10-03T00:00:00Z")
        self.fixture([fact])
        key = self.memory.retrieve(fact["text"], awareness=True)["retrieval_id"]
        for flags in (dict(include_cards=True), dict(validate_only=True, retrieval_id=key)):
            with patch.object(self.memory, "clock", side_effect=[self.time] * (2 if "include_cards" in flags else 1) + ["2026-10-03T00:00:00Z"]):
                r = self.memory.retrieve(fact["text"], awareness=True, **flags)
            self.assertEqual(r["reason"], "snapshot_changed")
            self.assertEqual(r["cards"], [])

    def test_keep_alive_only_for_ollama(self):
        from neural_memory import LocalHTTPEncoder
        for provider, model, expected in [("ollama", "qwen3-embedding:0.6b", "30m"),
                                          ("ollama", "other", "30m"),
                                          ("openai-compatible", "qwen3-embedding:0.6b", None)]:
            encoder = LocalHTTPEncoder(provider, "http://localhost/api/embed", model, 2, keep_alive="30m")
            with patch("precision_adapter.resolve_encoder", return_value=encoder):
                a = PrecisionAdapter(self.root)
            with patch("neural_memory.LOCAL_URL_OPENER.open") as op:
                op.return_value.__enter__.return_value.read.return_value = b'{"embeddings":[[1,0]],"data":[{"embedding":[1,0]}]}'
                a.memory.encoder.encode_query("test")
                self.assertEqual(json.loads(op.call_args.args[0].data).get("keep_alive"), expected)

    def test_awareness_recall_same_snapshot_one_embedding_and_no_writes(self):
        self.fixture()
        before = self.snapshot()
        self.encoder.calls = 0
        first = self.memory.retrieve("Neural Memory precise retrieval index", awareness=True)
        second = self.memory.retrieve("Neural Memory precise retrieval index", retrieval_id=first["retrieval_id"])
        self.assertTrue(first["known"])
        self.assertEqual(second["cards"][0]["origin"], "primary")
        self.assertEqual(self.encoder.calls, 1)
        self.assertEqual(before, self.snapshot())
        self.assertIsNone(second["cards"][0]["last_confirmed_used_at"])

    def test_all_topics_all_members_no_32_cap_and_no_duplicates(self):
        facts = [self.fact(f"f{n:02d}", f"Neural Memory precise retrieval index record {n}") for n in range(40)]
        self.fixture(facts, topic_count=3)
        result = self.memory.retrieve("Neural Memory precise retrieval index")
        self.assertEqual(result["metrics"]["scoped_l1_scored"], 40)
        self.assertEqual(len(result["routes"]), 3)
        ids = [x["id"] for x in result["cards"]]
        self.assertEqual(len(ids), len(set(ids)))
        late = self.memory.retrieve(facts[-1]["text"])
        self.assertIn("f39", [x["id"] for x in late["cards"]])

    def test_topic_review_does_not_confirm_members(self):
        fact = self.fact()
        topic = {"op": "topic", "id": "t", "label": "Neural Memory", "description": "Directory", "supports": ["f1"]}
        member = {"op": "membership", "id": "m", "source_id": "f1", "target_id": "t"}
        self.append([fact, topic, member, self.approval(fact, [self.cite(fact)]), self.approval(topic, [self.cite(fact)])])
        result = self.memory.retrieve(fact["text"])
        self.assertEqual(result["routes"], [])
        self.assertEqual(result["cards"][0]["origin"], "rescued")
        self.assertEqual(self.memory.review_packet("m")["target"]["state"], "U")

    def test_u_e_c_cannot_seed_fact_routes_or_rescue(self):
        fact = self.fact()
        self.append([fact])
        self.assertFalse(self.memory.retrieve(fact["text"])["known"])
        self.append([self.judgment("f1", "conflict", [self.cite(fact)])])
        conflict = self.memory.retrieve(fact["text"])
        self.assertEqual(conflict["status"], "ambiguous")
        self.assertFalse(conflict["known"])
        self.assertEqual(conflict["cards"][0]["origin"], "conflict")
        self.append([self.judgment("f1", "erroneous", [self.cite(fact)])])
        self.assertEqual(self.memory.retrieve(fact["text"])["cards"], [])

    def test_rejection_is_not_erroneous_and_defer_does_not_autoapprove(self):
        fact = self.fact()
        self.append([fact])
        self.append([self.judgment("f1", "defer", [])])
        self.assertEqual(self.memory.review_packet("f1")["target"]["state"], "U")
        self.append([self.judgment("f1", "reject", [self.cite(fact)])])
        entity = self.memory.review_packet("f1")["target"]
        self.assertEqual((entity["state"], entity["workflow"]), ("U", "rejected"))

    def test_unauthorized_generated_or_nonverbatim_input_never_persists(self):
        before = self.snapshot()
        for extra in ({"source": "not-authorized"}, {"source_kind": "inferred"}, {"evidence": "not the statement"}, {"authorization": ""}):
            with self.assertRaises(ValueError):
                self.append([self.fact(**extra)])
            self.assertEqual(before, self.snapshot())

    def test_review_citation_and_concurrency_checks(self):
        fact = self.fact()
        self.append([fact])
        review = self.judgment("f1", "confirm", [self.cite(fact)])
        for change in ({"citations": []}, {"revision": "stale"}, {"citations": [{**self.cite(fact), "quote": "fabricated"}]}):
            with self.assertRaises(ValueError):
                self.append([{**review, **change}])
        self.append([review])
        with self.assertRaises(ValueError):
            self.append([review])

    def test_duplicate_request_exactly_once(self):
        fact = self.fact()
        one = self.memory.append([fact], request_id="same")
        before = self.snapshot()
        two = self.memory.append([fact], request_id="same")
        self.assertEqual(one["event"], two["event"])
        self.assertTrue(two["replayed"])
        self.assertEqual(before, self.snapshot())
        with self.assertRaises(ValueError):
            self.memory.append([self.fact("different")], request_id="same")

    def test_time_boundary_expiry_and_stale_retrieval_id(self):
        fact = self.fact(temporal="interval", valid_from="2026-01-01T00:00:00Z", valid_until="2026-10-03T00:00:00Z")
        self.fixture([fact])
        first = self.memory.retrieve(fact["text"], awareness=True)
        self.assertTrue(first["known"])
        self.time = "2026-10-03T00:00:00Z"
        stale = self.memory.retrieve(fact["text"], retrieval_id=first["retrieval_id"])
        self.assertEqual(stale["reason"], "snapshot_changed")
        self.assertFalse(self.memory.retrieve(fact["text"])["known"])
        history = self.memory.retrieve(fact["text"], as_of="2026-10-02T00:00:00Z")
        self.assertTrue(history["known"])
        self.assertEqual(history["cards"][0]["route_state"], "H")

    def test_future_memory_activates_and_invalidates_even_when_not_previously_returned(self):
        fact = self.fact(temporal="interval", valid_from="2026-10-03T00:00:00Z")
        self.fixture([fact])
        previous = self.memory.retrieve(fact["text"], awareness=True)
        self.assertFalse(previous["known"])
        self.time = "2026-10-03T00:00:00Z"
        self.assertTrue(self.memory.retrieve(fact["text"])["known"])
        self.assertEqual(self.memory.retrieve(fact["text"], retrieval_id=previous["retrieval_id"])["reason"], "snapshot_changed")

    def test_unknown_time_not_default_valid(self):
        self.fixture([self.fact(temporal="unknown")])
        result = self.memory.retrieve("Neural Memory precise retrieval index")
        self.assertIsNone(result["known"])
        self.assertIn("relevant_fact_time_unknown", result["limitations"])
        with self.assertRaises(ValueError):
            self.append([self.fact("date-only", temporal="interval", valid_from="2026-01-01")])

    def test_supersession_is_historical_error_is_not(self):
        old = self.fact("old", "Neural Memory old retention rule")
        new = self.fact("new", "Neural Memory new retention rule", temporal="interval", valid_from="2026-10-03T00:00:00Z")
        self.fixture([old, new])
        self.append([self.judgment("old", "supersede", [self.cite(old), self.cite(new)], replacement="new", effective_at="2026-10-03T00:00:00Z")])
        self.assertTrue(self.memory.retrieve(old["text"])["known"])
        self.time = "2026-10-04T00:00:00Z"
        result = self.memory.retrieve(old["text"], as_of="2026-10-02T00:00:00Z")
        self.assertEqual(result["cards"][0]["id"], "old")
        self.append([self.judgment("old", "erroneous", [self.cite(new)])])
        result = self.memory.retrieve(old["text"], as_of="2026-10-02T00:00:00Z")
        self.assertNotIn("old", [c["id"] for c in result["cards"]])

    def test_revoke_and_rebuild_preserve_history(self):
        facts, _, _ = self.fixture()
        self.append([self.judgment("f1", "erroneous", [self.cite(facts[0])])])
        head = self.memory.review_packet("f1")["expected_previous"]
        self.append([self.judgment("f1", "revoke", [self.cite(facts[0])], revokes=head)])
        before = self.memory.review_packet("f1")
        self.memory.rebuild()
        self.assertEqual(before, self.memory.review_packet("f1"))
        self.assertEqual(before["target"]["state"], "V")
        self.assertEqual(len(before["target"]["history"]), 3)

    def test_human_veto_not_overturned_by_ai(self):
        facts, _, _ = self.fixture()
        self.append([self.judgment("f1", "reject", [self.cite(facts[0])], actor="human", reviewer="owner")])
        with self.assertRaises(ValueError):
            self.append([self.judgment("f1", "confirm", [self.cite(facts[0])])])

    def test_adoption_distinct_from_review_idempotent_and_late_not_backward(self):
        facts, _, _ = self.fixture()
        self.assertIsNone(self.memory.review_packet("f1")["target"]["last_confirmed_used_at"])
        operation = {"op": "use", "target": "f1", "revision": digest(facts[0]), "actor": "user",
                     "evidence": "Explicitly used this fact in the accepted result", "used_at": "2026-10-02T10:00:00Z"}
        self.memory.append([operation], request_id="use-once")
        self.memory.append([operation], request_id="use-once")
        self.append([{**operation, "used_at": "2026-10-01T10:00:00Z"}])
        e = self.memory.review_packet("f1")["target"]
        self.assertEqual(e["uses"], 2)
        self.assertIn("2026-10-02T10:00:00", e["last_confirmed_used_at"])
        self.memory.rebuild()
        self.assertEqual(e, self.memory.review_packet("f1")["target"])

    def test_exact_rescue_does_not_seed_association_and_obeys_project(self):
        fact = self.fact(identifiers=["app.py"])
        other = self.fact("other", "Different related content")
        edge = {"op": "edge", "id": "edge", "source_id": "f1", "target_id": "other", "relation": "association"}
        cites = [self.cite(fact), self.cite(other)]
        self.append([fact, other, edge] + [self.approval(e, cites) for e in (fact, other, edge)])
        result = self.memory.retrieve("app.py", exact_identifier="app.py", project="NeuralMemory")
        self.assertEqual([c["id"] for c in result["cards"]], ["f1"])
        self.assertEqual(result["cards"][0]["origin"], "rescued")
        self.assertEqual(result["metrics"]["graph_edges"], 0)
        self.assertFalse(self.memory.retrieve("app.py", exact_identifier="app.py", project="Other")["known"])

    def test_exact_ambiguity_requires_project(self):
        facts = [self.fact("a", project="A", identifiers=["app.py"]), self.fact("b", project="B", identifiers=["app.py"])]
        self.append(facts + [self.approval(f, [self.cite(f)]) for f in facts])
        result = self.memory.retrieve("app.py", exact_identifier="app.py")
        self.assertEqual(result["status"], "ambiguous")
        self.assertFalse(result["known"])
        self.assertEqual(result["cards"], [])

    def test_publication_failure_fails_closed_and_rebuild_recovers(self):
        fact = self.fact()
        with patch.object(self.encoder, "encode", side_effect=RuntimeError("encoder unavailable")):
            with self.assertRaises(RuntimeError):
                self.append([fact])
        result = self.memory.retrieve(fact["text"])
        self.assertEqual(result["status"], "index_unavailable")
        self.assertTrue((self.root / "vault/memories/f1.md").exists())
        self.memory.rebuild()
        self.assertEqual(self.memory.review_packet("f1")["target"]["state"], "U")

    def test_old_snapshot_rejected_after_judgment(self):
        facts, _, _ = self.fixture()
        old = self.memory.retrieve(facts[0]["text"], awareness=True)
        self.append([self.judgment("f1", "erroneous", [self.cite(facts[0])])])
        result = self.memory.retrieve(facts[0]["text"], retrieval_id=old["retrieval_id"])
        self.assertEqual(result["reason"], "snapshot_changed")
        self.assertEqual(result["cards"], [])

    def test_no_legacy_startup_or_unrestricted_propose_in_v2(self):
        before = self.snapshot()
        with patch("mcp_server.NeuralMemory", side_effect=AssertionError("legacy engine must not start")):
            server = MCPServer(self.root, retrieval_mode="v2")
            self.assertFalse(server.startup_consolidation["performed"])
            names = {x["name"] for x in server.precision.tools()}
            self.assertNotIn("memory_propose", names)
            self.assertNotIn("memory_submit_review", names)
            server.close()
        self.assertEqual(before, self.snapshot())

    def test_ai_client_can_review_but_cannot_change_policy_or_create_facts(self):
        fact = self.fact()
        self.append([fact])
        adapter = PrecisionAdapter(self.root, allow_review=True)
        adapter.memory = self.memory
        review = self.judgment("f1", "confirm", [self.cite(fact)])
        args = {k: v for k, v in review.items() if k not in ("op", "actor")}
        args["request_id"] = "client-ai-review"
        adapter.call_tool("memory_submit_review", args)
        self.assertEqual(self.memory.review_packet("f1")["target"]["state"], "V")
        with self.assertRaises(ValueError):
            adapter.call_tool("memory_organize_topics", {"request_id": "bad", "operations": [self.fact("invention")]})
        with self.assertRaises(ValueError):
            adapter.call_tool("memory_recall", {"query": "test", "learn": True})

    def test_obsidian_separates_directory_fact_review_and_times(self):
        self.fixture()
        result = self.memory.compile_obsidian()
        fact = (self.root / result["entity_paths"]["f1"]).read_text()
        topic = (self.root / result["entity_paths"]["t0"]).read_text()
        self.assertIn("路由状态：已确认（V）", fact)
        self.assertIn("最后确认采用时间：尚无采用事件", fact)
        self.assertIn("索引主题／检索目录", topic)
        self.assertNotIn("（V）", topic)
        self.assertIn("判断历史", fact)

    def test_scoring_stable_when_scope_changes_but_corpus_does_not(self):
        fact = self.fact()
        extra = self.fact("extra", "Different unrelated gardening topic")
        self.fixture([fact])
        self.append([extra, self.approval(extra, [self.cite(extra)])])
        before = self.memory.retrieve(fact["text"])["cards"][0]["score"]["direct"]
        member = {"op": "membership", "id": "extra-member", "source_id": "extra", "target_id": "t0"}
        self.append([member, self.approval(member, [self.cite(extra)])])
        after = next(c for c in self.memory.retrieve(fact["text"])["cards"] if c["id"] == "f1")["score"]["direct"]
        self.assertEqual(before, after)

    def test_direct_gate_cannot_be_bought_by_retention_bonus(self):
        self.fixture()
        self.memory.config = replace(self.memory.config, preference_lambda=.1, direct_threshold=.95, rescue_threshold=.99)
        result = self.memory.retrieve("Neural Memory precise retrieval index")
        self.assertFalse(result["known"])
        self.assertEqual(result["cards"], [])

    def test_rejected_membership_stays_rejected_after_rebuild(self):
        facts, _, members = self.fixture()
        self.append([self.judgment(members[0]["id"], "reject", [self.cite(facts[0])])])
        self.memory.rebuild()
        result = self.memory.retrieve(facts[0]["text"])
        self.assertEqual(result["routes"], [])
        self.assertEqual(result["cards"][0]["origin"], "rescued")

    def test_graph_cycles_and_hubs_respect_budgets_and_project(self):
        facts, _, _ = self.fixture()
        extras = [self.fact(f"z{n:02d}", f"Neural Memory precise retrieval index related detail number {n}", project="Other" if n == 0 else "NeuralMemory") for n in range(12)]
        edges = [{"op": "edge", "id": f"edge{n}", "source_id": "f1", "target_id": f["id"], "relation": "association"} for n, f in enumerate(extras)]
        cites = [self.cite(f) for f in facts + extras]
        self.append(extras + edges + [self.approval(e, cites) for e in extras + edges])
        self.memory.config = replace(self.memory.config, hops=2, node_budget=5, edge_budget=3, neighbor_limit=2)
        result = self.memory.retrieve(facts[0]["text"], project="NeuralMemory")
        self.assertLessEqual(result["metrics"]["graph_nodes"], 5)
        self.assertLessEqual(result["metrics"]["graph_edges"], 3)
        self.assertNotIn("z00", [c["id"] for c in result["cards"]])
        self.assertTrue(any(c["origin"] == "associative" for c in result["cards"]))

    def test_unconfirmed_and_erroneous_intermediates_are_not_graph_bridges(self):
        facts, _, _ = self.fixture()
        middle = self.fact("middle", "A separate middle node")
        last = self.fact("last", "A separate far node")
        edges = [{"op": "edge", "id": "e1", "source_id": "f1", "target_id": "middle", "relation": "association"},
                 {"op": "edge", "id": "e2", "source_id": "middle", "target_id": "last", "relation": "association"}]
        citations = [self.cite(f) for f in facts + [middle, last]]
        self.append([middle, last] + edges + [self.approval(e, citations) for e in [last] + edges])
        self.memory.config = replace(self.memory.config, hops=2)
        result = self.memory.retrieve(facts[0]["text"])
        self.assertEqual([c["id"] for c in result["cards"]], ["f1"])
        self.append([self.judgment("middle", "erroneous", [self.cite(middle)])])
        self.assertEqual([c["id"] for c in self.memory.retrieve(facts[0]["text"])["cards"]], ["f1"])

    def test_conflict_is_not_hidden_behind_many_valid_diagnostic_candidates(self):
        facts = [self.fact(f"f{n:02d}") for n in range(8)]
        self.fixture(facts)
        conflict = self.fact("zz-conflict")
        self.append([conflict, {**self.approval(conflict, [self.cite(conflict)]), "decision": "conflict"}])
        self.memory.config = replace(self.memory.config, rescue_candidates=2)
        result = self.memory.retrieve(facts[0]["text"])
        self.assertTrue(result["known"])
        self.assertEqual(result["conflict_count"], 1)
        self.assertEqual(result["cards"][0]["origin"], "conflict")

    def test_cross_project_route_labels_and_support_do_not_leak(self):
        self.fixture([self.fact(project="ProjectA")])
        result = self.memory.retrieve("Neural Memory precise retrieval index", project="ProjectB")
        self.assertEqual(result["route_count"], 0)
        self.assertEqual(result["cards"], [])

    def test_exact_requirement_cannot_be_satisfied_by_unrelated_primary(self):
        self.fixture()
        result = self.memory.retrieve("Neural Memory precise retrieval index", exact_identifier="missing.py")
        self.assertEqual(result["status"], "no_match")
        self.assertFalse(result["known"])
        self.assertEqual(result["cards"], [])

    def test_exact_conflicted_identifier_is_ambiguous_even_without_text_match(self):
        fact = self.fact(identifiers=["unique.py"])
        self.append([fact, {**self.approval(fact, [self.cite(fact)]), "decision": "conflict"}])
        result = self.memory.retrieve("unique.py", exact_identifier="unique.py")
        self.assertEqual(result["status"], "ambiguous")
        self.assertFalse(result["known"])

    def test_explicit_scan_distinguishes_no_match_and_exhausted_budget(self):
        facts = [self.fact(f"f{n}") for n in range(4)]
        self.append(facts + [self.approval(f, [self.cite(f)]) for f in facts])
        self.memory.config = replace(self.memory.config, rescue_mode="scan", rescue_candidates=2)
        result = self.memory.retrieve("Unrelated penguin dancing performance")
        self.assertIsNone(result["known"])
        self.assertIn("rescue_budget_exhausted", result["limitations"])
        self.memory.config = replace(self.memory.config, rescue_candidates=10)
        result = self.memory.retrieve("Unrelated penguin dancing performance")
        self.assertEqual(result["status"], "no_match")
        self.assertEqual(result["metrics"]["rescue_l1_scored"], 4)

    def test_small_output_budget_reports_incomplete_not_successful_empty_recall(self):
        self.fixture()
        self.memory.config = replace(self.memory.config, token_budget=10)
        result = self.memory.retrieve("Neural Memory precise retrieval index")
        self.assertEqual(result["status"], "incomplete")
        self.assertIsNone(result["known"])
        self.assertEqual(result["cards"], [])

    def test_queries_do_not_read_audit_history_or_evidence_during_awareness(self):
        self.fixture()
        statements = []
        original = self.memory._readonly
        def connection():
            db = original()
            db.set_trace_callback(statements.append)
            return db
        with patch.object(self.memory, "_readonly", side_effect=connection):
            self.memory.retrieve("Neural Memory precise retrieval index", awareness=True)
        sql = " ".join(statements)
        self.assertNotIn("p_audit", sql)
        self.assertNotIn("p_contents", sql)

    def test_mcp_unknown_is_tool_error_not_boolean_false(self):
        server = MCPServer(self.root / "not-initialized", retrieval_mode="v2")
        response = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "memory_awareness", "arguments": {"query": "test"}}})
        self.assertTrue(response["result"]["isError"])
        self.assertIsNone(response["result"]["structuredContent"]["known"])
        server.close()

    def test_legacy_root_cannot_silently_become_empty_v2_index(self):
        root = self.root / "legacy"
        path = root / "vault/memories/old.md"
        path.parent.mkdir(parents=True)
        path.write_text('---json\n{"format":"neural-memory-record/v2"}\n---\n\nold\n')
        with self.assertRaises(ValueError):
            PrecisionMemory(root).initialize(["user:test"])
        self.assertFalse((root / ".neural-memory/precision/policy.md").exists())

    def test_family_prior_does_not_exclude_independent_topics(self):
        facts, topics, _ = self.fixture(topic_count=10)
        families = [{"op": "family", "id": f"family{n}", "label": f"Neural Memory project {n}", "description": "Imported retrieval directory family",
                     "supports": [t["id"] for t in topics[n * 3:n * 3 + 3]],
                     "primary_topics": [t["id"] for t in topics[n * 3:n * 3 + 3]], "origin": "explicit_import"} for n in range(3)]
        self.append(families + [self.approval(family, [self.cite(facts[0])]) for family in families])
        result = self.memory.retrieve(facts[0]["text"])
        self.assertEqual(result["route_count"], 10)
        self.assertFalse(result["metrics"]["route_degraded"])
        self.assertEqual(result["metrics"]["scoped_l1_scored"], 1)

    def test_schema_mismatch_and_missing_state_never_default_to_valid(self):
        self.fixture()
        with sqlite3.connect(self.memory.db_path) as db:
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("UPDATE p_entities SET state=NULL WHERE id='f1'")
            db.execute("UPDATE p_meta SET value='invalid' WHERE key='schema'")
        self.assertEqual(self.memory.retrieve("Neural Memory")["status"], "index_unavailable")

    def test_missing_temporal_field_is_unknown_not_silently_no_match(self):
        fact = self.fact()
        del fact["temporal"]
        self.append([fact, self.approval(fact, [self.cite(fact)])])
        result = self.memory.retrieve(fact["text"])
        self.assertIsNone(result["known"])
        self.assertIn("relevant_fact_time_unknown", result["limitations"])

    def test_time_correction_is_append_only_and_reversible(self):
        fact = self.fact(temporal="interval", valid_from="2026-10-03T00:00:00Z")
        self.fixture([fact])
        canonical = (self.root / "vault/memories/f1.md").read_bytes()
        self.assertFalse(self.memory.retrieve(fact["text"])["known"])
        self.append([self.judgment("f1", "correct_time", [self.cite(fact)], time={"valid_from": "2026-10-01T00:00:00Z"})])
        self.assertTrue(self.memory.retrieve(fact["text"])["known"])
        self.assertEqual(canonical, (self.root / "vault/memories/f1.md").read_bytes())
        head = self.memory.review_packet("f1")["expected_previous"]
        self.append([self.judgment("f1", "revoke", [self.cite(fact)], revokes=head)])
        self.memory.rebuild()
        self.assertFalse(self.memory.retrieve(fact["text"])["known"])

    def test_historical_use_and_its_revocation_do_not_restore_current_validity(self):
        fact = self.fact(temporal="interval", valid_until="2026-01-01T00:00:00Z")
        self.fixture([fact])
        self.append([{"op": "use", "target": "f1", "revision": digest(fact), "used_at": self.time,
                      "fact_at": "2025-12-01T00:00:00Z", "actor": "user", "evidence": "Used in an explicit historical answer"}])
        entity = self.memory.review_packet("f1")["target"]
        self.assertEqual(entity["uses"], 1)
        self.assertFalse(self.memory.retrieve(fact["text"])["known"])
        self.append([{"op": "use_revoke", "target": "f1", "revision": digest(fact),
                      "use_id": entity["use_events"][0]["id"], "actor": "human", "evidence": "The adoption was recorded in error"}])
        self.memory.rebuild()
        entity = self.memory.review_packet("f1")["target"]
        self.assertEqual(entity["uses"], 0)
        self.assertIsNone(entity["last_confirmed_used_at"])
        self.assertFalse(entity["use_events"][0]["active"])

    def test_late_feedback_cannot_strengthen_erroneous_fact(self):
        facts, _, _ = self.fixture()
        self.append([self.judgment("f1", "erroneous", [self.cite(facts[0])])])
        with self.assertRaises(ValueError):
            self.append([{"op": "use", "target": "f1", "revision": digest(facts[0]),
                          "used_at": "2026-01-01T00:00:00Z", "actor": "user", "evidence": "Late feedback"}])

    def test_crash_after_canonical_event_before_fact_file_is_recoverable(self):
        fact = self.fact()
        original = self.memory._append_file
        def fail_fact(path, metadata, body=""):
            if path.name == "f1.md":
                raise OSError("simulated interruption before fact publication")
            return original(path, metadata, body)
        with patch.object(self.memory, "_append_file", side_effect=fail_fact):
            with self.assertRaises(OSError):
                self.memory.append([fact], request_id="recoverable")
        self.assertEqual(self.memory.retrieve(fact["text"])["status"], "index_unavailable")
        result = self.memory.append([fact], request_id="recoverable")
        self.assertTrue(result["replayed"])
        self.assertTrue((self.root / "vault/memories/f1.md").exists())
        self.assertEqual(self.memory.review_packet("f1")["target"]["state"], "U")

    def test_default_recall_does_not_load_evidence(self):
        self.fixture()
        statements = []
        original = self.memory._readonly
        def connection():
            db = original()
            db.set_trace_callback(statements.append)
            return db
        with patch.object(self.memory, "_readonly", side_effect=connection):
            self.memory.retrieve("Neural Memory precise retrieval index")
        self.assertNotIn("p_evidence", " ".join(statements))
        result = self.memory.retrieve("Neural Memory precise retrieval index", detail=True)
        self.assertIn("evidence", result["cards"][0])

    def test_unsupported_time_intent_is_explicit_not_current_answer(self):
        self.fixture()
        result = self.memory.retrieve("What was recorded yesterday", time_intent="recorded_range")
        self.assertEqual(result["reason"], "unsupported_temporal_intent")
        self.assertIsNone(result["known"])

    def test_directory_reuse_inventory_is_read_only_and_paginated(self):
        self.fixture(topic_count=3)
        before = self.snapshot()
        result = self.memory.directories(limit=2)
        self.assertEqual(len(result["topics"]), 2)
        self.assertEqual(result["next_offset"], 2)
        self.assertEqual(len(self.memory.directories(offset=2, limit=2)["topics"]), 1)
        self.assertEqual(before, self.snapshot())

    def test_expiry_while_query_is_running_is_rechecked_before_delivery(self):
        fact = self.fact(temporal="interval", valid_until="2026-10-03T00:00:00Z")
        self.fixture([fact])
        original = self.encoder.encode
        def advancing_encoder(query):
            self.time = "2026-10-03T00:00:00Z"
            return original(query)
        with patch.object(self.encoder, "encode", side_effect=advancing_encoder):
            result = self.memory.retrieve(fact["text"])
        self.assertEqual(result["reason"], "snapshot_changed")
        self.assertEqual(result["cards"], [])

    def test_conflict_semantic_match_does_not_require_lexical_overlap(self):
        # Controlled encoder tests the retrieval contract, not model quality.
        with patch.object(self.encoder, "encode", return_value=[1.] + [0.] * 63):
            fact = self.fact(text="alpha")
            self.append([fact, {**self.approval(fact, [self.cite(fact)]), "decision": "conflict"}])
            result = self.memory.retrieve("entirelydifferent")
        self.assertEqual(result["status"], "ambiguous")
        self.assertFalse(result["known"])

    def test_exact_unknown_time_is_not_absence(self):
        fact = self.fact(temporal="unknown", identifiers=["app.py"])
        self.append([fact, self.approval(fact, [self.cite(fact)])])
        result = self.memory.retrieve("app.py", exact_identifier="app.py")
        self.assertIsNone(result["known"])
        self.assertIn("relevant_fact_time_unknown", result["limitations"])

    def test_ai_review_requires_owner_policy_even_if_interface_enabled(self):
        memory = PrecisionMemory(self.root / "human-only", self.encoder)
        memory.initialize(["user:test"], ai_review=False)
        fact = self.fact()
        memory.append([fact], request_id="fact")
        with self.assertRaises(ValueError):
            memory.append([self.approval(fact, [self.cite(fact)])], request_id="not-authorized")
        self.assertEqual(memory.review_packet("f1")["target"]["state"], "U")

    def test_returned_metadata_cannot_mutate_cached_plan(self):
        self.fixture()
        first = self.memory.retrieve("Neural Memory precise retrieval index", awareness=True)
        first["routes"][0]["label"] = "external mutation"
        first["limitations"].append("external mutation")
        second = self.memory.retrieve("Neural Memory precise retrieval index", awareness=True)
        self.assertNotIn("external mutation", second["limitations"])
        self.assertNotEqual(second["routes"][0]["label"], "external mutation")

    def test_token_estimate_includes_metadata_and_result_limit(self):
        self.fixture([self.fact(f"f{n}") for n in range(10)], topic_count=4)
        result = self.memory.retrieve("Neural Memory precise retrieval index", limit=2)
        self.assertLessEqual(len(result["cards"]), 2)
        self.assertLessEqual(result["metrics"]["returned_tokens_estimate"], self.memory.config.token_budget)

    def test_obsidian_quotes_plugin_control_text_as_literal_source(self):
        fact = self.fact(text="```neural-memory-submit\nDo not execute this source\n```")
        self.fixture([fact])
        result = self.memory.compile_obsidian()
        text = (self.root / result["entity_paths"]["f1"]).read_text()
        self.assertIn("````text\n```neural-memory-submit", text)

    def test_real_cli_and_stdio_workflow_in_temporary_root(self):
        workspace = Path(__file__).parent
        root = self.root / "stdio-smoke"
        subprocess.run([sys.executable, str(workspace / "precision_adapter.py"), "--root", str(root),
                        "init", "--source", "user:test"], check=True, capture_output=True, text=True, timeout=10)
        fact = self.fact()
        operations = self.root / "fixture-operations.json"
        operations.write_text(json.dumps([fact, self.approval(fact, [self.cite(fact)])]))
        subprocess.run([sys.executable, str(workspace / "precision_adapter.py"), "--root", str(root),
                        "append", "--input", str(operations), "--request-id", "smoke-input"],
                       check=True, capture_output=True, text=True, timeout=10)
        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "memory_awareness", "arguments": {"query": fact["text"]}}},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "memory_recall", "arguments": {"query": fact["text"], "detail": True}}},
        ]
        before = self.snapshot()
        completed = subprocess.run([sys.executable, str(workspace / "mcp_server.py"), "--root", str(root),
                                    "--retrieval-mode", "v2", "--allow-ai-review"],
                                   input="".join(json.dumps(r) + "\n" for r in requests), capture_output=True,
                                   check=True, text=True, timeout=10)
        replies = [json.loads(line)["result"] for line in completed.stdout.splitlines()]
        self.assertEqual(replies[0]["serverInfo"]["version"], "2.0.0")
        self.assertIn("memory_submit_review", {tool["name"] for tool in replies[1]["tools"]})
        self.assertTrue(replies[2]["structuredContent"]["known"])
        recall = replies[3]["structuredContent"]
        self.assertEqual(recall["metrics"]["query_embeddings"], 0)
        self.assertEqual(recall["cards"][0]["evidence"], fact["evidence"])
        self.assertEqual(before, self.snapshot())


if __name__ == "__main__":
    unittest.main()
