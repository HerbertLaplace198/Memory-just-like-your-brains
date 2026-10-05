from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from neural_memory import HashEncoder

from precision_acceptance import canonical_markdown_hashes, evaluate, main, normalize_cases


class FakeMemory:
    def __init__(self, aware=None, recalled=None):
        self.root = Path("/unused-acceptance-fixture")
        self.encoder = HashEncoder(64)
        self.calls = []
        self.aware = aware if aware is not None else {
            "known": True, "status": "known", "retrieval_id": "snapshot-1"}
        self.recalled = recalled if recalled is not None else {
            "known": True, "status": "known", "metrics": {"query_embeddings": 0},
            "cards": [{"id": "f1", "origin": "primary", "route_state": "V", "text": "current instruction"}]}

    def retrieve(self, query, **options):
        self.calls.append((query, options))
        return self.aware if options.get("awareness") else self.recalled


class PrecisionAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.case = {"name": "fixture", "query": "current instruction", "known": True,
                     "required_ids": ["f1"], "excluded_ids": []}

    def evaluate(self, memory=None, cases=None, hashes=None):
        with patch("precision_acceptance.canonical_markdown_hashes", side_effect=hashes or [{"a": "same"}, {"a": "same"}]):
            return evaluate(memory or FakeMemory(), cases if cases is not None else [self.case])

    def test_legacy_list_remains_supported(self):
        result = self.evaluate()
        self.assertTrue(result["passed"])
        self.assertEqual((result["cases_passed"], result["cases_total"]), (1, 1))

    def test_wrapper_forwards_mode_and_identifier_to_awareness_and_recall(self):
        memory = FakeMemory()
        memory.recalled["cards"][0].update(route_state="H", usage="historical_context_only")
        case = {**self.case, "project": "Neural Memory", "retrieval_mode": "historical_records",
                "exact_identifier": "f1", "required_text": ["current instruction"]}
        self.assertTrue(self.evaluate(memory, {"format": "private/v1", "cases": [case]})["passed"])
        for _, options in memory.calls:
            self.assertEqual(options["project"], "Neural Memory")
            self.assertEqual(options["retrieval_mode"], "historical_records")
            self.assertEqual(options["exact_identifier"], "f1")
        self.assertTrue(memory.calls[0][1]["awareness"])
        self.assertEqual(memory.calls[1][1]["retrieval_id"], "snapshot-1")

    def test_explicit_null_is_unknown_not_false_or_missing(self):
        case = {**self.case, "known": None, "required_ids": []}
        for actual in (False, 0, "", "null", "missing"):
            with self.subTest(actual=actual):
                aware = {"status": "incomplete", "retrieval_id": "snapshot-1"}
                if actual != "missing":
                    aware["known"] = actual
                memory = FakeMemory(aware, {"known": None, "status": "incomplete", "cards": [],
                                           "metrics": {"query_embeddings": 0}})
                result = self.evaluate(memory, [case])
                self.assertFalse(result["passed"])
                self.assertFalse(result["cases"][0]["checks"]["expected_known"])
        memory = FakeMemory({"known": None, "status": "incomplete", "retrieval_id": "snapshot-1"},
                            {"known": None, "status": "incomplete", "cards": [], "metrics": {"query_embeddings": 0}})
        self.assertTrue(self.evaluate(memory, [case])["passed"])

    def test_null_with_no_match_is_not_unknown(self):
        case = {**self.case, "known": None, "required_ids": []}
        memory = FakeMemory({"known": None, "status": "no_match", "retrieval_id": "snapshot-1"},
                            {"known": None, "status": "no_match", "cards": [], "metrics": {"query_embeddings": 0}})
        result = self.evaluate(memory, [case])
        self.assertFalse(result["cases"][0]["checks"]["expected_known"])
        self.assertFalse(result["cases"][0]["checks"]["expected_recall_known"])

    def test_recall_must_preserve_awareness_known_semantics(self):
        memory = FakeMemory()
        memory.recalled.update(known=None, status="incomplete")
        result = self.evaluate(memory)
        self.assertTrue(result["cases"][0]["checks"]["expected_known"])
        self.assertFalse(result["cases"][0]["checks"]["expected_recall_known"])
        self.assertFalse(result["passed"])

    def test_false_is_not_numeric_zero(self):
        case = {**self.case, "known": False, "required_ids": []}
        memory = FakeMemory({"known": 0, "status": "no_match", "retrieval_id": "snapshot-1"},
                            {"known": False, "status": "no_match", "cards": [], "metrics": {"query_embeddings": 0}})
        self.assertFalse(self.evaluate(memory, [case])["passed"])

    def test_known_historical_id_can_be_determinately_excluded_from_current_scope(self):
        case = {**self.case, "known": False, "required_ids": [], "excluded_ids": ["f1"],
                "exact_identifier": "f1", "retrieval_mode": "current"}
        memory = FakeMemory({"known": False, "status": "no_match", "retrieval_id": "snapshot-current"},
                            {"known": False, "status": "no_match", "cards": [], "metrics": {"query_embeddings": 0}})
        self.assertTrue(self.evaluate(memory, [case])["passed"])

    def test_ongoing_unknown_historical_validity_stays_null_and_preserves_as_of(self):
        case = {**self.case, "known": None, "required_ids": [], "exact_identifier": "f1",
                "as_of": "2026-01-01T00:00:00Z", "time_intent": "valid_at"}
        memory = FakeMemory({"known": None, "status": "incomplete", "retrieval_id": "snapshot-as-of"},
                            {"known": None, "status": "incomplete", "cards": [], "metrics": {"query_embeddings": 0}})
        self.assertTrue(self.evaluate(memory, [case])["passed"])
        for _, options in memory.calls:
            self.assertEqual(options["as_of"], case["as_of"])
            self.assertEqual(options["time_intent"], "valid_at")

    def test_diagnostics_and_audit_evidence_do_not_trigger_text_or_id_exclusions(self):
        memory = FakeMemory()
        memory.recalled["cards"][0].update(evidence="obsolete instruction", source="obsolete instruction")
        memory.recalled["cards"] += [
            {"id": "excluded", "origin": "conflict", "route_state": "C", "text": "obsolete instruction"},
            {"id": "excluded", "origin": "diagnostic", "text": "obsolete instruction"}]
        memory.recalled["diagnostics"] = [{"id": "excluded", "text": "obsolete instruction"}]
        case = {**self.case, "excluded_ids": ["excluded"], "excluded_text": ["obsolete instruction"],
                "required_text": ["current instruction"]}
        result = self.evaluate(memory, [case])
        self.assertTrue(result["passed"])
        self.assertEqual(result["cases"][0]["returned_ids"], ["f1"])

    def test_diagnostics_do_not_satisfy_required_ids_or_text(self):
        memory = FakeMemory()
        memory.recalled["cards"].append({"id": "wanted", "origin": "conflict", "route_state": "C", "text": "wanted text"})
        case = {**self.case, "required_ids": ["wanted"], "required_text": ["wanted text"]}
        result = self.evaluate(memory, [case])
        self.assertFalse(result["cases"][0]["checks"]["required_results"])
        self.assertFalse(result["cases"][0]["checks"]["required_text"])

    def test_all_fact_origins_checked_and_obsolete_fact_text_fails(self):
        for origin in ("primary", "rescued", "associative"):
            with self.subTest(origin=origin):
                memory = FakeMemory()
                memory.recalled["cards"][0].update(origin=origin, text="current instruction; obsolete instruction")
                case = {**self.case, "excluded_text": ["obsolete instruction"]}
                result = self.evaluate(memory, [case])
                self.assertFalse(result["passed"])
                self.assertEqual(result["cases"][0]["leaked_excluded_text"], ["obsolete instruction"])

    def test_required_text_cannot_be_assembled_across_cards(self):
        memory = FakeMemory()
        memory.recalled["cards"] = [
            {"id": "f1", "origin": "primary", "route_state": "V", "text": "first"},
            {"id": "f2", "origin": "rescued", "route_state": "V", "text": "second"}]
        result = self.evaluate(memory, [{**self.case, "required_text": ["first\nsecond"]}])
        self.assertFalse(result["passed"])
        self.assertEqual(result["cases"][0]["missing_required_text"], ["first\nsecond"])

    def test_current_mode_rejects_historical_or_unconfirmed_fact(self):
        for state, usage in (("H", None), ("U", None), ("V", "historical_context_only")):
            with self.subTest(state=state, usage=usage):
                memory = FakeMemory()
                memory.recalled["cards"][0].update(route_state=state, usage=usage)
                self.assertFalse(self.evaluate(memory)["passed"])

    def test_historical_mode_requires_historical_usage_label(self):
        case = {**self.case, "retrieval_mode": "historical_records"}
        self.assertFalse(self.evaluate(cases=[case])["cases"][0]["checks"]["mode_qualified"])

    def test_negative_result_must_not_deliver_facts(self):
        for known in (False, None):
            with self.subTest(known=known):
                memory = FakeMemory()
                memory.aware.update(known=known, status="incomplete" if known is None else "no_match")
                memory.recalled.update(known=known, status=memory.aware["status"])
                case = {**self.case, "known": known, "required_ids": []}
                self.assertFalse(self.evaluate(memory, [case])["cases"][0]["checks"]["factual_result_consistent"])

    def test_cache_miss_and_source_mutation_each_fail_acceptance(self):
        memory = FakeMemory()
        memory.recalled["metrics"]["query_embeddings"] = 1
        self.assertFalse(self.evaluate(memory)["passed"])
        result = self.evaluate(hashes=[{"a": "before"}, {"a": "after"}])
        self.assertFalse(result["canonical_unchanged"])
        self.assertFalse(result["passed"])
        self.assertEqual(result["canonical_changed_paths"], ["a"])

    def test_hashes_include_all_source_and_governance_markdown_not_generated_or_database_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            canonical = ["vault/memories/f1.md", "vault/evidence/e1.md", "vault/sources/source.MD",
                         ".neural-memory/semantic-reviews/t1.md", ".neural-memory/precision/policy.md",
                         ".neural-memory/precision/migration.md", ".neural-memory/precision/events/000001.md"]
            ignored = ["memory.sqlite3", ".write.lock", ".neural-memory/precision/write.lock",
                       "obsidian-view/precision-v2/latest.md"]
            for relative in canonical + ignored:
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("fixture", encoding="utf-8")
            hashes = canonical_markdown_hashes(root)
            self.assertEqual(set(hashes), set(canonical))
            for relative in ignored:
                (root / relative).write_text("generated or runtime change", encoding="utf-8")
            self.assertEqual(canonical_markdown_hashes(root), hashes)

    def test_v2_event_policy_and_migration_tampering_fail_read_only_acceptance(self):
        for relative in (".neural-memory/precision/events/000001.md",
                         ".neural-memory/precision/policy.md", ".neural-memory/precision/migration.md"):
            with self.subTest(relative=relative), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                path = root / relative
                path.parent.mkdir(parents=True)
                path.write_text("original canonical fixture", encoding="utf-8")
                memory = FakeMemory()
                memory.root = root
                retrieve = memory.retrieve

                def mutate_then_retrieve(query, **options):
                    path.write_text("tampered canonical fixture", encoding="utf-8")
                    return retrieve(query, **options)

                memory.retrieve = mutate_then_retrieve
                result = evaluate(memory, [self.case])
                self.assertEqual(result["cases_passed"], 1)
                self.assertFalse(result["canonical_unchanged"])
                self.assertFalse(result["passed"])
                self.assertEqual(result["canonical_files_checked"], 1)
                self.assertEqual(result["canonical_changed_paths"], [relative])

    def test_appended_or_deleted_canonical_files_fail_read_only_acceptance(self):
        for operation in ("append", "delete"):
            with self.subTest(operation=operation), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                path = root / ".neural-memory/precision/events/000002.md"
                path.parent.mkdir(parents=True)
                if operation == "delete":
                    path.write_text("canonical fixture", encoding="utf-8")
                memory = FakeMemory()
                memory.root = root
                retrieve = memory.retrieve

                def mutate_then_retrieve(query, **options):
                    if not memory.calls:
                        if operation == "append":
                            path.write_text("unexpected event", encoding="utf-8")
                        else:
                            path.unlink()
                    return retrieve(query, **options)

                memory.retrieve = mutate_then_retrieve
                result = evaluate(memory, [self.case])
                self.assertFalse(result["canonical_unchanged"])
                self.assertEqual(result["canonical_changed_paths"], [".neural-memory/precision/events/000002.md"])

    def test_symlinked_canonical_file_or_directory_is_not_silently_skipped(self):
        for directory in (False, True):
            with self.subTest(directory=directory), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                target = root / "outside-canonical"
                if directory:
                    target.mkdir()
                    (target / "event.md").write_text("fixture", encoding="utf-8")
                else:
                    target.write_text("fixture", encoding="utf-8")
                linked = root / ".neural-memory/precision/events" / ("linked" if directory else "linked.md")
                linked.parent.mkdir(parents=True)
                linked.symlink_to(target, target_is_directory=directory)
                with self.assertRaises(ValueError):
                    canonical_markdown_hashes(root)

    def test_invalid_case_schema_fails_before_retrieval(self):
        payloads = [{}, {"cases": {}}, [], [1], [{**self.case, "known": 0}],
                    [{**self.case, "required_text": "not a list"}],
                    [{**self.case, "excluded_text": [""]}],
                    [{**self.case, "retrieval_mode": "guessed-history"}],
                    [{**self.case, "exact_identifier": ""}]]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                normalize_cases(payload)

    def test_cli_loads_wrapped_case_file_without_modifying_it(self):
        with tempfile.TemporaryDirectory() as temporary:
            case_path = Path(temporary) / "cases.json"
            original = json.dumps({"format": "private/v1", "cases": [self.case]})
            case_path.write_text(original, encoding="utf-8")
            with patch("sys.argv", ["precision_acceptance.py", "--root", temporary, "--cases", str(case_path)]), \
                 patch("precision_acceptance.resolve_encoder", return_value=None), \
                 patch("precision_acceptance.PrecisionMemory", return_value=FakeMemory()), \
                 patch("precision_acceptance.canonical_markdown_hashes", return_value={"a": "same"}), \
                 contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(main(), 0)
            self.assertTrue(json.loads(output.getvalue())["passed"])
            self.assertEqual(case_path.read_text(encoding="utf-8"), original)


if __name__ == "__main__":
    unittest.main()
