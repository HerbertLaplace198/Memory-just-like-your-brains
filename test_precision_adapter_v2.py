"""V2 protocol/schema checks, independent of the retrieval implementation."""
from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

import precision_adapter
from mcp_server import MCPServer, PRECISION_VERSION
from neural_memory import SOFTWARE_VERSION
from precision_adapter import PrecisionAdapter


class PrecisionAdapterV2Tests(unittest.TestCase):
    def setUp(self):
        self.adapter = PrecisionAdapter.__new__(PrecisionAdapter)
        self.adapter.memory = Mock()
        self.adapter.allow_review = True
        self.adapter.notes_root = None

    def test_combined_read_rejects_new_snapshot_and_preserves_scope(self):
        args = dict(query="example", project="alpha", exact_identifier="id",
                    as_of="2026-01-02T00:00:00Z")
        changed = dict(known=None, status="incomplete", reason="snapshot_changed", cards=[])
        self.adapter.memory.retrieve.return_value = changed
        result = self.adapter.call_tool("memory_awareness", dict(args, include_cards=True))
        self.assertEqual(result, changed)
        self.adapter.memory.retrieve.assert_called_once_with(**args, awareness=True, include_cards=True)

    def test_read_and_write_annotations_match_capabilities(self):
        tools = {tool["name"]: tool for tool in self.adapter.tools()}
        writes = {"memory_propose", "memory_submit_review", "memory_organize_topics"}
        for name, tool in tools.items():
            self.assertEqual(tool["annotations"]["readOnlyHint"], name not in writes, name)
        self.adapter.allow_review = False
        self.assertTrue(all(tool["annotations"]["readOnlyHint"] for tool in self.adapter.tools()))
        self.assertTrue(writes.isdisjoint({tool["name"] for tool in self.adapter.tools()}))

    def test_retrieval_mode_is_shared_by_all_retrieval_tools(self):
        for tool in self.adapter.tools():
            if tool["name"] not in {"memory_awareness", "memory_recall", "memory_explain", "memory_validate_snapshot"}:
                continue
            schema = tool["inputSchema"]["properties"]["retrieval_mode"]
            self.assertEqual(schema["enum"], ["current", "historical_records"])
            self.assertEqual(schema["default"], "current")

    def test_historical_mode_is_forwarded_without_inventing_fact_time(self):
        self.adapter.call_tool("memory_recall", {"query": "release history", "retrieval_mode": "historical_records", "detail": False})
        self.adapter.memory.retrieve.assert_called_once_with(query="release history", retrieval_mode="historical_records", detail=False)

    def test_as_of_is_not_recording_history(self):
        for tool in ("memory_awareness", "memory_recall", "memory_explain", "memory_validate_snapshot"):
            args = {"query": "history", "retrieval_mode": "historical_records", "as_of": "2026-07-01T00:00:00Z"}
            if tool == "memory_validate_snapshot":
                args["retrieval_id"] = "snapshot"
            with self.assertRaisesRegex(ValueError, "cannot be combined"):
                self.adapter.call_tool(tool, args)
        self.adapter.memory.retrieve.assert_not_called()

    def test_invalid_retrieval_mode_rejected_before_execution(self):
        with self.assertRaisesRegex(ValueError, "unsupported retrieval_mode"):
            self.adapter.call_tool("memory_recall", {"query": "x", "retrieval_mode": "all"})
        self.adapter.memory.retrieve.assert_not_called()

    def test_current_as_of_is_forwarded_as_fact_validity_time(self):
        args = {"query": "rule", "retrieval_mode": "current", "as_of": "2026-07-01T00:00:00Z"}
        self.adapter.call_tool("memory_awareness", args)
        self.adapter.memory.retrieve.assert_called_once_with(**args, awareness=True)

    def test_qualification_schema_and_ai_submission(self):
        review = next(tool for tool in self.adapter.tools() if tool["name"] == "memory_submit_review")
        self.assertIn("qualify", review["inputSchema"]["properties"]["decision"]["enum"])
        scope = {"temporal": "ongoing", "project": "course", "current_quotes": ["Read the actual template."]}
        args = {"request_id": "review-1", "target": "fact-1", "revision": "rev", "previous": "head",
                "reviewer": "test-ai", "decision": "qualify", "reason": "Quoted rule remains applicable.",
                "citations": [{"id": "fact-1", "revision": "rev", "quote": "Read the actual template."}], "scope": scope}
        self.adapter.call_tool("memory_submit_review", args)
        operation = {key: value for key, value in args.items() if key != "request_id"}
        operation.update(op="review", actor="ai")
        self.adapter.memory.append.assert_called_once_with([operation], request_id="review-1")

    def test_qualification_requires_explicit_scope(self):
        args = {"request_id": "review-1", "target": "fact-1", "revision": "rev", "previous": "head",
                "reviewer": "test-ai", "decision": "qualify", "reason": "Reason", "citations": []}
        with self.assertRaisesRegex(ValueError, "scope"):
            self.adapter.call_tool("memory_submit_review", args)
        self.adapter.memory.append.assert_not_called()

    def test_v2_initialize_reports_release_and_workflow(self):
        server = MCPServer.__new__(MCPServer)
        server.precision = self.adapter
        result = server.handle({"id": 1, "method": "initialize"})["result"]
        self.assertEqual(result["serverInfo"]["version"], PRECISION_VERSION)
        self.assertEqual(PRECISION_VERSION, "2.0.0")
        for phrase in ("memory_awareness", "memory_recall", "not absence", "read-only", "historical_records", "memory_review_packet", "explicit cited judgment"):
            self.assertIn(phrase, result["instructions"])
        for phrase in ("read-only", "memory_awareness", "qualified candidates, not an answer", "not absence"):
            self.assertIn(phrase, result["instructions"][:512])
        self.assertIn("one additional round of up to three", result["instructions"])
        self.assertIn("faithful translation", result["instructions"])
        self.assertIn("never adding unstated requirements", result["instructions"])
        self.assertNotIn("preview", result["serverInfo"]["version"])

    def test_note_catalog_is_opt_in_and_read_only_through_mcp(self):
        server = MCPServer.__new__(MCPServer)
        server.precision = self.adapter
        self.adapter.allow_review = False

        def mcp(method, **params):
            result = server.handle({"id": 1, "method": method, "params": params})
            return result["result"]

        self.assertNotIn("memory_search_notes", {t["name"] for t in mcp("tools/list")["tools"]})
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            vault = root / "Vault"
            course = vault / "Course"
            course.mkdir(parents=True)
            first = course / "供需 & Elasticity.md"
            first.write_text("different words from the file name")
            second = course / "Elasticity Examples.MD"
            second.touch()
            (course / "attachment.pdf").touch()
            settings = vault / ".obsidian"
            settings.mkdir()
            (settings / "private.md").touch()
            (root / "outside.md").touch()
            (course / "linked.md").symlink_to(root / "outside.md")
            (vault / "outside").symlink_to(root, target_is_directory=True)
            self.adapter.notes_root = vault

            self.assertIn("memory_search_notes", mcp("initialize")["instructions"])
            tool = next(t for t in mcp("tools/list")["tools"] if t["name"] == "memory_search_notes")
            self.assertTrue(tool["annotations"]["readOnlyHint"])

            def search(**arguments):
                response = mcp("tools/call", name="memory_search_notes", arguments=arguments)
                self.assertFalse(response["isError"])
                return response["structuredContent"]

            result = search(query="COURSE 供需 & Elasticity.MD")
            self.assertEqual(result["total_matches"], 1)
            note = result["notes"][0]
            self.assertEqual(note["path"], "Course/供需 & Elasticity.md")
            url = urlsplit(note["obsidian_url"])
            self.assertEqual((url.scheme, url.netloc), ("obsidian", "open"))
            self.assertEqual(parse_qs(url.query)["path"], [str(first)])
            self.assertEqual(search(query="different words")["notes"], [])

            page = search(limit=1)
            self.assertEqual(page["total_matches"], 2)
            self.assertEqual(page["next_offset"], 1)
            self.assertIsNone(search(offset=1, limit=1)["next_offset"])
            second.rename(course / "Renamed.md")
            self.assertEqual(search(query="renamed")["total_matches"], 1)
            self.assertEqual(search(query="examples")["total_matches"], 0)
            self.adapter.notes_root = root / "missing"
            self.assertEqual(search()["status"], "partial")
        self.assertEqual(self.adapter.memory.mock_calls, [])

    def test_legacy_initialize_and_learning_contract_preserved(self):
        server = MCPServer.__new__(MCPServer)
        server.precision = None
        result = server.handle({"id": 1, "method": "initialize"})["result"]
        self.assertEqual(result["serverInfo"]["version"], SOFTWARE_VERSION)
        self.assertNotIn("instructions", result)
        tools = {tool["name"]: tool for tool in MCPServer.tools()}
        self.assertIn("learn", tools["memory_recall"]["inputSchema"]["properties"])
        self.assertFalse(tools["memory_recall"]["annotations"]["readOnlyHint"])
        self.assertFalse(tools["memory_propose"]["annotations"]["readOnlyHint"])
        self.assertTrue(tools["memory_awareness"]["annotations"]["readOnlyHint"])

    def test_cli_passes_explicit_retrieval_mode(self):
        memory = Mock()
        memory.retrieve.return_value = {"known": False}
        with patch("sys.argv", ["precision_adapter.py", "--root", "/not-used", "query", "history", "--retrieval-mode", "historical_records"]), \
                patch.object(precision_adapter, "PrecisionMemory", return_value=memory), \
                patch.object(precision_adapter, "resolve_encoder", return_value=None), contextlib.redirect_stdout(io.StringIO()):
            precision_adapter.main()
        memory.retrieve.assert_called_once_with("history", project=None, as_of=None, exact_identifier=None,
                                               detail=False, retrieval_mode="historical_records")

    def test_cli_rejects_mixed_historical_and_as_of_before_opening_root(self):
        with patch("sys.argv", ["precision_adapter.py", "--root", "/not-used", "query", "history", "--retrieval-mode", "historical_records", "--as-of", "2026-07-01T00:00:00Z"]), \
                patch.object(precision_adapter, "PrecisionMemory") as constructor, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                precision_adapter.main()
        self.assertEqual(error.exception.code, 2)
        constructor.assert_not_called()


if __name__ == "__main__":
    unittest.main()
