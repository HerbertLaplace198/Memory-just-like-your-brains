"""V2 protocol/schema checks, independent of the retrieval implementation."""
from __future__ import annotations

import contextlib
import io
import unittest
from unittest.mock import Mock, patch

import precision_adapter
from mcp_server import MCPServer, PRECISION_VERSION
from neural_memory import SOFTWARE_VERSION
from precision_adapter import PrecisionAdapter


class PrecisionAdapterV2Tests(unittest.TestCase):
    def setUp(self):
        self.adapter = PrecisionAdapter.__new__(PrecisionAdapter)
        self.adapter.memory = Mock()
        self.adapter.allow_review = True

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
