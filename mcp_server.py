#!/usr/bin/env python3
"""Dependency-free MCP stdio adapter for the neural memory demo.

The adapter deliberately exposes a narrow capability surface. Agents can probe
and recall memory, and can submit proposed memories, but cannot confirm them.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from neural_memory import NeuralMemory, SOFTWARE_VERSION, compact, resolve_encoder


PROTOCOL_VERSION = "2025-06-18"
PRECISION_VERSION = "2.0.0"
PRECISION_INSTRUCTIONS = (
    "Retrieval is read-only: never learn, rewrite, organize topics or automatically create facts. "
    "Start with memory_awareness(include_cards=true). If cards are missing on a qualified hit, use memory_recall with retrieval_id and detail=false. "
    "known=true means qualified candidates, not an answer. Check exact serving-text support for each user requirement; "
    "project overlap is insufficient. Unknown or incomplete is not absence. "
    "Skip duplicate recall when cards suffice. Do not retry an unavailable index. "
    "Keep project/time scope and validate each used snapshot. "
    "For uncovered explicit subquestions, make at most one additional round of up to three focused queries, "
    "then disclose any gap. Alternate wording or faithful translation is allowed within that same budget, "
    "never adding unstated requirements or changing project/time scope. Keep this use check transient. "
    "Default to current "
    "retrieval. historical_records is only for explicit historical requests, never current "
    "truth, and cannot use as_of. AI review is separate: obtain memory_review_packet, inspect "
    "canonical evidence, then submit an explicit cited judgment under the owner's policy. "
    "Ongoing qualification applies only to current retrieval, not to an invented historical "
    "effective date. Unconfirmed and conflicted material is not established truth. "
    "Create a new factual proposal only for an explicitly authorized verbatim statement. "
    "Before answering from memory, use memory_validate_snapshot with validate_only=true. Require snapshot_valid=true. If changed, recall again."
)


class MCPServer:
    def __init__(self, root: Path, encoder_config: Path | None = None,
                 retrieval_mode: str = "legacy", allow_ai_review: bool = False,
                 retrieval_config: Path | None = None, notes_root: Path | None = None):
        if retrieval_mode not in ("legacy", "v2"):
            raise ValueError("unsupported retrieval mode")
        if notes_root is not None and retrieval_mode != "v2":
            raise ValueError("--notes-root requires --retrieval-mode v2")
        self.precision = None
        if retrieval_mode == "v2":
            from precision_adapter import PrecisionAdapter
            self.precision = PrecisionAdapter(root, encoder_config, allow_review=allow_ai_review,
                                              retrieval_config=retrieval_config, notes_root=notes_root)
            self.startup_consolidation = {"performed": False, "reason": "v2_read_only_startup"}
            return
        self.memory = NeuralMemory(root, resolve_encoder(root, encoder_config))
        # A normal client calls awareness immediately before recall. Keep that
        # activation briefly so the second stage does not rescan every L1 row.
        self._probe_cache: dict[str, tuple[float, tuple[bool, float, list[Any]]]] = {}
        try:
            self.startup_consolidation = self.memory.consolidate_if_due()
            if self.startup_consolidation["performed"]:
                view = self.memory.compile_obsidian()
                self.startup_consolidation["obsidian_pages"] = view["pages"]
        except Exception as exc:
            self.memory.db.rollback()
            self.startup_consolidation = {
                "performed": False,
                "error": str(exc),
            }
            print(f"startup consolidation skipped: {exc}", file=sys.stderr)

    def close(self) -> None:
        if self.precision is not None:
            self.precision.close()
            return
        self.memory.close()

    def _probe(self, query: str) -> tuple[bool, float, list[Any]]:
        cached = self._probe_cache.get(query)
        current = time.monotonic()
        if cached and cached[0] > current:
            return cached[1]
        result = self.memory.probe(query)
        self._probe_cache = {query: (current + 30.0, result)}
        return result

    def _clear_probe_cache(self) -> None:
        self._probe_cache.clear()

    @staticmethod
    def tools() -> list[dict[str, Any]]:
        definitions = [
            {
                "name": "memory_awareness",
                "description": (
                    "Low-token first-stage check: decide whether related memory exists. "
                    "Call this before memory_recall."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "memory_recall",
                "description": (
                    "Recall up to five L1 memory cards after memory_awareness returns known=true. "
                    "Detailed evidence is opt-in to save tokens."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 5},
                        "detail": {"type": "boolean"},
                        "learn": {
                            "type": "boolean",
                            "description": "Opt in to retrieval reconsolidation and Hebbian strengthening.",
                        },
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "memory_explain",
                "description": (
                    "Explain retrieval scores and neural spreading when a recall looks wrong. "
                    "Use for debugging, not routine recall."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 10},
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "memory_propose",
                "description": (
                    "Submit a proposed memory after a task. It always enters human review and "
                    "can never create a confirmed memory directly. Structural labels in "
                    "topics, procedures, schemas, episode, and domain must be English; "
                    "the memory text may use any language."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "topics": {"type": "array", "items": {"type": "string"}},
                        "episode": {"type": "string"},
                        "procedures": {"type": "array", "items": {"type": "string"}},
                        "schemas": {"type": "array", "items": {"type": "string"}},
                        "domain": {"type": "string"},
                        "expires": {"type": "string"},
                    },
                    "required": ["text"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "memory_inbox",
                "description": "Read the human-review inbox without changing any memory.",
                "inputSchema": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
            },
        ]
        for definition in definitions:
            # Legacy recall still accepts learn=true, so it is write-capable.
            definition["annotations"] = {"readOnlyHint": definition["name"] not in ("memory_propose", "memory_recall")}
        return definitions

    @staticmethod
    def _required_text(arguments: dict[str, Any], key: str) -> str:
        value = arguments.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a non-empty string")
        return value.strip()

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if self.precision is not None:
            return self.precision.call_tool(name, arguments)
        if name == "memory_awareness":
            query = self._required_text(arguments, "query")
            known, peak, activated = self._probe(query)
            family_routing = self.memory.concept_family_routes(query)
            return {
                "known": known,
                "peak_l1_activation": round(peak, 4),
                "l3f_routing": {
                    "used": family_routing["used"],
                    "reason": family_routing["reason"],
                    "families": family_routing["families"],
                },
                "active_routes": [
                    {
                        "layer": item.layer,
                        "label": item.label,
                        "activation": round(item.activation, 4),
                    }
                    for item in activated
                    if item.layer > 1
                ][:3],
                "next": "memory_recall" if known else "do_not_inject_memory",
            }
        if name == "memory_recall":
            query = self._required_text(arguments, "query")
            limit = max(1, min(5, int(arguments.get("limit", 3))))
            detail = bool(arguments.get("detail", False))
            learn = bool(arguments.get("learn", False))
            known, peak, activated = self._probe(query)
            if not known:
                return {
                    "known": False,
                    "peak_l1_activation": round(peak, 4),
                    "cards": [],
                    "reason": "recall gate closed",
                }
            cards = self.memory.recall(
                query, limit, reconsolidate=learn, activated=activated
            )
            result_cards: list[dict[str, Any]] = []
            for card in cards:
                result: dict[str, Any] = {
                    "id": card.id,
                    "summary": card.summary,
                    "status": card.status,
                    "activation": round(card.activation, 4),
                    "evidence_id": card.evidence_id,
                }
                if detail and card.evidence_id:
                    result["evidence"] = self.memory.evidence_text(card.evidence_id)
                result_cards.append(result)
            return {
                "known": True,
                "cards": result_cards,
                "reconsolidated": learn and bool(result_cards),
            }
        if name == "memory_explain":
            query = self._required_text(arguments, "query")
            limit = max(1, min(10, int(arguments.get("limit", 7))))
            known, peak, activated = self.memory.probe(query)
            family_routing = self.memory.concept_family_routes(query)
            return {
                "known": known,
                "peak_l1_activation": round(peak, 4),
                "l3f_routing": family_routing,
                "formula": "retention × governance × (0.45 vector + 0.45 BM25 + 0.10 lexical) + spread",
                "l3f_formula": (
                    "confirmed family route = 0.75 semantic + 0.25 lexical; "
                    "the gate uses this base score, then adds a bounded size "
                    "bonus from member L3 count and unique active L1 support"
                ),
                "activations": [
                    {
                        "id": item.id,
                        "layer": item.layer,
                        "label": compact(item.label, 90),
                        "activation": round(item.activation, 4),
                        "direct": round(item.direct_activation, 4),
                        "spread": round(item.spread_activation, 4),
                        "vector": round(item.vector_score, 4),
                        "bm25": round(item.bm25_score, 4),
                        "lexical": round(item.lexical_score, 4),
                        "stability": round(item.stability, 4),
                        "retention": round(item.retention, 4),
                    }
                    for item in activated[:limit]
                ],
            }
        if name == "memory_propose":
            text = self._required_text(arguments, "text")
            neuron_id = self.memory.remember(
                text,
                "agent:mcp",
                topics=arguments.get("topics", []),
                schemas=arguments.get("schemas", []),
                confirmed=False,
                episode=arguments.get("episode"),
                procedures=arguments.get("procedures", []),
                domain=arguments.get("domain"),
                expires_at=arguments.get("expires"),
            )
            self._clear_probe_cache()
            view = self.memory.compile_obsidian()
            return {
                "id": neuron_id,
                "status": "proposed",
                "next": "human review required",
                "obsidian_view_refreshed": True,
                "obsidian_pages": view["pages"],
            }
        if name == "memory_inbox":
            return self.memory.maintenance_inbox()
        raise ValueError(f"unknown tool: {name}")

    @staticmethod
    def _result(request_id: Any, result: Any) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    @staticmethod
    def _error(request_id: Any, code: int, message: str) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": code, "message": message},
        }

    def handle(self, request: dict[str, Any]) -> dict[str, Any] | None:
        request_id = request.get("id")
        method = request.get("method")
        if method == "initialize":
            initialized = {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "neural-memory", "version": PRECISION_VERSION if self.precision is not None else SOFTWARE_VERSION},
            }
            if self.precision is not None:
                initialized["instructions"] = PRECISION_INSTRUCTIONS
                if self.precision.notes_root is not None:
                    initialized["instructions"] += (
                        " Use memory_search_notes when the user asks to locate or consult Obsidian notes. "
                        "It returns original note links as source pointers."
                    )
            return self._result(request_id, initialized)
        if method == "notifications/initialized":
            return None
        if method == "ping":
            return self._result(request_id, {})
        if method == "tools/list":
            return self._result(request_id, {"tools": self.precision.tools() if self.precision else self.tools()})
        if method == "tools/call":
            params = request.get("params") or {}
            try:
                payload = self.call_tool(str(params.get("name", "")), params.get("arguments") or {})
                return self._result(request_id, {
                    "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
                    "structuredContent": payload,
                    "isError": bool(self.precision and payload.get("known") is None and
                                    payload.get("status") in ("incomplete", "index_unavailable")),
                })
            except Exception as exc:
                # A write error must remain a tool-level failure.  Letting a
                # database or encoder exception escape closes the stdio stream,
                # which clients report only as a disconnected memory service.
                try:
                    if self.precision is None:
                        self.memory.db.rollback()
                except Exception:
                    pass
                print(
                    f"tool {params.get('name', '')} failed: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                return self._result(request_id, {
                    "content": [{"type": "text", "text": str(exc)}],
                    "isError": True,
                })
        if request_id is None:
            return None
        return self._error(request_id, -32601, f"method not found: {method}")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Neural memory MCP stdio server")
    result.add_argument("--root", type=Path, required=True)
    result.add_argument("--encoder-config", type=Path)
    result.add_argument("--retrieval-mode", choices=("legacy", "v2"), default="legacy")
    result.add_argument("--allow-ai-review", action="store_true",
                        help="Expose V2 AI review/structure maintenance, subject to owner policy")
    result.add_argument("--retrieval-config", type=Path, help="Explicit V2 calibration/budget configuration")
    result.add_argument("--notes-root", type=Path, help="Expose metadata search for one explicitly authorized Obsidian vault")
    return result


def main() -> int:
    args = parser().parse_args()
    server = MCPServer(args.root, args.encoder_config, args.retrieval_mode, args.allow_ai_review,
                       args.retrieval_config, notes_root=args.notes_root)
    try:
        for line in sys.stdin:
            if not line.strip():
                continue
            try:
                request = json.loads(line)
                response = server.handle(request)
            except (json.JSONDecodeError, TypeError) as exc:
                response = server._error(None, -32700, f"parse error: {exc}")
            if response is not None:
                sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
                sys.stdout.flush()
    finally:
        server.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
