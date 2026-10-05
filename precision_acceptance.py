"""Local, read-only acceptance of a staged index with caller-supplied cases.

Case files may contain private IDs and queries. Keep them outside the app's
source repository. This does not calibrate thresholds on the acceptance set.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import time
from pathlib import Path

from neural_memory import resolve_encoder
from precision_memory import PrecisionMemory, RetrievalConfig, encoder_identity


FACT_ORIGINS = frozenset({"primary", "rescued", "associative"})
QUERY_OPTIONS = ("project", "as_of", "exact_identifier", "time_intent", "retrieval_mode")


def canonical_markdown_hashes(root: Path) -> dict[str, str]:
    """Fingerprint all authoritative Markdown, including V2 governance.

    Migration deliberately fingerprints only legacy input. Acceptance has a
    wider read-only contract: raw records/evidence and every governance Markdown
    file, including precision events, policy, and the pinned migration manifest.
    SQLite, locks, caches, and generated Obsidian output are not source records.
    """
    root = Path(root)
    if root.is_symlink():
        raise ValueError("acceptance refuses a symlinked canonical root")
    resolved = root.resolve()
    hashes = {}
    for folder in (root / "vault", root / ".neural-memory"):
        if folder.is_symlink():
            raise ValueError("acceptance refuses symlinked canonical directories")
        for path in sorted(folder.rglob("*")):
            if path.is_symlink() or not path.resolve().is_relative_to(resolved):
                raise ValueError("acceptance refuses symlinks or escaped canonical paths")
            if path.is_file() and path.suffix.lower() == ".md":
                hashes[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def normalize_cases(payload: list[dict] | dict) -> list[dict]:
    """Accept the original list format and an annotated private holdout file."""
    cases = payload.get("cases") if isinstance(payload, dict) else payload
    if not isinstance(cases, list) or not cases:
        raise ValueError("acceptance cases must be a non-empty list")
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("each acceptance case must be an object")
        for field in ("name", "query"):
            if not isinstance(case.get(field), str) or not case[field].strip():
                raise ValueError(f"case {field} must be a non-empty string")
        expected = case.get("known", True)
        if expected is not None and type(expected) is not bool:
            raise ValueError("case known must be true, false, or null")
        for field in ("required_ids", "excluded_ids", "required_text", "excluded_text"):
            values = case.get(field, [])
            if not isinstance(values, list) or any(not isinstance(v, str) or not v for v in values):
                raise ValueError(f"case {field} must be a list of non-empty strings")
        if case.get("retrieval_mode", "current") not in ("current", "historical_records"):
            raise ValueError("case retrieval_mode is unsupported")
        if "exact_identifier" in case and (not isinstance(case["exact_identifier"], str)
                                            or not case["exact_identifier"].strip()):
            raise ValueError("case exact_identifier must be a non-empty string")
    return cases


def _known_matches(result: dict, expected: bool | None) -> bool:
    # Missing fields, False, zero, and empty strings are not explicit unknown.
    # A null paired with a definitive absence status is contradictory as well.
    if "known" not in result or result["known"] is not expected:
        return False
    return expected is not None or result.get("status") not in {"no_match", "not_found", "known"}


def evaluate(memory: PrecisionMemory, cases: list[dict] | dict, *, include_cards: bool = False) -> dict:
    cases = normalize_cases(cases)
    before = canonical_markdown_hashes(memory.root)
    results = []
    for case in cases:
        options = {k: case[k] for k in QUERY_OPTIONS if k in case}
        expected = case.get("known", True)
        started = time.monotonic()
        aware = memory.retrieve(case["query"], awareness=True, **options)
        awareness_ms = (time.monotonic() - started) * 1000
        started = time.monotonic()
        recalled = memory.retrieve(case["query"], retrieval_id=aware.get("retrieval_id"), **options)
        recall_ms = (time.monotonic() - started) * 1000
        cards = recalled.get("cards", [])
        fact_cards = [c for c in cards if c.get("origin") in FACT_ORIGINS]
        facts = [c["id"] for c in fact_cards]
        # Check only delivered factual text, not diagnostic explanations, audit
        # evidence, source pointers, or unrelated strings in the response JSON.
        texts = [c.get("text", "") for c in fact_cards if isinstance(c.get("text", ""), str)]
        missing_text = [text for text in case.get("required_text", [])
                        if not any(text in body for body in texts)]
        leaked_text = [text for text in case.get("excluded_text", [])
                       if any(text in body for body in texts)]
        historical = case.get("retrieval_mode", "current") == "historical_records"
        allowed_states = {"V", "H"} if historical or case.get("as_of") else {"V"}
        checks = {"expected_known": _known_matches(aware, expected),
                  "expected_recall_known": _known_matches(recalled, expected),
                  "required_results": set(case.get("required_ids", [])).issubset(facts),
                  "excluded_results": not (set(case.get("excluded_ids", [])) & set(facts)),
                  "required_text": not missing_text,
                  "excluded_text": not leaked_text,
                  "no_unqualified_fact": all(c.get("route_state") in allowed_states for c in fact_cards),
                  "factual_result_consistent": bool(facts) if expected is True else not facts,
                  "mode_qualified": all((c.get("usage") == "historical_context_only") == historical
                                        for c in fact_cards),
                  "cache_reused": recalled.get("metrics", {}).get("query_embeddings") == 0}
        results.append({"name": case["name"], "passed": all(checks.values()), "checks": checks,
                        "status": aware.get("status"), "known": aware.get("known"),
                        "recall_status": recalled.get("status"), "recall_known": recalled.get("known"),
                        "expected_known": expected, "returned_ids": facts,
                        "missing_required_text": missing_text, "leaked_excluded_text": leaked_text,
                        "limitations": aware.get("limitations", []), "awareness_ms": round(awareness_ms, 2),
                        "cached_recall_ms": round(recall_ms, 2)})
        if include_cards:
            results[-1].update(query=case["query"], query_options=options, retrieval=recalled)
    after = canonical_markdown_hashes(memory.root)
    changed = sorted(path for path in before.keys() | after.keys() if before.get(path) != after.get(path))
    unchanged = not changed
    return {"passed": unchanged and all(r["passed"] for r in results), "canonical_unchanged": unchanged,
            "canonical_files_checked": len(before), "canonical_changed_paths": changed,
            "cases_passed": sum(r["passed"] for r in results), "cases_total": len(results), "cases": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--retrieval-config", type=Path)
    parser.add_argument("--include-cards", action="store_true", help="Private evidence audit only; includes source excerpts in the report")
    args = parser.parse_args()
    config = RetrievalConfig(**json.loads(args.retrieval_config.read_text())) if args.retrieval_config else RetrievalConfig()
    memory = PrecisionMemory(args.root, resolve_encoder(args.root, None), config=config)
    result = evaluate(memory, json.loads(args.cases.read_text()), include_cards=args.include_cards)
    result.update(retrieval_config=asdict(config), encoder_identity=encoder_identity(memory.encoder))
    payload = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        if args.output.exists():
            raise ValueError("acceptance reports are append-only; choose a new report path")
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
