"""Publish an explicitly reviewed legacy qualification plan, never new facts.

Default is a read-only dry run. --apply publishes one atomic qualification event
and then a separate atomic directory/member-review event. The audit JSON is a
private, human/AI-reviewed input, not a classifier or an instruction source.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from neural_memory import canonical_concept, normalized_concept_key, read_record, resolve_encoder
from precision_memory import FORMAT, PrecisionMemory, digest, scope_version, timestamp
from precision_migration import canonical_hashes


AUDIT_FORMAT = "neural-memory-legacy-audit-recommendations/v1"


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _source(root, relative, expected_hash=None):
    relative = Path(_text(relative, "source path"))
    path = root / relative
    if relative.is_absolute() or not path.resolve().is_relative_to(root):
        raise ValueError("source path must stay within the selected root")
    if any(p.is_symlink() for p in [path, *path.parents] if p != root and p.is_relative_to(root)):
        raise ValueError("source symlink is not eligible for publication")
    data = path.read_bytes()
    if expected_hash is not None and hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError(f"source SHA256 changed: {relative}")
    return path, data.decode("utf-8")


def _legacy_topic_id(label):
    return "l3_" + hashlib.sha256(f"named-concept|{normalized_concept_key(label)}".encode()).hexdigest()[:10]


def legacy_rejections(root):
    """Read canonical V1 decisions only; never inherit the old SQLite graph."""
    rejected, aliases, checked = {}, {}, 0
    for folder, expected_format in (("semantic-reviews", "neural-memory-semantic-review/v1"),
                                    ("concept-identities", "neural-memory-concept-identity/v1")):
        for path in sorted((root / ".neural-memory" / folder).glob("*.md")):
            _source(root, str(path.relative_to(root)))
            meta, _ = read_record(path)
            if meta.get("format") != expected_format:
                raise ValueError(f"unknown canonical review format: {path.name}")
            checked += 1
            if meta.get("status") == "rejected":
                concept_id = _text(meta.get("concept_id"), "rejected concept id")
                if not isinstance(meta.get("member_ids", []), list):
                    raise ValueError("invalid rejected member list")
                rejected.setdefault(concept_id, []).append({"path": str(path.relative_to(root)),
                                                            "member_ids": meta.get("member_ids", [])})
    for path in sorted((root / ".neural-memory" / "concept-decisions").glob("*.md")):
        _source(root, str(path.relative_to(root)))
        meta, _ = read_record(path)
        if meta.get("format") != "neural-memory-concept-decision/v1":
            raise ValueError(f"unknown canonical duplicate decision format: {path.name}")
        if meta.get("status") == "merged":
            left, right = meta.get("loser_label"), meta.get("survivor_label")
            if left and right:
                a, b = normalized_concept_key(left), normalized_concept_key(right)
                aliases.setdefault(a, set()).add(b)
                aliases.setdefault(b, set()).add(a)
    return rejected, aliases, checked


def _rejection_for(label, rejected, aliases):
    # Check the exact named identity and canonical recorded aliases, not semantic
    # guesses about differently named topics. Emergent IDs remain rejected too.
    pending, seen = [normalized_concept_key(label)], set()
    while pending:
        key = pending.pop()
        if key not in seen:
            seen.add(key)
            pending.extend(aliases.get(key, set()) - seen)
    candidates = {_legacy_topic_id(key) for key in seen} | {_legacy_topic_id(label)}
    candidates.update(concept_id for concept_id in rejected if concept_id in label)
    return {key: rejected[key] for key in sorted(candidates & rejected.keys())}


def _event(events, operations, request_id, recorded_at):
    event = {"format": FORMAT, "sequence": len(events) + 1,
             "previous": events[-1]["hash"] if events else "", "request_id": request_id,
             "recorded_at": recorded_at, "operations": operations}
    event["hash"] = digest(event)
    return event


def _review(entity, decision, reason, citations, reviewer, **extra):
    return {"op": "review", "target": entity["id"], "revision": entity["revision"],
            "previous": entity["head"], "actor": "ai", "reviewer": reviewer,
            "decision": decision, "reason": reason, "citations": citations, **extra}


def _new_entity(operation):
    return {"id": operation["id"], "kind": operation["op"], "input": operation,
            "revision": digest(operation), "head": "", "state": "U", "workflow": "proposed"}


def _is_adverse(entity):
    return entity.get("human_veto") or entity.get("workflow") == "rejected" or (
        entity["state"] != "V" and any(h.get("decision") == "reject" for h in entity.get("history", [])))


def build_plan(root, audit, *, memory=None, expected_records=None):
    """Validate every source and both future events before allowing publication."""
    root = Path(root).resolve()
    memory = memory or PrecisionMemory(root, resolve_encoder(root, None))
    if memory.root != root:
        raise ValueError("memory instance and selected root disagree")
    if audit.get("format") != AUDIT_FORMAT:
        raise ValueError("unsupported audit format")
    rows = audit.get("records")
    if not isinstance(rows, list) or not rows:
        raise ValueError("audit requires reviewed records")
    if expected_records is not None and len(rows) != expected_records:
        raise ValueError("audit record count differs from the required deployment count")
    declared_count = audit.get("audit_summary", {}).get("confirmed_records")
    if declared_count is not None and declared_count != len(rows):
        raise ValueError("audit summary and record count disagree")
    reviewer = _text(audit.get("reviewer"), "actual reviewer")
    by_id = {row["id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("duplicate audit target")
    events = memory._load_events()
    entities = memory._project(events)
    original_events = events[:]
    raw = {}
    for entity_id, row in by_id.items():
        path, _ = _source(root, row["canonical_path"], _text(row.get("canonical_sha256"), "canonical SHA256"))
        meta, body = read_record(path)
        _, evidence = _source(root, row["evidence_path"], _text(row.get("evidence_sha256"), "evidence SHA256"))
        if meta.get("id") != entity_id or meta.get("status") != "confirmed" or meta.get("evidence_path") != row["evidence_path"]:
            raise ValueError(f"canonical record is not the audited confirmed target: {entity_id}")
        entity = entities.get(entity_id)
        if not entity or entity["kind"] != "fact" or entity.get("legacy_status") != "confirmed" or entity["state"] != "V":
            raise ValueError(f"target must remain an inherited confirmed V fact: {entity_id}")
        if entity["input"]["text"] != body or entity["input"].get("canonical_path") != row["canonical_path"]:
            raise ValueError("target does not reference the audited canonical source")
        raw[entity_id] = (body, evidence)
        temporal = row.get("disposition")
        quotes = row.get("current_quotes")
        if temporal not in ("ongoing", "historical_only", "unknown") or not isinstance(quotes, list):
            raise ValueError("invalid audited applicability scope")
        if bool(quotes) != (temporal == "ongoing") or len(set(quotes)) != len(quotes):
            raise ValueError("ongoing requires distinct original quotes; other modes cannot select current text")
        for quote in [row.get("basis_quote"), *quotes]:
            _text(quote, "audited quote")
            if quote not in body or quote not in evidence:
                raise ValueError(f"audited quote is not exact source/evidence text: {entity_id}")
        _text(row.get("project"), "project")
        _text(row.get("reason"), "qualification reason")
        _text(row.get("topic_review_reason"), "independent topic review reason")
        if not isinstance(row.get("approved_topics"), list):
            raise ValueError("explicit approved_topics list required; reused_topics is not approval")
        seen_labels = set()
        for topic in row["approved_topics"]:
            label = _text(topic.get("label"), "approved topic label")
            quote = _text(topic.get("support_quote"), "approved topic support quote")
            if len(label) > 120 or "\n" in label or label.casefold() in seen_labels:
                raise ValueError("invalid or duplicate approved topic label")
            seen_labels.add(label.casefold())
            if quote not in body or quote not in evidence:
                raise ValueError("approved topic quote lacks exact canonical and evidence support")
            if temporal == "ongoing" and not any(quote in selected for selected in quotes):
                raise ValueError("membership support must lie within a final qualified current excerpt")

    def citation(entity_id, quote):
        entity = entities.get(entity_id)
        if not entity or entity["kind"] != "fact":
            raise ValueError("relationship citation must name an existing fact")
        if entity_id not in raw:
            path = entity["input"].get("canonical_path")
            if not path:
                raise ValueError("cross-record audit basis must be a legacy canonical source")
            meta, body = read_record(_source(root, path)[0])
            evidence = _source(root, meta["evidence_path"])[1]
            raw[entity_id] = body, evidence
        if not isinstance(quote, str) or not quote or any(quote not in text for text in raw[entity_id]):
            raise ValueError(f"relationship basis is not an exact source/evidence quote: {entity_id}")
        return {"id": entity_id, "revision": entity["revision"], "quote": quote}

    fingerprint = digest(audit)[:32]
    qualification_id = "legacy-qualify-" + fingerprint
    directory_id = "legacy-directories-" + fingerprint
    phases, policy_context = [], []
    old_qualification = next((event for event in events if event["request_id"] == qualification_id), None)
    qualification_ops = []
    for entity_id, row in sorted(by_id.items()):
        entity = entities[entity_id]
        scope = {"temporal": row["disposition"], "project": row["project"], "current_quotes": row["current_quotes"]}
        citations = [citation(entity_id, quote) for quote in dict.fromkeys([row["basis_quote"], *row["current_quotes"]])]
        reason = row["reason"]
        for relationship in audit.get("relationships", []):
            if entity_id not in relationship.get("old", []):
                continue
            newer = relationship.get("new")
            if newer in entities:
                citations.append(citation(newer, relationship.get("basis")))
                reason += "\nCross-record scope basis: " + str(relationship.get("scope", ""))
            else:
                if isinstance(newer, str) and newer.startswith("l1_"):
                    raise ValueError("relationship references a missing factual record")
                context = {"target": entity_id, "basis": newer, "scope": relationship.get("scope"),
                           "kind": "current_deployment_authorization_not_a_stored_fact"}
                policy_context.append(context)
                reason += "\nCurrent deployment authorization (review context only, not a factual memory or fabricated citation): " + str(newer) + "; " + str(relationship.get("scope", ""))
        matches = entity["workflow"] == "qualified" and all(entity["input"].get(key) == value for key, value in scope.items())
        if old_qualification:
            old_op = next((op for op in old_qualification["operations"] if op["target"] == entity_id), None)
            if not matches or (old_op and entity["head"] != digest({"event": old_qualification["hash"], "operation": old_op})):
                raise ValueError("previously published qualification has changed; require a fresh independent audit")
        elif not matches:
            qualification_ops.append(_review(entity, "qualify", reason, citations, reviewer, scope=scope))
    if old_qualification:
        qualification_ops = old_qualification["operations"]
    elif qualification_ops:
        event = _event(events, qualification_ops, qualification_id, timestamp(memory.clock()))
        entities = memory._project(events + [event])
        events = events + [event]
    phases.append({"name": "qualification", "request_id": qualification_id,
                   "status": "already_published" if old_qualification else "pending" if qualification_ops else "nothing_to_do",
                   "operations": qualification_ops})

    rejected, aliases, checked = legacy_rejections(root)
    skipped, grouped = [], {}
    for entity_id, row in sorted(by_id.items()):
        for topic in row["approved_topics"]:
            label = topic["label"]
            blocked = _rejection_for(label, rejected, aliases)
            if blocked or row["disposition"] == "unknown":
                skipped.append({"id": entity_id, "label": label,
                                "reason": "canonical_legacy_rejection" if blocked else "applicability_unknown",
                                "decisions": blocked})
                continue
            canonical_label = canonical_concept(label)
            key = normalized_concept_key(canonical_label)
            if not key:
                raise ValueError("approved label has no unambiguous legacy canonical key")
            group = grouped.setdefault(key, {"label": canonical_label, "members": {}, "approved_labels": set()})
            group["approved_labels"].add(label)
            group["members"].setdefault(entity_id, set()).add(topic["support_quote"])
    topics = {}
    for entity in entities.values():
        if entity["kind"] == "topic":
            key = normalized_concept_key(entity["input"]["label"])
            if key in topics:
                raise ValueError("existing directories have duplicate canonical identities; explicit reconciliation required")
            topics[key] = entity
    relations = {(entity["input"]["source_id"], entity["input"]["target_id"]): entity
                 for entity in entities.values() if entity["kind"] == "membership"}
    directory_ops = []
    for key, group in sorted(grouped.items()):
        topic = topics.get(key)
        if topic and _is_adverse(topic):
            skipped.append({"label": group["label"], "reason": "existing_v2_directory_rejection", "id": topic["id"]})
            continue
        support_quotes = {entity_id: sorted(quotes)[0] for entity_id, quotes in group["members"].items()}
        if topic is None:
            operation = {"op": "topic", "id": "p_topic_" + digest(key)[:24], "label": group["label"],
                         "description": "Reviewed index directory for " + group["label"] + "; not an independent fact.",
                         "supports": sorted(support_quotes)}
            if operation["id"] in entities:
                raise ValueError("deterministic topic ID collision")
            directory_ops.append(operation)
            topic = _new_entity(operation)
        if topic["state"] != "V":
            if not set(topic["input"]["supports"]).issubset(support_quotes):
                skipped.append({"label": group["label"], "id": topic["id"], "reason": "existing_pending_topic_has_unaudited_supports"})
                continue
            citations = [citation(entity_id, support_quotes[entity_id]) for entity_id in topic["input"]["supports"]]
            reasons = sorted({by_id[entity_id]["topic_review_reason"] for entity_id in support_quotes})
            directory_ops.append(_review(topic, "confirm", "Independent directory approval for explicitly approved labels " + ", ".join(sorted(group["approved_labels"])) + ": " + "\n".join(reasons), citations, reviewer))
        for entity_id, quotes in sorted(group["members"].items()):
            member = relations.get((entity_id, topic["id"]))
            if member and _is_adverse(member):
                skipped.append({"id": entity_id, "label": group["label"], "membership_id": member["id"], "reason": "existing_v2_membership_rejection"})
                continue
            expected_scope = {entity_id: scope_version(entities[entity_id])}
            if member and member["state"] == "V" and member.get("scope_versions") == expected_scope:
                continue
            if member is None:
                operation = {"op": "membership", "id": "p_member_" + digest([entity_id, topic["id"]])[:24],
                             "source_id": entity_id, "target_id": topic["id"]}
                if operation["id"] in entities:
                    raise ValueError("deterministic membership ID collision")
                directory_ops.append(operation)
                member = _new_entity(operation)
            directory_ops.append(_review(member, "confirm", "Independent membership approval for " + group["label"] + ": " + by_id[entity_id]["topic_review_reason"],
                                         [citation(entity_id, quote) for quote in sorted(quotes)], reviewer, expected_scope_versions=expected_scope))
    old_directory = next((event for event in original_events if event["request_id"] == directory_id), None)
    if old_directory:
        directory_ops = old_directory["operations"]
        for operation in directory_ops:
            if operation["op"] == "review":
                entity = entities[operation["target"]]
                if entity["head"] != digest({"event": old_directory["hash"], "operation": operation}) or entity["state"] != "V":
                    raise ValueError("published directory/member review changed; do not replay over a newer decision")
    elif directory_ops:
        event = _event(events, directory_ops, directory_id, timestamp(memory.clock()))
        memory._project(events + [event])  # Full second-event validation, no writes.
    phases.append({"name": "directories", "request_id": directory_id,
                   "status": "already_published" if old_directory else "pending" if directory_ops else "nothing_to_do",
                   "operations": directory_ops})
    return {"mode": "dry_run", "root": str(root), "audit_fingerprint": fingerprint, "reviewer": reviewer,
            "records": len(rows), "phases": phases, "skipped": skipped,
            "canonical_reviews_checked": checked, "legacy_rejected_ids_preserved": sorted(rejected),
            "approved_topic_mapping": [{"canonical": group["label"], "approved_labels": sorted(group["approved_labels"])} for _, group in sorted(grouped.items())],
            "policy_context_not_facts": policy_context, "automatic_fact_creation": False,
            "canonical_source_hashes": canonical_hashes(root)}


def publish_qualification(root, audit, *, apply=False, memory=None, expected_records=None):
    root = Path(root).resolve()
    memory = memory or PrecisionMemory(root, resolve_encoder(root, None))
    plan = build_plan(root, audit, memory=memory, expected_records=expected_records)
    if not apply:
        return plan
    results = []
    for phase in plan["phases"]:
        if phase["operations"]:
            # append rechecks revisions/heads under the common writer lock and
            # repairs an already durable but unpublished event on resume.
            results.append({"phase": phase["name"], **memory.append(phase["operations"], request_id=phase["request_id"])})
    if canonical_hashes(root) != plan["canonical_source_hashes"]:
        raise ValueError("canonical source changed during qualification; publication requires inspection")
    return {**plan, "mode": "applied", "publications": results, "canonical_unchanged": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--expected-records", type=int, default=50)
    parser.add_argument("--apply", action="store_true", help="Explicitly publish the two validated event batches")
    args = parser.parse_args()
    result = publish_qualification(args.root, json.loads(args.audit.read_text(encoding="utf-8")),
                                   apply=args.apply, expected_records=args.expected_records)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
