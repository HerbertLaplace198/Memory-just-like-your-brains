"""Explicit, local-only V1 snapshot/import. Never overwrites a canonical record.

The pinned manifest inherits old review statuses, not unrecorded valid-time or
adoption-time claims. Temporal qualification is a separate, cited review.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import shutil
import sqlite3
from collections import Counter
from pathlib import Path

from neural_memory import read_record, resolve_encoder
from precision_memory import PrecisionMemory, digest, packed, timestamp, utc


def canonical_hashes(root: Path) -> dict:
    result = {}
    for folder in (root / "vault", root / ".neural-memory"):
        for path in sorted(folder.rglob("*.md")):
            relative = path.relative_to(root)
            if relative.parts[:2] == (".neural-memory", "precision"):
                continue
            if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
                raise ValueError("canonical symlink is not eligible for automatic migration")
            result[str(relative)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def snapshot(source: Path, destination: Path) -> dict:
    source, destination = source.resolve(), destination.resolve()
    if destination.exists() or destination.is_relative_to(source):
        raise ValueError("backup destination must be new and outside the source")
    if not (source / "memory.sqlite3").is_file():
        raise ValueError("source database missing")
    if any(p.is_symlink() for p in source.rglob("*")):
        raise ValueError("snapshot refuses symlinks")
    destination.mkdir(parents=True)
    with (source / ".write.lock").open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        before = canonical_hashes(source)
        target = destination / "memory"
        shutil.copytree(source, target, ignore=shutil.ignore_patterns("memory.sqlite3", "memory.sqlite3-wal", "memory.sqlite3-shm", ".write.lock"))
        with contextlib.closing(sqlite3.connect((source / "memory.sqlite3").as_uri() + "?mode=ro", uri=True)) as original:
            with contextlib.closing(sqlite3.connect(target / "memory.sqlite3")) as copied:
                original.backup(copied)
                if copied.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                    raise ValueError("backup database failed integrity check")
        if canonical_hashes(source) != before or canonical_hashes(target) != before:
            raise ValueError("source changed during snapshot or backup hashes differ")
        report = {"format": "neural-memory-snapshot/v1", "source": str(source),
                  "captured_at": utc(), "canonical_hashes": before,
                  "canonical_files": len(before), "database_integrity": "ok"}
        PrecisionMemory._append_file(destination / "snapshot.md", report,
                                     "Recovery snapshot. Contains private canonical records; never publish to a repository.")
        return {"backup": str(destination), "canonical_files": len(before), "database_integrity": "ok"}


def make_manifest(root: Path, project_scopes: dict | None = None) -> dict:
    # The caller holds the shared writer lock. A second hash pass also refuses
    # edits from non-cooperating tools instead of pinning new file bytes to a
    # stale statement/status that was read earlier in this loop.
    before = canonical_hashes(root)
    records = {}
    for path in sorted((root / "vault" / "memories").glob("*.md")):
        metadata, body = read_record(path)
        if metadata.get("format") != "neural-memory-record/v2" or metadata.get("id") != path.stem:
            raise ValueError("unsupported legacy record")
        status = metadata.get("status")
        if status not in ("confirmed", "proposed", "archived"):
            raise ValueError("unsupported legacy review status")
        evidence_path = (root / metadata["evidence_path"]).resolve()
        if not evidence_path.is_relative_to(root.resolve()):
            raise ValueError("evidence path escapes source")
        # V1 evidence files may be plain Markdown rather than ---json records.
        # Preserve every byte as source text; never strip or reinterpret it.
        evidence = evidence_path.read_text(encoding="utf-8")
        source = "legacy:canonical-import"
        operation = {"op": "legacy_fact", "id": path.stem, "text": body,
                     "evidence": "Canonical recorded statement (not necessarily a verbatim user quote):\n" + body +
                                 "\n\nOriginal evidence:\n" + evidence,
                     "source": source, "source_kind": "authorized_source",
                     "authorization": "Owner-authorized exact legacy import; prior review status is inherited, not freshly verified.",
                     "project": (project_scopes or {}).get(path.stem) or metadata.get("domain") or "legacy-unscoped", "temporal": "unknown",
                     "legacy_domain": metadata.get("domain"),
                     "legacy_source": metadata.get("source"), "canonical_path": str(path.relative_to(root))}
        records[path.stem] = {"created_at": timestamp(metadata["created_at"]), "status": status,
                              "operation": operation, "declared_topics": metadata.get("concepts", [])}
    if not records:
        raise ValueError("no legacy records to migrate")
    if canonical_hashes(root) != before:
        raise ValueError("canonical sources changed while constructing the migration manifest")
    return {"format": "neural-memory-legacy-manifest/v1", "files": before, "records": records}


def import_snapshot(root: Path, memory: PrecisionMemory | None = None, project_scopes: dict | None = None) -> dict:
    root = root.resolve()
    memory = memory or PrecisionMemory(root, resolve_encoder(root, None))
    if memory.root != root:
        raise ValueError("migration source and publication root must be identical")
    with memory._writer():
        manifest = make_manifest(root, project_scopes)
        policy = {"sources": ["legacy:canonical-import", "user:explicit"], "ai_review": True,
                  "migration_manifest": digest(manifest)}
        memory._append_file(memory.backend / "migration.md", manifest,
                            "Pinned source hashes and inherited legacy status. No temporal inference or automatic approval.")
        memory._append_file(memory.backend / "policy.md", policy)
    result = memory.append([r["operation"] for r in manifest["records"].values()], request_id="legacy-import-" + digest(manifest))
    return {**result, "records": len(manifest["records"]),
            "inherited_statuses": dict(Counter(r["status"] for r in manifest["records"].values())),
            "canonical_unchanged": canonical_hashes(root) == manifest["files"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    backup = sub.add_parser("snapshot")
    backup.add_argument("--source", type=Path, required=True)
    backup.add_argument("--destination", type=Path, required=True)
    migrate = sub.add_parser("import")
    migrate.add_argument("--root", type=Path, required=True)
    migrate.add_argument("--project-scopes", type=Path, help="Explicit reviewed ID-to-project mapping; changes index scope only")
    args = parser.parse_args()
    result = snapshot(args.source, args.destination) if args.command == "snapshot" else import_snapshot(args.root, project_scopes=json.loads(args.project_scopes.read_text()) if args.project_scopes else None)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
