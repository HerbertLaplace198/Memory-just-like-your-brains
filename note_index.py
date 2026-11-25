"""A live, metadata-only catalog of Markdown files in one Obsidian vault."""

from __future__ import annotations

import os
import re
import stat
import unicodedata
from pathlib import Path
from urllib.parse import quote


def _search_key(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.findall(r"[^\W_]+", normalized))


def search_notes(root: Path, *, query: str = "", offset: int = 0, limit: int = 10) -> dict:
    if not isinstance(query, str) or len(query) > 512:
        raise ValueError("query must be a string of at most 512 characters")
    if type(offset) is not int or offset < 0:
        raise ValueError("offset must be a nonnegative integer")
    if type(limit) is not int or not 1 <= limit <= 50:
        raise ValueError("limit must be an integer between 1 and 50")

    stripped = query.strip()
    query_key = _search_key(re.sub(r"\.md$", "", stripped, flags=re.IGNORECASE))
    terms = query_key.split()
    if stripped and not terms:
        raise ValueError("query must contain a letter or number")

    matches: list[tuple[int, str, Path]] = []
    scan_failed = False

    def record_error(_error: OSError) -> None:
        nonlocal scan_failed
        scan_failed = True

    for directory, folders, files in os.walk(root, onerror=record_error, followlinks=False):
        folders[:] = [folder for folder in folders if not folder.startswith(".")]
        for filename in files:
            if filename.startswith(".") or filename[-3:].casefold() != ".md":
                continue
            path = Path(directory) / filename
            relative = path.relative_to(root)
            title_key = _search_key(path.stem)
            path_key = _search_key(relative.with_suffix("").as_posix())
            if not all(term in path_key for term in terms):
                continue
            try:
                if not stat.S_ISREG(path.lstat().st_mode):
                    continue
            except FileNotFoundError:
                continue
            except OSError as error:
                record_error(error)
                continue
            if not terms:
                rank = 0
            elif query_key in (title_key, path_key):
                rank = 0
            elif query_key in title_key:
                rank = 1
            elif all(term in title_key for term in terms):
                rank = 2
            else:
                rank = 3
            matches.append((rank, relative.as_posix().casefold(), relative))

    matches.sort()
    notes = [
        {
            "title": path.stem,
            "path": path.as_posix(),
            "obsidian_url": "obsidian://open?path=" + quote(str(root / path), safe=""),
        }
        for _, _, path in matches[offset:offset + limit]
    ]
    end = offset + limit
    return {
        "source": "obsidian_notes",
        "status": "partial" if scan_failed else "complete",
        "total_matches": len(matches),
        "next_offset": end if end < len(matches) else None,
        "notes": notes,
    }
