# Runtime release contract

The running MCP application must be a normal Git checkout of the one public
repository, on `main` or an explicitly checked-out release tag. Do not copy
individual Python files into a separate application directory.

## Required layout

- `app/` is the runnable Git checkout and contains `neural_memory.py`,
  `mcp_server.py`, and all `test_*.py` files.
- The memory root is separate from the checkout. Its canonical human records
  remain Markdown; its only live SQLite index is `<memory-root>/memory.sqlite3`.
- `<memory-root>/.neural-memory/index.sqlite` is legacy-only. It is preserved
  and recorded in `legacy-index.sqlite.json`; it is never selected as the live
  database.

## Release procedure

1. Run the complete test suite in the Git checkout.
2. Commit the verified checkout and create an explicit release tag. A local
   release does not authorize publishing private files or pushing to a remote.
3. Update the runtime checkout to that exact tag or `main` commit.
4. Run the same test suite in `app/`. For V2, verify `python3
   precision_adapter.py --root <memory-root> doctor` reports a healthy index
   at `memory.sqlite3`. The legacy doctor deliberately refuses a migrated root.
5. Start the MCP service with `--retrieval-mode v2 --allow-ai-review`, restart
   the client's MCP connection, and verify an actual client query returns
   protocol 2. A standalone subprocess test does not prove client reconnection.

Before a V1-to-V2 cutover, preserve a fresh consistent memory snapshot, the
previous code tag, client configuration, installed plugin and legacy job
configuration. Disable the old consolidation job persistently and stop all
exactly identified old MCP processes before migration. Do not replace live
canonical files with a stale staging copy. Review qualifications and directory
memberships are appended separately; pending and archived records stay excluded.

The runtime checkout must stay clean. Local experiments belong in a separate
working directory or a tagged release, not in the live application directory.
