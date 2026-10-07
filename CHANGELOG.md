# Changelog

## 2.0.8 - 2026-10-07

- Escape readable headings and link aliases in one pass so literal backticks
  and other Markdown punctuation render as the same name used in the filename.
- Verify decoded display labels against the unified naming contract and retain
  the existing protection against injected headings and links.
- Keep the naming convention, canonical content, review state and retrieval
  index unchanged from the preceding local naming snapshot.

## 2.0.7 - 2026-10-07

- Unify V2 readable names across filenames, headings, index links, facts,
  topics, families, memberships and associations.
- Retain literal source language and categorical warnings. Remove only
  Markdown scaffolding; mark shortened parts and keep both relation endpoints.
- Keep one normal record ID in filenames; disambiguate only unsafe, overlong
  or case-colliding IDs. Preserve complete canonical IDs in page metadata.
- Preserve center names, project directories, recording-time navigation,
  source links and logical graph relationships. Archive the prior complete view.
- Change only generated maintenance presentation, not retrieval, review
  permissions, canonical records, evidence or the SQLite index.

## 2.0.6 - 2026-10-05

- Publish a reviewed V2 source snapshot on the existing public history without
  pushing private development commits or migration audits.
- Generalize installation paths, include the original design question list,
  and replace the private preflight report with public acceptance boundaries.
- Omit memory-backup bundles and their obsolete bundled checksums. Preserve
  generic synthetic tests and credential-free configuration examples.
- Keep all Python and Obsidian-plugin program bytes identical to local 2.0.5;
  this update does not change retrieval, canonical memory, or private settings.

## 2.0.5 - 2026-10-05

- Remove direct overview backlinks from all object pages. Each object returns
  to its folder center; the overview connects only to the nine centers.
- Preserve the existing provenance, cited reviews, topic membership, and
  association links without changing canonical content or retrieval state.

## 2.0.4 - 2026-10-05

- Give the nine centers distinct filenames derived from their containing
  folder, so graph labels identify the category rather than repeating one name.
- Update every generated center link and preserve those names across explicit
  refreshes. Keep entity paths, membership, sources, and retrieval state unchanged.

## 2.0.3 - 2026-10-05

- Give each of the nine maintenance folders a complete recursive center index,
  retain empty categories, and connect every object back to its center.
- Consolidate the detached category lists into those centers; preserve original
  recording-time order and expose exact center membership in the display manifest.
- Link fact views to their matching canonical originals and explicitly recorded
  existing evidence. Reject unsafe or unrelated paths; create no facts, evidence,
  associations, reviews, or retrieval-index changes.

## 2.0.2 - 2026-10-05

- Distinguish reviewed-but-unconfirmed records from never-reviewed records in
  the maintenance view without changing factual approval or time semantics.
- Preserve original recording-time navigation order and never invent a default
  effective date or background confirmation process.

## 2.0.1 - 2026-10-05

- Consolidate generated V2 Obsidian views into one stable home and one current
  tree, with fact-category/project folders and separate topic/relation folders.
- Preserve old display snapshots outside the memory vault; rollback to the
  complete preceding view if publication fails. Canonical sources and the
  retrieval index are unchanged.
- Keep readable source-excerpt filenames, stable record IDs, separate time and
  review details, and category navigation. Reject unsafe or colliding paths.

## 2.0.0 - 2026-10-02

- Add explicit V2 two-stage precision retrieval, append-only canonical inputs
  and judgment events, time qualifications, independently reviewed topic
  memberships, read-only staged MCP queries, and AI review interfaces.
- Preserve source records during migration. Runtime activation and complete
  retrieval-quality acceptance are separate from program-test completion.

## 1.5.10 - 2026-07-29

- Reuse the activation from `memory_awareness` for a same-query
  `memory_recall` for 30 seconds, so the staged MCP protocol does not rescan
  L1 summaries in SQLite before returning the cards.

## 1.5.9 - 2026-07-29

- Replace generated L3 page narratives that repeated L1 summaries with a
  concept-level support digest. L1 facts remain available only as linked,
  traceable evidence.

## 1.5.8 - 2026-07-29

- Treat punctuation and whitespace variants of an L3 label as the same named
  concept, preventing deterministic concept-ID collisions during indexing.
- Make memory writes rollback-safe: canonical evidence and record files are
  published only after indexing succeeds, and failed indexing leaves no new
  orphan files.
- Recover a matching, previously stranded canonical proposed record on retry
  instead of creating another duplicate candidate.

## 1.5.7 - 2026-07-29

- Reuse a memory's embedding during write-time topic routing and L1 indexing,
  eliminating repeated local embedding requests that could make MCP proposals
  time out.
- Keep the MCP stdio session alive when an unexpected write, database, or
  encoder error occurs; callers receive a structured tool error instead.

## 1.5.6 - 2026-07-27

- Add elected primary L3F membership: each topic has at most one family that
  represents it during routing, plus at most one browse-only secondary family.
- Score the primary representative using semantic affinity, confirmed L1
  evidence overlap, and a bounded breadth penalty.
- Suspend a proposed family before confirmation when one of its members already
  has two confirmed families; expose the reason in the maintenance dashboard.
- Add a `concept-family reconcile` migration command for existing family
  overlaps, and show primary versus cross-family roles on generated family pages.

## 1.5.5 - 2026-07-27

- Keep L2 episodes as shared context only; each L1 now connects directly to its
  own L3 concepts, preventing one study session from merging all member topics.
- Restrict L3 support, topic scoping, semantic stability, and generated
  Obsidian pages to direct L1-to-L3 semantic links.
- Add rebuild regression coverage for separate L3 membership inside one shared
  episode.

## 1.5.4 - 2026-07-27

- Automatically resolve obsolete `needs_review` maintenance issues when their
  L1 candidate is confirmed, archived, rejected, or no longer exists.
- Add a generated Obsidian `01 当前运行状态` page for the current runtime,
  canonical database, consolidation time, and live maintenance count.
- Mark the `Release` topic as historical and link it from the homepage without
  presenting historical version, branch, or test details as current state.

## 1.5.3 - 2026-07-27

- Make `memory.sqlite3` the explicit canonical SQLite path. Detect a legacy
  `.neural-memory/index.sqlite`, preserve it, and record whether it was ignored
  or copied into the canonical path.
- Correct L3-to-L1 evidence traversal. Only confirmed L3 nodes with at least
  one confirmed L1 trace can participate in topic matching, activation, or L3F
  routing; unsupported confirmed L3 nodes become recoverable `stale` nodes.
- Add a runtime-release contract: the runnable app is a Git checkout of the
  same tagged source that contains the full test suite.

## 1.5.2 - 2026-07-27

- Restrict awareness, recall, reconsolidation, semantic stability, and L3F
  family-support weighting to confirmed records.
- Keep proposed memories and upper-layer candidates visible for review without
  allowing them to influence retrieval or long-term structure.
- Add regression coverage for the core retrieval, MCP, stability, and L3F
  candidate-isolation boundary.

## 1.5.1 - 2026-07-27

- Prefer existing L3 topic matches when indexing new memories, retaining all
  strong matches so one L1 can belong to multiple topics.
- Allow genuinely unmatched explicit topic hints to create new candidates
  without recreating topics already connected to the memory.
- Preserve experience-driven L3 emergence from clusters of confirmed L1 traces.

## 1.5.0 - 2026-07-27

- Give larger confirmed L3F families a bounded routing bonus based on member
  L3 count and unique active L1 support; keep the family relevance gate and
  member L3 scoring unchanged.
- Move semantic review, concept identity, duplicate-decision, and L3F family
  records into hidden `<root>/.neural-memory/` backend storage.
- Require English structural labels for new memory writes while preserving the
  original language of memory bodies; normalize known Chinese aliases before
  indexing.
- Improve multilingual L3F triggering with canonical English aliases and add
  the separately calibrated `family_gate_threshold` setting.
- Preserve compatibility with v1.4 encoder configurations: omitted
  `family_size_bonus_cap` defaults to `0.08`, and existing memory stores need
  no migration.
- Expand regression coverage to 62 automated tests.

## 1.4.0 - 2026-07-26

- Promote confirmed L3F families into the first-stage semantic router.
- Search matched family members and independent L3 concepts together.
- Suppress individual competition from unselected family members.
- Add a full-L3 safety fallback when family and independent routes are weak.
- Aggregate shared L4/L5 family relationships and expose L3F routing in MCP.
- Expand regression coverage to 58 automated tests.

## 1.3.0 - 2026-07-26

- Add the non-renumbering L3F concept-family layer.
- Group related L3 concepts without merging or deleting them.
- Preserve stable L3F identity and human decisions through index rebuilds.
- Add Obsidian family pages, maintenance review, collapsed home navigation, and CLI review.
- Expand regression coverage to 56 automated tests.

## 1.2.0 - 2026-07-26

- Add 24-hour startup catch-up consolidation guarded across processes.
- Preserve stable identities for emergent and explicitly named L3 concepts.
- Propose likely duplicate L3 concepts without automatic merging.
- Add human merge-left, merge-right, and distinct decisions in Obsidian and CLI.
- Persist concept identities, aliases, and duplicate decisions as canonical Markdown.
- Expand regression coverage to 52 automated tests.

## 1.1.0 - 2026-07-26

- Add experience-driven L3 emergence from repeated confirmed L1 traces.
- Add trace stability, reactivation counts, retention weighting, reconsolidation, and plastic synapse decay.
- Keep forgetting non-destructive: canonical Markdown memory and evidence are never removed by consolidation.
- Add Obsidian review of emergent concepts and their supporting L1 connections.
- Persist concept confirmation and suppression decisions as canonical Markdown so rebuilds preserve human governance.
- Add the `consolidate` command and optional `recall --learn` / MCP `learn` reconsolidation.
- Expand regression coverage to 45 automated tests.

## 1.0.6 - 2026-07-22

- Compile active English L4 procedures and L5 persona/model records into real Obsidian relation pages, instead of unresolved WikiLink placeholders.
- Link every generated relation page back to its L3 topics, following both direct L3 → L5 and L3 → L4 → L5 routes.
- Exclude legacy non-English structural labels from generated relation links and pages.
- Expand regression coverage from 41 to 42 tests.

## 1.0.5 - 2026-07-22

- Follow L3 → L2 episode → L1 routes while compiling topic-page memory links, preventing confirmed episodic memories and evidence from becoming isolated Obsidian nodes.
- Verify automatic Obsidian recompilation after a successful review submission.
- Expand regression coverage from 40 to 41 tests.

## 1.0.4 - 2026-07-22

- Move rejected L1 records and unshared evidence together into hidden, backup-safe `vault/.rejected/` storage instead of leaving active-vault residue.
- Add recoverable `restore-rejected` and `archive-orphan-evidence` commands.
- Detect unreferenced evidence in health checks.
- Expand regression coverage from 38 to 40 tests.

## 1.0.3 - 2026-07-22

- Prune L3 semantic topics, L4 procedures, and their synapses when rejecting an L1 memory leaves them unreachable from every active L1.
- Do not regenerate upper layers for rejected or archived canonical records during index rebuilds.
- Require English-only L3 topic and L4 procedure labels for new records; skip legacy non-English structural labels during rebuilds.
- Expand regression coverage from 35 to 38 tests.

## 1.0.2 - 2026-07-22

- Refresh the generated Obsidian view immediately after MCP or lifecycle-hook proposals so new canonical records do not appear as temporary orphan nodes.
- Link every proposed L1 memory and its evidence from the Obsidian maintenance center so the human-review queue is directly reachable.
- Add explicit Obsidian checkboxes for Confirm, Needs revision, and Incorrect/reject; `sync-obsidian` applies only a single unambiguous human selection.
- Add a desktop Obsidian plugin with a maintenance-page submit button, ribbon action, and command-palette action. Review choices are applied only after the user explicitly submits them.
- Expand regression coverage from 33 to 35 tests.

## 1.0.1 - 2026-07-22

- Canonicalize L3 topic aliases and suppress structural pseudo-topics.
- Scope recall to the strongest L3 route; continuation queries may include its parent route.
- Restrict Obsidian topic narratives to direct active L1 members.
- Add canonical memory/evidence links and an auditable archive page.
- Hide L6 routing nodes from Obsidian while retaining them in SQLite.
- Remove stale generated topic pages and normalize case-only filename changes.
- Preserve upper-node status precedence during indexing.
- Expand regression coverage from 26 to 33 tests.
- Expand semantic A/B evaluation from 12 to 13 cases, gate neural awareness on direct evidence instead of spread activation, and calibrate the English Qwen sample threshold to 0.55.
- Add a complete English installation and operations guide in `USAGE.md`.

## 1.0.0 - 2026-07-21

- Initial standalone release with L0-L6 memory, staged retrieval, human review, MCP, lifecycle hooks, Obsidian views, local embeddings, locking, backup and verified restore.
