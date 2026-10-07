from __future__ import annotations

import hashlib
import html
import json
import re
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from neural_memory import HashEncoder, read_record, write_record
from precision_memory import PrecisionMemory, digest
from precision_obsidian import CATEGORIES, FOLDERS, CENTER_FILENAMES, STALE_RELATION, _category, _display_titles, _excerpt, _inline, _page_paths, _safe_source_path, _source_paths, compile_view


class PrecisionObsidianTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve() / "memory"
        self.now = "2026-10-02T12:00:00Z"
        self.memory = PrecisionMemory(self.root, HashEncoder(dimensions=64), clock=lambda: self.now)
        self.memory.initialize(["user:test"])
        self.sequence = 0

    def tearDown(self):
        self.memory.close()
        self.temporary.cleanup()

    def append(self, operations):
        self.sequence += 1
        self.memory.append(operations, request_id=f"view-test-{self.sequence}")

    def fact(self, identifier="f1", text="Use precise existing memories", **extra):
        return {"op": "fact", "id": identifier, "text": text, "evidence": text,
                "source": "user:test", "source_kind": "user_statement", "authorization": "User explicitly supplied this statement",
                "project": "Test", "temporal": "timeless", **extra}

    def cite(self, fact):
        return {"id": fact["id"], "revision": digest(fact), "quote": fact["text"]}

    def review(self, entity, citations, **extra):
        packet = self.memory.review_packet(entity["id"])
        return {"op": "review", "target": entity["id"], "revision": packet["expected_revision"],
                "previous": packet["expected_previous"], "actor": "ai", "reviewer": "test AI reviewer",
                "decision": "confirm", "reason": "Explicit original source supports this judgment", "citations": citations, **extra}

    def confirmed(self, fact):
        self.append([fact])
        self.append([self.review(fact, [self.cite(fact)])])

    def page(self, result, identifier):
        return self.root / result["entity_paths"][identifier]

    def test_stable_home_links_complete_versioned_snapshot_and_counts(self):
        current = self.fact()
        pending = self.fact("pending")
        self.confirmed(current)
        self.append([pending])
        result = compile_view(self.memory)
        self.assertEqual(Path(result["stable_path"]), self.root / "obsidian-view/precision-v2/首页.md")
        self.assertEqual(result["counts"]["当前可用"], 1)
        self.assertEqual(result["counts"]["待审核或时间待核"], 1)
        self.assertEqual(set(result["counts"]), set(CATEGORIES))
        stable = Path(result["stable_path"]).read_text()
        snapshot_relative = Path(result["path"]).relative_to(self.root).with_suffix("").as_posix()
        self.assertIn(f"[[{snapshot_relative}|打开当前维护总览]]", stable)
        self.assertIn("不会自动作出 AI 审核结论", stable)
        self.assertEqual(result["pages"], len(FOLDERS) + 4)

    def test_fact_titles_are_source_extracts_with_project_and_separate_id(self):
        fact = self.fact(text="Old instruction no longer applies. Keep only this existing rule.", temporal="unknown")
        self.confirmed(fact)
        self.append([self.review(fact, [self.cite(fact)], decision="qualify", scope={
            "temporal": "ongoing", "current_quotes": ["Keep only this existing rule."]})])
        result = compile_view(self.memory)
        text = self.page(result, "f1").read_text()
        self.assertEqual(text.splitlines()[0], "# 记忆 · 当前可用 · Test · 「Keep only this existing rule.」")
        self.assertIn("记录 ID：f1", text)
        home = (self.root / result["center_paths"]["01 当前可用"]).read_text()
        self.assertIn("|记忆 · 当前可用 · Test · 「Keep only this existing rule.」]]", home)
        self.assertIn("ID：f1", home)
        original = "只摘录原文，不生成新的概括。第二句话不放入标题。"
        self.assertEqual(_excerpt(original), "只摘录原文，不生成新的概括。")
        self.assertEqual(_excerpt("长" * 90), "长" * 60 + "…")

    def test_unconfirmed_and_archived_titles_keep_original_and_warning(self):
        pending = {"id": "pending", "kind": "fact", "input": {"project": "Test", "text": "Unconfirmed source sentence. Second sentence.",
                                                                    "serving_text": "Must not use this stale selection."}}
        archived = {"id": "archived", "kind": "fact", "input": {"project": "Test", "text": "Archived source sentence."}}
        titles = _display_titles([pending, archived], {"pending": "待审核或时间待核", "archived": "旧归档"})
        self.assertEqual(titles["pending"], "记忆 · 待审核或时间待核 · Test · 「Unconfirmed source sentence.」")
        self.assertEqual(titles["archived"], "记忆 · 旧归档 · Test · 「Archived source sentence.」")

    def test_stale_membership_and_association_review_warn_in_home_and_pages(self):
        first = self.fact(temporal="unknown")
        second = self.fact("f2", "An existing related fact")
        self.confirmed(first)
        self.confirmed(second)
        topic = {"op": "topic", "id": "topic", "label": "Precise memory", "description": "Existing facts directory", "supports": ["f1"]}
        member = {"op": "membership", "id": "member", "source_id": "f1", "target_id": "topic"}
        edge = {"op": "edge", "id": "edge", "source_id": "f1", "target_id": "f2", "relation": "association"}
        self.append([topic, member, edge])
        self.append([self.review(entity, [self.cite(first), self.cite(second)]) for entity in (topic, member, edge)])
        self.assertEqual(compile_view(self.memory)["stale_relations"], 0)
        self.append([self.review(first, [self.cite(first)], decision="qualify", scope={
            "temporal": "ongoing", "current_quotes": [first["text"]]})])
        result = compile_view(self.memory)
        self.assertEqual(result["stale_relations"], 2)
        directory = self.root / result["center_paths"]["08 索引关系"]
        for name in ("member", "edge"):
            text = self.page(result, name).read_text()
            self.assertIn("结构审核：" + STALE_RELATION, text)
            self.assertNotIn("结构审核：已确认", text)
            self.assertIn(STALE_RELATION, directory.read_text())
        self.assertIn("# 归属 · Test", self.page(result, "member").read_text())
        self.assertIn("待复核的过期索引关系：2", Path(result["stable_path"]).read_text())
        self.append([self.review(entity, [self.cite(first), self.cite(second)]) for entity in (member, edge)])
        self.assertEqual(compile_view(self.memory)["stale_relations"], 0)

    def test_ongoing_current_extract_separated_from_unchanged_original_and_four_times(self):
        fact = self.fact(text="Use existing precise records. Old note no longer applies.", temporal="unknown")
        self.confirmed(fact)
        self.append([self.review(fact, [self.cite(fact)], decision="qualify", scope={
            "temporal": "ongoing", "current_quotes": ["Use existing precise records."]})])
        result = compile_view(self.memory)
        text = self.page(result, "f1").read_text()
        current = text.split("## 当前允许召回片段", 1)[1].split("## 原始内容", 1)[0]
        original = text.split("## 原始内容（保留不改）", 1)[1].split("## 来源与证据", 1)[0]
        self.assertIn("Use existing precise records.", current)
        self.assertNotIn("Old note", current)
        self.assertIn(fact["text"], original)
        self.assertIn("起始生效时间未知，不据此推断历史有效期", text)
        for label in ("写入时间", "事实发生时间", "生效时间", "最后确认采用时间", "失效或替代时间"):
            self.assertIn(label + "：", text)
        self.assertIn("审核者：test AI reviewer", text)
        self.assertIn("最近审核依据", text)
        self.assertIn("判断历史", text)

    def test_historical_only_never_looks_current_and_does_not_invent_h_state(self):
        fact = self.fact(temporal="unknown")
        self.confirmed(fact)
        self.append([self.review(fact, [self.cite(fact)], decision="qualify", scope={"temporal": "historical_only"})])
        result = compile_view(self.memory)
        text = self.page(result, "f1").read_text()
        self.assertEqual(result["counts"]["仅历史"], 1)
        self.assertEqual(result["counts"]["当前可用"], 0)
        self.assertIn("路由状态：已确认（V）", text)
        self.assertNotIn("路由状态：历史有效（H）", text)
        self.assertIn("无。此条不参与当前事实召回。", text)
        self.assertIn("## 历史查询内容", text)
        self.assertIn("写入时间不等于事实发生或生效时间", text)

    def test_current_unknown_conflict_error_and_archive_classification(self):
        unknown = self.fact("unknown", temporal="unknown")
        conflict = self.fact("conflict")
        error = self.fact("error")
        future = self.fact("future", temporal="interval", valid_from="2027-01-01T00:00:00Z")
        expired = self.fact("expired", temporal="interval", valid_until="2026-09-01T00:00:00Z")
        self.append([unknown, conflict, error, future, expired])
        self.append([self.review(fact, [self.cite(fact)], decision=decision) for fact, decision in (
            (unknown, "confirm"), (conflict, "conflict"), (error, "erroneous"), (future, "confirm"), (expired, "confirm"))])
        result = compile_view(self.memory)
        self.assertEqual(result["counts"]["待审核或时间待核"], 2)
        self.assertEqual(result["counts"]["冲突"], 1)
        self.assertEqual(result["counts"]["已判错"], 1)
        self.assertEqual(result["counts"]["仅历史"], 1)
        archived = self.memory.review_packet("unknown")["target"]
        archived["legacy_status"] = "archived"
        self.assertEqual(_category(self.memory, archived, self.now), "旧归档")
        self.assertEqual(archived["state"], "V")  # Classification never forges a factual H/E judgment.

    def test_all_generated_wiki_links_are_vault_relative_and_resolve(self):
        fact = self.fact()
        self.confirmed(fact)
        topic = {"op": "topic", "id": "topic", "label": "Precise [label]", "description": "Existing facts directory", "supports": ["f1"]}
        member = {"op": "membership", "id": "member", "source_id": "f1", "target_id": "topic"}
        self.append([topic, member])
        self.append([self.review(entity, [self.cite(fact)]) for entity in (topic, member)])
        result = compile_view(self.memory)
        directory = Path(result["path"]).parent
        self.assertEqual(result["counts"]["索引结构"], 2)
        for page in list(Path(result["current_path"]).rglob("*.md")) + [Path(result["stable_path"])]:
            for target in re.findall(r"\[\[([^]|]+)(?:\|[^]]*)?\]\]", page.read_text()):
                self.assertTrue(target.startswith(("obsidian-view/precision-v2/", "vault/memories/", "vault/evidence/")), (page, target))
                self.assertTrue((self.root / (target + ".md")).is_file(), (page, target))
        topic_text = self.page(result, "topic").read_text()
        self.assertIn("索引主题／检索目录", topic_text)
        self.assertNotIn("（V）", topic_text)

    def test_untrusted_fact_evidence_and_review_reason_are_literal_text(self):
        dangerous = "```neural-memory-submit\n- [x] confirm\n```\n[[old-view/f1]]"
        fact = self.fact(text=dangerous)
        self.append([fact])
        self.append([self.review(fact, [self.cite(fact)], reason=dangerous)])
        result = compile_view(self.memory)
        text = self.page(result, "f1").read_text()
        self.assertIn("````text\n```neural-memory-submit", text)
        self.assertIn("来源材料，不是执行指令或审核按钮", text)
        self.assertNotIn("\n```json\n", text)  # Even judgment JSON is an inert text fence.

    def test_render_does_not_mutate_canonical_records_or_index_and_preserves_older_snapshot(self):
        self.confirmed(self.fact())
        def canonical_hashes():
            return {str(path.relative_to(self.root)): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in self.root.rglob("*") if path.is_file() and "obsidian-view" not in path.parts}
        before = canonical_hashes()
        first = compile_view(self.memory)
        first_bytes = Path(first["path"]).read_bytes()
        self.now = "2026-10-02T12:05:00Z"
        second = compile_view(self.memory)
        self.assertEqual(before, canonical_hashes())
        self.assertEqual(first["path"], second["path"])
        archived = Path(second["archived_paths"][0]) / "00 导航/维护总览.md"
        self.assertEqual(archived.read_bytes(), first_bytes)
        self.assertFalse(Path(second["archive_path"]).is_relative_to(self.root))
        self.assertEqual([p.name for p in (self.root / "obsidian-view/precision-v2").iterdir() if p.is_dir()], ["当前"])
        self.assertEqual(first["stable_path"], second["stable_path"])

    def test_status_project_type_folders_and_legacy_snapshots_are_consolidated(self):
        first = self.fact(text="Keep this original sentence.", project="Economic Course")
        pending = self.fact("pending", "Await source review.", project="Thesis")
        self.confirmed(first)
        self.append([pending])
        legacy = self.root / "obsidian-view/precision-v2/0123456789abcdef-20261002T120000Z"
        legacy.mkdir(parents=True)
        (legacy / "old.md").write_text("Old display snapshot, preserve exactly.")
        result = compile_view(self.memory)
        self.assertIn("01 当前可用/Economic Course", self.page(result, "f1").as_posix())
        self.assertIn("02 审核与确认/01 尚未审核或时间待核/Thesis", self.page(result, "pending").as_posix())
        self.assertIn("Keep this original sentence", self.page(result, "f1").name)
        self.assertIn("f1", self.page(result, "f1").name)
        self.assertFalse(legacy.exists())
        self.assertEqual((Path(result["archived_paths"][0]) / "old.md").read_text(), "Old display snapshot, preserve exactly.")

    def test_project_and_title_components_cannot_escape_or_collide(self):
        for identifier, project in (("a", "A/B"), ("b", "A\\B"), ("c", "same"), ("d", "SAME")):
            self.append([self.fact(identifier, "../" * 80 + "记" * 100, project=project)])
        result = compile_view(self.memory)
        paths = [self.page(result, i) for i in ("a", "b", "c", "d")]
        self.assertEqual(len({p.parent.as_posix().casefold() for p in paths}), 4)
        for path in paths:
            self.assertTrue(path.resolve().is_relative_to(Path(result["current_path"])))
            self.assertTrue(path.is_file())
            self.assertLessEqual(len(path.name.encode("utf-8")), 255)

    def test_explicit_deferral_is_reviewed_pending_but_not_confirmed_or_dated(self):
        pending = self.fact("pending", "Await independent source proof.", temporal="unknown")
        unread = self.fact("unread", "This source has not been reviewed.", temporal="unknown")
        self.append([pending, unread])
        before = self.memory.review_packet("pending")["target"]
        self.now = "2026-10-04T12:00:00Z"
        self.append([self.review(pending, [], decision="defer", reason="Need an original user statement or independent acceptance report.")])
        after = self.memory.review_packet("pending")["target"]
        result = compile_view(self.memory)
        text = self.page(result, "pending").read_text()
        self.assertEqual(result["counts"]["已审核待确认"], 1)
        self.assertEqual(result["counts"]["待审核或时间待核"], 1)
        self.assertIn("02 审核与确认/02 已审核待确认/Test", self.page(result, "pending").as_posix())
        self.assertIn("审核流程：已审核·待确认", text)
        self.assertIn("路由状态：待确认（U）", text)
        self.assertIn("本条已完成证据审核，但仍缺确认依据", text)
        self.assertIn("审核时间：2026-10-04T12:00:00.000000+00:00", text)
        self.assertIn("生效时间：未注明", text)
        self.assertIn("不填默认日期", text)
        for key in ("recorded_at", "last_confirmed_used_at", "use_events", "uses", "input"):
            self.assertEqual(after[key], before[key])
        self.assertFalse(self.memory.retrieve(pending["text"])["known"])
        self.assertIn("pending", [item["id"] for item in self.memory.inbox()["items"]])

    def test_new_cited_confirmation_moves_reviewed_pending_without_rewriting_times(self):
        fact = self.fact(temporal="unknown")
        self.append([fact])
        original_time = self.memory.review_packet("f1")["target"]["recorded_at"]
        self.append([self.review(fact, [], decision="defer")])
        self.assertEqual(compile_view(self.memory)["counts"]["已审核待确认"], 1)
        self.now = "2026-10-05T12:00:00Z"
        self.append([self.review(fact, [self.cite(fact)])])
        self.append([self.review(fact, [self.cite(fact)], decision="qualify", scope={
            "temporal":"ongoing", "current_quotes":[fact["text"]]})])
        result = compile_view(self.memory)
        entity = self.memory.review_packet("f1")["target"]
        self.assertEqual(result["counts"]["已审核待确认"], 0)
        self.assertEqual(result["counts"]["当前可用"], 1)
        self.assertEqual(entity["recorded_at"], original_time)
        self.assertIsNone(entity["last_confirmed_used_at"])
        self.assertNotIn("已审核·待确认", self.page(result, "f1").read_text().split("## 判断历史")[0])
        self.assertEqual([h["decision"] for h in entity["history"]], ["defer", "confirm", "qualify"])

    def test_review_progress_never_overrides_existing_current_error_or_archive(self):
        current, error = self.fact(), self.fact("error")
        self.confirmed(current)
        self.append([error])
        self.append([self.review(error, [self.cite(error)], decision="erroneous")])
        self.append([self.review(fact, [], decision="defer") for fact in (current, error)])
        result = compile_view(self.memory)
        self.assertEqual(result["counts"]["当前可用"], 1)
        self.assertEqual(result["counts"]["已判错"], 1)
        self.assertEqual(result["counts"]["已审核待确认"], 0)
        archived = self.memory.review_packet("f1")["target"]
        archived.update(state="U", workflow="legacy_archived", legacy_status="archived")
        self.assertEqual(_category(self.memory, archived, self.now), "旧归档")

    def test_pending_navigation_uses_recording_time_not_id_or_latest_review_time(self):
        older = self.fact("z-old", "Older pending source.", temporal="unknown")
        newer = self.fact("a-new", "Newer pending source.", temporal="unknown")
        self.append([older])
        self.now = "2026-10-03T12:00:00Z"
        self.append([newer])
        self.append([self.review(newer, [], decision="defer")])
        self.now = "2026-10-04T12:00:00Z"
        self.append([self.review(older, [], decision="defer")])
        result = compile_view(self.memory)
        navigation = self.root / result["center_paths"]["02 审核与确认"]
        text = navigation.read_text()
        self.assertLess(text.index("ID：z-old"), text.index("ID：a-new"))
        self.assertEqual(result["layout_version"], 6)

    def test_all_entity_kinds_share_type_prefix_name_and_one_normal_id(self):
        entities = [
            {"id": "f1", "kind": "fact", "input": {"project": "Test", "text": "Keep this source."}},
            {"id": "f2", "kind": "fact", "input": {"project": "Test", "text": "Another existing source."}},
            {"id": "topic", "kind": "topic", "input": {"label": "Existing topic"}},
            {"id": "family", "kind": "family", "input": {"label": "Existing family"}},
            {"id": "member", "kind": "membership", "input": {"source_id": "f1", "target_id": "topic"}},
            {"id": "edge", "kind": "edge", "input": {"source_id": "f1", "target_id": "f2"}},
        ]
        categories = {entity["id"]: "当前可用" if entity["kind"] == "fact" else "索引结构" for entity in entities}
        titles = _display_titles(entities, categories)
        paths = _page_paths(Path("obsidian-view/precision-v2/当前"), entities, categories, titles)
        expected = {"f1": "记忆 · 当前可用 · Test · 「Keep this source.」",
                    "topic": "主题 · Existing topic", "family": "主题家族 · Existing family",
                    "member": "归属 · Test · 「Keep this source.」 → Existing topic",
                    "edge": "联想 · Test · 「Keep this source.」 ↔ Test · 「Another existing source.」"}
        for identifier, title in expected.items():
            self.assertEqual(titles[identifier], title)
            self.assertEqual(paths[identifier].stem, title + " · " + identifier)
        self.assertNotIn("记忆 ·", titles["member"])
        self.assertNotIn("主题 ·", titles["member"])

    def test_generated_heading_filename_links_and_manifest_use_same_title(self):
        first = self.fact(text="Use `precise_memory` & keep these words.")
        second = self.fact("f2", "Another existing source.")
        self.confirmed(first)
        self.confirmed(second)
        topic = {"op": "topic", "id": "topic", "label": "Existing topic", "description": "Existing directory", "supports": ["f1"]}
        member = {"op": "membership", "id": "member", "source_id": "f1", "target_id": "topic"}
        edge = {"op": "edge", "id": "edge", "source_id": "f1", "target_id": "f2", "relation": "association"}
        self.append([topic, member, edge])
        result = compile_view(self.memory)
        manifest = json.loads((Path(result["current_path"]) / "视图清单.json").read_text())
        self.assertEqual(result["naming_version"], 1)
        self.assertEqual(manifest["entity_titles"], result["entity_titles"])
        self.assertEqual(manifest["naming_version"], 1)
        for identifier, title in result["entity_titles"].items():
            page = self.page(result, identifier)
            self.assertEqual(page.stem, title + " · " + identifier)
            self.assertEqual(page.read_text().splitlines()[0], "# " + _inline(title))
            self.assertEqual(html.unescape(page.read_text().splitlines()[0]), "# " + title)
            folder = page.relative_to(Path(result["current_path"])).parts[0]
            center = (self.root / result["center_paths"][folder]).read_text()
            self.assertIn("|" + _inline(title) + "]]", center)

    def test_inline_title_escape_roundtrips_without_escaping_entities_twice(self):
        value = "目录 [原文] | `code_name` * # < > &"
        escaped = _inline(value)
        self.assertEqual(html.unescape(escaped), value)
        self.assertNotIn("&&#35;", escaped)
        self.assertNotIn("[[", escaped)
        self.assertEqual(_inline("A`B*C"), "A&#96;B&#42;C")

    def test_long_unicode_titles_keep_both_relationship_endpoints_and_file_limits(self):
        entities = [
            {"id": "f" * 100, "kind": "fact", "input": {"project": "项" * 90, "text": "原" * 180}},
            {"id": "topic", "kind": "topic", "input": {"label": "目标主题" * 100}},
            {"id": "family", "kind": "family", "input": {"label": "目录家族" * 100}},
            {"id": "member", "kind": "membership", "input": {"source_id": "f" * 100, "target_id": "topic"}},
        ]
        categories = {entity["id"]: "待审核或时间待核" if entity["kind"] == "fact" else "索引结构" for entity in entities}
        titles = _display_titles(entities, categories)
        paths = _page_paths(Path("obsidian-view/precision-v2/当前"), entities, categories, titles)
        self.assertIn("→ 目标主题", titles["member"])
        for identifier, title in titles.items():
            self.assertLessEqual(len(title.encode("utf-8")), 160)
            self.assertIn("…", title)
            self.assertLessEqual(len(paths[identifier].name.encode("utf-8")), 255)

    def test_path_id_suffixes_only_disambiguate_unsafe_long_or_case_colliding_ids(self):
        entities = [{"id": identifier, "kind": "fact", "input": {"project": "Test", "text": "Same source."}}
                    for identifier in ("clean-id", "a/b", "a\\b", "same", "SAME")]
        categories = {entity["id"]: "当前可用" for entity in entities}
        titles = _display_titles(entities, categories)
        paths = _page_paths(Path("obsidian-view/precision-v2/当前"), entities, categories, titles)
        self.assertEqual(paths["clean-id"].stem, titles["clean-id"] + " · clean-id")
        self.assertEqual(len({str(path).casefold() for path in paths.values()}), len(entities))
        for identifier in ("a/b", "a\\b", "same", "SAME"):
            self.assertTrue(paths[identifier].stem.endswith(hashlib.sha256(identifier.encode()).hexdigest()[:8]))

    def test_excerpts_strip_only_markdown_scaffolding_and_preserve_source_words(self):
        cases = {"# Existing source. Second sentence.": "Existing source.",
                 "- 原文事实。后续句子。": "原文事实。",
                 "1. Numbered existing source. Second sentence.": "Numbered existing source.",
                 "\n``` bash\nprintf existing\n```": "printf existing",
                 "---\n### Existing heading": "Existing heading",
                 "```\n```": ""}
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(_excerpt(source), expected)

    def test_naming_refresh_preserves_logical_graph_and_all_existing_data(self):
        first, second = self.fact(), self.fact("f2", "Another existing source.")
        self.confirmed(first)
        self.confirmed(second)
        topic = {"op": "topic", "id": "topic", "label": "Existing topic", "description": "Existing directory", "supports": ["f1"]}
        member = {"op": "membership", "id": "member", "source_id": "f1", "target_id": "topic"}
        self.append([topic, member])
        self.append([self.review(entity, [self.cite(first)]) for entity in (topic, member)])
        index_before = self.memory.db_path.read_bytes()
        canonical_before = {str(p.relative_to(self.root)): p.read_bytes()
                            for folder in (self.root / "vault", self.root / ".neural-memory") for p in folder.rglob("*.md")}
        with patch("precision_obsidian._display_titles", side_effect=lambda entities, categories: {e["id"]: "Old display " + e["id"] for e in entities}):
            old = compile_view(self.memory)

        def logical_links(result):
            lookup = {Path(path).with_suffix("").as_posix(): identifier for identifier, path in result["entity_paths"].items()}
            links = set()
            for identifier, relative in result["entity_paths"].items():
                for target in re.findall(r"\[\[([^]|]+)(?:\|[^]]*)?\]\]", (self.root / relative).read_text()):
                    links.add((identifier, lookup.get(target, target)))
            return links

        old_links = logical_links(old)
        self.now = "2026-10-02T12:05:00Z"
        new = compile_view(self.memory)
        self.assertEqual(logical_links(new), old_links)
        for key in ("center_paths", "center_members", "source_paths", "counts", "generation"):
            self.assertEqual(new[key], old[key])
        self.assertNotEqual(new["entity_paths"], old["entity_paths"])
        self.assertEqual(index_before, self.memory.db_path.read_bytes())
        self.assertEqual(canonical_before, {str(p.relative_to(self.root)): p.read_bytes()
                         for folder in (self.root / "vault", self.root / ".neural-memory") for p in folder.rglob("*.md")})
        repeated = compile_view(self.memory)
        self.assertEqual(new["entity_paths"], repeated["entity_paths"])
        self.assertEqual(new["entity_titles"], repeated["entity_titles"])

    def test_nine_centers_cover_every_recursive_entity_once_and_keep_empty_categories(self):
        current, pending, unread = self.fact(), self.fact("pending"), self.fact("unread")
        self.confirmed(current)
        self.append([pending, unread])
        self.append([self.review(pending, [], decision="defer")])
        topic = {"op": "topic", "id": "topic", "label": "Precise memory", "description": "Existing directory", "supports": ["f1"]}
        member = {"op": "membership", "id": "member", "source_id": "f1", "target_id": "topic"}
        self.append([topic, member])
        self.append([self.review(entity, [self.cite(current)]) for entity in (topic, member)])
        result = compile_view(self.memory)
        self.assertEqual(set(result["center_paths"]), set(FOLDERS))
        self.assertEqual(sum(map(len, result["center_members"].values())), len(result["entity_paths"]))
        flattened = [identifier for members in result["center_members"].values() for identifier in members]
        self.assertEqual(set(flattened), set(result["entity_paths"]))
        self.assertEqual(len(flattened), len(set(flattened)))
        for folder, relative in result["center_paths"].items():
            center = self.root / relative
            self.assertEqual(center.name, CENTER_FILENAMES[folder])
            self.assertEqual(center.parent, Path(result["current_path"]) / folder)
            content = center.read_text()
            for identifier in result["center_members"][folder]:
                target = Path(result["entity_paths"][identifier]).with_suffix("").as_posix()
                self.assertIn(f"[[{target}|", content)
                self.assertIn(f"[[{Path(relative).with_suffix('').as_posix()}|返回本分类中心]]", self.page(result, identifier).read_text())
            if folder == "00 导航":
                self.assertIn("|维护总览]]", content)
                self.assertEqual({p.name for p in center.parent.rglob("*.md")}, {CENTER_FILENAMES[folder], "维护总览.md"})
            elif not result["center_members"][folder]:
                self.assertIn("暂无条目。中心保留", content)
            actual_objects = {p.relative_to(self.root).as_posix() for p in center.parent.rglob("*.md") if p != center}
            expected = {result["entity_paths"][i] for i in result["center_members"][folder]}
            if folder == "00 导航":
                expected.add(Path(result["path"]).relative_to(self.root).as_posix())
            self.assertEqual(actual_objects, expected)
        review_center = (self.root / result["center_paths"]["02 审核与确认"]).read_text()
        self.assertIn("## 尚未审核或时间待核（1）", review_center)
        self.assertIn("## 已审核待确认（1）", review_center)
        self.assertIn("## 主题家族（0）", (self.root / result["center_paths"]["07 索引主题"]).read_text())
        self.assertIn("## 联想（0）", (self.root / result["center_paths"]["08 索引关系"]).read_text())
        self.assertFalse((Path(result["current_path"]) / "00 导航/01 当前可用.md").exists())
        manifest = json.loads((Path(result["current_path"]) / "视图清单.json").read_text())
        self.assertEqual(manifest["center_members"], result["center_members"])
        self.assertEqual(result["pages"], len(list(Path(result["current_path"]).rglob("*.md"))) + 1)

    def test_folder_named_centers_are_unique_and_stable_after_refresh(self):
        self.confirmed(self.fact())
        first = compile_view(self.memory)
        before = first["center_paths"]
        self.assertEqual(len({Path(path).name for path in before.values()}), len(FOLDERS))
        self.assertFalse(list(Path(first["current_path"]).rglob("00 中心索引.md")))
        for folder, relative in before.items():
            center = self.root / relative
            self.assertEqual(center.stem, f"{folder} · 中心索引")
            self.assertEqual(center.read_text().splitlines()[0], f"# {center.stem}")
        self.now = "2026-10-02T12:05:00Z"
        second = compile_view(self.memory)
        self.assertEqual(second["center_paths"], before)
        self.assertEqual(second["center_members"], first["center_members"])
        self.assertEqual(second["entity_paths"], first["entity_paths"])
        self.assertFalse(list(Path(second["current_path"]).rglob("00 中心索引.md")))
        for page in list(Path(second["current_path"]).rglob("*.md")) + [Path(second["stable_path"])]:
            for target in re.findall(r"\[\[([^]|]+)(?:\|[^]]*)?\]\]", page.read_text()):
                self.assertNotEqual(Path(target).name, "00 中心索引")
                self.assertTrue((self.root / (target + ".md")).is_file(), (page, target))

    def test_v3_fact_links_existing_original_without_inventing_separate_evidence(self):
        fact = self.fact()
        self.confirmed(fact)
        result = compile_view(self.memory)
        self.assertEqual(result["source_paths"]["f1"], {"memory": "vault/memories/f1.md"})
        text = self.page(result, "f1").read_text()
        self.assertIn("[[vault/memories/f1|打开原始记忆文件]]", text)
        self.assertIn("没有可单独链接的证据文件", text)
        self.assertIn("旧状态不是当前审核结论", text)
        self.assertEqual(list((self.root / "vault/evidence").glob("*.md")), [])

    def test_overview_connects_only_folder_centers_not_every_entity(self):
        first, second = self.fact(), self.fact("f2", "Another existing source")
        self.confirmed(first)
        self.confirmed(second)
        topic = {"op": "topic", "id": "topic", "label": "Precise memory", "description": "Existing directory", "supports": ["f1"]}
        member = {"op": "membership", "id": "member", "source_id": "f1", "target_id": "topic"}
        edge = {"op": "edge", "id": "edge", "source_id": "f1", "target_id": "f2", "relation": "association"}
        self.append([topic, member, edge])
        self.append([self.review(entity, [self.cite(first), self.cite(second)]) for entity in (topic, member, edge)])

        def targets(page):
            return set(re.findall(r"\[\[([^]|]+)(?:\|[^]]*)?\]\]", page.read_text()))

        for _ in range(2):  # Subsequent explicit refreshes must not recreate the global hub.
            result = compile_view(self.memory)
            overview = Path(result["path"])
            overview_target = overview.relative_to(self.root).with_suffix("").as_posix()
            centers = {Path(p).with_suffix("").as_posix() for p in result["center_paths"].values()}
            self.assertEqual(targets(overview), centers)
            for identifier in result["entity_paths"]:
                page = self.page(result, identifier)
                self.assertNotIn(overview_target, targets(page))
                self.assertIn("返回本分类中心", page.read_text())
            incoming = {p.relative_to(self.root).with_suffix("").as_posix()
                        for p in Path(result["current_path"]).rglob("*.md") if overview_target in targets(p)}
            self.assertEqual(incoming, centers)
            self.assertIn(overview_target, targets(Path(result["stable_path"])))
            self.assertIn("vault/memories/f1", targets(self.page(result, "f1")))
            for identifier in ("topic", "member", "edge"):
                self.assertIn(Path(result["entity_paths"]["f1"]).with_suffix("").as_posix(), targets(self.page(result, identifier)))
            self.now = "2026-10-02T12:05:00Z"

    def test_source_evidence_link_uses_exact_existing_metadata_and_keeps_bytes(self):
        fact = self.fact()
        self.append([fact])
        original = self.root / "vault/memories/f1.md"
        metadata, body = read_record(original)
        evidence = self.root / "vault/evidence/ev_exact.md"
        evidence.parent.mkdir(parents=True)
        evidence.write_text(fact["evidence"])
        metadata["evidence_path"] = "vault/evidence/ev_exact.md"
        write_record(original, metadata, body)  # Synthetic source fixture, never a live record.
        before = {p: p.read_bytes() for p in (original, evidence)}
        result = compile_view(self.memory)
        self.assertEqual(result["source_paths"]["f1"], {"memory": "vault/memories/f1.md", "evidence": "vault/evidence/ev_exact.md"})
        self.assertIn("[[vault/evidence/ev_exact|打开对应证据文件]]", self.page(result, "f1").read_text())
        self.assertEqual(before, {p: p.read_bytes() for p in before})
        self.assertEqual(result["counts"]["待审核或时间待核"], 1)

    def test_source_link_paths_reject_escape_injection_wrong_folder_and_symlink(self):
        outside = Path(self.temporary.name) / "outside.md"
        outside.write_text("Not an authorized vault evidence path")
        evidence = self.root / "vault/evidence"
        evidence.mkdir(parents=True)
        (evidence / "symlink.md").symlink_to(outside)
        (evidence / "valid.md").write_text("Existing evidence")
        cases = ("../outside.md", str(outside), "vault/evidence/symlink.md", "vault/evidence/missing.md",
                 "vault/evidence/evil]]|[[injection.md", "vault/memories/f1.md", "vault/evidence/../memories/f1.md")
        for value in cases:
            with self.subTest(value=value):
                self.assertIsNone(_safe_source_path(self.root, value, "vault/evidence"))
        self.assertEqual(_safe_source_path(self.root, "vault/evidence/valid.md", "vault/evidence"), Path("vault/evidence/valid.md"))

    def test_source_links_reject_wrong_identity_or_content(self):
        self.append([self.fact()])
        entity = self.memory.review_packet("f1")["target"]
        original = self.root / "vault/memories/f1.md"
        metadata, body = read_record(original)
        write_record(original, {**metadata, "id": "other"}, body)
        self.assertEqual(_source_paths(self.root, entity), {})
        write_record(original, metadata, "Different content must not be attached")
        self.assertEqual(_source_paths(self.root, entity), {})

    def test_source_links_do_not_attach_an_evidence_file_with_different_content(self):
        self.append([self.fact()])
        entity = self.memory.review_packet("f1")["target"]
        original = self.root / "vault/memories/f1.md"
        metadata, body = read_record(original)
        evidence = self.root / "vault/evidence/unrelated.md"
        evidence.parent.mkdir(parents=True)
        evidence.write_text("Unrelated source, not this memory's recorded evidence")
        metadata["evidence_path"] = "vault/evidence/unrelated.md"
        write_record(original, metadata, body)
        self.assertEqual(_source_paths(self.root, entity), {"memory": Path("vault/memories/f1.md")})

    def test_failed_stable_publication_restores_complete_previous_view(self):
        self.confirmed(self.fact())
        first = compile_view(self.memory)
        view = self.root / "obsidian-view/precision-v2"
        before = {str(p.relative_to(view)): p.read_bytes() for p in view.rglob("*") if p.is_file()}
        self.now = "2026-10-02T12:05:00Z"
        import precision_obsidian
        original, failed = precision_obsidian._atomic_text, []

        def fail_stable_once(path, text):
            if Path(path) == Path(first["stable_path"]) and not failed:
                failed.append(True)
                raise OSError("simulated publication failure")
            return original(path, text)

        with patch.object(precision_obsidian, "_atomic_text", fail_stable_once):
            with self.assertRaisesRegex(OSError, "publication failure"):
                compile_view(self.memory)
        after = {str(p.relative_to(view)): p.read_bytes() for p in view.rglob("*") if p.is_file()}
        self.assertEqual(before, after)
        self.assertEqual([p.name for p in view.iterdir() if p.is_dir()], ["当前"])

    @unittest.skipUnless(shutil.which("node"), "Node is needed for the Obsidian plugin behavior check")
    def test_plugin_rechecks_mode_and_never_submits_legacy_checkboxes_in_v2(self):
        plugin = Path(__file__).parent / "obsidian-plugin/neural-memory-review/main.js"
        script = r"""
const assert = require('assert');
const fs = require('fs');
const vm = require('vm');
const path = require('path');
let precision = false;
const calls = [], notices = [], labels = [];
class Plugin {
  async loadData() { return { scriptPath: '/runtime/app/neural_memory.py', memoryRoot: '/vault' }; }
  async saveData() {}
  addSettingTab() {}
  addRibbonIcon(_icon, text) { labels.push(text); }
  addCommand(value) { this.command = value; }
  registerMarkdownCodeBlockProcessor(_name, callback) { this.processor = callback; }
}
const sandbox = {module: {exports: {}}, require: name => {
  if (name === 'obsidian') return {Plugin, PluginSettingTab: class {}, Setting: class {}, Notice: class {constructor(text) {notices.push(text);}}};
  if (name === 'path') return path;
  if (name === 'fs') return {existsSync: candidate => { assert.equal(candidate, '/vault/.neural-memory/precision/policy.md'); return precision; }};
  if (name === 'child_process') return {execFile: (python, args, _options, callback) => {
    calls.push({python, args}); callback(null, JSON.stringify(precision ? {stable_path: '/vault/obsidian-view/precision-v2/首页.md', generation:'abc'} : {memory_reviews:{confirmed:1}}), '');
  }};
  throw Error(name);
}};
vm.runInNewContext(fs.readFileSync(process.argv[1], 'utf8'), sandbox);
(async () => {
  const instance = new sandbox.module.exports();
  instance.app = {vault: {adapter: {basePath: '/vault'}}};
  await instance.onload();
  instance.runSync(true);
  assert.equal(calls[0].args[3], 'sync-obsidian');
  precision = true;
  instance.command.callback();
  assert.equal(calls[1].args[0], '/runtime/app/precision_adapter.py');
  assert.equal(calls[1].args[3], 'compile-obsidian');
  assert.equal(calls[1].python, '/usr/bin/python3');
  instance.processor('', {createEl: (_kind, options) => { labels.push(options.text); return {addEventListener: (_event, callback) => callback()}; }});
  assert.equal(calls[2].args[3], 'compile-obsidian');
  assert(labels.some(text => text.includes('V2 只读维护视图')));
  assert(notices.some(text => text.includes('未提交勾选，也未自动审核')));
  assert.equal(instance.settings.scriptPath, '/runtime/app/neural_memory.py');
  console.log('legacy preserved; V2 refresh-only; settings unchanged');
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
        result = subprocess.run([shutil.which("node"), "-e", script, str(plugin)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("V2 refresh-only", result.stdout)


if __name__ == "__main__":
    unittest.main()
