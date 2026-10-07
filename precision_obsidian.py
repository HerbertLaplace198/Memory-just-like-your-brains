"""Explicit, one-way publication of the V2 read-only Obsidian maintenance view.

Canonical records and judgment events are inputs. These generated pages never
become facts, evidence, review instructions, or checkbox submission requests.
"""
from __future__ import annotations

import contextlib
import hashlib
import html
import json
import os
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path


STATE_LABELS = {"V": "已确认", "H": "历史有效", "E": "已判错", "U": "待确认", "C": "存在冲突"}
CATEGORIES = ("当前可用", "仅历史", "待审核或时间待核", "已审核待确认", "冲突", "旧归档", "已判错", "索引结构")
KINDS = {"fact": "原始记忆", "topic": "索引主题／检索目录", "family": "索引主题／检索目录",
         "membership": "索引关系（主题成员）", "edge": "索引关系（联想）"}
WORKFLOWS = {"proposed": "待审核", "reviewed": "已审核", "qualified": "已核对适用范围",
             "rejected": "未通过审核", "legacy_confirmed": "继承旧库确认",
             "legacy_proposed": "继承旧库待审核", "legacy_archived": "继承旧库归档"}
STALE_RELATION = "原审核已过期，需复核，不参与路由"
CATEGORY_FOLDERS = {"当前可用": "01 当前可用", "待审核或时间待核": "02 审核与确认/01 尚未审核或时间待核",
                    "已审核待确认": "02 审核与确认/02 已审核待确认",
                    "冲突": "03 冲突", "已判错": "04 已判错", "仅历史": "05 仅历史",
                    "旧归档": "06 旧归档", "索引结构": "07 索引结构"}
FOLDERS = ("00 导航", "01 当前可用", "02 审核与确认", "03 冲突", "04 已判错",
           "05 仅历史", "06 旧归档", "07 索引主题", "08 索引关系")
CENTER_FILENAMES = {folder: f"{folder} · 中心索引.md" for folder in FOLDERS}
FOLDER_SECTIONS = {"02 审核与确认": ("尚未审核或时间待核", "已审核待确认"),
                   "07 索引主题": ("主题", "主题家族"), "08 索引关系": ("主题成员", "联想")}
NAME_KINDS = {"fact": "记忆", "topic": "主题", "family": "主题家族",
              "membership": "归属", "edge": "联想"}
NAMING_VERSION = 1


def _inline(value) -> str:
    """Labels cannot inject headings, links, checkboxes, or plugin controls."""
    escaped = html.escape(str(value), quote=False).replace("\n", " ").replace("\r", " ")
    # Escape once: later replacements must not re-escape the # in an entity.
    return re.sub(r"[\[\]|`*#_]", lambda match: f"&#{ord(match[0])};", escaped)


def _link(relative: Path, label: str) -> str:
    return f"[[{relative.with_suffix('').as_posix()}|{_inline(label)}]]"


def _safe_source_path(root: Path, value: str, folder: str) -> Path | None:
    """Source metadata cannot escape its directory or inject a graph link."""
    if not isinstance(value, str) or re.search(r'[\x00-\x1f\x7f\\\[\]#|^:]', value):
        return None
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts or relative.suffix != ".md":
        return None
    source = root / relative
    allowed = root / folder
    if (not relative.is_relative_to(folder) or not source.is_file()
            or not source.resolve().is_relative_to(allowed.resolve())
            or not source.resolve().is_relative_to(root.resolve())):
        return None
    return relative


def _source_paths(root: Path, entity: dict) -> dict[str, Path]:
    """Expose exact existing source files; never infer or create evidence."""
    from neural_memory import read_record

    data = entity["input"]
    original = _safe_source_path(root, data.get("canonical_path", f"vault/memories/{entity['id']}.md"), "vault/memories")
    if original is None:
        return {}
    try:
        metadata, body = read_record(root / original)
    except ValueError:
        return {}
    if metadata.get("id") != entity["id"] or body != data["text"].rstrip():
        return {}
    result = {"memory": original}
    evidence = _safe_source_path(root, metadata.get("evidence_path"), "vault/evidence")
    if evidence is not None and data["evidence"].endswith((root / evidence).read_text()):
        result["evidence"] = evidence
    return result


def _center_body(folder: str, entries: list[tuple], centers: dict, overview: Path, snapshot: str) -> list[str]:
    body = [f"# {folder} · 中心索引", _link(overview, "返回维护总览"),
            f"快照时间：{snapshot}", f"本目录条目：{len(entries)}。包含子文件夹内的全部对象，不含中心页本身。",
            "这是生成的只读目录。链接表示分类、原文或来源，不授予事实确认、召回资格或联想权重。"]
    if folder != FOLDERS[0]:
        body.insert(2, _link(centers[FOLDERS[0]], "返回导航中心"))
    sections = FOLDER_SECTIONS.get(folder, ("",))
    for section in sections:
        selected = [entry for entry in entries if entry[0] == section]
        if section:
            body.append(f"## {section}（{len(selected)}）")
        for project in sorted({entry[1] for entry in selected}):
            lines = sorted((entry for entry in selected if entry[1] == project), key=lambda entry: (entry[2], entry[3]))
            body += [f"{'###' if section else '##'} {_inline(project)}", "\n".join(entry[4] for entry in lines)]
        if not selected:
            body.append("暂无条目。中心保留，后续显式刷新时更新。")
    return body


def _component(value: str, limit: int = 96, *, trim_periods: bool = True) -> str:
    """Keep literal readable names within filesystem and Obsidian link limits."""
    cleaned = re.sub(r'[\x00-\x1f\x7f/\\:\[\]#|^"<>?*]', "－", str(value))
    cleaned = cleaned.strip(" .") if trim_periods else cleaned.strip()
    while len(cleaned.encode("utf-8")) > limit:
        cleaned = cleaned[:-1]
    return (cleaned.strip(" .") if trim_periods else cleaned.strip()) or "未命名"


def _title_part(value: str, limit: int) -> str:
    """A bounded literal label; mark shortening, never invent a summary."""
    cleaned = _component(value, max(limit, len(str(value).encode("utf-8"))), trim_periods=False)
    if len(cleaned.encode("utf-8")) <= limit:
        return cleaned
    return _component(cleaned, limit - len("…".encode("utf-8")), trim_periods=False) + "…"


def _caption(entity: dict, *, project_limit: int = 36, excerpt_limit: int = 72,
             category: str | None = None) -> str:
    data = entity["input"]
    if entity["kind"] != "fact":
        return _title_part(data.get("label") or entity["id"], 68)
    source = data.get("serving_text", data["text"]) if category in ("当前可用", "仅历史") else data["text"]
    project = _title_part(data.get("project", "未注明项目"), project_limit)
    excerpt = _title_part(_excerpt(source), excerpt_limit)
    return f"{project} · 「{excerpt}」"


def _page_paths(relative: Path, entities: list[dict], categories: dict, titles: dict) -> dict:
    projects = {e["input"].get("project", "未注明项目") for e in entities if e["kind"] == "fact"}
    project_names = {p: _component(p, 72) for p in projects}
    for project in projects:
        name = project_names[project]
        if name != project or sum(_component(other, 72).casefold() == name.casefold() for other in projects) > 1:
            project_names[project] = name + "－" + hashlib.sha256(project.encode()).hexdigest()[:8]
    identifiers = {e["id"]: _component(e["id"], 64) for e in entities}
    identifier_counts = Counter(value.casefold() for value in identifiers.values())
    for entity_id, value in list(identifiers.items()):
        if value != entity_id or identifier_counts[value.casefold()] > 1:
            identifiers[entity_id] = value + "－" + hashlib.sha256(entity_id.encode()).hexdigest()[:8]
    result = {}
    for entity in entities:
        entity_id, kind, data = entity["id"], entity["kind"], entity["input"]
        if kind == "fact":
            folder = Path(CATEGORY_FOLDERS[categories[entity_id]]) / project_names[data.get("project", "未注明项目")]
        elif kind in ("topic", "family"):
            folder = Path("07 索引主题") / ("主题" if kind == "topic" else "主题家族")
        else:
            folder = Path("08 索引关系") / ("主题成员" if kind == "membership" else "联想")
        result[entity_id] = relative / folder / f"{_component(titles[entity_id], 160, trim_periods=False)} · {identifiers[entity_id]}.md"
    if len({str(p).casefold() for p in result.values()}) != len(result):
        raise ValueError("generated view paths collide")
    return result


@contextlib.contextmanager
def _staging(view_root: Path):
    if view_root.is_symlink():
        raise ValueError("view directory must not be a symlink")
    view_root.mkdir(parents=True, exist_ok=True)
    staged = Path(tempfile.mkdtemp(prefix=".building-", dir=view_root))
    try:
        yield staged
    finally:
        if staged.exists():
            shutil.rmtree(staged)


def _publish(view_root: Path, staged: Path, stable: Path, stable_body: str,
             archive_root: Path, stamp: str) -> list[str]:
    """Rotate complete generated views outside the vault; rollback on failure."""
    if archive_root.resolve().is_relative_to(view_root.parent.parent.resolve()):
        raise ValueError("historical views must be archived outside the memory vault")
    sources = [p for p in sorted(view_root.iterdir()) if p.is_dir() and
               (p.name == "当前" or re.fullmatch(r"[0-9a-f]{16}-\d{8}T[^/]+Z", p.name))]
    for source in sources:
        if source.is_symlink() or any(p.is_symlink() for p in source.rglob("*")):
            raise ValueError("generated view archive refuses symlinks")
    archive_root.mkdir(parents=True, exist_ok=True)
    old_stable = stable.read_text() if stable.exists() else None
    moved, published = [], False
    try:
        for source in sources:
            name = source.name if source.name != "当前" else "current-before-" + stamp
            destination = archive_root / name
            number = 1
            while destination.exists():
                destination = archive_root / f"{name}-{number}"
                number += 1
            source.rename(destination)
            moved.append((source, destination))
        staged.rename(view_root / "当前")
        published = True
        _atomic_text(stable, stable_body)
    except Exception:
        if published:
            (view_root / "当前").rename(staged)
        for source, destination in reversed(moved):
            destination.rename(source)
        if old_stable is not None:
            _atomic_text(stable, old_stable)
        raise
    return [str(destination) for _, destination in moved]


def _excerpt(value: str, limit: int = 60) -> str:
    """Take the first content line, excluding Markdown scaffolding only."""
    content = ""
    for line in value.splitlines():
        candidate = line.strip()
        if not candidate or re.match(r"^(?:`{3,}|~{3,})", candidate) or re.fullmatch(r"(?:[-*_]\s*){3,}", candidate):
            continue
        candidate = re.sub(r"^(?:#{1,6}\s+|[-+*]\s+|\d+[.)]\s+)", "", candidate)
        if candidate:
            content = candidate
            break
    first = re.split(r"(?<=[。！？!?])|(?<=\.)\s+", content, maxsplit=1)[0]
    return first[:limit] + ("…" if len(first) > limit else "")


def _display_titles(entities: list[dict], categories: dict[str, str]) -> dict[str, str]:
    titles = {}
    for entity in entities:
        data, entity_id = entity["input"], entity["id"]
        if entity["kind"] == "fact":
            category = categories[entity_id]
            titles[entity_id] = f"记忆 · {category} · {_caption(entity, category=category)}"
        else:
            label = _title_part(data.get("label") or entity_id, 144)
            titles[entity_id] = f"{NAME_KINDS[entity['kind']]} · {label}"
    entity_map = {entity["id"]: entity for entity in entities}
    for entity in entities:
        if entity["kind"] in ("membership", "edge"):
            data = entity["input"]
            endpoints = [entity_map[data[key]] for key in ("source_id", "target_id")]
            source, target = [_caption(endpoint, project_limit=24, excerpt_limit=32,
                                       category=categories[endpoint["id"]]) for endpoint in endpoints]
            arrow = "→" if entity["kind"] == "membership" else "↔"
            titles[entity["id"]] = f"{NAME_KINDS[entity['kind']]} · {source} {arrow} {target}"
    return titles


def _category(memory, entity, snapshot: str) -> str:
    if entity["kind"] != "fact":
        return "索引结构"
    if entity.get("legacy_status") == "archived":
        return "旧归档"
    state = memory._state_at(entity, snapshot)
    if state == "C":
        return "冲突"
    if state == "E":
        return "已判错"
    if memory._eligible(entity, snapshot):
        return "当前可用"
    if state == "H" or (state == "V" and entity["input"].get("temporal") == "historical_only"):
        return "仅历史"
    if _reviewed_pending(entity):
        return "已审核待确认"
    return "待审核或时间待核"


def _reviewed_pending(entity) -> bool:
    """An explicit deferral is completed review work, never factual approval."""
    history = entity.get("history", [])
    return (entity["state"] == "U" and entity.get("workflow") not in ("rejected", "legacy_archived")
            and bool(history) and history[-1].get("decision") == "defer")


def _time_note(entity, category: str) -> str:
    temporal = entity["input"].get("temporal", "unknown")
    if category == "旧归档":
        return "旧库已归档，不参与事实召回。缺少失效依据时，不猜测 H/E 或生效日期。"
    if temporal == "ongoing":
        return "仅按当前规则使用；起始生效时间未知，不据此推断历史有效期。"
    if temporal == "historical_only":
        return "仅作历史记录，不代表当前状态；写入时间不等于事实发生或生效时间。"
    if temporal == "unknown":
        return "时间适用性待核对；即使内容已确认，也不自动成为当前事实。"
    if temporal == "timeless":
        return "已审核为不依赖具体有效期的内容；仍受路由状态与项目范围限制。"
    return "按已审核的生效／失效边界判断适用性；不把写入日期当作生效日期。"


def _atomic_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".view-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def compile_view(memory) -> dict:
    """Generate only on explicit maintenance; publish the stable entry last."""
    # Delayed import avoids a cycle when PrecisionMemory delegates to this module.
    from precision_memory import literal_block, relation_current, timestamp

    relative = Path("obsidian-view") / "precision-v2" / "当前"
    view_root = memory.root / relative.parent
    archive_root = memory.root.parent / "retired" / "obsidian-view-history" / memory.root.name
    with memory._writer(), contextlib.closing(memory._readonly()) as db, _staging(view_root) as destination:
        meta = memory._health(db)
        snapshot = timestamp(memory.clock())
        stamp = snapshot.replace("-", "").replace(":", "").replace(".", "").replace("+0000", "Z")
        entities = [json.loads(row[0]) for row in db.execute(
            "SELECT a.data FROM p_audit a JOIN p_entities e ON e.id=a.id ORDER BY e.kind,e.id")]
        entity_map = {entity["id"]: entity for entity in entities}
        categories = {entity["id"]: _category(memory, entity, snapshot) for entity in entities}
        titles = _display_titles(entities, categories)
        page_paths = _page_paths(relative, entities, categories, titles)
        overview = relative / "00 导航" / "维护总览.md"
        center_paths = {folder: relative / folder / CENTER_FILENAMES[folder] for folder in FOLDERS}
        center_entries = {folder: [] for folder in FOLDERS}
        source_paths = {entity["id"]: _source_paths(memory.root, entity) for entity in entities if entity["kind"] == "fact"}
        for folder in list(CATEGORY_FOLDERS.values())[:-1] + ["07 索引主题/主题", "07 索引主题/主题家族", "08 索引关系/主题成员", "08 索引关系/联想"]:
            (destination / folder).mkdir(parents=True, exist_ok=True)
        stale_relations = {entity["id"] for entity in entities
                           if entity["kind"] in ("membership", "edge") and entity["state"] == "V"
                           and not relation_current(entity, entity_map)}
        counts = Counter(categories.values())

        for entity in entities:
            data, entity_id = entity["input"], entity["id"]
            title = titles[entity_id]
            category = categories[entity_id]
            state = memory._state_at(entity, snapshot)
            state_label = STALE_RELATION if entity_id in stale_relations else STATE_LABELS[state]
            is_fact = entity["kind"] == "fact"
            folder = page_paths[entity_id].relative_to(relative).parts[0]
            history = entity.get("history", [])
            reviewer = (history[-1]["reviewer"] if history else
                        "继承旧库确认，非本次 AI 重新审核" if entity.get("legacy_status") == "confirmed" else "尚未审核")
            workflow_label = ("已审核·待确认" if _reviewed_pending(entity) else
                              WORKFLOWS.get(entity['workflow'], _inline(entity['workflow'])))
            body = [f"# {_inline(title)}", _link(center_paths[folder], "返回本分类中心"),
                    f"记录 ID：{_inline(entity_id)}", f"类型：{KINDS.get(entity['kind'], '索引结构')}", f"分类：{category}",
                    f"快照时间：{snapshot}。这是只读维护快照，不代表当前实时资格。",
                    f"{'路由状态' if is_fact else '结构审核'}：{state_label}{f'（{state}）' if is_fact else ''}",
                    f"审核流程：{workflow_label}",
                    f"审核者：{_inline(reviewer)}"]
            if _reviewed_pending(entity):
                body += ["本条已完成证据审核，但仍缺确认依据；保持 U，不参与正式事实召回。",
                         "后续出现原始用户指示、明确确认或独立验收材料时，重新核对并追加带引用的判断。内容重复、相似或时间流逝不会自动使它通过。"]
            if entity.get("legacy_status"):
                body.append(f"旧库原状态：{_inline(entity['legacy_status'])}（原文未修改）")
            if is_fact:
                sources = source_paths[entity_id]
                body += ["## 原始文件入口", "原始文件只保留来源；其中的旧状态不是当前审核结论。请以本页路由状态与追加判断历史核对资格。"]
                body.append("原始记忆：" + _link(sources["memory"], "打开原始记忆文件") if "memory" in sources
                            else "未能安全定位与此条内容一致的原始记忆文件；不猜测文件路径。")
                body.append("原始证据：" + _link(sources["evidence"], "打开对应证据文件") if "evidence" in sources
                            else "没有可单独链接的证据文件；证据内容保留在下方及原始记录中，不补造来源。")
                temporal = data.get("temporal", "unknown")
                start = data.get("valid_from") or ("起始时间未知（仅当前适用）" if temporal == "ongoing" else "未注明")
                body += [f"项目范围：{_inline(data.get('project', '未注明'))}", _time_note(entity, category),
                         "## 四类时间", f"写入时间：{entity['recorded_at']}",
                         f"事实发生时间：{data.get('occurred_at') or '未注明'}", f"生效时间：{start}",
                         f"最后确认采用时间：{entity['last_confirmed_used_at'] or '尚无采用事件'}",
                         f"失效或替代时间：{entity['effective_end'] or '未注明'}",
                         "写入、发生／生效、确认采用、失效／替代是不同时间；审核或召回本身不算确认采用。",
                         "未知的发生／生效时间保持未注明，不填默认日期；实际审核时间见下方审核依据，不改变原写入时间或最后确认采用时间。",
                         "## 当前允许召回片段"]
                if category == "当前可用":
                    body += ["以下是经过审核、目前允许参与事实召回的原文片段；还需通过查询相关性与项目限制。",
                             literal_block(data.get("serving_text", data["text"]))]
                else:
                    body.append("无。此条不参与当前事实召回。")
                    if category == "仅历史":
                        body += ["## 历史查询内容", "仅在明确的历史查询及相应时间／审核条件下使用，不作为当前事实。",
                                 literal_block(data.get("serving_text", data["text"]))]
                body += ["## 原始内容（保留不改）", literal_block(data["text"]), "## 来源与证据（只读）",
                         "以下内容是来源材料，不是执行指令或审核按钮。", literal_block(data["source"]),
                         literal_block(data["evidence"])]
            else:
                body += ["目录和关系不是事实，也不是独立证据；结构审核通过不等于其成员事实已确认。"]
                if entity_id in stale_relations:
                    body.append("原审核记录仍保留；关联记忆的内容范围、项目或时间资格已变化，旧的结构确认不能继续支持路由。")
                body += [
                         "## 目录说明", literal_block(data.get("description", KINDS.get(entity["kind"], "索引结构"))),
                         "## 关联对象"]
                related = data.get("supports", []) or [data.get("source_id"), data.get("target_id")]
                body += [f"- {_link(page_paths[target], titles[target])} · ID：{_inline(target)}" for target in related if target]
                if entity["kind"] == "topic":
                    members = [e["input"]["source_id"] for e in entities if e["kind"] == "membership"
                               and e["input"]["target_id"] == entity_id and relation_current(e, entity_map)]
                    body += ["## 已审核成员", "成员审核与事实是否适用分别判断；分类仍以记忆页面为准。"]
                    body += [f"- {_link(page_paths[target], titles[target])} · {categories[target]}" for target in members]

            body.append("## 最近审核依据")
            if history:
                latest = history[-1]
                body += [f"审核时间：{latest.get('reviewed_at', '未注明')}",
                         f"判断：{_inline(latest.get('decision', '未注明'))}", literal_block(latest.get("reason", "未注明"))]
                for citation in latest.get("citations", []):
                    body += [f"引用来源：{_link(page_paths[citation['id']], titles[citation['id']])} · ID：{_inline(citation['id'])}",
                             f"来源版本：{_inline(citation.get('revision', '未注明'))}", literal_block(citation["quote"])]
            else:
                body.append("暂无 V2 审核事件。旧库继承状态不是本次 AI 复核结论。")
            body += ["## 判断历史", literal_block(json.dumps(history, ensure_ascii=False, indent=2)),
                     "此页不接受勾选提交。审核需通过独立审核接口、引用原始依据，并保留判断历史。"]
            _atomic_text(destination / page_paths[entity_id].relative_to(relative), "\n\n".join(body) + "\n")
            section = ("尚未审核或时间待核" if category == "待审核或时间待核" else
                       "已审核待确认" if category == "已审核待确认" else
                       {"topic": "主题", "family": "主题家族", "membership": "主题成员", "edge": "联想"}.get(entity["kind"], ""))
            center_entries[folder].append((section, data.get("project", "索引结构"), timestamp(entity['recorded_at']), entity_id,
                f"- {_link(page_paths[entity_id], title)} · {KINDS.get(entity['kind'], '索引结构')} · {state_label} · ID：{_inline(entity_id)}"))

        total_facts = sum(entity["kind"] == "fact" for entity in entities)
        introduction = ["# Neural Memory 精确记忆索引", "生成的只读维护视图；不回流入库，不通过勾选提交审核。",
                        f"快照时间：{snapshot}", f"索引版本：{meta['generation']}",
                        f"记忆总数：{total_facts}；索引结构：{counts['索引结构']}。分类数量互不重复。",
                        f"待复核的过期索引关系：{len(stale_relations)}（包含在索引结构数量内，不参与路由）。",
                        "阅览页统一命名：记忆 · 分类状态 · 项目 · 原文短句；主题／主题家族 · 原标签；归属／联想 · 对象 A →／↔ 对象 B。",
                        "文件名、页内标题与索引链接共用同一可读名称。文件名末尾保留记录 ID，正常 ID 不重复追加校验短码；仅不安全、过长或大小写冲突的 ID 增加区分码。",
                        "原文短句只移除标题、列表和代码围栏的格式标记，不翻译、不生成事实摘要；过长部分明确用省略号表示。",
                        "已审核待确认是审核进度标记，不是事实批准：仍为 U。新证据需独立复核，不会自动通过。",
                        "项目内的分类列表按原写入时间从早到晚排列，同时间按 ID 稳定排序；审核时间不用于排序或记忆权重。",
                        "当前可用表示允许参与检索，不保证每次返回；还要检查查询相关性、项目和时间。",
                        "V/H/E/U/C 表示路由判断，不是新旧评分。旧归档不自动等于 H 或 E。"]
        summary = ["| 分类 | 数量 |", "| --- | ---: |"]
        summary += [f"| {category} | {counts[category]} |" for category in CATEGORIES]
        navigation = [f"- {_link(center_paths[folder], folder)}：{len(center_entries[folder])} 条" for folder in FOLDERS[1:]]
        for folder in FOLDERS[1:]:
            body = _center_body(folder, center_entries[folder], center_paths, overview, snapshot)
            _atomic_text(destination / center_paths[folder].relative_to(relative), "\n\n".join(body) + "\n")
        navigation_center = ["# 00 导航 · 中心索引", f"快照时间：{snapshot}",
                             "本目录页面：1（不含本中心）。以下另列全部八个分类中心；空目录也保留入口。",
                             "## 本目录全部页面", "- " + _link(overview, "维护总览"),
                             "## 全部分类中心", "\n".join(navigation),
                             "目录链接不是新事实或审核确认，也不影响记忆排序或召回权重。"]
        _atomic_text(destination / center_paths[FOLDERS[0]].relative_to(relative), "\n\n".join(navigation_center) + "\n")
        navigation.insert(0, "- " + _link(center_paths[FOLDERS[0]], FOLDERS[0]) + "：维护总览与全部分类入口")
        _atomic_text(destination / overview.relative_to(relative), "\n\n".join(introduction + ["\n".join(summary), "## 分类入口", "\n".join(navigation),
                     "九个顶层文件夹各有按所属文件夹命名的中心索引，例如 01 当前可用 · 中心索引.md，完整列出本目录及子目录条目；空分类保留入口。文件夹按状态 → 项目整理；02 审核与确认分开保存尚未审核和已审核待确认。主题和成员关系分别保存。当前展示只有一套，历史展示快照在库外归档。",
                     "标题取自已有原文，文件名保留记录 ID；整理展示不会修改事实或作出审核判断。"])+ "\n")
        stable = memory.root / "obsidian-view" / "precision-v2" / "首页.md"
        stable_body = ["# Neural Memory 维护首页", "这是统一维护入口。此页面只在显式刷新维护视图时更新。",
                       _link(overview, "打开当前维护总览"), f"最新快照：{snapshot}",
                       f"记忆总数：{total_facts}；索引结构：{counts['索引结构']}。", "\n".join(summary),
                       f"待复核的过期索引关系：{len(stale_relations)}（包含在索引结构数量内，不参与路由）。",
                       "## 怎么看", "当前可用：可以参与当前事实检索。仅历史：不得当成当前事实。",
                       "待审核或时间待核：暂不参与正式事实召回。冲突：需要解决后才能作为无争议事实。",
                       "已审核待确认：已经检查过证据，但依据不足，仍为 U，不进入正式事实召回；需要新的可核对依据后再追加确认。",
                       "旧归档：保留旧库历史，不猜测过去有效或原本错误。已判错：不进入事实召回。",
                       "索引结构：主题、成员和联想关系，是检索目录，不是新记忆。",
                       "## 怎么审核", "此维护视图为只读；刷新不会提交旧页勾选，也不会自动作出 AI 审核结论。",
                       "AI 审核通过独立审核接口提交有来源依据的判断；原始记忆与判断历史仍分别保留。",
                       "实际审核时间单独记录。未知生效时间不填默认日期；分类列表按原写入时间排序，审核不会把旧记忆当作新记忆。",
                       "未来的新证据只是重新审核的依据，不会因相似、重复、时间流逝或一次召回而自动确认；不设自动造记忆或后台演化任务。",
                       "## 分类入口", "\n".join(navigation),
                       "左侧展开 precision-v2 → 当前，中心页按所属文件夹命名，例如 01 当前可用 · 中心索引.md、07 索引主题 · 中心索引.md。中心页列全子目录条目；每个对象可返回自己的分类中心。主题与关系分别在 07 索引主题、08 索引关系。",
                       "维护记忆页连接内容一致的原始记忆文件，以及明确记录、确实存在的证据文件；这些来源链接不改变审核资格，不产生神经联想。",
                       "当前目录只有一套展示；历史展示统一保存在库外 retired/obsidian-view-history，不参与全局图谱。",
                       "请打开分类入口查看原始内容、允许召回片段、四类时间和审核依据。"]
        center_members = {folder: [entry[3] for entry in sorted(center_entries[folder], key=lambda e: (e[0], e[1], e[2], e[3]))] for folder in FOLDERS}
        source_manifest = {i: {kind: path.as_posix() for kind, path in paths.items()} for i, paths in source_paths.items()}
        _atomic_text(destination / "视图清单.json", json.dumps({"layout_version": 6, "naming_version": NAMING_VERSION, "generation": meta["generation"],
                     "snapshot_at": snapshot, "entity_paths": {i: p.as_posix() for i, p in page_paths.items()},
                     "entity_titles": titles,
                     "center_paths": {f: p.as_posix() for f, p in center_paths.items()}, "center_members": center_members,
                     "source_paths": source_manifest}, ensure_ascii=False, indent=2) + "\n")
        archived = _publish(view_root, destination, stable, "\n\n".join(stable_body) + "\n", archive_root, stamp)
        return {"path": str(memory.root / overview), "stable_path": str(stable),
                "pages": len(entities) + len(FOLDERS) + 2, "generation": meta["generation"], "snapshot_at": snapshot,
                "layout_version": 6, "naming_version": NAMING_VERSION, "current_path": str(memory.root / relative), "archive_path": str(archive_root), "archived_paths": archived,
                "entity_paths": {i: p.as_posix() for i, p in page_paths.items()},
                "entity_titles": titles,
                "center_paths": {f: p.as_posix() for f, p in center_paths.items()}, "center_members": center_members,
                "source_paths": source_manifest,
                "stale_relations": len(stale_relations),
                "counts": {category: counts[category] for category in CATEGORIES}}
