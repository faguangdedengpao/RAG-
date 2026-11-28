# -*- coding: utf-8 -*-
"""
kg.py — 轻量知识图谱：从已入库的知识块里抽实体和关系，存 SQLite，供检索和展示用
================================================================================
不做通用 NER，做的是「这个知识库够用」的版本：

实体
  · 技术词：英文/数字标识符（Milvus / bge-small-zh / HDFS …），出现次数过门槛才收
  · 机构：……大学 / 学院 / 公司 / 研究所 / 实验室 / 协会
  · 人物：简历里的「姓名：X」，或文件名 <姓名>简历.pdf
  · 概念：人工词典 + 标题里反复出现的中文短语

关系
  · 文档 --提及--> 实体
  · 实体 --共现--> 实体（同一块里一起出现，权重=共现块数）
  · 实体 --使用/基于/包含/属于/依赖--> 实体（中文动词模板，证据落块）

用途
  1. 图谱浏览：搜实体、看邻居、看证据块
  2. Graph-RAG：问题里命中实体 → 取邻居对应块 → 作为第三路召回并进 RRF
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "kg.db"

# ---------------------------------------------------------------- 词表
STOP_WORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "有", "是", "在", "和", "的", "了", "与", "或", "及", "等", "中", "对", "为",
    "md", "txt", "pdf", "docx", "pptx", "http", "https", "www", "com", "cn",
    "python", "import", "return", "def", "self", "print", "true", "false",
}

CONCEPT_WORDS = [
    "检索增强", "检索增强生成", "向量数据库", "向量检索", "语义检索", "混合检索",
    "分块", "切分", "嵌入", "向量化", "相似度", "重排", "召回", "提示词",
    "知识库", "知识图谱", "智能体", "工具调用", "上下文", "幻觉", "对话历史",
    "分布式存储", "块", "副本", "数据节点", "名称节点", "伪分布式", "集群",
    "倒排索引", "交叉编码器", "查询扩展", "引用", "离线部署",
]

ORG_SUFFIX = ("大学", "学院", "公司", "研究所", "研究院", "实验室", "协会", "学会", "集团", "中心")
ORG_PATTERN = re.compile(
    r"([\u4e00-\u9fff]{2,8}?(?:大学|学院|公司|研究所|研究院|实验室|协会|学会|集团|培训中心))"
)
TECH_PATTERN = re.compile(r"\b([A-Za-z][A-Za-z0-9][A-Za-z0-9._+\-]{1,22})\b")
PERSON_NAME = re.compile(r"(?:姓名|名字)[：:]\s*([\u4e00-\u9fff]{2,4})")
RESUME_FILE = re.compile(r"([\u4e00-\u9fff]{2,4})\s*(?:的)?简历")
REL_PATTERNS = [
    (re.compile(r"([\u4e00-\u9fffA-Za-z0-9._\-]{2,14})\s*(?:使用|采用|依赖|调用|基于|通过)\s*([\u4e00-\u9fffA-Za-z0-9._\-]{2,16})"), "使用"),
    (re.compile(r"([\u4e00-\u9fffA-Za-z0-9._\-]{2,14})\s*(?:包含|包括|由|分为)\s*([\u4e00-\u9fffA-Za-z0-9._\-]{2,16})"), "包含"),
    (re.compile(r"([\u4e00-\u9fffA-Za-z0-9._\-]{2,14})\s*(?:属于|是一种|是一个)\s*([\u4e00-\u9fffA-Za-z0-9._\-]{2,16})"), "属于"),
]

TYPE_ORDER = ["技术", "机构", "人物", "概念", "文档"]

_lock = threading.RLock()


# ---------------------------------------------------------------- 存储
def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(force: bool = False) -> None:
    with _lock:
        conn = _conn()
        try:
            if force:
                conn.executescript("DROP TABLE IF EXISTS nodes; DROP TABLE IF EXISTS edges; DROP TABLE IF EXISTS meta;")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS nodes (
                    name TEXT PRIMARY KEY,
                    type TEXT NOT NULL,
                    chunks INTEGER DEFAULT 0,
                    degree INTEGER DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS edges (
                    src TEXT NOT NULL,
                    dst TEXT NOT NULL,
                    rel TEXT NOT NULL,
                    weight INTEGER DEFAULT 1,
                    evidence TEXT,
                    PRIMARY KEY (src, dst, rel)
                );
                CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);
                CREATE INDEX IF NOT EXISTS idx_edges_src ON edges(src);
                CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst);
                """
            )
            conn.commit()
        finally:
            conn.close()


def _set_meta(conn, k: str, v) -> None:
    conn.execute("INSERT OR REPLACE INTO meta(k,v) VALUES(?,?)", (k, json.dumps(v, ensure_ascii=False)))


def get_meta() -> dict:
    if not DB_PATH.exists():
        return {}
    conn = _conn()
    try:
        return {r["k"]: json.loads(r["v"]) for r in conn.execute("SELECT k,v FROM meta")}
    finally:
        conn.close()


# ---------------------------------------------------------------- 抽取
def _norm_tech(t: str) -> str:
    t = t.strip().strip("._-")
    if len(t) < 2 or t.lower() in STOP_WORDS:
        return ""
    if t.isdigit():
        return ""
    # 纯小写且很短的多半是普通单词
    if t.islower() and len(t) <= 3:
        return ""
    return t


def extract_entities(text: str, source: str, min_tech: int = 2) -> dict[str, str]:
    """返回 {实体: 类型}"""
    found: dict[str, str] = {}

    for m in ORG_PATTERN.finditer(text):
        found[m.group(1)] = "机构"

    for m in PERSON_NAME.finditer(text):
        found[m.group(1)] = "人物"

    stem = Path(source).stem
    rm = RESUME_FILE.search(stem)
    if rm:
        found[rm.group(1)] = "人物"

    for w in CONCEPT_WORDS:
        if w in text:
            found[w] = "概念"

    tech = Counter(_norm_tech(m.group(1)) for m in TECH_PATTERN.finditer(text))
    for t, c in tech.items():
        if t and c >= min_tech:
            found.setdefault(t, "技术")

    return found


def _relations(text: str, entities: dict[str, str]) -> list[tuple[str, str, str]]:
    """模板关系：只在两端都是已知实体时才算"""
    out = []
    names = set(entities)
    for pat, rel in REL_PATTERNS:
        for m in pat.finditer(text):
            a, b = m.group(1).strip(), m.group(2).strip()
            if a in names and b in names and a != b:
                out.append((a, b, rel))
    return out


def build(rows: list[dict], on_progress=None) -> dict:
    """
    用知识块重建图谱。rows 需要 [{id, text, source}]
    """
    t0 = time.time()
    init_db(force=True)

    ent_chunks: dict[str, int] = defaultdict(int)
    ent_type: dict[str, str] = {}
    doc_edges: Counter = Counter()
    cooc: Counter = Counter()
    cooc_evidence: dict[tuple[str, str], int] = {}
    rel_edges: Counter = Counter()
    rel_evidence: dict[tuple[str, str, str], int] = {}

    total = len(rows)
    for i, row in enumerate(rows, 1):
        text = (row.get("text") or "").strip()
        source = row.get("source") or ""
        if not text:
            continue
        ents = extract_entities(text, source)
        for name, typ in ents.items():
            ent_chunks[name] += 1
            ent_type.setdefault(name, typ)

        # 文档 --提及--> 实体
        doc_name = Path(source).name or source
        ent_type.setdefault(doc_name, "文档")
        for name in ents:
            doc_edges[(doc_name, name)] += 1

        # 共现
        names = sorted(ents)
        for x in range(len(names)):
            for y in range(x + 1, len(names)):
                key = (names[x], names[y])
                cooc[key] += 1
                cooc_evidence.setdefault(key, row.get("id"))

        # 模板关系
        for a, b, rel in _relations(text, ents):
            rel_edges[(a, b, rel)] += 1
            rel_evidence.setdefault((a, b, rel), row.get("id"))

        if on_progress and i % 50 == 0:
            on_progress(i, total)

    # 只保留出现 >=2 次的实体；共现 >=2 次才连边
    keep = {n for n, c in ent_chunks.items() if c >= 2 or ent_type.get(n) in ("人物", "机构", "文档")}
    keep |= {n for n in ent_type if ent_type[n] in ("人物", "机构")}
    # 文档节点也要留：它们只有「提及」边，chunks 计数为 0
    keep |= {a for a, _ in doc_edges} | {b for _, b in doc_edges}

    conn = _conn()
    try:
        for name in keep:
            conn.execute(
                "INSERT OR REPLACE INTO nodes(name,type,chunks) VALUES(?,?,?)",
                (name, ent_type.get(name, "概念"), ent_chunks.get(name, 0)),
            )

        def add_edge(a, b, rel, w, ev):
            if a not in keep or b not in keep or a == b:
                return
            # 共现：文档节点不参与（否则每份文档都会变成超级枢纽）
            if rel == "共现" and (ent_type.get(a) == "文档" or ent_type.get(b) == "文档"):
                return
            conn.execute(
                "INSERT INTO edges(src,dst,rel,weight,evidence) VALUES(?,?,?,?,?) "
                "ON CONFLICT(src,dst,rel) DO UPDATE SET weight=weight+excluded.weight",
                (a, b, rel, int(w), str(ev) if ev is not None else None),
            )

        for (a, b), w in doc_edges.items():
            add_edge(a, b, "提及", w, None)
        for (a, b), w in cooc.items():
            add_edge(a, b, "共现", w, cooc_evidence.get((a, b)))
        for (a, b, rel), w in rel_edges.items():
            add_edge(a, b, rel, w, rel_evidence.get((a, b, rel)))

        # 每个节点最多留 MAX_DEG 条最强关系，避免枢纽节点把图铺满
        MAX_DEG = 16
        for row in conn.execute("SELECT name FROM nodes").fetchall():
            nm = row["name"]
            ids = [r["rowid"] for r in conn.execute(
                "SELECT rowid FROM edges WHERE src=? OR dst=? ORDER BY weight DESC LIMIT -1 OFFSET ?",
                (nm, nm, MAX_DEG))]
            if ids:
                conn.executemany("DELETE FROM edges WHERE rowid=?", [(i,) for i in ids])

        # 度数
        conn.execute(
            "UPDATE nodes SET degree = (SELECT COUNT(*) FROM edges WHERE edges.src = nodes.name OR edges.dst = nodes.name)"
        )
        nodes = conn.execute("SELECT COUNT(*) c FROM nodes").fetchone()["c"]
        edges = conn.execute("SELECT COUNT(*) c FROM edges").fetchone()["c"]
        types = {r["type"]: r["c"] for r in conn.execute("SELECT type, COUNT(*) c FROM nodes GROUP BY type")}
        _set_meta(conn, "built_at", time.strftime("%Y-%m-%d %H:%M:%S"))
        _set_meta(conn, "stats", {"nodes": nodes, "edges": edges, "types": types,
                                  "source_chunks": total, "seconds": round(time.time() - t0, 1)})
        conn.commit()
        stats = get_meta()["stats"]
    finally:
        conn.close()

    return stats


# ---------------------------------------------------------------- 查询
def stats() -> dict:
    meta = get_meta()
    if not meta.get("stats"):
        return {"nodes": 0, "edges": 0, "types": {}, "built_at": None}
    out = dict(meta["stats"])
    out["built_at"] = meta.get("built_at")
    return out


def search_entities(q: str, limit: int = 20) -> list[dict]:
    if not DB_PATH.exists():
        return []
    conn = _conn()
    try:
        rows = conn.execute(
            "SELECT name,type,chunks,degree FROM nodes WHERE name LIKE ? ORDER BY degree DESC, chunks DESC LIMIT ?",
            (f"%{q}%", limit),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def neighbors(name: str, depth: int = 1, limit: int = 30) -> dict:
    """返回以 name 为中心的子图"""
    if not DB_PATH.exists():
        return {"center": name, "nodes": [], "edges": []}
    conn = _conn()
    try:
        nodes: dict[str, dict] = {}
        edges: list[dict] = []
        frontier = {name}
        for _ in range(max(1, depth)):
            if not frontier:
                break
            nxt = set()
            for cur in frontier:
                rows = conn.execute(
                    "SELECT src,dst,rel,weight,evidence FROM edges WHERE src=? OR dst=? ORDER BY weight DESC LIMIT ?",
                    (cur, cur, limit),
                ).fetchall()
                for r in rows:
                    other = r["dst"] if r["src"] == cur else r["src"]
                    edges.append({"src": r["src"], "dst": r["dst"], "rel": r["rel"], "weight": r["weight"],
                                  "evidence": r["evidence"]})
                    if other != name:
                        nxt.add(other)
            frontier = nxt - set(nodes)
            for f in frontier:
                row = conn.execute("SELECT name,type,chunks,degree FROM nodes WHERE name=?", (f,)).fetchone()
                if row:
                    nodes[f] = dict(row)

        center = conn.execute("SELECT name,type,chunks,degree FROM nodes WHERE name=?", (name,)).fetchone()
        if center:
            nodes[name] = dict(center)

        # 去重边
        seen, uniq = set(), []
        for e in edges:
            k = (e["src"], e["dst"], e["rel"])
            if k in seen:
                continue
            seen.add(k)
            uniq.append(e)
        return {"center": name, "nodes": list(nodes.values()), "edges": uniq[:200]}
    finally:
        conn.close()


def entity_chunks(name: str, limit: int = 6) -> list[int]:
    """某实体对应的证据块 id（取自边上的 evidence 和 提及边）"""
    if not DB_PATH.exists():
        return []
    conn = _conn()
    try:
        rows = conn.execute(
            "SELECT evidence FROM edges WHERE (src=? OR dst=?) AND evidence IS NOT NULL "
            "ORDER BY weight DESC LIMIT ?",
            (name, name, limit),
        ).fetchall()
        return [int(r["evidence"]) for r in rows if r["evidence"]]
    finally:
        conn.close()


def match_entities(query: str, limit: int = 5) -> list[dict]:
    """问题里直接出现的实体（按名字长度降序，长名优先）"""
    if not DB_PATH.exists():
        return []
    conn = _conn()
    try:
        rows = conn.execute("SELECT name,type,degree,chunks FROM nodes ORDER BY LENGTH(name) DESC").fetchall()
        hit = [dict(r) for r in rows if r["name"] and r["name"] in query]
        hit.sort(key=lambda x: (-len(x["name"]), -x["degree"]))
        return hit[:limit]
    finally:
        conn.close()


def graph_chunks(query: str, limit: int = 3) -> list[dict]:
    """
    Graph-RAG 的一路召回：问题命中的实体 → 邻居实体 → 它们的证据块。
    返回 [{id, entity, hop}]，由调用方去库里取文本。
    """
    ents = match_entities(query, limit=3)
    if not ents:
        return []
    out, seen = [], set()
    for e in ents:
        for cid in entity_chunks(e["name"], limit=2):
            if cid not in seen:
                seen.add(cid)
                out.append({"id": cid, "entity": e["name"], "hop": 1})
        sub = neighbors(e["name"], depth=1, limit=8)
        for n in sub["nodes"]:
            if n["name"] == e["name"]:
                continue
            for cid in entity_chunks(n["name"], limit=1):
                if cid not in seen:
                    seen.add(cid)
                    out.append({"id": cid, "entity": n["name"], "hop": 2})
            if len(out) >= limit:
                break
        if len(out) >= limit:
            break
    return out[:limit]
