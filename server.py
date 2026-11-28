# -*- coding: utf-8 -*-
"""
server.py — 知识库 Web 服务（单进程独占 Milvus Lite）
=====================================================
架构：
    浏览器 / Hermes 插件 / 桌面工具
              │  HTTP (127.0.0.1:8770)
              ▼
        ┌──────────────┐
        │  本服务(单例) │ ←→ Milvus Lite (kb.db) + bge-small-zh 向量模型 + Ollama
        └──────────────┘

为什么必须单进程：Milvus Lite 是「文件库 + 独占锁」，两个进程同时打开会报
PermissionError（LOCK 文件）。所以把库的所有权收归一个常驻服务，其余调用方
全部走 HTTP，锁冲突从根上消除。

启动：
    D:\\hermes\\hermes-agent\\venv\\Scripts\\python.exe server.py
或双击 启动知识库Web.bat
"""

from __future__ import annotations

import json
import logging
import os
import re
import string
import sys
import threading
import time
import traceback
from collections import deque
from pathlib import Path

# ---------------------------------------------------------------------------
# 0. 路径与依赖（kb_core 必须在设置 KB_DIR 之后导入）
# ---------------------------------------------------------------------------
WEB_DIR = Path(__file__).resolve().parent
# 默认从仓库自身找 kb_core（已 vendor 进仓库），克隆下来无需额外配置
KB_CODE_DIR = Path(os.environ.get("KB_CODE_DIR", str(WEB_DIR)))
# 知识库目录默认放仓库下的 kb-data/（.gitignore 已排除，不进版本库）
os.environ.setdefault("KB_DIR", str(KB_CODE_DIR / "kb-data"))
sys.path.insert(0, str(KB_CODE_DIR))

import kb_core  # noqa: E402
import kg  # noqa: E402
import logcfg  # noqa: E402
from metrics import METRICS  # noqa: E402
from rerank import feature_rerank, llm_rerank  # noqa: E402
from rag import (  # noqa: E402
    NO_HIT_ANSWER,
    BM25Index,
    LLMClient,
    LLMError,
    build_messages,
    cap_per_source,
    dedupe_adjacent,
    entity_guard,
    expand_query,
    filter_relevant,
    rrf_fuse,
    normalize_citations,
    strip_citation_trailer,
    tokenize,
)

from fastapi import FastAPI, HTTPException, Query, Request  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

DOC_TYPES = (".txt", ".md", ".markdown", ".pdf", ".docx", ".pptx")
STATIC_DIR = WEB_DIR / "static"
SETTINGS_PATH = WEB_DIR / "settings.json"

# ---------------------------------------------------------------------------
# 1. 配置
# ---------------------------------------------------------------------------
DEFAULT_SETTINGS = {
    "server": {"host": "127.0.0.1", "port": 8770},
    "llm": {
        "provider": "ollama",
        "base_url": "http://127.0.0.1:11434",
        "model": "qwen3:1.7b",
        "temperature": 0.2,
        "num_ctx": 8192,
        "timeout": 300,
        "think": False,          # qwen3 默认先吐思维链，RAG 场景关掉更快更干净
        "keep_alive": "30m",     # 模型常驻显存，避免每次提问都冷加载 ~50 秒
    },
    "retrieval": {
        "top_k": 5, "mode": "hybrid", "candidates": 30, "min_sim": 0.40,
        "max_per_source": 2,
        # 图谱召回默认关闭：消融实验（eval/graph_ablation.json）显示它触发 14/40 题、
        # 注入 21 块，但开/关的 Recall@5 完全一致；叠加重排时还会挤掉 1 题（-3.1pp）。
        # 保留接口与页面，需要时用 graph=true 打开。
        "graph": False,
        # 重排：feature = 多特征融合（毫秒级，默认开）；llm = 本地模型逐条打分（慢，默认关）
        "rerank": {"enabled": True, "weights": {}, "llm": False, "llm_min_score": 0},
        # 多查询改写：把原问题扩成 N 条检索式，各自召回后融合（提升召回覆盖面）
        "multi_query": {"enabled": False, "n": 3, "use_llm": True},
    },
    "chunk": {"size": 500, "overlap": 50},
}

_settings_lock = threading.Lock()
SETTINGS: dict = {}


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _apply_env_overrides(cfg: dict) -> dict:
    """
    环境变量覆盖（部署用）：Docker/compose 里不方便改 settings.json 时用它。
      KB_LLM_BASE_URL / KB_LLM_MODEL / KB_RETRIEVAL_MODE
    """
    pairs = (
        (("KB_LLM_BASE_URL",), ("llm", "base_url")),
        (("KB_LLM_MODEL",), ("llm", "model")),
        (("KB_RETRIEVAL_MODE",), ("retrieval", "mode")),
    )
    for env_names, path in pairs:
        for name in env_names:
            val = os.environ.get(name)
            if val:
                cfg[path[0]][path[1]] = val
                break
    return cfg


def load_settings() -> dict:
    global SETTINGS
    data = {}
    if SETTINGS_PATH.exists():
        try:
            data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            data = {}
    SETTINGS = _apply_env_overrides(_deep_merge(DEFAULT_SETTINGS, data))
    return SETTINGS


def save_settings(patch: dict) -> dict:
    with _settings_lock:
        merged = _deep_merge(SETTINGS, patch)
        SETTINGS_PATH.write_text(
            json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return merged


def llm_client() -> LLMClient:
    return LLMClient(SETTINGS["llm"])


# 辅助调用（改写 / 指代消解 / 重排打分）必须「限时 + 限 token」：
# 1.7B 在个别 prompt 上会重复输出到超时（实测一次 300 秒，把评测卡死），
# 这些调用失败无所谓（有确定性兜底），但绝不能拖垮主问答链路。
AUX_TIMEOUT = 12.0
AUX_NUM_PREDICT = 160
_REWRITE_CIRCUIT = {"fails": 0, "open": False}
CIRCUIT_OPEN_AFTER = 3


def llm_client_aux(num_predict: int = AUX_NUM_PREDICT, timeout: float = AUX_TIMEOUT) -> LLMClient:
    cfg = dict(SETTINGS["llm"])
    cfg["timeout"] = timeout
    cfg["num_predict"] = num_predict
    return LLMClient(cfg)


# ---------------------------------------------------------------------------
# 2. 库状态缓存（块列表 + BM25 索引）
# ---------------------------------------------------------------------------
DB_LOCK = threading.RLock()


class KBState:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.rows: list[dict] | None = None
        self.rows_ts = 0.0
        self.bm25 = BM25Index()
        self.connected = False
        self.connect_error = ""

    def dirty(self) -> None:
        with self.lock:
            self.rows = None
            self.rows_ts = 0.0


KB = KBState()

# ---------------------------------------------------------------------------
# 2.5 预热：向量模型 + 大模型
#     bge 模型首次加载要一两分钟（torch 冷启动），大模型冷加载约 50 秒。
#     都放到服务启动后台线程里做，用户看到页面时已经「热」了。
# ---------------------------------------------------------------------------
EMBED_LOCK = threading.Lock()


class Warmup:
    def __init__(self) -> None:
        self.embed_ready = False
        self.embed_error = ""
        self.embed_started_at = 0.0
        self.llm_ready = False
        self.llm_loading = False

    def snapshot(self) -> dict:
        return {
            "embedding": {
                "model": kb_core.EMBED_MODEL_NAME,
                "ready": self.embed_ready,
                "loading": (not self.embed_ready) and bool(self.embed_started_at),
                "error": self.embed_error,
                "seconds": round(time.time() - self.embed_started_at, 1) if self.embed_started_at and not self.embed_ready else 0,
            },
            "llm_warm": self.llm_ready,
        }


WARM = Warmup()


def ensure_embedding() -> None:
    """加载向量模型（进程内只加载一次；并发请求排队等第一个）。"""
    if WARM.embed_ready:
        return
    with EMBED_LOCK:
        if WARM.embed_ready:
            return
        WARM.embed_started_at = WARM.embed_started_at or time.time()
        try:
            kb_core.get_model()
            WARM.embed_ready = True
            WARM.embed_error = ""
        except Exception as e:  # noqa: BLE001
            WARM.embed_error = f"向量模型加载失败：{e}"
            raise


def warmup_all() -> None:
    """启动后台任务：连库 → 加载向量模型 → 把大模型装进显存。"""
    ensure_client()
    try:
        if KB.connected:
            get_rows(force=True)          # 顺便预热关键词索引
        ensure_embedding()
    except Exception:  # noqa: BLE001
        pass
    try:
        WARM.llm_loading = True
        WARM.llm_ready = llm_client().warmup()
    except Exception:  # noqa: BLE001
        pass
    finally:
        WARM.llm_loading = False


def ensure_client() -> None:
    """尝试打开 Milvus。失败时把错误记下来，让 /api/status 如实上报。"""
    with DB_LOCK:
        try:
            kb_core.get_client()
            KB.connected = True
            KB.connect_error = ""
        except Exception as e:  # noqa: BLE001
            KB.connected = False
            KB.connect_error = _explain_milvus_error(e)


def _explain_milvus_error(e: Exception) -> str:
    msg = str(e)
    db_path = str(kb_core.DB_PATH)
    # 中文路径是新手第一号坑：faiss 用 ANSI 路径打开 .idx，报错却只说「打不开文件」
    if db_path != db_path.encode("ascii", "ignore").decode():
        return (
            f"知识库路径含中文/非 ASCII 字符，Milvus Lite 无法打开：{db_path}\n"
            "把它放到纯英文路径再启动，例如设置环境变量 KB_DIR=C:\\kb-data；"
            "或在 Windows 上用 .\\scripts\\start_rag.ps1 -AsciiTemp（自动复制到 %TEMP%）。"
        )
    if "PermissionError" in type(e).__name__ or "Permission denied" in msg:
        return (
            "无法打开 kb.db：文件被其它程序占用或没有写权限。"
            "请先关掉另一个正在使用同一个库的进程（Milvus Lite 同一时刻只允许一个进程）。"
        )
    if "Open local milvus failed" in msg:
        return "无法打开 kb.db：可能被其它进程独占（Milvus Lite 同一时刻只允许一个进程）。"
    return f"打开知识库失败：{msg}"


def _query_all() -> list[dict]:
    """分页取出全部块（Milvus 单次 query 有 limit 上限，必须翻页）。"""
    client = kb_core.get_client()
    out: list[dict] = []
    offset, batch = 0, 2048
    while True:
        rows = client.query(
            "kb", output_fields=["id", "text", "source"], limit=batch, offset=offset
        )
        out.extend(rows)
        if len(rows) < batch:
            break
        offset += batch
    return out


def get_rows(force: bool = False) -> list[dict]:
    with KB.lock:
        stale = KB.rows is None or (time.time() - KB.rows_ts) > 8
        if force or stale:
            KB.rows = _query_all()
            KB.rows_ts = time.time()
            new_ids = [r.get("id") for r in KB.rows]
            if KB.bm25.doc_ids != new_ids:
                KB.bm25.build(KB.rows)
        return KB.rows


def search_sources() -> dict:
    out: dict[str, int] = {}
    for r in get_rows():
        out[r.get("source", "")] = out.get(r.get("source", ""), 0) + 1
    return out


# ---------------------------------------------------------------------------
# 3. 混合检索
# ---------------------------------------------------------------------------
def vector_search(query: str, limit: int) -> list[dict]:
    client = kb_core.get_client()
    ensure_embedding()
    vec = kb_core.embed_texts([query])[0]
    res = client.search("kb", data=[vec], limit=limit, output_fields=["text", "source"])
    hits: list[dict] = []
    for h in res[0] if res else []:
        ent = h.get("entity", {}) or {}
        hits.append(
            {
                "id": h.get("id"),
                "text": ent.get("text", ""),
                "source": ent.get("source", ""),
                "sim": round(float(h.get("distance", 0.0)), 4),
            }
        )
    return hits


logger = logging.getLogger("kb")


# ---------------------------------------------------------------------------
# 3.0 多查询改写：把一个问题扩成几条检索式
# ---------------------------------------------------------------------------
# 为什么需要：单个查询只能命中一种表述。用户问「怎么防止大模型编数据」，
# 语料里的说法可能是「幻觉」「捏造」「不依据资料回答」—— 一词之差就召不回。
# 让模型生成 3 条不同措辞的检索式，各自召回后融合，能把漏掉的段捞回来。
REWRITE_PROMPT = """把用户问题改写成 3 条不同的中文检索式，用于在知识库里检索相关段落。

要求：
- 每行一条，不带序号、不带解释
- 三条分别侧重：关键词组合、完整口语问法、可能出现的专业术语
- 保留问题里的专有名词和数字，不要换成人称代词
- 不要输出与问题无关的内容

问题：{question}
"""


def _heuristic_variants(query: str) -> list[str]:
    """没有大模型时（或调用失败）的兜底：扩词 + 去虚词的关键词串。"""
    out = [query]
    expanded = expand_query(query)
    if expanded != query:
        out.append(expanded)
    kw = " ".join(t for t in tokenize(query) if len(t) > 1)
    if kw and kw != query:
        out.append(kw)
    return out


def _llm_variants(query: str, n: int = 3) -> list[str]:
    """
    让本地 qwen3 生成检索式；任何异常都退回启发式，保证不会因为改写失败而答不了。

    熔断：连续 3 次超时/失败后，本次进程内不再尝试 LLM 改写（直接走启发式），
    否则每个请求都要先白等 12 秒 —— 评测和演示都会被拖死。
    """
    if _REWRITE_CIRCUIT["open"]:
        return _heuristic_variants(query)
    try:
        client = llm_client_aux()
        if not client.health().get("available"):
            return _heuristic_variants(query)
        pieces = []
        for piece in client.chat_stream(
            [{"role": "user", "content": REWRITE_PROMPT.format(question=query)}]
        ):
            pieces.append(piece)
        lines = []
        for ln in "".join(pieces).splitlines():
            ln = re.sub(r"^[\s\-*•\d.、）)①-⑩]+", "", ln).strip()
            if 2 <= len(ln) <= 80 and not ln.startswith(("{", "[", "问题", "改写")):
                lines.append(ln)
        variants: list[str] = []
        for ln in lines:
            if ln != query and ln not in variants:
                variants.append(ln)
        if not variants:
            return _heuristic_variants(query)
        _REWRITE_CIRCUIT["fails"] = 0
        return [query] + variants[: max(n - 1, 1)]
    except Exception as e:  # noqa: BLE001
        METRICS.inc("rewrite_fallback")
        _REWRITE_CIRCUIT["fails"] += 1
        if _REWRITE_CIRCUIT["fails"] >= CIRCUIT_OPEN_AFTER:
            _REWRITE_CIRCUIT["open"] = True
            logger.warning("查询改写连续失败 %d 次，本次进程内改用启发式改写", _REWRITE_CIRCUIT["fails"])
        else:
            logger.warning("查询改写失败，退回启发式：%s", e)
        return _heuristic_variants(query)


def _one_query_hits(query: str, search_query: str, cand: int) -> tuple[list[dict], int]:
    """一条检索式的候选：向量（扩词时双路） + BM25 → RRF 融合。返回 (融合结果, 向量候选数)。"""
    vec_hits = vector_search(search_query, cand)
    if search_query != query:
        # 扩词后的查询是「简历模板」向量，会把任何一份简历都捞上来（哪怕名字不对）。
        # 所以原始查询再单独跑一路，两路合并，保住实体本身的匹配。
        extra = vector_search(query, min(cand, 20))
        known = {h["id"] for h in vec_hits}
        for h in extra:
            if h["id"] not in known:
                vec_hits.append(h)
        vec_hits.sort(key=lambda h: h.get("sim") or 0.0, reverse=True)
        vec_hits = vec_hits[: cand * 2]

    lex_raw = KB.bm25.search(search_query, cand)
    docs = getattr(KB.bm25, "docs", get_rows())
    lex_hits = [
        {
            "id": x["id"],
            "text": (docs[x["idx"]].get("text") if x["idx"] < len(docs) else ""),
            "source": (docs[x["idx"]].get("source") if x["idx"] < len(docs) else ""),
            "score": x["score"],
        }
        for x in lex_raw
    ]
    return rrf_fuse(vec_hits, lex_hits, top_k=cand), len(vec_hits)


def _merge_variants(hit_lists: list[list[dict]], top_k: int, k: int = 60) -> list[dict]:
    """
    多查询融合：同一条块在几条检索式里都靠前，就往前走（RRF，跨查询同样适用）。
    只出现在一条检索式里的块也能留下 —— 这正是「多路召回」想要的覆盖面。
    """
    acc: dict = {}
    for hits in hit_lists:
        for rank, h in enumerate(hits):
            key = h.get("id")
            item = acc.get(key)
            if item is None:
                item = dict(h)
                item["rrf"] = 0.0
                item["variant_hits"] = 0
                acc[key] = item
            item["rrf"] += 1.0 / (k + rank + 1)
            item["variant_hits"] += 1
            # 保留见过的最高语义分，过滤相关性时要用
            if (h.get("sim") or 0) > (item.get("sim") or 0):
                item["sim"] = h.get("sim")

    items = sorted(acc.values(), key=lambda x: x["rrf"], reverse=True)
    top = items[:top_k]
    if top:
        best = top[0]["rrf"] or 1.0
        for h in top:
            h["score"] = round(h["rrf"] / best, 3)
            h.pop("rrf", None)
            h["source_name"] = h.get("source_name") or _basename(h.get("source", ""))
    return top


def hybrid_search(
    query: str,
    top_k: int = 5,
    mode: str = "hybrid",
    use_rerank: bool | None = None,
    use_graph: bool | None = None,
    use_multi_query: bool | None = None,
) -> dict:
    """
    检索主流程：
        查询改写（可选多路） → 向量 + BM25 召回 → RRF 融合 → 去重/配额/实体校验/相关性闸门
        → 多特征重排（可选再叠加 LLM 重排） → 知识图谱补充 → top_k

    use_* 参数为 None 时读 settings.json，显式传入则覆盖 —— 评测脚本靠这个做消融，
    不用改一次配置重启一次服务。
    """
    t0 = time.time()
    cfg = SETTINGS["retrieval"]
    cand = max(20, int(cfg.get("candidates", 30)), top_k * 6)
    min_sim = float(cfg.get("min_sim", 0.32))
    max_per_source = int(cfg.get("max_per_source", 2))
    rerank_cfg = cfg.get("rerank") or {}
    mq_cfg = cfg.get("multi_query") or {}

    rerank_on = bool(rerank_cfg.get("enabled", True)) if use_rerank is None else bool(use_rerank)
    graph_on = bool(cfg.get("graph", True)) if use_graph is None else bool(use_graph)
    mq_on = bool(mq_cfg.get("enabled", False)) if use_multi_query is None else bool(use_multi_query)

    # 短问句补字段词：「张三是谁」→「张三 姓名 性别 职称 学历 毕业院校 …」
    search_query = expand_query(query)

    variants = [query]
    if mq_on:
        n = max(int(mq_cfg.get("n", 3)), 2)
        variants = _llm_variants(query, n) if mq_cfg.get("use_llm", True) else _heuristic_variants(query)
        variants = variants[:n]

    with DB_LOCK:
        per_variant: list[list[dict]] = []
        vec_total = 0
        for v in variants:
            sv = expand_query(v)
            if mode == "vector":
                vh = vector_search(sv, cand)
                for i, h in enumerate(vh, 1):
                    h["score"] = round(min(max(h.get("sim") or 0.0, 0.0), 1.0), 3)
                    h["source_name"] = _basename(h.get("source", ""))
                    h["vec_rank"] = i
                    h["lex_rank"] = None
                per_variant.append(vh)
                vec_total += len(vh)
            else:
                fused, n_vec = _one_query_hits(v, sv, cand)
                per_variant.append(fused)
                vec_total += n_vec
        hits = per_variant[0] if len(per_variant) == 1 else _merge_variants(per_variant, cand)

    graph_used: list[dict] = []
    if mode == "vector":
        hits = entity_guard(hits, query)
        hits = filter_relevant(hits, query=search_query, min_sim=min_sim)
    else:
        hits = dedupe_adjacent(hits, 0.85) if mode == "hybrid" else hits
        hits = cap_per_source(hits, max_per_source)
        hits = entity_guard(hits, query)          # 人物问句：名字必须真的出现在候选里
        hits = filter_relevant(hits, query=search_query, min_sim=min_sim)
        # 第三路：知识图谱召回（问题里命中实体 → 取实体证据块与一跳邻居的块）
        hits, graph_used = _attach_graph_hits(query, hits, top_k, get_rows(), graph_on)

    # ---- 重排：候选集先别急着截断，让重排看到足够多的选项 ----
    rerank_info: dict = {"used": False}
    if rerank_on and hits:
        t1 = time.time()
        hits = feature_rerank(hits, query, rerank_cfg.get("weights") or {})
        rerank_info = {"used": True, "method": "feature"}
        if rerank_cfg.get("llm"):
            client = llm_client_aux(num_predict=400, timeout=30.0)
            if client.health().get("available"):
                hits, extra = llm_rerank(
                    client, query, hits, top_k,
                    min_score=float(rerank_cfg.get("llm_min_score", 0)),
                )
                rerank_info.update(extra)
                rerank_info["method"] = "feature+llm"
        rerank_info["ms"] = int((time.time() - t1) * 1000)

    hits = hits[:top_k]
    for h in hits:
        h["source_name"] = h.get("source_name") or _basename(h.get("source", ""))
        h.setdefault("vec_rank", None)
        h.setdefault("lex_rank", None)

    elapsed = int((time.time() - t0) * 1000)
    METRICS.observe(f"search.{mode}", elapsed)
    if mq_on:
        METRICS.inc("search_multi_query")

    return {
        "query": query,
        "expanded": search_query if search_query != query else "",
        "variants": variants[1:] if len(variants) > 1 else [],
        "mode": mode,
        "graph": graph_used,
        "hits": hits,
        "ms": elapsed,
        "rerank": rerank_info,
        "candidates": {"vector": vec_total},
    }


def _attach_graph_hits(query: str, hits: list[dict], top_k: int, rows: list[dict],
                       enabled: bool | None = None) -> tuple[list[dict], list[dict]]:
    """把图谱召回的块补进结果（只补没出现过的，最多 2 条），并返回用到的实体"""
    if enabled is None:
        enabled = bool(SETTINGS["retrieval"].get("graph", True))
    if not enabled:
        return hits, []
    try:
        got = kg.graph_chunks(query, limit=3)
    except Exception:  # noqa: BLE001
        return hits, []
    if not got:
        return hits, []

    by_id = {r.get("id"): r for r in rows}
    have = {h.get("id") for h in hits}
    extra, used = [], []
    for g in got:
        if len(extra) >= 2:
            break
        if g["id"] in have:
            continue
        row = by_id.get(g["id"])
        if not row:
            continue
        extra.append({
            "id": g["id"],
            "text": row.get("text", ""),
            "source": row.get("source", ""),
            "source_name": _basename(row.get("source", "")),
            "sim": None,
            "vec_rank": None,
            "lex_rank": None,
            "graph_rank": g["hop"],
            "graph_entity": g["entity"],
            "score": 0.5,
        })
        have.add(g["id"])
        used.append({"entity": g["entity"], "hop": g["hop"]})
    return hits + extra, used


def _basename(p: str) -> str:
    return str(p).replace("/", "\\").split("\\")[-1]


# ---------------------------------------------------------------------------
# 4. 导入任务
# ---------------------------------------------------------------------------
class ImportJob:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.thread: threading.Thread | None = None
        self.cancel = threading.Event()
        self.pause = threading.Event()
        self.files: list[Path] = []
        self.logs: deque = deque(maxlen=2000)
        self.seq = 0
        self.state = self._fresh()

    @staticmethod
    def _fresh() -> dict:
        return {
            "running": False,
            "paused": False,
            "current": "",
            "done_chunks": 0,
            "total_chunks": 0,
            "files_total": 0,
            "files_done": 0,
            "ok": 0,
            "skip": 0,
            "fail": 0,
            "chunks": 0,
            "started": None,
            "ended": None,
            "dir": "",
        }

    def log(self, msg: str) -> None:
        with self.lock:
            self.seq += 1
            self.logs.append(
                {"seq": self.seq, "t": time.strftime("%H:%M:%S"), "msg": msg}
            )

    def logs_since(self, since: int) -> list[dict]:
        with self.lock:
            return [x for x in self.logs if x["seq"] > since]

    def snapshot(self, since: int = 0) -> dict:
        with self.lock:
            st = dict(self.state)
        st["logs"] = self.logs_since(since)
        st["seq"] = self.seq
        return st

    # ---------------------------------------------------------------- 运行
    def start(self, files: list[Path], directory: str) -> None:
        if self.thread and self.thread.is_alive():
            raise RuntimeError("已经有一个导入任务在跑")
        self.files = files
        self.cancel.clear()
        self.pause.clear()
        self.logs.clear()
        self.seq = 0
        self.state = self._fresh()
        self.state.update({"running": True, "files_total": len(files), "dir": directory,
                           "started": time.time()})
        self.log(f"开始导入 {len(files)} 个文件")
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _worker(self) -> None:
        files = list(self.files)
        try:
            for i, f in enumerate(files, 1):
                while self.pause.is_set() and not self.cancel.is_set():
                    time.sleep(0.2)
                if self.cancel.is_set():
                    self.log("已停止")
                    break

                with self.lock:
                    self.state["current"] = f.name
                    self.state["done_chunks"] = 0
                    self.state["total_chunks"] = 0

                def on_progress(done: int, total: int, _f: Path = f) -> None:
                    with self.lock:
                        self.state["done_chunks"] = done
                        self.state["total_chunks"] = total

                try:
                    res = kb_core.add_document_file(
                        f, on_progress=on_progress, cancel_event=self.cancel
                    )
                except Exception as e:  # noqa: BLE001
                    with self.lock:
                        self.state["fail"] += 1
                        self.state["files_done"] = i
                    self.log(f"[失败] {f.name}：{e}")
                    continue

                if res.get("skipped"):
                    with self.lock:
                        self.state["skip"] += 1
                        self.state["files_done"] = i
                    self.log(f"[跳过] {f.name}（未变化）")
                elif res.get("error"):
                    with self.lock:
                        self.state["fail"] += 1
                        self.state["files_done"] = i
                    self.log(f"[失败] {f.name}：{res['error']}")
                else:
                    with self.lock:
                        self.state["ok"] += 1
                        self.state["files_done"] = i
                        self.state["chunks"] += res.get("chunks", 0)
                    self.log(f"[导入] {f.name}：{res.get('chunks', 0)} 块")

                KB.dirty()
        except Exception:  # noqa: BLE001
            self.log("导入线程异常：" + traceback.format_exc(limit=2))
        finally:
            with self.lock:
                self.state["running"] = False
                self.state["ended"] = time.time()
                self.state["current"] = ""
                st = dict(self.state)
            self.log(
                f"结束：成功 {st['ok']} / 跳过 {st['skip']} / 失败 {st['fail']}，"
                f"新增 {st['chunks']} 块"
            )
            KB.dirty()

    def pause_job(self) -> None:
        self.pause.set()
        with self.lock:
            self.state["paused"] = True
        self.log("已暂停")

    def resume_job(self) -> None:
        self.pause.clear()
        with self.lock:
            self.state["paused"] = False
        self.log("已恢复")

    def stop_job(self) -> None:
        self.cancel.set()
        self.pause.clear()
        self.log("正在停止…（处理完当前块后退出）")


JOB = ImportJob()


SKIP_DIR_NAMES = {
    "$recycle.bin", "system volume information", "windows", "winsxs",
    "node_modules", ".git", ".svn", "appdata", "programdata",
    "__pycache__", ".cache", "temp", "tmp",
}
MAX_SCAN_FILES = 2000          # 一次最多扫多少个候选文档
MAX_SCAN_BYTES = 400 * 1024 * 1024   # 校验哈希最多读 400MB，防止扫整盘卡死


def scan_dir(directory: str, recursive: bool = True) -> dict:
    """
    扫描目录，按 sha256 分列「待处理 / 已处理」。

    recursive=False 时只看当前这一层，适合「下载文件夹」这种顶层是文档、
    子目录里全是别的源码/资料的情况。

    不用 Path.rglob：它在遇到无权限目录（System Volume Information 之类）时
    会直接抛异常，导致「扫 D 盘根目录」整个失败。改用 os.walk + onerror 忽略。
    同时对文件数和校验字节数设上限，避免有人直接选整块磁盘时卡几分钟。
    """
    import os as _os

    d = Path(directory)
    if not d.is_dir():
        raise HTTPException(status_code=400, detail=f"目录不存在：{directory}")

    state = kb_core.get_state()
    candidates: list[Path] = []
    truncated = False
    for root, dirnames, filenames in _os.walk(str(d), topdown=True, onerror=lambda e: None):
        dirnames[:] = [
            x for x in dirnames
            if not x.startswith((".", "$")) and x.lower() not in SKIP_DIR_NAMES
        ] if recursive else []
        for name in filenames:
            if Path(name).suffix.lower() in DOC_TYPES:
                candidates.append(Path(root) / name)
                if len(candidates) >= MAX_SCAN_FILES:
                    truncated = True
                    break
        if truncated:
            break

    pending, done = [], []
    hashed_bytes = 0
    for f in sorted(candidates, key=lambda p: str(p).lower()):
        try:
            size = f.stat().st_size
        except OSError:
            continue
        rec = state.get(str(f))
        changed = True
        if rec and rec.get("hash"):
            if hashed_bytes + size > MAX_SCAN_BYTES:
                truncated = True
                changed = True          # 没来得及校验就当待处理，安全
            else:
                try:
                    hashed_bytes += size
                    changed = rec["hash"] != kb_core._sha256(f)
                except OSError:
                    changed = True
        item = {"path": str(f), "name": f.name, "size": size,
                "size_kb": round(size / 1024, 1)}
        if changed:
            pending.append(item)
        else:
            item["chunks"] = rec.get("chunks", 0)
            done.append(item)

    return {"dir": str(d), "pending": pending, "done": done,
            "pending_count": len(pending), "done_count": len(done),
            "truncated": truncated, "recursive": recursive}


# ---------------------------------------------------------------------------
# 5. FastAPI
# ---------------------------------------------------------------------------
app = FastAPI(title="Milvus 知识库 Web", docs_url="/api/docs", redoc_url=None)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _timing(request: Request, call_next):
    """请求级计时：所有接口的耗时都进指标；超过 3 秒的请求单独记一条慢日志。"""
    t0 = time.time()
    try:
        response = await call_next(request)
    except Exception:  # noqa: BLE001
        METRICS.error("http", f"{request.method} {request.url.path}")
        raise
    ms = int((time.time() - t0) * 1000)
    METRICS.observe("http.total", ms)
    METRICS.inc(f"http.{request.method.lower()}")
    if ms > 3000:
        logger.info("slow request", extra={"path": request.url.path, "ms": ms,
                                           "status": response.status_code})
    return response


@app.on_event("startup")
def _on_startup() -> None:
    load_settings()
    logcfg.setup(WEB_DIR / "logs")
    threading.Thread(target=warmup_all, daemon=True, name="warmup").start()
    KB.dirty()


@app.post("/api/admin/warmup")
def api_warmup():
    """手动预热：加载向量模型 + 把大模型装进显存。"""
    threading.Thread(target=warmup_all, daemon=True).start()
    return {"started": True}


@app.exception_handler(Exception)
async def _unhandled(request: Request, exc: Exception):
    return JSONResponse(status_code=500, content={"detail": f"{type(exc).__name__}: {exc}"})


# ---------------------------------------------------------------- 状态
@app.get("/api/status")
def api_status():
    kb_info = {"connected": KB.connected, "error": KB.connect_error,
               "db_path": str(kb_core.DB_PATH),
               "docs_dir": str(kb_core.DOCS_DIR)}
    if not KB.connected:
        ensure_client()
        kb_info.update({"connected": KB.connected, "error": KB.connect_error})
    if KB.connected:
        try:
            with DB_LOCK:
                total = kb_core.count()
                rows = get_rows()
            kb_info.update({
                "total": total,
                "sources": len({r.get("source") for r in rows}),
                "bm25_ready": len(KB.bm25.doc_ids) > 0,
                "bm25_docs": len(KB.bm25.doc_ids),
            })
        except Exception as e:  # noqa: BLE001
            kb_info["error"] = f"读取统计失败：{e}"
    return {
        "kb": kb_info,
        "llm": llm_client().health(),
        "warm": WARM.snapshot(),
        "retrieval": SETTINGS["retrieval"],
        "import": {k: v for k, v in JOB.snapshot(0).items() if k != "logs"},
        "python": sys.version.split()[0],
    }


# ---------------------------------------------------------------- 指标
@app.get("/api/metrics")
def api_metrics():
    """进程内指标快照：计数 + 各阶段延迟分位 + 最近错误。"""
    return METRICS.snapshot()


@app.get("/metrics")
def prometheus_metrics():
    """Prometheus 文本格式（方便以后接 Grafana，现在也能直接 curl 看）。"""
    return PlainTextResponse(METRICS.prometheus())


# ---------------------------------------------------------------- 会话
@app.get("/api/session/{session_id}")
def api_session_get(session_id: str):
    turns = _session_history(session_id)
    return {"session_id": session_id, "turns": turns, "turns_count": len(turns)}


@app.delete("/api/session/{session_id}")
def api_session_clear(session_id: str):
    with _SESSION_LOCK:
        SESSIONS.pop(session_id, None)
    return {"cleared": session_id}


@app.get("/api/sources")
def api_sources():
    srcs = search_sources()
    items = [
        {"source": k, "name": _basename(k), "chunks": v}
        for k, v in sorted(srcs.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    return {"total": len(items), "items": items}


@app.get("/api/chunks")
def api_chunks(
    q: str = Query("", description="在块内容/来源里做子串筛选"),
    source: str = Query("", description="只看某个来源文件"),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    rows = get_rows()
    kw = q.strip().lower()
    filtered = []
    for r in rows:
        src = r.get("source", "")
        if source and src != source:
            continue
        text = r.get("text", "")
        if kw and kw not in text.lower() and kw not in src.lower():
            continue
        filtered.append(r)
    page = filtered[offset : offset + limit]
    return {
        "total": len(filtered),
        "offset": offset,
        "limit": limit,
        "items": [
            {"id": r.get("id"), "text": r.get("text", ""), "source": r.get("source", ""),
             "name": _basename(r.get("source", ""))}
            for r in page
        ],
    }


@app.get("/api/chunks/{chunk_id}")
def api_chunk(chunk_id: int):
    client = kb_core.get_client()
    rows = client.query("kb", ids=[chunk_id], output_fields=["id", "text", "source"])
    if not rows:
        raise HTTPException(status_code=404, detail="块不存在")
    r = rows[0]
    return {"id": r.get("id"), "text": r.get("text", ""), "source": r.get("source", ""),
            "name": _basename(r.get("source", ""))}


@app.delete("/api/chunks/{chunk_id}")
def api_delete_chunk(chunk_id: int):
    with DB_LOCK:
        kb_core.delete_by_id(chunk_id)
    KB.dirty()
    return {"deleted": chunk_id}


@app.delete("/api/sources")
def api_delete_source(path: str = Query(...)):
    with DB_LOCK:
        client = kb_core.get_client()
        kb_core._delete_by_source(client, path)  # noqa: SLF001 —— 复用核心里的转义逻辑
    _state_remove(path)
    KB.dirty()
    return {"deleted": path}


def _state_remove(path: str) -> None:
    try:
        st = kb_core.get_state()
        if str(path) in st:
            st.pop(str(path), None)
            kb_core._save_state(st)  # noqa: SLF001
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------- 知识图谱
KG_JOB = {"running": False, "started": 0.0, "done": 0.0, "stats": {}}


@app.get("/api/kg/stats")
def api_kg_stats():
    st = kg.stats()
    st["running"] = KG_JOB["running"]
    return st


@app.post("/api/kg/build")
def api_kg_build():
    if KG_JOB["running"]:
        return {"started": False, "message": "正在构建中"}

    def worker():
        KG_JOB["running"] = True
        KG_JOB["started"] = time.time()
        try:
            rows = get_rows(force=True)
            KG_JOB["stats"] = kg.build(rows)
        except Exception as e:  # noqa: BLE001
            KG_JOB["stats"] = {"error": str(e)}
        finally:
            KG_JOB["running"] = False
            KG_JOB["done"] = time.time()

    threading.Thread(target=worker, daemon=True).start()
    return {"started": True}


@app.get("/api/kg/entities")
def api_kg_entities(q: str = Query("", description="实体名模糊搜索"), limit: int = Query(20, ge=1, le=100)):
    return {"items": kg.search_entities(q, limit)}


@app.get("/api/kg/graph")
def api_kg_graph(entity: str = Query(...), depth: int = Query(1, ge=1, le=2)):
    return kg.neighbors(entity, depth=depth)


@app.get("/api/kg/chunks")
def api_kg_chunks(entity: str = Query(...)):
    ids = kg.entity_chunks(entity, limit=6)
    rows = get_rows()
    by_id = {r.get("id"): r for r in rows}
    out = []
    for cid in ids:
        r = by_id.get(cid)
        if r:
            out.append({"id": cid, "text": (r.get("text") or "")[:400],
                        "source": r.get("source", ""), "name": _basename(r.get("source", ""))})
    return {"entity": entity, "items": out}


# ---------------------------------------------------------------- 检索 / 问答
@app.post("/api/search")
def api_search(payload: dict):
    query = (payload.get("query") or "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="query 不能为空")
    top_k = int(payload.get("top_k") or SETTINGS["retrieval"].get("top_k", 5))
    mode = payload.get("mode") or SETTINGS["retrieval"].get("mode", "hybrid")
    try:
        return hybrid_search(
            query,
            top_k=top_k,
            mode=mode,
            use_rerank=payload.get("rerank"),
            use_graph=payload.get("graph"),
            use_multi_query=payload.get("multi_query"),
        )
    except Exception as e:  # noqa: BLE001
        METRICS.error("search", str(e))
        raise HTTPException(status_code=500, detail=f"检索失败：{e}") from e


def _sse(obj: dict) -> str:
    return "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"


# ---------------------------------------------------------------- 多轮会话
# 有 session_id 时服务端自己记历史，前端不用再把 history 传回来；
# 只传 history 的老客户端照旧可用（兼容 Hermes 插件）。
SESSIONS: dict[str, dict] = {}
_SESSION_LOCK = threading.Lock()
MAX_SESSIONS = 50
MAX_TURNS = 8


def _session_history(session_id: str) -> list[dict]:
    if not session_id:
        return []
    with _SESSION_LOCK:
        sess = SESSIONS.get(session_id)
        return list(sess["turns"]) if sess else []


def _session_append(session_id: str, role: str, content: str) -> None:
    if not session_id:
        return
    content = (content or "").strip()
    if not content:
        return
    with _SESSION_LOCK:
        sess = SESSIONS.get(session_id)
        if sess is None:
            # 超过上限就丢最久没用的那个会话（单机演示，不需要真正的 TTL 存储）
            if len(SESSIONS) >= MAX_SESSIONS:
                oldest = min(SESSIONS.items(), key=lambda kv: kv[1]["ts"])[0]
                SESSIONS.pop(oldest, None)
            sess = {"turns": deque(maxlen=MAX_TURNS * 2), "ts": time.time()}
            SESSIONS[session_id] = sess
        sess["turns"].append({"role": role, "content": content[:800]})
        sess["ts"] = time.time()


# 指代消解：多轮里「它有什么限制」这种问题直接拿去检索必然失败，
# 先让模型把问题改写成不依赖上下文的独立问句，再走正常检索。
_PRONOUNS = ("它", "他", "她", "这个", "那个", "这些", "那些", "上面", "刚才", "该", "这种", "那种")

_CONDENSE_PROMPT = """根据对话历史，把用户的最新问题改写成一句不依赖上下文、可以单独检索的完整问题。

要求：
- 只输出改写后的问题，不要解释、不要加引号
- 必须把「它 / 他 / 她 / 这个 / 那个」替换成历史里具体的事物名称
- 保留问题里的专有名词和数字
- 如果最新问题本身已经完整，原样输出

示例：
历史：用户：Milvus 是什么？ 助手：Milvus 是一个开源向量数据库。
最新问题：它适合什么场景？
改写：Milvus 适合什么场景？

对话历史：
{history}

最新问题：{question}
改写："""


def _needs_condense(question: str, history: list[dict]) -> bool:
    if not history:
        return False
    if len(question) <= 14:
        return True
    return any(p in question for p in _PRONOUNS)


def _condense_question(question: str, history: list[dict]) -> str:
    """失败就拼上上一轮问题兜底 —— 宁可检索得粗一点，也不能因为改写失败而答不了。"""
    recent = [t for t in history if t.get("role") in ("user", "assistant")][-4:]
    hist = "\n".join(f"{'用户' if t['role']=='user' else '助手'}：{t['content'][:200]}" for t in recent)
    last_user = next((t["content"] for t in reversed(recent) if t.get("role") == "user"), "")
    try:
        client = llm_client_aux(num_predict=120)
        if client.health().get("available"):
            pieces = []
            for piece in client.chat_stream([{
                "role": "user",
                "content": _CONDENSE_PROMPT.format(history=hist, question=question),
            }]):
                pieces.append(piece)
            text = "".join(pieces).strip().splitlines()[0].strip().strip("「」\"'")
            if 2 <= len(text) <= 200:
                # 确定性兜底：1.7B 经常「删掉标点但没替换代词」，指代还在就等于没改写。
                # 这种时候把上一轮问题拼进去，至少让检索拿到实体上下文。
                if any(p in text for p in _PRONOUNS) and last_user:
                    METRICS.inc("condense_guard")
                    text = f"{last_user} {text}"
                if text != question:
                    METRICS.inc("condense_ok")
                    return text
    except Exception as e:  # noqa: BLE001
        METRICS.inc("condense_fallback")
        logger.warning("指代消解失败，退回拼接历史：%s", e)

    return f"{last_user} {question}".strip() if last_user else question


@app.post("/api/ask")
def api_ask(payload: dict):
    question = (payload.get("question") or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="question 不能为空")
    top_k = int(payload.get("top_k") or SETTINGS["retrieval"].get("top_k", 5))
    mode = payload.get("mode") or SETTINGS["retrieval"].get("mode", "hybrid")
    session_id = (payload.get("session_id") or "").strip()
    history = payload.get("history")
    if history is None:
        history = _session_history(session_id)
    want_llm = bool(payload.get("generate", True))

    # 多轮里带代词的问题先改写成独立问句，检索的是改写后的句子，回答的仍是原问题
    retrieval_question = question
    condensed = ""
    if _needs_condense(question, history):
        retrieval_question = _condense_question(question, history)
        if retrieval_question != question:
            condensed = retrieval_question

    def gen():
        t0 = time.time()
        METRICS.inc("ask_total")
        answer_text = ""
        try:
            if WARM.embed_ready:
                yield _sse({"type": "stage", "stage": "检索知识库…"})
            else:
                yield _sse({"type": "stage",
                            "stage": "正在加载向量模型（首次启动约需 1-2 分钟，之后秒开）…"})
            result = hybrid_search(
                retrieval_question, top_k=top_k, mode=mode,
                use_rerank=payload.get("rerank"),
                use_graph=payload.get("graph"),
                use_multi_query=payload.get("multi_query"),
            )
            hits = result["hits"]
            yield _sse({"type": "hits", "hits": hits, "ms": result["ms"],
                        "mode": result["mode"], "expanded": result.get("expanded", ""),
                        "variants": result.get("variants", []), "rerank": result.get("rerank", {}),
                        "condensed": condensed,
                        "query_used": retrieval_question if condensed else ""})

            if not hits:
                METRICS.inc("ask_abstain")
                yield _sse({"type": "delta", "text": NO_HIT_ANSWER})
                answer_text = NO_HIT_ANSWER
                yield _sse({"type": "done", "ms": int((time.time() - t0) * 1000),
                            "generated": False})
                return

            if not want_llm:
                answer_text = f"仅检索模式：命中 {len(hits)} 条片段，已列在下方引用里（未调用大模型）。"
                yield _sse({"type": "delta", "text": answer_text})
                yield _sse({"type": "done", "ms": int((time.time() - t0) * 1000),
                            "generated": False})
                return

            client = llm_client()
            health = client.health()
            if not health["available"]:
                answer_text = (f"检索到 {len(hits)} 条相关片段（见下方引用），但本地模型不可用。\n\n"
                               f"{health['hint']}")
                yield _sse({"type": "delta", "text": answer_text})
                yield _sse({"type": "done", "ms": int((time.time() - t0) * 1000),
                            "generated": False})
                return

            yield _sse({"type": "stage", "stage": f"生成中（{client.model}）…"})
            messages = build_messages(question, hits, history)
            answer = []
            try:
                for piece in client.chat_stream(messages):
                    answer.append(piece)
                    yield _sse({"type": "delta", "text": piece})
            except LLMError as e:
                METRICS.error("llm", str(e))
                yield _sse({"type": "error", "message": str(e)})
                return
            # 小模型爱在结尾复制「参考资料清单」，流结束后统一切掉再让前端重绘；
            # 顺便把「【资料 2】」这类写歪的引用统一成 [2]
            full = "".join(answer)
            cleaned = strip_citation_trailer(full)
            fixed = normalize_citations(cleaned)
            if fixed != full:
                cleaned = fixed
                yield _sse({"type": "final", "text": cleaned})
            answer_text = cleaned
            total_ms = int((time.time() - t0) * 1000)
            METRICS.observe("ask.total", total_ms)
            METRICS.inc("ask_generated")
            if "没有找到" in cleaned:
                METRICS.inc("ask_model_abstain")
            logger.info("ask", extra={"mode": result["mode"], "ms": total_ms,
                                      "hits": len(hits), "session": session_id or ""})
            yield _sse({"type": "done", "ms": total_ms, "generated": True})
        except Exception as e:  # noqa: BLE001
            METRICS.error("ask", str(e))
            yield _sse({"type": "error", "message": f"{type(e).__name__}: {e}"})
        finally:
            # 无论成功失败都把这一轮记进会话，下一轮才能做指代消解
            if session_id:
                _session_append(session_id, "user", question)
                _session_append(session_id, "assistant", answer_text)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------- 导入
_DRIVES_CACHE: dict = {"ts": 0.0, "items": []}
_FS_CACHE: dict = {}          # path -> (ts, payload)
_FS_CACHE_TTL = 5.0

_DRIVE_KINDS = {2: "可移动", 3: "本地磁盘", 4: "网络盘", 5: "光驱", 6: "RAM 盘", 1: "未就绪"}


def _list_drives() -> list[dict]:
    """
    用 GetLogicalDrives 枚举盘符（一次系统调用），不要对 26 个字母逐个 os.stat ——
    遇到没插盘的光驱 / 掉线的网络盘，stat 会卡好几秒。
    """
    if time.time() - _DRIVES_CACHE["ts"] < 60 and _DRIVES_CACHE["items"]:
        return _DRIVES_CACHE["items"]
    items: list[dict] = []
    try:
        import ctypes

        k = ctypes.windll.kernel32
        mask = k.GetLogicalDrives()
        for i, letter in enumerate(string.ascii_uppercase):
            if not (mask >> i) & 1:
                continue
            root = f"{letter}:\\"
            try:
                kind = _DRIVE_KINDS.get(k.GetDriveTypeW(root), "磁盘")
            except Exception:  # noqa: BLE001
                kind = "磁盘"
            items.append({"path": root, "name": root, "kind": kind})
    except Exception:  # noqa: BLE001
        items = [{"path": f"{d}:\\", "name": f"{d}:\\", "kind": "磁盘"}
                 for d in string.ascii_uppercase if Path(f"{d}:\\").exists()]
    _DRIVES_CACHE.update(ts=time.time(), items=items)
    return items


@app.get("/api/fs")
def api_fs(path: str = Query("", description="要浏览的目录，留空则从磁盘根开始")):
    drives = _list_drives()
    if not path:
        return {"path": "", "parent": "", "dirs": [], "drives": drives, "doc_count": 0}

    key = path.rstrip("\\/") or path
    hit = _FS_CACHE.get(key)
    if hit and time.time() - hit[0] < _FS_CACHE_TTL:
        return hit[1]

    p = Path(path)
    if not p.is_dir():
        raise HTTPException(status_code=400, detail=f"目录不存在：{path}")
    dirs = []
    doc_count = 0
    try:
        for child in sorted(p.iterdir(), key=lambda x: x.name.lower()):
            if child.name.startswith((".", "$")):
                continue
            try:
                if child.is_dir():
                    dirs.append({"name": child.name, "path": str(child)})
                elif child.suffix.lower() in DOC_TYPES:
                    doc_count += 1
            except OSError:
                continue
    except PermissionError:
        raise HTTPException(status_code=403, detail="没有权限访问这个目录") from None
    except OSError as e:
        raise HTTPException(status_code=400, detail=f"读取目录失败：{e}") from e

    payload = {
        "path": str(p),
        "parent": str(p.parent) if p.parent != p else "",
        "dirs": dirs[:400],
        "drives": drives,
        "doc_count": doc_count,
    }
    _FS_CACHE[key] = (time.time(), payload)
    if len(_FS_CACHE) > 200:
        _FS_CACHE.clear()
    return payload


@app.get("/api/fs/hints")
def api_fs_hints():
    """
    「常用目录」：从导入历史里推出文档实际放在哪，直接给快捷入口。
    否则用户得自己一层层点目录找，磁盘根目录又看不到文件，很容易以为「啥都没有」。
    """
    items: list[dict] = []
    seen: set[str] = set()

    def add(p: Path, kind: str) -> None:
        try:
            if not p.is_dir():
                return
            k = str(p).lower()
            if k in seen or len(items) >= 8:
                return
            seen.add(k)
            n = sum(1 for c in p.iterdir()
                    if c.is_file() and c.suffix.lower() in DOC_TYPES)
        except OSError:
            return
        items.append({"path": str(p), "name": p.name or str(p), "docs": n, "kind": kind})

    # 1) 已经导入过的文件所在目录 —— 最可能是用户想再用的地方
    try:
        state = kb_core.get_state()
    except Exception:  # noqa: BLE001
        state = {}
    parents: list[str] = []
    for src in state:
        parent = str(Path(src).parent)
        if parent not in parents:
            parents.append(parent)
    for parent in sorted(parents)[:6]:
        add(Path(parent), "导入过")

    # 2) 内置示例文档目录
    add(Path(kb_core.DOCS_DIR), "示例文档")
    return {"items": items}


@app.post("/api/import/scan")
def api_import_scan(payload: dict):
    return scan_dir((payload.get("dir") or "").strip(),
                    recursive=bool(payload.get("recursive", True)))


MAX_AUTO_IMPORT = 300          # 超过这个数必须前端显式确认（payload.force=True）


@app.post("/api/import/start")
def api_import_start(payload: dict):
    directory = (payload.get("dir") or "").strip()
    if not directory:
        raise HTTPException(status_code=400, detail="dir 不能为空")

    # 前端扫描过就直接用它的结果，避免「只是点了下开始导入就把整个目录递归灌进库」
    wanted = payload.get("paths") or []
    if wanted:
        paths = [Path(x) for x in wanted if Path(x).is_file()]
    else:
        scan = scan_dir(directory, recursive=bool(payload.get("recursive", True)))
        paths = [Path(x["path"]) for x in scan["pending"]]

    if not paths:
        return {"started": False, "message": "没有需要导入的新文件", "pending_count": 0}
    if len(paths) > MAX_AUTO_IMPORT and not payload.get("force"):
        return {
            "started": False,
            "need_confirm": True,
            "pending_count": len(paths),
            "message": f"这次要导入 {len(paths)} 个文件，数量偏多，确认后再开始",
        }
    JOB.start(paths, directory)
    return {"started": True, "pending_count": len(paths)}


@app.post("/api/import/pause")
def api_import_pause():
    JOB.pause_job()
    return {"paused": True}


@app.post("/api/import/resume")
def api_import_resume():
    JOB.resume_job()
    return {"paused": False}


@app.post("/api/import/stop")
def api_import_stop():
    JOB.stop_job()
    return {"stopping": True}


@app.get("/api/import/state")
def api_import_state(since: int = Query(0, ge=0)):
    return JOB.snapshot(since)


# ---------------------------------------------------------------- 写入（给 Hermes 插件用）
@app.post("/api/add_text")
def api_add_text(payload: dict):
    text = (payload.get("text") or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="text 不能为空")
    source = (payload.get("source") or "manual").strip() or "manual"
    try:
        with DB_LOCK:
            n = kb_core.add_text(text, source=source)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"写入失败：{e}") from e
    KB.dirty()
    return {"chunks": n, "source": source}


# ---------------------------------------------------------------- 设置 / 维护
@app.get("/api/settings")
def api_get_settings():
    return SETTINGS


@app.put("/api/settings")
def api_put_settings(patch: dict):
    global SETTINGS
    SETTINGS = save_settings(patch)
    return SETTINGS


@app.post("/api/admin/reindex")
def api_reindex():
    KB.dirty()
    rows = get_rows(force=True)
    return {"rows": len(rows), "bm25_docs": len(KB.bm25.doc_ids)}


@app.post("/api/admin/clear")
def api_clear():
    with DB_LOCK:
        kb_core.clear_all()
    try:
        kb_core._save_state({})  # noqa: SLF001
    except Exception:  # noqa: BLE001
        pass
    KB.dirty()
    return {"cleared": True}


# ---------------------------------------------------------------- 静态页
@app.get("/")
def index_page():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ---------------------------------------------------------------------------
# 6. 启动
# ---------------------------------------------------------------------------
def main() -> None:
    load_settings()
    logcfg.setup(WEB_DIR / "logs")
    host = os.environ.get("KBWEB_HOST", SETTINGS["server"]["host"])
    port = int(os.environ.get("KBWEB_PORT", SETTINGS["server"]["port"]))
    url = f"http://{host}:{port}"
    print("=" * 62)
    print("  Milvus 知识库 Web 服务")
    print(f"  库文件   : {kb_core.DB_PATH}")
    print(f"  打开地址 : {url}")
    print("  关闭窗口即停止服务（会自动释放 Milvus 独占锁）")
    print("=" * 62)
    if os.environ.get("KBWEB_OPEN") == "1":
        import threading as _t
        import webbrowser

        _t.Timer(2.0, lambda: webbrowser.open(url)).start()
    import uvicorn

    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
