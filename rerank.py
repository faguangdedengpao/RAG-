# -*- coding: utf-8 -*-
"""
rerank.py — 离线重排层（不引入任何新的模型权重）
=========================================================
背景：RAG 的召回阶段（向量 + BM25 + RRF）只保证「相关片段在前 N 条里」，
不保证「最该读的那条在第 1 位」。重排就是拿候选集再做一次精排。

为什么不用 cross-encoder（bge-reranker-base 之类）：
    这台机器完全离线（HF / hf-mirror / modelscope 全部不可达），没有权重可下载；
    而且 GTX 1650 只有 4GB 显存，已常驻 qwen3:1.7b + bge-small，再塞一个 278M 的
    重排模型会把显存打爆并掉到 CPU 上，反而更慢。所以这里实现两种「零权重」重排：

1. feature_rerank —— 多特征线性融合（默认，毫秒级）
     语义相似度 sim（向量分）
     关键词强度 lex（BM25 分，候选集内归一化）
     查询覆盖度 cover（按 IDF 加权的 query 词在块里的覆盖率）
     结构位置 pos（块首小标题 / 文件名命中查询词的加分）
   每个特征都归一化到 0~1 后加权，权重可配置、可解释、可以针对业务调整。

2. llm_rerank —— 让本地 qwen3 对候选逐条打 0~10 分（可选，慢）
   质量更贴「读懂了没有」，但 1.7B 在 GTX 1650 上每条要 0.3~1s，
   只作为 feature 重排之后的第二道精排开关，默认关闭。

两种都保持纯函数式：输入输出都是 list[dict]，不碰网络和数据库，方便单测。
"""

from __future__ import annotations

import math
import re
from collections import Counter

from rag import tokenize

# 默认权重。语义为主，覆盖度次之，关键词和结构位置做微调。
# 这三个数不是拍脑袋拍的：评测脚本能对不同权重做对比，见 eval/run_eval.py --sweep
DEFAULT_WEIGHTS: dict[str, float] = {
    "sem": 0.45,
    "lex": 0.20,
    "cover": 0.25,
    "pos": 0.10,
}

_HEADING = re.compile(r"^#{1,6}\s*\S")
_NUM = re.compile(r"\d+(?:\.\d+)?")


def _minmax(values: list[float]) -> list[float]:
    """候选集内 min-max 归一化。全部相等时统一给 0.5，避免除零后全变成 0。"""
    if not values:
        return []
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        return [0.5] * len(values)
    return [(v - lo) / (hi - lo) for v in values]


def _idf_weights(query_tokens: list[str], doc_tokens: list[list[str]]) -> dict[str, float]:
    """
    给查询词按 IDF 加权：查询里越「稀有」的词，命中它越能说明这块该排前面。

    专有名词（Milvus、RRF）和数字（512、8770）在 30 篇语料里 df 很低 → 权重高；
    「一个」「可以」这种到处都有的词 → 权重接近 0，不会把分数稀释掉。
    """
    n = len(doc_tokens)
    df: Counter = Counter()
    for toks in doc_tokens:
        df.update(set(toks))
    weights: dict[str, float] = {}
    for t in set(query_tokens):
        d = df.get(t, 0)
        # BM25 的 idf 形式，加 0.5 平滑；没出现过的词给最大权重（它更可能是关键信息）
        weights[t] = math.log(1 + (n - d + 0.5) / (d + 0.5)) if n and d else math.log(1 + n + 0.5)
    return weights


def coverage_score(query: str, text: str, idf: dict[str, float]) -> float:
    """按 IDF 加权的查询覆盖率：查询里多少「信息量」被这块文本覆盖了。"""
    q_tokens = set(tokenize(query))
    if not q_tokens:
        return 0.0
    d_tokens = set(tokenize(text))
    total = sum(idf.get(t, 1.0) for t in q_tokens) or 1.0
    hit = sum(idf.get(t, 1.0) for t in q_tokens if t in d_tokens)
    return hit / total


def position_score(query: str, hit: dict) -> float:
    """
    结构位置加分：块首是小标题、或文件名本身就是这个词 → 这块大概率是「主题段」。

    实测痛点：问「Milvus 是什么」时，正文里顺带提到 Milvus 的段落和
    《03-milvus-向量库.md》开头的定义段，向量相似度只差 0.02，
    但后者才是应该被引用的那条。
    """
    text = (hit.get("text") or "").lstrip()
    name = (hit.get("source_name") or "") + " " + (hit.get("source") or "").split("\\")[-1]
    q_tokens = set(tokenize(query))
    if not q_tokens:
        return 0.0

    score = 0.0
    first_line = text.split("\n", 1)[0] if text else ""
    if _HEADING.match(first_line) and q_tokens & set(tokenize(first_line)):
        score += 0.6
    if q_tokens & set(tokenize(name)):
        score += 0.4
    return min(score, 1.0)


def feature_rerank(
    hits: list[dict],
    query: str,
    weights: dict[str, float] | None = None,
    top_n: int | None = None,
) -> list[dict]:
    """
    多特征融合重排，返回**新的**列表（不原地改），每项补上：
        rerank      0~1 的综合分
        rerank_parts 各特征原始值，便于前端/评测解释「为什么它排第一」
        rank_before 重排前的名次（1 起）
    """
    if not hits:
        return []
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    total_w = sum(max(float(w.get(k, 0.0)), 0.0) for k in DEFAULT_WEIGHTS) or 1.0

    docs_tokens = [tokenize(h.get("text") or "") for h in hits]
    q_tokens = tokenize(query)
    idf = _idf_weights(q_tokens, docs_tokens)

    sims = [float(h.get("sim") or 0.0) for h in hits]
    lexs = [float(h.get("lex") or 0.0) for h in hits]
    # lex 只在候选之间比较，用 log 压一下长尾（BM25 分差常常是几十倍）
    lex_logs = [math.log1p(max(v, 0.0)) for v in lexs]

    # sim 本身就是余弦相似度（0~1 绝对量纲），直接截断用，不能做 min-max：
    # 0.72 和 0.70 差得很小，min-max 会放大成 1.0 和 0.0，一个 0.02 的抖动
    # 就能压过「结构位置」和「覆盖度」两个特征 —— 实测会让重排结果随机化。
    sim_n = [min(max(v, 0.0), 1.0) for v in sims]
    lex_n = _minmax(lex_logs)

    out: list[dict] = []
    for i, h in enumerate(hits):
        cover = coverage_score(query, h.get("text") or "", idf)
        pos = position_score(query, h)
        parts = {"sem": sim_n[i], "lex": lex_n[i], "cover": cover, "pos": pos}
        score = sum(float(w.get(k, 0.0)) * parts[k] for k in DEFAULT_WEIGHTS) / total_w
        item = dict(h)
        item["rerank"] = round(score, 4)
        item["rerank_parts"] = {k: round(v, 3) for k, v in parts.items()}
        item["rank_before"] = i + 1
        out.append(item)

    # 同分时保留原召回顺序（stable sort），保证可复现
    out.sort(key=lambda x: x.get("rerank") or 0.0, reverse=True)
    for rank, h in enumerate(out, 1):
        h["rank_after"] = rank
    return out[:top_n] if top_n else out


# ---------------------------------------------------------------------------
# LLM 重排（可选）：让 qwen3 逐条打相关性分
# ---------------------------------------------------------------------------
RERANK_PROMPT = """你是检索结果相关性打分器。给你一个问题和若干资料片段，判断每段资料对回答该问题的价值。

只输出 JSON 数组，不要解释、不要 markdown。格式：
[{"i": 1, "s": 8}, {"i": 2, "s": 2}]

评分标准（0-10 整数）：
10 = 直接给出答案
7-9 = 包含关键事实，需少量推断
4-6 = 主题相关但没有直接答案
1-3 = 只是提到了同一个词
0 = 完全无关

问题：__QUESTION__

资料：
__BLOCKS__"""


def build_rerank_prompt(question: str, hits: list[dict], max_chars: int = 160) -> str:
    blocks = []
    for i, h in enumerate(hits, 1):
        text = re.sub(r"\s+", " ", (h.get("text") or ""))[:max_chars]
        blocks.append(f"[{i}] {text}")
    # 不能对带 JSON 花括号的模板用 str.format：{"i": 1} 会被当成占位符报 KeyError
    return RERANK_PROMPT.replace("__QUESTION__", question).replace("__BLOCKS__", "\n".join(blocks))


def parse_rerank_scores(text: str, n: int) -> list[float] | None:
    """
    从模型输出里抠出 [{i, s}]。1.7B 不完全听话，所以做宽容解析：
    找最外层 JSON 数组；失败则退化为正则逐个捞 {"i":..,"s":..}。
    返回与候选等长的分数列表（缺失的位置给 -1），完全解析失败返回 None。
    """
    if not text:
        return None
    scores = [-1.0] * n
    got = False
    start, end = text.find("["), text.rfind("]")
    if start >= 0 and end > start:
        try:
            import json

            arr = json.loads(text[start : end + 1])
            for item in arr:
                if not isinstance(item, dict):
                    continue
                idx, sc = item.get("i"), item.get("s")
                if isinstance(idx, int) and 1 <= idx <= n and isinstance(sc, (int, float)):
                    scores[idx - 1] = float(sc)
                    got = True
        except Exception:  # noqa: BLE001
            pass
    if not got:
        for m in re.finditer(r'\{[^{}]*?"i"\s*:\s*(\d+)[^{}]*?"s"\s*:\s*(-?\d+(?:\.\d+)?)[^{}]*?\}', text):
            idx, sc = int(m.group(1)), float(m.group(2))
            if 1 <= idx <= n:
                scores[idx - 1] = sc
                got = True
    return scores if got else None


def llm_rerank(
    client,
    question: str,
    hits: list[dict],
    top_k: int,
    min_score: float = 0.0,
) -> tuple[list[dict], dict]:
    """
    用本地大模型给候选打相关性分，按分数重排。失败时原样返回（不阻塞主流程）。

    只为前 top_k*2 条候选打分 —— 1.7B 在 4GB 卡上每条 0.3~1s，全量打分太慢。
    """
    cand = hits[: max(top_k * 2, 10)]
    if not cand:
        return hits, {"used": False, "reason": "no_candidates"}
    prompt = build_rerank_prompt(question, cand)
    try:
        pieces = []
        for piece in client.chat_stream([{"role": "user", "content": prompt}]):
            pieces.append(piece)
        text = "".join(pieces)
    except Exception as e:  # noqa: BLE001
        return hits, {"used": False, "reason": f"llm_error:{type(e).__name__}"}

    scores = parse_rerank_scores(text, len(cand))
    if not scores:
        return hits, {"used": False, "reason": "parse_failed"}

    scored = []
    for h, s in zip(cand, scores):
        item = dict(h)
        item["llm_rerank"] = s
        scored.append(item)
    # 没打上分的（-1）按特征重排分兜底，排在有效分之后
    fallback = {id(h): (h.get("rerank") or 0.0) for h in hits}
    scored.sort(key=lambda x: (x["llm_rerank"], fallback.get(id(x), 0.0)), reverse=True)
    scored = [h for h in scored if h["llm_rerank"] >= min_score]
    rest = [h for h in hits if h["id"] not in {s["id"] for s in scored}]
    for rank, h in enumerate(scored + rest, 1):
        h["rank_after"] = rank
    return (scored + rest)[:top_k], {"used": True, "scored": len(cand)}
