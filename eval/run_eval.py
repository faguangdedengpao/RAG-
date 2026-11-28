# -*- coding: utf-8 -*-
"""
run_eval.py — 检索/问答评测（对比实验，产出可写进简历的数字）
================================================================
用法（服务必须先跑起来）：

    python eval/run_eval.py                       # 4 种配置 × 40 题，只测检索
    python eval/run_eval.py --with-answers        # 再跑一遍生成，测引用/拒答
    python eval/run_eval.py --configs hybrid hybrid+rerank --limit 10

指标定义（都写清楚，避免「编一个好看的数字」）：

可答题（32 条）：
    Recall@k     gold 文档在 top-k 来源里出现 → 命中率（按文档，不按块）
    MRR@k        gold 文档第一次出现的名次的倒数均值（越接近 1 越好）
    KwHit@k      检索回来的块里出现答案关键词的比例（衡量「证据有没有被召回」）
    KwAll@k      全部 gold 关键词都出现才算命中（更严格）

不可答题（8 条）：
    FalseAlarm   系统仍然返回了片段的比例（越低越好；理想是把这类问题挡在生成之前）

全部：
    P50 / P95    检索耗时（毫秒）

为什么按「文档」算 Recall：语料里同主题会切很多块，按块算会被切块粒度污染；
按文档算更接近「用户能不能找到那篇资料」这个真实目标。
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8770"
EVAL_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# 配置：每种配置只是发给 /api/search 的一组开关
# ---------------------------------------------------------------------------
CONFIGS: dict[str, dict] = {
    # graph 默认关闭：见 eval/ablate_graph.py 的消融结论（图谱无召回收益）
    "vector":            {"mode": "vector", "rerank": False, "multi_query": False, "graph": False},
    "hybrid":            {"mode": "hybrid", "rerank": False, "multi_query": False, "graph": False},
    "hybrid+rerank":     {"mode": "hybrid", "rerank": True,  "multi_query": False, "graph": False},
    "hybrid+rerank+mq":  {"mode": "hybrid", "rerank": True,  "multi_query": True,  "graph": False},
}


def post(path: str, obj: dict, timeout: float = 300) -> dict:
    req = urllib.request.Request(
        BASE + path, data=json.dumps(obj, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def post_sse(path: str, obj: dict, timeout: float = 300) -> tuple[str, dict]:
    """调 /api/ask，收集流式文本和 hits 事件。"""
    req = urllib.request.Request(
        BASE + path, data=json.dumps(obj, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    text, meta = "", {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data: "):
                continue
            try:
                ev = json.loads(line[6:])
            except json.JSONDecodeError:
                continue
            if ev.get("type") == "delta":
                text += ev.get("text", "")
            elif ev.get("type") == "hits":
                meta = ev
            elif ev.get("type") == "final":
                text = ev.get("text", text)
    return text, meta


def basename(p: str) -> str:
    return str(p or "").replace("/", "\\").split("\\")[-1]


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    # 与 metrics.py 同一套最近秩法，保证报告里的 P95 和服务端看到的是同一个口径
    k = __import__("math").ceil(p / 100.0 * len(ordered)) - 1
    return ordered[min(max(k, 0), len(ordered) - 1)]


# ---------------------------------------------------------------------------
# 检索评测
# ---------------------------------------------------------------------------
def eval_retrieval(items: list[dict], configs: list[str], top_k: int) -> dict:
    results: dict[str, dict] = {}
    for name in configs:
        cfg = CONFIGS[name]
        rows, lat = [], []
        for i, it in enumerate(items, 1):
            payload = {"query": it["question"], "top_k": top_k, **cfg}
            try:
                d = post("/api/search", payload)
            except Exception as e:  # noqa: BLE001
                print(f"  [{name}] {it['id']} 请求失败：{e}")
                rows.append({"id": it["id"], "error": str(e)})
                continue
            hits = d.get("hits") or []
            lat.append(d.get("ms", 0))
            srcs = [basename(h.get("source", "")) for h in hits]
            texts = " ".join(h.get("text") or "" for h in hits)

            gold = it.get("gold_source")
            rank = next((j + 1 for j, s in enumerate(srcs) if s == gold), None) if gold else None
            kws = it.get("gold_keywords") or []
            kw_hit = sum(1 for k in kws if k and k in texts)
            rows.append({
                "id": it["id"],
                "answerable": it["answerable"],
                "type": it.get("type"),
                "gold": gold,
                "rank": rank,
                "hits": len(hits),
                "srcs": srcs[:top_k],
                "kw_hit": kw_hit,
                "kw_total": len(kws),
                "ms": d.get("ms", 0),
                "rerank_used": bool((d.get("rerank") or {}).get("used")),
                "variants": len(d.get("variants") or []),
            })
            if i % 10 == 0:
                print(f"  [{name}] {i}/{len(items)}")

        ans = [r for r in rows if r.get("answerable") and "error" not in r]
        unans = [r for r in rows if r.get("answerable") is False and "error" not in r]
        results[name] = {
            "n_answerable": len(ans),
            "n_unanswerable": len(unans),
            "recall@1": round(sum(1 for r in ans if r["rank"] == 1) / max(len(ans), 1), 4),
            "recall@3": round(sum(1 for r in ans if r["rank"] and r["rank"] <= 3) / max(len(ans), 1), 4),
            "recall@k": round(sum(1 for r in ans if r["rank"] and r["rank"] <= top_k) / max(len(ans), 1), 4),
            "mrr@k": round(sum(1.0 / r["rank"] for r in ans if r["rank"]) / max(len(ans), 1), 4),
            "kw_hit@k": round(sum(r["kw_hit"] > 0 for r in ans) / max(len(ans), 1), 4),
            "kw_all@k": round(sum(r["kw_total"] and r["kw_hit"] == r["kw_total"] for r in ans) / max(len(ans), 1), 4),
            "false_alarm": (round(sum(1 for r in unans if r["hits"] > 0) / max(len(unans), 1), 4)
                            if unans else None),
            "p50_ms": round(percentile(lat, 50), 1),
            "p95_ms": round(percentile(lat, 95), 1),
            "rows": rows,
        }
    return results


# ---------------------------------------------------------------------------
# 生成评测（引用准确性 / 拒答 / 答案关键词覆盖）
# ---------------------------------------------------------------------------
CITE = __import__("re").compile(r"\[(\d{1,2})\]")


def eval_answers(items: list[dict], config: str, top_k: int, limit: int | None) -> dict:
    cfg = CONFIGS[config]
    rows = []
    subset = items[: limit] if limit else items
    for i, it in enumerate(subset, 1):
        payload = {"question": it["question"], "top_k": top_k, **cfg}
        t0 = time.time()
        try:
            text, meta = post_sse("/api/ask", payload)
        except Exception as e:  # noqa: BLE001
            rows.append({"id": it["id"], "error": str(e)})
            continue
        hits = meta.get("hits") or []
        n_hits = len(hits)
        cited = [int(m) for m in CITE.findall(text)]
        valid_cites = [c for c in cited if 1 <= c <= n_hits]
        kws = it.get("gold_keywords") or []
        kw_in_answer = sum(1 for k in kws if k and k in text)
        abstained = ("没有找到" in text) or ("没有相关" in text)
        cites_n = len(cited)
        rows.append({
            "id": it["id"],
            "answerable": it["answerable"],
            "type": it.get("type"),
            "n_hits": n_hits,
            "cites": cites_n,
            "has_cite": cites_n > 0,
            "cite_valid": cites_n > 0 and len(valid_cites) == cites_n,
            "cite_all_in_range": len(valid_cites) == cites_n,
            "kw_in_answer": kw_in_answer,
            "kw_total": len(kws),
            "abstained": abstained,
            "ms": int((time.time() - t0) * 1000),
            "answer_head": text[:160].replace("\n", " "),
        })
        if i % 5 == 0:
            print(f"  answers {i}/{len(subset)}")

    ans = [r for r in rows if r.get("answerable") and "error" not in r]
    unans = [r for r in rows if r.get("answerable") is False and "error" not in r]
    cited_ans = [r for r in ans if r["has_cite"]]
    return {
        "config": config,
        "n": len(rows),
        # 引用覆盖率：答案里到底有没有标引用（模型经常不标）
        "cite_coverage": round(len(cited_ans) / max(len(ans), 1), 4),
        # 引用编号合法率：标了的引用是不是都在 1..n_hits 范围内（越界=张冠李戴）
        "cite_index_valid": round(sum(r["cite_all_in_range"] for r in cited_ans) / max(len(cited_ans), 1), 4),
        "kw_answer_rate": round(sum(r["kw_total"] and r["kw_in_answer"] == r["kw_total"] for r in ans) / max(len(ans), 1), 4),
        "kw_answer_any": round(sum(r["kw_in_answer"] > 0 for r in ans) / max(len(ans), 1), 4),
        "abstain_rate_answerable": round(sum(r["abstained"] for r in ans) / max(len(ans), 1), 4),
        "abstain_rate_unanswerable": round(sum(r["abstained"] for r in unans) / max(len(unans), 1), 4),
        "p50_ms": round(percentile([r["ms"] for r in rows if "ms" in r], 50), 0),
        "p95_ms": round(percentile([r["ms"] for r in rows if "ms" in r], 95), 0),
        "rows": rows,
    }


def markdown(retr: dict, answers: dict | None, n_items: int = 40, top_k: int = 5) -> str:
    cfg_name = {"vector": "纯向量", "hybrid": "混合检索(向量+BM25)",
                "hybrid+rerank": "混合+特征重排", "hybrid+rerank+mq": "混合+重排+多查询改写"}
    lines = ["# RAG 检索评测报告", "", f"生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}", "",
             f"评测集：{n_items} 题，语料 30 篇中文技术文档，top_k={top_k}", ""]
    if retr:
        lines += ["| 配置 | Recall@1 | Recall@3 | Recall@5 | MRR@5 | 证据命中@5 | 严格证据@5 | 不可答误报 | P50 | P95 |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for name, r in retr.items():
            fa = "—" if r["false_alarm"] is None else f"{r['false_alarm']:.1%}"
            lines.append(
                f"| {cfg_name.get(name, name)} | {r['recall@1']:.1%} | {r['recall@3']:.1%} | {r['recall@k']:.1%} | "
                f"{r['mrr@k']:.3f} | {r['kw_hit@k']:.1%} | {r['kw_all@k']:.1%} | {fa} | "
                f"{r['p50_ms']:.0f}ms | {r['p95_ms']:.0f}ms |"
            )
    if answers:
        a = answers
        lines += ["", "## 生成质量（端到端）", "",
                  "| 指标 | 数值 |", "| --- | --- |",
                  f"| 引用覆盖率（答案里标了引用） | {a['cite_coverage']:.1%} |",
                  f"| 引用编号合法率（不越界） | {a['cite_index_valid']:.1%} |",
                  f"| 答案关键词全覆盖 | {a['kw_answer_rate']:.1%} |",
                  f"| 答案关键词至少命中一个 | {a['kw_answer_any']:.1%} |",
                  f"| 可答题被拒答（越低越好） | {a['abstain_rate_answerable']:.1%} |",
                  f"| 不可答题正确拒答（越高越好） | {a['abstain_rate_unanswerable']:.1%} |",
                  f"| 端到端 P50 / P95 | {a['p50_ms']:.0f}ms / {a['p95_ms']:.0f}ms |"]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default=str(EVAL_DIR / "qa_set.json"))
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--with-answers", action="store_true")
    ap.add_argument("--answers-only", action="store_true", help="跳过检索消融，只复测生成质量")
    ap.add_argument("--answers-config", default="hybrid+rerank")
    ap.add_argument("--out", default=str(EVAL_DIR / "report.json"))
    args = ap.parse_args()

    data = json.loads(Path(args.set).read_text(encoding="utf-8"))
    items = data["items"]
    if args.limit:
        items = items[: args.limit]
    print(f"eval set: {len(items)} items")

    try:
        st = json.load(urllib.request.urlopen(BASE + "/api/status", timeout=10))
        print(f"service ok: total={st['kb'].get('total')} sources={st['kb'].get('sources')}")
    except Exception as e:  # noqa: BLE001
        print(f"服务不可用：{e}")
        sys.exit(2)

    retr = {} if args.answers_only else eval_retrieval(items, args.configs, args.top_k)
    answers = None
    if args.with_answers or args.answers_only:
        print(f"generating answers with {args.answers_config} …")
        answers = eval_answers(items, args.answers_config, args.top_k, args.limit)

    payload = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "items": len(items),
               "top_k": args.top_k, "retrieval": retr, "answers": answers}
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    report_md = markdown(retr, answers, len(items), args.top_k)
    (EVAL_DIR / "REPORT.md").write_text(report_md, encoding="utf-8")
    print(report_md.encode("utf-8", "ignore").decode("utf-8", "ignore"))


if __name__ == "__main__":
    main()
