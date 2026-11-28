# -*- coding: utf-8 -*-
"""
ablate_graph.py — 知识图谱召回（第三路）到底有没有用？
=======================================================
背景：检索管线里除了「向量」「BM25」还有一路「知识图谱召回」，但它从来
没被单独消融过 —— 评测里 graph 一直默认开着，等于「免费搭了个功能却不知好坏」。

这个脚本只做一件事：在其它条件完全相同的情况下，开/关 graph 各跑一遍 40 题，
输出对比。图谱写进简历之前，先让它自己证明有用。

用法（服务需在跑）：
    python eval/ablate_graph.py
输出：eval/GRAPH_ABLATION.md + eval/graph_ablation.json
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))

import run_eval as R  # noqa: E402

# 两组对照：纯混合检索 vs 混合+重排，各自开/关图谱
CONFIGS = {
    "hybrid":              {"mode": "hybrid", "rerank": False, "multi_query": False, "graph": True},
    "hybrid-nograph":      {"mode": "hybrid", "rerank": False, "multi_query": False, "graph": False},
    "hybrid+rerank":       {"mode": "hybrid", "rerank": True,  "multi_query": False, "graph": True},
    "hybrid+rerank-nograph": {"mode": "hybrid", "rerank": True, "multi_query": False, "graph": False},
}

LABEL = {
    "hybrid": "混合检索 + 图谱",
    "hybrid-nograph": "混合检索（无图谱）",
    "hybrid+rerank": "混合+重排 + 图谱",
    "hybrid+rerank-nograph": "混合+重排（无图谱）",
}

# eval_retrieval 查的是 run_eval.CONFIGS，这里把本脚本的对照配置注入进去
R.CONFIGS.update(CONFIGS)


def graph_usage(items: list[dict], top_k: int = 5) -> dict:
    """统计图谱召回实际贡献了多少块（判空话：开了图谱到底有没有往结果里加东西）"""
    used_hits, fired = 0, 0
    for it in items:
        d = R.post("/api/search", {"query": it["question"], "top_k": top_k,
                                   "mode": "hybrid", "rerank": True,
                                   "multi_query": False, "graph": True})
        g = d.get("graph") or []
        if g:
            fired += 1
        used_hits += sum(1 for h in d.get("hits") or [] if h.get("graph_rank"))
    return {"queries": len(items), "fired_queries": fired,
            "graph_hits_in_topk": used_hits}


def main() -> None:
    data = json.loads((EVAL_DIR / "qa_set.json").read_text(encoding="utf-8"))
    items = data["items"]
    try:
        st = json.load(urllib.request.urlopen(R.BASE + "/api/status", timeout=10))
        print(f"service ok: total={st['kb'].get('total')}")
    except Exception as e:  # noqa: BLE001
        print(f"服务不可用：{e}")
        sys.exit(2)

    print("running 4 configs …")
    retr = R.eval_retrieval(items, list(CONFIGS), top_k=5)
    usage = graph_usage(items)
    print(f"图谱触发 {usage['fired_queries']}/{usage['queries']} 题，"
          f"实际进入 top5 的图谱块共 {usage['graph_hits_in_topk']} 个")

    lines = ["# 图谱召回消融实验", "",
             f"生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}", "",
             f"评测集：{len(items)} 题，top_k=5，唯一变量是 `graph` 开关", "",
             "| 配置 | Recall@1 | Recall@3 | Recall@5 | MRR@5 | 证据命中@5 | P50 | P95 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, r in retr.items():
        lines.append(
            f"| {LABEL[name]} | {r['recall@1']:.1%} | {r['recall@3']:.1%} | {r['recall@k']:.1%} | "
            f"{r['mrr@k']:.3f} | {r['kw_hit@k']:.1%} | {r['p50_ms']:.0f}ms | {r['p95_ms']:.0f}ms |")

    def delta(a: str, b: str, key: str) -> float:
        return retr[b][key] - retr[a][key]

    lines += ["", "## 结论", "",
              f"- 图谱触发率：{usage['fired_queries']}/{usage['queries']} 题；"
              f"进入 top5 的图谱块共 {usage['graph_hits_in_topk']} 个",
              f"- 关掉图谱后 Recall@1 变化："
              f"{delta('hybrid', 'hybrid-nograph', 'recall@1'):+.1%}（混合检索组）／"
              f"{delta('hybrid+rerank', 'hybrid+rerank-nograph', 'recall@1'):+.1%}（重排组）",
              f"- 关掉图谱后 MRR 变化："
              f"{delta('hybrid', 'hybrid-nograph', 'mrr@k'):+.3f}／"
              f"{delta('hybrid+rerank', 'hybrid+rerank-nograph', 'mrr@k'):+.3f}",
              ""]
    (EVAL_DIR / "GRAPH_ABLATION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (EVAL_DIR / "graph_ablation.json").write_text(
        json.dumps({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "usage": usage,
                    "retrieval": {k: {kk: vv for kk, vv in v.items() if kk != "rows"}
                                  for k, v in retr.items()}},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
