# -*- coding: utf-8 -*-
"""
smoke_test.py — 端到端冒烟测试（对着一个正在运行的服务跑）
==========================================================
用法：
    python smoke_test.py                # 默认 http://127.0.0.1:8770
    python smoke_test.py 8771           # 指定端口（测试用）
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:" + (sys.argv[1] if len(sys.argv) > 1 else "8770")
FAILS: list[str] = []
CHECKS = 0


def call(path: str, method: str = "GET", body=None, timeout: float = 600):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        BASE + path, data=data, method=method,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", "ignore")
        return json.loads(raw) if raw.strip().startswith(("{", "[")) else raw


def check(name: str, cond: bool, detail: str = "") -> None:
    global CHECKS
    CHECKS += 1
    mark = "OK  " if cond else "FAIL"
    print(f"[{mark}] {name}" + (f"  —— {detail}" if detail else ""))
    if not cond:
        FAILS.append(name)


def main() -> int:
    print("=" * 66)
    print("目标服务：" + BASE)
    print("=" * 66)

    st = call("/api/status")
    kb = st.get("kb", {})
    check("服务可达 & 知识库已连接", kb.get("connected") is True, kb.get("error", ""))
    check("库里有数据", (kb.get("total") or 0) > 0, f"{kb.get('total')} 块 / {kb.get('sources')} 来源")
    check("关键词索引已建立", bool(kb.get("bm25_ready")), f"{kb.get('bm25_docs')} 块")
    llm = st.get("llm", {})
    check("本地模型可用", bool(llm.get("available")),
          f"{llm.get('model')} · {llm.get('hint') or '就绪'}")

    srcs = call("/api/sources")
    check("来源列表", (srcs.get("total") or 0) > 0, f"{srcs.get('total')} 个来源")

    chunks = call("/api/chunks?limit=3")
    check("分块分页", len(chunks.get("items", [])) == 3, f"total={chunks.get('total')}")

    # 中文专有名词：混合检索应能靠关键词这一路命中
    q1 = "张三"
    r1 = call("/api/search", "POST", {"query": q1, "top_k": 3})
    hit1 = r1.get("hits", [])
    check(f"检索「{q1}」有结果", len(hit1) > 0, f"{len(hit1)} 条 / {r1.get('ms')}ms")
    if hit1:
        check("关键词一路有命中", any(h.get("lex_rank") for h in hit1),
              f"来源={hit1[0].get('source_name')}")
        print("       top1 预览：" + (hit1[0].get("text") or "")[:60].replace("\n", " "))

    r2 = call("/api/search", "POST", {"query": "RAG 的检索流程是什么", "top_k": 3})
    check("语义检索有结果", len(r2.get("hits", [])) > 0, f"{len(r2.get('hits', []))} 条")

    # 流式问答
    print("\n--- 流式问答（首次调用需加载向量模型，可能要十几秒）---")
    t0 = time.time()
    req = urllib.request.Request(
        BASE + "/api/ask",
        data=json.dumps({"question": "RAG 的基本流程是什么？", "top_k": 3,
                         "generate": True, "history": []}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    events, answer, hits = [], "", []
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            ev = json.loads(line[5:].strip())
            events.append(ev.get("type"))
            if ev.get("type") == "delta":
                answer += ev.get("text") or ""
            elif ev.get("type") == "hits":
                hits = ev.get("hits") or []
    cost = time.time() - t0
    check("SSE 返回了 hits 事件", "hits" in events)
    check("SSE 返回了 delta 事件", "delta" in events)
    check("回答非空", len(answer.strip()) > 10, f"{len(answer)} 字 / {cost:.1f}s")
    check("回答带引用编号", "[" in answer, answer.strip().splitlines()[0][:70] if answer else "")
    print("\n生成内容预览：")
    print("  " + answer.strip().replace("\n", "\n  ")[:600])

    fs = call("/api/fs?path=" + urllib.request.quote("C:\\"))
    check("目录浏览接口", isinstance(fs.get("dirs"), list), f"{len(fs.get('dirs') or [])} 个子目录")

    sc = call("/api/import/scan", "POST", {"dir": str(_scan_dir())})
    check("扫描接口", sc.get("done_count", 0) >= 0,
          f"待处理 {sc.get('pending_count')} / 已处理 {sc.get('done_count')}")

    print("\n" + "=" * 66)
    if FAILS:
        print(f"失败 {len(FAILS)}/{CHECKS} 项：" + "、".join(FAILS))
        return 1
    print(f"全部通过（{CHECKS} 项）")
    return 0


def _scan_dir():
    """挑一个一定存在的目录来测扫描：优先 docs/，否则用库文件所在目录。"""
    from pathlib import Path

    st = call("/api/status")
    docs = Path(st["kb"]["docs_dir"])
    if docs.is_dir():
        return docs
    return Path(st["kb"]["db_path"]).parent


if __name__ == "__main__":
    sys.exit(main())
