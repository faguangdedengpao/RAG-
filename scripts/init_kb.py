# -*- coding: utf-8 -*-
"""
init_kb.py — 从 corpus/ 建库（克隆仓库后的第一次运行）
======================================================
把 corpus/*.md 分块、向量化、写进 Milvus Lite（kb-data/kb.db），并建好关键词索引与知识图谱。

为什么单独一个脚本：仓库不放 kb.db（二进制、几十 MB、还会锁文件），
所以「克隆 → 建库 → 启动」应该是三步而不是直接 python server.py 报错。

用法：
    python scripts/init_kb.py                  # 建到默认 kb-data/
    python scripts/init_kb.py --reset          # 清空后重建
    python scripts/init_kb.py --corpus corpus --kb-dir kb-data
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(ROOT / "corpus"), help="语料目录（递归收集 .md/.txt）")
    ap.add_argument("--kb-dir", default=str(ROOT / "kb-data"), help="知识库目录")
    ap.add_argument("--reset", action="store_true", help="先清空已有索引再建")
    args = ap.parse_args()

    import os

    os.environ["KB_DIR"] = args.kb_dir
    # Milvus Lite 用 ANSI 路径打开 faiss 的 .idx，中文路径会直接失败 —— 提前说清楚
    if args.kb_dir != args.kb_dir.encode("ascii", "ignore").decode():
        print("警告：知识库路径含非 ASCII 字符，Milvus Lite 的 faiss 索引可能打不开。")
        print("      换一个纯英文路径重试，例如：python scripts/init_kb.py --kb-dir C:\\kb-data")
    import kb_core  # noqa: E402  （必须在设置 KB_DIR 之后导入）

    corpus = Path(args.corpus)
    if not corpus.exists():
        print(f"语料目录不存在：{corpus}")
        sys.exit(2)

    # corpus/ 里的 README.md 是给人看的说明，不要当语料建进库
    files = sorted(
        p for p in corpus.rglob("*")
        if p.suffix.lower() in (".md", ".txt") and p.name.lower() not in ("readme.md", "readme.txt")
    )
    if not files:
        print(f"{corpus} 下没有 .md/.txt 文件")
        sys.exit(2)

    print(f"知识库目录：{kb_core.DB_PATH}")
    print(f"语料：{len(files)} 个文件")

    client = kb_core.get_client()
    if args.reset:
        kb_core.clear_all()
        print("已清空旧索引（--reset）")

    t0 = time.time()
    total_chunks = 0
    failed = 0
    for i, f in enumerate(files, 1):
        res = kb_core.add_document_file(f)
        if res.get("error"):
            failed += 1
            print(f"  [{i}/{len(files)}] {f.name} 失败：{res['error']}")
            continue
        n = res.get("chunks", 0)
        total_chunks += n
        flag = "（未变化，跳过）" if res.get("skipped") else ""
        print(f"  [{i}/{len(files)}] {f.name} → {n} 块{flag}")
    print(f"建库完成：{total_chunks} 块，失败 {failed} 个，用时 {time.time() - t0:.1f}s")
    print(f"库里现有 {kb_core.count()} 块。下一步：python server.py")


if __name__ == "__main__":
    main()
