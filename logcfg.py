# -*- coding: utf-8 -*-
"""
logcfg.py — 结构化日志（JSON Lines）+ 控制台可读日志
=====================================================
排查 RAG 问题最怕「只知道慢了，不知道慢在哪」。所以每条请求日志都带：
  mode / hits / rerank / variants / ms / error
写一份 logs/app.jsonl（机器读），控制台留一份人读的简短行。

不引第三方库（这台机器离线，装不了 structlog/loguru）。
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": round(record.created, 3),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        for key in ("mode", "ms", "hits", "rerank", "variants", "path", "status", "question_len", "session"):
            val = getattr(record, key, None)
            if val is not None:
                payload[key] = val
        return json.dumps(payload, ensure_ascii=False)


class ConsoleFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        extra = ""
        for key in ("mode", "ms", "hits", "status"):
            val = getattr(record, key, None)
            if val is not None:
                extra += f" {key}={val}"
        return f"{time.strftime('%H:%M:%S', time.localtime(record.created))} {record.levelname:<5} {record.getMessage()}{extra}"


def setup(log_dir: Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """初始化 root logger：控制台 + logs/app.jsonl。重复调用不会重复加 handler。"""
    root = logging.getLogger()
    if getattr(root, "_kb_configured", False):
        return logging.getLogger("kb")

    root.setLevel(level)

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(ConsoleFormatter())
    root.addHandler(console)

    if log_dir is not None:
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(log_dir / "app.jsonl", encoding="utf-8")
            fh.setFormatter(JsonFormatter())
            root.addHandler(fh)
        except Exception:  # noqa: BLE001
            root.warning("日志文件不可写，仅输出到控制台")

    # 第三方库的 INFO 太多，压到 WARNING
    for noisy in ("uvicorn.access", "httpx", "urllib3", "sentence_transformers", "transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    root._kb_configured = True  # type: ignore[attr-defined]
    return logging.getLogger("kb")
