# -*- coding: utf-8 -*-
"""
metrics.py — 进程内轻量指标（不依赖 prometheus_client，纯标准库）
=================================================================
一个 RAG 系统「有没有变好」不能只看日志，得有分布：
  延迟 P50/P95、各阶段耗时、检索命中数、拒答次数、LLM 失败次数、缓存命中率。

实现：固定窗口（默认 500 个样本）的环形 deque，O(1) 写入，
快照时排序算分位。数据只存在进程内，重启归零 —— 对这个「单机演示版」够用，
真要长期存储就该接 Prometheus + Grafana，这里不假装是那套东西。
"""

from __future__ import annotations

import math
import threading
import time
from collections import Counter, defaultdict, deque


class Metrics:
    def __init__(self, window: int = 500) -> None:
        self._lock = threading.Lock()
        self._window = window
        self._started = time.time()
        self._counts: Counter = Counter()
        self._lat: dict[str, deque] = defaultdict(lambda: deque(maxlen=window))
        self._last_errors: deque = deque(maxlen=20)

    # ------------------------------------------------------------------ 写
    def inc(self, key: str, n: int = 1) -> None:
        with self._lock:
            self._counts[key] += n

    def observe(self, name: str, ms: float) -> None:
        with self._lock:
            self._lat[name].append(float(ms))

    def error(self, where: str, message: str) -> None:
        with self._lock:
            self._counts["errors_total"] += 1
            self._last_errors.append({
                "ts": round(time.time(), 1),
                "where": where,
                "message": str(message)[:300],
            })

    # ------------------------------------------------------------------ 读
    @staticmethod
    def _percentile(values: list[float], p: float) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        # 最近秩法（nearest-rank）：idx = ceil(p/100 * n) - 1。
        # 不用线性插值 —— 样本少时插值会算出「现实中不存在」的延迟，
        # 而简历/报告里引用 P95 时，取真实样本里的数更站得住。
        k = math.ceil(p / 100.0 * len(ordered)) - 1
        return ordered[min(max(k, 0), len(ordered) - 1)]

    def snapshot(self) -> dict:
        with self._lock:
            lat = {}
            for name, q in self._lat.items():
                vals = list(q)
                if not vals:
                    continue
                lat[name] = {
                    "n": len(vals),
                    "avg": round(sum(vals) / len(vals), 1),
                    "p50": round(self._percentile(vals, 50), 1),
                    "p95": round(self._percentile(vals, 95), 1),
                    "max": round(max(vals), 1),
                }
            return {
                "uptime_s": round(time.time() - self._started, 1),
                "window": self._window,
                "counts": dict(self._counts),
                "latency_ms": lat,
                "last_errors": list(self._last_errors),
            }

    def prometheus(self) -> str:
        """暴露成 Prometheus 文本格式，方便以后接监控（现在没有也用得上）。"""
        snap = self.snapshot()
        lines = [
            "# HELP kb_uptime_seconds 服务运行时长",
            "# TYPE kb_uptime_seconds gauge",
            f'kb_uptime_seconds {snap["uptime_s"]}',
        ]
        for k, v in sorted(snap["counts"].items()):
            name = "kb_" + k.replace(".", "_")
            lines += [f"# TYPE {name} counter", f"{name} {v}"]
        for stage, d in sorted(snap["latency_ms"].items()):
            base = "kb_latency_ms_" + stage.replace(".", "_")
            lines += [
                f"# TYPE {base} gauge",
                f'{base}{{quantile="0.5"}} {d["p50"]}',
                f'{base}{{quantile="0.95"}} {d["p95"]}',
                f'{base}_count {d["n"]}',
            ]
        return "\n".join(lines) + "\n"


METRICS = Metrics()
