# -*- coding: utf-8 -*-
"""指标模块测试（分位数计算、快照结构、Prometheus 文本格式）。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from metrics import Metrics  # noqa: E402


class TestMetrics(unittest.TestCase):
    def setUp(self):
        self.m = Metrics(window=10)

    def test_counts(self):
        self.m.inc("ask_total")
        self.m.inc("ask_total", 2)
        self.assertEqual(self.m.snapshot()["counts"]["ask_total"], 3)

    def test_percentiles_known_values(self):
        for v in range(1, 11):        # 1..10
            self.m.observe("search", v)
        snap = self.m.snapshot()["latency_ms"]["search"]
        self.assertEqual(snap["n"], 10)
        self.assertEqual(snap["p50"], 5.0)
        self.assertEqual(snap["max"], 10.0)
        self.assertGreaterEqual(snap["p95"], 9.0)
        self.assertEqual(snap["avg"], 5.5)

    def test_window_caps_samples(self):
        for v in range(100):
            self.m.observe("x", v)
        self.assertEqual(self.m.snapshot()["latency_ms"]["x"]["n"], 10)

    def test_errors_recorded_and_capped(self):
        for i in range(30):
            self.m.error("ask", f"err{i}")
        snap = self.m.snapshot()
        self.assertEqual(snap["counts"]["errors_total"], 30)
        self.assertEqual(len(snap["last_errors"]), 20)
        self.assertEqual(snap["last_errors"][-1]["message"], "err29")

    def test_prometheus_text(self):
        self.m.inc("ask_total", 4)
        self.m.observe("search.hybrid", 12.0)
        text = self.m.prometheus()
        self.assertIn("# TYPE kb_uptime_seconds gauge", text)
        self.assertIn("kb_ask_total 4", text)
        self.assertIn("kb_latency_ms_search_hybrid", text)
        self.assertIn('quantile="0.95"', text)

    def test_empty_snapshot_is_safe(self):
        snap = self.m.snapshot()
        self.assertEqual(snap["counts"], {})
        self.assertEqual(snap["latency_ms"], {})
        self.assertIn("uptime_s", snap)


if __name__ == "__main__":
    unittest.main()
