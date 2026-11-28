# -*- coding: utf-8 -*-
"""重排层单元测试（多特征融合、解析、降级）。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rerank import (  # noqa: E402
    DEFAULT_WEIGHTS,
    build_rerank_prompt,
    coverage_score,
    _idf_weights,
    feature_rerank,
    llm_rerank,
    parse_rerank_scores,
    position_score,
)


def hit(id_, text, source="a.md", sim=0.5, lex=None):
    return {"id": id_, "text": text, "source": source, "source_name": source.split("\\")[-1],
            "sim": sim, "lex": lex}


class TestCoverage(unittest.TestCase):
    def test_full_coverage_is_one(self):
        docs = [[w for w in "milvus 向量 数据库 索引".split()]]
        idf = _idf_weights(["milvus", "向量"], docs)
        self.assertAlmostEqual(coverage_score("milvus 向量", "Milvus 是向量数据库", idf), 1.0)

    def test_partial_coverage(self):
        docs = [["milvus"], ["向量"]]
        idf = _idf_weights(["milvus", "不存在的词"], docs)
        cov = coverage_score("milvus 不存在的词", "只有 milvus", idf)
        self.assertTrue(0.0 < cov < 1.0)

    def test_empty_query(self):
        self.assertEqual(coverage_score("", "text", {}), 0.0)


class TestPosition(unittest.TestCase):
    def test_heading_match_scores(self):
        h = hit(1, "## Milvus 是什么\n正文", source="03-milvus.md")
        self.assertGreater(position_score("Milvus 是什么", h), 0.0)

    def test_unrelated_scores_zero(self):
        h = hit(1, "完全无关的段落内容", source="zzz.md")
        self.assertEqual(position_score("Milvus", h), 0.0)


class TestFeatureRerank(unittest.TestCase):
    def setUp(self):
        self.hits = [
            hit(1, "顺带提一句 Milvus 也能做元数据管理。", source="other.md", sim=0.72),
            hit(2, "## Milvus 是什么\nMilvus 是开源的向量数据库。", source="03-milvus-向量库.md", sim=0.70),
        ]

    def test_heading_chunk_ranked_first(self):
        out = feature_rerank(self.hits, "Milvus 是什么")
        self.assertEqual(out[0]["id"], 2)

    def test_fields_added(self):
        out = feature_rerank(self.hits, "Milvus 是什么")
        for h in out:
            self.assertIn("rerank", h)
            self.assertIn("rerank_parts", h)
            self.assertIn("rank_before", h)
            self.assertIn("rank_after", h)
            self.assertTrue(0.0 <= h["rerank"] <= 1.0)

    def test_stable_and_non_destructive(self):
        original = [dict(h) for h in self.hits]
        out = feature_rerank(self.hits, "Milvus 是什么")
        self.assertEqual(len(out), 2)
        self.assertNotIn("rerank", self.hits[0])   # 不原地修改
        self.assertEqual([h["id"] for h in self.hits], [h["id"] for h in original])

    def test_top_n_truncates(self):
        out = feature_rerank(self.hits, "Milvus", top_n=1)
        self.assertEqual(len(out), 1)

    def test_empty(self):
        self.assertEqual(feature_rerank([], "q"), [])

    def test_weights_change_ordering(self):
        # 把语义权重拉满、其他归零 → 排序回到原始 sim 顺序
        out = feature_rerank(self.hits, "Milvus 是什么",
                             weights={"sem": 1.0, "lex": 0.0, "cover": 0.0, "pos": 0.0})
        self.assertEqual(out[0]["id"], 1)
        self.assertTrue(DEFAULT_WEIGHTS["sem"] > DEFAULT_WEIGHTS["pos"])


class TestParseScores(unittest.TestCase):
    def test_valid_json(self):
        self.assertEqual(parse_rerank_scores('[{"i":1,"s":9},{"i":2,"s":3}]', 2), [9.0, 3.0])

    def test_json_with_noise(self):
        text = '好的，结果如下：\n[{"i": 2, "s": 7}]\n希望有帮助'
        self.assertEqual(parse_rerank_scores(text, 2), [-1.0, 7.0])

    def test_regex_fallback(self):
        self.assertEqual(parse_rerank_scores('{"i":1,"s":5} {"i":2,"s":2}', 2), [5.0, 2.0])

    def test_garbage_returns_none(self):
        self.assertIsNone(parse_rerank_scores("我觉得都挺相关的", 3))
        self.assertIsNone(parse_rerank_scores("", 3))


class FakeClient:
    """假的大模型客户端：用来测降级路径，不打网络。"""

    def __init__(self, reply=None, raises=None):
        self.reply = reply
        self.raises = raises

    def chat_stream(self, messages):
        if self.raises:
            raise RuntimeError(self.raises)
        yield self.reply


class TestLLMRerank(unittest.TestCase):
    def test_reorders_by_scores(self):
        hits = [hit(1, "无关"), hit(2, "相关"), hit(3, "中等")]
        client = FakeClient('[{"i":1,"s":1},{"i":2,"s":9},{"i":3,"s":5}]')
        out, info = llm_rerank(client, "问题", hits, top_k=3)
        self.assertTrue(info["used"])
        self.assertEqual([h["id"] for h in out], [2, 3, 1])

    def test_llm_failure_falls_back(self):
        hits = [hit(1, "a"), hit(2, "b")]
        out, info = llm_rerank(FakeClient(raises="model down"), "q", hits, top_k=2)
        self.assertFalse(info["used"])
        self.assertEqual([h["id"] for h in out], [1, 2])   # 原样返回，不阻塞

    def test_parse_failure_falls_back(self):
        hits = [hit(1, "a"), hit(2, "b")]
        out, info = llm_rerank(FakeClient("都相关"), "q", hits, top_k=2)
        self.assertFalse(info["used"])
        self.assertEqual([h["id"] for h in out], [1, 2])

    def test_prompt_contains_question_and_blocks(self):
        p = build_rerank_prompt("什么是 RRF", [hit(1, "RRF 是倒数排名融合")])
        self.assertIn("什么是 RRF", p)
        self.assertIn("[1]", p)


if __name__ == "__main__":
    unittest.main()
