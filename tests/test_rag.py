# -*- coding: utf-8 -*-
"""检索核心（分词 / BM25 / RRF / 过滤 / 提示词装配）的单元测试。

运行：python -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag import (  # noqa: E402
    BM25Index,
    LLMClient,
    build_messages,
    normalize_citations,
    cap_per_source,
    dedupe_adjacent,
    entity_guard,
    expand_query,
    filter_relevant,
    rrf_fuse,
    strip_citation_trailer,
    tokenize,
)


class TestTokenize(unittest.TestCase):
    def test_english_and_number_kept_whole(self):
        toks = tokenize("Milvus Lite 2.4.9 版本")
        self.assertIn("milvus", toks)
        self.assertIn("lite", toks)
        self.assertIn("2", toks)  # 数字按整词切，标点被吃掉

    def test_chinese_bigram(self):
        toks = tokenize("向量数据库")
        self.assertIn("向量", toks)
        self.assertIn("数据", toks)
        self.assertIn("据库", toks)

    def test_stop_chars_single(self):
        toks = tokenize("的")
        self.assertNotIn("的", toks)

    def test_empty(self):
        self.assertEqual(tokenize(""), [])
        self.assertEqual(tokenize(None), [])


class TestBM25(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"id": 1, "text": "Milvus 是向量数据库", "source": "a.md"},
            {"id": 2, "text": "BM25 是关键词检索算法", "source": "b.md"},
            {"id": 3, "text": "今天天气不错", "source": "c.md"},
        ]
        self.idx = BM25Index()
        self.idx.build(self.rows)

    def test_rare_term_ranks_first(self):
        hits = self.idx.search("BM25 算法", top_n=3)
        self.assertTrue(hits)
        self.assertEqual(hits[0]["id"], 2)

    def test_no_match_returns_empty(self):
        self.assertEqual(self.idx.search("量子计算", top_n=3), [])

    def test_empty_index(self):
        empty = BM25Index()
        self.assertEqual(empty.search("x"), [])

    def test_scores_descending(self):
        hits = self.idx.search("向量 数据库", top_n=3)
        scores = [h["score"] for h in hits]
        self.assertEqual(scores, sorted(scores, reverse=True))


class TestRRF(unittest.TestCase):
    def test_item_in_both_lists_wins(self):
        vec = [{"id": 1, "text": "A", "source": "a", "sim": 0.9},
               {"id": 2, "text": "B", "source": "b", "sim": 0.8}]
        lex = [{"id": 2, "text": "B", "source": "b", "score": 10.0}]
        out = rrf_fuse(vec, lex, top_k=2)
        self.assertEqual(out[0]["id"], 2)          # 两路都有的排第一
        self.assertEqual(out[0]["score"], 1.0)     # 归一化到 1.0
        self.assertTrue(0 < out[1]["score"] <= 1.0)

    def test_metadata_filled(self):
        out = rrf_fuse([{"id": 1, "text": "A", "source": "dir\\a.md", "sim": 0.7}], [], top_k=1)
        self.assertEqual(out[0]["source_name"], "a.md")
        self.assertEqual(out[0]["vec_rank"], 1)
        self.assertIsNone(out[0]["lex_rank"])


class TestFilters(unittest.TestCase):
    def test_dedupe_adjacent_removes_near_duplicate(self):
        text = "向量数据库的核心是把文本转成向量后做相似度检索。" * 3
        hits = [
            {"id": 1, "source": "a.md", "text": text},
            {"id": 2, "source": "a.md", "text": text},
            {"id": 3, "source": "b.md", "text": "完全不同的内容"},
        ]
        kept = dedupe_adjacent(hits, 0.85)
        self.assertEqual([h["id"] for h in kept], [1, 3])

    def test_cap_per_source(self):
        hits = [{"id": i, "source": "same.md"} for i in range(5)] + [{"id": 9, "source": "other.md"}]
        out = cap_per_source(hits, max_per_source=2)
        self.assertEqual(len([h for h in out if h["source"] == "same.md"]), 2)
        self.assertIn(9, [h["id"] for h in out])

    def test_filter_relevant_drops_low_sim(self):
        hits = [{"id": 1, "sim": 0.9, "text": "t"}, {"id": 2, "sim": 0.2, "text": "t"}]
        out = filter_relevant(hits, query="一个比较长的问题描述文字", min_sim=0.4)
        self.assertEqual([h["id"] for h in out], [1])

    def test_filter_relevant_keyword_fallback_for_short_query(self):
        # 短查询且全部低于阈值时，保留关键词 rank1（人名/编号场景）
        hits = [{"id": 5, "sim": 0.1, "lex_rank": 1, "text": "t"}]
        out = filter_relevant(hits, query="张三", min_sim=0.4)
        self.assertEqual([h["id"] for h in out], [5])


class TestExpandAndGuard(unittest.TestCase):
    def test_expand_person_question(self):
        out = expand_query("张三是谁？")
        self.assertIn("姓名", out)
        self.assertIn("张三", out)

    def test_expand_concept_question_unchanged(self):
        q = "Milvus 是什么？"
        self.assertEqual(expand_query(q), q)

    def test_expand_empty(self):
        self.assertEqual(expand_query(""), "")

    def test_entity_guard_keeps_real_name(self):
        hits = [{"id": 1, "text": "姓名：张三", "source": "简历.pdf"}]
        self.assertEqual(len(entity_guard(hits, "张三是谁？")), 1)

    def test_entity_guard_drops_wrong_person(self):
        # 问张三，但库里只有李四的简历 → 必须整条丢掉（防张冠李戴）
        hits = [{"id": 1, "text": "姓名：李四", "source": "简历.pdf"}]
        self.assertEqual(entity_guard(hits, "张三是谁？"), [])


class TestPromptAssembly(unittest.TestCase):
    def test_messages_use_numbered_blocks(self):
        hits = [{"text": "内容一", "source": "a.md", "source_name": "a.md", "sim": 0.9}]
        msgs = build_messages("问题", hits)
        self.assertEqual(msgs[0]["role"], "system")
        self.assertIn("【资料 1】", msgs[-1]["content"])
        self.assertIn("内容一", msgs[-1]["content"])
        self.assertIn("问题", msgs[-1]["content"])

    def test_messages_without_hits_says_none(self):
        msgs = build_messages("问题", [])
        self.assertIn("没有检索到", msgs[-1]["content"])

    def test_history_kept(self):
        hist = [{"role": "user", "content": "上一轮问题"}, {"role": "assistant", "content": "上一轮回答"}]
        msgs = build_messages("新问题", [], hist)
        roles = [m["role"] for m in msgs]
        self.assertEqual(roles[:3], ["system", "user", "assistant"])


class TestCitationTrailer(unittest.TestCase):
    def test_removes_reference_block(self):
        text = "答案正文。\n\n参考资料：\n[1] a.md\n[2] b.md"
        self.assertEqual(strip_citation_trailer(text), "答案正文。")

    def test_removes_trailing_ref_lines(self):
        text = "答案正文。\n[1] a.md\n[2] b.md"
        self.assertEqual(strip_citation_trailer(text), "答案正文。")

    def test_keeps_body_reference_marks(self):
        text = "据[1]，Milvus 支持多种索引。"
        self.assertEqual(strip_citation_trailer(text), text)


class TestLLMClientConfig(unittest.TestCase):
    """辅助调用必须能限 token / 限时 —— 这是 1.7B 跑飞把评测卡死 300 秒后补的回归测试。"""

    def test_num_predict_and_timeout_from_config(self):
        client = LLMClient({"timeout": 12, "num_predict": 160})
        self.assertEqual(client.num_predict, 160)
        self.assertEqual(client.timeout, 12.0)

    def test_defaults_when_missing(self):
        client = LLMClient({})
        self.assertEqual(client.num_predict, 0)   # 0 = 不限制（主问答用）
        self.assertEqual(client.timeout, 300.0)

    def test_aux_client_caps_generation(self):
        # server.llm_client_aux 用的就是这套配置项
        client = LLMClient({"provider": "ollama", "timeout": 12, "num_predict": 160})
        self.assertEqual(client.provider, "ollama")
        self.assertLessEqual(client.timeout, 30)


class TestNormalizeCitations(unittest.TestCase):
    """小模型会把引用写成「【资料 2】」，必须统一成 [2]，否则统计不到。"""

    def test_bracket_form(self):
        self.assertEqual(normalize_citations("根据【资料 2】中的描述"), "根据[2]中的描述")

    def test_paren_form(self):
        self.assertEqual(normalize_citations("见（资料 3）"), "见[3]")

    def test_bare_form(self):
        self.assertEqual(normalize_citations("依据资料 4 所述"), "依据[4] 所述")

    def test_already_normal_untouched(self):
        text = "据[1]，Milvus 支持多种索引。"
        self.assertEqual(normalize_citations(text), text)

    def test_empty(self):
        self.assertEqual(normalize_citations(""), "")


if __name__ == "__main__":
    unittest.main()
