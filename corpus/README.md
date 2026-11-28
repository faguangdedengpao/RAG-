# 示例语料（30 篇中文技术文档）

这些文档用于让「克隆 → 建库 → 评测」可以完整复现，`eval/qa_set.json` 的 40 道题
全部基于它们出题（每题都标注了 gold 文档与原文关键词）。

## 来源与授权

内容为本项目自建的技术笔记（RAG / 向量库 / Ollama / 提示词 / 检索策略等主题），
不含任何第三方付费内容或个人隐私。如果你要用于自己的场景，**直接替换掉这个目录**即可：

```bash
# 换成自己的资料（支持 .md / .txt；PDF/Word 可通过网页「导入」页处理）
rm -rf corpus/* && cp /path/to/your/docs/*.md corpus/
python scripts/init_kb.py --reset
```

## 换成自己的语料后，评测集怎么办

`eval/qa_set.json` 里的 `gold_source` 是这些文件名，换语料后会全部失效。
建议重写一份：

- 每题包含 `question` / `answerable` / `gold_source`（文件名）/ `gold_keywords`（必须是原文子串）
- 可答题与不可答题比例建议保持 4:1 左右
- 用 `eval/_validate.py` 校验关键词确实出现在对应文档里（避免题目自己就错了）
