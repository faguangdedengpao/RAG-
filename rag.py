# -*- coding: utf-8 -*-
"""
rag.py — 检索融合 · 提示词 · 大模型适配
========================================
这一层不碰 Milvus，只做三件事：

1. BM25 关键词索引（中文 bigram + 英文/数字整词）
   —— 纯向量检索对「张三」这种人名、对「2.4.9」这种版本号经常失手，
      补一路关键词召回，再和向量结果做 RRF 融合，专有名词命中率明显提升。

2. 提示词构造
   —— 强制「只依据资料回答 + 用 [n] 标注 + 没有依据就说没有」，压幻觉。

3. 大模型适配（Ollama 原生 API / OpenAI 兼容 API，都走流式）
"""

from __future__ import annotations

import json
import math
import re
import urllib.error
import urllib.request
from collections import Counter

# ===========================================================================
# 一、分词（零依赖，中文按 bigram 切，英文数字按整词）
# ===========================================================================
_CJK = re.compile(r"[\u4e00-\u9fff]+")
_WORD = re.compile(r"[a-z0-9_]+")

# 高频单字不单独成词（bigram 已经承载了语义）
_STOP_CHARS = set("的了和是在与及就都也不很更最把被而但或如若则之其此这那个一上下有所为对从到等着过吗呢啊吧")


def tokenize(text: str) -> list[str]:
    """把一段文本切成检索词。中文双字滑窗 + 英文/数字整词。"""
    text = (text or "").lower()
    out: list[str] = []
    for m in _WORD.finditer(text):
        out.append(m.group())
    for seg in _CJK.findall(text):
        if len(seg) == 1:
            if seg not in _STOP_CHARS:
                out.append(seg)
            continue
        for i in range(len(seg) - 1):
            out.append(seg[i : i + 2])
    return out


# ===========================================================================
# 二、BM25 索引
# ===========================================================================
class BM25Index:
    """内存 BM25。几百到几万块都能瞬间建索引、瞬间查。"""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_ids: list = []
        self.doc_len: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.avgdl = 0.0
        self.built_at = 0.0

    def build(self, rows: list[dict]) -> None:
        self.docs = rows
        self.doc_ids = [r.get("id") for r in rows]
        self.doc_len = []
        post: dict[str, list[tuple[int, int]]] = {}
        for i, r in enumerate(rows):
            # 来源文件名也参与关键词匹配：问「张三」能靠文件名命中简历 PDF
            text = (r.get("text") or "") + " " + _basename(r.get("source") or "")
            toks = tokenize(text)
            self.doc_len.append(len(toks) or 1)
            for tok, cnt in Counter(toks).items():
                post.setdefault(tok, []).append((i, cnt))
        self.postings = post
        self.avgdl = (sum(self.doc_len) / len(self.doc_len)) if self.doc_len else 0.0
        import time

        self.built_at = time.time()

    def search(self, query: str, top_n: int = 30) -> list[dict]:
        """返回 [{"idx": 文档下标, "id": 主键, "score": BM25 分}]，按分数降序。"""
        if not self.doc_ids:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        n_docs = len(self.doc_ids)
        scores: dict[int, float] = {}
        for term in set(q_tokens):
            post = self.postings.get(term)
            if not post:
                continue
            df = len(post)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for di, tf in post:
                dl = self.doc_len[di]
                denom = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                scores[di] = scores.get(di, 0.0) + idf * tf * (self.k1 + 1) / denom
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_n]
        return [
            {"idx": di, "id": self.doc_ids[di], "score": round(s, 4)}
            for di, s in ranked
        ]


def _basename(p: str) -> str:
    return re.split(r"[\\/]", p or "")[-1]


# ===========================================================================
# 三、结果融合（RRF： Reciprocal Rank Fusion）
# ===========================================================================
def rrf_fuse(
    vec_hits: list[dict],
    lex_hits: list[dict],
    top_k: int,
    k: int = 60,
    vec_weight: float = 1.0,
    lex_weight: float = 1.0,
) -> list[dict]:
    """
    两路结果各按名次给分 1/(k+rank)，同一条目累加。
    比「直接加权分数」稳，因为向量相似度和 BM25 分不在一个量纲上。
    """
    acc: dict = {}
    for rank, h in enumerate(vec_hits):
        key = h["id"]
        item = acc.setdefault(key, {"id": key, "text": h.get("text", ""),
                                    "source": h.get("source", ""),
                                    "sim": h.get("sim"), "lex": None,
                                    "vec_rank": rank + 1, "lex_rank": None,
                                    "rrf": 0.0})
        item["rrf"] += vec_weight * 1.0 / (k + rank + 1)
    for rank, h in enumerate(lex_hits):
        key = h["id"]
        item = acc.setdefault(key, {"id": key, "text": h.get("text", ""),
                                    "source": h.get("source", ""),
                                    "sim": None, "lex": None,
                                    "vec_rank": None, "lex_rank": None,
                                    "rrf": 0.0})
        item["rrf"] += lex_weight * 1.0 / (k + rank + 1)
        item["lex_rank"] = rank + 1
        item["lex"] = h.get("score")

    items = sorted(acc.values(), key=lambda x: x["rrf"], reverse=True)

    top = items[:top_k]
    if top:
        best = top[0]["rrf"] or 1.0
        for h in top:
            h["score"] = round(h["rrf"] / best, 3)   # 归一化成 0~1，给前端展示
            h.pop("rrf", None)
            h["source_name"] = _basename(h.get("source", ""))
    return top


def dedupe_adjacent(hits: list[dict], threshold: float = 0.85) -> list[dict]:
    """相邻块高度重叠时只留一个（500 字块 + 50 字重叠会产生近似重复）。"""
    kept: list[dict] = []
    for h in hits:
        dup = False
        for k in kept:
            if k.get("source") == h.get("source") and _jaccard(k.get("text", ""), h.get("text", "")) > threshold:
                dup = True
                break
        if not dup:
            kept.append(h)
    return kept


def cap_per_source(hits: list[dict], max_per_source: int = 2) -> list[dict]:
    """
    同一篇文档最多留 max_per_source 块。

    简历、论文这类文档里「人名/术语」在几十条参考文献里反复出现，
    不加限制时 top5 会全被同一篇文档的参考文献块占满，答案就只能空泛概括。
    """
    out: list[dict] = []
    seen: dict[str, int] = {}
    for h in hits:
        src = h.get("source") or ""
        n = seen.get(src, 0)
        if n >= max_per_source:
            continue
        seen[src] = n + 1
        out.append(h)
    return out


def _jaccard(a: str, b: str) -> float:
    ga = set(a[i : i + 4] for i in range(max(len(a) - 3, 1)))
    gb = set(b[i : i + 4] for i in range(max(len(b) - 3, 1)))
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


# ===========================================================================
# 四、查询扩展
# ===========================================================================
# 短问句（「张三是谁？」）本身语义太少，向量只能抓到「张三」这三个字，
# 而简历类文档里动辄几十条论文列表每条都含人名，就会把「姓名/职称/院校」
# 那一块挤出去。这里按问句类型补上字段词，实测把目标块从「查不到」拉到第 1。
_ASK_PATTERN = re.compile(
    r"^(?P<core>.{1,14}?)\s*(?:是谁|是什么人|是什么|是啥|干什么的|做什么的|"
    r"的介绍|简介|资料|个人信息|生平|介绍|履历|简历)\s*[？?。！!]*$"
)

_PERSON_FIELDS = "姓名 性别 出生日期 政治面貌 入党时间 职称 任职 学历 学位 毕业院校 工作单位 研究方向 个人简介"
_PERSON_HINTS = ("是谁", "什么人", "干什么的", "做什么的", "简介", "简历", "履历", "生平", "个人信息")


def expand_query(query: str) -> str:
    """
    只对「问某个人是谁」这类问句补字段词，其余原样返回。

    为什么不顺带扩展「X 是什么」：实测会给制度类、概念类问题掺进
    「定义/原理/特点」这些无关词，反而稀释向量、拉低召回，收益抵不过风险。
    """
    q = (query or "").strip()
    if not any(k in q for k in _PERSON_HINTS):
        return q
    m = _ASK_PATTERN.match(q)
    if not m:
        # 「张三简历」这种不带问号的短查询也补一次
        core = q.strip("？?。！! ")
        if 1 <= len(core) <= 12 and not re.search(r"[，,。；;、\s]", core):
            return f"{core} {_PERSON_FIELDS}"
        return q
    core = m.group("core").strip()
    if not core or len(core) > 12:
        return q
    return f"{core} {_PERSON_FIELDS}"


_ASK_SUFFIX = re.compile(
    r"(?:的个人简介|的个人信息|的简介|的简历|的履历|的生平|是谁|是什么人|"
    r"干什么的|做什么的|简介|简历|履历|生平|个人信息|介绍|资料)"
    r"[？?。！!\s]*$"
)


def entity_core(query: str) -> str:
    """从「柳智敏是谁？」里取出核心实体「柳智敏」。"""
    return _ASK_SUFFIX.sub("", (query or "").strip()).strip()


def entity_guard(hits: list[dict], query: str) -> list[dict]:
    """
    人物问句的硬校验：命中的块里必须真的出现这个人的名字。

    扩词会让「张三 姓名 性别 职称…」这种「简历模板向量」去匹配任何一份简历，
    于是问一个库里没有的人，也会把别人的简历捞上来 —— 模型随即张冠李戴。
    这里直接卡死：名字不在候选文本/文件名里，就当作没检索到。
    """
    q = (query or "").strip()
    if not any(k in q for k in _PERSON_HINTS):
        return hits
    core = entity_core(q)
    if not (2 <= len(core) <= 8) or re.search(r"[\s，,。、；;]", core):
        return hits          # 不是一个干净的专名，不做词面强校验
    kept = []
    for h in hits:
        blob = (h.get("text") or "") + " " + (h.get("source") or "")
        if core in blob:
            kept.append(h)
    return kept


# ===========================================================================
# 五、提示词
# ===========================================================================
SYSTEM_PROMPT = """你是「本地知识库」问答助手，工作在完全离线的环境里。

回答规则（必须遵守）：
1. 只能依据【资料】里的内容回答，不要引入资料之外的知识，更不要编造。
2. 引用写成 [编号]，编号就是【资料 N】里的那个 N（例如 [1]、[2]）。
   绝对不要写成「【资料 1】」「资料 1」这种形式，也不要写「依据资料 N」——界面只认 [编号]。
   注意：【资料】正文里本身出现的 [25]、[27] 之类数字是原文内容（常见于论文参考文献列表），
   它们不是来源编号，绝对不要拿来做引用。
3. 只要【资料】里有能回答问题的内容，就正常作答，不要画蛇添足地说「没有找到」。
   只有在【资料】确实与问题无关时，才回答「知识库中没有找到相关内容」。
4. 只引用真正用到的资料；与问题无关的【资料】直接忽略，不要提它。
5. 回答要具体：资料里写明了单位、职称、时间、数字、条款，就把这些事实写出来。
   不要用「是一位学者」「有相关研究」这类空泛概括代替资料里的具体信息。
6. 用简体中文回答，先给结论，再给依据，条理清晰，不要大段复述原文。
7. 如果资料之间互相矛盾，指出矛盾并分别标注出处。
8. 不要在答案末尾另起一段罗列「参考资料 / 来源清单」—— 界面已经展示了引用卡片，
   你只负责在正文里标注 [编号]。
9. 严禁张冠李戴：资料里讲的是谁（哪个人名、哪个机构、哪个产品），就照实说。
   如果【资料】里根本没有出现用户问的那个名字，就回答「知识库中没有找到关于 X 的信息」，
   绝不允许把资料里别人的出生日期、单位、职称安到用户问的名字头上。
10. 区分「提到了相关词」和「真的回答了问题」：如果资料只是出现同一个词、同一主题，
    却没有回答用户问的那件事（比如问「X 的第三条规则是什么」，资料只有 X 的简介），
    就必须回答「知识库中没有找到相关内容」，不要拿简介或别的内容凑答案。"""


def filter_relevant(
    hits: list[dict],
    query: str = "",
    min_sim: float = 0.40,
    margin: float = 0.08,
    keyword_max_len: int = 8,
) -> list[dict]:
    """
    丢掉明显不相关的片段 —— 弱模型（1.7B）拿到垃圾资料就会硬引用甚至自相矛盾。

    判定用「绝对阈值 + 相对阈值」双保险：
      · 绝对：sim >= min_sim（bge-small-zh 上，不相关的中文段落通常落在 0.3~0.45）
      · 相对：sim >= 最高分 - margin（问题本身难时，整体分数会一起偏低）

    一条都不剩时不再硬塞，而是交给上层走「没有找到」；
    唯一例外是短查询（人名、编号、专有名词）—— 这时关键词命中的第一条更可信。
    """
    sims = [h["sim"] for h in hits if isinstance(h.get("sim"), (int, float))]
    top = max(sims) if sims else 0.0
    floor = max(min_sim, top - margin)

    kept = [h for h in hits
            if isinstance(h.get("sim"), (int, float)) and h["sim"] >= floor]
    if kept:
        return kept

    if len((query or "").strip()) <= keyword_max_len:
        kw = [h for h in hits if h.get("lex_rank") == 1]
        if kw:
            return kw[:2]
    return []


def build_messages(
    question: str,
    hits: list[dict],
    history: list[dict] | None = None,
    max_context_chars: int = 6000,
) -> list[dict]:
    """拼装 chat messages：历史对话（只做指代消解）+ 资料 + 当前问题。"""
    msgs: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]

    for turn in (history or [])[-4:]:
        role = turn.get("role")
        content = (turn.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            msgs.append({"role": role, "content": content[:800]})

    blocks: list[str] = []
    used = 0
    for i, h in enumerate(hits, 1):
        text = (h.get("text") or "").strip()
        if not text:
            continue
        name = h.get("source_name") or _basename(h.get("source", "")) or "未知来源"
        sim = h.get("sim")
        # 用【资料 N】而不是 [N]：文献类资料的正文里到处是 [25][27] 这种编号，
        # 用方括号模型会直接抄成引用（实测出现过）。
        head = f"【资料 {i}】来源：{name}" + (f"（相似度 {sim:.2f}）" if isinstance(sim, (int, float)) else "")
        piece = f"{head}\n{text}"
        if used + len(piece) > max_context_chars and blocks:
            break
        blocks.append(piece)
        used += len(piece)

    if blocks:
        context = "【资料】\n" + "\n\n".join(blocks)
    else:
        context = "【资料】\n（本次没有检索到任何相关片段）"

    msgs.append({"role": "user", "content": f"{context}\n\n【问题】\n{question}"})
    return msgs


# 小模型（1.7B）经常无视「别罗列来源」的指令，在结尾复述一份来源清单。
# 提示词压不住就做确定性清洗：流结束后把尾部那段整个切掉。
_TRAILER = re.compile(
    r"\n\s*(?:参考资料|参考来源|参考文献|来源清单|引用来源|资料清单|新闻来源|参考清单)"
    r"\s*(?:/|／|：|:)?\s*[^\n]*\n",
)


def strip_citation_trailer(text: str) -> str:
    """
    删掉答案末尾模型自己抄出来的「参考资料 / 来源清单」段落。

    两条规则（都不碰正文段落）：
      1. 末尾出现「参考资料 / 来源清单」标题块，且它后面全是 `[1] 文件名` 这类条目 → 整块切掉；
      2. 末尾只剩一两行光秃秃的 `[1] 张三简历.pdf`（没有句末标点）→ 逐行剥掉。
    """
    if not text:
        return text

    last = None
    for m in _TRAILER.finditer(text):
        last = m
    if last:
        head = text[: last.start()].rstrip()
        if head:
            lines = [ln.strip() for ln in text[last.start():].splitlines() if ln.strip()]
            body = lines[1:]               # 第一行是「参考资料 / 来源清单」标题
            is_item = re.compile(r"^(?:[\[\(（]\s*\d|[-•·*]\s|\d+[\.、）)]\s?)")
            if not body or all(is_item.match(ln) for ln in body):
                text = head

    return _strip_trailing_ref_lines(text)


_REF_LINE = re.compile(r"^[\[\(（]\s*\d{1,2}\s*[\]\)）]\s*\S{0,120}$")


def _strip_trailing_ref_lines(text: str, max_lines: int = 6) -> str:
    """剥掉末尾「[1] 文件名.pdf」这种孤立引用行（含句末标点的不动，那是正文）。"""
    lines = text.rstrip().split("\n")
    removed = 0
    while lines and removed < max_lines:
        tail = lines[-1].strip()
        if not tail:
            lines.pop()
            continue
        if _REF_LINE.match(tail) and not re.search(r"[。！？!?]", tail):
            lines.pop()
            removed += 1
            continue
        break
    return "\n".join(lines).rstrip()


# 小模型经常无视「只写 [编号]」的指令，直接用「【资料 2】」这种原始形式作答：
# 答案明明有依据，却被统计成「没有引用」。这是确定性的格式修补，不改任何语义。
_ALT_CITE = re.compile(r"[【\[（(]\s*资料\s*(\d{1,2})\s*[】\]）)]")
_BARE_CITE = re.compile(r"依据\s*资料\s*(\d{1,2})")


def normalize_citations(text: str) -> str:
    """把「【资料 2】」「（资料 2）」「依据资料 2」统一成「[2]」。"""
    if not text:
        return text
    text = _ALT_CITE.sub(r"[\1]", text)
    return _BARE_CITE.sub(r"依据[\1]", text)


NO_HIT_ANSWER = (
    "知识库中没有找到与这个问题相关的内容。\n\n"
    "可以试试：\n"
    "- 换个说法或关键词再问一次\n"
    "- 确认相关文档已经导入（「导入」页可以看已处理列表）\n"
    "- 把「检索数量」调大一点再试"
)


# ===========================================================================
# 五、大模型适配
# ===========================================================================
class LLMError(RuntimeError):
    pass


class LLMClient:
    """
    统一封装两种后端：
      provider = "ollama"  → POST {base}/api/chat        （原生 API，支持 num_ctx）
      provider = "openai"  → POST {base}/chat/completions （OpenAI 兼容端点）
    """

    def __init__(self, cfg: dict):
        self.provider = (cfg.get("provider") or "ollama").lower()
        self.base_url = (cfg.get("base_url") or "http://127.0.0.1:11434").rstrip("/")
        self.model = cfg.get("model") or "qwen3:1.7b"
        self.temperature = float(cfg.get("temperature", 0.2))
        self.num_ctx = int(cfg.get("num_ctx", 8192))
        self.timeout = float(cfg.get("timeout", 300))
        self.api_key = cfg.get("api_key") or ""
        # qwen3 这类模型默认先吐一段思维链：RAG 场景又慢，还容易把推理漏进答案
        self.think = bool(cfg.get("think", False))
        # 显存常驻时长；不设的话 Ollama 空闲 5 分钟就卸载，下次请求又要冷加载 ~50 秒
        self.keep_alive = str(cfg.get("keep_alive", "30m"))
        # 默认生成长度上限（0 = 不限制）。辅助任务（改写/消解/重排）用较小的值防止跑飞
        self.num_predict = int(cfg.get("num_predict") or 0)

    # ---------------------------------------------------------- 健康检查
    def list_models(self) -> list[str]:
        try:
            if self.provider == "ollama":
                data = _http_json(f"{self.base_url}/api/tags", timeout=3)
                return sorted(m.get("name", "") for m in data.get("models", []))
            data = _http_json(f"{self.base_url}/models", timeout=3, headers=self._headers())
            return sorted(m.get("id", "") for m in data.get("data", []))
        except Exception:  # noqa: BLE001
            return []

    def health(self) -> dict:
        models = self.list_models()
        available = bool(models) and any(_model_match(self.model, m) for m in models)
        return {
            "provider": self.provider,
            "base_url": self.base_url,
            "model": self.model,
            "available": available,
            "loaded": self._is_loaded(),
            "think": self.think,
            "models": models[:40],
            "hint": "" if available else (
                f"Ollama 中没有可用的「{self.model}」。"
                f"请在命令行执行：ollama pull {self.model}"
            ),
        }

    def _is_loaded(self) -> bool:
        """模型是否已经在显存里 —— 决定第一次提问要不要等 ~50 秒冷加载。"""
        try:
            if self.provider != "ollama":
                return False
            data = _http_json(f"{self.base_url}/api/ps", timeout=3)
            return any(_model_match(self.model, m.get("name", ""))
                       for m in data.get("models", []))
        except Exception:  # noqa: BLE001
            return False

    def warmup(self) -> bool:
        """把模型先装进显存，用户点开网页时就能立刻出字。"""
        payload = {
            "model": self.model,
            "prompt": "你好",
            "stream": False,
            "think": self.think,
            "keep_alive": self.keep_alive,
            "options": {"num_predict": 1, "num_ctx": self.num_ctx, "temperature": 0},
        }
        try:
            if self.provider == "ollama":
                url = f"{self.base_url}/api/generate"
            else:
                url = f"{self.base_url}/chat/completions"
                payload = {"model": self.model, "messages": [{"role": "user", "content": "你好"}],
                           "max_tokens": 1, "stream": False}
            req = urllib.request.Request(
                url, data=json.dumps(payload).encode("utf-8"),
                headers=self._headers(), method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                resp.read()
            return True
        except Exception:  # noqa: BLE001
            return False

    # ---------------------------------------------------------- 流式对话
    def chat_stream(self, messages: list[dict], num_predict: int | None = None):
        """
        num_predict：限制生成长度。辅助任务（查询改写、指代消解、重排打分）必须传，
        否则 1.7B 小模型偶尔会「跑飞」——一直吐重复内容直到超时（实测单次 300 秒）。
        """
        if num_predict is None:
            num_predict = self.num_predict or None
        if self.provider == "ollama":
            yield from self._ollama_stream(messages, num_predict)
        else:
            yield from self._openai_stream(messages, num_predict)

    def _ollama_stream(self, messages: list[dict], num_predict: int | None = None):
        options = {"temperature": self.temperature, "num_ctx": self.num_ctx}
        if num_predict:
            options["num_predict"] = int(num_predict)
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "think": self.think,
            "keep_alive": self.keep_alive,
            "options": options,
        }
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                for raw in resp:
                    line = raw.decode("utf-8", "ignore").strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if obj.get("error"):
                        raise LLMError(str(obj["error"]))
                    msg = obj.get("message") or {}
                    piece = msg.get("content") or ""
                    if piece:
                        yield piece
                    if obj.get("done"):
                        break
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "ignore")[:300]
            raise LLMError(f"模型服务返回 HTTP {e.code}：{detail}") from e
        except urllib.error.URLError as e:
            raise LLMError(f"连不上模型服务 {self.base_url}：{e.reason}（Ollama 是否在运行？）") from e

    def _openai_stream(self, messages: list[dict], num_predict: int | None = None):
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "temperature": self.temperature,
        }
        if num_predict:
            payload["max_tokens"] = int(num_predict)
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                for raw in resp:
                    line = raw.decode("utf-8", "ignore").strip()
                    if not line.startswith("data:"):
                        continue
                    body = line[5:].strip()
                    if body == "[DONE]":
                        break
                    try:
                        obj = json.loads(body)
                    except json.JSONDecodeError:
                        continue
                    for choice in obj.get("choices") or []:
                        piece = (choice.get("delta") or {}).get("content") or ""
                        if piece:
                            yield piece
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "ignore")[:300]
            raise LLMError(f"模型服务返回 HTTP {e.code}：{detail}") from e
        except urllib.error.URLError as e:
            raise LLMError(f"连不上模型服务 {self.base_url}：{e.reason}") from e

    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h


def _model_match(want: str, have: str) -> bool:
    """qwen3:1.7b 与 qwen3:1.7b 一致；也允许省略 tag（qwen3 == qwen3:latest）。"""
    want, have = (want or "").strip(), (have or "").strip()
    if want == have:
        return True
    return want.split(":")[0] == have.split(":")[0] and (":" not in want or ":" not in have)


def _http_json(url: str, timeout: float = 5, headers: dict | None = None) -> dict:
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "ignore"))
