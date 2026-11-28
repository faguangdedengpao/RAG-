# -*- coding: utf-8 -*-
"""
kb_core.py — 本地知识库核心模块
===============================
供「管理工具 GUI」与「Hermes 插件」共同复用：
  - Embedding：sentence-transformers 中文模型（本地加载，禁用联网检查）
  - 向量库：Milvus Lite（文件型，独占锁）
  - 分块：约 500 字/块，相邻块 50 字重叠
  - 去重：按文件 sha256 记录状态，变化文件先删旧块再重导
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from pathlib import Path

# ---------------------------------------------------------------------------
# 全局配置
# ---------------------------------------------------------------------------
# 默认知识库目录 = 本文件同级的 kb-data/（仓库自带），可用 KB_DIR 环境变量覆盖。
# 注意：Milvus Lite 的 faiss 索引用 ANSI 路径打开 .idx，路径里不要有中文。
_DEFAULT_KB_DIR = Path(__file__).resolve().parent / "kb-data"
KB_DIR = Path(os.environ.get("KB_DIR") or _DEFAULT_KB_DIR)
DB_PATH = KB_DIR / "kb.db"
STATE_PATH = KB_DIR / "kb_state.json"
DOCS_DIR = KB_DIR / "docs"
EMBED_MODEL_NAME = "BAAI/bge-small-zh-v1.5"   # 中文 embedding，输出 512 维
CHUNK_SIZE = 500          # 每块约 500 字
CHUNK_OVERLAP = 50        # 相邻块重叠字数
DIMENSION = 512           # bge-small-zh-v1.5 向量维度

# 离线加载：embedding 模型已本地缓存，强制离线，禁止联网检查（否则每次加载卡几十秒）
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

_lock = threading.RLock()
_client = None
_model = None


# ---------------------------------------------------------------------------
# Embedding 模型（懒加载单例）
# ---------------------------------------------------------------------------
def get_model():
    """加载 embedding 模型（懒加载，进程内单例，强制本地缓存离线加载）。"""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(
            EMBED_MODEL_NAME,
            local_files_only=True,      # 只用本地缓存，绝不联网
        )
    return _model


def embed_texts(texts):
    """把文本列表转成向量（list of list[float]）。"""
    model = get_model()
    vecs = model.encode(list(texts), normalize_embeddings=True)
    return [v.tolist() for v in vecs]


# ---------------------------------------------------------------------------
# Milvus 客户端（文件型 Milvus Lite）
# ---------------------------------------------------------------------------
def get_client():
    """打开 Milvus Lite 客户端（独占锁；同一时刻只允许一个进程持有）。"""
    global _client
    with _lock:
        if _client is None:
            from pymilvus import MilvusClient
            DB_PATH.parent.mkdir(parents=True, exist_ok=True)
            _client = MilvusClient(str(DB_PATH))
            if not _client.has_collection("kb"):
                _client.create_collection(
                    collection_name="kb",
                    dimension=DIMENSION,
                    metric_type="COSINE",
                )
            _client.load_collection("kb")   # 加载到内存才能检索
        return _client


def close_client():
    """释放 Milvus 数据库锁（GUI 断开连接 / 退出时必须调用）。"""
    global _client
    with _lock:
        if _client is not None:
            try:
                _client.close()
            except Exception:
                pass
            _client = None


# ---------------------------------------------------------------------------
# 分块
# ---------------------------------------------------------------------------
def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    """按自然段/句切分，约 size 字一块，相邻块重叠 overlap 字。"""
    # 规范化空白
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    # 先按段落切，段内再按句切
    paras = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
    sentences: list[str] = []
    for p in paras:
        if len(p) <= size:
            sentences.append(p)
        else:
            # 按中文句号/感叹号/问号/分号切句
            parts = re.split(r"(?<=[。！？；!?;])", p)
            cur = ""
            for s in parts:
                if len(cur) + len(s) <= size:
                    cur += s
                else:
                    if cur:
                        sentences.append(cur)
                    cur = s
            if cur:
                sentences.append(cur)
    # 合并成约 size 字的块（带重叠）
    chunks: list[str] = []
    buf = ""
    for s in sentences:
        if len(buf) + len(s) <= size:
            buf += s
        else:
            if buf:
                chunks.append(buf)
            # 保留前 overlap 字作为上下文衔接
            buf = buf[-overlap:] if buf else ""
            buf += s
    if buf:
        chunks.append(buf)
    return [c for c in chunks if c.strip()]


# ---------------------------------------------------------------------------
# 入库 / 检索
# ---------------------------------------------------------------------------
def add_text(text: str, source: str = "manual") -> int:
    """把一段文本分块后入库，返回写入的块数。"""
    chunks = split_text(text)
    if not chunks:
        return 0
    client = get_client()
    vectors = embed_texts(chunks)
    rows = [
        {
            "id": _new_id(),
            "vector": vectors[i],
            "text": chunks[i],
            "source": source,
        }
        for i in range(len(chunks))
    ]
    client.insert("kb", rows)
    return len(rows)


def add_document_file(path, on_progress=None, cancel_event=None) -> dict:
    """
    导入单个文档文件（TXT/MD/PDF），增量去重入库。
    返回 {"file": 名, "chunks": 块数, "skipped": 是否跳过, "error": 可选}
    """
    path = Path(path)
    state = _load_state()
    file_hash = _sha256(path)

    # 已处理且未变化 -> 跳过
    prev = state.get(str(path))
    if prev and prev["hash"] == file_hash:
        return {"file": path.name, "chunks": prev.get("chunks", 0),
                "skipped": True, "error": None}

    try:
        text = extract_text(path)
    except Exception as e:  # noqa: BLE001
        return {"file": path.name, "chunks": 0, "skipped": False, "error": str(e)}

    if not text.strip():
        return {"file": path.name, "chunks": 0, "skipped": False,
                "error": "无法提取文字（可能是扫描版 PDF）"}

    chunks = split_text(text)
    if not chunks:
        return {"file": path.name, "chunks": 0, "skipped": False,
                "error": "分块结果为空"}

    client = get_client()
    # 先删掉该来源的旧块（若文件变化）
    if prev:
        _delete_by_source(client, str(path))

    vectors = embed_texts(chunks)
    rows = []
    for i, c in enumerate(chunks):
        if cancel_event is not None and cancel_event.is_set():
            break
        rows.append({
            "id": _new_id(),
            "vector": vectors[i],
            "text": c,
            "source": str(path),
        })
        if on_progress:
            on_progress(len(rows), len(chunks))
    if rows:
        client.insert("kb", rows)

    state[str(path)] = {"hash": file_hash, "chunks": len(rows)}
    _save_state(state)
    return {"file": path.name, "chunks": len(rows), "skipped": False, "error": None}


def search(query: str, top_k: int = 3) -> list[dict]:
    """语义检索：返回 [{text, source, distance}, ...]"""
    client = get_client()
    vec = embed_texts([query])[0]
    res = client.search("kb", data=[vec], limit=top_k,
                        output_fields=["text", "source"])
    hits = []
    for h in (res[0] if res else []):
        hits.append({
            "text": h["entity"].get("text", ""),
            "source": h["entity"].get("source", ""),
            "distance": round(float(h.get("distance", 0)), 4),
        })
    return hits


def count() -> int:
    client = get_client()
    return client.get_collection_stats("kb").get("row_count", 0)


def list_all(limit: int = 200) -> list[dict]:
    client = get_client()
    return client.query("kb", output_fields=["id", "text", "source"],
                        limit=limit)


def delete_by_id(id_: int) -> None:
    client = get_client()
    client.delete("kb", ids=[id_])


def clear_all() -> None:
    client = get_client()
    client.delete("kb", filter="id >= 0")


def list_sources() -> dict:
    """返回 {来源: 块数}。"""
    client = get_client()
    rows = client.query("kb", output_fields=["source"], limit=100000)
    out: dict[str, int] = {}
    for r in rows:
        out[r["source"]] = out.get(r["source"], 0) + 1
    return out


def _delete_by_source(client, source: str) -> None:
    """按来源字段删除（Windows 路径反斜杠需双重转义）。"""
    safe = source.replace("\\", "\\\\").replace('"', '\\"')
    client.delete("kb", filter=f'source == "{safe}"')


# ---------------------------------------------------------------------------
# 文本提取（TXT / MD / PDF / DOCX / PPTX）
# ---------------------------------------------------------------------------
def extract_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in (".txt", ".md", ".markdown"):
        for enc in ("utf-8", "utf-8-sig", "gbk", "gb18030"):
            try:
                return path.read_text(encoding=enc)
            except UnicodeDecodeError:
                continue
        return path.read_text(encoding="utf-8", errors="ignore")
    if suffix == ".pdf":
        try:
            import pypdf
        except ImportError:
            try:
                from pypdf import PdfReader  # noqa: F401
            except ImportError:
                raise RuntimeError("缺少 PDF 解析库 pypdf，请先安装")
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    if suffix == ".docx":
        return _extract_docx(path)
    if suffix == ".pptx":
        return _extract_pptx(path)
    if suffix == ".doc":
        raise RuntimeError("旧版 .doc 是二进制格式，请先用 Word 另存为 .docx 再导入")
    raise RuntimeError(f"不支持的格式: {suffix}")


def _extract_docx(path: Path) -> str:
    """
    .docx 本质是个 zip，正文在 word/document.xml。
    用标准库解析，不引 python-docx 依赖（离线环境装不上包）。
    """
    import zipfile
    from xml.etree import ElementTree as ET

    w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with zipfile.ZipFile(path) as z:
        try:
            xml = z.read("word/document.xml")
        except KeyError:
            raise RuntimeError("这个 .docx 里没有正文（可能是空文档或加密文档）") from None
    root = ET.fromstring(xml)
    lines: list[str] = []
    for para in root.iter(f"{w}p"):
        text = "".join(t.text or "" for t in para.iter(f"{w}t"))
        if text.strip():
            lines.append(text)
    return "\n".join(lines)


def _extract_pptx(path: Path) -> str:
    """.pptx 同理：读 ppt/slides/slideN.xml，按页顺序拼文本。"""
    import re as _re
    import zipfile
    from xml.etree import ElementTree as ET

    a = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
    out: list[str] = []
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist()
                 if _re.match(r"ppt/slides/slide\d+\.xml$", n)]
        names.sort(key=lambda n: int(_re.findall(r"\d+", n)[-1]))
        for i, name in enumerate(names, 1):
            root = ET.fromstring(z.read(name))
            texts = [t.text or "" for t in root.iter(f"{a}t")]
            page = "\n".join(x for x in texts if x.strip())
            if page.strip():
                out.append(f"【第 {i} 页】\n{page}")
    return "\n\n".join(out)


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------
_id_counter = 0


def _new_id() -> int:
    """生成跨进程唯一主键：时间戳毫秒 + 进程内序号，避免多进程冲突。"""
    global _id_counter
    _id_counter += 1
    import time
    return int(time.time() * 1000) * 1000 + (_id_counter % 1000)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _load_state() -> dict:
    if STATE_PATH.exists():
        try:
            return json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def get_state() -> dict:
    """返回入库状态记录 {文件绝对路径: {hash, chunks}}，供 GUI 显示已处理列表。"""
    return _load_state()


def _save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2),
                          encoding="utf-8")


# 供脚本直接使用
if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 2 and sys.argv[1] == "selftest":
        print("=== kb_core 自检 ===")
        n = add_text("RAG 是把文档分块后向量化入库，提问时先检索最相关片段再交给大模型生成答案。", source="selftest")
        print(f"写入块数: {n}")
        hits = search("RAG 的原理是什么", top_k=2)
        for h in hits:
            print(f"  [距离 {h['distance']}] {h['text'][:40]}... (来源 {h['source']})")
        print(f"库内总数: {count()}")
        close_client()
        print("自检完成")
