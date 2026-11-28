# 单进程镜像：本服务独占 Milvus Lite 文件锁，不要起多副本
FROM python:3.11-slim

# 离线部署时把 HF 缓存和知识库挂进来即可，镜像本身不含模型权重
ENV PYTHONUNBUFFERED=1 \
    KB_DIR=/data/kb \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    KBWEB_OPEN=0

WORKDIR /app

# 先装依赖，利用层缓存；torch 很大，构建需要一次联网
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# /data/kb 里放 kb.db（Milvus Lite）与 docs/；路径必须是纯英文，
# Milvus Lite 的 faiss 索引用 ANSI 路径打开 .idx，中文路径会直接打不开
VOLUME ["/data/kb"]

EXPOSE 8770

HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8770/api/status', timeout=4).status==200 else 1)"

CMD ["python", "-X", "utf8", "server.py"]
