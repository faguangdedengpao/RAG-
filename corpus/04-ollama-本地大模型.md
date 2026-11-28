# Ollama 本地大模型部署

## Ollama 是什么

Ollama 是一个本地大模型运行工具，支持 Windows、macOS、Linux。它把模型下载、量化、加载、推理封装成简单的命令：ollama pull 拉取模型，ollama run 交互式对话，ollama list 查看已安装模型。Ollama 内置 OpenAI 兼容的 HTTP API，默认监听 localhost:11434，任何支持 OpenAI 接口的程序都可以直接接入。Ollama 的前身是 llama.cpp 的生态工具，它把 GGUF 格式的量化模型管理得极其顺手：一条命令下载、一条命令运行、内置 Web 界面。对个人用户来说，Ollama 是把大模型「变成本地服务」的最短路径。

## 安装与基本命令

Ollama 的安装很简单，Windows 下运行官方安装包即可。安装后会自动注册为系统服务，开机自启，并设置好 PATH。常用命令包括：ollama list 查看本地模型列表，ollama pull 模型名 下载模型，ollama run 模型名 进入交互对话，ollama serve 手动启动服务，ollama stop 模型名 释放模型占用的内存，ollama rm 模型名 删除模型。模型列表会显示名称、大小、修改时间三列。运行中的模型可以通过 ollama ps 查看，包括模型名、大小、上下文长度等运行时信息。这些命令是排查本地模型问题的第一站。

## 模型存储位置

Ollama 默认把模型放在用户主目录下的 .ollama/models 里。如果磁盘空间不足，可以通过环境变量 OLLAMA_MODELS 指定新的存储目录，例如设置为 D:\modle，然后在服务运行时生效。Windows 下设置用户级环境变量后需要重启 Ollama 服务才会生效。模型文件以 GGUF 格式存储，每个模型一个目录，包含 blobs 子目录（实际权重文件）和 manifests 子目录（模型元信息）。手动从第三方源下载 GGUF 文件导入 Ollama 也是可行的：写好 Modelfile（指定 FROM 为本地 gguf 路径、num_ctx 等参数），运行 ollama create 模型名 -f Modelfile 即可完成导入。

## 模型量化与体积

大模型权重通常用 16 位浮点数保存，体积很大。量化技术把权重压缩到 8 位（Q8）或 4 位（Q4），体积缩小到原来的四分之一到八分之一，推理时略微损失精度但显著降低内存需求。例如 Qwen3 系列的 1.7B 模型 Q8 量化后约 1.8GB，4B 模型 Q4 量化后约 2.5GB。选择模型要看本机内存，模型权重加上上下文 KV 缓存不能超过可用内存。量化等级的选择是质量和资源的权衡：Q8 质量接近原始模型，适合内存稍宽裕的机器；Q4 更省内存，质量损失在多数任务上不明显。GGUF 文件命名里的 Q4_K_M、Q8_0 等就是量化等级标记，K_M 表示混合精度量化，质量比纯 Q4 好。

## 上下文长度与 KV 缓存

模型的上下文长度（context length）决定一次对话最多能容纳多少 token。Ollama 通过 Modelfile 里的 num_ctx 参数设置，也可以在运行时通过 ollama_num_ctx 覆盖。上下文越长，KV 缓存占用内存越大：一个 7B 模型在 65536 上下文下缓存可能超过 5GB，因此小内存机器优先选小模型并适当调低上下文长度。KV 缓存是 Transformer 推理时为每个 token 缓存 Key 和 Value 张量产生的内存开销，随上下文长度线性增长，随模型层数和维度平方增长。这也是为什么 4GB 显存加 8GB 内存的机器，跑 7B 模型开 64K 上下文必然内存不足，而 1.7B 模型可以轻松应对。

## 与外部程序集成

Ollama 的 OpenAI 兼容接口是集成利器。接口地址是 http://localhost:11434/v1，模型列表接口 /v1/models，对话接口 /v1/chat/completions。任何用 OpenAI SDK 或 HTTP 调用大模型的程序，只要把 base_url 指向这个地址、把模型名改成 Ollama 里的名字，就能无缝切换到本地模型。工具调用（function calling）也受支持，只要模型本身支持。Ollama 还支持并发请求，多个程序可以同时使用同一个本地服务。排查集成问题时，先 curl 一下 /v1/models 确认服务活着，再 curl /v1/chat/completions 发一条简单消息确认推理正常。