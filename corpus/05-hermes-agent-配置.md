# Hermes Agent 配置指南

## Hermes 是什么

Hermes Agent 是 Nous Research 开源的多智能体编排框架，支持工具调用、插件扩展、多平台接入。它把大模型、工具、记忆、权限控制组织成一个可编程的智能体运行时。Hermes 支持通过 OpenAI 兼容接口接入任意本地模型，配合 Ollama 可以在完全离线的环境运行。Hermes 的名字来自希腊神话中的信使神赫尔墨斯，寓意它是连接大模型与外部世界的信使。它支持接入 Slack、Telegram、Discord 等平台，也可以作为命令行工具或本地服务使用，是研究社区常用的智能体框架之一。

## 安装方式

Hermes 提供官方一键安装脚本，Windows 下用 PowerShell 执行 install.ps1。脚本会自动安装 Python 运行时、拉取 Hermes 源码、创建虚拟环境、安装全部依赖。安装产物包括：源码目录、虚拟环境、可执行文件（hermes.exe）。Windows 下安装位置由 HERMES_HOME 环境变量控制。安装过程中如果网络受限（比如无法访问 GitHub），可以把脚本里的下载地址替换为国内镜像，把 Python 包源替换为清华 PyPI。安装完成后运行 hermes --version 验证，再运行 hermes setup 完成初始化配置。

## 接入本地模型的配置

Hermes 使用 config.yaml 保存配置。把 provider 设置为 custom，base_url 指向 Ollama 的 OpenAI 兼容端点 http://localhost:11434/v1，default 设为要使用的模型名。Hermes 对模型的上下文长度有硬性要求：小于 64000 的模型会拒绝启动，因此需要在 config 里同时指定 ollama_num_ctx 和 context_length，例如 65536。这意味着选模型时不仅要看权重大小，还要考虑 64K 上下文占用的 KV 缓存内存。配置文件中还可以设置默认温度、最大生成长度、是否允许工具调用等参数。修改配置后重启 Hermes 生效。

## 命令行使用方式

Hermes 提供交互式终端 hermes chat 和单次问答 hermes chat -q 问题 --oneshot。配置正确后，问答会通过本地 Ollama 完成，全程不访问外网。Hermes 会维护会话历史，/new 开启新会话，/reset 重置当前会话。交互模式下支持多轮对话，模型可以自主调用工具（如执行命令、读写文件、搜索知识库），然后把工具结果融入回答。单次问答模式适合脚本化调用和自动化测试。会话历史默认保存在 HERMES_HOME 下的 sessions 目录，可以导出为 JSON 或 Markdown。调试时用 --verbose 参数可以看到完整的请求响应细节。

## 工具调用与插件

Hermes 的核心能力是工具调用。内置工具集包括：terminal（执行命令）、read_file / write_file（读写文件）、web_search（联网搜索）、web_fetch（抓取网页）等。模型在回答过程中根据问题自主决定调用哪些工具、传什么参数，工具结果返回后再继续推理。第三方能力通过插件系统扩展：插件放在 HERMES_HOME/plugins 目录，注册新工具。插件注册的工具与内置工具对模型同等可见，模型可以自主调用。开发自定义工具（比如检索本地知识库）是 Hermes 最常见的扩展方式。

## 日志排查

Hermes 的日志写在 HERMES_HOME 目录下的 logs 子目录，默认文件是 agent.log。配置错误、模型加载失败、工具调用异常都会记录在日志里。排查问题时先看日志尾部，多数启动失败都能在日志中找到明确原因。常见问题包括：模型上下文长度不足（日志提示 minimum context length）、base_url 配置错误（连接拒绝）、模型名不存在（404）、插件加载失败（插件被静默禁用）。日志会记录每次 API 请求的状态码和耗时，网络类问题一眼可见。日志文件按天滚动，长期运行也不会无限膨胀。

## Windows 下的注意事项

Windows 上运行 Hermes 有几个特殊点。一是路径分隔符要用反斜杠或原始字符串，插件代码里读写文件时注意。二是 PowerShell 执行脚本前可能需要设置执行策略 Set-ExecutionPolicy -Scope Process Bypass。三是杀毒软件可能拦截脚本下载可执行文件，需要添加信任。四是中文路径和中文文件名要确认编码正确，Python 3 默认 UTF-8 通常没问题。五是 Ollama 服务要在 Hermes 启动前先运行，否则首次请求会连接失败。