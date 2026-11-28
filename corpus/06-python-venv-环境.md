# Python 虚拟环境与依赖管理

## 为什么需要虚拟环境

Python 项目依赖的第三方库版本可能互相冲突：项目 A 需要 requests 2.x，项目 B 需要 1.x，装到同一个 Python 里就会互相覆盖。虚拟环境为每个项目创建独立的包目录，互不干扰，是 Python 工程化的基本实践。除了版本冲突，虚拟环境还带来三个好处：一是环境可复现，把依赖列表记录下来，任何机器上都能装出一样的运行环境；二是权限安全，不需要系统管理员权限就能安装包；三是卸载干净，删掉虚拟环境目录就完全移除，不留垃圾。

## venv 的创建与使用

Python 自带的 venv 模块即可创建虚拟环境：python -m venv venv 在当前目录创建 venv 文件夹，里面有独立的 Python 解释器、pip 和包目录。Windows 下激活命令是 venv\Scripts\activate，激活后命令行前缀会显示环境名。脚本直接调用 venv\Scripts\python.exe 也可以不激活环境就使用。venv 目录结构：Scripts 下有 python.exe 和 pip.exe，Lib\site-packages 存放已安装的第三方包，pyvenv.cfg 记录基础 Python 的路径和版本。激活的本质是修改 PATH 环境变量，让命令行优先找到 venv 里的 python 和 pip。

## 用 uv 管理依赖

uv 是一个极快的 Python 包管理器，用 Rust 编写，安装依赖速度比 pip 快一个数量级。uv pip install 包名 可以安装到指定环境，配合 -i 参数指定镜像源。在无法访问官方 PyPI 的环境里，常用清华镜像 https://pypi.tuna.tsinghua.edu.cn/simple。uv 还负责下载和管理 Python 解释器本身，是离线部署场景的好帮手。uv 的加速原理包括并行下载、全局缓存、智能增量：重复安装同一个包直接从缓存复制，不重新下载。uv pip 命令与 pip 兼容，pip install 的常用参数在 uv pip 里都有对应。

## requirements 与依赖锁定

项目依赖建议用 requirements.txt 记录。简单的写法是每行一个包名加版本号，例如 sentence-transformers==6.1.0。生产环境建议锁定传递依赖的精确版本，用 pip freeze 或 uv pip compile 生成完整的锁定文件。锁定版本保证「今天能跑，明年也能跑」，避免上游更新破坏兼容性。升级依赖时逐个升级并回归测试，不要一次性全部升级。依赖管理还有一个重要原则：能用小包不用大包，能少装就少装，每个依赖都是攻击面和维护成本。

## 依赖安装的常见坑

一是源不通，官方 PyPI 在国内经常超时，要换成镜像源。二是 Python 版本不匹配，有些包只支持特定版本，安装时注意看包文档要求的 Python 版本范围。三是包名混淆，例如安装向量库时 pymilvus[milvus_lite] 这种带 extra 的写法在某些源下解析失败，需要分别安装 pymilvus 和 milvus-lite 两个包。四是编译型包缺编译器，部分包需要本地编译，Windows 下容易报错，解决办法是安装预编译的 wheel 版本。五是版本冲突，两个包依赖同一个包的不同版本，用 uv 的解析器一般能自动处理，必要时手动指定兼容版本。