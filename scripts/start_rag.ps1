# 启动本机服务（开发/演示用）
#
# 用法：
#   .\scripts\start_rag.ps1                     # 用仓库下的 kb-data/
#   .\scripts\start_rag.ps1 -Port 8780
#   .\scripts\start_rag.ps1 -AsciiTemp          # 仓库路径含中文时，把库拷到 %TEMP% 再启动
#                                               #（Milvus Lite 的 faiss 用 ANSI 路径打开 .idx，中文会失败）
param(
    [int]$Port = 8770,
    [string]$KbDir = "",
    [switch]$AsciiTemp
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

function Find-Python {
    if ($env:KB_PYTHON -and (Test-Path $env:KB_PYTHON)) { return $env:KB_PYTHON }
    $venv = Join-Path $root ".venv\Scripts\python.exe"
    if (Test-Path $venv) { return $venv }
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    throw "找不到 Python。请创建虚拟环境（python -m venv .venv）或设置 KB_PYTHON 环境变量。"
}

$py = Find-Python

if (-not $KbDir) { $KbDir = Join-Path $root "kb-data" }
if (-not (Test-Path $KbDir)) {
    Write-Error "知识库目录不存在：$KbDir`n先建库：python scripts/init_kb.py"
}

if ($KbDir -notmatch '^[\x00-\x7F]+$' -and -not $AsciiTemp) {
    Write-Warning "库路径含非 ASCII 字符，Milvus Lite 很可能打不开：$KbDir`n改用： .\scripts\start_rag.ps1 -AsciiTemp"
}

if ($AsciiTemp) {
    $tmp = Join-Path $env:TEMP "kb-rag-data"
    if (Test-Path $tmp) { Remove-Item $tmp -Recurse -Force }
    New-Item -ItemType Directory -Path $tmp | Out-Null
    Copy-Item (Join-Path $KbDir "kb.db") (Join-Path $tmp "kb.db") -Recurse -Force -ErrorAction SilentlyContinue
    Remove-Item (Join-Path $tmp "kb.db\LOCK") -Force -ErrorAction SilentlyContinue
    Write-Host "已把库复制到纯英文路径：$tmp"
    $KbDir = $tmp
}

$env:KB_DIR = $KbDir
$env:KBWEB_PORT = "$Port"
$env:KBWEB_OPEN = "0"

Write-Host "知识库：$KbDir"
Write-Host "启动：http://127.0.0.1:$Port   （Ctrl+C 停止，Milvus 锁会自动释放）"
& $py -X utf8 (Join-Path $root "server.py")
