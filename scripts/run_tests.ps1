# 运行全部单元测试（纯离线，不需要启动服务）
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

function Find-Python {
    if ($env:KB_PYTHON -and (Test-Path $env:KB_PYTHON)) { return $env:KB_PYTHON }
    $venv = Join-Path $root ".venv\Scripts\python.exe"
    if (Test-Path $venv) { return $venv }
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    throw "找不到 Python。请创建虚拟环境或设置 KB_PYTHON。"
}

Push-Location $root
try {
    & (Find-Python) -X utf8 -m unittest discover -s tests -v
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally { Pop-Location }
