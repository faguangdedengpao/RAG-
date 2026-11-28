# 跑评测（服务需先启动）。参数直接透传给 eval/run_eval.py
# 例：.\scripts\run_eval.ps1                      # 4 种配置，纯检索指标（约 2 分钟）
#     .\scripts\run_eval.ps1 -WithAnswers        # 加端到端生成指标（慢，约 8 分钟）
#     .\scripts\run_eval.ps1 -Limit 10           # 先跑 10 题冒烟
param(
    [switch]$WithAnswers,
    [string[]]$Configs = @(),
    [int]$Limit = 0
)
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

$argsList = @("eval\run_eval.py")
if ($WithAnswers) { $argsList += "--with-answers" }
if ($Configs.Count -gt 0) { $argsList += @("--configs") + $Configs }
if ($Limit -gt 0) { $argsList += @("--limit", "$Limit") }

Push-Location $root
try { & (Find-Python) -X utf8 @argsList } finally { Pop-Location }
