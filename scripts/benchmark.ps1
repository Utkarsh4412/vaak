param([Parameter(ValueFromRemainingArguments=$true)][string[]]$BenchmarkArgs)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
. "$PSScriptRoot/environment.ps1"
& '.venv/Scripts/python.exe' -m vaak.runtime benchmark-setup before-heavy
uv sync --frozen --group benchmark
$setupExit = $LASTEXITCODE
& '.venv/Scripts/python.exe' -m vaak.runtime benchmark-setup after-heavy
if ($setupExit -ne 0) { exit $setupExit }
& '.venv/Scripts/python.exe' 'benchmarks/run_latency.py' @BenchmarkArgs
exit $LASTEXITCODE
