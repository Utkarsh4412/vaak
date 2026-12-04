param(
    [ValidateSet('latency','languages','load','barge-in','robustness','offline','paired')]
    [string]$Suite = 'latency',
    [Parameter(ValueFromRemainingArguments=$true)][string[]]$BenchmarkArgs
)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
. "$PSScriptRoot/environment.ps1"
& '.venv/Scripts/python.exe' -m vaak.runtime benchmark-setup before-heavy
uv sync --frozen --group benchmark
$setupExit = $LASTEXITCODE
& '.venv/Scripts/python.exe' -m vaak.runtime benchmark-setup after-heavy
if ($setupExit -ne 0) { exit $setupExit }
$modules = @{
    'latency' = 'benchmarks.run_latency'
    'languages' = 'benchmarks.evaluate_languages'
    'load' = 'benchmarks.run_load'
    'barge-in' = 'benchmarks.run_barge_in'
    'robustness' = 'benchmarks.run_robustness'
    'offline' = 'benchmarks.run_offline'
    'paired' = 'benchmarks.run_paired_latency'
}
& '.venv/Scripts/python.exe' -m $modules[$Suite] @BenchmarkArgs
exit $LASTEXITCODE
