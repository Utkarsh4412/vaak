param([Parameter(ValueFromRemainingArguments=$true)][string[]]$AgentArgs)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
foreach ($letter in 'C', 'D') {
    $minimum = if ($letter -eq 'C') { 5GB } else { 10GB }
    if ([IO.DriveInfo]::new($letter).AvailableFreeSpace -lt $minimum) {
        throw "Disk guard reached on $letter. Free space is required before startup."
    }
}
$runtime = Join-Path (Get-Location) 'docs/runtime'
foreach ($name in 'hf', 'cache', 'temp') {
    New-Item -ItemType Directory -Force (Join-Path $runtime $name) | Out-Null
}
$env:HF_HOME = Join-Path $runtime 'hf'
$env:XDG_CACHE_HOME = Join-Path $runtime 'cache'
$env:UV_CACHE_DIR = $env:XDG_CACHE_HOME
$env:TEMP = Join-Path $runtime 'temp'
$env:TMP = $env:TEMP
$env:GRADIO_ANALYTICS_ENABLED = 'False'
uv sync --frozen --offline
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& '.venv/Scripts/python.exe' -m vaak.cli @AgentArgs
exit $LASTEXITCODE
