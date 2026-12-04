param([Parameter(ValueFromRemainingArguments=$true)][string[]]$AgentArgs)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
. "$PSScriptRoot/environment.ps1"
Invoke-ProjectCheckpoint native-setup before-heavy
uv sync --frozen --inexact
$setupExit = $LASTEXITCODE
Invoke-ProjectCheckpoint native-setup after-heavy
if ($setupExit -ne 0) { exit $setupExit }
& '.venv/Scripts/python.exe' -m vaak.cli --prepare @AgentArgs
exit $LASTEXITCODE
