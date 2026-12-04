param([Parameter(ValueFromRemainingArguments=$true)][string[]]$ComposeArgs)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
. "$PSScriptRoot/environment.ps1"
& '.venv/Scripts/python.exe' -m vaak.runtime docker-compose before-heavy
docker compose @ComposeArgs
$composeExit = $LASTEXITCODE
& '.venv/Scripts/python.exe' -m vaak.runtime docker-compose after-heavy
exit $composeExit
