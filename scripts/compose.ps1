param([Parameter(ValueFromRemainingArguments=$true)][string[]]$ComposeArgs)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
. "$PSScriptRoot/environment.ps1"
Invoke-ProjectCheckpoint docker-compose before-heavy
docker compose @ComposeArgs
$composeExit = $LASTEXITCODE
Invoke-ProjectCheckpoint docker-compose after-heavy
exit $composeExit
