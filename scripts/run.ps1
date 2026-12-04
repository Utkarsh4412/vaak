param([Parameter(ValueFromRemainingArguments=$true)][string[]]$AgentArgs)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
. "$PSScriptRoot/environment.ps1"
if (Test-Path -LiteralPath '.venv/Scripts/python.exe') {
    & '.venv/Scripts/python.exe' -m vaak.runtime native-setup before-heavy
} else {
    if ([IO.DriveInfo]::new('C').AvailableFreeSpace -lt 5000000000 -or [IO.DriveInfo]::new('D').AvailableFreeSpace -lt 10000000000) {
        throw 'Disk guard reached'
    }
}
uv sync --frozen --inexact
$setupExit = $LASTEXITCODE
if (Test-Path -LiteralPath '.venv/Scripts/python.exe') {
    & '.venv/Scripts/python.exe' -m vaak.runtime native-setup after-heavy
}
if ($setupExit -ne 0) { exit $setupExit }
& '.venv/Scripts/python.exe' -m vaak.cli --prepare @AgentArgs
exit $LASTEXITCODE
