$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
$settings = Get-Content -LiteralPath (Join-Path $projectRoot 'vaak/runtime_paths.json') -Raw | ConvertFrom-Json
foreach ($entry in $settings.PSObject.Properties) {
    if (![IO.Path]::GetFullPath($entry.Value).StartsWith('D:\', [StringComparison]::OrdinalIgnoreCase)) {
        throw 'Project storage must be on D:'
    }
    New-Item -ItemType Directory -Force $entry.Value | Out-Null
    [Environment]::SetEnvironmentVariable($entry.Name, $entry.Value, 'Process')
}
$env:GRADIO_ANALYTICS_ENABLED = 'False'
$env:NO_PROXY = 'localhost,127.0.0.1'
$env:PYTHONIOENCODING = 'utf-8'
. "$PSScriptRoot/check-space.ps1"
