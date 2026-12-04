function Invoke-ProjectCheckpoint {
    param([string]$Step, [string]$Boundary)
    $python = Join-Path $projectRoot '.venv/Scripts/python.exe'
    if (Test-Path -LiteralPath $python) {
        & $python -m vaak.runtime $Step $Boundary
        if ($LASTEXITCODE -ne 0) { throw "Disk checkpoint failed: $Step $Boundary" }
        return
    }

    # A fresh checkout must log and guard dependency installation without Python.
    function Measure-ProjectFolder {
        param([string]$Folder)
        [long]$bytes = 0
        [long]$errors = 0
        try {
            $item = Get-Item -LiteralPath $Folder -Force -ErrorAction Stop
            if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { return @(0L, 0L) }
            foreach ($entry in [IO.Directory]::EnumerateFileSystemEntries($Folder)) {
                try {
                    $attributes = [IO.File]::GetAttributes($entry)
                    if ($attributes -band [IO.FileAttributes]::ReparsePoint) { continue }
                    if ($attributes -band [IO.FileAttributes]::Directory) {
                        $child = Measure-ProjectFolder $entry
                        $bytes += $child[0]
                        $errors += $child[1]
                    } else { $bytes += [IO.FileInfo]::new($entry).Length }
                } catch { $errors++ }
            }
        } catch { $errors++ }
        return @($bytes, $errors)
    }

    $log = Join-Path $projectRoot 'results/free-space.jsonl'
    $previous = $null
    if (Test-Path -LiteralPath $log) {
        foreach ($line in [IO.File]::ReadLines($log)) {
            $candidate = $line | ConvertFrom-Json
            if ($null -ne $candidate.free_bytes.C) { $previous = $candidate }
        }
    }
    $free = @{ C = [IO.DriveInfo]::new('C').AvailableFreeSpace; D = [IO.DriveInfo]::new('D').AvailableFreeSpace }
    $folders = @{}
    $failures = @{}
    foreach ($relative in @('.cache', '.codex', '.ollama', 'AppData/Local/Temp', 'AppData/Local/uv/cache', 'AppData/Local/pip/Cache', 'AppData/Local/npm-cache', 'AppData/Local/Docker')) {
        $folder = Join-Path $env:USERPROFILE $relative
        $size = Measure-ProjectFolder $folder
        $folders[$folder] = $size[0]
        $failures[$folder] = $size[1]
    }
    $growth = @()
    if ($free.C -lt 8000000000 -and $null -ne $previous) {
        foreach ($name in $folders.Keys) {
            $old = $previous.folder_bytes.PSObject.Properties[$name]
            if ($null -ne $old -and $folders[$name] -gt $old.Value) {
                $growth += @{ path = $name; growth_bytes = $folders[$name] - $old.Value }
            }
        }
        $growth = @($growth | Sort-Object { $_.growth_bytes } -Descending)
    }
    $revision = & git -C $projectRoot rev-parse HEAD 2>$null
    if ($LASTEXITCODE -ne 0) { $revision = $null }
    $record = @{ date = [DateTime]::UtcNow.ToString('o'); step = $Step; boundary = $Boundary; commit = $revision; free_bytes = $free; folder_bytes = $folders; scan_errors = $failures; C_below_8GB = ($free.C -lt 8000000000); growing_C_folders = $growth; method = 'PowerShell bootstrap: logical lengths, reparse points skipped; growth relative to previous host boundary' }
    [IO.Directory]::CreateDirectory((Split-Path $log -Parent)) | Out-Null
    [IO.File]::AppendAllText($log, (($record | ConvertTo-Json -Compress -Depth 8) + "`n"), [Text.UTF8Encoding]::new($false))
    Write-Host "$Step $Boundary`: C: $($free.C) bytes free, D: $($free.D) bytes free"
    if ($record.C_below_8GB) { Write-Host "C: below 8 GB. Measured growing folders: $($growth | ConvertTo-Json -Compress)" }
    if ($free.C -lt 5000000000 -or $free.D -lt 10000000000) { throw 'Disk guard reached' }
}
