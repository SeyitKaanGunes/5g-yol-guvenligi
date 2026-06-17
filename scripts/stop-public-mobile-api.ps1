Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ArtifactRoot = Join-Path $Root "artifacts\mobile_api"
$PidFiles = @(
    (Join-Path $ArtifactRoot "mobile_api_server.pid"),
    (Join-Path $ArtifactRoot "mobile_api_tunnel.pid"),
    (Join-Path $ArtifactRoot "mobile_api_stable_tunnel.pid")
)

function Stop-ProcessTree {
    param([int]$ProcessId)
    $Children = Get-CimInstance Win32_Process | Where-Object { $_.ParentProcessId -eq $ProcessId }
    foreach ($Child in $Children) {
        Stop-ProcessTree -ProcessId ([int]$Child.ProcessId)
    }
    $Existing = Get-Process -Id $ProcessId -ErrorAction SilentlyContinue
    if ($Existing) {
        Stop-Process -Id $ProcessId -Force
    }
}

foreach ($PidPath in $PidFiles) {
    if (-not (Test-Path $PidPath)) {
        continue
    }
    $RecordedPid = (Get-Content $PidPath -Raw).Trim()
    if ($RecordedPid) {
        $Existing = Get-Process -Id ([int]$RecordedPid) -ErrorAction SilentlyContinue
        if ($Existing) {
            Stop-ProcessTree -ProcessId $Existing.Id
            Write-Host "Stopped process $($Existing.Id)"
        }
    }
    Remove-Item -Force $PidPath
}

Get-CimInstance Win32_Process |
    Where-Object { $_.Name -eq "python.exe" -and $_.CommandLine -match "serve-mobile-api.py" } |
    ForEach-Object {
        Stop-ProcessTree -ProcessId ([int]$_.ProcessId)
        Write-Host "Stopped orphan mobile API process $($_.ProcessId)"
    }

Write-Host "Public mobile API processes stopped."
