param(
    [int]$Port = 8000,
    [switch]$Restart
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ArtifactRoot = Join-Path $Root "artifacts\mobile_api"
$TokenPath = Join-Path $ArtifactRoot "mobile_api_token.txt"
$ServerPidPath = Join-Path $ArtifactRoot "mobile_api_server.pid"
$TunnelPidPath = Join-Path $ArtifactRoot "mobile_api_tunnel.pid"
$ServerLog = Join-Path $ArtifactRoot "mobile_api_server.log"
$ServerErr = Join-Path $ArtifactRoot "mobile_api_server.err.log"
$TunnelLog = Join-Path $ArtifactRoot "mobile_api_tunnel.log"
$TunnelErr = Join-Path $ArtifactRoot "mobile_api_tunnel.err.log"
$EndpointPath = Join-Path $ArtifactRoot "public_endpoint.json"

New-Item -ItemType Directory -Force -Path $ArtifactRoot | Out-Null

function Stop-RecordedProcess {
    param([string]$PidPath)
    if (-not (Test-Path $PidPath)) {
        return
    }
    $RecordedPid = (Get-Content $PidPath -Raw).Trim()
    if (-not $RecordedPid) {
        Remove-Item -Force $PidPath
        return
    }
    $Existing = Get-Process -Id ([int]$RecordedPid) -ErrorAction SilentlyContinue
    if ($Existing) {
        Stop-Process -Id $Existing.Id -Force
    }
    Remove-Item -Force $PidPath
}

function Test-RecordedProcess {
    param([string]$PidPath)
    if (-not (Test-Path $PidPath)) {
        return $false
    }
    $RecordedPid = (Get-Content $PidPath -Raw).Trim()
    if (-not $RecordedPid) {
        return $false
    }
    return [bool](Get-Process -Id ([int]$RecordedPid) -ErrorAction SilentlyContinue)
}

function New-ApiToken {
    $Bytes = New-Object byte[] 32
    $Rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    try {
        $Rng.GetBytes($Bytes)
    }
    finally {
        $Rng.Dispose()
    }
    return -join ($Bytes | ForEach-Object { $_.ToString("x2") })
}

if ($Restart) {
    Stop-RecordedProcess -PidPath $ServerPidPath
    Stop-RecordedProcess -PidPath $TunnelPidPath
}

if (-not (Test-Path $TokenPath)) {
    Set-Content -Path $TokenPath -Value (New-ApiToken) -NoNewline -Encoding ASCII
}
$Token = (Get-Content $TokenPath -Raw).Trim()
if ($Token.Length -lt 16) {
    throw "Token too short in $TokenPath. Delete the file and rerun this script."
}

if (-not (Test-RecordedProcess -PidPath $ServerPidPath)) {
    $Python = Join-Path $Root ".venv\Scripts\python.exe"
    if (-not (Test-Path $Python)) {
        throw "Python venv not found: $Python"
    }
    $ServerCommand = @"
`$env:MOBILE_API_TOKEN = '$Token'
Set-Location '$Root'
& '$Python' 'scripts\serve-mobile-api.py' --config 'configs/runtime.yaml' --host '0.0.0.0' --port $Port
"@
    $ServerProcess = Start-Process `
        -FilePath "powershell.exe" `
        -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", $ServerCommand) `
        -RedirectStandardOutput $ServerLog `
        -RedirectStandardError $ServerErr `
        -WindowStyle Hidden `
        -PassThru
    Set-Content -Path $ServerPidPath -Value $ServerProcess.Id -NoNewline -Encoding ASCII
}

$Cloudflared = Get-Command cloudflared -ErrorAction SilentlyContinue
if (-not $Cloudflared) {
    throw "cloudflared is not installed. Install Cloudflare cloudflared or use a different HTTPS tunnel."
}

if (-not (Test-RecordedProcess -PidPath $TunnelPidPath)) {
    Set-Content -Path $TunnelLog -Value "" -Encoding UTF8
    Set-Content -Path $TunnelErr -Value "" -Encoding UTF8
    $TunnelProcess = Start-Process `
        -FilePath $Cloudflared.Source `
        -ArgumentList @("tunnel", "--url", "http://127.0.0.1:$Port", "--no-autoupdate") `
        -RedirectStandardOutput $TunnelLog `
        -RedirectStandardError $TunnelErr `
        -WindowStyle Hidden `
        -PassThru
    Set-Content -Path $TunnelPidPath -Value $TunnelProcess.Id -NoNewline -Encoding ASCII
}

$PublicBase = $null
for ($Attempt = 0; $Attempt -lt 30; $Attempt++) {
    Start-Sleep -Seconds 1
    $CombinedLog = ""
    if (Test-Path $TunnelLog) {
        $CombinedLog += Get-Content $TunnelLog -Raw
    }
    if (Test-Path $TunnelErr) {
        $CombinedLog += "`n" + (Get-Content $TunnelErr -Raw)
    }
    $Match = [regex]::Match($CombinedLog, "https://[-a-zA-Z0-9.]+\.trycloudflare\.com")
    if ($Match.Success) {
        $PublicBase = $Match.Value.TrimEnd("/")
        break
    }
}

if (-not $PublicBase) {
    throw "Public tunnel URL could not be detected. Check $TunnelLog and $TunnelErr."
}

$Endpoint = [ordered]@{
    rest_api_base = "$PublicBase/api/v1"
    websocket_url = ($PublicBase -replace "^https://", "wss://") + "/ws/events"
    token_file = $TokenPath
    server_pid_file = $ServerPidPath
    tunnel_pid_file = $TunnelPidPath
    server_log = $ServerLog
    tunnel_log = $TunnelLog
}
$Endpoint | ConvertTo-Json | Set-Content -Path $EndpointPath -Encoding UTF8

Write-Host "REST API base: $($Endpoint.rest_api_base)"
Write-Host "WebSocket URL: $($Endpoint.websocket_url)"
Write-Host "API token file: $TokenPath"
Write-Host "Endpoint manifest: $EndpointPath"
