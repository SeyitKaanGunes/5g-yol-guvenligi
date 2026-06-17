param(
    [int]$Port = 8000,
    [string]$Hostname = "trafik-api.alperenaydin.site",
    [string]$TunnelName = "trafik-yz-mobile-api",
    [switch]$Restart
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ArtifactRoot = Join-Path $Root "artifacts\mobile_api"
$TokenPath = Join-Path $ArtifactRoot "mobile_api_token.txt"
$ServerPidPath = Join-Path $ArtifactRoot "mobile_api_server.pid"
$TunnelPidPath = Join-Path $ArtifactRoot "mobile_api_stable_tunnel.pid"
$ServerLog = Join-Path $ArtifactRoot "mobile_api_server.log"
$ServerErr = Join-Path $ArtifactRoot "mobile_api_server.err.log"
$TunnelLog = Join-Path $ArtifactRoot "mobile_api_stable_tunnel.log"
$TunnelErr = Join-Path $ArtifactRoot "mobile_api_stable_tunnel.err.log"
$EndpointPath = Join-Path $ArtifactRoot "stable_endpoint.json"
$ConfigPath = Join-Path $ArtifactRoot "cloudflared-stable-tunnel.yml"

New-Item -ItemType Directory -Force -Path $ArtifactRoot | Out-Null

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

function Stop-RecordedProcess {
    param([string]$PidPath)
    if (-not (Test-Path $PidPath)) {
        return
    }
    $RecordedPid = (Get-Content $PidPath -Raw).Trim()
    if ($RecordedPid) {
        $Existing = Get-Process -Id ([int]$RecordedPid) -ErrorAction SilentlyContinue
        if ($Existing) {
            Stop-ProcessTree -ProcessId $Existing.Id
        }
    }
    Remove-Item -Force $PidPath
}

function Stop-MobileApiServerProcesses {
    Get-CimInstance Win32_Process |
        Where-Object { $_.Name -eq "python.exe" -and $_.CommandLine -match "serve-mobile-api.py" } |
        ForEach-Object { Stop-ProcessTree -ProcessId ([int]$_.ProcessId) }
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
    Stop-RecordedProcess -PidPath $TunnelPidPath
    Stop-RecordedProcess -PidPath $ServerPidPath
    Stop-MobileApiServerProcesses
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
    throw "cloudflared is not installed."
}

$PreviousNativePreference = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$TunnelList = & $Cloudflared.Source tunnel list 2>&1 | Out-String
$ErrorActionPreference = $PreviousNativePreference
$TunnelLine = ($TunnelList -split "`r?`n") | Where-Object { $_ -match "\s$([regex]::Escape($TunnelName))\s" } | Select-Object -First 1
$TunnelIdMatch = [regex]::Match([string]$TunnelLine, "[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
if (-not $TunnelIdMatch.Success) {
    throw "Could not resolve Cloudflare tunnel id for $TunnelName. Run: cloudflared tunnel create $TunnelName"
}
$TunnelId = $TunnelIdMatch.Value
$CredentialsPath = Join-Path $env:USERPROFILE ".cloudflared\$TunnelId.json"
if (-not (Test-Path $CredentialsPath)) {
    throw "Tunnel credentials not found: $CredentialsPath"
}

@"
tunnel: $TunnelId
credentials-file: $CredentialsPath

ingress:
  - hostname: $Hostname
    service: http://127.0.0.1:$Port
  - service: http_status:404
"@ | Set-Content -Path $ConfigPath -Encoding ASCII

if (-not (Test-RecordedProcess -PidPath $TunnelPidPath)) {
    Set-Content -Path $TunnelLog -Value "" -Encoding UTF8
    Set-Content -Path $TunnelErr -Value "" -Encoding UTF8
    $TunnelProcess = Start-Process `
        -FilePath $Cloudflared.Source `
        -ArgumentList @("tunnel", "--config", $ConfigPath, "run", $TunnelName) `
        -RedirectStandardOutput $TunnelLog `
        -RedirectStandardError $TunnelErr `
        -WindowStyle Hidden `
        -PassThru
    Set-Content -Path $TunnelPidPath -Value $TunnelProcess.Id -NoNewline -Encoding ASCII
}

$Endpoint = [ordered]@{
    rest_api_base = "https://$Hostname/api/v1"
    websocket_url = "wss://$Hostname/ws/events"
    token_file = $TokenPath
    server_pid_file = $ServerPidPath
    tunnel_pid_file = $TunnelPidPath
    server_log = $ServerLog
    tunnel_log = $TunnelLog
    cloudflared_config = $ConfigPath
    tunnel_name = $TunnelName
    tunnel_id = $TunnelId
}
$Endpoint | ConvertTo-Json | Set-Content -Path $EndpointPath -Encoding UTF8

Write-Host "REST API base: $($Endpoint.rest_api_base)"
Write-Host "WebSocket URL: $($Endpoint.websocket_url)"
Write-Host "API token file: $TokenPath"
Write-Host "Endpoint manifest: $EndpointPath"
