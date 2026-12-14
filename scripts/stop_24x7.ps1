param(
    [int]$Port = 8080,
    [switch]$StopOllama
)

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$LogDir = Join-Path $ProjectRoot "data\logs"
$PidFile = Join-Path $LogDir "dashboard.pid"

# 1. Stop running bot loop cleanly through Dashboard API
try {
    Invoke-RestMethod -Uri "http://127.0.0.1:$Port/api/runner/stop" -Method POST -ContentType "application/json" -Body "{}" -TimeoutSec 8 | Out-Null
    Write-Output "Stopped bot runner loop."
} catch {
    Write-Output "Dashboard runner was not reachable on port $Port."
}

# 2. Stop Dashboard process
$stoppedDash = $false
if (Test-Path $PidFile) {
    $dashPid = (Get-Content $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
    if ($dashPid -match '^\d+$') {
        $proc = Get-Process -Id ([int]$dashPid) -ErrorAction SilentlyContinue
        if ($proc) {
            Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
            Write-Output "Stopped Dashboard (PID $($proc.Id))."
            $stoppedDash = $true
        }
    }
    Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
}
if (-not $stoppedDash) {
    $tcp = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    if ($tcp) {
        $pidOnPort = $tcp[0].OwningProcess
        $proc = Get-Process -Id $pidOnPort -ErrorAction SilentlyContinue
        if ($proc -and $proc.ProcessName -like "python*") {
            Stop-Process -Id $pidOnPort -Force -ErrorAction SilentlyContinue
            Write-Output "Stopped Dashboard listening on port $Port (PID $pidOnPort)."
        }
    }
}

# 3. Optionally stop Ollama
if ($StopOllama) {
    Get-Process ollama -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Write-Output "Stopped Ollama."
}
