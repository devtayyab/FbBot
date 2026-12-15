param(
    [int]$Count = 3,
    [int]$Workers = 1,
    [int]$Minutes = 20,
    [int]$Port = 8080,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$LogDir = Join-Path $ProjectRoot "data\logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$LauncherLog = Join-Path $LogDir "launcher.log"

function Write-LauncherLog([string]$Message) {
    $line = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $Message"
    Add-Content -Path $LauncherLog -Value $line -Encoding UTF8
    Write-Output $line
}

function Test-Ollama {
    try {
        Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 2 | Out-Null
        return $true
    } catch {
        return $false
    }
}

function Test-Dashboard {
    try {
        Invoke-RestMethod -Uri "http://127.0.0.1:$Port/api/overview" -TimeoutSec 2 | Out-Null
        return $true
    } catch {
        return $false
    }
}

# 1. Start Ollama if not already running
if (-not (Test-Ollama)) {
    $ollamaCmd = Get-Command ollama -ErrorAction SilentlyContinue
    $ollamaExe = if ($ollamaCmd) { $ollamaCmd.Source } else { Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe" }
    if (-not (Test-Path $ollamaExe)) {
        Write-LauncherLog "ERROR: ollama.exe not found at $ollamaExe"
        exit 1
    }
    $env:OLLAMA_MODELS = Join-Path $env:USERPROFILE ".ollama\models"
    $ollamaOut = Join-Path $LogDir "ollama.log"
    $ollamaErr = Join-Path $LogDir "ollama.err.log"
    Write-LauncherLog "Starting Ollama ($ollamaExe)..."
    Start-Process -FilePath $ollamaExe -ArgumentList "serve" `
        -RedirectStandardOutput $ollamaOut -RedirectStandardError $ollamaErr `
        -WindowStyle Hidden | Out-Null

    $ready = $false
    for ($i = 0; $i -lt 20; $i++) {
        Start-Sleep -Seconds 1
        if (Test-Ollama) { $ready = $true; break }
    }
    if (-not $ready) {
        Write-LauncherLog "ERROR: Ollama did not become ready on port 11434."
        exit 1
    }
    Write-LauncherLog "Ollama is ready on http://127.0.0.1:11434"
} else {
    Write-LauncherLog "Ollama is already running."
}

# 2. Start Dashboard server if not already running
if (-not (Test-Dashboard)) {
    $venvPy = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
    $pythonExe = if (Test-Path $venvPy) { $venvPy } else { (Get-Command python -ErrorAction Stop).Source }
    $dashOut = Join-Path $LogDir "dashboard.log"
    $dashErr = Join-Path $LogDir "dashboard.err.log"
    $env:PYTHONUTF8 = "1"
    $env:PYTHONIOENCODING = "utf-8"
    $env:PYTHONUNBUFFERED = "1"

    Write-LauncherLog "Starting Dashboard on http://127.0.0.1:$Port..."
    $proc = Start-Process -FilePath $pythonExe `
        -ArgumentList @("bot.py", "dashboard", "--port", "$Port", "--no-browser") `
        -WorkingDirectory $ProjectRoot `
        -RedirectStandardOutput $dashOut -RedirectStandardError $dashErr `
        -WindowStyle Hidden -PassThru
    Set-Content -Path (Join-Path $LogDir "dashboard.pid") -Value $proc.Id -Encoding ASCII

    $ready = $false
    for ($i = 0; $i -lt 20; $i++) {
        Start-Sleep -Seconds 1
        if (Test-Dashboard) { $ready = $true; break }
    }
    if (-not $ready) {
        Write-LauncherLog "ERROR: Dashboard did not become ready on port $Port."
        exit 1
    }
    Write-LauncherLog "Dashboard is ready (PID $($proc.Id)) at http://127.0.0.1:$Port"
} else {
    Write-LauncherLog "Dashboard is already running on http://127.0.0.1:$Port"
}

# 3. Start Auto-Loop runner inside Dashboard if not already running
$logs = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/api/logs" -TimeoutSec 5
if (-not $logs.running) {
    $body = @{
        mode = "loop"
        count = $Count
        workers = $Workers
        minutes = $Minutes
    } | ConvertTo-Json -Compress
    $res = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/api/runner/start" `
        -Method POST -ContentType "application/json" -Body $body -TimeoutSec 10
    Write-LauncherLog "Started Auto-Loop (PID $($res.pid), count=$Count, workers=$Workers, minutes=$Minutes)."
} else {
    Write-LauncherLog "Auto-Loop is already running (PID $($logs.pid))."
}

if (-not $NoBrowser) {
    Start-Process "http://127.0.0.1:$Port" | Out-Null
}
