param(
    [string]$TaskName = "FbBot24x7",
    [int]$Count = 1,
    [int]$Workers = 1,
    [int]$Minutes = 30,
    [int]$Port = 8080,
    [switch]$Uninstall,
    [switch]$NoStartNow
)

$ErrorActionPreference = "Stop"

if ($Uninstall) {
    if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
        Write-Output "Removed scheduled task '$TaskName'."
    } else {
        Write-Output "Scheduled task '$TaskName' was not found."
    }
    exit 0
}

$StartScript = Join-Path $PSScriptRoot "start_24x7.ps1"
$ArgsList = "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$StartScript`" -Count $Count -Workers $Workers -Minutes $Minutes -Port $Port -NoBrowser"

$Action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument $ArgsList
$Trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$Principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited
$Settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Hours 0)

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $Action `
    -Trigger $Trigger `
    -Principal $Principal `
    -Settings $Settings `
    -Description "Starts Ollama, FbBot Web Dashboard, and auto-comment loop independently of IDE/terminal." `
    -Force | Out-Null

Write-Output "Registered scheduled task '$TaskName' (runs automatically at Windows logon, independent of VS Code/Antigravity)."

if (-not $NoStartNow) {
    Start-ScheduledTask -TaskName $TaskName
    Write-Output "Triggered '$TaskName' to start in Windows background service tree."
}
