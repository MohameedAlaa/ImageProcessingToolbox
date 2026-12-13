<#
.SYNOPSIS
    Safely remove the installed PixelLab application and Desktop shortcut without touching source files or user images.
#>
$ErrorActionPreference = "Stop"

$ExpectedInstallDir = Join-Path $env:LOCALAPPDATA "Programs\PixelLab"
$DesktopDir = [Environment]::GetFolderPath("Desktop")
$ShortcutPath = Join-Path $DesktopDir "PixelLab.lnk"

Write-Host "=== PixelLab Uninstaller ===" -ForegroundColor Cyan

# Step 1: Stop any running PixelLab process
$running = Get-Process -Name "PixelLab" -ErrorAction SilentlyContinue
if ($running) {
    Write-Host "Stopping running PixelLab process..." -ForegroundColor Yellow
    $running | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Milliseconds 300
}

# Step 2: Remove Desktop shortcut if present
if (Test-Path $ShortcutPath) {
    Remove-Item -Path $ShortcutPath -Force
    Write-Host "Removed Desktop shortcut: $ShortcutPath" -ForegroundColor Green
}
else {
    Write-Host "Desktop shortcut not found (already removed): $ShortcutPath"
}

# Step 3: Guard and remove only %LOCALAPPDATA%\Programs\PixelLab
if ([string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
    throw "LOCALAPPDATA environment variable is empty; aborting uninstall."
}
if (Test-Path $ExpectedInstallDir) {
    $resolved = (Resolve-Path $ExpectedInstallDir).Path
    if ($resolved -ne $ExpectedInstallDir) {
        throw "Refusing to delete unexpected path: $resolved"
    }
    Remove-Item -Path $ExpectedInstallDir -Recurse -Force
    Write-Host "Removed installed directory: $ExpectedInstallDir" -ForegroundColor Green
}
else {
    Write-Host "Install directory not found (already removed): $ExpectedInstallDir"
}

Write-Host "Uninstall complete. Source repository and user images were not modified." -ForegroundColor Cyan
