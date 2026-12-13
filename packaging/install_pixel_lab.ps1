<#
.SYNOPSIS
    Install the standalone PixelLab bundle into %LOCALAPPDATA%\Programs\PixelLab and update the Desktop shortcut.
#>
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$DistDir = Join-Path $RepoRoot "dist\PixelLab"
$DistExe = Join-Path $DistDir "PixelLab.exe"
$DistInternal = Join-Path $DistDir "_internal"
$DistBrandingDir = Join-Path $DistInternal "assets\branding"
$DistAnprDir = Join-Path $DistInternal "assets\models\anpr"

$InstallDir = Join-Path $env:LOCALAPPDATA "Programs\PixelLab"
$InstalledExe = Join-Path $InstallDir "PixelLab.exe"
$InstalledInternal = Join-Path $InstallDir "_internal"
$InstalledBrandingDir = Join-Path $InstalledInternal "assets\branding"
$InstalledAnprDir = Join-Path $InstalledInternal "assets\models\anpr"

$DesktopDir = [Environment]::GetFolderPath("Desktop")
$ShortcutPath = Join-Path $DesktopDir "PixelLab.lnk"

Write-Host "=== PixelLab Installer ===" -ForegroundColor Cyan
Write-Host "Source Bundle : $DistDir"
Write-Host "Install Target: $InstallDir"
Write-Host "Desktop Dir   : $DesktopDir"

# Step 1: Verify built package and official branding assets before modifying system files
foreach ($req in @(
    $DistExe,
    $DistInternal,
    (Join-Path $DistBrandingDir "pixellab_logo.png"),
    (Join-Path $DistBrandingDir "pixellab_icon.png"),
    (Join-Path $DistBrandingDir "pixellab_icon.ico"),
    (Join-Path $DistAnprDir "manifest.json"),
    (Join-Path $DistAnprDir "yolo-v9-t-384-license-plates-end2end.onnx"),
    (Join-Path $DistAnprDir "ch_PP-OCRv5_det_mobile.onnx"),
    (Join-Path $DistAnprDir "arabic_PP-OCRv5_rec_mobile.onnx")
)) {
    if (-not (Test-Path $req)) {
        throw "Required build artifact missing: $req. Run packaging\build_pixel_lab.ps1 first."
    }
}

# Step 2: Stop any active PixelLab instance cleanly
Get-Process -Name "PixelLab" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Milliseconds 350

# Step 3: Replace installed application folder cleanly with the full --onedir bundle
if (Test-Path $InstallDir) {
    Remove-Item -Path $InstallDir -Recurse -Force
}
New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
Copy-Item -Path (Join-Path $DistDir "*") -Destination $InstallDir -Recurse -Force

# Step 4: Verify installed executable, bundled dependencies, and official branding assets
foreach ($req in @(
    $InstalledExe,
    $InstalledInternal,
    (Join-Path $InstalledBrandingDir "pixellab_logo.png"),
    (Join-Path $InstalledBrandingDir "pixellab_icon.png"),
    (Join-Path $InstalledBrandingDir "pixellab_icon.ico"),
    (Join-Path $InstalledAnprDir "manifest.json"),
    (Join-Path $InstalledAnprDir "yolo-v9-t-384-license-plates-end2end.onnx"),
    (Join-Path $InstalledAnprDir "ch_PP-OCRv5_det_mobile.onnx"),
    (Join-Path $InstalledAnprDir "arabic_PP-OCRv5_rec_mobile.onnx")
)) {
    if (-not (Test-Path $req)) {
        throw "Installation verification failed: missing $req"
    }
}

# Step 5: Create or update the existing Windows Desktop PixelLab.lnk shortcut via WScript.Shell
$wshShell = New-Object -ComObject WScript.Shell
$shortcut = $wshShell.CreateShortcut($ShortcutPath)
$shortcut.TargetPath = $InstalledExe
$shortcut.WorkingDirectory = $InstallDir
$shortcut.IconLocation = "$InstalledExe,0"
$shortcut.Description = "PixelLab | Image Processing Toolbox"
$shortcut.WindowStyle = 1
$shortcut.Save()

# Step 6: Refresh Windows Explorer icon cache so updated EXE & shortcut icons show immediately
Add-Type @"
using System;
using System.Runtime.InteropServices;

public static class ShellIconNotify {
    [DllImport("shell32.dll", CharSet = CharSet.Unicode)]
    public static extern void SHChangeNotify(int wEventId, uint uFlags, string dwItem1, string dwItem2);
}
"@

# SHCNE_UPDATEITEM = 0x00002000, SHCNF_PATHW = 0x0005; SHCNE_ASSOCCHANGED = 0x08000000, SHCNF_IDLIST = 0x0000
[ShellIconNotify]::SHChangeNotify(0x00002000, 0x0005, $InstalledExe, $null)
[ShellIconNotify]::SHChangeNotify(0x00002000, 0x0005, $ShortcutPath, $null)
[ShellIconNotify]::SHChangeNotify(0x08000000, 0x0000, $null, $null)

$ie4uinit = Join-Path $env:SystemRoot "System32\ie4uinit.exe"
if (Test-Path $ie4uinit) {
    & $ie4uinit -show | Out-Null
}

# Step 7: Verify shortcut file, target path, and icon binding
if (-not (Test-Path $ShortcutPath)) {
    throw "Desktop shortcut was not created at $ShortcutPath"
}
$verifyShortcut = $wshShell.CreateShortcut($ShortcutPath)
if ($verifyShortcut.TargetPath -ne $InstalledExe) {
    throw "Shortcut target mismatch: expected '$InstalledExe', got '$($verifyShortcut.TargetPath)'"
}

Write-Host "Installed PixelLab.exe : $InstalledExe" -ForegroundColor Green
Write-Host "Desktop Shortcut       : $ShortcutPath -> $($verifyShortcut.TargetPath) (Icon: $($verifyShortcut.IconLocation))" -ForegroundColor Green
