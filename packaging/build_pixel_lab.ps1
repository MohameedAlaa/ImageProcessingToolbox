<#
.SYNOPSIS
    Build the standalone Windows GUI bundle for PixelLab using PyInstaller (--windowed --onedir).
#>
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$SpecFile = Join-Path $RepoRoot "PixelLab.spec"
$BrandingDir = Join-Path $RepoRoot "assets\branding"
$LogoPngFile = Join-Path $BrandingDir "pixellab_logo.png"
$IconPngFile = Join-Path $BrandingDir "pixellab_icon.png"
$IconFile = Join-Path $BrandingDir "pixellab_icon.ico"

$DistDir = Join-Path $RepoRoot "dist\PixelLab"
$DistExe = Join-Path $DistDir "PixelLab.exe"
$DistInternal = Join-Path $DistDir "_internal"
$DistBrandingDir = Join-Path $DistInternal "assets\branding"
$DistAnprDir = Join-Path $DistInternal "assets\models\anpr"

Write-Host "=== PixelLab Build ===" -ForegroundColor Cyan
Write-Host "Project Root : $RepoRoot"

if (-not (Test-Path $SpecFile)) {
    throw "Missing PyInstaller spec file: $SpecFile"
}

# Verify Python and PyInstaller are installed
$pyCheck = & python -c "import PyInstaller; print(PyInstaller.__version__)" 2>&1
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller is not installed. Run: python -m pip install pyinstaller`n$pyCheck"
}
Write-Host "PyInstaller  : $pyCheck"

# Ensure official branding assets are present before building
if (-not (Test-Path $LogoPngFile)) {
    throw "Missing approved master logo: $LogoPngFile. Run: python packaging\generate_icon.py --source <logo_path>"
}
if (-not (Test-Path $IconPngFile) -or -not (Test-Path $IconFile)) {
    Write-Host "Generating official branding icons from pixellab_logo.png..." -ForegroundColor Yellow
    & python (Join-Path $RepoRoot "packaging\generate_icon.py")
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to generate branding icons."
    }
}

foreach ($asset in @($LogoPngFile, $IconPngFile, $IconFile)) {
    if (-not (Test-Path $asset)) {
        throw "Required branding asset missing: $asset"
    }
}

# Stop any running PixelLab process before rebuilding dist/PixelLab
Get-Process -Name "PixelLab" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Milliseconds 300

Push-Location $RepoRoot
try {
    Write-Host "Running PyInstaller on PixelLab.spec..." -ForegroundColor Cyan
    & python -m PyInstaller --noconfirm --clean $SpecFile
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller build failed with exit code $LASTEXITCODE"
    }
}
finally {
    Pop-Location
}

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
        throw "Build verification failed: missing $req"
    }
}

$exeSizeMB = [Math]::Round(((Get-Item $DistExe).Length / 1MB), 2)
Write-Host "Build succeeded: $DistExe ($exeSizeMB MB)" -ForegroundColor Green
