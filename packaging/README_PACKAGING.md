# PixelLab Windows Desktop Packaging Guide

This folder contains the packaging, installation, and uninstallation tools for deploying **PixelLab | Image Processing Toolbox** as a standalone Windows desktop application (no Python installation, VS Code, or terminal required).

## Official Branding Asset Locations

All official branding files live under `assets/branding/`:

- `assets/branding/pixellab_logo.png` — Authoritative full PixelLab logo (`1024 × 1024` RGB PNG, dark charcoal `#111318`, geometric white `P` with blue pixel accent, and white `PixelLab` wordmark), shown in the Dashboard hero branding card.
- `assets/branding/pixellab_icon.png` — Square geometric `P` + blue pixel icon (`512 × 512` RGBA PNG, wordmark excluded), shown in the application header bar and runtime fallback.
- `assets/branding/pixellab_icon.ico` — Multi-resolution Windows ICO (`16×16`, `24×24`, `32×32`, `48×48`, `64×64`, `128×128`, `256×256`), embedded into `PixelLab.exe`, bound to `QApplication`/`QMainWindow`, and displayed on the Desktop shortcut.
- `assets/branding/README_BRANDING.md` — Detailed branding specifications and preservation rules.

## Logo Integration Details

- **Window & Taskbar (`main.py`, `ui/main_window.py`, `ui/widgets/branding.py`)**: Sets `QApplication.setWindowIcon`, `MainWindow.setWindowIcon`, and a Windows explicit AppUserModelID (`PixelLab.ImageProcessingToolbox.Desktop`) using `assets/branding/pixellab_icon.ico`.
- **Header Bar (`ui/main_window.py`)**: Displays `assets/branding/pixellab_icon.png` in `#HeaderBrandIcon` beside the crisp `"PixelLab"` wordmark text.
- **Dashboard (`ui/pages/dashboard_page.py`)**: Displays `assets/branding/pixellab_logo.png` in `#BrandLogoCard` on the left side of the Dashboard Hero card.
- **Executable & Shortcut (`PixelLab.spec`, `packaging/install_pixel_lab.ps1`)**: Embeds `assets/branding/pixellab_icon.ico` as the EXE resource icon and binds `PixelLab.lnk` to `PixelLab.exe,0`, followed by `SHChangeNotify` and `ie4uinit.exe -show` to flush Windows icon caches.

## Packaging Files

- `../PixelLab.spec` — PyInstaller specification (`--windowed --onedir`, `console=False`, bundles `PySide6`, `QtSvg`, `OpenCV`, `NumPy`, `Matplotlib`, `onnxruntime`, `assets/branding/`, `assets/models/anpr/` verified ONNX weights, and all `core/`, `operations/`, `editor/`, `anpr/`, `ui/` submodules).
- `generate_icon.py` — Extracts the `P` symbol and builds `pixellab_icon.png` + verified 7-size `pixellab_icon.ico` from `pixellab_logo.png` (or `--source <path>`).
- `build_pixel_lab.ps1` — Verifies/generates branding assets, stops any running `PixelLab.exe`, and builds `dist\PixelLab\PixelLab.exe` + `dist\PixelLab\_internal\`.
- `install_pixel_lab.ps1` — Verifies build artifacts, installs the complete bundle into `%LOCALAPPDATA%\Programs\PixelLab`, creates/updates `PixelLab.lnk` on the Desktop, and refreshes the Explorer icon cache.
- `uninstall_pixel_lab.ps1` — Stops any running instance and removes `%LOCALAPPDATA%\Programs\PixelLab` and Desktop `PixelLab.lnk` without touching the source project or user images.

## Prerequisites (Build Machine Only)

- Python 3.10+ with `requirements.txt` installed.
- PyInstaller installed:

  ```powershell
  python -m pip install pyinstaller
  ```

## Regenerating Icons & Rebuilding After Logo Changes

```powershell
# 1. Regenerate pixellab_logo.png, pixellab_icon.png, and 7-size pixellab_icon.ico
python packaging\generate_icon.py --source path\to\approved_logo.png

# 2. Rebuild the standalone Windows bundle
powershell -ExecutionPolicy Bypass -File packaging\build_pixel_lab.ps1

# 3. Update %LOCALAPPDATA%\Programs\PixelLab and refresh the Desktop shortcut icon
powershell -ExecutionPolicy Bypass -File packaging\install_pixel_lab.ps1
```

## Installed Locations

- **Executable**: `%LOCALAPPDATA%\Programs\PixelLab\PixelLab.exe`
- **Bundled Runtime & Branding Assets**: `%LOCALAPPDATA%\Programs\PixelLab\_internal\assets\branding\`
- **Desktop Shortcut**: `$([Environment]::GetFolderPath('Desktop'))\PixelLab.lnk`

## Uninstall

```powershell
powershell -ExecutionPolicy Bypass -File packaging\uninstall_pixel_lab.ps1
```
