# PixelLab Official Branding Assets

This folder holds the authoritative PixelLab branding package derived strictly from the approved logo artwork without altering its geometry, colors, or wordmark typography.

## Asset Inventory

- **`pixellab_logo.png`** (`1024 × 1024` RGB PNG)  
  Full approved PixelLab logo with dark charcoal background (`#111318`), geometric white `P` with blue pixel accent, and white `PixelLab` wordmark. Displayed in the Dashboard hero branding area.

- **`pixellab_icon.png`** (`512 × 512` RGBA PNG)  
  Square application icon extracted strictly from the geometric `P` + blue pixel symbol (no wordmark), centered cleanly on `#111318` for small-size legibility. Displayed in the window header bar and runtime fallback.

- **`pixellab_icon.ico`** (Windows Multi-Resolution ICO)  
  Contains all 7 standard Windows icon resolutions: `16×16`, `24×24`, `32×32`, `48×48`, `64×64`, `128×128`, and `256×256`. Used by `QApplication`/`QMainWindow`, `PixelLab.spec` (EXE embedded `RT_GROUP_ICON`), and the Desktop shortcut (`PixelLab.lnk`).

## Branding Guidelines

- Preserve the flat, minimal dark charcoal aesthetic (`#111318`) and exact `P` symbol proportions.
- Do not add glow/neon effects, 3D bevels, extra gradients, or decorative shadows.

## Regenerating Icons from Updated Master Artwork

```powershell
python packaging\generate_icon.py --source path\to\new_logo.png
```

Or regenerate `pixellab_icon.png` and `pixellab_icon.ico` directly from the existing `assets/branding/pixellab_logo.png`:

```powershell
python packaging\generate_icon.py
```

After regenerating icons, rebuild and reinstall the Windows bundle so Explorer, `PixelLab.exe`, and `PixelLab.lnk` pick up the updated resources:

```powershell
powershell -ExecutionPolicy Bypass -File packaging\build_pixel_lab.ps1
powershell -ExecutionPolicy Bypass -File packaging\install_pixel_lab.ps1
```
