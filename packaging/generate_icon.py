"""Generate PixelLab's official branding package from the approved PixelLab logo."""

from __future__ import annotations

import argparse
from pathlib import Path
import struct

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
BRANDING_DIR = ROOT / "assets" / "branding"
LOGO_PATH = BRANDING_DIR / "pixellab_logo.png"
ICON_PNG_PATH = BRANDING_DIR / "pixellab_icon.png"
ICON_ICO_PATH = BRANDING_DIR / "pixellab_icon.ico"

REQUIRED_ICO_SIZES: list[tuple[int, int]] = [
    (16, 16),
    (24, 24),
    (32, 32),
    (48, 48),
    (64, 64),
    (128, 128),
    (256, 256),
]

# Authoritative charcoal background RGB from the official PixelLab logo
BG_RGB = (17, 19, 24)


def verify_ico_sizes(ico_path: Path) -> list[tuple[int, int]]:
    """Inspect binary ICONDIR/ICONDIRENTRY headers and verify all 7 required sizes."""
    data = ico_path.read_bytes()
    if len(data) < 6:
        raise ValueError(f"ICO file too small: {ico_path}")
    reserved, ico_type, count = struct.unpack_from("<HHH", data, 0)
    if reserved != 0 or ico_type != 1:
        raise ValueError(f"Invalid ICO header in {ico_path}: {(reserved, ico_type)}")

    found: list[tuple[int, int]] = []
    offset = 6
    for _ in range(count):
        width_b, height_b = struct.unpack_from("<BB", data, offset)
        width = 256 if width_b == 0 else width_b
        height = 256 if height_b == 0 else height_b
        found.append((width, height))
        offset += 16

    missing = [sz for sz in REQUIRED_ICO_SIZES if sz not in found]
    if missing:
        raise ValueError(f"ICO missing required sizes {missing}; found {found}")
    return found


def build_branding_assets(source_path: Path | None = None) -> tuple[Path, Path, Path]:
    """Create pixellab_logo.png, pixellab_icon.png, and multi-res pixellab_icon.ico."""
    BRANDING_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Full official logo PNG (lossless copy preserving original proportions & background)
    src_file = Path(source_path) if source_path is not None else LOGO_PATH
    if not src_file.is_file():
        raise FileNotFoundError(f"Approved logo source not found: {src_file}")

    with Image.open(src_file) as raw_logo:
        logo_rgb = raw_logo.convert("RGB")
        if src_file.resolve() != LOGO_PATH.resolve():
            logo_rgb.save(LOGO_PATH, format="PNG")
        else:
            # Ensure LOGO_PATH exists in PNG format
            logo_rgb.save(LOGO_PATH, format="PNG")
        arr = np.array(logo_rgb, dtype=np.uint8)

    h, w = arr.shape[:2]

    # 2. Extract only the geometric P + blue pixel symbol safely above the wordmark.
    # For the authoritative 1024x1024 logo, symbol spans approx x=[396..626], y=[290..567]
    # and wordmark begins around y=621, so we inspect strictly y < 0.585 * h.
    y_limit = int(round(h * 0.585))
    x0_search = int(round(w * 0.30))
    x1_search = int(round(w * 0.70))
    upper_roi = arr[:y_limit, x0_search:x1_search]

    bg_arr = np.array(BG_RGB, dtype=np.float32)
    diff = np.linalg.norm(upper_roi.astype(np.float32) - bg_arr, axis=2)
    ys, xs = np.where(diff > 30.0)
    if ys.size == 0 or xs.size == 0:
        raise ValueError("Could not locate geometric P symbol in the upper region of logo.")

    sym_x0 = x0_search + int(xs.min())
    sym_x1 = x0_search + int(xs.max())
    sym_y0 = int(ys.min())
    sym_y1 = int(ys.max())

    # Pad tightly by 10 px around foreground symbol while staying strictly above wordmark
    pad = 10
    cx0 = max(0, sym_x0 - pad)
    cy0 = max(0, sym_y0 - pad)
    cx1 = min(w - 1, sym_x1 + pad)
    cy1 = min(y_limit - 1, sym_y1 + pad)

    crop_rgb = arr[cy0 : cy1 + 1, cx0 : cx1 + 1].astype(np.float32)
    crop_h, crop_w = crop_rgb.shape[:2]

    # Softly feather outer 6 px border of crop into exact charcoal BG_RGB so there is zero seam
    feather = 6
    yy = np.minimum(np.arange(crop_h), crop_h - 1 - np.arange(crop_h)).astype(np.float32)
    xx = np.minimum(np.arange(crop_w), crop_w - 1 - np.arange(crop_w)).astype(np.float32)
    alpha_y = np.clip(yy / float(feather), 0.0, 1.0)[:, None]
    alpha_x = np.clip(xx / float(feather), 0.0, 1.0)[None, :]
    blend = np.minimum(alpha_y, alpha_x)[:, :, None]
    blended_crop = np.clip(crop_rgb * blend + bg_arr * (1.0 - blend), 0, 255).astype(np.uint8)
    crop_img = Image.fromarray(blended_crop, mode="RGB").convert("RGBA")

    # Center on a clean square 400x400 canvas filled with exact charcoal background (gives ~70% symbol height)
    sym_h = sym_y1 - sym_y0 + 1
    canvas_side = max(400, int(round(sym_h / 0.695)))
    canvas = Image.new("RGBA", (canvas_side, canvas_side), (*BG_RGB, 255))

    # Align visual foreground bbox center cleanly onto square canvas center
    fg_offset_x = (sym_x0 - cx0) + (sym_x1 - sym_x0 + 1) / 2.0
    fg_offset_y = (sym_y0 - cy0) + (sym_y1 - sym_y0 + 1) / 2.0
    paste_x = int(round(canvas_side / 2.0 - fg_offset_x))
    paste_y = int(round(canvas_side / 2.0 - fg_offset_y))
    canvas.paste(crop_img, (paste_x, paste_y))

    # Upscale/resample cleanly to 512x512 RGBA square icon asset
    icon_512 = canvas.resize((512, 512), Image.Resampling.LANCZOS)
    icon_512.save(ICON_PNG_PATH, format="PNG")

    # 3. Generate multi-resolution Windows ICO containing all 7 required sizes
    icon_256 = canvas.resize((256, 256), Image.Resampling.LANCZOS)
    icon_256.save(ICON_ICO_PATH, format="ICO", sizes=REQUIRED_ICO_SIZES)
    verified_sizes = verify_ico_sizes(ICON_ICO_PATH)

    print(f"Saved official full logo : {LOGO_PATH} ({LOGO_PATH.stat().st_size} bytes)")
    print(f"Saved official icon PNG  : {ICON_PNG_PATH} ({ICON_PNG_PATH.stat().st_size} bytes)")
    print(f"Saved official icon ICO  : {ICON_ICO_PATH} ({ICON_ICO_PATH.stat().st_size} bytes)")
    print(f"Verified ICO resolutions : {verified_sizes}")
    return LOGO_PATH, ICON_PNG_PATH, ICON_ICO_PATH


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate PixelLab branding assets from approved logo.")
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="Path to the approved master logo image (defaults to assets/branding/pixellab_logo.png).",
    )
    args = parser.parse_args()
    build_branding_assets(args.source)


if __name__ == "__main__":
    main()
