# ============================================================
# PIXELLAB APPLICATION: PIXELLAB STUDIO DARK THEME
# SEARCH TAG: PX:GUI:STYLING
# PURPOSE: Define centralized Studio palette tokens, fonts, and Qt Style Sheet rules.
# ============================================================
"""PixelLab Studio Dark design system tokens and Qt Style Sheet builder."""

from __future__ import annotations

from pathlib import Path
import tempfile

PALETTE: dict[str, str] = {
    "bg_app": "#0D0F14",
    "bg_sidebar": "#111318",
    "bg_surface": "#151821",
    "bg_elevated": "#1C212E",
    "bg_well": "#0A0C10",
    "bg_hover": "#232A3B",
    "border_subtle": "#242B3A",
    "border_focus": "#3B4863",
    "accent_primary": "#2860E8",
    "accent_primary_hover": "#3B73F5",
    "accent_primary_pressed": "#1D4ED8",
    "accent_primary_soft": "#162340",
    "accent_primary_border": "#2B4B9E",
    "accent_primary_text": "#F8FAFC",
    "accent_secondary": "#8B5CF6",
    "accent_secondary_soft": "#1E1932",
    "accent_amber": "#F59E0B",
    "accent_success": "#10B981",
    "accent_error": "#F43F5E",
    "text_primary": "#F3F5F8",
    "text_secondary": "#9AA4B8",
    "text_muted": "#6B768C",
}

FONT_UI: str = '"Segoe UI Variable Text", "Segoe UI", "Aptos", sans-serif'
FONT_DISPLAY: str = '"Segoe UI Variable Display", "Segoe UI", "Aptos", sans-serif'
FONT_MONO: str = '"Cascadia Mono", "Consolas", "Courier New", monospace'


def _ensure_arrow_icon_urls() -> tuple[str, str, str, str] | None:
    """Create crisp SVG chevron assets in temp storage for SpinBox/ComboBox arrows."""
    specs = {
        "arrow_up.svg": (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10">'
            f'<path d="M2 6.5 L5 3.2 L8 6.5" fill="none" stroke="{PALETTE["text_secondary"]}" '
            f'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>'
        ),
        "arrow_down.svg": (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10">'
            f'<path d="M2 3.5 L5 6.8 L8 3.5" fill="none" stroke="{PALETTE["text_secondary"]}" '
            f'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>'
        ),
        "arrow_up_disabled.svg": (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10">'
            f'<path d="M2 6.5 L5 3.2 L8 6.5" fill="none" stroke="{PALETTE["text_muted"]}" '
            f'stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>'
        ),
        "arrow_down_disabled.svg": (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10">'
            f'<path d="M2 3.5 L5 6.8 L8 3.5" fill="none" stroke="{PALETTE["text_muted"]}" '
            f'stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>'
        ),
    }
    try:
        icon_dir = Path(tempfile.gettempdir()) / "pixellab_qss_icons"
        icon_dir.mkdir(parents=True, exist_ok=True)
        urls: list[str] = []
        for fname, svg in specs.items():
            path = icon_dir / fname
            if not path.exists() or path.read_text(encoding="utf-8") != svg:
                path.write_text(svg, encoding="utf-8")
            urls.append(path.as_posix())
        return urls[0], urls[1], urls[2], urls[3]
    except OSError:
        return None


def build_stylesheet() -> str:
    """Return the complete Qt Style Sheet for PixelLab Studio."""
    p = PALETTE
    arrow_urls = _ensure_arrow_icon_urls()
    if arrow_urls is not None:
        up_url, down_url, up_dis_url, down_dis_url = arrow_urls
        arrow_qss = f"""
    QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
        image: url({up_url});
        width: 9px;
        height: 9px;
    }}

    QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
        image: url({down_url});
        width: 9px;
        height: 9px;
    }}

    QSpinBox::up-arrow:disabled, QDoubleSpinBox::up-arrow:disabled {{
        image: url({up_dis_url});
    }}

    QSpinBox::down-arrow:disabled, QDoubleSpinBox::down-arrow:disabled {{
        image: url({down_dis_url});
    }}

    QComboBox::down-arrow {{
        image: url({down_url});
        width: 10px;
        height: 10px;
    }}

    QComboBox::down-arrow:disabled {{
        image: url({down_dis_url});
    }}
        """
    else:
        arrow_qss = ""
    return f"""
    QMainWindow, QWidget {{
        background-color: {p['bg_app']};
        color: {p['text_primary']};
        font-family: {FONT_UI};
        font-size: 13px;
    }}

    QFrame#HeaderBar {{
        background-color: {p['bg_sidebar']};
        border-bottom: 1px solid {p['border_subtle']};
    }}

    QFrame#Sidebar {{
        background-color: {p['bg_sidebar']};
        border-right: 1px solid {p['border_subtle']};
    }}

    QFrame#ToolToolbar {{
        background-color: {p['bg_surface']};
        border-bottom: 1px solid {p['border_subtle']};
    }}

    QFrame#CanvasToolbar {{
        background-color: {p['bg_surface']};
        border: 1px solid {p['border_subtle']};
        border-radius: 8px;
    }}

    QFrame#InspectorPanel {{
        background-color: {p['bg_surface']};
        border: 1px solid {p['border_subtle']};
        border-radius: 10px;
    }}

    QFrame#SurfaceCard, QFrame#ViewerCard, QFrame#AcademicCard, QFrame#KernelCard, QFrame#ControlCard, QFrame#StatCard {{
        background-color: {p['bg_surface']};
        border: 1px solid {p['border_subtle']};
        border-radius: 10px;
    }}

    QFrame#CategoryCard {{
        background-color: {p['bg_surface']};
        border: 1px solid {p['border_subtle']};
        border-radius: 10px;
    }}

    QFrame#CategoryCard:hover {{
        border: 1px solid {p['border_focus']};
        background-color: #181C27;
    }}

    QFrame#HeroCard {{
        background-color: {p['bg_surface']};
        border: 1px solid {p['border_subtle']};
        border-radius: 12px;
    }}

    QFrame#BrandLogoCard {{
        background-color: {p['bg_sidebar']};
        border: 1px solid {p['border_subtle']};
        border-radius: 10px;
    }}

    QFrame#WorkflowBar {{
        background-color: {p['bg_sidebar']};
        border: 1px solid {p['border_subtle']};
        border-radius: 8px;
    }}

    QFrame#InlineErrorBar {{
        background-color: #29131B;
        border: 1px solid #6E2238;
        border-left: 3px solid {p['accent_error']};
        border-radius: 8px;
    }}

    QFrame#PlateWarningBanner {{
        background-color: #271E0F;
        border: 1px solid #7C5318;
        border-left: 3px solid {p['accent_amber']};
        border-radius: 8px;
    }}

    QFrame#PlateInfoBanner {{
        background-color: {p['accent_primary_soft']};
        border: 1px solid {p['accent_primary_border']};
        border-left: 3px solid {p['accent_primary']};
        border-radius: 8px;
    }}

    QLabel#PlateResultDisplay {{
        background-color: {p['bg_well']};
        color: {p['text_primary']};
        border: 1px solid {p['border_focus']};
        border-radius: 8px;
        padding: 10px 14px;
        font-size: 22px;
        font-weight: 700;
    }}

    QLineEdit#PlateEditInput {{
        background-color: {p['bg_well']};
        color: {p['text_primary']};
        border: 1px solid {p['border_focus']};
        border-radius: 6px;
        padding: 6px 10px;
        font-size: 16px;
        font-weight: 600;
    }}

    QLineEdit#PlateEditInput:focus {{
        border: 1px solid {p['accent_primary']};
    }}

    QFrame#EditorEmptyCard {{
        background-color: {p['bg_surface']};
        border: 1px solid {p['border_subtle']};
        border-radius: 12px;
    }}

    QLabel#ProcessingPill {{
        background-color: {p['accent_primary_soft']};
        color: #93C5FD;
        border: 1px solid {p['accent_primary_border']};
        border-radius: 9px;
        padding: 2px 9px;
        font-family: {FONT_MONO};
        font-size: 11px;
        font-weight: 600;
    }}

    QLabel#ActiveBadge {{
        background-color: {p['accent_primary_soft']};
        color: #93C5FD;
        border: 1px solid {p['accent_primary_border']};
        border-radius: 9px;
        padding: 2px 8px;
        font-family: {FONT_MONO};
        font-size: 10.5px;
        font-weight: 600;
    }}

    QFrame#WorkspaceSwitcher {{
        background-color: {p['bg_sidebar']};
        border-bottom: 1px solid {p['border_subtle']};
    }}

    QLabel#SelBadgeOk {{
        background-color: #0E2920;
        color: #6EE7B7;
        border: 1px solid #1B5E46;
        border-radius: 8px;
        padding: 1px 6px;
        font-family: {FONT_MONO};
        font-size: 10px;
        font-weight: 600;
    }}

    QLabel#SelBadgeFull {{
        background-color: #271E10;
        color: #FCD34D;
        border: 1px solid #594318;
        border-radius: 8px;
        padding: 1px 6px;
        font-family: {FONT_MONO};
        font-size: 10px;
        font-weight: 600;
    }}

    QListWidget#PlatesList, QListWidget#HistoryList, QListWidget#OpsList {{
        background-color: {p['bg_well']};
        border: 1px solid {p['border_subtle']};
        border-radius: 7px;
        outline: none;
        padding: 4px;
    }}

    QListWidget#PlatesList:focus, QListWidget#HistoryList:focus, QListWidget#OpsList:focus {{
        border: 1px solid {p['accent_primary']};
    }}

    QListWidget#PlatesList::item {{
        padding: 5px 8px;
        border-radius: 5px;
        color: {p['text_primary']};
        font-size: 12px;
    }}

    QListWidget#PlatesList::item:hover,
    QListWidget#HistoryList::item:hover, QListWidget#OpsList::item:hover {{
        background-color: {p['bg_elevated']};
    }}

    QListWidget#PlatesList::item:selected,
    QListWidget#HistoryList::item:selected, QListWidget#OpsList::item:selected {{
        background-color: {p['accent_primary_soft']};
        border: 1px solid {p['accent_primary_border']};
        color: #F8FAFC;
        font-weight: 600;
    }}

    QFrame#InputModeBar {{
        background-color: {p['bg_surface']};
        border: 1px solid {p['border_subtle']};
        border-radius: 8px;
    }}

    QLabel#ConversionNotice {{
        background-color: #1B1829;
        color: #DDD6FE;
        border: 1px solid #3B3063;
        border-left: 3px solid {p['accent_secondary']};
        border-radius: 6px;
        padding: 5px 9px;
        font-size: 11.5px;
    }}

    QLabel#CapBadgeBoth {{
        background-color: #0E2920;
        color: #6EE7B7;
        border: 1px solid #1B5E46;
        border-radius: 10px;
        padding: 3px 10px;
        font-family: {FONT_MONO};
        font-size: 11px;
        font-weight: 600;
    }}

    QLabel#CapBadgeGray {{
        background-color: #271E10;
        color: #FCD34D;
        border: 1px solid #594318;
        border-radius: 10px;
        padding: 3px 10px;
        font-family: {FONT_MONO};
        font-size: 11px;
        font-weight: 600;
    }}

    QLabel#CapBadgeConvert {{
        background-color: {p['accent_primary_soft']};
        color: #93C5FD;
        border: 1px solid {p['accent_primary_border']};
        border-radius: 10px;
        padding: 3px 10px;
        font-family: {FONT_MONO};
        font-size: 11px;
        font-weight: 600;
    }}

    QFrame#DiagRow {{
        background-color: {p['bg_elevated']};
        border: 1px solid {p['border_subtle']};
        border-radius: 6px;
    }}

    QLabel#HeaderBrandIcon {{
        background-color: {p['bg_sidebar']};
        border: 1px solid {p['border_subtle']};
        border-radius: 6px;
    }}

    QFrame#ImageWell {{
        background-color: {p['bg_well']};
        border: 1px solid #1C2230;
        border-radius: 8px;
    }}

    QFrame#FormulaBox {{
        background-color: {p['bg_well']};
        border: 1px solid {p['border_subtle']};
        border-left: 3px solid {p['accent_secondary']};
        border-radius: 6px;
    }}

    QFrame#MatrixCell {{
        background-color: {p['bg_elevated']};
        border: 1px solid {p['border_subtle']};
        border-radius: 6px;
    }}

    QFrame#InspectorSubCard {{
        background-color: {p['bg_well']};
        border: 1px solid {p['border_subtle']};
        border-radius: 7px;
    }}

    QFrame#OpsCategoryGroup {{
        background-color: {p['bg_well']};
        border: 1px solid {p['border_subtle']};
        border-radius: 7px;
    }}

    QLabel {{
        background-color: transparent;
        color: {p['text_primary']};
    }}

    QLabel#BrandTitle {{
        font-family: {FONT_DISPLAY};
        font-size: 16px;
        font-weight: 700;
        color: {p['text_primary']};
        letter-spacing: 0.3px;
    }}

    QLabel#StudioBadge {{
        background-color: {p['accent_primary_soft']};
        color: #8FB3FF;
        border: 1px solid {p['accent_primary_border']};
        border-radius: 5px;
        padding: 2px 6px;
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 1px;
    }}

    QLabel#PageTitle {{
        font-family: {FONT_DISPLAY};
        font-size: 19px;
        font-weight: 700;
        color: {p['text_primary']};
    }}

    QLabel#HeroTitle {{
        font-family: {FONT_DISPLAY};
        font-size: 24px;
        font-weight: 700;
        color: {p['text_primary']};
    }}

    QLabel#SectionTitle {{
        font-family: {FONT_DISPLAY};
        font-size: 13.5px;
        font-weight: 600;
        color: {p['text_primary']};
    }}

    QLabel#CategoryHeader {{
        font-size: 10.5px;
        font-weight: 700;
        color: {p['text_muted']};
        letter-spacing: 0.9px;
        padding: 10px 8px 3px 8px;
    }}

    QLabel#MutedText {{
        color: {p['text_secondary']};
        font-size: 12px;
    }}

    QLabel#MonoValue {{
        font-family: {FONT_MONO};
        color: {p['text_primary']};
        font-size: 12px;
    }}

    QLabel#FormulaLabel {{
        font-family: {FONT_MONO};
        color: #C4B5FD;
        font-size: 12px;
    }}

    QLabel#SourcePill {{
        background-color: {p['accent_secondary_soft']};
        color: #C4B5FD;
        border: 1px solid #3D2E6B;
        border-radius: 10px;
        padding: 2px 9px;
        font-family: {FONT_MONO};
        font-size: 11px;
        font-weight: 600;
    }}

    QLabel#SourceBadge {{
        background-color: {p['accent_secondary_soft']};
        color: #C4B5FD;
        border: 1px solid #3D2E6B;
        border-radius: 8px;
        padding: 1px 5px;
        font-family: {FONT_MONO};
        font-size: 10px;
        font-weight: 600;
    }}

    QLabel#StatusPill {{
        background-color: {p['bg_elevated']};
        color: {p['text_secondary']};
        border: 1px solid {p['border_subtle']};
        border-radius: 10px;
        padding: 3px 10px;
        font-family: {FONT_MONO};
        font-size: 11px;
    }}

    QLabel#ZoomPill {{
        background-color: {p['accent_primary_soft']};
        color: #93C5FD;
        border: 1px solid {p['accent_primary_border']};
        border-radius: 9px;
        padding: 2px 8px;
        font-family: {FONT_MONO};
        font-size: 11px;
        font-weight: 600;
    }}

    QLabel#DivisorBadge {{
        background-color: #261E10;
        color: {p['accent_amber']};
        border: 1px solid #574014;
        border-radius: 9px;
        padding: 2px 8px;
        font-family: {FONT_MONO};
        font-size: 11px;
        font-weight: 700;
    }}

    QPushButton {{
        background-color: {p['bg_elevated']};
        color: {p['text_primary']};
        border: 1px solid {p['border_subtle']};
        border-radius: 7px;
        padding: 6px 13px;
        min-height: 20px;
        font-weight: 600;
    }}

    QPushButton:hover {{
        background-color: {p['bg_hover']};
        border-color: {p['border_focus']};
    }}

    QPushButton:pressed {{
        background-color: #141824;
    }}

    QPushButton:focus {{
        border-color: {p['accent_primary']};
    }}

    QPushButton:disabled {{
        background-color: #13161E;
        color: {p['text_muted']};
        border-color: #1E2432;
    }}

    QPushButton[variant="primary"] {{
        background-color: {p['accent_primary']};
        color: {p['accent_primary_text']};
        border: 1px solid {p['accent_primary']};
        font-weight: 700;
    }}

    QPushButton[variant="primary"]:hover {{
        background-color: {p['accent_primary_hover']};
        border-color: {p['accent_primary_hover']};
    }}

    QPushButton[variant="primary"]:pressed {{
        background-color: {p['accent_primary_pressed']};
        border-color: {p['accent_primary_pressed']};
    }}

    QPushButton[variant="primary"]:disabled {{
        background-color: #182748;
        color: #6B82B0;
        border-color: #213766;
    }}

    QPushButton[variant="ghost"] {{
        background-color: transparent;
        color: {p['text_secondary']};
        border: 1px solid transparent;
        border-radius: 6px;
        padding: 5px 8px;
    }}

    QPushButton[variant="ghost"]:hover {{
        background-color: {p['bg_elevated']};
        color: {p['text_primary']};
        border-color: {p['border_subtle']};
    }}

    QPushButton[variant="ghost"]:checked {{
        background-color: {p['accent_primary_soft']};
        color: #93C5FD;
        border-color: {p['accent_primary_border']};
    }}

    QPushButton[variant="search_trigger"] {{
        background-color: {p['bg_well']};
        color: {p['text_secondary']};
        border: 1px solid {p['border_subtle']};
        border-radius: 7px;
        padding: 5px 12px;
        text-align: left;
        font-weight: 500;
    }}

    QPushButton[variant="search_trigger"]:hover {{
        background-color: {p['bg_elevated']};
        color: {p['text_primary']};
        border-color: {p['border_focus']};
    }}

    QPushButton[variant="segment"] {{
        background-color: transparent;
        color: {p['text_secondary']};
        border: 1px solid transparent;
        border-radius: 6px;
        padding: 4px 10px;
        font-size: 12px;
        font-weight: 600;
    }}

    QPushButton[variant="compact"] {{
        background-color: {p['bg_elevated']};
        color: {p['text_primary']};
        border: 1px solid {p['border_subtle']};
        border-radius: 6px;
        padding: 4px 10px;
        min-height: 18px;
        font-size: 12px;
        font-weight: 600;
    }}

    QPushButton[variant="compact"]:hover {{
        background-color: {p['bg_hover']};
        border-color: {p['border_focus']};
    }}

    QPushButton[variant="compact"]:pressed {{
        background-color: #141824;
    }}

    QPushButton[variant="compact"]:focus {{
        border-color: {p['accent_primary']};
    }}

    QPushButton[variant="segment"]:hover {{
        background-color: {p['bg_hover']};
        color: {p['text_primary']};
    }}

    QPushButton[variant="segment"]:checked,
    QPushButton[variant="segment"][active="true"] {{
        background-color: {p['accent_primary_soft']};
        color: #93C5FD;
        border: 1px solid {p['accent_primary_border']};
    }}

    QPushButton[variant="segment"]:disabled {{
        color: {p['text_muted']};
        background-color: transparent;
        border-color: transparent;
    }}

    QPushButton[variant="icon_reset"] {{
        background-color: transparent;
        color: {p['text_secondary']};
        border: 1px solid transparent;
        border-radius: 5px;
        padding: 0px;
        min-height: 20px;
    }}

    QPushButton[variant="icon_reset"]:hover:enabled {{
        background-color: {p['bg_hover']};
        color: {p['text_primary']};
        border-color: {p['border_focus']};
    }}

    QPushButton[variant="icon_reset"]:disabled {{
        color: #2A3142;
        background-color: transparent;
        border-color: transparent;
    }}

    QPushButton[variant="nav"] {{
        background-color: transparent;
        color: {p['text_secondary']};
        border: 1px solid transparent;
        border-left: 3px solid transparent;
        border-radius: 6px;
        text-align: left;
        padding: 6px 10px;
        font-weight: 500;
    }}

    QPushButton[variant="nav"][collapsed="true"] {{
        padding: 7px 0px;
        text-align: center;
        border-left-width: 2px;
    }}

    QPushButton[variant="nav"]:hover {{
        background-color: {p['bg_elevated']};
        color: {p['text_primary']};
    }}

    QPushButton[variant="nav"][active="true"] {{
        background-color: {p['accent_primary_soft']};
        color: {p['text_primary']};
        border: 1px solid {p['accent_primary_border']};
        border-left: 3px solid {p['accent_primary']};
        font-weight: 600;
    }}

    QPushButton[variant="workspace_nav"] {{
        background-color: transparent;
        color: {p['text_secondary']};
        border: 1px solid transparent;
        border-left: 3px solid transparent;
        border-radius: 7px;
        text-align: left;
        padding: 7px 10px;
        font-weight: 600;
        font-size: 12.5px;
    }}

    QPushButton[variant="workspace_nav"][collapsed="true"] {{
        padding: 8px 0px;
        text-align: center;
        border-left-width: 2px;
    }}

    QPushButton[variant="workspace_nav"]:hover {{
        background-color: {p['bg_elevated']};
        color: {p['text_primary']};
    }}

    QPushButton[variant="workspace_nav"][active="true"] {{
        background-color: {p['accent_primary_soft']};
        color: #F8FAFC;
        border: 1px solid {p['accent_primary_border']};
        border-left: 3px solid {p['accent_primary']};
        font-weight: 700;
    }}

    QPushButton[variant="ops_cat_header"] {{
        background-color: transparent;
        color: {p['text_primary']};
        border: none;
        border-radius: 6px;
        text-align: left;
        padding: 7px 9px;
        min-height: 20px;
        font-size: 12px;
        font-weight: 600;
    }}

    QPushButton[variant="ops_cat_header"]:hover {{
        background-color: {p['bg_elevated']};
    }}

    QPushButton[variant="ops_cat_header"]:focus {{
        border: 1px solid {p['accent_primary']};
    }}

    QPushButton[variant="ops_item"] {{
        background-color: transparent;
        color: {p['text_secondary']};
        border: 1px solid transparent;
        border-left: 3px solid transparent;
        border-radius: 5px;
        text-align: left;
        padding: 5px 8px;
        min-height: 18px;
        font-size: 12px;
        font-weight: 500;
    }}

    QPushButton[variant="ops_item"]:hover {{
        background-color: {p['bg_elevated']};
        color: {p['text_primary']};
    }}

    QPushButton[variant="ops_item"]:focus {{
        border-color: {p['accent_primary']};
    }}

    QPushButton[variant="ops_item"][active="true"] {{
        background-color: {p['accent_primary_soft']};
        color: #F8FAFC;
        border: 1px solid {p['accent_primary_border']};
        border-left: 3px solid {p['accent_primary']};
        font-weight: 600;
    }}

    QPushButton[variant="back_nav"] {{
        background-color: {p['bg_elevated']};
        color: #93C5FD;
        border: 1px solid {p['border_subtle']};
        border-radius: 6px;
        padding: 5px 10px;
        min-height: 18px;
        font-size: 12px;
        font-weight: 600;
        text-align: left;
    }}

    QPushButton[variant="back_nav"]:hover {{
        background-color: {p['accent_primary_soft']};
        border-color: {p['accent_primary_border']};
        color: #F8FAFC;
    }}

    QPushButton[variant="back_nav"]:focus {{
        border: 1px solid {p['accent_primary']};
    }}

    QPushButton[variant="cat_header"],
    QPushButton[variant="editor_cat_header"] {{
        background-color: transparent;
        color: {p['text_muted']};
        border: 1px solid transparent;
        border-radius: 5px;
        text-align: left;
        padding: 7px 8px 3px 8px;
        min-height: 16px;
        font-size: 10.5px;
        font-weight: 700;
        letter-spacing: 0.9px;
    }}

    QPushButton[variant="editor_cat_header"] {{
        padding: 7px 4px 3px 4px;
        font-size: 9.5px;
        letter-spacing: 0.25px;
    }}

    QPushButton[variant="cat_header"]:hover,
    QPushButton[variant="editor_cat_header"]:hover {{
        color: {p['text_primary']};
        background-color: {p['bg_surface']};
    }}

    QPushButton[variant="pill"] {{
        background-color: {p['bg_elevated']};
        color: {p['text_secondary']};
        border: 1px solid {p['border_subtle']};
        border-radius: 6px;
        padding: 5px 10px;
        font-size: 12px;
        font-weight: 500;
        text-align: left;
    }}

    QPushButton[variant="pill"]:hover {{
        background-color: {p['accent_primary_soft']};
        color: {p['text_primary']};
        border-color: {p['accent_primary_border']};
    }}

    QLineEdit#SidebarSearch, QLineEdit#PaletteSearch {{
        background-color: {p['bg_well']};
        color: {p['text_primary']};
        border: 1px solid {p['border_subtle']};
        border-radius: 7px;
        padding: 6px 10px;
        font-size: 12.5px;
    }}

    QLineEdit#SidebarSearch:focus, QLineEdit#PaletteSearch:focus {{
        border: 1px solid {p['accent_primary']};
    }}

    QTabWidget#InspectorTabs::pane {{
        border: none;
        border-top: 1px solid {p['border_subtle']};
        background-color: {p['bg_surface']};
    }}

    QTabWidget#InspectorTabs QTabBar::tab {{
        background-color: transparent;
        color: {p['text_secondary']};
        padding: 7px 3px;
        border-bottom: 2px solid transparent;
        font-weight: 600;
        font-size: 11px;
    }}

    QTabWidget#InspectorTabs QTabBar::tab:focus {{
        outline: 1px solid {p['accent_primary']};
    }}

    QTabWidget#InspectorTabs QTabBar::tab:hover {{
        color: {p['text_primary']};
        background-color: {p['bg_elevated']};
    }}

    QTabWidget#InspectorTabs QTabBar::tab:selected {{
        color: #93C5FD;
        border-bottom: 2px solid {p['accent_primary']};
        background-color: {p['bg_surface']};
    }}

    QSplitter::handle {{
        background-color: {p['border_subtle']};
        width: 2px;
    }}

    QSplitter::handle:hover {{
        background-color: {p['accent_primary']};
    }}

    QDialog#CommandPalette {{
        background-color: {p['bg_surface']};
        border: 1px solid {p['border_focus']};
        border-radius: 10px;
    }}

    QListWidget#SearchResults {{
        background-color: {p['bg_well']};
        border: 1px solid {p['border_subtle']};
        border-radius: 7px;
        outline: none;
        padding: 4px;
    }}

    QListWidget#SearchResults::item {{
        padding: 8px 10px;
        border-radius: 6px;
        color: {p['text_primary']};
    }}

    QListWidget#SearchResults::item:hover {{
        background-color: {p['bg_elevated']};
    }}

    QListWidget#SearchResults::item:selected {{
        background-color: {p['accent_primary_soft']};
        border: 1px solid {p['accent_primary_border']};
        color: {p['text_primary']};
    }}

    QSpinBox, QDoubleSpinBox {{
        background-color: {p['bg_well']};
        color: {p['text_primary']};
        border: 1px solid {p['border_subtle']};
        border-radius: 6px;
        padding: 4px 22px 4px 8px;
        font-family: {FONT_MONO};
        min-height: 26px;
    }}

    QComboBox {{
        background-color: {p['bg_well']};
        color: {p['text_primary']};
        border: 1px solid {p['border_subtle']};
        border-radius: 6px;
        padding: 4px 26px 4px 9px;
        font-family: {FONT_MONO};
        min-height: 26px;
    }}

    QComboBox:hover {{
        border-color: {p['border_focus']};
    }}

    QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
        border: 1px solid {p['accent_primary']};
    }}

    QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{
        background-color: #10131A;
        color: {p['text_muted']};
        border-color: #1A202C;
    }}

    QSpinBox::up-button, QDoubleSpinBox::up-button {{
        subcontrol-origin: border;
        subcontrol-position: top right;
        width: 18px;
        background-color: {p['bg_elevated']};
        border-left: 1px solid {p['border_subtle']};
        border-bottom: 1px solid {p['border_subtle']};
        border-top-right-radius: 5px;
    }}

    QSpinBox::down-button, QDoubleSpinBox::down-button {{
        subcontrol-origin: border;
        subcontrol-position: bottom right;
        width: 18px;
        background-color: {p['bg_elevated']};
        border-left: 1px solid {p['border_subtle']};
        border-bottom-right-radius: 5px;
    }}

    QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
    QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
        background-color: {p['bg_hover']};
    }}

    QSpinBox::up-button:disabled, QDoubleSpinBox::up-button:disabled,
    QSpinBox::down-button:disabled, QDoubleSpinBox::down-button:disabled {{
        background-color: #141821;
        border-color: #1A202C;
    }}

    QComboBox::drop-down {{
        subcontrol-origin: border;
        subcontrol-position: top right;
        border: none;
        border-left: 1px solid {p['border_subtle']};
        border-top-right-radius: 5px;
        border-bottom-right-radius: 5px;
        background-color: {p['bg_elevated']};
        width: 22px;
    }}

    {arrow_qss}

    QComboBox QAbstractItemView {{
        background-color: {p['bg_elevated']};
        color: {p['text_primary']};
        border: 1px solid {p['border_focus']};
        selection-background-color: {p['accent_primary_soft']};
        selection-color: {p['text_primary']};
    }}

    QSlider::groove:horizontal {{
        height: 6px;
        background: {p['bg_well']};
        border: 1px solid {p['border_subtle']};
        border-radius: 3px;
    }}

    QSlider::groove:horizontal:disabled {{
        background: #10131A;
        border-color: #1A202C;
    }}

    QSlider::handle:horizontal {{
        background: {p['accent_primary']};
        border: none;
        width: 14px;
        height: 14px;
        margin: -5px 0;
        border-radius: 7px;
    }}

    QSlider::handle:horizontal:focus {{
        border: 2px solid #93C5FD;
    }}

    QSlider::handle:horizontal:disabled {{
        background: {p['text_muted']};
    }}

    QSlider::sub-page:horizontal {{
        background: {p['accent_primary']};
        border-radius: 3px;
    }}

    QSlider::sub-page:horizontal:disabled {{
        background: {p['border_subtle']};
    }}

    QRadioButton {{
        spacing: 8px;
        color: {p['text_primary']};
        background-color: transparent;
    }}

    QRadioButton:focus {{
        color: #93C5FD;
    }}

    QRadioButton:disabled {{
        color: {p['text_muted']};
    }}

    QRadioButton::indicator:disabled {{
        border-color: {p['border_subtle']};
        background-color: #14181F;
    }}

    QRadioButton::indicator:checked:disabled {{
        border: 4px solid {p['accent_primary_border']};
        background-color: #14181F;
    }}

    QRadioButton::indicator {{
        width: 14px;
        height: 14px;
        border-radius: 7px;
        border: 1px solid {p['border_focus']};
        background-color: {p['bg_well']};
    }}

    QRadioButton::indicator:checked {{
        border: 4px solid {p['accent_primary']};
        background-color: {p['text_primary']};
    }}

    QCheckBox {{
        spacing: 8px;
        color: {p['text_primary']};
        background-color: transparent;
    }}

    QCheckBox:focus {{
        color: #93C5FD;
    }}

    QCheckBox:disabled {{
        color: {p['text_muted']};
    }}

    QCheckBox::indicator {{
        width: 15px;
        height: 15px;
        border-radius: 4px;
        border: 1px solid {p['border_focus']};
        background-color: {p['bg_well']};
    }}

    QCheckBox::indicator:checked {{
        border: 1px solid {p['accent_primary']};
        background-color: {p['accent_primary']};
    }}

    QCheckBox::indicator:disabled {{
        border-color: {p['border_subtle']};
        background-color: #14181F;
    }}

    QCheckBox::indicator:checked:disabled {{
        border: 1px solid {p['accent_primary_border']};
        background-color: {p['accent_primary_soft']};
    }}

    QTableWidget {{
        background-color: {p['bg_well']};
        color: {p['text_primary']};
        border: 1px solid {p['border_subtle']};
        border-radius: 6px;
        gridline-color: #1E2432;
        font-family: {FONT_MONO};
        font-size: 12px;
    }}

    QHeaderView::section {{
        background-color: {p['bg_elevated']};
        color: {p['text_secondary']};
        border: none;
        border-bottom: 1px solid {p['border_subtle']};
        padding: 5px 8px;
        font-weight: 600;
    }}

    QScrollArea {{
        border: none;
        background-color: transparent;
    }}

    QScrollBar:vertical {{
        background: transparent;
        width: 8px;
        margin: 2px;
    }}

    QScrollBar::handle:vertical {{
        background: {p['border_subtle']};
        border-radius: 4px;
        min-height: 24px;
    }}

    QScrollBar::handle:vertical:hover {{
        background: {p['border_focus']};
    }}

    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0px;
    }}

    QScrollBar:horizontal {{
        background: transparent;
        height: 8px;
        margin: 2px;
    }}

    QScrollBar::handle:horizontal {{
        background: {p['border_subtle']};
        border-radius: 4px;
        min-width: 24px;
    }}

    QStatusBar {{
        background-color: {p['bg_sidebar']};
        color: {p['text_secondary']};
        border-top: 1px solid {p['border_subtle']};
        font-size: 12px;
    }}

    QToolTip {{
        background-color: {p['bg_elevated']};
        color: {p['text_primary']};
        border: 1px solid {p['border_focus']};
        padding: 4px 8px;
        border-radius: 5px;
    }}

    QMessageBox {{
        background-color: {p['bg_surface']};
    }}
    """
