# ============================================================
# PIXELLAB TESTS: IMAGE VIEWER SCALING & ZOOM ACCURACY
# SEARCH TAG: PX:TEST:IMAGE_VIEWER
# PURPOSE: Verify native 100% display for 474x421, proportional fit, tiny boost, DPR & resize.
# ============================================================
"""Tests verifying ImageViewer fit policy, aspect preservation, and zoom readout accuracy."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from ui.widgets.comparison_canvas import ComparisonCanvas
from ui.widgets.image_viewer import ImageViewer


@pytest.fixture(scope="module")
def qt_app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_474x421_renders_near_native_100_percent_and_scales_on_resize(
    qt_app: QApplication,
) -> None:
    viewer = ImageViewer("Original Image", compact_header=True)
    viewer.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    viewer.resize(560, 520)
    viewer.show()
    qt_app.processEvents()

    img = np.zeros((421, 474, 3), dtype=np.uint8)
    img[:, :, 2] = 200
    viewer.set_image(img)
    qt_app.processEvents()

    shown = viewer._image_label.pixmap()
    assert shown is not None and not shown.isNull()
    ind_size = shown.deviceIndependentSize()
    # Inside 560x520 viewer, 474x421 fits at native 100% (never shrunk to 30%)
    assert abs(ind_size.width() - 474) <= 2
    assert abs(ind_size.height() - 421) <= 2
    assert viewer.zoom_percent() == 100
    assert "100%" in viewer._meta_label.text()

    # Shrink viewer -> proportionally downscales to fit without cropping & updates zoom readout
    viewer.resize(320, 320)
    qt_app.processEvents()
    shrunk = viewer._image_label.pixmap()
    assert shrunk is not None
    shrunk_size = shrunk.deviceIndependentSize()
    assert shrunk_size.width() < 320 and shrunk_size.height() < 320
    assert abs((shrunk_size.width() / shrunk_size.height()) - (474.0 / 421.0)) <= 0.03
    assert viewer.zoom_percent() < 100
    assert f"{viewer.zoom_percent()}%" in viewer._meta_label.text()

    viewer.close()


@pytest.mark.parametrize(
    "shape",
    [
        (32, 32),          # tiny grayscale
        (64, 64, 3),       # small RGB
        (1080, 1920, 3),   # large 1080p
        (240, 1267, 3),    # wide banner
        (900, 240),        # tall grayscale
    ],
)
def test_aspect_ratio_and_visibility_across_image_sizes(
    qt_app: QApplication, shape: tuple[int, ...]
) -> None:
    viewer = ImageViewer("Preview", compact_header=True)
    viewer.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    viewer.resize(520, 420)
    viewer.show()
    qt_app.processEvents()

    arr = np.full(shape, 160, dtype=np.uint8)
    viewer.set_image(arr)
    qt_app.processEvents()

    shown = viewer._image_label.pixmap()
    assert shown is not None and not shown.isNull()
    ind_w = shown.deviceIndependentSize().width()
    ind_h = shown.deviceIndependentSize().height()
    assert ind_w > 0 and ind_h > 0

    src_h, src_w = shape[:2]
    expected_ratio = src_w / src_h
    rendered_ratio = ind_w / ind_h
    assert abs(rendered_ratio - expected_ratio) / expected_ratio <= 0.03

    # Tiny images are visible without collapsing or blowing up beyond 4x
    if max(src_w, src_h) <= 64:
        assert ind_w >= src_w
        assert viewer.zoom_percent() <= 400

    viewer.clear()
    assert not viewer.has_image()
    assert viewer.zoom_percent() == 0
    viewer.close()


def test_comparison_canvas_modes_preserve_viewer_scaling(qt_app: QApplication) -> None:
    canvas = ComparisonCanvas()
    canvas.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    canvas.resize(780, 520)
    canvas.show()
    qt_app.processEvents()

    rgb = np.zeros((421, 474, 3), dtype=np.uint8)
    gray = np.zeros((421, 474), dtype=np.uint8)
    canvas.original_viewer.set_image(rgb)
    canvas.processed_viewer.set_image(gray)
    qt_app.processEvents()

    side_pct = canvas.original_viewer.zoom_percent()
    assert side_pct > 50

    canvas.set_view_mode("original")
    qt_app.processEvents()
    single_pct = canvas.original_viewer.zoom_percent()
    assert single_pct >= side_pct
    assert canvas.processed_viewer.isHidden()

    canvas.set_view_mode("processed")
    qt_app.processEvents()
    assert canvas.original_viewer.isHidden()
    assert canvas.processed_viewer.zoom_percent() >= side_pct

    canvas.close()
