# ============================================================
# PIXELLAB GUI WIDGET: MATPLOTLIB HISTOGRAM CANVAS
# SEARCH TAG: PX:GUI:HISTOGRAM_CANVAS
# PURPOSE: Render dark-themed single and before/after 256-bin histograms in Qt.
# ============================================================
"""Dark-themed Matplotlib histogram canvas embedded in PySide6."""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import QFrame, QVBoxLayout

from ui.styles.theme import PALETTE


class HistogramCanvas(QFrame):
    """Embeds a dark-mode Matplotlib bar chart for 0..255 intensity histograms."""

    def __init__(self, parent: QFrame | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("SurfaceCard")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)

        self._figure = Figure(figsize=(6.4, 2.2), dpi=100, constrained_layout=True)
        self._figure.patch.set_facecolor(PALETTE["bg_surface"])
        self._canvas = FigureCanvasQTAgg(self._figure)
        self._canvas.setMinimumHeight(190)
        layout.addWidget(self._canvas)

        self.clear_plot()

    def _style_axis(self, ax, title: str) -> None:
        ax.set_facecolor(PALETTE["bg_well"])
        ax.set_title(title, color=PALETTE["text_primary"], fontsize=10, fontweight="bold", pad=8)
        ax.set_xlabel("Intensity (0–255)", color=PALETTE["text_secondary"], fontsize=8.5)
        ax.set_ylabel("Pixel Count", color=PALETTE["text_secondary"], fontsize=8.5)
        ax.set_xlim(-1, 256)
        ax.tick_params(colors=PALETTE["text_secondary"], labelsize=8)
        ax.grid(True, axis="y", color=PALETTE["border_subtle"], linestyle="--", linewidth=0.6, alpha=0.7)
        for spine in ax.spines.values():
            spine.set_color(PALETTE["border_subtle"])

    def plot_single(self, histogram: np.ndarray, title: str = "Grayscale Intensity Histogram") -> None:
        """Plot a single 256-bin histogram."""
        self._figure.clear()
        ax = self._figure.add_subplot(1, 1, 1)
        bins = np.arange(256)
        ax.bar(bins, histogram, width=1.0, color=PALETTE["accent_primary"], alpha=0.92)
        self._style_axis(ax, title)
        self._canvas.draw_idle()

    def plot_comparison(
        self,
        original_hist: np.ndarray,
        equalized_hist: np.ndarray,
        orig_title: str = "Original Histogram",
        eq_title: str = "Equalized Histogram",
    ) -> None:
        """Plot before and after histograms side by side."""
        self._figure.clear()
        bins = np.arange(256)

        ax1 = self._figure.add_subplot(1, 2, 1)
        ax1.bar(bins, original_hist, width=1.0, color=PALETTE["accent_primary"], alpha=0.90)
        self._style_axis(ax1, orig_title)

        ax2 = self._figure.add_subplot(1, 2, 2)
        ax2.bar(bins, equalized_hist, width=1.0, color=PALETTE["accent_secondary"], alpha=0.90)
        self._style_axis(ax2, eq_title)

        self._canvas.draw_idle()

    def plot_contrast_stretching(
        self,
        original_hist: np.ndarray,
        stretched_hist: np.ndarray,
        r_values: np.ndarray,
        s_float: np.ndarray,
        levels: int,
    ) -> None:
        """Plot input histogram, piecewise transfer function s(r), and output histogram."""
        self._figure.clear()
        bins = np.arange(256)

        ax1 = self._figure.add_subplot(1, 3, 1)
        ax1.bar(bins, original_hist, width=1.0, color=PALETTE["accent_primary"], alpha=0.90)
        self._style_axis(ax1, "Input Histogram")

        ax2 = self._figure.add_subplot(1, 3, 2)
        ax2.set_facecolor(PALETTE["bg_well"])
        ax2.plot(r_values, s_float, color="#F59E0B", linewidth=2.0, label="s(r)")
        ax2.plot([0, levels - 1], [0, levels - 1], color=PALETTE["text_muted"], linestyle=":", linewidth=1.0)
        ax2.set_title(f"Transfer s(r) (L={levels})", color=PALETTE["text_primary"], fontsize=10, fontweight="bold", pad=8)
        ax2.set_xlabel("Input r", color=PALETTE["text_secondary"], fontsize=8.5)
        ax2.set_ylabel("Output s", color=PALETTE["text_secondary"], fontsize=8.5)
        ax2.set_xlim(0, max(1, levels - 1))
        ax2.set_ylim(0, max(1, levels - 1))
        ax2.tick_params(colors=PALETTE["text_secondary"], labelsize=8)
        ax2.grid(True, color=PALETTE["border_subtle"], linestyle="--", linewidth=0.6, alpha=0.7)
        for spine in ax2.spines.values():
            spine.set_color(PALETTE["border_subtle"])

        ax3 = self._figure.add_subplot(1, 3, 3)
        ax3.bar(bins, stretched_hist, width=1.0, color=PALETTE["accent_secondary"], alpha=0.90)
        self._style_axis(ax3, "Stretched")
        for ax in (ax1, ax2, ax3):
            ax.title.set_fontsize(8.5)
        ax1.set_title("Input", color=PALETTE["text_primary"], fontsize=8.5, fontweight="bold", pad=6)
        ax2.set_title(f"s(r) (L={levels})", color=PALETTE["text_primary"], fontsize=8.5, fontweight="bold", pad=6)
        ax3.set_title("Stretched", color=PALETTE["text_primary"], fontsize=8.5, fontweight="bold", pad=6)

        self._canvas.draw_idle()

    def clear_plot(self, message: str = "Run operation to visualize histogram") -> None:
        """Clear the chart and display an empty state message."""
        self._figure.clear()
        ax = self._figure.add_subplot(1, 1, 1)
        ax.set_facecolor(PALETTE["bg_well"])
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(PALETTE["border_subtle"])
        ax.text(
            0.5,
            0.5,
            message,
            transform=ax.transAxes,
            ha="center",
            va="center",
            color=PALETTE["text_muted"],
            fontsize=10,
        )
        self._canvas.draw_idle()
