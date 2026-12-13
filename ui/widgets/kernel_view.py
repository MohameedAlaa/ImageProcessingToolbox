# ============================================================
# PIXELLAB GUI WIDGET: KERNEL & MATRIX GRID VIEW
# SEARCH TAG: PX:GUI:KERNEL_VIEW
# PURPOSE: Visualize 2D convolution kernels (with divisor) and 2x3 affine matrices.
# ============================================================
"""Visual matrix grid widget for convolution kernels and affine matrices."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QLabel, QVBoxLayout


class KernelMatrixView(QFrame):
    """Renders a 2D numeric matrix (kernel or affine transform) with optional divisor badge."""

    def __init__(
        self,
        title: str,
        matrix: np.ndarray,
        divisor: int | float | None = None,
        precision: int = 0,
        parent: QFrame | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("KernelCard")
        self.setMinimumWidth(0)
        self._precision = precision

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 10)
        root.setSpacing(6)

        header = QHBoxLayout()
        self._title_label = QLabel(title)
        self._title_label.setObjectName("SectionTitle")
        self._title_label.setWordWrap(True)
        header.addWidget(self._title_label, stretch=1)

        self._divisor_badge = QLabel("")
        self._divisor_badge.setObjectName("DivisorBadge")
        header.addWidget(self._divisor_badge)
        root.addLayout(header)

        self._grid = QGridLayout()
        self._grid.setSpacing(3)
        root.addLayout(self._grid)

        self.set_matrix(matrix, divisor=divisor, precision=precision)

    def set_matrix(
        self,
        matrix: np.ndarray,
        divisor: int | float | None = None,
        precision: int | None = None,
    ) -> None:
        """Rebuild the matrix cell grid with updated values."""
        if precision is not None:
            self._precision = precision

        while self._grid.count():
            item = self._grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()

        if divisor is not None:
            self._divisor_badge.setText(f"÷ {divisor}")
            self._divisor_badge.show()
        else:
            self._divisor_badge.hide()

        arr = np.asarray(matrix)
        rows, cols = arr.shape
        for r in range(rows):
            for c in range(cols):
                val = float(arr[r, c])
                text = f"{int(round(val))}" if self._precision == 0 else f"{val:.{self._precision}f}"
                cell = QFrame()
                cell.setObjectName("MatrixCell")
                cell.setMinimumWidth(0)
                cell_layout = QVBoxLayout(cell)
                cell_layout.setContentsMargins(2, 4, 2, 4)
                lbl = QLabel(text)
                lbl.setObjectName("MonoValue")
                lbl.setStyleSheet("font-size: 11px;")
                lbl.setMinimumWidth(0)
                lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
                cell_layout.addWidget(lbl)
                self._grid.addWidget(cell, r, c)
