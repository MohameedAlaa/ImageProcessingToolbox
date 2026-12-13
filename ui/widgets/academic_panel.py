# ============================================================
# PIXELLAB GUI WIDGET: ACADEMIC EXPLANATION PANEL
# SEARCH TAG: PX:GUI:ACADEMIC_PANEL
# PURPOSE: Present operation overview, concept, formula/kernel, and live parameters.
# ============================================================
"""Academic Explanation Panel hosted inside the Studio Right Inspector."""

from __future__ import annotations

from PySide6.QtWidgets import QFrame, QLabel, QSizePolicy, QVBoxLayout


class AcademicPanel(QFrame):
    """Displays concept overview, formula/kernel, live parameters, and output meaning."""

    def __init__(
        self,
        overview: str,
        concept: str,
        formula: str,
        parameters_text: str,
        output_meaning: str,
        parent: QFrame | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("AcademicCard")
        self.setStyleSheet("QFrame#AcademicCard { border: none; background-color: transparent; }")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        title = QLabel("Academic Concept & Formula")
        title.setObjectName("SectionTitle")
        layout.addWidget(title)

        self._overview_label = self._add_field(layout, "WHAT IT DOES", overview)
        self._concept_label = self._add_field(layout, "BASIC CONCEPT", concept)

        formula_header = QLabel("FORMULA / KERNEL")
        formula_header.setObjectName("CategoryHeader")
        formula_header.setStyleSheet("padding: 4px 0px 0px 0px;")
        layout.addWidget(formula_header)

        formula_box = QFrame()
        formula_box.setObjectName("FormulaBox")
        formula_layout = QVBoxLayout(formula_box)
        formula_layout.setContentsMargins(10, 8, 10, 8)
        self._formula_label = QLabel(formula)
        self._formula_label.setObjectName("FormulaLabel")
        self._formula_label.setWordWrap(True)
        self._formula_label.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Minimum,
        )
        formula_layout.addWidget(self._formula_label)
        layout.addWidget(formula_box)

        self._params_label = self._add_field(layout, "ACTIVE PARAMETERS", parameters_text)
        self._output_label = self._add_field(layout, "EXPECTED OUTPUT", output_meaning)
        layout.addStretch(1)

    @staticmethod
    def _add_field(parent_layout: QVBoxLayout, heading: str, text: str) -> QLabel:
        head = QLabel(heading)
        head.setObjectName("CategoryHeader")
        head.setStyleSheet("padding: 4px 0px 0px 0px;")
        parent_layout.addWidget(head)

        body = QLabel(text)
        body.setWordWrap(True)
        body.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Minimum,
        )
        parent_layout.addWidget(body)
        return body

    def set_parameters(self, text: str) -> None:
        """Update the live active parameters summary."""
        self._params_label.setText(text)
