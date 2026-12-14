# ============================================================
# PIXELLAB GUI WIDGET: TOOL SEARCH COMMAND PALETTE
# SEARCH TAG: PX:GUI:TOOL_SEARCH
# PURPOSE: Fast Ctrl+K modal search across all 33 image processing operations & workspaces.
# ============================================================
"""Keyboard-first Tool Search modal (Ctrl+K) for PixelLab Studio."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QEvent, QObject, Qt, Signal
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
    QWidget,
)


@dataclass(frozen=True)
class ToolSearchEntry:
    """Searchable metadata entry representing one tool page."""

    tool_id: str
    title: str
    category: str
    subtitle: str
    keywords: str = ""


class ToolSearchDialog(QDialog):
    """Command-palette style quick launcher filtering all 33 Studio tools & workspaces."""

    tool_selected = Signal(str)

    def __init__(
        self,
        entries: list[ToolSearchEntry],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._entries = entries
        self.setObjectName("CommandPalette")
        self.setWindowTitle("Search Tools")
        self.setModal(True)
        self.setMinimumSize(540, 380)
        self.resize(580, 420)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        header = QHBoxLayout()
        title = QLabel("Quick Tool Search")
        title.setObjectName("SectionTitle")
        hint = QLabel("↑↓ Navigate  ·  Enter Open  ·  Esc Close")
        hint.setObjectName("MutedText")
        header.addWidget(title)
        header.addStretch(1)
        header.addWidget(hint)
        root.addLayout(header)

        self.search_input = QLineEdit()
        self.search_input.setObjectName("PaletteSearch")
        self.search_input.setAccessibleName("Quick Tool Search Input")
        self.search_input.setPlaceholderText(
            "Search Dashboard tools, Editor tools (Noise, Crop, Ops), or Plate OCR..."
        )
        self.search_input.textChanged.connect(self._apply_filter)
        self.search_input.installEventFilter(self)
        root.addWidget(self.search_input)

        self.results_list = QListWidget()
        self.results_list.setObjectName("SearchResults")
        self.results_list.setAccessibleName("Tool Search Results")
        self.results_list.itemActivated.connect(self._activate_item)
        root.addWidget(self.results_list, stretch=1)

        self._apply_filter("")

    def open_and_focus(self) -> None:
        """Clear previous query, focus input, and show dialog modally."""
        self.search_input.clear()
        self._apply_filter("")
        self.search_input.setFocus()
        self.exec()

    def filter_entries(self, query: str) -> list[ToolSearchEntry]:
        """Return matching entries ordered with prefix/title matches first."""
        q = query.strip().lower()
        if not q:
            return list(self._entries)
        tokens = [tok for tok in q.split() if tok]
        scored: list[tuple[int, ToolSearchEntry]] = []
        for entry in self._entries:
            title_l = entry.title.lower()
            cat_l = entry.category.lower()
            sub_l = entry.subtitle.lower()
            kw_l = entry.keywords.lower()
            haystack = f"{title_l} {cat_l} {sub_l} {kw_l}"
            if q in title_l or q in cat_l or q in sub_l or q in kw_l:
                score = 0 if title_l.startswith(q) else (1 if q in title_l else 2)
                scored.append((score, entry))
            elif len(tokens) > 1 and all(tok in haystack for tok in tokens):
                score = 1 if all(tok in title_l for tok in tokens) else 3
                scored.append((score, entry))
        scored.sort(key=lambda pair: pair[0])
        return [entry for _, entry in scored]

    def _apply_filter(self, query: str) -> None:
        self.results_list.clear()
        matches = self.filter_entries(query)
        for entry in matches:
            item = QListWidgetItem(f"{entry.title}   —   {entry.category}")
            item.setData(Qt.ItemDataRole.UserRole, entry.tool_id)
            item.setToolTip(entry.subtitle)
            self.results_list.addItem(item)
        if self.results_list.count() > 0:
            self.results_list.setCurrentRow(0)

    def _activate_item(self, item: QListWidgetItem | None) -> None:
        if item is None:
            return
        tool_id = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(tool_id, str) and tool_id:
            self.tool_selected.emit(tool_id)
            self.accept()

    def activate_current(self) -> bool:
        """Emit ``tool_selected`` for the currently highlighted item if present."""
        item = self.results_list.currentItem()
        if item is None:
            return False
        self._activate_item(item)
        return True

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self.search_input and event.type() == QEvent.Type.KeyPress:
            assert isinstance(event, QKeyEvent)
            key = event.key()
            if key == Qt.Key.Key_Down:
                row = self.results_list.currentRow()
                if row + 1 < self.results_list.count():
                    self.results_list.setCurrentRow(row + 1)
                return True
            if key == Qt.Key.Key_Up:
                row = self.results_list.currentRow()
                if row > 0:
                    self.results_list.setCurrentRow(row - 1)
                return True
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self.activate_current()
                return True
        return super().eventFilter(watched, event)
