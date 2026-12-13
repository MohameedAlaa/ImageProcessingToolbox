# ============================================================
# PIXELLAB EDITOR STUDIO: INDEPENDENT DOCUMENT & HISTORY MODEL
# SEARCH TAG: PX:EDITOR:DOCUMENT
# PURPOSE: Maintain Editor Studio's isolated original image, working buffer,
#          non-destructive live preview, bounded Undo/Redo history, and export.
# ============================================================
"""Isolated non-destructive document state and Undo/Redo history for Editor Studio."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from core.image_io import save_image
from core.validation import validate_image
from editor.selection import SelectionState, clamp_selection


@dataclass(frozen=True)
class HistoryEntry:
    """Immutable snapshot of a committed Editor Studio state."""

    label: str
    image: np.ndarray


class EditorDocument:
    """Self-contained image document and history stack isolated from ``core.ImageState``."""

    MAX_HISTORY: int = 30
    MAX_HISTORY_BYTES: int = 512 * 1024 * 1024  # 512 MB cap to protect RAM on 4K RGBA sessions

    def __init__(self) -> None:
        self._original_image: np.ndarray | None = None
        self._source_path: str = ""
        self._history: list[HistoryEntry] = []
        self._history_index: int = -1
        self._preview_image: np.ndarray | None = None
        self._preview_label: str = ""
        self._selection: SelectionState = SelectionState()
        self._revision: int = 0

    def load_image(self, image: np.ndarray, source_path: str = "") -> None:
        """Initialize document with a fresh immutable original image and initial history root."""
        validate_image(image)
        orig = image.copy()
        orig.setflags(write=False)
        self._original_image = orig
        self._source_path = str(source_path)
        self._history = [HistoryEntry(label="Original Image", image=image.copy())]
        self._history_index = 0
        self._preview_image = None
        self._preview_label = ""
        self._selection = SelectionState()
        self._revision += 1

    def clear(self) -> None:
        """Reset document to empty unloaded state."""
        self._original_image = None
        self._source_path = ""
        self._history = []
        self._history_index = -1
        self._preview_image = None
        self._preview_label = ""
        self._selection = SelectionState()
        self._revision += 1

    def has_image(self) -> bool:
        """Return ``True`` when an image is currently loaded in Editor Studio."""
        return self._original_image is not None and 0 <= self._history_index < len(self._history)

    @property
    def source_path(self) -> str:
        """Filesystem path or descriptive origin label of the loaded image."""
        return self._source_path

    @property
    def revision(self) -> int:
        """Monotonic counter incremented whenever loaded source or committed state changes."""
        return self._revision

    @property
    def history_count(self) -> int:
        """Total number of committed history entries."""
        return len(self._history)

    @property
    def history_index(self) -> int:
        """Index of the currently active history entry."""
        return self._history_index

    @property
    def current_label(self) -> str:
        """Label of the current committed history state."""
        if not self.has_image():
            return "No Image"
        return self._history[self._history_index].label

    @property
    def history_memory_bytes(self) -> int:
        """Total uncompressed memory occupied by committed history snapshots."""
        return sum(int(entry.image.nbytes) for entry in self._history)

    @property
    def history_labels(self) -> list[str]:
        """Ordered labels of all retained history states."""
        return [entry.label for entry in self._history]

    @property
    def history_entries(self) -> tuple[tuple[int, str, bool], ...]:
        """Return ``(index, label, is_current)`` tuples for the History panel."""
        return tuple(
            (idx, entry.label, idx == self._history_index)
            for idx, entry in enumerate(self._history)
        )

    @property
    def selection(self) -> SelectionState:
        """Current image-coordinate selection specification."""
        return self._selection

    def get_original_image(self) -> np.ndarray | None:
        """Return a defensive copy of the untouched original uploaded image."""
        if self._original_image is None:
            return None
        return self._original_image.copy()

    def get_working_image(self) -> np.ndarray | None:
        """Return a defensive copy of the latest committed working image."""
        if not self.has_image():
            return None
        return self._history[self._history_index].image.copy()

    def get_display_image(self) -> np.ndarray | None:
        """Return the active uncommitted preview if present, else the working image."""
        if self._preview_image is not None:
            return self._preview_image.copy()
        return self.get_working_image()

    def has_preview(self) -> bool:
        """Return ``True`` when an uncommitted preview awaits Apply or Cancel."""
        return self._preview_image is not None

    @property
    def preview_label(self) -> str:
        """Human-readable label describing the active uncommitted preview."""
        return self._preview_label

    def set_preview(self, image: np.ndarray, label: str = "Preview") -> None:
        """Store an uncommitted preview without appending to Undo/Redo history."""
        if not self.has_image():
            raise RuntimeError("Cannot preview without an open image in Editor Studio.")
        validate_image(image)
        self._preview_image = image.copy()
        self._preview_label = label

    def cancel_preview(self) -> bool:
        """Discard any pending uncommitted preview."""
        had_preview = self._preview_image is not None
        self._preview_image = None
        self._preview_label = ""
        return had_preview

    def commit_preview(self, label: str | None = None) -> bool:
        """Promote the active preview into committed Undo/Redo history."""
        if self._preview_image is None:
            return False
        committed_label = label or self._preview_label or "Edit"
        img = self._preview_image.copy()
        self._preview_image = None
        self._preview_label = ""
        self.commit_image(img, label=committed_label)
        return True

    def commit_image(self, image: np.ndarray, label: str) -> None:
        """Commit ``image`` onto the history stack, truncating any forward redo branch."""
        if not self.has_image():
            raise RuntimeError("Cannot commit edit without an open image in Editor Studio.")
        validate_image(image)
        self._preview_image = None
        self._preview_label = ""

        # Discard redo branch if user commits a new edit after undoing.
        if self._history_index < len(self._history) - 1:
            self._history = self._history[: self._history_index + 1]

        self._history.append(HistoryEntry(label=label, image=image.copy()))
        while (
            len(self._history) > self.MAX_HISTORY
            or self.history_memory_bytes > self.MAX_HISTORY_BYTES
        ) and len(self._history) > 2:
            # Evict oldest snapshot while retaining at least root/previous state on huge images.
            self._history.pop(0)
        self._history_index = len(self._history) - 1

        # Ensure selection stays bounded inside any resized/cropped dimensions.
        h, w = image.shape[:2]
        if self._selection.is_active:
            self._selection = clamp_selection(self._selection, img_w=w, img_h=h)
        self._revision += 1

    def can_undo(self) -> bool:
        """Return ``True`` when at least one earlier state exists in history."""
        return self._history_index > 0

    def can_redo(self) -> bool:
        """Return ``True`` when a previously undone state exists forward in history."""
        return 0 <= self._history_index < len(self._history) - 1

    def undo(self) -> bool:
        """Step backward one committed edit state, clearing any active preview."""
        self.cancel_preview()
        if not self.can_undo():
            return False
        self._history_index -= 1
        img = self._history[self._history_index].image
        if self._selection.is_active:
            self._selection = clamp_selection(self._selection, img_w=img.shape[1], img_h=img.shape[0])
        self._revision += 1
        return True

    def redo(self) -> bool:
        """Step forward one undone edit state, clearing any active preview."""
        self.cancel_preview()
        if not self.can_redo():
            return False
        self._history_index += 1
        img = self._history[self._history_index].image
        if self._selection.is_active:
            self._selection = clamp_selection(self._selection, img_w=img.shape[1], img_h=img.shape[0])
        self._revision += 1
        return True

    def jump_to_history(self, index: int) -> bool:
        """Jump directly to committed history entry ``index``, discarding active preview."""
        self.cancel_preview()
        if not self.has_image() or not (0 <= index < len(self._history)):
            return False
        if index == self._history_index:
            return False
        self._history_index = index
        img = self._history[self._history_index].image
        if self._selection.is_active:
            self._selection = clamp_selection(self._selection, img_w=img.shape[1], img_h=img.shape[0])
        self._revision += 1
        return True

    def reset_all(self) -> bool:
        """Restore working state back to original uploaded image as an undoable commit."""
        if not self.has_image() or self._original_image is None:
            return False
        self.cancel_preview()
        self._selection = SelectionState()
        working = self.get_working_image()
        if working is not None and working.shape == self._original_image.shape and np.array_equal(working, self._original_image):
            return False
        self.commit_image(self._original_image.copy(), label="Reset to Original")
        return True

    def set_selection(self, sel: SelectionState) -> SelectionState:
        """Clamp and store ``sel`` against current working image dimensions."""
        working = self.get_working_image()
        if working is None:
            self._selection = SelectionState()
            return self._selection
        self._selection = clamp_selection(sel, img_w=working.shape[1], img_h=working.shape[0])
        return self._selection

    def clear_selection(self) -> None:
        """Clear any active rectangular or elliptical selection."""
        self._selection = SelectionState()

    def invert_selection(self) -> SelectionState:
        """Toggle ``inverted`` flag on an active selection."""
        if not self._selection.is_active:
            return self._selection
        self._selection = SelectionState(
            shape=self._selection.shape,
            x=self._selection.x,
            y=self._selection.y,
            width=self._selection.width,
            height=self._selection.height,
            inverted=not self._selection.inverted,
            feather_radius=self._selection.feather_radius,
        )
        return self._selection

    def export_image(self, path: str | Path) -> Path:
        """Write current rendered result (or working image) cleanly without overwriting source."""
        display = self.get_display_image()
        if display is None:
            raise RuntimeError("No image loaded to export from Editor Studio.")
        out_path = Path(path)
        if not out_path.suffix:
            out_path = out_path.with_suffix(".png")
        return save_image(display, out_path)

