# ============================================================
# PIXELLAB OPERATION: CONNECTIVITY, DISTANCES, M-PATH & CCL
# SEARCH TAG: PX:BASICS:CONNECTIVITY_ANALYSIS
# ORIGINAL SOURCE: Lecture W4 (Pixel Relationships, Adjacency, Paths, Distances & CCL)
# PURPOSE: Compute 4/8/m-adjacency, D4/D8/De distances, shortest m-path, and CCL.
# ============================================================
"""Connectivity, Distance Measures, Shortest m-Path, and Connected Component Labeling (W4).

Implements the exact Lecture W4 definitions:
- 4-adjacency: |r1 - r2| + |c1 - c2| == 1 with both intensities in V.
- 8-adjacency: max(|r1 - r2|, |c1 - c2|) == 1 with both intensities in V.
- m-adjacency: 4-adjacent, OR diagonally adjacent when their common 4-neighbors
  contain NO pixel belonging to the connectivity set V.
- Distances:
    - Euclidean:  D_e(p, q) = sqrt((r1 - r2)^2 + (c1 - c2)^2)
    - City Block: D_4(p, q) = |r1 - r2| + |c1 - c2|
    - Chessboard: D_8(p, q) = max(|r1 - r2|, |c1 - c2|)
- Shortest m-path via BFS over m-adjacent pixels in V, returning ``"Not Possible"``
  when no valid path exists.
- Connected Component Labeling (CCL) with configurable connectivity set V and
  4-connectivity as the lecture default.
"""

from __future__ import annotations

from collections import deque
import math
from typing import Any

import cv2
import numpy as np

from core.validation import ensure_grayscale, validate_image

VALID_CONNECTIVITIES: tuple[str, ...] = ("4", "8", "m")
DEFAULT_CONNECTIVITY: str = "4"
DEFAULT_V_MIN: int = 128
DEFAULT_V_MAX: int = 255

# Exact Lecture W5 p.1 sub-image (5x8) with V = {26, 31, 58, 56, 87, 89}
LECTURE_W5_V_SET: set[int] = {26, 31, 58, 56, 87, 89}
LECTURE_W5_SUBIMAGE: np.ndarray = np.array(
    [
        [2, 3, 1, 2, 0, 87, 1, 1],
        [1, 87, 20, 0, 17, 89, 0, 2],
        [1, 26, 31, 31, 40, 56, 0, 0],
        [0, 31, 58, 56, 26, 58, 2, 0],
        [0, 58, 1, 1, 1, 0, 1, 1],
    ],
    dtype=np.uint8,
)

# Exact Lecture W4 p.1 matrix (8x11) with V = {0, 1, 2, 3, 4, 6, 40}
LECTURE_W4_V_SET: set[int] = {0, 1, 2, 3, 4, 6, 40}
LECTURE_W4_MATRIX: np.ndarray = np.array(
    [
        [255, 210, 202, 205, 204, 201, 203, 206, 204, 219, 255],
        [253, 42, 2, 1, 0, 4, 1, 0, 1, 67, 252],
        [254, 49, 1, 0, 3, 0, 0, 2, 2, 70, 255],
        [255, 51, 0, 0, 0, 3, 0, 0, 3, 72, 255],
        [254, 47, 0, 6, 0, 0, 4, 0, 0, 75, 255],
        [255, 54, 0, 0, 2, 0, 3, 0, 0, 75, 249],
        [254, 40, 3, 1, 0, 3, 0, 0, 0, 65, 255],
        [255, 85, 39, 45, 39, 45, 43, 44, 43, 106, 252],
    ],
    dtype=np.uint8,
)

# Classic 4x4 matrix for quick m-path demonstration with V = {1}
LECTURE_M_PATH_GRID: np.ndarray = np.array(
    [
        [3, 1, 2, 1],
        [2, 2, 0, 2],
        [1, 2, 1, 1],
        [1, 0, 1, 2],
    ],
    dtype=np.uint8,
)


def _validate_point(point: tuple[int, int], rows: int, cols: int, name: str) -> tuple[int, int]:
    if not isinstance(point, (tuple, list)) or len(point) != 2:
        raise TypeError(f"{name} must be a (row, col) tuple of two integers.")
    r, c = point
    if isinstance(r, bool) or isinstance(c, bool) or not isinstance(r, (int, np.integer)) or not isinstance(c, (int, np.integer)):
        raise TypeError(f"{name} coordinates must be integers.")
    ri, ci = int(r), int(c)
    if not (0 <= ri < rows) or not (0 <= ci < cols):
        raise ValueError(f"{name} ({ri}, {ci}) out of bounds for shape ({rows}, {cols}).")
    return ri, ci


def compute_distances(p: tuple[int, int], q: tuple[int, int]) -> dict[str, float]:
    """Compute Euclidean (De), City Block (D4), and Chessboard (D8) distances between p and q."""
    if not isinstance(p, (tuple, list)) or not isinstance(q, (tuple, list)) or len(p) != 2 or len(q) != 2:
        raise TypeError("Points p and q must be (row, col) 2-tuples.")
    dr = abs(int(p[0]) - int(q[0]))
    dc = abs(int(p[1]) - int(q[1]))
    return {
        "euclidean": float(math.hypot(dr, dc)),
        "city_block": float(dr + dc),
        "chessboard": float(max(dr, dc)),
    }


def check_adjacency(
    grid: np.ndarray,
    p: tuple[int, int],
    q: tuple[int, int],
    v_set: set[int] | None = None,
    v_min: int = DEFAULT_V_MIN,
    v_max: int = DEFAULT_V_MAX,
) -> dict[str, bool]:
    """Evaluate 4-adjacency, 8-adjacency, and strict m-adjacency between p and q on a 2D grid."""
    if grid.ndim != 2:
        raise ValueError(f"check_adjacency requires a 2D array, got {grid.ndim}D.")
    rows, cols = grid.shape
    pr, pc = _validate_point(p, rows, cols, "p")
    qr, qc = _validate_point(q, rows, cols, "q")

    def _in_v(r: int, c: int) -> bool:
        val = int(grid[r, c])
        return (val in v_set) if v_set is not None else (v_min <= val <= v_max)

    if (pr, pc) == (qr, qc) or not (_in_v(pr, pc) and _in_v(qr, qc)):
        return {"adjacent_4": False, "adjacent_8": False, "adjacent_m": False}

    dr = abs(pr - qr)
    dc = abs(pc - qc)
    adj_4 = (dr + dc) == 1
    adj_8 = max(dr, dc) == 1
    if adj_4:
        adj_m = True
    elif dr == 1 and dc == 1:
        # Strict Lecture W4 m-adjacency rule:
        # diagonal neighbors are m-adjacent iff neither common 4-neighbor belongs to V.
        adj_m = (not _in_v(pr, qc)) and (not _in_v(qr, pc))
    else:
        adj_m = False

    return {"adjacent_4": adj_4, "adjacent_8": adj_8, "adjacent_m": adj_m}


def _m_neighbors(mask: np.ndarray, r: int, c: int) -> list[tuple[int, int]]:
    """Return all valid m-adjacent foreground neighbors of (r, c) in boolean mask."""
    rows, cols = mask.shape
    neighbors: list[tuple[int, int]] = []
    # 4-neighbors
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < rows and 0 <= nc < cols and mask[nr, nc]:
            neighbors.append((nr, nc))
    # Diagonal neighbors satisfying N4(p) ∩ N4(q) ∩ V == ∅
    for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < rows and 0 <= nc < cols and mask[nr, nc]:
            if (not mask[r, nc]) and (not mask[nr, c]):
                neighbors.append((nr, nc))
    return neighbors


def shortest_m_path(
    grid: np.ndarray,
    start: tuple[int, int],
    end: tuple[int, int],
    v_set: set[int] | None = None,
    v_min: int = DEFAULT_V_MIN,
    v_max: int = DEFAULT_V_MAX,
) -> dict[str, Any]:
    """Find the shortest m-path between ``start`` and ``end`` within connectivity set V.

    Returns ``{"possible": False, "status": "Not Possible", "length": None, "path": []}``
    when either endpoint is outside V or no valid m-path exists.
    """
    if grid.ndim != 2:
        raise ValueError(f"shortest_m_path requires a 2D array, got {grid.ndim}D.")
    rows, cols = grid.shape
    sr, sc = _validate_point(start, rows, cols, "start")
    er, ec = _validate_point(end, rows, cols, "end")

    if v_set is not None:
        mask = np.isin(grid, list(v_set))
    else:
        mask = (grid >= v_min) & (grid <= v_max)

    if not (mask[sr, sc] and mask[er, ec]):
        return {
            "possible": False,
            "status": "Not Possible",
            "length": None,
            "path": [],
        }

    if (sr, sc) == (er, ec):
        return {
            "possible": True,
            "status": "Found",
            "length": 0,
            "path": [(sr, sc)],
        }

    visited = np.zeros((rows, cols), dtype=bool)
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    queue: deque[tuple[int, int]] = deque([(sr, sc)])
    visited[sr, sc] = True

    found = False
    while queue:
        cr, cc = queue.popleft()
        for nr, nc in _m_neighbors(mask, cr, cc):
            if not visited[nr, nc]:
                visited[nr, nc] = True
                parent[(nr, nc)] = (cr, cc)
                if (nr, nc) == (er, ec):
                    found = True
                    break
                queue.append((nr, nc))
        if found:
            break

    if not found:
        return {
            "possible": False,
            "status": "Not Possible",
            "length": None,
            "path": [],
        }

    path: list[tuple[int, int]] = [(er, ec)]
    cur = (er, ec)
    while cur != (sr, sc):
        cur = parent[cur]
        path.append(cur)
    path.reverse()
    return {
        "possible": True,
        "status": "Found",
        "length": len(path) - 1,
        "path": path,
    }


def _colorize_labels(labels: np.ndarray, num_components: int) -> np.ndarray:
    """Map integer component labels (0 = background) to a deterministic vivid BGR image."""
    h, w = labels.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    if num_components <= 0:
        return out
    palette = np.zeros((num_components + 1, 3), dtype=np.uint8)
    for idx in range(1, num_components + 1):
        # Deterministic golden-angle hue distribution in HSV -> BGR
        hue = int((idx * 67) % 180)
        hsv = np.uint8([[[hue, 210, 235]]])
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
        palette[idx] = bgr
    return palette[labels]


def connected_components(
    image: np.ndarray,
    connectivity: str = DEFAULT_CONNECTIVITY,
    v_min: int = DEFAULT_V_MIN,
    v_max: int = DEFAULT_V_MAX,
    v_set: set[int] | None = None,
) -> dict[str, Any]:
    """Run Connected Component Labeling (CCL) on pixels belonging to connectivity set V.

    Args:
        image: Input 2D grayscale or 3D BGR/BGRA array.
        connectivity: ``"4"`` (lecture default), ``"8"``, or ``"m"``.
        v_min: Inclusive lower intensity bound for V when ``v_set`` is omitted.
        v_max: Inclusive upper intensity bound for V when ``v_set`` is omitted.
        v_set: Optional explicit discrete set of foreground intensities V.
    """
    validate_image(image)
    if connectivity not in VALID_CONNECTIVITIES:
        raise ValueError(
            f"connectivity must be one of {VALID_CONNECTIVITIES}, got {connectivity!r}."
        )
    if v_set is None:
        if isinstance(v_min, bool) or isinstance(v_max, bool) or not isinstance(v_min, (int, np.integer)) or not isinstance(v_max, (int, np.integer)):
            raise TypeError("v_min and v_max must be integers.")
        if not (0 <= int(v_min) <= int(v_max) <= 255):
            raise ValueError(f"Expected 0 <= v_min <= v_max <= 255, got [{v_min}, {v_max}].")

    gray = ensure_grayscale(image)
    gray_u8 = gray if gray.dtype == np.uint8 else np.clip(np.rint(gray), 0, 255).astype(np.uint8)

    if v_set is not None:
        fg_mask = np.isin(gray_u8, list(v_set))
    else:
        fg_mask = (gray_u8 >= int(v_min)) & (gray_u8 <= int(v_max))

    mask_u8 = (fg_mask.astype(np.uint8)) * 255

    if connectivity == "4":
        num_labels, labels = cv2.connectedComponents(mask_u8, connectivity=4)
        num_components = int(num_labels - 1)
    elif connectivity == "8":
        num_labels, labels = cv2.connectedComponents(mask_u8, connectivity=8)
        num_components = int(num_labels - 1)
    else:
        # m-connectivity CCL via BFS with exact m-adjacency rule
        rows, cols = fg_mask.shape
        labels = np.zeros((rows, cols), dtype=np.int32)
        current_label = 0
        for r in range(rows):
            for c in range(cols):
                if fg_mask[r, c] and labels[r, c] == 0:
                    current_label += 1
                    labels[r, c] = current_label
                    q: deque[tuple[int, int]] = deque([(r, c)])
                    while q:
                        cr, cc = q.popleft()
                        for nr, nc in _m_neighbors(fg_mask, cr, cc):
                            if labels[nr, nc] == 0:
                                labels[nr, nc] = current_label
                                q.append((nr, nc))
        num_components = current_label

    vis = _colorize_labels(labels, num_components)
    fg_pixels = int(np.count_nonzero(fg_mask))
    return {
        "output_image": vis,
        "binary_mask": mask_u8,
        "labels": labels,
        "num_components": num_components,
        "foreground_pixels": fg_pixels,
        "total_pixels": int(gray_u8.size),
        "connectivity": connectivity,
    }


def apply_detailed(
    image: np.ndarray,
    connectivity: str = DEFAULT_CONNECTIVITY,
    v_min: int = DEFAULT_V_MIN,
    v_max: int = DEFAULT_V_MAX,
    p_row: int = 0,
    p_col: int = 0,
    q_row: int = 1,
    q_col: int = 1,
    compute_m_path: bool = False,
    v_set: set[int] | None = None,
) -> dict[str, Any]:
    """Execute full W4 Connectivity, Distance, m-Path, and CCL analysis on an image."""
    validate_image(image)
    gray = ensure_grayscale(image)
    gray_u8 = gray if gray.dtype == np.uint8 else np.clip(np.rint(gray), 0, 255).astype(np.uint8)
    rows, cols = gray_u8.shape

    pr = max(0, min(int(p_row), rows - 1))
    pc = max(0, min(int(p_col), cols - 1))
    qr = max(0, min(int(q_row), rows - 1))
    qc = max(0, min(int(q_col), cols - 1))

    ccl = connected_components(
        gray_u8,
        connectivity=connectivity,
        v_min=v_min,
        v_max=v_max,
        v_set=v_set,
    )
    distances = compute_distances((pr, pc), (qr, qc))
    adjacency = check_adjacency(
        gray_u8,
        (pr, pc),
        (qr, qc),
        v_set=v_set,
        v_min=v_min,
        v_max=v_max,
    )

    m_path_info: dict[str, Any] = {
        "possible": False,
        "status": "Disabled (enable Shortest m-Path)",
        "length": None,
        "path": [],
    }
    vis = ccl["output_image"].copy()

    if compute_m_path:
        # Guard BFS on very large images only by running fast numpy mask BFS
        m_path_info = shortest_m_path(
            gray_u8,
            (pr, pc),
            (qr, qc),
            v_set=v_set,
            v_min=v_min,
            v_max=v_max,
        )
        if m_path_info["possible"]:
            for r_pt, c_pt in m_path_info["path"]:
                vis[r_pt, c_pt] = (255, 255, 255)

    return {
        "output_image": vis,
        "binary_mask": ccl["binary_mask"],
        "labels": ccl["labels"],
        "num_components": ccl["num_components"],
        "foreground_pixels": ccl["foreground_pixels"],
        "total_pixels": ccl["total_pixels"],
        "connectivity": connectivity,
        "v_min": int(v_min),
        "v_max": int(v_max),
        "p": (pr, pc),
        "q": (qr, qc),
        "p_intensity": int(gray_u8[pr, pc]),
        "q_intensity": int(gray_u8[qr, qc]),
        "distances": distances,
        "adjacency": adjacency,
        "m_path": m_path_info,
    }


def apply(
    image: np.ndarray,
    connectivity: str = DEFAULT_CONNECTIVITY,
    v_min: int = DEFAULT_V_MIN,
    v_max: int = DEFAULT_V_MAX,
    p_row: int = 0,
    p_col: int = 0,
    q_row: int = 1,
    q_col: int = 1,
    compute_m_path: bool = False,
) -> np.ndarray:
    """Apply W4 Connectivity & Connected Component Labeling and return the colorized label map."""
    return apply_detailed(
        image,
        connectivity=connectivity,
        v_min=v_min,
        v_max=v_max,
        p_row=p_row,
        p_col=p_col,
        q_row=q_row,
        q_col=q_col,
        compute_m_path=compute_m_path,
    )["output_image"]
