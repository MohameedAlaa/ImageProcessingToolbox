# ============================================================
# PIXELLAB EDITOR STUDIO: DOMAIN PACKAGE EXPORTS
# SEARCH TAG: PX:EDITOR:INIT
# PURPOSE: Expose independent EditorDocument, Selection, BasicEdits, and OperationAdapter.
# ============================================================
"""Pure Python domain layer for PixelLab Editor Studio (zero Qt dependencies)."""

from editor.basic_edits import (
    INTERPOLATION_MAP,
    AdjustmentParams,
    apply_adjustments,
    crop_image,
    flip_both,
    flip_horizontal,
    flip_vertical,
    resize_image,
    rotate_180,
    rotate_90_ccw,
    rotate_90_cw,
    rotate_free,
)
from editor.document import EditorDocument, HistoryEntry
from editor.noise import (
    NOISE_MODEL_SPECS,
    NOISE_TYPES,
    NoiseParams,
    NoiseType,
    apply_noise,
    generate_random_seed,
    validate_noise_params,
)
from editor.operation_adapter import (
    EDITOR_DASHBOARD_CATEGORIES,
    EDITOR_OPERATIONS,
    EditorCategoryGroupSpec,
    EditorOpExecutionResult,
    EditorOperationSpec,
    ParamSpec,
    execute_editor_operation,
    get_editor_operation,
    list_operations_by_category,
    list_operations_by_dashboard_category,
    search_editor_operations,
)
from editor.selection import (
    MAX_FEATHER_RADIUS,
    SelectionShape,
    SelectionState,
    build_selection_mask,
    clamp_selection,
    composite_with_mask,
)

__all__ = [
    "AdjustmentParams",
    "EDITOR_DASHBOARD_CATEGORIES",
    "EDITOR_OPERATIONS",
    "EditorCategoryGroupSpec",
    "EditorDocument",
    "EditorOpExecutionResult",
    "EditorOperationSpec",
    "HistoryEntry",
    "INTERPOLATION_MAP",
    "MAX_FEATHER_RADIUS",
    "NOISE_MODEL_SPECS",
    "NOISE_TYPES",
    "NoiseParams",
    "NoiseType",
    "ParamSpec",
    "SelectionShape",
    "SelectionState",
    "apply_adjustments",
    "apply_noise",
    "build_selection_mask",
    "clamp_selection",
    "composite_with_mask",
    "crop_image",
    "execute_editor_operation",
    "flip_both",
    "flip_horizontal",
    "flip_vertical",
    "generate_random_seed",
    "get_editor_operation",
    "list_operations_by_category",
    "list_operations_by_dashboard_category",
    "resize_image",
    "rotate_180",
    "rotate_90_ccw",
    "rotate_90_cw",
    "rotate_free",
    "search_editor_operations",
    "validate_noise_params",
]

