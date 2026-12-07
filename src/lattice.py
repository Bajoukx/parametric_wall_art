"""NumPy-backed 2D regular Euclidean lattice generators for wall-art panels.

Computes cell center coordinates and rotation angles for regular triangular
(``num_sides=3``), square checkerboard (``num_sides=4``), and hexagonal
(``num_sides=6``) tessellations covering arbitrary 2D axis-aligned bounding
boxes, with optional symmetric lattice widening for uniform inter-cell spacing.
"""

import math

import numpy as np

from polygon_math import (
    compute_bounding_box_2d,
    compute_regular_polygon_vertices,
)

SUPPORTED_LATTICE_SIDES: tuple[int, int, int] = (3, 4, 6)
_SQRT3: float = math.sqrt(3.0)


def _validate_lattice_num_sides(num_sides: int) -> None:
    """Validate that ``num_sides`` supports a regular Euclidean tessellation.

    Args:
        num_sides: Number of sides of the regular cell polygon.

    Raises:
        ValueError: If ``num_sides`` is not an integer in ``(3, 4, 6)``.
    """
    if (
        isinstance(num_sides, bool)
        or not isinstance(num_sides, int)
        or num_sides not in SUPPORTED_LATTICE_SIDES
    ):
        raise ValueError(
            f"num_sides must be one of {SUPPORTED_LATTICE_SIDES}, "
            f"got {num_sides!r}."
        )


def _validate_positive_finite(value: float, name: str) -> float:
    """Validate that a numeric parameter is positive and finite."""
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be positive and finite, got {value!r}.")
    return float(value)


def _validate_non_negative_finite(value: float, name: str) -> float:
    """Validate that a numeric parameter is non-negative and finite."""
    if isinstance(value, bool) or not math.isfinite(value) or value < 0.0:
        raise ValueError(
            f"{name} must be non-negative and finite, got {value!r}."
        )
    return float(value)


def _validate_point_2d(
    point: tuple[float, float],
    name: str,
) -> tuple[float, float]:
    """Validate that a 2D point contains two finite real coordinates."""
    if len(point) != 2:
        raise ValueError(f"{name} must have length 2, got {len(point)}.")
    coord_x, coord_y = point[0], point[1]
    if isinstance(coord_x, bool) or isinstance(coord_y, bool):
        raise ValueError(f"{name} must contain real numbers, got {point!r}.")
    float_x = float(coord_x)
    float_y = float(coord_y)
    if not (math.isfinite(float_x) and math.isfinite(float_y)):
        raise ValueError(
            f"{name} must contain finite coordinates, got {point!r}."
        )
    return (float_x, float_y)


def _validate_bounding_box(
    bounding_box: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Validate that ``bounding_box`` is a non-empty finite 2D box."""
    if len(bounding_box) != 4:
        raise ValueError(
            f"bounding_box must have length 4, got {len(bounding_box)}."
        )
    for coord in bounding_box:
        if isinstance(coord, bool) or not math.isfinite(float(coord)):
            raise ValueError(
                "bounding_box coordinates must be finite real numbers, "
                f"got {bounding_box!r}."
            )
    x_min, y_min, x_max, y_max = (float(coord) for coord in bounding_box)
    if x_max <= x_min:
        raise ValueError(
            f"bounding_box x_max ({x_max}) must exceed x_min ({x_min})."
        )
    if y_max <= y_min:
        raise ValueError(
            f"bounding_box y_max ({y_max}) must exceed y_min ({y_min})."
        )
    return (x_min, y_min, x_max, y_max)


def compute_neighbor_touch_distance(
    num_sides: int,
    circumradius: float,
) -> float:
    """Return center-to-center distance between two edge-sharing cells.

    In a nominal edge-to-edge regular tessellation, adjacent cell centers are
    separated by twice the polygon apothem: ``2 * circumradius * cos(pi / n)``.

    Args:
        num_sides: Number of polygon sides in ``(3, 4, 6)``.
        circumradius: Circumscribed circle radius of each cell.

    Returns:
        Center-to-center distance as a positive float.

    Raises:
        ValueError: If ``num_sides`` is unsupported or ``circumradius <= 0``.
    """
    _validate_lattice_num_sides(num_sides)
    valid_radius = _validate_positive_finite(circumradius, "circumradius")
    return 2.0 * valid_radius * math.cos(math.pi / num_sides)


def compute_regular_cell_footprint(
    num_sides: int,
    cell_diameter: float,
    rotation_degrees: float = 0.0,
) -> tuple[float, float, float, float]:
    """Return the axis-aligned 2D bounding box of a single regular cell.

    Args:
        num_sides: Number of polygon sides in ``(3, 4, 6)``.
        cell_diameter: Circumscribed circle diameter of the cell.
        rotation_degrees: Counter-clockwise rotation angle in degrees.

    Returns:
        Bounding box ``(x_min, y_min, x_max, y_max)`` centered at ``(0, 0)``.

    Raises:
        ValueError: If ``num_sides`` is unsupported, ``cell_diameter <= 0``,
            or ``rotation_degrees`` is not finite.
    """
    _validate_lattice_num_sides(num_sides)
    valid_diameter = _validate_positive_finite(cell_diameter, "cell_diameter")
    if isinstance(rotation_degrees, bool) or not math.isfinite(
        rotation_degrees
    ):
        raise ValueError(
            "rotation_degrees must be finite, "
            f"got {rotation_degrees!r}."
        )
    vertices = compute_regular_polygon_vertices(
        num_sides,
        valid_diameter,
        rotation_degrees=float(rotation_degrees),
    )
    return compute_bounding_box_2d(vertices)


def _compute_lattice_widening_scale(
    num_sides: int,
    cell_diameter: float,
    spacing: float,
) -> float:
    """Return radial lattice scale factor that opens a uniform ``spacing`` gap.

    Because adjacent nominal cells touch at ``touch_distance``, scaling all
    cell centers outward from ``expansion_center`` by
    ``1.0 + spacing / touch_distance`` creates a uniform edge-to-edge gap of
    ``spacing`` while preserving each cell's dimensions.
    """
    if spacing <= 0.0:
        return 1.0
    touch_distance = compute_neighbor_touch_distance(
        num_sides, cell_diameter / 2.0
    )
    return 1.0 + spacing / touch_distance


def _scale_positions_from_center(
    x_coordinates: np.ndarray,
    y_coordinates: np.ndarray,
    expansion_center: tuple[float, float],
    widening_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Scale 2D coordinates radially outward from ``expansion_center``."""
    center_x, center_y = expansion_center
    scaled_x = center_x + (x_coordinates - center_x) * widening_scale
    scaled_y = center_y + (y_coordinates - center_y) * widening_scale
    return scaled_x, scaled_y


def _compute_square_checkerboard_positions(
    relative_bounds: tuple[float, float, float, float],
    circumradius: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate diamond-square checkerboard centers over ``relative_bounds``.

    Places cells at ``(col_idx * circumradius, row_idx * circumradius)`` where
    ``(col_idx + row_idx) % 2 == 0``, with zero rotation so vertices align with
    the coordinate axes.
    """
    rel_x_min, rel_y_min, rel_x_max, rel_y_max = relative_bounds
    min_col = math.floor(rel_x_min / circumradius) - 1
    max_col = math.ceil(rel_x_max / circumradius) + 1
    min_row = math.floor(rel_y_min / circumradius) - 1
    max_row = math.ceil(rel_y_max / circumradius) + 1

    col_indices = np.arange(min_col, max_col + 1, dtype=np.int64)
    row_indices = np.arange(min_row, max_row + 1, dtype=np.int64)
    checkerboard_mask = (
        col_indices[:, np.newaxis] + row_indices[np.newaxis, :]
    ) % 2 == 0

    x_coordinates = np.broadcast_to(
        (col_indices * circumradius)[:, np.newaxis],
        checkerboard_mask.shape,
    )[checkerboard_mask].astype(np.float64)
    y_coordinates = np.broadcast_to(
        (row_indices * circumradius)[np.newaxis, :],
        checkerboard_mask.shape,
    )[checkerboard_mask].astype(np.float64)
    rotation_angles_deg = np.zeros(x_coordinates.size, dtype=np.float64)
    return x_coordinates, y_coordinates, rotation_angles_deg


def _compute_hexagonal_grid_positions(
    relative_bounds: tuple[float, float, float, float],
    circumradius: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate flat-top hexagonal centers over ``relative_bounds``.

    Columns step by ``1.5 * circumradius`` and rows step by
    ``sqrt(3) * circumradius``, with odd columns shifted upward by
    ``0.5 * row_step``.
    """
    rel_x_min, rel_y_min, rel_x_max, rel_y_max = relative_bounds
    column_step = 1.5 * circumradius
    row_step = _SQRT3 * circumradius
    min_col = math.floor(rel_x_min / column_step) - 1
    max_col = math.ceil(rel_x_max / column_step) + 1
    min_row = math.floor(rel_y_min / row_step) - 1
    max_row = math.ceil(rel_y_max / row_step) + 1

    col_indices = np.arange(min_col, max_col + 1, dtype=np.int64)
    row_indices = np.arange(min_row, max_row + 1, dtype=np.int64)
    num_rows = row_indices.size

    x_coordinates = np.repeat(col_indices * column_step, num_rows).astype(
        np.float64
    )
    column_y_offsets = np.where(col_indices % 2 == 1, 0.5, 0.0) * row_step
    y_coordinates = (
        np.tile(row_indices * row_step, col_indices.size)
        + np.repeat(column_y_offsets, num_rows)
    ).astype(np.float64)
    rotation_angles_deg = np.zeros(x_coordinates.size, dtype=np.float64)
    return x_coordinates, y_coordinates, rotation_angles_deg


def _compute_triangular_grid_positions(
    relative_bounds: tuple[float, float, float, float],
    circumradius: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate edge-to-edge triangle centers over ``relative_bounds``.

    Alternates up-pointing (90 deg) and down-pointing (270 deg) triangles in
    horizontal bands of height ``1.5 * circumradius``. Odd bands shift
    horizontally by ``0.5 * triangle_side_length`` so every triangle shares all
    three edges with neighbors and six triangles meet at ``(0.0, 0.0)``.
    """
    rel_x_min, rel_y_min, rel_x_max, rel_y_max = relative_bounds
    triangle_side_length = _SQRT3 * circumradius
    band_height = 1.5 * circumradius
    min_band = math.floor(rel_y_min / band_height) - 1
    max_band = math.ceil(rel_y_max / band_height) + 1
    min_col = math.floor(rel_x_min / triangle_side_length) - 2
    max_col = math.ceil(rel_x_max / triangle_side_length) + 2

    band_indices = np.arange(min_band, max_band + 1, dtype=np.int64)
    col_indices = np.arange(min_col, max_col + 1, dtype=np.int64)
    row_x_shifts = (band_indices % 2) * (0.5 * triangle_side_length)

    num_bands = band_indices.size
    num_cols = col_indices.size
    x_grid = np.empty((num_bands, num_cols, 2), dtype=np.float64)
    x_grid[:, :, 0] = (
        (col_indices[np.newaxis, :] + 0.5) * triangle_side_length
        + row_x_shifts[:, np.newaxis]
    )
    x_grid[:, :, 1] = (
        col_indices[np.newaxis, :] * triangle_side_length
        + row_x_shifts[:, np.newaxis]
    )

    y_grid = np.empty((num_bands, num_cols, 2), dtype=np.float64)
    y_grid[:, :, 0] = (
        band_indices[:, np.newaxis] * band_height + band_height / 3.0
    )
    y_grid[:, :, 1] = (
        band_indices[:, np.newaxis] * band_height + 2.0 * band_height / 3.0
    )

    rotation_grid = np.empty((num_bands, num_cols, 2), dtype=np.float64)
    rotation_grid[:, :, 0] = 90.0
    rotation_grid[:, :, 1] = 270.0
    return x_grid.ravel(), y_grid.ravel(), rotation_grid.ravel()


def compute_regular_lattice_positions(
    num_sides: int,
    bounding_box: tuple[float, float, float, float],
    cell_diameter: float,
    spacing: float = 0.0,
    anchor_point: tuple[float, float] = (0.0, 0.0),
    expansion_center: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute regular tessellation cell centers covering ``bounding_box``.

    Generates nominal edge-to-edge cell centers anchored at ``anchor_point``
    across ``bounding_box = (x_min, y_min, x_max, y_max)``, then optionally
    widens the lattice radially from ``expansion_center`` to introduce a
    uniform ``spacing`` gap between adjacent cells.

    Args:
        num_sides: Number of polygon sides in ``(3, 4, 6)``.
        bounding_box: Target 2D bounds ``(x_min, y_min, x_max, y_max)``.
        cell_diameter: Circumscribed circle diameter of each cell.
        spacing: Non-negative uniform gap between adjacent cells.
        anchor_point: Origin ``(x, y)`` of the nominal tessellation lattice.
        expansion_center: Center ``(x, y)`` for radial ``spacing`` widening;
            defaults to the bounding-box center.

    Returns:
        Tuple ``(x_coordinates, y_coordinates, rotation_angles_deg)`` as
        1D ``float64`` NumPy arrays.

    Raises:
        ValueError: If any argument fails geometric or range validation.
    """
    _validate_lattice_num_sides(num_sides)
    valid_box = _validate_bounding_box(bounding_box)
    valid_diameter = _validate_positive_finite(cell_diameter, "cell_diameter")
    valid_spacing = _validate_non_negative_finite(spacing, "spacing")
    valid_anchor = _validate_point_2d(anchor_point, "anchor_point")
    valid_expansion_center = (
        _validate_point_2d(expansion_center, "expansion_center")
        if expansion_center is not None
        else (
            (valid_box[0] + valid_box[2]) / 2.0,
            (valid_box[1] + valid_box[3]) / 2.0,
        )
    )

    x_min, y_min, x_max, y_max = valid_box
    anchor_x, anchor_y = valid_anchor
    relative_bounds = (
        x_min - anchor_x,
        y_min - anchor_y,
        x_max - anchor_x,
        y_max - anchor_y,
    )
    circumradius = valid_diameter / 2.0
    if num_sides == 4:
        x_rel, y_rel, rotation_angles_deg = (
            _compute_square_checkerboard_positions(
                relative_bounds, circumradius
            )
        )
    elif num_sides == 6:
        x_rel, y_rel, rotation_angles_deg = _compute_hexagonal_grid_positions(
            relative_bounds, circumradius
        )
    else:
        x_rel, y_rel, rotation_angles_deg = _compute_triangular_grid_positions(
            relative_bounds, circumradius
        )

    x_coordinates = x_rel + anchor_x
    y_coordinates = y_rel + anchor_y
    widening_scale = _compute_lattice_widening_scale(
        num_sides, valid_diameter, valid_spacing
    )
    if widening_scale != 1.0:
        x_coordinates, y_coordinates = _scale_positions_from_center(
            x_coordinates,
            y_coordinates,
            valid_expansion_center,
            widening_scale,
        )
    return x_coordinates, y_coordinates, rotation_angles_deg
