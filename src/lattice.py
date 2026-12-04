"""Numpy-backed cell placement math for the wall art panels.

Computes the 2D positions of the cell centers for the square, hexagonal,
and triangular cell patterns of a panel. Positions are returned as numpy arrays
so the lattice can be widened (the ``spacing`` gap) with a single
vectorized transform instead of a per-cell Python loop.
"""

import math

import numpy as np

_SQRT3 = math.sqrt(3)

_SUPPORTED_SIDES = (3, 4, 6)


def touch_distance(n_sides: int, r: float) -> float:
    """Centre-to-centre distance between two touching neighbours.

    In the nominal lattice every pair of neighbours shares an edge, so this
    is 2 * apothem, the inradius of the regular n-sided cell.
    """
    return 2.0 * r * math.cos(math.pi / n_sides)


def cell_footprint(
        n_sides: int, cell_diameter: float,
        rotation: float = 0.0,
) -> tuple[float, float, float, float]:
    """Return the axis-aligned footprint of a placed cell base polygon.

    The polygon is regular with circumscribed radius ``cell_diameter / 2``,
    drawn in its default orientation (a vertex on the +X axis, the same
    orientation the cell and the lattice use) and rotated about the z axis
    by ``rotation`` degrees around its centre.

    Args:
        n_sides: Number of sides of the cell polygon (3, 4, or 6).
        cell_diameter: Circumscribed-circle diameter of the polygon.
        rotation: Rotation about the z axis in degrees.

    Returns:
        The polygon's ``(xmin, ymin, xmax, ymax)`` relative to its centre.

    Raises:
        ValueError: If n_sides is not one of (3, 4, 6).
    """
    if n_sides not in _SUPPORTED_SIDES:
        raise ValueError(
            f"n_sides must be one of {_SUPPORTED_SIDES}, got {n_sides}")
    r = cell_diameter / 2.0
    angles = (math.radians(rotation)
              + np.arange(n_sides) * 2.0 * math.pi / n_sides)
    return (
        float(r * np.cos(angles).min()),
        float(r * np.sin(angles).min()),
        float(r * np.cos(angles).max()),
        float(r * np.sin(angles).max()),
    )


def _lattice_scale(n_sides: int, cell_diameter: float, spacing: float) -> float:
    """Scale factor that widens the lattice by the spacing gap.

    Neighbouring cells in the nominal lattice touch, so multiplying every
    lattice position (about the panel centre) by
    ``1 + spacing / touch`` opens a uniform gap of ``spacing`` between
    them while the cells keep their nominal size. Returns 1.0 when
    spacing is zero.
    """
    if spacing <= 0:
        return 1.0
    return 1.0 + spacing / touch_distance(n_sides, cell_diameter / 2.0)


def _square_positions(width: float, height: float, r: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Diamond-square pattern: (i * r, j * r) for i + j even."""
    n_x = int(math.ceil(width / r))
    n_y = int(math.ceil(height / r))
    i = np.arange(n_x + 1)
    j = np.arange(n_y + 1)
    mask = (i[:, None] + j[None, :]) % 2 == 0
    x = np.broadcast_to((i * r)[:, None], mask.shape)[mask]
    y = np.broadcast_to((j * r)[None, :], mask.shape)[mask]
    rot = np.zeros(x.size)
    return x, y, rot


def _hex_positions(width: float, height: float, r: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hexagons: x step 1.5 * r, y step sqrt(3) * r, odd columns shifted."""
    x_step = 1.5 * r
    y_step = _SQRT3 * r
    n_c = int(math.ceil(width / x_step))
    n_r = int(math.ceil(height / y_step))
    c = np.arange(n_c + 1)
    j = np.arange(-1, n_r + 1)
    x = np.repeat(c * x_step, j.size)
    y = np.tile(j * y_step, n_c + 1) + np.repeat(
        np.where(c % 2 == 1, 0.5, 0.0) * y_step, j.size)
    rot = np.zeros(x.size)
    return x, y, rot


def _triangle_positions(width: float, height: float, r: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Triangle bands of height 1.5 * r; up-triangles at 90, down at 270."""
    side = _SQRT3 * r
    band = 1.5 * r
    n_bands = int(math.ceil(height / band))
    n_k = int(math.ceil(width / side))
    row = np.arange(n_bands + 1)
    k = np.arange(-1, n_k + 2)
    # Interleave up/down per (row, k) to mirror the row-major cell order.
    x = np.empty((n_bands + 1, k.size, 2))
    x[:, :, 0] = (k[None, :] + 0.5) * side
    x[:, :, 1] = k[None, :] * side
    y = np.empty((n_bands + 1, k.size, 2))
    y[:, :, 0] = row[:, None] * band + band / 3
    y[:, :, 1] = row[:, None] * band + 2.0 * band / 3
    rot = np.empty((n_bands + 1, k.size, 2))
    rot[:, :, 0] = 90.0
    rot[:, :, 1] = 270.0
    return x.ravel(), y.ravel(), rot.ravel()


def cell_positions(
    n_sides: int,
    width: float,
    height: float,
    cell_diameter: float,
    spacing: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return cell centers (x, y, rotation degrees) covering the rectangle.

    Cell lattices (all polygons are drawn with their default orientation,
    i.e. a vertex on the +X axis):
    - n_sides == 4: diamond squares on the checkerboard lattice
      (i * R, j * R) for i + j even.
    - n_sides == 6: hexagons with x step 1.5 * R, y step sqrt(3) * R,
      odd columns shifted sqrt(3) * R / 2 in y.
    - n_sides == 3: triangle bands of height 1.5 * R; up-triangles
      (rotated 90 degrees) at ((k + 0.5) * s, r * h + h / 3) and
      down-triangles (rotated 270 degrees) at (k * s, r * h + 2h / 3),
      where s = sqrt(3) * R and h = 1.5 * R.

    The nominal lattice is widened by ``spacing`` about the panel centre so
    the gap is uniform and the pattern still reaches every edge.

    Args:
        n_sides: Number of sides of the cell polygon (3, 4, or 6).
        width: Panel width along the X axis.
        height: Panel height along the Y axis.
        cell_diameter: Circumscribed-circle diameter of each cell.
        spacing: Uniform gap between neighbouring cells.

    Returns:
        One (x, y, rotation) triple per cell, as three numpy arrays, with
        enough margin to cover the panel.

    Raises:
        ValueError: If n_sides is not one of (3, 4, 6).
    """
    if n_sides not in _SUPPORTED_SIDES:
        raise ValueError(
            f"n_sides must be one of {_SUPPORTED_SIDES}, got {n_sides}")
    r = cell_diameter / 2.0
    if n_sides == 4:
        x, y, rot = _square_positions(width, height, r)
    elif n_sides == 6:
        x, y, rot = _hex_positions(width, height, r)
    else:
        x, y, rot = _triangle_positions(width, height, r)
    scale = _lattice_scale(n_sides, cell_diameter, spacing)
    if scale != 1.0:
        cx, cy = width / 2.0, height / 2.0
        x = cx + (x - cx) * scale
        y = cy + (y - cy) * scale
    return x, y, rot
