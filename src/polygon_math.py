"""Pure 2D polygon geometry, validation, and containment math.

This module provides CAD-independent 2D polygon utilities built solely on
``math`` and ``numpy``: regular polygon sizing and vertex generation, simple
polygon validation, shoelace area and centroid computation, rigid 2D
transformations, convex half-plane containment, and axis-aligned bounding-box
queries.
"""

from collections.abc import Sequence
import math

import numpy as np

_AREA_EPSILON: float = 1e-9
_GEOMETRY_EPSILON: float = 1e-9


def resolve_regular_polygon_diameter(
    num_sides: int,
    diameter: float | None = None,
    side_length: float | None = None,
    min_sides: int = 3,
) -> float:
    """Validate regular-polygon sizing and return circumscribed diameter.

    Args:
        num_sides: Number of polygon sides; must be an integer >= ``min_sides``.
        diameter: Circumscribed circle diameter, mutually exclusive with
            ``side_length``.
        side_length: Regular polygon edge length, mutually exclusive with
            ``diameter``.
        min_sides: Minimum allowed number of sides (defaults to 3).

    Returns:
        The circumscribed circle diameter as a positive float.

    Raises:
        ValueError: If ``num_sides`` is invalid, neither or both sizing
            arguments are provided, or the provided dimension is not positive.
    """
    if (
        isinstance(num_sides, bool)
        or not isinstance(num_sides, int)
        or num_sides < min_sides
    ):
        raise ValueError(
            f"num_sides must be an integer >= {min_sides}, got {num_sides!r}."
        )
    if diameter is None and side_length is None:
        raise ValueError("Either diameter or side_length must be specified.")
    if diameter is not None and side_length is not None:
        raise ValueError("diameter and side_length are mutually exclusive.")
    if diameter is not None:
        if (
            isinstance(diameter, bool)
            or not math.isfinite(diameter)
            or diameter <= 0.0
        ):
            raise ValueError(
                f"diameter must be positive and finite, got {diameter!r}."
            )
        return float(diameter)
    if (
        isinstance(side_length, bool)
        or not math.isfinite(side_length)
        or side_length <= 0.0
    ):
        raise ValueError(
            f"side_length must be positive and finite, got {side_length!r}."
        )
    return convert_side_length_to_circumscribed_diameter(
        num_sides, float(side_length)
    )


def convert_side_length_to_circumscribed_diameter(
    num_sides: int,
    side_length: float,
) -> float:
    """Convert regular n-gon side length to circumscribed circle diameter.

    Uses the chord relation ``D = s / sin(pi / n)`` where ``s`` is the side
    length and ``n`` is ``num_sides``.

    Args:
        num_sides: Number of polygon sides (must be >= 3).
        side_length: Length of each polygon edge (must be positive).

    Returns:
        Circumscribed circle diameter as a float.
    """
    return float(side_length / math.sin(math.pi / num_sides))


def compute_regular_polygon_vertices(
    num_sides: int,
    circumscribed_diameter: float,
    center: tuple[float, float] = (0.0, 0.0),
    rotation_degrees: float = 0.0,
) -> np.ndarray:
    """Compute counter-clockwise 2D vertices of a regular polygon.

    Matches CadQuery's ``Workplane.polygon()`` default orientation so that
    vertex 0 lies at ``rotation_degrees`` counter-clockwise from ``+X``.

    Args:
        num_sides: Number of polygon sides.
        circumscribed_diameter: Diameter of the circumscribed circle.
        center: 2D ``(x, y)`` center coordinate of the polygon.
        rotation_degrees: Counter-clockwise rotation angle in degrees.

    Returns:
        Float64 array of shape ``(num_sides, 2)`` containing ``(x, y)``
        coordinates in counter-clockwise order.
    """
    circumradius = circumscribed_diameter / 2.0
    vertex_angles_rad = math.radians(rotation_degrees) + np.arange(
        num_sides, dtype=np.float64
    ) * (2.0 * math.pi / num_sides)
    x_coords = center[0] + circumradius * np.cos(vertex_angles_rad)
    y_coords = center[1] + circumradius * np.sin(vertex_angles_rad)
    return np.column_stack((x_coords, y_coords))


def _normalize_vertex_coordinates(
    vertices: Sequence[Sequence[float]],
) -> tuple[tuple[float, float], ...]:
    """Validate and convert raw 2D vertex sequences to float tuples.

    Args:
        vertices: Sequence of 2D ``(x, y)`` coordinate pairs.

    Returns:
        Normalized tuple of ``(float, float)`` coordinate pairs.

    Raises:
        ValueError: If fewer than 3 vertices are supplied, any vertex does not
            have length 2, or any coordinate is not a finite real number.
    """
    if len(vertices) < 3:
        raise ValueError(
            f"Polygon must have at least 3 vertices, got {len(vertices)}."
        )
    normalized: list[tuple[float, float]] = []
    for vertex_index, vertex in enumerate(vertices):
        if len(vertex) != 2:
            raise ValueError(
                f"Vertex at index {vertex_index} must have length 2, "
                f"got {len(vertex)}."
            )
        coord_x, coord_y = vertex[0], vertex[1]
        if isinstance(coord_x, bool) or isinstance(coord_y, bool):
            raise ValueError(
                f"Vertex at index {vertex_index} must contain real numbers, "
                f"got {vertex!r}."
            )
        float_x = float(coord_x)
        float_y = float(coord_y)
        if not (math.isfinite(float_x) and math.isfinite(float_y)):
            raise ValueError(
                f"Vertex at index {vertex_index} must have finite coordinates, "
                f"got {vertex!r}."
            )
        normalized.append((float_x, float_y))
    return tuple(normalized)


def _has_zero_length_consecutive_edges(vertices_array: np.ndarray) -> bool:
    """Return True if any consecutive edge has length <= ``_GEOMETRY_EPSILON``.

    Args:
        vertices_array: Float64 array of shape ``(N, 2)`` of polygon vertices.

    Returns:
        True when any adjacent vertex pair coincides within tolerance.
    """
    shifted_vertices = np.roll(vertices_array, -1, axis=0)
    edge_lengths = np.linalg.norm(shifted_vertices - vertices_array, axis=1)
    return bool(np.any(edge_lengths <= _GEOMETRY_EPSILON))


def _compute_orientation_cross_product(
    origin: np.ndarray,
    target_a: np.ndarray,
    target_b: np.ndarray,
) -> float:
    """Return 2D cross product ``(target_a - origin) x (target_b - origin)``.

    Args:
        origin: 2D origin point ``(2,)``.
        target_a: First 2D target point ``(2,)``.
        target_b: Second 2D target point ``(2,)``.

    Returns:
        Signed scalar cross product.
    """
    return float(
        (target_a[0] - origin[0]) * (target_b[1] - origin[1])
        - (target_a[1] - origin[1]) * (target_b[0] - origin[0])
    )


def _is_point_within_segment_box(
    point: np.ndarray,
    seg_start: np.ndarray,
    seg_end: np.ndarray,
) -> bool:
    """Return True when a collinear point lies within segment bounds.

    Args:
        point: 2D test point ``(2,)``.
        seg_start: Segment start point ``(2,)``.
        seg_end: Segment end point ``(2,)``.

    Returns:
        True if ``point`` falls within the axis-aligned bounding box of
        ``[seg_start, seg_end]`` expanded by ``_GEOMETRY_EPSILON``.
    """
    in_x = (
        min(seg_start[0], seg_end[0]) - _GEOMETRY_EPSILON
        <= point[0]
        <= max(seg_start[0], seg_end[0]) + _GEOMETRY_EPSILON
    )
    in_y = (
        min(seg_start[1], seg_end[1]) - _GEOMETRY_EPSILON
        <= point[1]
        <= max(seg_start[1], seg_end[1]) + _GEOMETRY_EPSILON
    )
    return bool(in_x and in_y)


def _do_closed_segments_intersect(
    start_a: np.ndarray,
    end_a: np.ndarray,
    start_b: np.ndarray,
    end_b: np.ndarray,
) -> bool:
    """Return True if closed 2D segments ``[start_a, end_a]`` and B meet.

    Detects both proper crossings and collinear or endpoint-on-edge touches.

    Args:
        start_a: Start point of segment A ``(2,)``.
        end_a: End point of segment A ``(2,)``.
        start_b: Start point of segment B ``(2,)``.
        end_b: End point of segment B ``(2,)``.

    Returns:
        True if the two closed segments share at least one point.
    """
    orient_b1 = _compute_orientation_cross_product(start_a, end_a, start_b)
    orient_b2 = _compute_orientation_cross_product(start_a, end_a, end_b)
    orient_a1 = _compute_orientation_cross_product(start_b, end_b, start_a)
    orient_a2 = _compute_orientation_cross_product(start_b, end_b, end_a)

    proper_crossing = (
        (orient_b1 > _GEOMETRY_EPSILON and orient_b2 < -_GEOMETRY_EPSILON)
        or (orient_b1 < -_GEOMETRY_EPSILON and orient_b2 > _GEOMETRY_EPSILON)
    ) and (
        (orient_a1 > _GEOMETRY_EPSILON and orient_a2 < -_GEOMETRY_EPSILON)
        or (orient_a1 < -_GEOMETRY_EPSILON and orient_a2 > _GEOMETRY_EPSILON)
    )
    if proper_crossing:
        return True
    if (
        abs(orient_b1) <= _GEOMETRY_EPSILON
        and _is_point_within_segment_box(start_b, start_a, end_a)
    ):
        return True
    if (
        abs(orient_b2) <= _GEOMETRY_EPSILON
        and _is_point_within_segment_box(end_b, start_a, end_a)
    ):
        return True
    if (
        abs(orient_a1) <= _GEOMETRY_EPSILON
        and _is_point_within_segment_box(start_a, start_b, end_b)
    ):
        return True
    if (
        abs(orient_a2) <= _GEOMETRY_EPSILON
        and _is_point_within_segment_box(end_a, start_b, end_b)
    ):
        return True
    return False


def has_self_intersecting_edges(vertices_array: np.ndarray) -> bool:
    """Return True if any pair of non-adjacent polygon edges intersect.

    Args:
        vertices_array: Float64 array of shape ``(N, 2)`` of polygon vertices.

    Returns:
        True when any two non-adjacent closed edges meet.
    """
    num_vertices = len(vertices_array)
    for edge_a_index in range(num_vertices):
        next_a_index = (edge_a_index + 1) % num_vertices
        for edge_b_index in range(edge_a_index + 2, num_vertices):
            if edge_a_index == 0 and edge_b_index == num_vertices - 1:
                continue
            next_b_index = (edge_b_index + 1) % num_vertices
            if _do_closed_segments_intersect(
                vertices_array[edge_a_index],
                vertices_array[next_a_index],
                vertices_array[edge_b_index],
                vertices_array[next_b_index],
            ):
                return True
    return False


def compute_polygon_signed_area(vertices_array: np.ndarray) -> float:
    """Compute signed 2D polygon area using the shoelace formula.

    Positive values indicate counter-clockwise vertex winding; negative values
    indicate clockwise winding.

    Args:
        vertices_array: Float64 array of shape ``(N, 2)`` of polygon vertices.

    Returns:
        Signed 2D area as a float.
    """
    x_coords = vertices_array[:, 0]
    y_coords = vertices_array[:, 1]
    shifted_x = np.roll(x_coords, -1)
    shifted_y = np.roll(y_coords, -1)
    return float(0.5 * np.sum(x_coords * shifted_y - shifted_x * y_coords))


def validate_simple_polygon_vertices(
    vertices: Sequence[Sequence[float]],
) -> tuple[tuple[float, float], ...]:
    """Validate and normalize a 2D simple polygon vertex sequence.

    Ensures the polygon has at least 3 finite 2D vertices, no consecutive
    duplicate vertices, non-zero area, and no self-intersecting edges.

    Args:
        vertices: Sequence of 2D ``(x, y)`` coordinates in winding order.

    Returns:
        Normalized ``tuple[tuple[float, float], ...]`` of coordinates.

    Raises:
        ValueError: If the polygon has fewer than 3 vertices, invalid or
            non-finite coordinates, consecutive duplicate vertices, zero area
            (collinear vertices), or self-intersecting edges.
    """
    normalized_vertices = _normalize_vertex_coordinates(vertices)
    vertices_array = np.asarray(normalized_vertices, dtype=np.float64)
    if _has_zero_length_consecutive_edges(vertices_array):
        raise ValueError(
            "Polygon must not contain consecutive duplicate vertices."
        )
    if abs(compute_polygon_signed_area(vertices_array)) <= _AREA_EPSILON:
        raise ValueError("Polygon vertices are collinear or have zero area.")
    if has_self_intersecting_edges(vertices_array):
        raise ValueError("Polygon edges must not self-intersect.")
    return normalized_vertices


def compute_polygon_centroid(
    vertices_array: np.ndarray,
) -> tuple[float, float]:
    """Compute the area-weighted 2D centroid of a simple polygon.

    Uses the shoelace centroid formula so the result is invariant to
    counter-clockwise vs. clockwise vertex winding.

    Args:
        vertices_array: Float64 array of shape ``(N, 2)`` of polygon vertices.

    Returns:
        ``(centroid_x, centroid_y)`` coordinates as floats.

    Raises:
        ValueError: If the polygon has zero or near-zero signed area.
    """
    signed_area = compute_polygon_signed_area(vertices_array)
    if abs(signed_area) <= _AREA_EPSILON:
        raise ValueError(
            "Cannot compute centroid of a zero-area or collinear polygon."
        )
    x_coords = vertices_array[:, 0]
    y_coords = vertices_array[:, 1]
    shifted_x = np.roll(x_coords, -1)
    shifted_y = np.roll(y_coords, -1)
    cross_terms = x_coords * shifted_y - shifted_x * y_coords
    centroid_x = np.sum((x_coords + shifted_x) * cross_terms) / (
        6.0 * signed_area
    )
    centroid_y = np.sum((y_coords + shifted_y) * cross_terms) / (
        6.0 * signed_area
    )
    return (float(centroid_x), float(centroid_y))


def transform_polygon_vertices(
    vertices_array: np.ndarray,
    translate_x: float,
    translate_y: float,
    rotation_degrees: float = 0.0,
) -> np.ndarray:
    """Rotate 2D vertices around the origin and then translate them.

    Args:
        vertices_array: Array of shape ``(N, 2)`` of ``(x, y)`` coordinates.
        translate_x: Translation offset along ``+X``.
        translate_y: Translation offset along ``+Y``.
        rotation_degrees: Counter-clockwise rotation angle around ``(0, 0)`` in
            degrees.

    Returns:
        New float64 array of shape ``(N, 2)`` with transformed coordinates.
    """
    coords = np.asarray(vertices_array, dtype=np.float64)
    if rotation_degrees != 0.0:
        angle_rad = math.radians(rotation_degrees)
        cos_angle = math.cos(angle_rad)
        sin_angle = math.sin(angle_rad)
        rotated_x = coords[:, 0] * cos_angle - coords[:, 1] * sin_angle
        rotated_y = coords[:, 0] * sin_angle + coords[:, 1] * cos_angle
        transformed = np.column_stack((rotated_x, rotated_y))
    else:
        transformed = coords.copy()
    transformed[:, 0] += translate_x
    transformed[:, 1] += translate_y
    return transformed


def are_points_inside_convex_polygon(
    points: np.ndarray,
    convex_boundary_ccw: np.ndarray,
    boundary_tolerance: float = _GEOMETRY_EPSILON,
) -> np.ndarray:
    """Return a boolean mask of points inside a CCW convex polygon.

    Tests each point against all directed half-planes of ``convex_boundary_ccw``
    using vectorized 2D cross products.

    Args:
        points: Float64 array of shape ``(M, 2)`` of query points.
        convex_boundary_ccw: Float64 array of shape ``(K, 2)`` of convex
            boundary vertices ordered counter-clockwise.
        boundary_tolerance: Signed distance tolerance allowing points on or
            slightly outside the boundary edges to count as inside.

    Returns:
        Boolean ndarray of shape ``(M,)``.
    """
    next_boundary_vertices = np.roll(convex_boundary_ccw, -1, axis=0)
    edge_vectors = next_boundary_vertices - convex_boundary_ccw
    relative_points = (
        points[:, np.newaxis, :] - convex_boundary_ccw[np.newaxis, :, :]
    )
    cross_products = (
        edge_vectors[np.newaxis, :, 0] * relative_points[:, :, 1]
        - edge_vectors[np.newaxis, :, 1] * relative_points[:, :, 0]
    )
    return np.all(cross_products >= -boundary_tolerance, axis=1)


def is_polygon_inside_convex_boundary(
    polygon_vertices: np.ndarray,
    convex_boundary_ccw: np.ndarray,
    boundary_tolerance: float = _GEOMETRY_EPSILON,
) -> bool:
    """Return True if an entire simple polygon lies inside a convex boundary.

    Because the boundary polygon is convex, any simple polygon (convex or
    concave) lies completely within the boundary if and only if all of its
    vertices lie within the boundary.

    Args:
        polygon_vertices: Float64 array of shape ``(N, 2)`` of polygon
            vertices.
        convex_boundary_ccw: Float64 array of shape ``(K, 2)`` of convex
            boundary vertices ordered counter-clockwise.
        boundary_tolerance: Signed distance tolerance along boundary edges.

    Returns:
        True if all polygon vertices lie inside or within tolerance of the
        convex boundary.
    """
    return bool(
        are_points_inside_convex_polygon(
            polygon_vertices, convex_boundary_ccw, boundary_tolerance
        ).all()
    )


def compute_bounding_box_2d(
    vertices_array: np.ndarray,
) -> tuple[float, float, float, float]:
    """Return the axis-aligned 2D bounding box of a vertex array.

    Args:
        vertices_array: Array of shape ``(N, 2)`` of ``(x, y)`` coordinates.

    Returns:
        Tuple ``(x_min, y_min, x_max, y_max)`` as floats.
    """
    x_min = float(np.min(vertices_array[:, 0]))
    y_min = float(np.min(vertices_array[:, 1]))
    x_max = float(np.max(vertices_array[:, 0]))
    y_max = float(np.max(vertices_array[:, 1]))
    return (x_min, y_min, x_max, y_max)


def do_bounding_boxes_overlap(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
    tolerance: float = _GEOMETRY_EPSILON,
) -> bool:
    """Return True if two axis-aligned 2D bounding boxes overlap.

    Args:
        box_a: First bounding box ``(x_min, y_min, x_max, y_max)``.
        box_b: Second bounding box ``(x_min, y_min, x_max, y_max)``.
        tolerance: Expansion tolerance applied to each box comparison.

    Returns:
        True when the two boxes overlap along both X and Y axes.
    """
    a_x_min, a_y_min, a_x_max, a_y_max = box_a
    b_x_min, b_y_min, b_x_max, b_y_max = box_b
    overlaps_x = (
        a_x_min <= b_x_max + tolerance and b_x_min <= a_x_max + tolerance
    )
    overlaps_y = (
        a_y_min <= b_y_max + tolerance and b_y_min <= a_y_max + tolerance
    )
    return bool(overlaps_x and overlaps_y)
