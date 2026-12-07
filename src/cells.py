"""Parametric 3D lofted cells for the parametric wall art.

This module defines the abstract ``WACell`` base class and concrete cell
implementations for regular polygons (``WARegularPolygonCell``) and arbitrary
simple 2D polygons (``WANonRegularPolygonCell``).
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
import math

import cadquery
import numpy as np

from polygon_math import (
    compute_polygon_centroid,
    compute_regular_polygon_vertices,
    resolve_regular_polygon_diameter,
    validate_simple_polygon_vertices,
)


def _validate_vertical_dimensions(
    height: float,
    top_radius: float,
    base_height: float,
) -> None:
    """Validate vertical cell dimensions and top circle radius.

    Args:
        height: Vertical height of the tapered loft section.
        top_radius: Radius of the circular top cross-section.
        base_height: Vertical thickness of the optional flat base slab.

    Raises:
        ValueError: If ``height`` or ``top_radius`` is not positive and finite,
            or if ``base_height`` is negative or non-finite.
    """
    if (
        isinstance(height, bool)
        or not math.isfinite(height)
        or height <= 0.0
    ):
        raise ValueError(f"height must be positive, got {height!r}.")
    if (
        isinstance(top_radius, bool)
        or not math.isfinite(top_radius)
        or top_radius <= 0.0
    ):
        raise ValueError(f"top_radius must be positive, got {top_radius!r}.")
    if (
        isinstance(base_height, bool)
        or not math.isfinite(base_height)
        or base_height < 0.0
    ):
        raise ValueError(
            f"base_height must be non-negative, got {base_height!r}."
        )


class WACell(ABC):
    """Abstract base class for a 3D lofted wall-art cell.

    Every cell consists of a 2D closed planar base profile on the XY plane
    lofted upward by ``height`` to a small circular top cross-section of radius
    ``top_radius``. When ``base_height`` is positive, a vertical prismatic base
    slab of that height sits underneath the loft (from z = 0 to
    z = base_height), so the loft spans [base_height, base_height + height].

    Attributes:
        height: Vertical height of the tapered loft section (must be positive).
        top_radius: Radius of the circular top face (must be positive).
        base_height: Vertical thickness of the flat prismatic base slab beneath
            the loft (must be non-negative; 0.0 omits the slab).
    """

    def __init__(
        self,
        height: float,
        top_radius: float = 0.1,
        base_height: float = 0.0,
    ) -> None:
        """Initialize common vertical dimensions for a lofted cell.

        Args:
            height: Vertical height of the tapered loft section.
            top_radius: Radius of the circular cross-section at the top.
            base_height: Height of the flat prismatic base slab under the loft.

        Raises:
            ValueError: If ``height`` or ``top_radius`` is not positive, or if
                ``base_height`` is negative.
        """
        _validate_vertical_dimensions(height, top_radius, base_height)
        self.height = float(height)
        self.top_radius = float(top_radius)
        self.base_height = float(base_height)

    @property
    def total_height(self) -> float:
        """Return total cell height including any prismatic base slab."""
        return self.base_height + self.height

    @abstractmethod
    def get_base_vertices(self) -> np.ndarray:
        """Return ``(N, 2)`` float64 2D base vertices in local coordinates."""

    @abstractmethod
    def get_top_center(self) -> tuple[float, float]:
        """Return ``(x, y)`` local center of the circular top cross-section."""

    @abstractmethod
    def draw_base_profile(
        self,
        workplane: cadquery.Workplane,
    ) -> cadquery.Workplane:
        """Draw the closed 2D base wire onto ``workplane`` and return it."""

    def get_cell(self) -> cadquery.Workplane:
        """Build the complete 3D cell solid (loft plus optional base slab).

        Returns:
            A CadQuery ``Workplane`` containing the finished cell solid.
        """
        loft_solid = self._build_loft_solid()
        if self.base_height > 0.0:
            base_slab = self._build_base_slab_solid()
            return cadquery.Workplane("XY").newObject(
                [loft_solid.fuse(base_slab)]
            )
        return cadquery.Workplane("XY").newObject([loft_solid])

    def get_base(self) -> cadquery.Workplane:
        """Build the cell's flat prismatic base slab at ``z = 0``.

        Returns:
            A CadQuery ``Workplane`` containing the extruded base slab solid.

        Raises:
            ValueError: If ``base_height`` is not positive.
        """
        if self.base_height <= 0.0:
            raise ValueError(
                "base_height must be positive to build a base slab, "
                f"got {self.base_height}."
            )
        return cadquery.Workplane("XY").newObject(
            [self._build_base_slab_solid()]
        )

    def _build_loft_solid(self) -> cadquery.Shape:
        """Loft the 2D base profile at ``z = base_height`` to the top circle."""
        top_center_x, top_center_y = self.get_top_center()
        base_plane = cadquery.Workplane("XY").workplane(
            offset=self.base_height
        )
        return (
            self.draw_base_profile(base_plane)
            .workplane(offset=self.height)
            .center(top_center_x, top_center_y)
            .circle(self.top_radius)
            .loft()
            .vals()[0]
        )

    def _build_base_slab_solid(self) -> cadquery.Shape:
        """Extrude the 2D base profile upward from ``z = 0`` by base_height."""
        return (
            self.draw_base_profile(cadquery.Workplane("XY"))
            .extrude(self.base_height)
            .vals()[0]
        )


class WARegularPolygonCell(WACell):
    """A cell lofted from a regular polygon base to a small circular top.

    The polygon base is sized by either its circumscribed-circle diameter or
    its side length; exactly one of the two must be provided. Supports any
    integer ``num_sides >= 3``.

    Attributes:
        num_sides: Number of sides of the regular polygon base.
        diameter: Circumscribed-circle diameter, or ``None`` if sized by
            ``side_length``.
        side_length: Length of each polygon edge, or ``None`` if sized by
            ``diameter``.
        circumscribed_diameter: Resolved circumscribed-circle diameter.
    """

    def __init__(
        self,
        num_sides: int,
        height: float,
        diameter: float | None = None,
        side_length: float | None = None,
        top_radius: float = 0.1,
        base_height: float = 0.0,
    ) -> None:
        """Initialize a regular-polygon-to-circle lofted cell.

        Args:
            num_sides: Number of polygon sides (integer >= 3).
            height: Vertical height of the tapered loft section.
            diameter: Circumscribed-circle diameter, mutually exclusive with
                ``side_length``.
            side_length: Edge length of the regular polygon, mutually exclusive
                with ``diameter``.
            top_radius: Radius of the circular cross-section at the top.
            base_height: Thickness of the optional prismatic base slab.

        Raises:
            ValueError: If ``num_sides < 3``, sizing arguments are invalid, or
                vertical dimensions are invalid.
        """
        self.circumscribed_diameter = resolve_regular_polygon_diameter(
            num_sides,
            diameter=diameter,
            side_length=side_length,
            min_sides=3,
        )
        super().__init__(
            height=height,
            top_radius=top_radius,
            base_height=base_height,
        )
        self.num_sides = num_sides
        self.diameter = diameter
        self.side_length = side_length

    def get_base_vertices(self) -> np.ndarray:
        """Return ``(num_sides, 2)`` CCW base vertices in local coordinates."""
        return compute_regular_polygon_vertices(
            self.num_sides,
            self.circumscribed_diameter,
        )

    def get_top_center(self) -> tuple[float, float]:
        """Return ``(0.0, 0.0)`` as the centered circular top position."""
        return (0.0, 0.0)

    def draw_base_profile(
        self,
        workplane: cadquery.Workplane,
    ) -> cadquery.Workplane:
        """Draw the regular polygon base wire onto ``workplane``."""
        return workplane.polygon(self.num_sides, self.circumscribed_diameter)


class WANonRegularPolygonCell(WACell):
    """A cell lofted from an arbitrary simple 2D polygon to a circular top.

    Supports any non-self-intersecting, non-degenerate 2D polygon (convex or
    concave). By default, the circular top is placed above the polygon's 2D
    area centroid.

    Attributes:
        vertices: Immutable tuple of validated ``(x, y)`` base vertices.
        top_center: ``(x, y)`` coordinates of the circular top cross-section.
    """

    def __init__(
        self,
        vertices: Sequence[Sequence[float]],
        height: float,
        top_radius: float = 0.1,
        base_height: float = 0.0,
        top_center: tuple[float, float] | None = None,
    ) -> None:
        """Initialize an arbitrary-polygon-to-circle lofted cell.

        Args:
            vertices: Sequence of 2D ``(x, y)`` coordinates forming a simple
                (non-self-intersecting) polygon.
            height: Vertical height of the tapered loft section.
            top_radius: Radius of the circular cross-section at the top.
            base_height: Thickness of the optional prismatic base slab.
            top_center: Optional ``(x, y)`` position for the top circle;
                defaults to the 2D area centroid of ``vertices``.

        Raises:
            ValueError: If ``vertices`` is not a valid simple polygon,
                ``top_center`` is invalid, or vertical dimensions are invalid.
        """
        self.vertices = validate_simple_polygon_vertices(vertices)
        self.top_center = self._resolve_top_center(top_center)
        super().__init__(
            height=height,
            top_radius=top_radius,
            base_height=base_height,
        )

    def _resolve_top_center(
        self,
        top_center: tuple[float, float] | None,
    ) -> tuple[float, float]:
        """Validate ``top_center`` or default to the 2D area centroid."""
        if top_center is None:
            return compute_polygon_centroid(
                np.asarray(self.vertices, dtype=np.float64)
            )
        if len(top_center) != 2:
            raise ValueError(
                f"top_center must have length 2, got {len(top_center)}."
            )
        center_x, center_y = top_center[0], top_center[1]
        if isinstance(center_x, bool) or isinstance(center_y, bool):
            raise ValueError(
                f"top_center must contain real numbers, got {top_center!r}."
            )
        float_x = float(center_x)
        float_y = float(center_y)
        if not (math.isfinite(float_x) and math.isfinite(float_y)):
            raise ValueError(
                "top_center must contain finite coordinates, "
                f"got {top_center!r}."
            )
        return (float_x, float_y)

    def get_base_vertices(self) -> np.ndarray:
        """Return ``(N, 2)`` float64 array of base polygon vertices."""
        return np.asarray(self.vertices, dtype=np.float64)

    def get_top_center(self) -> tuple[float, float]:
        """Return ``(x, y)`` coordinates of the circular top cross-section."""
        return self.top_center

    def draw_base_profile(
        self,
        workplane: cadquery.Workplane,
    ) -> cadquery.Workplane:
        """Draw the closed arbitrary polygon wire onto ``workplane``."""
        return workplane.polyline(list(self.vertices)).close()
