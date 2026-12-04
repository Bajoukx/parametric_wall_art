"""Parametric lofted cells for the parametric wall art."""

import math

import cadquery
from ocp_viewer import show

_SUPPORTED_SIDES = (3, 4, 6)


class WARegularPolygonCell:
    """A cell lofted from a regular polygon base to a small circular top.

    The polygon base is sized by either its circumscribed-circle diameter
    or its side length; exactly one of the two must be given. With a
    positive ``base_height`` a flat polygon slab of that height is added
    under the loft.

    Attributes:
        n_sides: Number of sides of the polygon base.
        diameter: Circumscribed-circle diameter of the polygon base, or
            None when sized by side_length.
        side_length: Length of one side of the polygon base, or None when
            sized by diameter.
        height: Height of the cell from the base to the top.
        top_radius: Radius of the circular cross-section at the top.
        base_height: Height of the flat polygon slab under the loft; the
            loft starts at z = base_height and the total cell height is
            base_height + height. Zero adds no slab.
    """

    def __init__(
        self,
        n_sides: int,
        height: float,
        diameter: float | None = None,
        side_length: float | None = None,
        top_radius: float = 0.1,
        base_height: float = 0.0,
    ) -> None:
        """Initialize a polygon-to-circle lofted cell.

        Args:
            n_sides: Number of sides of the polygon base.
            height: Height of the cell from the base to the top.
            diameter: Circumscribed-circle diameter of the polygon base.
            side_length: Length of one side of the polygon base. Exactly
                one of diameter and side_length must be given.
            top_radius: Radius of the circular cross-section at the top.
            base_height: Height of the flat polygon slab under the loft.
                Must be non-negative; zero adds no slab.
        """
        self.n_sides = n_sides
        self.diameter = diameter
        self.side_length = side_length
        self.height = height
        self.top_radius = top_radius
        self.base_height = base_height

    def get_cell(self) -> cadquery.Workplane:
        """Build the cell by lofting from the polygon base to a small circle.

        The base polygon is lofted to a small circular cross-section at the
        top of the cell, yielding a smoothly tapered solid with a polygonal
        base and a circular top.

        Returns:
            A CadQuery workplane containing the lofted solid.

        Raises:
            ValueError: If n_sides is not one of (3, 4, 6), if neither
                diameter nor side_length is given, if both are given, or
                if diameter, side_length, height, or top_radius is not
                positive, or if base_height is negative.
        """
        self._validate_base()
        if self.height <= 0 or self.top_radius <= 0:
            raise ValueError(
                "height and top_radius must be positive, "
                f"got {self.height} and {self.top_radius}")

        if self.diameter is not None:
            polygon_diameter = self.diameter
        else:
            # side_length = 2 * R * sin(pi / n), so diameter = 2 * R.
            polygon_diameter = (
                self.side_length / math.sin(math.pi / self.n_sides))

        loft = (
            cadquery.Workplane("XY")
            .workplane(offset=self.base_height)
            .polygon(self.n_sides, polygon_diameter)
            .workplane(offset=self.height)
            .circle(self.top_radius)
            .loft()
            .vals()[0]
        )
        if self.base_height > 0:
            base = self._base_solid()
            return cadquery.Workplane("XY").newObject([loft.fuse(base)])
        return cadquery.Workplane("XY").newObject([loft])

    def get_base(self) -> cadquery.Workplane:
        """Build the cell's flat polygon base slab.

        The slab has the polygon base of the cell (its default
        orientation) and a height of ``base_height`` along z, starting
        at z = 0.

        Returns:
            A CadQuery workplane containing the extruded polygon solid.

        Raises:
            ValueError: If the base polygon dimensions are invalid, see
                ``get_cell``, or if base_height is zero (a zero-height
                slab is not a solid).
        """
        self._validate_base()
        if self.base_height == 0:
            raise ValueError(
                f"base_height must be positive, got {self.base_height}")
        return cadquery.Workplane("XY").newObject([self._base_solid()])

    def _validate_base(self) -> None:
        """Validate the base polygon dimensions of the cell.

        Raises:
            ValueError: If n_sides is not one of (3, 4, 6), if neither
                diameter nor side_length is given, if both are given, or
                if diameter, side_length, or base_height is not a valid
                dimension.
        """
        if self.n_sides not in _SUPPORTED_SIDES:
            raise ValueError(
                f"n_sides must be one of {_SUPPORTED_SIDES}, got "
                f"{self.n_sides}")
        if self.diameter is None and self.side_length is None:
            raise ValueError(
                "either diameter or side_length must be specified")
        if self.diameter is not None and self.side_length is not None:
            raise ValueError("diameter and side_length are mutually exclusive")
        if self.diameter is not None and self.diameter <= 0:
            raise ValueError(f"diameter must be positive, got {self.diameter}")
        if self.side_length is not None and self.side_length <= 0:
            raise ValueError(
                f"side_length must be positive, got {self.side_length}")
        if self.base_height < 0:
            raise ValueError(
                f"base_height must be non-negative, got {self.base_height}")

    def _base_solid(self) -> cadquery.Shape:
        """Return the cell's base slab as a solid at z = 0."""
        if self.diameter is not None:
            polygon_diameter = self.diameter
        else:
            # side_length = 2 * R * sin(pi / n), so diameter = 2 * R.
            polygon_diameter = (
                self.side_length / math.sin(math.pi / self.n_sides))
        return (
            cadquery.Workplane("XY")
            .polygon(self.n_sides, polygon_diameter)
            .extrude(self.base_height)
            .vals()[0]
        )


if __name__ == "__main__":
    n_sides = 6
    diameter = 10.0
    height = 5.0

    cell = WARegularPolygonCell(n_sides, height, diameter=diameter)
    cell_shape = cell.get_cell()

    show(cell_shape)
