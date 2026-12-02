"""Parametric polygonal pyramid cells for the parametric wall art."""

import math

import cadquery
from ocp_viewer import show


class WAPolygonCell:
    """A regular polygonal pyramid cell.

    Attributes:
        n_sides: Number of sides of the polygon base.
        diameter: Circumscribed-circle diameter of the polygon base.
        height: Height of the pyramid from the base to the apex.
    """

    def __init__(self, n_sides: int, diameter: float, height: float) -> None:
        """Initialize a regular polygonal pyramid cell.

        Args:
            n_sides: Number of sides of the polygon base.
            diameter: Circumscribed-circle diameter of the polygon base.
            height: Height of the pyramid from the base to the apex.
        """
        self.n_sides = n_sides
        self.diameter = diameter
        self.height = height

    def get_cell(self) -> cadquery.Workplane:
        """Build the pyramid cell.

        The base polygon is extruded with a taper angle chosen so that the
        cross-section shrinks to a single point at the top of the sweep,
        yielding a true pyramid with planar side faces.

        Returns:
            A CadQuery workplane containing the pyramid solid.

        Raises:
            ValueError: If n_sides is below 3, or diameter or height is not
                positive.
        """
        if self.n_sides < 3:
            raise ValueError(f"n_sides must be at least 3, got {self.n_sides}")
        if self.diameter <= 0 or self.height <= 0:
            raise ValueError(
                f"diameter and height must be positive, "
                f"got {self.diameter} and {self.height}"
            )

        in_radius = self.diameter / 2.0 * math.cos(math.pi / self.n_sides)
        taper_angle = math.degrees(math.atan(in_radius / self.height))

        base = cadquery.Workplane("XY").polygon(self.n_sides, self.diameter)
        return base.extrude(self.height, taper=taper_angle)


if __name__ == "__main__":
    n_sides = 6
    diameter = 10.0
    height = 5.0

    cell = WAPolygonCell(n_sides, diameter, height)
    cell_shape = cell.get_cell()

    show(cell_shape)
