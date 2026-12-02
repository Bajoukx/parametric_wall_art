"""Parametric lofted cells for the parametric wall art."""

import cadquery
from ocp_viewer import show


class WAPolygonCell:
    """A cell lofted from a regular polygon base to a small circular top.

    Attributes:
        n_sides: Number of sides of the polygon base.
        diameter: Circumscribed-circle diameter of the polygon base.
        height: Height of the cell from the base to the top.
        top_radius: Radius of the circular cross-section at the top.
    """

    def __init__(
        self,
        n_sides: int,
        diameter: float,
        height: float,
        top_radius: float = 0.1,
    ) -> None:
        """Initialize a polygon-to-circle lofted cell.

        Args:
            n_sides: Number of sides of the polygon base.
            diameter: Circumscribed-circle diameter of the polygon base.
            height: Height of the cell from the base to the top.
            top_radius: Radius of the circular cross-section at the top.
        """
        self.n_sides = n_sides
        self.diameter = diameter
        self.height = height
        self.top_radius = top_radius

    def get_cell(self) -> cadquery.Workplane:
        """Build the cell by lofting from the polygon base to a small circle.

        The base polygon is lofted to a small circular cross-section at the
        top of the cell, yielding a smoothly tapered solid with a polygonal
        base and a circular top.

        Returns:
            A CadQuery workplane containing the lofted solid.

        Raises:
            ValueError: If n_sides is below 3, or diameter, height, or
                top_radius is not positive.
        """
        if self.n_sides < 3:
            raise ValueError(f"n_sides must be at least 3, got {self.n_sides}")
        if self.diameter <= 0 or self.height <= 0 or self.top_radius <= 0:
            raise ValueError(
                "diameter, height, and top_radius must be positive, "
                f"got {self.diameter}, {self.height}, and {self.top_radius}"
            )

        wp = (
            cadquery.Workplane("XY")
            .polygon(self.n_sides, self.diameter)
            .workplane(offset=self.height)
            .circle(self.top_radius)
        )
        return wp.loft()


if __name__ == "__main__":
    n_sides = 6
    diameter = 10.0
    height = 5.0

    cell = WAPolygonCell(n_sides, diameter, height)
    cell_shape = cell.get_cell()

    show(cell_shape)
