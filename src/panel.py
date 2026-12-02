"""Rectangular wall art panels tiled with WAPolygonCell shapes."""

import math

import cadquery
import cadquery.occ_impl.shapes as S
from cadquery import Vector

from cells import WAPolygonCell

_SQRT3 = math.sqrt(3)


class WARectangularPanel:
    """A rectangular panel tiled with regular polygon cells.

    The cells (lofted from a regular polygon base to a small circular top)
    are replicated across a square/hexagonal/triangular tiling until they
    cover the rectangle, and the tiled solid is trimmed at the panel
    boundary, so the result always spans the full rectangle.

    Attributes:
        n_sides: Number of sides of the cell polygon (3, 4, or 6).
        width: Panel width along the X axis.
        height: Panel height along the Y axis.
        depth: Panel depth along the Z axis.
        cell_diameter: Circumscribed-circle diameter of each cell.
        top_radius: Radius of the circular cross-section at the top of
            each cell.
    """

    SUPPORTED_SIDES = (3, 4, 6)

    def __init__(
        self,
        n_sides: int,
        width: float,
        height: float,
        depth: float,
        cell_diameter: float,
        top_radius: float = 0.1,
    ) -> None:
        """Initialize a rectangular tiled panel.

        Args:
            n_sides: Number of sides of the cell polygon (3, 4, or 6).
            width: Panel width along the X axis.
            height: Panel height along the Y axis.
            depth: Panel depth along the Z axis.
            cell_diameter: Circumscribed-circle diameter of each cell.
            top_radius: Radius of the circular cross-section at the top
                of each cell.

        Raises:
            ValueError: If n_sides is not one of SUPPORTED_SIDES, or if
                any of width, height, depth, cell_diameter, or top_radius
                is not positive.
        """
        if n_sides not in self.SUPPORTED_SIDES:
            raise ValueError(
                f"n_sides must be one of {self.SUPPORTED_SIDES}, got {n_sides}"
            )
        if width <= 0 or height <= 0 or depth <= 0:
            raise ValueError(
                f"width, height, and depth must be positive, "
                f"got {width}, {height}, and {depth}"
            )
        if cell_diameter <= 0 or top_radius <= 0:
            raise ValueError(
                f"cell_diameter and top_radius must be positive, "
                f"got {cell_diameter} and {top_radius}"
            )
        self.n_sides = n_sides
        self.width = width
        self.height = height
        self.depth = depth
        self.cell_diameter = cell_diameter
        self.top_radius = top_radius

    def get_panel(self) -> cadquery.Workplane:
        """Build the tiled panel.

        The cells are placed on the tiling lattice for n_sides, the tiled
        solid is trimmed at the rectangle [0, width] x [0, height] x
        [0, depth], and the trimmed compound is returned as a workplane.

        Returns:
            A CadQuery workplane containing the panel compound.
        """
        cell = (
            WAPolygonCell(
                self.n_sides,
                self.cell_diameter,
                self.depth,
                top_radius=self.top_radius,
            )
            .get_cell()
            .vals()[0]
        )
        tiled = S.compound(*self._tiling(cell))
        boundary = (
            cadquery.Workplane("XY")
            .box(self.width, self.height, self.depth)
            .translate((self.width / 2, self.height / 2, self.depth / 2))
            .vals()[0]
        )
        return cadquery.Workplane("XY").newObject([tiled.intersect(boundary)])

    def _tiling(self, cell: cadquery.Shape):
        """Yield each cell solid placed at its tiling position.

        Args:
            cell: The untransformed cell solid, centered at the origin.

        Yields:
            Translated (and, where the tiling requires it, rotated) copies
            of the cell covering the panel rectangle.
        """
        for x, y, rotation in self._tile_positions():
            solid = cell if rotation == 0 else cell.rotate((0, 0, 0), (0, 0, 1), rotation)
            yield solid.translate(Vector(x, y, 0))

    def _tile_positions(self) -> list[tuple[float, float, float]]:
        """Cell centers (x, y, rotation degrees) covering the rectangle.

        Tiling lattices (all polygons are drawn with their default
        orientation, i.e. a vertex on the +X axis):
        - n_sides == 4: diamond squares on the checkerboard lattice
          (i * R, j * R) for i + j even.
        - n_sides == 6: hexagons with x step 1.5 * R, y step sqrt(3) * R,
          odd columns shifted sqrt(3) * R / 2 in y.
        - n_sides == 3: triangle bands of height 1.5 * R; up-triangles
          (rotated 90 degrees) at ((k + 0.5) * s, r * h + h / 3) and
          down-triangles (rotated 270 degrees) at (k * s, r * h + 2h / 3),
          where s = sqrt(3) * R and h = 1.5 * R.

        Returns:
            One entry per cell, with enough margin to cover the panel.
        """
        r = self.cell_diameter / 2.0
        if self.n_sides == 4:
            return self._square_positions(r)
        if self.n_sides == 6:
            return self._hex_positions(r)
        return self._triangle_positions(r)

    def _square_positions(self, r: float) -> list[tuple[float, float, float]]:
        """Diamond-square tiling covering the panel."""
        n_x = int(math.ceil(self.width / r))
        n_y = int(math.ceil(self.height / r))
        return [
            (i * r, j * r, 0.0)
            for j in range(n_y + 1)
            for i in range(n_x + 1)
            if (i + j) % 2 == 0
        ]

    def _hex_positions(self, r: float) -> list[tuple[float, float, float]]:
        """Hexagonal tiling covering the panel."""
        x_step = 1.5 * r
        y_step = _SQRT3 * r
        n_c = int(math.ceil(self.width / x_step))
        n_r = int(math.ceil(self.height / y_step))
        return [
            (
                c * x_step,
                j * y_step + (y_step / 2 if c % 2 else 0.0),
                0.0,
            )
            for c in range(n_c + 1)
            for j in range(-1, n_r + 1)
        ]

    def _triangle_positions(self, r: float) -> list[tuple[float, float, float]]:
        """Triangular tiling covering the panel."""
        side = _SQRT3 * r
        band = 1.5 * r
        n_bands = int(math.ceil(self.height / band))
        n_k = int(math.ceil(self.width / side))
        positions: list[tuple[float, float, float]] = []
        for row in range(n_bands + 1):
            for k in range(-1, n_k + 2):
                positions.append(((k + 0.5) * side, row * band + band / 3, 90.0))
                positions.append((k * side, row * band + 2 * band / 3, 270.0))
        return positions


if __name__ == "__main__":
    from ocp_viewer import show

    for n_sides in (3, 4, 6):
        panel = WARectangularPanel(
            n_sides,
            width=50.0,
            height=50.0,
            depth=5.0,
            cell_diameter=10.0,
            top_radius=0.5,
        )
        show(panel.get_panel())
