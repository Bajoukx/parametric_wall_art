"""Rectangular wall art panels packed with WAPolygonCell shapes."""

import numpy as np

import cadquery
from cadquery import Vector
from cadquery.occ_impl.shapes import compound

from cells import WAPolygonCell
from lattice import cell_positions

# Tolerance when testing whether a cell fits inside the panel boundary,
# to absorb the numeric slack in the bounding boxes of lofted solids.
_EPS = 1e-6


class WARectangularPanel:
    """A rectangular panel packed with regular polygon cells.

    The cells (lofted from a regular polygon base to a small circular top)
    are replicated across a square/hexagonal/triangular cell pattern until
    they cover the rectangle. By default the packed solid is trimmed at the
    panel boundary so cells are cut where they reach the edge; with
    ``cut_edges`` set false, cells that would extend past the edge are
    dropped instead,
    leaving whole cells that fit entirely inside. With a non-zero
    ``spacing`` the outermost ring of cells may sit inside the boundary,
    so the pattern is not guaranteed to reach every edge.

    Attributes:
        n_sides: Number of sides of the cell polygon (3, 4, or 6).
        width: Panel width along the X axis.
        height: Panel height along the Y axis.
        depth: Panel depth along the Z axis.
        cell_diameter: Circumscribed-circle diameter of each cell.
        top_radius: Radius of the circular cross-section at the top of
            each cell.
        spacing: Uniform gap between neighbouring cells.
        cut_edges: When true, trim cells at the panel boundary; when false,
            drop cells that would extend past the edge.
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
        spacing: float = 0.0,
        cut_edges: bool = True,
    ) -> None:
        """Initialize a rectangular packed panel.

        Args:
            n_sides: Number of sides of the cell polygon (3, 4, or 6).
            width: Panel width along the X axis.
            height: Panel height along the Y axis.
            depth: Panel depth along the Z axis.
            cell_diameter: Circumscribed-circle diameter of each cell.
            top_radius: Radius of the circular cross-section at the top
                of each cell.
            spacing: Uniform gap between neighbouring cells. The cells keep
                their nominal size; the cell lattice is widened so that
                neighbouring cells are separated by this gap.
            cut_edges: When true, the packed solid is trimmed at the panel
                boundary (cells are cut at the edge). When false, cells that
                would extend past the edge are dropped instead.

        Raises:
            ValueError: If n_sides is not one of SUPPORTED_SIDES, if any of
                width, height, depth, cell_diameter, or top_radius is not
                positive, or if spacing is negative.
        """
        if n_sides not in self.SUPPORTED_SIDES:
            raise ValueError(
                f"n_sides must be one of {self.SUPPORTED_SIDES}, got {n_sides}")
        if width <= 0 or height <= 0 or depth <= 0:
            raise ValueError(f"width, height, and depth must be positive, "
                             f"got {width}, {height}, and {depth}")
        if cell_diameter <= 0 or top_radius <= 0:
            raise ValueError(f"cell_diameter and top_radius must be positive, "
                             f"got {cell_diameter} and {top_radius}")
        if spacing < 0:
            raise ValueError(
                f"spacing must be non-negative, got {spacing}")
        self.n_sides = n_sides
        self.width = width
        self.height = height
        self.depth = depth
        self.cell_diameter = cell_diameter
        self.top_radius = top_radius
        self.spacing = spacing
        self.cut_edges = cut_edges

    def get_panel(self) -> cadquery.Workplane:
        """Build the packed panel.

        The cells are placed on the cell lattice for n_sides. When
        ``cut_edges`` is true, the packed solid is trimmed at the rectangle
        [0, width] x [0, height] x [0, depth]; when false, cells that
        extend past the rectangle are dropped and the whole cells are
        kept as is. The resulting compound is returned as a workplane.

        Returns:
            A CadQuery workplane containing the panel compound.
        """
        cell = (WAPolygonCell(
            self.n_sides,
            self.cell_diameter,
            self.depth,
            top_radius=self.top_radius,
        ).get_cell().vals()[0])
        if self.cut_edges:
            packed = compound(*self._cells(cell))
            boundary = (cadquery.Workplane("XY").box(
                self.width, self.height, self.depth).translate(
                    (self.width / 2, self.height / 2,
                     self.depth / 2)).vals()[0])
            return cadquery.Workplane("XY").newObject(
                [packed.intersect(boundary)])
        return cadquery.Workplane("XY").newObject(
            [compound(*self._cells_inside(cell))])

    def _positions(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the widened cell centers (x, y, rotation) for this panel."""
        return cell_positions(
            self.n_sides,
            self.width,
            self.height,
            self.cell_diameter,
            self.spacing,
        )

    def _cells(self, cell: cadquery.Shape):
        """Yield each cell solid placed at its cell position.

        Args:
            cell: The untransformed cell solid, centered at the origin.

        Yields:
            Translated (and, where the cell pattern requires it, rotated)
            copies of the cell covering the panel rectangle.
        """
        x, y, rotation = self._positions()
        for i in range(x.size):
            solid = cell
            if rotation[i]:
                solid = solid.rotate((0, 0, 0), (0, 0, 1), float(rotation[i]))
            yield solid.translate(
                Vector(float(x[i]), float(y[i]), 0.0))

    def _cells_inside(self, cell: cadquery.Shape):
        """Yield only the cells that fit entirely within the panel.

        Cells are placed exactly as in ``_cells`` and kept only when
        their solid lies fully inside [0, width] x [0, height] x
        [0, depth].

        Args:
            cell: The untransformed cell solid, centered at the origin.

        Yields:
            Translated (and, where the cell pattern requires it, rotated)
            copies
            of the cell that do not extend past the panel boundary.
        """
        x, y, rotation = self._positions()
        for i in range(x.size):
            solid = cell
            if rotation[i]:
                solid = solid.rotate((0, 0, 0), (0, 0, 1), float(rotation[i]))
            placed = solid.translate(
                Vector(float(x[i]), float(y[i]), 0.0))
            box = placed.BoundingBox()
            if (box.xmin >= -_EPS and box.xmax <= self.width + _EPS
                    and box.ymin >= -_EPS and box.ymax <= self.height + _EPS
                    and box.zmin >= -_EPS and box.zmax <= self.depth + _EPS):
                yield placed


if __name__ == "__main__":
    from ocp_viewer import show

    n_sides = 4

    panel = WARectangularPanel(
        n_sides,
        width=50.0,
        height=50.0,
        depth=5.0,
        cell_diameter=10.0,
        top_radius=0.5,
        spacing=1.0,
    )
    show(panel.get_panel())
