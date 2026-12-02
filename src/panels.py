"""Rectangular wall art panels tiled with WAPolygonCell shapes."""

import math

import cadquery
from cadquery import Vector
from cadquery.occ_impl.shapes import compound

from cells import WAPolygonCell

_SQRT3 = math.sqrt(3)

# Tolerance when testing whether a cell fits inside the panel boundary,
# to absorb the numeric slack in the bounding boxes of lofted solids.
_EPS = 1e-6


class WARectangularPanel:
    """A rectangular panel tiled with regular polygon cells.

    The cells (lofted from a regular polygon base to a small circular top)
    are replicated across a square/hexagonal/triangular tiling until they
    cover the rectangle. By default the tiled solid is trimmed at the panel
    boundary so cells are cut where they reach the edge; with ``cut_edges``
    set false, cells that would extend past the edge are dropped instead,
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
        """Initialize a rectangular tiled panel.

        Args:
            n_sides: Number of sides of the cell polygon (3, 4, or 6).
            width: Panel width along the X axis.
            height: Panel height along the Y axis.
            depth: Panel depth along the Z axis.
            cell_diameter: Circumscribed-circle diameter of each cell.
            top_radius: Radius of the circular cross-section at the top
                of each cell.
            spacing: Uniform gap between neighbouring cells. The cells keep
                their nominal size; the tiling lattice is widened so that
                neighbouring cells are separated by this gap.
            cut_edges: When true, the tiled solid is trimmed at the panel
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

    @staticmethod
    def _touch_distance(n_sides: int, r: float) -> float:
        """Centre-to-centre distance between two touching neighbours.

        In the nominal tiling every pair of neighbours share an edge, so
        this is 2 * apothem, the inradius of the regular n-sided cell.
        """
        return 2.0 * r * math.cos(math.pi / n_sides)

    def _lattice_scale(self) -> float:
        """Scale factor that widens the lattice by the spacing gap.

        Neighbouring cells in the nominal tiling touch, so multiplying
        every lattice position (about the panel centre) by
        ``1 + spacing / touch`` opens a uniform gap of ``spacing`` between
        them while the cells keep their nominal size. Returns 1.0 when
        spacing is zero.
        """
        if self.spacing <= 0:
            return 1.0
        return (1.0 + self.spacing / self._touch_distance(
            self.n_sides, self.cell_diameter / 2.0))

    def get_panel(self) -> cadquery.Workplane:
        """Build the tiled panel.

        The cells are placed on the tiling lattice for n_sides. When
        ``cut_edges`` is true, the tiled solid is trimmed at the rectangle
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
            tiled = compound(*self._tiling(cell))
            boundary = (cadquery.Workplane("XY").box(
                self.width, self.height, self.depth).translate(
                    (self.width / 2, self.height / 2,
                     self.depth / 2)).vals()[0])
            return cadquery.Workplane("XY").newObject(
                [tiled.intersect(boundary)])
        return cadquery.Workplane("XY").newObject(
            [compound(*self._tiling_inside(cell))])

    def _tiling(self, cell: cadquery.Shape):
        """Yield each cell solid placed at its tiling position.

        Args:
            cell: The untransformed cell solid, centered at the origin.

        Yields:
            Translated (and, where the tiling requires it, rotated) copies
            of the cell covering the panel rectangle.
        """
        for x, y, rotation in self._tile_positions():
            solid = cell
            if rotation:
                solid = solid.rotate((0, 0, 0), (0, 0, 1), rotation)
            yield solid.translate(Vector(x, y, 0))

    def _tiling_inside(self, cell: cadquery.Shape):
        """Yield only the cells that fit entirely within the panel.

        Cells are placed exactly as in ``_tiling`` and kept only when
        their solid lies fully inside [0, width] x [0, height] x
        [0, depth].

        Args:
            cell: The untransformed cell solid, centered at the origin.

        Yields:
            Translated (and, where the tiling requires it, rotated) copies
            of the cell that do not extend past the panel boundary.
        """
        for x, y, rotation in self._tile_positions():
            solid = cell
            if rotation:
                solid = solid.rotate((0, 0, 0), (0, 0, 1), rotation)
            placed = solid.translate(Vector(x, y, 0))
            box = placed.BoundingBox()
            if (box.xmin >= -_EPS and box.xmax <= self.width + _EPS
                    and box.ymin >= -_EPS and box.ymax <= self.height + _EPS
                    and box.zmin >= -_EPS and box.zmax <= self.depth + _EPS):
                yield placed

    def _tile_positions(self) -> list[tuple[float, float, float]]:
        """Return cell centers (x, y, rotation degrees) covering the rectangle.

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
            raw = self._square_positions(r)
        elif self.n_sides == 6:
            raw = self._hex_positions(r)
        else:
            raw = self._triangle_positions(r)
        scale = self._lattice_scale()
        if scale == 1.0:
            return raw
        # Widen the lattice about the panel centre so the gap is uniform
        # and the pattern still reaches every edge.
        cx, cy = self.width / 2.0, self.height / 2.0
        return [(cx + (x - cx) * scale, cy + (y - cy) * scale, rotation)
                for x, y, rotation in raw]

    def _square_positions(self, r: float) -> list[tuple[float, float, float]]:
        """Return diamond-square tiling positions covering the panel."""
        n_x = math.ceil(self.width / r)
        n_y = math.ceil(self.height / r)
        return [(i * r, j * r, 0.0)
                for j in range(n_y + 1)
                for i in range(n_x + 1)
                if (i + j) % 2 == 0]

    def _hex_positions(self, r: float) -> list[tuple[float, float, float]]:
        """Return hexagonal tiling positions covering the panel."""
        x_step = 1.5 * r
        y_step = _SQRT3 * r
        n_c = math.ceil(self.width / x_step)
        n_r = math.ceil(self.height / y_step)
        return [(
            c * x_step,
            j * y_step + (y_step / 2 if c % 2 else 0.0),
            0.0,
        ) for c in range(n_c + 1) for j in range(-1, n_r + 1)]

    def _triangle_positions(self, r: float) -> list[tuple[float, float, float]]:
        """Return triangular tiling positions covering the panel."""
        side = _SQRT3 * r
        band = 1.5 * r
        n_bands = math.ceil(self.height / band)
        n_k = math.ceil(self.width / side)
        positions: list[tuple[float, float, float]] = []
        for row in range(n_bands + 1):
            for k in range(-1, n_k + 2):
                positions.append(
                    ((k + 0.5) * side, row * band + band / 3, 90.0))
                positions.append((k * side, row * band + 2 * band / 3, 270.0))
        return positions


if __name__ == "__main__":
    from ocp_viewer import show

    n_sides = 3

    panel = WARectangularPanel(
        n_sides,
        width=50.0,
        height=50.0,
        depth=5.0,
        cell_diameter=10.0,
        top_radius=0.5,
    )
    show(panel.get_panel())
