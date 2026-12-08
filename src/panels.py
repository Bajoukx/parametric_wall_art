"""Wall-art panel abstractions, cell placements, and concrete panel shapes.

Provides ``WACellPlacement`` for placing any ``WACell`` instance at arbitrary
``(x, y, rotation_degrees)`` coordinates, the abstract ``WAPanel`` base class,
and concrete rectangular, hexagonal, and equilateral triangular panels with
both direct placement and regular-lattice factory constructors.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Self

import cadquery
from cadquery import Vector
from cadquery.occ_impl.shapes import compound
import numpy as np

from cells import WACell, WARegularPolygonCell
from lattice import compute_regular_lattice_positions
from polygon_math import (
    compute_bounding_box_2d,
    compute_regular_polygon_vertices,
    do_bounding_boxes_overlap,
    is_polygon_inside_convex_boundary,
    resolve_regular_polygon_diameter,
    transform_polygon_vertices,
)


def _validate_positive_finite(value: float, name: str) -> float:
    """Validate that a numeric value is positive and finite."""
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be positive and finite, got {value!r}.")
    return float(value)


def _validate_finite_real(value: float, name: str) -> float:
    """Validate that a numeric value is a finite real number."""
    if isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return float(value)


@dataclass(frozen=True)
class WACellPlacement:
    """Immutable specification of a single cell placed on a panel XY plane.

    Attributes:
        cell: The 3D cell instance to place.
        x: X coordinate of the cell's local origin on the panel XY plane.
        y: Y coordinate of the cell's local origin on the panel XY plane.
        rotation_degrees: Counter-clockwise rotation about the local Z axis in
            degrees, applied before translating to ``(x, y)``.
    """

    cell: WACell
    x: float
    y: float
    rotation_degrees: float = 0.0

    def __post_init__(self) -> None:
        """Validate cell type and finite placement coordinates."""
        if not isinstance(self.cell, WACell):
            raise ValueError(
                f"cell must be an instance of WACell, got {self.cell!r}."
            )
        _validate_finite_real(self.x, "x")
        _validate_finite_real(self.y, "y")
        _validate_finite_real(self.rotation_degrees, "rotation_degrees")

    @property
    def position(self) -> tuple[float, float]:
        """Return the ``(x, y)`` placement origin on the panel XY plane."""
        return (float(self.x), float(self.y))

    def get_placed_base_vertices(self) -> np.ndarray:
        """Return ``(N, 2)`` base vertices transformed to panel coordinates."""
        return transform_polygon_vertices(
            self.cell.get_base_vertices(),
            self.x,
            self.y,
            self.rotation_degrees,
        )

    def transform_solid_to_placement(
        self,
        solid_at_origin: cadquery.Shape,
    ) -> cadquery.Shape:
        """Rotate and translate a local-origin solid to this placement."""
        transformed = solid_at_origin
        if self.rotation_degrees != 0.0:
            transformed = transformed.rotate(
                (0.0, 0.0, 0.0),
                (0.0, 0.0, 1.0),
                float(self.rotation_degrees),
            )
        return transformed.translate(
            Vector(float(self.x), float(self.y), 0.0)
        )


class WAPanel(ABC):
    """Abstract base class for a 3D wall-art panel holding placed cells.

    Subclasses define the 2D convex panel boundary and footprint extrusion.
    Users can supply arbitrary ``WACellPlacement`` sequences directly or
    construct regular tessellations via each subclass's factory classmethods.

    Attributes:
        cell_placements: Immutable tuple of cell placements on this panel.
        depth: Optional explicit Z-trimming depth for ``cut_edges=True``.
        cut_edges: When ``True``, trim cells to the panel boundary; when
            ``False``, keep only whole cells fitting inside the boundary.
    """

    def __init__(
        self,
        cell_placements: Sequence[WACellPlacement],
        depth: float | None = None,
        cut_edges: bool = True,
    ) -> None:
        """Initialize a panel from an explicit sequence of cell placements.

        Args:
            cell_placements: Sequence of ``WACellPlacement`` objects.
            depth: Optional positive trim depth along Z when ``cut_edges=True``.
            cut_edges: Whether to intersect cells with the panel perimeter.

        Raises:
            ValueError: If any placement is not a ``WACellPlacement`` or if
                ``depth`` is specified and not positive.
        """
        for placement in cell_placements:
            if not isinstance(placement, WACellPlacement):
                raise ValueError(
                    "cell_placements must contain WACellPlacement instances, "
                    f"got {placement!r}."
                )
        self.cell_placements = tuple(cell_placements)
        if depth is not None:
            self.depth: float | None = _validate_positive_finite(depth, "depth")
        else:
            self.depth = None
        self.cut_edges = bool(cut_edges)

    @abstractmethod
    def get_boundary_vertices(self) -> np.ndarray:
        """Return ``(M, 2)`` CCW float64 vertices of the convex boundary."""

    @abstractmethod
    def get_panel_center(self) -> tuple[float, float]:
        """Return the 2D geometric center ``(center_x, center_y)``."""

    @abstractmethod
    def build_footprint_plate(self, thickness: float) -> cadquery.Shape:
        """Build a 3D prism spanning the 2D boundary and ``[0, thickness]``."""

    def get_bounding_box_2d(self) -> tuple[float, float, float, float]:
        """Return axis-aligned ``(x_min, y_min, x_max, y_max)`` bounds."""
        return compute_bounding_box_2d(self.get_boundary_vertices())

    def get_effective_trim_depth(self) -> float:
        """Return Z-height used for the perimeter trimming prism."""
        if self.depth is not None:
            return self.depth
        if self.cell_placements:
            return max(
                placement.cell.total_height
                for placement in self.cell_placements
            )
        return 1.0

    def get_whole_cell_placements(self) -> tuple[WACellPlacement, ...]:
        """Return placements whose base polygons lie inside the boundary."""
        boundary_vertices = self.get_boundary_vertices()
        return tuple(
            placement
            for placement in self.cell_placements
            if self._is_placement_inside_boundary(placement, boundary_vertices)
        )

    def get_panel(self) -> cadquery.Workplane:
        """Build and return the 3D panel geometry as a CadQuery Workplane."""
        if self.cut_edges:
            panel_shape = self._build_trimmed_panel_solid()
        else:
            panel_shape = self._build_untrimmed_whole_cells_solid()
        return cadquery.Workplane("XY").newObject([panel_shape])

    def _is_placement_inside_boundary(
        self,
        placement: WACellPlacement,
        boundary_vertices: np.ndarray,
    ) -> bool:
        """Return True if ``placement`` lies inside ``boundary_vertices``."""
        return is_polygon_inside_convex_boundary(
            placement.get_placed_base_vertices(),
            boundary_vertices,
        )

    def _filter_placements_overlapping_bounds(self) -> list[WACellPlacement]:
        """Pre-filter placements via 2D bounding-box overlap before CAD cuts."""
        panel_box = self.get_bounding_box_2d()
        overlapping: list[WACellPlacement] = []
        for placement in self.cell_placements:
            cell_box = compute_bounding_box_2d(
                placement.get_placed_base_vertices()
            )
            if do_bounding_boxes_overlap(cell_box, panel_box):
                overlapping.append(placement)
        return overlapping

    def _build_transformed_solids_for_placements(
        self,
        placements: Sequence[WACellPlacement],
    ) -> list[cadquery.Shape]:
        """Build and transform solids, caching each unique ``WACell`` once."""
        cached_cell_solids: dict[int, cadquery.Shape] = {}
        transformed_solids: list[cadquery.Shape] = []
        for placement in placements:
            cell_id = id(placement.cell)
            untransformed_solid = cached_cell_solids.get(cell_id)
            if untransformed_solid is None:
                untransformed_solid = placement.cell.get_cell().val()
                cached_cell_solids[cell_id] = untransformed_solid
            transformed_solids.append(
                placement.transform_solid_to_placement(untransformed_solid)
            )
        return transformed_solids

    def _build_trimmed_panel_solid(self) -> cadquery.Shape:
        """Build all overlapping cells and intersect with the boundary prism."""
        candidate_placements = self._filter_placements_overlapping_bounds()
        if not candidate_placements:
            return compound()
        packed_cells = compound(
            *self._build_transformed_solids_for_placements(
                candidate_placements
            )
        )
        boundary_prism = self.build_footprint_plate(
            self.get_effective_trim_depth()
        )
        return packed_cells.intersect(boundary_prism)

    def _build_untrimmed_whole_cells_solid(self) -> cadquery.Shape:
        """Build a compound of whole cells fitting inside the panel boundary."""
        whole_placements = self.get_whole_cell_placements()
        if not whole_placements:
            return compound()
        return compound(
            *self._build_transformed_solids_for_placements(whole_placements)
        )

    @staticmethod
    def _build_regular_template_cell(
        num_sides: int,
        depth: float,
        cell_diameter: float | None,
        cell_side_length: float | None,
        top_radius: float,
        base_height: float,
    ) -> WARegularPolygonCell:
        """Validate depth/base_height and build a template regular cell."""
        valid_depth = _validate_positive_finite(depth, "depth")
        if (
            isinstance(base_height, bool)
            or not math.isfinite(base_height)
            or base_height < 0.0
        ):
            raise ValueError(
                f"base_height must be non-negative, got {base_height!r}."
            )
        if base_height >= valid_depth:
            raise ValueError(
                f"base_height ({base_height}) must be smaller than depth "
                f"({valid_depth})."
            )
        return WARegularPolygonCell(
            num_sides=num_sides,
            height=valid_depth - float(base_height),
            diameter=cell_diameter,
            side_length=cell_side_length,
            top_radius=top_radius,
            base_height=base_height,
        )

    @staticmethod
    def _generate_lattice_placements(
        template_cell: WARegularPolygonCell,
        bounding_box: tuple[float, float, float, float],
        spacing: float,
        anchor_point: tuple[float, float],
        expansion_center: tuple[float, float],
    ) -> list[WACellPlacement]:
        """Generate ``WACellPlacement`` list covering ``bounding_box``."""
        if not isinstance(template_cell, WARegularPolygonCell):
            raise ValueError(
                "template_cell must be a WARegularPolygonCell, "
                f"got {template_cell!r}."
            )
        if (
            isinstance(spacing, bool)
            or not math.isfinite(spacing)
            or spacing < 0.0
        ):
            raise ValueError(
                f"spacing must be non-negative, got {spacing!r}."
            )
        x_coords, y_coords, rotations = compute_regular_lattice_positions(
            num_sides=template_cell.num_sides,
            bounding_box=bounding_box,
            cell_diameter=template_cell.circumscribed_diameter,
            spacing=spacing,
            anchor_point=anchor_point,
            expansion_center=expansion_center,
        )
        return [
            WACellPlacement(
                template_cell,
                float(x_coords[index]),
                float(y_coords[index]),
                float(rotations[index]),
            )
            for index in range(x_coords.size)
        ]


class WARectangularPanel(WAPanel):
    """Rectangular wall-art panel spanning ``[0, width] x [0, height]``.

    Attributes:
        width: Panel width along the X axis (must be positive).
        height: Panel height along the Y axis (must be positive).
    """

    def __init__(
        self,
        width: float,
        height: float,
        cell_placements: Sequence[WACellPlacement],
        depth: float | None = None,
        cut_edges: bool = True,
    ) -> None:
        """Initialize a rectangular panel with explicit cell placements."""
        self.width = _validate_positive_finite(width, "width")
        self.height = _validate_positive_finite(height, "height")
        super().__init__(
            cell_placements=cell_placements,
            depth=depth,
            cut_edges=cut_edges,
        )

    def get_boundary_vertices(self) -> np.ndarray:
        """Return CCW corner vertices of ``[0, width] x [0, height]``."""
        return np.array(
            [
                [0.0, 0.0],
                [self.width, 0.0],
                [self.width, self.height],
                [0.0, self.height],
            ],
            dtype=np.float64,
        )

    def get_panel_center(self) -> tuple[float, float]:
        """Return ``(width / 2.0, height / 2.0)``."""
        return (self.width / 2.0, self.height / 2.0)

    def build_footprint_plate(self, thickness: float) -> cadquery.Shape:
        """Build rectangular prism over ``[0, width] x [0, height]``."""
        valid_thickness = _validate_positive_finite(thickness, "thickness")
        return (
            cadquery.Workplane("XY")
            .box(self.width, self.height, valid_thickness)
            .translate(
                (self.width / 2.0, self.height / 2.0, valid_thickness / 2.0)
            )
            .vals()[0]
        )

    @classmethod
    def from_cell_lattice(
        cls,
        template_cell: WARegularPolygonCell,
        width: float,
        height: float,
        spacing: float = 0.0,
        cut_edges: bool = True,
        depth: float | None = None,
    ) -> Self:
        """Build a rectangular panel packed with a regular cell lattice."""
        valid_width = _validate_positive_finite(width, "width")
        valid_height = _validate_positive_finite(height, "height")
        if not isinstance(template_cell, WARegularPolygonCell):
            raise ValueError(
                "template_cell must be a WARegularPolygonCell, "
                f"got {template_cell!r}."
            )
        effective_depth = (
            depth if depth is not None else template_cell.total_height
        )
        placements = cls._generate_lattice_placements(
            template_cell=template_cell,
            bounding_box=(0.0, 0.0, valid_width, valid_height),
            spacing=spacing,
            anchor_point=(0.0, 0.0),
            expansion_center=(valid_width / 2.0, valid_height / 2.0),
        )
        return cls(
            width=valid_width,
            height=valid_height,
            cell_placements=placements,
            depth=effective_depth,
            cut_edges=cut_edges,
        )

    @classmethod
    def from_regular_lattice(
        cls,
        num_sides: int,
        width: float,
        height: float,
        depth: float,
        cell_diameter: float | None = None,
        cell_side_length: float | None = None,
        top_radius: float = 0.1,
        spacing: float = 0.0,
        cut_edges: bool = True,
        base_height: float = 0.0,
    ) -> Self:
        """Build a rectangular panel from regular lattice parameters."""
        valid_width = _validate_positive_finite(width, "width")
        valid_height = _validate_positive_finite(height, "height")
        template_cell = cls._build_regular_template_cell(
            num_sides=num_sides,
            depth=depth,
            cell_diameter=cell_diameter,
            cell_side_length=cell_side_length,
            top_radius=top_radius,
            base_height=base_height,
        )
        return cls.from_cell_lattice(
            template_cell=template_cell,
            width=valid_width,
            height=valid_height,
            spacing=spacing,
            cut_edges=cut_edges,
            depth=depth,
        )


class WAHexagonalPanel(WAPanel):
    """Regular hexagonal wall-art panel centered at ``(0.0, 0.0)``.

    Oriented with vertex 0 on the ``+X`` axis (flat horizontal top and bottom
    edges), sized by either ``diameter`` or ``side_length``.

    Attributes:
        diameter: Circumscribed-circle diameter, or ``None`` when sized by
            ``side_length``.
        side_length: Hexagon edge length, or ``None`` when sized by
            ``diameter``.
        circumscribed_diameter: Resolved circumscribed-circle diameter.
    """

    def __init__(
        self,
        cell_placements: Sequence[WACellPlacement],
        diameter: float | None = None,
        side_length: float | None = None,
        depth: float | None = None,
        cut_edges: bool = True,
    ) -> None:
        """Initialize a regular hexagonal panel with explicit placements."""
        self.circumscribed_diameter = resolve_regular_polygon_diameter(
            6,
            diameter=diameter,
            side_length=side_length,
        )
        self.diameter = diameter
        self.side_length = side_length
        super().__init__(
            cell_placements=cell_placements,
            depth=depth,
            cut_edges=cut_edges,
        )

    @property
    def circumradius(self) -> float:
        """Return half of ``circumscribed_diameter``."""
        return self.circumscribed_diameter / 2.0

    def get_boundary_vertices(self) -> np.ndarray:
        """Return counter-clockwise vertices of the regular hexagon boundary."""
        return compute_regular_polygon_vertices(
            6,
            self.circumscribed_diameter,
            center=(0.0, 0.0),
            rotation_degrees=0.0,
        )

    def get_panel_center(self) -> tuple[float, float]:
        """Return ``(0.0, 0.0)``."""
        return (0.0, 0.0)

    def build_footprint_plate(self, thickness: float) -> cadquery.Shape:
        """Build a regular hexagonal prism spanning ``[0, thickness]`` in Z."""
        valid_thickness = _validate_positive_finite(thickness, "thickness")
        return (
            cadquery.Workplane("XY")
            .polygon(6, self.circumscribed_diameter)
            .extrude(valid_thickness)
            .vals()[0]
        )

    @classmethod
    def from_cell_lattice(
        cls,
        template_cell: WARegularPolygonCell,
        diameter: float | None = None,
        side_length: float | None = None,
        spacing: float = 0.0,
        cut_edges: bool = True,
        depth: float | None = None,
    ) -> Self:
        """Build a hexagonal panel packed with a regular lattice of cells.

        Anchoring and expanding at ``(0.0, 0.0)`` places hex/square cells
        dead-center and meets six triangular cells symmetrically at the origin.
        """
        panel_diameter = resolve_regular_polygon_diameter(
            6,
            diameter=diameter,
            side_length=side_length,
        )
        if not isinstance(template_cell, WARegularPolygonCell):
            raise ValueError(
                "template_cell must be a WARegularPolygonCell, "
                f"got {template_cell!r}."
            )
        panel_bounds = compute_bounding_box_2d(
            compute_regular_polygon_vertices(6, panel_diameter)
        )
        effective_depth = (
            depth if depth is not None else template_cell.total_height
        )
        placements = cls._generate_lattice_placements(
            template_cell=template_cell,
            bounding_box=panel_bounds,
            spacing=spacing,
            anchor_point=(0.0, 0.0),
            expansion_center=(0.0, 0.0),
        )
        return cls(
            cell_placements=placements,
            diameter=diameter,
            side_length=side_length,
            depth=effective_depth,
            cut_edges=cut_edges,
        )

    @classmethod
    def from_regular_lattice(
        cls,
        num_sides: int,
        depth: float,
        diameter: float | None = None,
        side_length: float | None = None,
        cell_diameter: float | None = None,
        cell_side_length: float | None = None,
        top_radius: float = 0.1,
        spacing: float = 0.0,
        cut_edges: bool = True,
        base_height: float = 0.0,
    ) -> Self:
        """Build a hexagonal panel from regular lattice parameters."""
        resolve_regular_polygon_diameter(
            6,
            diameter=diameter,
            side_length=side_length,
        )
        template_cell = cls._build_regular_template_cell(
            num_sides=num_sides,
            depth=depth,
            cell_diameter=cell_diameter,
            cell_side_length=cell_side_length,
            top_radius=top_radius,
            base_height=base_height,
        )
        return cls.from_cell_lattice(
            template_cell=template_cell,
            diameter=diameter,
            side_length=side_length,
            spacing=spacing,
            cut_edges=cut_edges,
            depth=depth,
        )


def _select_triangular_panel_lattice_anchor(
    cell_num_sides: int,
    panel_circumradius: float,
) -> tuple[float, float]:
    """Choose lattice anchor aligning triangular cells with the panel apex.

    When packing triangular cells inside an equilateral triangular panel whose
    top apex sits at ``(0.0, panel_circumradius)``, anchoring the lattice at
    ``(0.0, panel_circumradius)`` aligns a lattice vertex with the apex so a
    panel of side ``m * s`` subdivides into ``m**2`` exact whole triangles.
    """
    if cell_num_sides == 3:
        return (0.0, panel_circumradius)
    return (0.0, 0.0)


class WATriangularPanel(WAPanel):
    """Equilateral triangular wall-art panel centered at ``(0.0, 0.0)``.

    Oriented with its top apex pointing in ``+Y`` (``rotation_degrees=90.0``)
    and a horizontal bottom edge at ``y = -circumradius / 2.0``.

    Attributes:
        diameter: Circumscribed-circle diameter, or ``None`` when sized by
            ``side_length``.
        side_length: Triangle edge length, or ``None`` when sized by
            ``diameter``.
        circumscribed_diameter: Resolved circumscribed-circle diameter.
    """

    def __init__(
        self,
        cell_placements: Sequence[WACellPlacement],
        diameter: float | None = None,
        side_length: float | None = None,
        depth: float | None = None,
        cut_edges: bool = True,
    ) -> None:
        """Initialize an equilateral triangular panel with placements."""
        self.circumscribed_diameter = resolve_regular_polygon_diameter(
            3,
            diameter=diameter,
            side_length=side_length,
        )
        self.diameter = diameter
        self.side_length = side_length
        super().__init__(
            cell_placements=cell_placements,
            depth=depth,
            cut_edges=cut_edges,
        )

    @property
    def circumradius(self) -> float:
        """Return half of ``circumscribed_diameter``."""
        return self.circumscribed_diameter / 2.0

    def get_boundary_vertices(self) -> np.ndarray:
        """Return counter-clockwise vertices of the equilateral triangle."""
        return compute_regular_polygon_vertices(
            3,
            self.circumscribed_diameter,
            center=(0.0, 0.0),
            rotation_degrees=90.0,
        )

    def get_panel_center(self) -> tuple[float, float]:
        """Return ``(0.0, 0.0)``."""
        return (0.0, 0.0)

    def build_footprint_plate(self, thickness: float) -> cadquery.Shape:
        """Build an equilateral triangular prism spanning ``[0, thickness]``."""
        valid_thickness = _validate_positive_finite(thickness, "thickness")
        return (
            cadquery.Workplane("XY")
            .polyline(self.get_boundary_vertices().tolist())
            .close()
            .extrude(valid_thickness)
            .vals()[0]
        )

    @classmethod
    def from_cell_lattice(
        cls,
        template_cell: WARegularPolygonCell,
        diameter: float | None = None,
        side_length: float | None = None,
        spacing: float = 0.0,
        cut_edges: bool = True,
        depth: float | None = None,
    ) -> Self:
        """Build a triangular panel packed with a regular lattice of cells."""
        panel_diameter = resolve_regular_polygon_diameter(
            3,
            diameter=diameter,
            side_length=side_length,
        )
        if not isinstance(template_cell, WARegularPolygonCell):
            raise ValueError(
                "template_cell must be a WARegularPolygonCell, "
                f"got {template_cell!r}."
            )
        panel_circumradius = panel_diameter / 2.0
        panel_bounds = compute_bounding_box_2d(
            compute_regular_polygon_vertices(
                3, panel_diameter, rotation_degrees=90.0
            )
        )
        anchor_point = _select_triangular_panel_lattice_anchor(
            template_cell.num_sides,
            panel_circumradius,
        )
        effective_depth = (
            depth if depth is not None else template_cell.total_height
        )
        placements = cls._generate_lattice_placements(
            template_cell=template_cell,
            bounding_box=panel_bounds,
            spacing=spacing,
            anchor_point=anchor_point,
            expansion_center=(0.0, 0.0),
        )
        return cls(
            cell_placements=placements,
            diameter=diameter,
            side_length=side_length,
            depth=effective_depth,
            cut_edges=cut_edges,
        )

    @classmethod
    def from_regular_lattice(
        cls,
        num_sides: int,
        depth: float,
        diameter: float | None = None,
        side_length: float | None = None,
        cell_diameter: float | None = None,
        cell_side_length: float | None = None,
        top_radius: float = 0.1,
        spacing: float = 0.0,
        cut_edges: bool = True,
        base_height: float = 0.0,
    ) -> Self:
        """Build a triangular panel from regular lattice parameters."""
        resolve_regular_polygon_diameter(
            3,
            diameter=diameter,
            side_length=side_length,
        )
        template_cell = cls._build_regular_template_cell(
            num_sides=num_sides,
            depth=depth,
            cell_diameter=cell_diameter,
            cell_side_length=cell_side_length,
            top_radius=top_radius,
            base_height=base_height,
        )
        return cls.from_cell_lattice(
            template_cell=template_cell,
            diameter=diameter,
            side_length=side_length,
            spacing=spacing,
            cut_edges=cut_edges,
            depth=depth,
        )


if __name__ == "__main__":
    from ocp_viewer import show

    demo_panel = WARectangularPanel.from_regular_lattice(
        num_sides=4,
        width=50.0,
        height=50.0,
        depth=5.0,
        cell_diameter=10.0,
        top_radius=0.5,
        spacing=1.0,
    )
    show(demo_panel.get_panel())
