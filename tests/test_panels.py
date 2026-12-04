"""Integration tests for WARectangularPanel.

These tests build real CAD panels through get_panel() and assert on the
resulting solids, exercising the full pipeline: lattice centers -> cell
placement -> boundary trim (cut_edges) -> compound. Panels are kept small
to keep the build cost of each test in the sub-second range.
"""

import math

import cadquery
import pytest

from cells import WARegularPolygonCell
from panels import WARectangularPanel

W = 20.0
H = 15.0
DEPTH = 5.0
CELL = 10.0
TOP = 0.4

# Panel volumes recorded from the original implementation at
# spacing=0 / cut_edges=True (40 x 30 panel, cell diameter 10,
# top radius 0.4, depth 5).
ORIGINAL_VOLUMES = {3: 2307.432, 4: 2223.825, 6: 2224.946}


def panel_solid(n_sides=6, width=W, height=H, **kwargs):
    """Build a panel and return its compound solid."""
    return WARectangularPanel(n_sides, width, height, DEPTH, CELL,
                              top_radius=TOP, **kwargs).get_panel().vals()[0]


class TestGetPanelBasics:
    def test_workplane_holding_one_compound(self):
        wp = WARectangularPanel(6, W, H, DEPTH, CELL).get_panel()
        assert len(wp.vals()) == 1
        s = wp.vals()[0]
        assert type(s).__name__ == "Compound"

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    @pytest.mark.parametrize("cut_edges", [True, False])
    def test_spacing_zero_panel_is_valid(self, n_sides, cut_edges):
        s = panel_solid(n_sides, cut_edges=cut_edges)
        assert s.isValid()
        assert s.Volume() > 0

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    def test_spacing_zero_cut_edges_true_spans_full_rectangle(self, n_sides):
        # With no gap the pattern reaches every edge, so the trimmed panel
        # spans the whole rectangle.
        s = panel_solid(n_sides)
        b = s.BoundingBox()
        assert b.xmin == pytest.approx(0.0, abs=1e-3)
        assert b.xmax == pytest.approx(W, abs=1e-3)
        assert b.ymin == pytest.approx(0.0, abs=1e-3)
        assert b.ymax == pytest.approx(H, abs=1e-3)

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    def test_spacing_zero_cut_edges_false_stays_inside(self, n_sides):
        # Whole cells only: the compound must not cross the boundary.
        s = panel_solid(n_sides, cut_edges=False)
        b = s.BoundingBox()
        assert b.xmin >= -1e-3
        assert b.xmax <= W + 1e-3
        assert b.ymin >= -1e-3
        assert b.ymax <= H + 1e-3

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    def test_spacing_zero_reproduces_original_panel(self, n_sides):
        # The new pipeline must be a drop-in replacement: at spacing=0 the
        # panel matches the original implementation to the millilitre.
        s = panel_solid(n_sides, width=40.0, height=30.0)
        assert s.Volume() == pytest.approx(ORIGINAL_VOLUMES[n_sides], abs=0.5)


class TestSpacingEffect:
    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    @pytest.mark.parametrize("spacing", [1.0, 3.0])
    @pytest.mark.parametrize("cut_edges", [True, False])
    def test_spaced_panel_is_valid(self, n_sides, spacing, cut_edges):
        s = panel_solid(n_sides, spacing=spacing, cut_edges=cut_edges)
        assert s.isValid()

    @pytest.mark.parametrize("spacing", [0.5, 1.0])
    def test_cells_keep_nominal_size(self, spacing):
        # A panel holding a single whole interior cell must contain that
        # cell exactly as built, even when the lattice is widened around
        # it: one solid whose volume equals the nominal cell volume
        # (the spacing opens a gap, it does not shrink the cells).
        cell = WARegularPolygonCell(4, DEPTH, diameter=5.0,
                                    top_radius=0.2).get_cell()
        panel = WARectangularPanel(4, 5.0, 5.0, DEPTH, 5.0, top_radius=0.2,
                                   spacing=spacing, cut_edges=False)
        s = panel.get_panel().vals()[0]
        assert len(s.Solids()) == 1
        assert s.Volume() == pytest.approx(
            cell.vals()[0].Volume(), rel=1e-9)

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    def test_panel_volume_decreases_with_spacing(self, n_sides):
        # Widening the lattice removes cells from the fixed panel.
        v0 = panel_solid(n_sides, spacing=0.0).Volume()
        v1 = panel_solid(n_sides, spacing=1.0).Volume()
        v3 = panel_solid(n_sides, spacing=3.0).Volume()
        assert v0 > v1 > v3


class TestCutEdges:
    def test_cut_edges_false_keeps_less_material_than_cut_edges_true(self):
        # Dropping edge cells removes the material that trimming would
        # keep, so the uncut panel is strictly smaller.
        cut = panel_solid(4).Volume()
        uncut = panel_solid(4, cut_edges=False).Volume()
        assert 0 < uncut < cut

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    def test_cut_edges_false_with_spacing_stays_inside(self, n_sides):
        # Whole cells only: at a non-trivial gap the surviving cells must
        # sit strictly inside the boundary.
        s = panel_solid(n_sides, width=30.0, height=20.0, spacing=2.0,
                        cut_edges=False)
        b = s.BoundingBox()
        assert len(s.Solids()) > 0
        assert b.xmin >= -1e-3
        assert b.xmax <= 30.0 + 1e-3
        assert b.ymin >= -1e-3
        assert b.ymax <= 20.0 + 1e-3

    def test_cut_edges_true_trims_cells_to_boundary(self):
        # A cell larger than the panel straddles every edge; trimming must
        # cut it back to exactly the panel footprint.
        s = WARectangularPanel(6, 10.0, 10.0, DEPTH, 12.0,
                               top_radius=0.5).get_panel().vals()[0]
        b = s.BoundingBox()
        assert b.xmin == pytest.approx(0.0, abs=1e-3)
        assert b.xmax == pytest.approx(10.0, abs=1e-3)
        assert b.ymin == pytest.approx(0.0, abs=1e-3)
        assert b.ymax == pytest.approx(10.0, abs=1e-3)
        assert s.isValid()

    def test_cut_edges_false_empty_when_no_cell_fits(self):
        # A cell far larger than the panel fits nowhere: the compound has
        # no solids and zero volume, but is still a valid result.
        s = WARectangularPanel(6, 10.0, 10.0, DEPTH, 100.0,
                               top_radius=0.5, cut_edges=False
                               ).get_panel().vals()[0]
        assert len(s.Solids()) == 0
        assert s.Volume() == pytest.approx(0.0, abs=1e-9)


class TestValidation:
    @pytest.mark.parametrize("n_sides", [0, 1, 2, 5, 8])
    def test_unsupported_n_sides_rejected(self, n_sides):
        # The panel defers n_sides validation to the cell, so the error
        # surfaces when the panel is built.
        with pytest.raises(ValueError, match="n_sides"):
            WARectangularPanel(n_sides, W, H, DEPTH, CELL).get_panel()

    @pytest.mark.parametrize(
        "width, height, depth, cell_diameter, top_radius",
        [
            (0, H, DEPTH, CELL, TOP),
            (-1, H, DEPTH, CELL, TOP),
            (W, 0, DEPTH, CELL, TOP),
            (W, H, 0, CELL, TOP),
            (W, H, DEPTH, 0, TOP),
            (W, H, DEPTH, -1, TOP),
            (W, H, DEPTH, CELL, 0),
            (W, H, DEPTH, CELL, -0.1),
        ],
    )
    def test_non_positive_dimensions_rejected(self, width, height, depth,
                                              cell_diameter, top_radius):
        with pytest.raises(ValueError, match="positive"):
            WARectangularPanel(6, width, height, depth, cell_diameter,
                               top_radius=top_radius)

    @pytest.mark.parametrize("spacing", [-0.1, -5.0])
    def test_negative_spacing_rejected(self, spacing):
        with pytest.raises(ValueError, match="spacing"):
            WARectangularPanel(6, W, H, DEPTH, CELL, spacing=spacing)

    @pytest.mark.parametrize("base_height", [-0.1, -5.0])
    def test_negative_base_height_rejected(self, base_height):
        with pytest.raises(ValueError, match="base_height"):
            WARectangularPanel(6, W, H, DEPTH, CELL, base_height=base_height)


class TestBaseHeight:
    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    def test_panel_with_base_height_is_valid(self, n_sides):
        s = WARectangularPanel(n_sides, W, H, DEPTH, CELL,
                               top_radius=TOP, base_height=1.0
                               ).get_panel().vals()[0]
        assert s.isValid()
        assert s.Volume() > 0

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    def test_base_height_cell_spans_full_depth(self, n_sides):
        # The slab plus the loft must fill the panel depth exactly: the
        # trimmed panel still spans [0, depth] in z.
        s = WARectangularPanel(n_sides, W, H, DEPTH, CELL,
                               top_radius=TOP, base_height=1.0
                               ).get_panel().vals()[0]
        b = s.BoundingBox()
        assert b.zmin == pytest.approx(0.0, abs=1e-3)
        assert b.zmax == pytest.approx(DEPTH, abs=1e-3)

    def test_base_height_slab_volume(self):
        # For a panel holding a single whole cell, the part of the cell
        # below the loft is exactly the base slab: intersecting the
        # panel with the strip [0, base_height] recovers
        # base_area * base_height.
        slab_height = 1.5
        panel = WARectangularPanel(
            4, 5.0, 5.0, DEPTH, 5.0, top_radius=0.2, cut_edges=False,
            base_height=slab_height).get_panel().vals()[0]
        strip = (cadquery.Workplane("XY")
                 .box(5.0, 5.0, slab_height).translate(
                     (2.5, 2.5, slab_height / 2)).vals()[0])
        base_area = 0.5 * 4 * (5.0 / 2.0) ** 2 * \
            math.sin(2.0 * math.pi / 4)
        assert panel.intersect(strip).Volume() == pytest.approx(
            base_area * slab_height, rel=1e-6)

    @pytest.mark.parametrize("base_height", [5.0, 6.0])
    def test_base_height_not_smaller_than_depth_rejected(self,
                                                         base_height):
        # A slab as tall as the panel leaves no room for the loft.
        with pytest.raises(ValueError, match="base_height"):
            WARectangularPanel(6, W, H, DEPTH, CELL,
                               base_height=base_height)


class TestAttributes:
    def test_defaults(self):
        p = WARectangularPanel(6, W, H, DEPTH, CELL)
        assert p.spacing == 0.0
        assert p.cut_edges is True
        assert p.base_height == 0.0

    def test_stores_parameters(self):
        p = WARectangularPanel(3, 30.0, 20.0, 4.0, 8.0, top_radius=0.3,
                               spacing=1.5, cut_edges=False,
                               base_height=1.0)
        assert p.n_sides == 3
        assert p.width == 30.0
        assert p.height == 20.0
        assert p.depth == 4.0
        assert p.cell_diameter == 8.0
        assert p.top_radius == 0.3
        assert p.spacing == 1.5
        assert p.cut_edges is False
        assert p.base_height == 1.0
