"""Integration tests for WARectangularBaseConnector.

These tests build real CAD connectors through get_connector() and assert
on the resulting solids: plate footprint, socket count, and the snug fit
of every whole cell's base slab in its socket. The socket cross-section
is the cell base offset uniformly by the tolerance, so the wall sits
exactly ``tolerance`` from the cell base everywhere, corners included.
Panels are kept small to keep the build cost of each test in the
sub-second range.
"""

import math

import pytest
import cadquery
from cadquery import Vector

from panels import WARectangularPanel
from panel_connector import WARectangularBaseConnector

W = 30.0
H = 20.0
DEPTH = 5.0
CELL = 10.0
TOP = 0.4
BASE = 2.0
TOL = 0.2


def make_panel(n_sides=6, width=W, height=H, cell_diameter=CELL,
               **panel_kwargs):
    """Return a small packed panel for connector tests."""
    panel_kwargs.setdefault("base_height", BASE)
    return WARectangularPanel(n_sides, width, height, DEPTH,
                              cell_diameter, top_radius=TOP,
                              **panel_kwargs)


def make_connector(n_sides=6, tolerance=TOL, **panel_kwargs):
    """Return a WARectangularBaseConnector for a small panel."""
    return WARectangularBaseConnector(make_panel(n_sides, **panel_kwargs),
                                      tolerance=tolerance)


def connector(n_sides=6, tolerance=TOL, **panel_kwargs):
    """Build a connector for a panel and return its underlying shape."""
    return make_connector(n_sides, tolerance, **panel_kwargs
                          ).get_connector().vals()[0]


def cell_slab(n_sides, p, i, height, diameter=CELL):
    """Return the base slab solid of the i-th whole cell of the panel."""
    x, y, rotation = p.get_connector_positions()
    slab = cadquery.Workplane("XY").polygon(n_sides, diameter).extrude(
        height).vals()[0]
    if rotation[i]:
        slab = slab.rotate((0, 0, 0), (0, 0, 1), float(rotation[i]))
    return slab.translate(
        Vector(float(x[i]), float(y[i]), 0.0))


def bottom_face(slab):
    """Return the z = 0 face of a base slab solid."""
    for face in slab.Faces():
        if face.BoundingBox().zmax <= 1e-9:
            return face
    raise AssertionError("no face at z = 0")


class TestGetConnectorBasics:
    def test_workplane_holding_one_shape(self):
        wp = WARectangularBaseConnector(make_panel(6)).get_connector()
        assert len(wp.vals()) == 1
        s = wp.vals()[0]
        # A socket that reaches both plate edges in one direction can
        # disconnect a corner fragment, so more than one solid is
        # possible, but the result must stay a single valid shape.
        assert s.isValid()
        assert len(s.Solids()) > 0

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    @pytest.mark.parametrize("spacing", [0.0, 1.0])
    def test_connector_is_valid_with_sockets(self, n_sides, spacing):
        s = connector(n_sides, spacing=spacing)
        assert s.isValid()

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    def test_connector_spans_the_panel_footprint(self, n_sides):
        b = connector(n_sides).BoundingBox()
        assert b.xmin == pytest.approx(0.0, abs=1e-3)
        assert b.xmax == pytest.approx(W, abs=1e-3)
        assert b.ymin == pytest.approx(0.0, abs=1e-3)
        assert b.ymax == pytest.approx(H, abs=1e-3)
        assert b.zmin == pytest.approx(0.0, abs=1e-3)
        assert b.zmax == pytest.approx(BASE, abs=1e-3)

    def test_connector_height_is_the_cell_base_height(self):
        # The connector plate is exactly as thick as the cell's base
        # slab, not the panel depth.
        p = make_panel(6, base_height=3.0)
        s = WARectangularBaseConnector(p).get_connector().vals()[0]
        b = s.BoundingBox()
        assert b.zmin == pytest.approx(0.0, abs=1e-3)
        assert b.zmax == pytest.approx(3.0, abs=1e-3)

    def test_connector_volume_is_less_than_the_plate(self):
        plate = W * H * BASE
        assert 0.0 < connector(6).Volume() < plate

    def test_connector_without_whole_cells_is_the_full_plate(self):
        # A cell far larger than the panel fits nowhere, so no socket is
        # cut and the connector is the untouched plate.
        p = make_panel(6, width=10.0, height=10.0, cell_diameter=100.0,
                       base_height=3.0)
        s = WARectangularBaseConnector(p).get_connector().vals()[0]
        assert s.isValid()
        assert s.Volume() == pytest.approx(10.0 * 10.0 * 3.0, abs=1e-3)


class TestSocketCount:
    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    @pytest.mark.parametrize("spacing", [0.0, 1.0])
    def test_one_socket_per_whole_cell(self, n_sides, spacing):
        # The connector must hold exactly the cells the panel keeps when
        # edge cells are dropped instead of trimmed.
        p = make_panel(n_sides, spacing=spacing)
        x, y, rotation = p.get_connector_positions()
        whole = WARectangularPanel(n_sides, W, H, DEPTH, CELL,
                                   top_radius=TOP, spacing=spacing,
                                   cut_edges=False,
                                   base_height=BASE).get_panel().vals()[0]
        assert x.size == len(whole.Solids())
        assert x.size > 0


class TestSnugFit:
    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    @pytest.mark.parametrize("spacing", [0.0, 1.0])
    def test_no_cell_base_overlaps_the_connector(self, n_sides, spacing):
        # No cell base may touch the connector material.
        p = make_panel(n_sides, spacing=spacing)
        conn = connector(n_sides, spacing=spacing)
        x, y, rotation = p.get_connector_positions()
        for i in range(x.size):
            overlap = cell_slab(n_sides, p, i, BASE).intersect(conn).Volume()
            assert overlap == pytest.approx(0.0, abs=1e-6)

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    @pytest.mark.parametrize("spacing", [0.0, 1.0])
    def test_gap_is_at_least_the_tolerance(self, n_sides, spacing):
        # The wall can only move outward from the cell when socket
        # footprints merge, so the clearance never drops below the
        # requested tolerance.
        p = make_panel(n_sides, spacing=spacing)
        conn = connector(n_sides, spacing=spacing)
        x, y, rotation = p.get_connector_positions()
        for i in range(x.size):
            gap = bottom_face(cell_slab(n_sides, p, i, BASE)).distance(conn)
            assert gap >= TOL - 1e-9

    def test_isolated_socket_gap_is_exactly_the_tolerance(self):
        # A socket far from every other socket keeps its uniform
        # clearance: the wall sits exactly at the tolerance in every
        # direction, corners included.
        p = make_panel(4, spacing=4.0)
        conn = connector(4, spacing=4.0)
        x, y, rotation = p.get_connector_positions()
        assert x.size > 0
        for i in range(x.size):
            gap = bottom_face(cell_slab(4, p, i, BASE)).distance(conn)
            assert gap == pytest.approx(TOL, abs=1e-9)

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    def test_isolated_socket_area_is_the_minkowski_offset(self, n_sides):
        # One socket alone, fully inside the plate, must remove exactly
        # the uniform-offset area of the base: base area + perimeter *
        # tolerance + pi * tolerance**2.
        size = {3: (15.0, 18.0), 4: (18.0, 18.0), 6: (15.0, 20.0)}[n_sides]
        p = make_panel(n_sides, width=size[0], height=size[1], spacing=1.0)
        conn = connector(n_sides, spacing=1.0,
                         width=size[0], height=size[1])
        x, y, rotation = p.get_connector_positions()
        assert x.size == 1
        base = cell_slab(n_sides, p, 0, BASE)
        face = bottom_face(base)
        area = face.Area()
        perimeter = sum(e.Length() for e in face.Edges())
        offset_area = area + perimeter * TOL + math.pi * TOL ** 2
        plate = size[0] * size[1] * BASE
        assert conn.Volume() == pytest.approx(plate - offset_area * BASE,
                                              rel=1e-9)

    def test_spacing_moves_the_sockets_not_the_clearance(self):
        # Widening the lattice moves the sockets but keeps the clearance
        # uniform: every gap stays exactly the tolerance while the
        # sockets are disjoint.
        for spacing in (4.0, 6.0):
            p = make_panel(6, spacing=spacing)
            conn = connector(6, spacing=spacing)
            x, y, rotation = p.get_connector_positions()
            for i in range(x.size):
                gap = bottom_face(cell_slab(6, p, i, BASE)).distance(conn)
                assert gap == pytest.approx(TOL, abs=1e-9)


class TestTolerance:
    @pytest.mark.parametrize("tolerance", [0.05, 0.2, 0.5])
    def test_gap_matches_the_requested_tolerance(self, tolerance):
        # With disjoint sockets the wall sits exactly at the requested
        # clearance.
        p = make_panel(4, spacing=4.0)
        conn = make_connector(4, tolerance=tolerance,
                              spacing=4.0).get_connector().vals()[0]
        x, y, rotation = p.get_connector_positions()
        for i in range(x.size):
            gap = bottom_face(
                cell_slab(4, p, i, BASE)).distance(conn)
            assert gap == pytest.approx(tolerance, abs=1e-9)

    def test_larger_tolerance_removes_more_material(self):
        p = make_panel(4, spacing=4.0)
        volumes = [
            make_connector(4, tolerance=t, spacing=4.0
                           ).get_connector().vals()[0].Volume()
            for t in (0.05, 0.2, 0.5)
        ]
        assert volumes[0] > volumes[1] > volumes[2]


class TestValidation:
    def test_non_panel_rejected(self):
        with pytest.raises(ValueError, match="WARectangularPanel"):
            WARectangularBaseConnector("not a panel")

    def test_zero_base_height_rejected(self):
        # A cell without a base slab has no base for the connector to
        # hold; the panel's base height defines the connector height.
        p = make_panel(6, base_height=0.0)
        with pytest.raises(ValueError, match="base_height"):
            WARectangularBaseConnector(p)

    @pytest.mark.parametrize("tolerance", [0.0, -0.5])
    def test_non_positive_tolerance_rejected(self, tolerance):
        with pytest.raises(ValueError, match="tolerance"):
            WARectangularBaseConnector(make_panel(6), tolerance=tolerance)


class TestAttributes:
    def test_defaults(self):
        c = WARectangularBaseConnector(make_panel(6))
        assert c.tolerance == 0.2

    def test_stores_parameters(self):
        p = make_panel(4)
        c = WARectangularBaseConnector(p, tolerance=0.5)
        assert c.panel is p
        assert c.tolerance == 0.5
