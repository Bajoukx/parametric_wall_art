"""Integration tests for WARectangularBaseConnector.

These tests build real CAD connectors through get_connector() and assert
on the resulting solids: plate footprint, socket count, and the snug fit
of every whole cell's base slab in its socket. The socket cross-section
is the cell base offset uniformly by the tolerance, and each socket
floor carries a lip of the requested height and width that the cell
base rests on. Panels are kept small to keep the build cost of each
test in the sub-second range.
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
LIP_H = 0.5
LIP_W = 0.5


def make_panel(n_sides=6, width=W, height=H, cell_diameter=CELL,
               **panel_kwargs):
    """Return a small packed panel for connector tests."""
    panel_kwargs.setdefault("base_height", BASE)
    return WARectangularPanel(n_sides, width, height, DEPTH,
                              cell_diameter, top_radius=TOP,
                              **panel_kwargs)


def make_connector(n_sides=6, tolerance=TOL, lip_height=LIP_H,
                   lip_width=LIP_W, **panel_kwargs):
    """Return a WARectangularBaseConnector for a small panel."""
    return WARectangularBaseConnector(
        make_panel(n_sides, **panel_kwargs),
        tolerance=tolerance, lip_height=lip_height,
        lip_width=lip_width)


def connector(n_sides=6, tolerance=TOL, lip_height=LIP_H, lip_width=LIP_W,
              **panel_kwargs):
    """Build a connector for a panel and return its underlying shape."""
    return make_connector(n_sides, tolerance, lip_height, lip_width,
                          **panel_kwargs).get_connector().vals()[0]


def cell_slab(n_sides, p, c, i, height):
    """Return the base slab of the i-th cell, seated on its lip.

    The slab has the cell's base polygon and a height of ``height``,
    sitting at z = lip_height of the connector ``c`` (the lip floor),
    so it extends above the connector top face.
    """
    x, y, rotation = p.get_connector_positions()
    slab = cadquery.Workplane("XY").workplane(
        offset=c.lip_height).polygon(n_sides, p.cell_diameter).extrude(
        height).vals()[0]
    if rotation[i]:
        slab = slab.rotate((0, 0, 0), (0, 0, 1), float(rotation[i]))
    return slab.translate(
        Vector(float(x[i]), float(y[i]), 0.0))


def wall_slice(n_sides, p, c, i, thickness=0.2):
    """Return a slice of the i-th cell's wall near the top of the plate.

    The slice is the cell base polygon from
    ``z_start = base_height - thickness - 0.1`` to ``z_start + thickness``,
    strictly below ``base_height`` and far enough above ``lip_height``
    that the closest connector material is the socket wall, not the lip.
    """
    z_start = p.base_height - thickness - 0.1
    assert z_start - c.lip_height > c.tolerance
    x, y, rotation = p.get_connector_positions()
    slab = cadquery.Workplane("XY").workplane(
        offset=z_start).polygon(n_sides, p.cell_diameter
                                ).extrude(thickness).vals()[0]
    if rotation[i]:
        slab = slab.rotate((0, 0, 0), (0, 0, 1), float(rotation[i]))
    return slab.translate(
        Vector(float(x[i]), float(y[i]), 0.0))


def socket_area(n_sides, cell_diameter, clearance):
    """Area of the cell base offset outward by ``clearance`` (arc joins)."""
    r = cell_diameter / 2.0
    area = 0.5 * n_sides * r ** 2 * math.sin(2.0 * math.pi / n_sides)
    perimeter = n_sides * 2.0 * r * math.sin(math.pi / n_sides)
    return area + perimeter * clearance + math.pi * clearance ** 2


def central_hole_area(n_sides, cell_diameter, lip_width, tolerance):
    """Area of the central hole under the lip floor.

    The hole is the cell base offset inward by lip_width - tolerance,
    i.e. the polygon eroded by that amount.
    """
    d = lip_width - tolerance
    r = cell_diameter / 2.0
    area = 0.5 * n_sides * r ** 2 * math.sin(2.0 * math.pi / n_sides)
    perimeter = n_sides * 2.0 * r * math.sin(math.pi / n_sides)
    return area - perimeter * d + n_sides * math.tan(
        math.pi / n_sides) * d ** 2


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
    def test_cell_sits_on_the_lip(self, n_sides, spacing):
        # A cell with its base on the lip floor must not overlap the
        # connector material at all.
        p = make_panel(n_sides, spacing=spacing)
        c = make_connector(n_sides, spacing=spacing)
        conn = c.get_connector().vals()[0]
        x, y, rotation = p.get_connector_positions()
        for i in range(x.size):
            overlap = cell_slab(n_sides, p, c, i, BASE
                                ).intersect(conn).Volume()
            assert overlap == pytest.approx(0.0, abs=1e-6)

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    @pytest.mark.parametrize("spacing", [0.0, 1.0])
    def test_cell_lowers_into_the_lip(self, n_sides, spacing):
        # A cell lowered below the lip floor must start to overlap the
        # lip material: the lip is what carries the cell.
        p = make_panel(n_sides, spacing=spacing)
        c = make_connector(n_sides, spacing=spacing)
        conn = c.get_connector().vals()[0]
        x, y, rotation = p.get_connector_positions()
        assert x.size > 0
        for i in range(x.size):
            slab = cell_slab(n_sides, p, c, i, BASE)
            lowered = slab.translate(Vector(0.0, 0.0, -0.05))
            assert slab.intersect(conn).Volume() == pytest.approx(0.0,
                                                                 abs=1e-6)
            assert lowered.intersect(conn).Volume() > 0.0

    @pytest.mark.parametrize("spacing", [4.0, 6.0])
    def test_spacing_moves_the_sockets_not_the_clearance(self, spacing):
        # Larger lattice spacing moves the whole-cell sockets while
        # preserving zero overlap on the lip and exact tolerance clearance.
        p = make_panel(6, spacing=spacing)
        c = make_connector(6, spacing=spacing)
        conn = c.get_connector().vals()[0]
        x, y, rotation = p.get_connector_positions()
        assert x.size > 0
        for i in range(x.size):
            assert cell_slab(6, p, c, i, BASE
                             ).intersect(conn).Volume() == pytest.approx(
                0.0, abs=1e-6)
            assert wall_slice(6, p, c, i).distance(conn) == pytest.approx(
                TOL, abs=1e-9)

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    @pytest.mark.parametrize("spacing", [0.0, 1.0])
    def test_wall_clearance_is_at_least_the_tolerance(self, n_sides,
                                                      spacing):
        # The slice of the cell wall above the lip floor keeps at least
        # the tolerance clearance to the socket wall.
        p = make_panel(n_sides, spacing=spacing)
        c = make_connector(n_sides, spacing=spacing)
        conn = c.get_connector().vals()[0]
        x, y, rotation = p.get_connector_positions()
        for i in range(x.size):
            gap = wall_slice(n_sides, p, c, i).distance(conn)
            assert gap >= TOL - 1e-9

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    def test_wall_clearance_is_exactly_the_tolerance(self, n_sides):
        # With sockets that do not merge into one another, the wall
        # sits exactly at the requested clearance.
        size = {3: (15.0, 18.0), 4: (18.0, 18.0),
                6: (15.0, 20.0)}[n_sides]
        p = make_panel(n_sides, width=size[0], height=size[1], spacing=1.0)
        c = make_connector(n_sides, spacing=1.0, width=size[0],
                           height=size[1])
        conn = c.get_connector().vals()[0]
        x, y, rotation = p.get_connector_positions()
        assert x.size == 1
        gap = wall_slice(n_sides, p, c, 0).distance(conn)
        assert gap == pytest.approx(TOL, abs=1e-9)

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    def test_connector_volume_is_the_closed_form(self, n_sides):
        # One socket, fully inside the plate, removes the socket
        # cross-section (the cell base offset by the tolerance) above
        # the lip floor and the central hole (the base eroded by
        # lip_width - tolerance) below it.
        size = {3: (15.0, 18.0), 4: (18.0, 18.0),
                6: (15.0, 20.0)}[n_sides]
        p = make_panel(n_sides, width=size[0], height=size[1], spacing=1.0)
        c = make_connector(n_sides, spacing=1.0, width=size[0],
                           height=size[1])
        conn = c.get_connector().vals()[0]
        x, y, rotation = p.get_connector_positions()
        assert x.size == 1
        s_area = socket_area(n_sides, p.cell_diameter, TOL)
        hole_area = central_hole_area(n_sides, p.cell_diameter, LIP_W,
                                      TOL)
        expected = ((size[0] * size[1] - s_area) * (BASE - LIP_H)
                    + (size[0] * size[1] - hole_area) * LIP_H)
        assert conn.Volume() == pytest.approx(expected, rel=1e-9)


class TestLip:
    @pytest.mark.parametrize("lip_height", [0.3, 0.5, 0.8])
    def test_cell_seats_at_the_lip_height(self, lip_height):
        # The cell base sits on the lip floor at z = lip_height with zero
        # overlap, lowering it hits the lip, and the lip top faces sit at
        # z = lip_height.
        p = make_panel(4)
        c = make_connector(4, lip_height=lip_height)
        conn = c.get_connector().vals()[0]
        slab = cell_slab(4, p, c, 0, BASE)
        assert slab.BoundingBox().zmin == pytest.approx(lip_height, abs=1e-9)
        assert slab.BoundingBox().zmax == pytest.approx(lip_height + BASE,
                                                       abs=1e-9)
        assert slab.intersect(conn).Volume() == pytest.approx(0.0, abs=1e-6)
        lowered = slab.translate(Vector(0.0, 0.0, -0.05))
        assert lowered.intersect(conn).Volume() > 0.0
        tops = [f for f in conn.Faces()
                if abs(f.BoundingBox().zmin - lip_height) < 1e-6
                and abs(f.BoundingBox().zmax - lip_height) < 1e-6]
        assert len(tops) > 0

    def test_wider_lip_keeps_more_material(self):
        # A wider lip shrinks the central hole and keeps more floor
        # material per socket.
        volumes = [
            make_connector(4, lip_width=w, width=18.0, height=18.0,
                           spacing=1.0).get_connector().vals()[0]
            .Volume()
            for w in (0.25, 0.5, 1.0)
        ]
        assert volumes[0] < volumes[1] < volumes[2]

    def test_taller_lip_keeps_more_material(self):
        # A taller lip keeps more floor material per socket.
        volumes = [
            make_connector(4, lip_height=h, width=18.0, height=18.0,
                           spacing=1.0).get_connector().vals()[0]
            .Volume()
            for h in (0.3, 0.5, 0.8)
        ]
        assert volumes[0] < volumes[1] < volumes[2]

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    def test_lip_top_is_the_annulus_at_the_socket_wall(self, n_sides):
        # With one socket, the lip's top face at z = lip_height is a
        # single face whose area is exactly the annulus between the
        # socket wall (base offset by tolerance) and the central hole
        # (base eroded by lip_width - tolerance): the lip follows the
        # socket wall with the requested width.
        size = {3: (15.0, 18.0), 4: (18.0, 18.0),
                6: (15.0, 20.0)}[n_sides]
        p = make_panel(n_sides, width=size[0], height=size[1], spacing=1.0)
        c = make_connector(n_sides, spacing=1.0, width=size[0],
                           height=size[1])
        conn = c.get_connector().vals()[0]
        x, y, rotation = p.get_connector_positions()
        assert x.size == 1
        ring = socket_area(n_sides, p.cell_diameter, TOL) \
            - central_hole_area(n_sides, p.cell_diameter, LIP_W, TOL)
        tops = [f for f in conn.Faces()
                if abs(f.BoundingBox().zmin - c.lip_height) < 1e-6
                and abs(f.BoundingBox().zmax - c.lip_height) < 1e-6]
        assert len(tops) == 1
        assert tops[0].Area() == pytest.approx(ring, rel=1e-9)

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    def test_central_hole_is_open_through_the_plate(self, n_sides):
        # The lip must be a hollow ring rather than a solid floor: a
        # narrow vertical probe at each cell center passes clear through.
        p = make_panel(n_sides)
        conn = make_connector(n_sides).get_connector().vals()[0]
        x, y, rotation = p.get_connector_positions()
        assert x.size > 0
        for i in range(x.size):
            probe = cadquery.Workplane("XY").circle(0.5).extrude(
                BASE).translate(
                Vector(float(x[i]), float(y[i]), 0.0)).vals()[0]
            assert probe.intersect(conn).Volume() == pytest.approx(
                0.0, abs=1e-6)

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    @pytest.mark.parametrize("spacing", [0.0, 1.0])
    def test_connector_stays_single_solid_without_floating_fragments(
            self, n_sides, spacing):
        conn = connector(n_sides, spacing=spacing)
        assert conn.isValid()
        assert len(conn.Solids()) == 1


class TestTolerance:
    @pytest.mark.parametrize("tolerance", [0.05, 0.2, 0.5])
    def test_gap_matches_the_requested_tolerance(self, tolerance):
        # With disjoint sockets the wall sits exactly at the requested
        # clearance, at every socket.
        p = make_panel(4, width=18.0, height=18.0, spacing=1.0)
        c = make_connector(4, tolerance=tolerance, lip_width=tolerance
                           + 0.3, width=18.0, height=18.0, spacing=1.0)
        conn = c.get_connector().vals()[0]
        x, y, rotation = p.get_connector_positions()
        for i in range(x.size):
            gap = wall_slice(4, p, c, i).distance(conn)
            assert gap == pytest.approx(tolerance, abs=1e-9)

    def test_larger_tolerance_removes_more_material(self):
        volumes = [
            make_connector(4, tolerance=t, lip_width=t + 0.3,
                           width=18.0, height=18.0,
                           spacing=1.0).get_connector().vals()[0]
            .Volume()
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

    @pytest.mark.parametrize("lip_height", [0.0, -0.5, 2.0, 2.5])
    def test_invalid_lip_height_rejected(self, lip_height):
        # Zero or negative gives no lip; 2.0 and 2.5 are not smaller than
        # the panel's base height of 2.0.
        with pytest.raises(ValueError, match="lip_height"):
            WARectangularBaseConnector(make_panel(6), lip_height=lip_height)

    @pytest.mark.parametrize("lip_width", [0.0, -0.5])
    def test_non_positive_lip_width_rejected(self, lip_width):
        with pytest.raises(ValueError, match="lip_width"):
            WARectangularBaseConnector(make_panel(6), lip_width=lip_width)

    def test_lip_width_not_wider_than_tolerance_rejected(self):
        # A lip no wider than the tolerance would not extend past the
        # cell base and could not carry it.
        with pytest.raises(ValueError, match="lip_width"):
            WARectangularBaseConnector(make_panel(6), lip_width=0.2)

    @pytest.mark.parametrize("extra", [0.0, 0.5])
    def test_lip_width_degenerate_hole_rejected(self, extra):
        # A lip of tolerance + inradius (or wider) leaves no central hole.
        inradius = CELL / 2.0 * math.cos(math.pi / 6)
        with pytest.raises(ValueError, match="lip_width"):
            WARectangularBaseConnector(make_panel(6),
                                       lip_width=TOL + inradius + extra)

    @pytest.mark.parametrize("n_sides", [0, 1, 2, 5, 8])
    def test_unsupported_n_sides_rejected(self, n_sides):
        with pytest.raises(ValueError, match="n_sides"):
            WARectangularBaseConnector(make_panel(n_sides))


class TestAttributes:
    def test_defaults(self):
        c = WARectangularBaseConnector(make_panel(6))
        assert c.tolerance == 0.2
        assert c.lip_height == 0.5
        assert c.lip_width == 0.5

    def test_stores_parameters(self):
        p = make_panel(4)
        c = WARectangularBaseConnector(p, tolerance=0.5, lip_height=0.8,
                                       lip_width=0.8)
        assert c.panel is p
        assert c.tolerance == 0.5
        assert c.lip_height == 0.8
        assert c.lip_width == 0.8
