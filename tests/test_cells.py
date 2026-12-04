"""Unit tests for WARegularPolygonCell.

The cell is lofted from a regular polygon base (circumscribed diameter
``diameter`` or side length ``side_length`` on the z=0 plane, exactly one
of the two) to a circular cross-section of radius ``top_radius`` on the
z=height plane.
"""

import math

import pytest

from cells import WARegularPolygonCell

DIAMETER = 10.0
HEIGHT = 5.0
R = DIAMETER / 2.0


def solid_of(*cell_args, **cell_kwargs):
    """Build a cell and return its underlying CadQuery solid."""
    return WARegularPolygonCell(*cell_args, **cell_kwargs).get_cell().vals()[0]


def base_area(n_sides: int, radius: float) -> float:
    """Return the area of a regular n-gon with circumscribed radius."""
    return 0.5 * n_sides * radius**2 * math.sin(2 * math.pi / n_sides)


class TestGetCellGeometry:
    def test_solid_is_valid(self):
        s = solid_of(6, HEIGHT, diameter=DIAMETER)
        assert s.isValid()
        assert len(s.Faces()) > 0
        assert s.Volume() > 0

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    def test_volume_between_pyramid_and_prism(self, n_sides):
        # A loft whose top is a point is the pyramid; whose top is the base
        # itself is the prism. Any positive top radius sits strictly between.
        s = solid_of(n_sides, HEIGHT, diameter=DIAMETER, top_radius=0.1)
        area = base_area(n_sides, R)
        pyramid_vol = area * HEIGHT / 3.0
        prism_vol = area * HEIGHT
        assert pyramid_vol < s.Volume() < prism_vol

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    @pytest.mark.parametrize("top_radius", [0.01, 0.1, 0.5])
    def test_top_face_is_circle_of_given_radius(self, n_sides, top_radius):
        s = solid_of(n_sides, HEIGHT, diameter=DIAMETER,
                     top_radius=top_radius)
        top = [f for f in s.Faces() if f.Center().z > HEIGHT - 0.5]
        assert len(top) == 1
        assert top[0].Area() == pytest.approx(math.pi * top_radius**2, abs=1e-6)

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    def test_base_face_is_polygon_of_given_diameter(self, n_sides):
        s = solid_of(n_sides, HEIGHT, diameter=DIAMETER, top_radius=0.1)
        base = [f for f in s.Faces() if f.Center().z < 0.5]
        assert len(base) == 1
        assert base[0].Area() == pytest.approx(base_area(n_sides, R), abs=1e-6)

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    def test_sits_between_z0_and_zheight(self, n_sides):
        s = solid_of(n_sides, HEIGHT, diameter=DIAMETER, top_radius=0.1)
        zs = [v.Z for v in s.Vertices()]
        assert min(zs) == 0.0
        assert max(zs) == pytest.approx(HEIGHT, abs=1e-3)

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    def test_face_count_is_n_sides_plus_two(self, n_sides):
        # n side faces, plus the polygon base and the circular top.
        s = solid_of(n_sides, HEIGHT, diameter=DIAMETER, top_radius=0.1)
        assert len(s.Faces()) == n_sides + 2

    def test_volume_grows_with_top_radius(self):
        # A fatter circular top removes less material from the pyramid.
        small = solid_of(6, HEIGHT, diameter=DIAMETER,
                         top_radius=0.1).Volume()
        large = solid_of(6, HEIGHT, diameter=DIAMETER,
                         top_radius=0.5).Volume()
        assert large > small

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    def test_side_length_sizing_matches_diameter_sizing(self, n_sides):
        # Sizing by side length converts to diameter = s / sin(pi / n)
        # and must build the same solid as sizing by that diameter.
        side = 4.0
        s = solid_of(n_sides, HEIGHT, side_length=side, top_radius=0.1)
        d = solid_of(n_sides, HEIGHT,
                     diameter=side / math.sin(math.pi / n_sides),
                     top_radius=0.1)
        assert s.Volume() == pytest.approx(d.Volume(), rel=1e-9)

    @pytest.mark.parametrize("n_sides", [4, 6])
    def test_base_vertex_circumradius(self, n_sides):
        # Base vertices lie on the circumscribed circle of the base polygon.
        s = solid_of(n_sides, HEIGHT, diameter=DIAMETER, top_radius=0.1)
        base_verts = [v for v in s.Vertices() if v.Z < 1e-9]
        assert len(base_verts) == n_sides
        for v in base_verts:
            assert math.hypot(v.X, v.Y) == pytest.approx(R, abs=1e-6)

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    def test_base_height_zero_builds_plain_loft(self, n_sides):
        s = solid_of(n_sides, HEIGHT, diameter=DIAMETER,
                     base_height=0.0).Volume()
        s0 = solid_of(n_sides, HEIGHT, diameter=DIAMETER).Volume()
        assert s == pytest.approx(s0, rel=1e-12)

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    def test_base_height_adds_slab_volume(self, n_sides):
        # The base slab adds exactly base_height * base area; the loft
        # part is unchanged.
        b = 1.5
        with_base = solid_of(n_sides, HEIGHT, diameter=DIAMETER,
                             base_height=b)
        without = solid_of(n_sides, HEIGHT, diameter=DIAMETER)
        assert with_base.Volume() == pytest.approx(
            without.Volume() + base_area(n_sides, R) * b, rel=1e-6)

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    def test_base_height_sits_between_z0_and_total_height(self, n_sides):
        # With a base slab the solid spans the full base_height + height.
        b = 2.0
        s = solid_of(n_sides, HEIGHT, diameter=DIAMETER, base_height=b)
        assert s.isValid()
        assert s.BoundingBox().zmin == pytest.approx(0.0, abs=1e-6)
        assert s.BoundingBox().zmax == pytest.approx(b + HEIGHT, abs=1e-6)
        assert len(s.Solids()) == 1

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    def test_side_length_sizing_with_base(self, n_sides):
        b = 1.5
        s = solid_of(n_sides, HEIGHT, side_length=4.0, base_height=b)
        d = solid_of(n_sides, HEIGHT,
                     diameter=4.0 / math.sin(math.pi / n_sides),
                     base_height=b)
        assert s.Volume() == pytest.approx(d.Volume(), rel=1e-9)


class TestGetBase:
    def base_solid(self, n_sides, base_height, **cell_kwargs):
        """Build a cell's base slab and return its underlying solid."""
        return WARegularPolygonCell(
            n_sides, HEIGHT, base_height=base_height, **cell_kwargs
        ).get_base().vals()[0]

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    def test_slab_is_valid_prism(self, n_sides):
        s = self.base_solid(n_sides, 1.5, diameter=DIAMETER)
        assert s.isValid()
        assert len(s.Solids()) == 1
        assert len(s.Faces()) == n_sides + 2

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    def test_slab_volume_is_base_area_times_height(self, n_sides):
        b = 1.5
        s = self.base_solid(n_sides, b, diameter=DIAMETER)
        assert s.Volume() == pytest.approx(
            base_area(n_sides, R) * b, rel=1e-9)

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    def test_slab_sits_between_z0_and_base_height(self, n_sides):
        b = 1.5
        s = self.base_solid(n_sides, b, diameter=DIAMETER)
        assert s.BoundingBox().zmin == pytest.approx(0.0, abs=1e-9)
        assert s.BoundingBox().zmax == pytest.approx(b, abs=1e-9)

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    def test_slab_matches_base_slab_of_full_cell(self, n_sides):
        # The slab built by get_base is exactly the lower part of the
        # cell built by get_cell.
        b = 1.5
        slab = self.base_solid(n_sides, b, diameter=DIAMETER)
        cell = WARegularPolygonCell(n_sides, HEIGHT,
                                    diameter=DIAMETER,
                                    base_height=b).get_cell().vals()[0]
        # The full cell minus the slab is the loft: same volume as a
        # cell without the slab.
        assert (cell.Volume() - slab.Volume()) == pytest.approx(
            solid_of(n_sides, HEIGHT, diameter=DIAMETER).Volume(),
            rel=1e-9)

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    def test_side_length_sizing(self, n_sides):
        s = self.base_solid(n_sides, 1.5, side_length=4.0)
        d = self.base_solid(
            n_sides, 1.5,
            diameter=4.0 / math.sin(math.pi / n_sides))
        assert s.Volume() == pytest.approx(d.Volume(), rel=1e-9)

    def test_zero_base_height_rejected(self):
        cell = WARegularPolygonCell(6, HEIGHT, diameter=DIAMETER,
                                    base_height=0.0)
        with pytest.raises(ValueError, match="base_height"):
            cell.get_base()

    @pytest.mark.parametrize("n_sides", [0, 1, 2, 5, 7, 8])
    def test_unsupported_n_sides_rejected(self, n_sides):
        cell = WARegularPolygonCell(n_sides, HEIGHT, diameter=DIAMETER,
                                    base_height=1.0)
        with pytest.raises(ValueError, match="n_sides"):
            cell.get_base()


class TestGetCellValidation:
    @pytest.mark.parametrize("n_sides", [0, 1, 2, 5, 7, 8])
    def test_unsupported_n_sides_rejected(self, n_sides):
        cell = WARegularPolygonCell(n_sides, HEIGHT, diameter=DIAMETER)
        with pytest.raises(ValueError, match="n_sides"):
            cell.get_cell()

    @pytest.mark.parametrize(
        ("n_sides", "diameter", "height", "top_radius"),
        [
            (6, 0, HEIGHT, 0.1),
            (6, -1, HEIGHT, 0.1),
            (6, DIAMETER, 0, 0.1),
            (6, DIAMETER, -1, 0.1),
            (6, DIAMETER, HEIGHT, 0),
            (6, DIAMETER, HEIGHT, -0.1),
        ],
    )
    def test_non_positive_dimensions_rejected(
            self, n_sides, diameter, height, top_radius):
        cell = WARegularPolygonCell(
            n_sides, height, diameter=diameter, top_radius=top_radius)
        with pytest.raises(ValueError, match="positive"):
            cell.get_cell()

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    def test_no_size_rejected(self, n_sides):
        cell = WARegularPolygonCell(n_sides, HEIGHT)
        with pytest.raises(ValueError, match="diameter or side_length"):
            cell.get_cell()

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    def test_both_sizes_rejected(self, n_sides):
        cell = WARegularPolygonCell(n_sides, HEIGHT, diameter=DIAMETER,
                                    side_length=5.0)
        with pytest.raises(ValueError, match="mutually exclusive"):
            cell.get_cell()

    @pytest.mark.parametrize("side_length", [0, -1])
    def test_non_positive_side_length_rejected(self, side_length):
        cell = WARegularPolygonCell(6, HEIGHT, side_length=side_length)
        with pytest.raises(ValueError, match="positive"):
            cell.get_cell()

    @pytest.mark.parametrize("base_height", [-0.1, -5.0])
    def test_negative_base_height_rejected(self, base_height):
        cell = WARegularPolygonCell(6, HEIGHT, diameter=DIAMETER,
                                    base_height=base_height)
        with pytest.raises(ValueError, match="base_height"):
            cell.get_cell()


class TestAttributes:
    def test_constructor_stores_parameters(self):
        cell = WARegularPolygonCell(6, 5.0, diameter=10.0, top_radius=0.25)
        assert cell.n_sides == 6
        assert cell.diameter == 10.0
        assert cell.height == 5.0
        assert cell.top_radius == 0.25

    def test_default_top_radius(self):
        assert WARegularPolygonCell(6, 5.0, diameter=10.0).top_radius == 0.1

    def test_default_base_height(self):
        assert WARegularPolygonCell(6, 5.0, diameter=10.0).base_height == 0.0
