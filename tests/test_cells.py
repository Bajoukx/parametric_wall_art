"""Unit tests for WAPolygonCell.

The cell is lofted from a regular polygon base (circumscribed diameter
``diameter`` on the z=0 plane) to a circular cross-section of radius
``top_radius`` on the z=height plane.
"""

import math

import pytest

from cells import WAPolygonCell

DIAMETER = 10.0
HEIGHT = 5.0
R = DIAMETER / 2.0


def solid_of(*cell_args, **cell_kwargs):
    """Build a cell and return its underlying CadQuery solid."""
    return WAPolygonCell(*cell_args, **cell_kwargs).get_cell().vals()[0]


def base_area(n_sides: int, radius: float) -> float:
    """Return the area of a regular n-gon with circumscribed radius."""
    return 0.5 * n_sides * radius**2 * math.sin(2 * math.pi / n_sides)


class TestGetCellGeometry:
    def test_solid_is_valid(self):
        s = solid_of(6, DIAMETER, HEIGHT)
        assert s.isValid()
        assert len(s.Faces()) > 0
        assert s.Volume() > 0

    @pytest.mark.parametrize("n_sides", [3, 4, 5, 6, 8])
    def test_volume_between_pyramid_and_prism(self, n_sides):
        # A loft whose top is a point is the pyramid; whose top is the base
        # itself is the prism. Any positive top radius sits strictly between.
        s = solid_of(n_sides, DIAMETER, HEIGHT, top_radius=0.1)
        area = base_area(n_sides, R)
        pyramid_vol = area * HEIGHT / 3.0
        prism_vol = area * HEIGHT
        assert pyramid_vol < s.Volume() < prism_vol

    @pytest.mark.parametrize("n_sides", [3, 4, 6, 8])
    @pytest.mark.parametrize("top_radius", [0.01, 0.1, 0.5])
    def test_top_face_is_circle_of_given_radius(self, n_sides, top_radius):
        s = solid_of(n_sides, DIAMETER, HEIGHT, top_radius=top_radius)
        top = [f for f in s.Faces() if f.Center().z > HEIGHT - 0.5]
        assert len(top) == 1
        assert top[0].Area() == pytest.approx(math.pi * top_radius**2, abs=1e-6)

    @pytest.mark.parametrize("n_sides", [3, 4, 6, 8])
    def test_base_face_is_polygon_of_given_diameter(self, n_sides):
        s = solid_of(n_sides, DIAMETER, HEIGHT, top_radius=0.1)
        base = [f for f in s.Faces() if f.Center().z < 0.5]
        assert len(base) == 1
        assert base[0].Area() == pytest.approx(base_area(n_sides, R), abs=1e-6)

    @pytest.mark.parametrize("n_sides", [3, 4, 6, 8])
    def test_sits_between_z0_and_zheight(self, n_sides):
        s = solid_of(n_sides, DIAMETER, HEIGHT, top_radius=0.1)
        zs = [v.Z for v in s.Vertices()]
        assert min(zs) == 0.0
        assert max(zs) == pytest.approx(HEIGHT, abs=1e-3)

    @pytest.mark.parametrize("n_sides", [3, 4, 5, 6, 8])
    def test_face_count_is_n_sides_plus_two(self, n_sides):
        # n side faces, plus the polygon base and the circular top.
        s = solid_of(n_sides, DIAMETER, HEIGHT, top_radius=0.1)
        assert len(s.Faces()) == n_sides + 2

    def test_volume_grows_with_top_radius(self):
        # A fatter circular top removes less material from the pyramid.
        small = solid_of(6, DIAMETER, HEIGHT, top_radius=0.1).Volume()
        large = solid_of(6, DIAMETER, HEIGHT, top_radius=0.5).Volume()
        assert large > small

    @pytest.mark.parametrize("n_sides", [4, 6])
    def test_base_vertex_circumradius(self, n_sides):
        # Base vertices lie on the circumscribed circle of the base polygon.
        s = solid_of(n_sides, DIAMETER, HEIGHT, top_radius=0.1)
        base_verts = [v for v in s.Vertices() if v.Z < 1e-9]
        assert len(base_verts) == n_sides
        for v in base_verts:
            assert math.hypot(v.X, v.Y) == pytest.approx(R, abs=1e-6)


class TestGetCellValidation:
    @pytest.mark.parametrize("n_sides", [1, 2])
    def test_n_sides_below_three_rejected(self, n_sides):
        cell = WAPolygonCell(n_sides, DIAMETER, HEIGHT)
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
        self, n_sides, diameter, height, top_radius
    ):
        cell = WAPolygonCell(n_sides, diameter, height, top_radius)
        with pytest.raises(ValueError, match="positive"):
            cell.get_cell()


class TestAttributes:
    def test_constructor_stores_parameters(self):
        cell = WAPolygonCell(6, 10.0, 5.0, top_radius=0.25)
        assert cell.n_sides == 6
        assert cell.diameter == 10.0
        assert cell.height == 5.0
        assert cell.top_radius == 0.25

    def test_default_top_radius(self):
        assert WAPolygonCell(6, 10.0, 5.0).top_radius == 0.1
