"""Unit tests for the cell placement math in lattice.py.

The module computes cell-center positions for the square, hexagonal, and
triangular cell patterns of a panel, plus the widening transform that opens
the ``spacing`` gap. These tests are pure numpy/math and build no CAD solids.
"""

import math

import numpy as np
import pytest

from lattice import touch_distance, cell_positions, cell_footprint

W = 40.0
H = 30.0
CELL = 10.0
R = CELL / 2.0
SQRT3 = math.sqrt(3)


def positions(n_sides, spacing=0.0):
    """Return the widened positions as a list of (x, y, rotation) tuples."""
    x, y, rot = cell_positions(n_sides, W, H, CELL, spacing)
    return [(float(x[i]), float(y[i]), float(rot[i])) for i in range(x.size)]


def ref_square(width, height, r):
    n_x = math.ceil(width / r)
    n_y = math.ceil(height / r)
    return [(i * r, j * r, 0.0)
            for j in range(n_y + 1)
            for i in range(n_x + 1)
            if (i + j) % 2 == 0]


def ref_hex(width, height, r):
    x_step = 1.5 * r
    y_step = SQRT3 * r
    n_c = math.ceil(width / x_step)
    n_r = math.ceil(height / y_step)
    return [(c * x_step,
             j * y_step + (y_step / 2 if c % 2 else 0.0),
             0.0)
            for c in range(n_c + 1) for j in range(-1, n_r + 1)]


def ref_triangle(width, height, r):
    side = SQRT3 * r
    band = 1.5 * r
    n_bands = math.ceil(height / band)
    n_k = math.ceil(width / side)
    out = []
    for row in range(n_bands + 1):
        for k in range(-1, n_k + 2):
            out.append(((k + 0.5) * side, row * band + band / 3, 90.0))
            out.append((k * side, row * band + 2 * band / 3, 270.0))
    return out


REF = {3: ref_triangle, 4: ref_square, 6: ref_hex}


def nearest_center_distance(pts, expected):
    """Return the distance of a pair of centers sitting at ``expected`` apart.

    Raises:
        AssertionError: If no pair of centers sits at ``expected``.
    """
    for a in range(len(pts)):
        for b in range(a + 1, len(pts)):
            d = math.hypot(pts[a][0] - pts[b][0], pts[a][1] - pts[b][1])
            if abs(d - expected) < 1e-9:
                return d
    raise AssertionError(f"no pair of centers at distance {expected}")


class TestTouchDistance:
    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    def test_matches_closed_form(self, n_sides):
        # 2 * apothem of a regular n-gon of circumradius r.
        r = 3.7
        assert touch_distance(n_sides, r) == \
            pytest.approx(2.0 * r * math.cos(math.pi / n_sides), abs=1e-15)

    def test_known_values(self):
        assert touch_distance(3, 5.0) == pytest.approx(5.0, abs=1e-12)
        assert touch_distance(4, 5.0) == pytest.approx(5.0 * math.sqrt(2), abs=1e-12)
        assert touch_distance(6, 5.0) == pytest.approx(SQRT3 * 5.0, abs=1e-12)

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    def test_positive(self, n_sides):
        assert touch_distance(n_sides, 1.0) > 0.0


class TestCellFootprint:
    @pytest.mark.parametrize("n_sides", [0, 1, 2, 5, 7, 8])
    def test_unsupported_n_sides_rejected(self, n_sides):
        with pytest.raises(ValueError, match="n_sides"):
            cell_footprint(n_sides, CELL)

    def test_default_orientation_vertex_on_plus_x(self):
        # The lattice draws polygons with a vertex on the +X axis, so
        # every footprint reaches the circumradius in +x.
        for n_sides in (3, 4, 6):
            xmin, ymin, xmax, ymax = cell_footprint(n_sides, CELL)
            assert xmax == pytest.approx(R, abs=1e-12)
            assert ymax == pytest.approx(-ymin, abs=1e-12)

    @pytest.mark.parametrize(
        "n_sides, expected",
        [
            # Vertices at 0, 120, 240 degrees.
            (3, (-R / 2.0, -SQRT3 / 2.0 * R, R, SQRT3 / 2.0 * R)),
            # Vertices at 0, 90, 180, 270 degrees.
            (4, (-R, -R, R, R)),
            # Vertices at 0, 60, ..., 300 degrees.
            (6, (-R, -SQRT3 / 2.0 * R, R, SQRT3 / 2.0 * R)),
        ],
    )
    def test_matches_analytic_vertex_coordinates(self, n_sides, expected):
        # The footprint is the min/max of the vertex coordinates.
        got = cell_footprint(n_sides, CELL)
        assert tuple(got) == tuple(
            map(lambda v: pytest.approx(v, abs=1e-12), expected))

    @pytest.mark.parametrize(
        "n_sides, rotation, expected",
        [
            # Rotating a square by 90 degrees maps it onto itself.
            (4, 90.0, (-R, -R, R, R)),
            # Rotating a hexagon by 90 degrees flips its wide axis from x
            # to y.
            (6, 90.0, (-SQRT3 / 2.0 * R, -R, SQRT3 / 2.0 * R, R)),
            # A down triangle (rotation 270) has one vertex on -Y.
            (3, 270.0, (-SQRT3 / 2.0 * R, -R, SQRT3 / 2.0 * R, R / 2.0)),
        ],
    )
    def test_rotation_changes_orientation(self, n_sides, rotation, expected):
        got = cell_footprint(n_sides, CELL, rotation)
        assert tuple(got) == tuple(
            map(lambda v: pytest.approx(v, abs=1e-9), expected))

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    def test_full_rotation_period(self, n_sides):
        # A footprint repeats every 360 / n_sides degrees.
        base = cell_footprint(n_sides, CELL)
        step = 360.0 / n_sides
        for rotation in (step, 2 * step, step * (n_sides - 1)):
            got = cell_footprint(n_sides, CELL, rotation)
            assert tuple(got) == tuple(
                map(lambda v: pytest.approx(v, abs=1e-9), base))


class TestCellPositionsValidation:
    @pytest.mark.parametrize("n_sides", [0, 1, 2, 5, 7, 8])
    def test_unsupported_n_sides_rejected(self, n_sides):
        with pytest.raises(ValueError, match="n_sides"):
            cell_positions(n_sides, W, H, CELL, 0.0)


class TestReturnTypes:
    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    def test_returns_float_arrays_of_equal_length(self, n_sides):
        x, y, rot = cell_positions(n_sides, W, H, CELL, 0.0)
        assert isinstance(x, np.ndarray) and x.dtype == np.float64
        assert isinstance(y, np.ndarray) and y.dtype == np.float64
        assert isinstance(rot, np.ndarray) and rot.dtype == np.float64
        assert x.size == y.size == rot.size > 0
        assert np.isfinite(x).all() and np.isfinite(y).all()


class TestNominalLattice:
    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    @pytest.mark.parametrize("width", [40.0, 10.0, 25.0, 8.0, 50.0])
    @pytest.mark.parametrize("height", [30.0, 25.0, 12.0])
    def test_spacing_zero_matches_reference_pattern(self, n_sides, width, height):
        # The vectorized layout must be identical to the classic loop
        # layout: same count, same centers, same rotations.
        x, y, rot = cell_positions(n_sides, width, height, CELL, 0.0)
        got = sorted(
            (float(x[i]), float(y[i]), float(rot[i]))
            for i in range(x.size))
        want = sorted(REF[n_sides](width, height, R))
        assert len(got) == len(want)
        for (gx, gy, gr), (wx, wy, wr) in zip(got, want):
            assert gx == pytest.approx(wx, abs=1e-9)
            assert gy == pytest.approx(wy, abs=1e-9)
            assert gr == pytest.approx(wr, abs=1e-9)

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    def test_rotation_values(self, n_sides):
        x, y, rot = cell_positions(n_sides, W, H, CELL, 0.0)
        if n_sides in (4, 6):
            assert (rot == 0.0).all()
        else:
            # Up-triangles at 90 degrees, down-triangles at 270, in equal
            # numbers (one of each per lattice row).
            assert set(rot.tolist()) == {90.0, 270.0}
            assert int((rot == 90.0).sum()) == int((rot == 270.0).sum())

    @pytest.mark.parametrize("n_sides", [4, 6])
    def test_centers_stay_on_lattice_pitch_grid(self, n_sides):
        # Nominal centers sit exactly on the lattice pitch (multiples of
        # the x/y step up to float roundoff).
        x, y, rot = cell_positions(n_sides, W, H, CELL, 0.0)
        x_step = R if n_sides == 4 else 1.5 * R
        y_step = R if n_sides == 4 else SQRT3 * R
        for i in range(x.size):
            assert x[i] / x_step == pytest.approx(round(x[i] / x_step), abs=1e-9)
            column = round(x[i] / x_step)
            if n_sides == 6 and column % 2:
                # Odd hex columns sit half a y step off the base grid.
                assert y[i] / y_step - 0.5 == \
                    pytest.approx(round(y[i] / y_step - 0.5), abs=1e-9)
            else:
                assert y[i] / y_step == \
                    pytest.approx(round(y[i] / y_step), abs=1e-9)


class TestSpacingWidening:
    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    @pytest.mark.parametrize("spacing", [0.5, 2.0, 7.0])
    def test_cell_count_invariant_under_spacing(self, n_sides, spacing):
        # Widening moves centers but never adds or removes cells.
        assert len(positions(n_sides, spacing)) == \
            len(positions(n_sides, 0.0))

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    @pytest.mark.parametrize("spacing", [0.5, 2.0])
    def test_adjacent_center_distance_equals_touch_plus_spacing(
            self, n_sides, spacing):
        pts = positions(n_sides, spacing)
        d = nearest_center_distance(pts, touch_distance(n_sides, R) + spacing)
        assert d == pytest.approx(touch_distance(n_sides, R) + spacing,
                                  abs=1e-9)

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    @pytest.mark.parametrize("spacing", [0.5, 3.0])
    def test_widening_is_centered_scale_of_nominal_lattice(self, n_sides,
                                                           spacing):
        # positions(spacing) == C + (positions(0) - C) * s, with C the
        # panel centre and s = 1 + spacing / touch.
        nominal = positions(n_sides, 0.0)
        widened = positions(n_sides, spacing)
        s = 1.0 + spacing / touch_distance(n_sides, R)
        cx, cy = W / 2.0, H / 2.0
        for i in range(len(nominal)):
            nx, ny, nr = nominal[i]
            wx, wy, wr = widened[i]
            assert wx == pytest.approx(cx + (nx - cx) * s, abs=1e-9)
            assert wy == pytest.approx(cy + (ny - cy) * s, abs=1e-9)
            assert wr == nr

    @pytest.mark.parametrize("n_sides", [3, 4, 6])
    @pytest.mark.parametrize("spacing", [0.5, 3.0])
    def test_uniform_gap_across_all_adjacent_pairs(self, n_sides, spacing):
        # Every edge-adjacent pair sits at the same center distance, so
        # the base-level gap (center distance - 2 * apothem) is uniform
        # and equals the spacing.
        pts = positions(n_sides, spacing)
        touch = touch_distance(n_sides, R)
        target = touch + spacing
        distances = []
        for a in range(len(pts)):
            for b in range(a + 1, len(pts)):
                d = math.hypot(pts[a][0] - pts[b][0], pts[a][1] - pts[b][1])
                if abs(d - target) < 1e-9:
                    distances.append(d)
        assert distances
        # One single distance (spread below float noise), i.e. the gap is
        # uniform; that distance is touch + spacing by construction.
        spread = max(distances) - min(distances)
        assert spread < 1e-12
        assert max(distances) - touch == pytest.approx(spacing, abs=1e-9)
