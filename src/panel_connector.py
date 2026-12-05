"""Base connector for the cells of a rectangular packed panel.

Builds a flat plate the size of the panel's footprint, spanning ``z`` in
``[0, base_height]``, that holds one hollow socket per whole cell of the
panel. Each socket is a prismatic pocket above a lip ring: the lip ring
spans ``z`` in ``[0, lip_height]`` and extends ``lip_width`` inward from
the socket wall around a central through-hole. A cell base rests flat on
the lip top at ``z = lip_height`` (with zero vertical gap on the lip)
while clearing the socket wall uniformly by ``tolerance``.
"""

import math

import cadquery
from cadquery import Vector

from panels import WARectangularPanel

# Vertical overshoot of the sockets past the plate faces. The cut tools
# must not share faces with the plate: coplanar tool faces produce
# boolean results that the OCP kernel sometimes reports as invalid.
_MARGIN = 1.0

# Polygon side counts supported by WARectangularPanel.
_SUPPORTED_SIDES = (3, 4, 6)

# Default lip height: height of the lip ring from the plate base (z = 0).
_DEFAULT_LIP_HEIGHT = 0.5
# Default lip width: how far the lip ring extends inward from the
# socket wall.
_DEFAULT_LIP_WIDTH = 0.5


class WARectangularBaseConnector:
    """A base connector holding one socket per whole cell of a panel.

    The connector is a rectangular plate in the XY plane, spanning
    [0, width] x [0, height] x [0, base_height] with the same footprint
    as the panel it was built from: the plate base sits at ``z = 0`` and
    the plate top sits at ``z = base_height``. For every whole cell of
    the panel (a cell that fits entirely inside the panel boundary) a
    socket is cut into the plate, aligned to the cell's center and
    rotation. The socket's upper pocket spans ``z`` in
    ``[lip_height, base_height]`` with a cross-section equal to the
    cell's base polygon offset outward by ``tolerance`` with arc joins,
    so the socket wall sits ``tolerance`` from the cell's base in every
    direction. The sockets are placed with the panel's cell lattice, so
    the panel's ``spacing`` defines the distance between the sockets.

    Each socket has a lip ring at the bottom of the plate: a ring
    spanning ``z`` in ``[0, lip_height]`` and extending ``lip_width``
    inward from the socket wall around a central through-hole. Because
    the lip extends inward from the wall farther than the cell base does
    (``lip_width > tolerance``), the cell base rests flat on the lip top
    at ``z = lip_height`` (zero vertical gap on the lip) while clearing
    the socket wall uniformly by ``tolerance``.

    Attributes:
        panel: The panel whose whole cells are held by this connector.
        tolerance: Uniform clearance between each cell base and its
            socket wall.
        lip_height: Height of the lip ring, spanning ``z`` in
            ``[0, lip_height]`` from the plate base (``z = 0``).
        lip_width: Width of the lip ring, measured inward from the
            socket wall.
    """

    def __init__(
        self,
        panel: WARectangularPanel,
        tolerance: float = 0.2,
        lip_height: float = _DEFAULT_LIP_HEIGHT,
        lip_width: float = _DEFAULT_LIP_WIDTH,
    ) -> None:
        """Initialize a base connector for a rectangular packed panel.

        The connector's height is the panel's cell base height
        (``panel.base_height``); a zero base height cannot hold a
        socket and is rejected.

        Args:
            panel: The panel whose whole cells are held by this
                connector.
            tolerance: Uniform clearance between each cell base and its
                socket wall.
            lip_height: Height of the lip ring, spanning ``z`` in
                ``[0, lip_height]`` from the plate base (``z = 0``).
            lip_width: Width of the lip ring, measured inward from the
                socket wall.

        Raises:
            ValueError: If panel is not a WARectangularPanel, if
                ``panel.n_sides`` is not one of ``(3, 4, 6)``, if
                ``panel.base_height`` is not positive, if tolerance,
                lip_height, or lip_width is not positive, if lip_height
                is not smaller than ``panel.base_height``, or if
                lip_width does not lie strictly between ``tolerance``
                and ``tolerance`` plus the cell base's inradius.
        """
        if not isinstance(panel, WARectangularPanel):
            raise ValueError(
                f"panel must be a WARectangularPanel, got {panel!r}")
        if panel.n_sides not in _SUPPORTED_SIDES:
            raise ValueError(
                f"n_sides must be one of {_SUPPORTED_SIDES}, got "
                f"{panel.n_sides}")
        if panel.base_height <= 0:
            raise ValueError(
                "panel.base_height must be positive, got "
                f"{panel.base_height}")
        if tolerance <= 0:
            raise ValueError(
                f"tolerance must be positive, got {tolerance}")
        if lip_height <= 0:
            raise ValueError(
                f"lip_height must be positive, got {lip_height}")
        if lip_width <= 0:
            raise ValueError(
                f"lip_width must be positive, got {lip_width}")
        if lip_height >= panel.base_height:
            raise ValueError(
                f"lip_height must be smaller than the panel's "
                f"base_height, got {lip_height} and {panel.base_height}")
        if lip_width <= tolerance:
            raise ValueError(
                "lip_width must be greater than tolerance so the lip "
                f"extends past the cell base, got {lip_width} and "
                f"{tolerance}")
        inradius = (panel.cell_diameter / 2.0
                    * math.cos(math.pi / panel.n_sides))
        if lip_width >= tolerance + inradius:
            raise ValueError(
                "lip_width must be smaller than tolerance plus the inradius "
                f"of the cell base, got {lip_width}, {tolerance}, and "
                f"an inradius of {inradius}")
        self.panel = panel
        self.tolerance = tolerance
        self.lip_height = lip_height
        self.lip_width = lip_width

    def get_connector(self) -> cadquery.Workplane:
        """Build the base connector.

        A plate of the panel's footprint and the cell's base height is
        cut with the union of all sockets; when the panel holds no whole
        cell, the plate is returned without any socket.

        Returns:
            A CadQuery workplane containing the connector solid.

        Raises:
            ValueError: If n_sides is not one of (3, 4, 6).
        """
        x, y, rotation = self.panel.get_connector_positions()
        plate = (
            cadquery.Workplane("XY")
            .box(self.panel.width, self.panel.height,
                 self.panel.base_height)
            .translate((self.panel.width / 2, self.panel.height / 2,
                        self.panel.base_height / 2))
            .vals()[0]
        )
        tools = [
            self._socket(x[i], y[i], rotation[i])
            for i in range(x.size)
        ]
        if not tools:
            return cadquery.Workplane("XY").newObject([plate])
        tool = tools[0]
        if len(tools) > 1:
            # A single fused tool keeps the cut to one boolean: the
            # overlapping socket footprints never meet the plate as
            # separate coplanar tools.
            tool = tool.fuse(*tools[1:])
        return cadquery.Workplane("XY").newObject([plate.cut(tool)])

    def _socket(
        self,
        x: float,
        y: float,
        rotation: float,
    ) -> cadquery.Shape:
        """Return one socket cut tool centered at (x, y).

        The socket is the union of two pieces: the upper pocket, the
        cell's base polygon offset outward by ``tolerance`` with arc
        joins (the uniform-clearance Minkowski sum), extruded from the
        lip top (``z = lip_height``) past the plate top
        (``z = base_height``); and the lower central through-hole, the
        cell's base polygon offset by ``tolerance - lip_width`` (so it
        sits ``lip_width`` inward from the socket wall), extruded from
        below the plate base (``z = 0``) into the interior of the upper
        pocket (strictly between ``lip_height`` and ``base_height``).
        Cutting the fused union removes the full pocket above
        ``z = lip_height`` and only the central hole below it, leaving
        the lip ring spanning ``z`` in ``[0, lip_height]`` around the
        socket wall. Both ends of the fused cut tool overshoot the plate
        faces by ``_MARGIN`` so the tool never shares a face with the
        plate.

        Args:
            x: Socket center along the X axis.
            y: Socket center along the Y axis.
            rotation: Socket rotation about the z axis in degrees, as
                given by the panel's cell lattice.

        Returns:
            The socket as a solid.
        """
        n_sides = self.panel.n_sides
        # The upper pocket starts at the lip top (z = lip_height) and
        # overshoots the plate top (z = base_height) by _MARGIN.
        upper = (
            cadquery.Workplane("XY")
            .workplane(offset=self.lip_height)
            .polygon(n_sides, self.panel.cell_diameter)
            .offset2D(self.tolerance, kind="arc")
            .extrude(self.panel.base_height + _MARGIN - self.lip_height)
            .vals()[0]
        )
        # The central through-hole is the pocket cross-section moved
        # inward by lip_width: the cell base offset by
        # tolerance - lip_width, which the lip_width bounds keep a valid
        # (non-degenerate) polygon. The two offsets must stay separate
        # Minkowski sums: composing them on one workplane loses the
        # pending wire.
        central_wire = (cadquery.Workplane("XY")
                        .polygon(n_sides, self.panel.cell_diameter)
                        .offset2D(self.tolerance - self.lip_width,
                                  kind="arc").vals()[0])
        central = cadquery.Face.makeFromWires(central_wire)
        # Extrude lower past z = lip_height into the interior of upper
        # (strictly below z = base_height) so OCCT fuse sees a clean 3D
        # overlap instead of a tangent coplanar seam at z = lip_height
        # or z = base_height.
        lower_top = self.lip_height + 0.5 * (
            self.panel.base_height - self.lip_height)
        lower = cadquery.Solid.extrudeLinear(
            central.translate(Vector(0.0, 0.0, -_MARGIN)),
            Vector(0.0, 0.0, lower_top + _MARGIN))
        tool = lower.fuse(upper)
        if rotation:
            tool = tool.rotate((0, 0, 0), (0, 0, 1), float(rotation))
        return tool.translate(Vector(float(x), float(y), 0.0))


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
        base_height=2.0,
    )
    connector = WARectangularBaseConnector(panel, tolerance=0.2)
    show(connector.get_connector())
