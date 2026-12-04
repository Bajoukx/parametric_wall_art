"""Base connector for the cells of a rectangular packed panel.

Builds a flat plate the size of the panel's footprint that holds one
hollow socket per whole cell of the panel. Each socket is a prismatic
pocket whose cross-section is the cell's base polygon offset uniformly
by the clearance, so a cell with the matching base geometry fits snug
in its socket with the given tolerance. A lip ring follows the socket
wall around the floor of each pocket, so a cell resting on the lip
still clears the socket wall and floor by the tolerance.
"""

import math

import cadquery
from cadquery import Vector

from panels import WARectangularPanel

# Vertical overshoot of the sockets past the plate faces. The cut tools
# must not share faces with the plate: coplanar tool faces produce
# boolean results that the OCP kernel sometimes reports as invalid.
_MARGIN = 1.0

# Default lip height: how far the lip ring stands up from the socket
# floor.
_DEFAULT_LIP_HEIGHT = 0.5
# Default lip width: how far the lip ring extends inward from the
# socket wall.
_DEFAULT_LIP_WIDTH = 0.5


class WARectangularBaseConnector:
    """A base connector holding one socket per whole cell of a panel.

    The connector is a rectangular plate in the XY plane, spanning
    [0, width] x [0, height] x [0, base_height] with the same footprint
    as the panel it was built from; its height is the cell's
    ``base_height``. For every whole cell of the panel (a cell that fits
    entirely inside the panel boundary) a socket is cut into the plate,
    aligned to the cell's center and rotation. The socket's cross-section
    is the cell's base polygon offset outward by ``tolerance`` with arc
    joins, so the wall sits exactly ``tolerance`` from the cell's base
    in every direction. The sockets are placed with the panel's cell
    lattice, so the panel's ``spacing`` defines the distance between
    the sockets.

    Each socket floor carries a lip: a ring of height ``lip_height``
    and width ``lip_width`` that follows the socket wall around the
    hollow, standing up from the socket floor. Because the lip extends
    inward from the wall farther than the cell base does
    (``lip_width > tolerance``), the cell base rests on the lip,
    ``lip_height`` above the socket floor, while still clearing the
    socket wall and the lip by the tolerance.

    Attributes:
        panel: The panel whose whole cells are held by this connector.
        tolerance: Uniform clearance between each cell base and its
            socket wall.
        lip_height: Height of the lip ring, measured up from the socket
            floor.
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
            lip_height: Height of the lip ring, measured up from the
                socket floor.
            lip_width: Width of the lip ring, measured inward from the
                socket wall.

        Raises:
            ValueError: If panel is not a WARectangularPanel, if its
                base_height is not positive, if tolerance, lip_height,
                or lip_width is not positive, if lip_height is not
                smaller than the panel's base_height, or if lip_width
                does not let the lip support the cell base (it must
                exceed the tolerance and stay inside the socket).
        """
        if not isinstance(panel, WARectangularPanel):
            raise ValueError(
                f"panel must be a WARectangularPanel, got {panel!r}")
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
        if lip_width > tolerance + inradius:
            raise ValueError(
                "lip_width must not exceed tolerance plus the inradius "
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

        The socket is the union of two pieces: the pocket, the cell's
        base polygon offset outward by ``tolerance`` with arc joins
        (the uniform-clearance Minkowski sum), extruded from the
        socket floor up through the top of the plate; and the central
        hole under the floor, the same polygon offset inward by
        ``lip_width`` past the pocket wall, extruded from the lip floor
        through the bottom of the plate. Cutting the union removes the
        pocket everywhere above the lip floor, and only the central
        hole below it: the remaining ring between the hole and the
        pocket wall is the lip. Both pieces overshoot the plate faces
        by ``_MARGIN`` so the cut tool never shares a face with the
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
        # The pocket is drawn on the workplane at the lip height so the
        # extrusion runs from the socket floor up through the top of
        # the plate (with the _MARGIN overshoot).
        upper = (
            cadquery.Workplane("XY")
            .workplane(offset=self.lip_height)
            .polygon(n_sides, self.panel.cell_diameter)
            .offset2D(self.tolerance, kind="arc")
            .extrude(self.panel.base_height + _MARGIN - self.lip_height)
            .vals()[0]
        )
        # The central hole is the pocket cross-section moved inward by
        # the lip width: the cell base offset by
        # tolerance - lip_width, which the lip_width > tolerance
        # constraint keeps a valid (non-degenerate) polygon. The two
        # offsets must stay separate Minkowski sums: composing them on
        # one workplane loses the pending wire.
        central_wire = (cadquery.Workplane("XY")
                        .polygon(n_sides, self.panel.cell_diameter)
                        .offset2D(self.tolerance - self.lip_width,
                                  kind="arc").vals()[0])
        central = cadquery.Face.makeFromWires(central_wire)
        lower = cadquery.Solid.extrudeLinear(
            central.translate(Vector(0.0, 0.0, -_MARGIN)),
            Vector(0.0, 0.0, self.lip_height + _MARGIN))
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
