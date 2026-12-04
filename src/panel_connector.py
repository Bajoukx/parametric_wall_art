"""Base connector for the cells of a rectangular packed panel.

Builds a flat plate the size of the panel's footprint that holds one
hollow socket per whole cell of the panel. Each socket is a prismatic
pocket whose cross-section is the cell's base polygon offset uniformly
by the clearance, so a cell with the matching base geometry fits snug
in its socket with the given tolerance.
"""

import cadquery
from cadquery import Vector

from panels import WARectangularPanel

# Vertical overshoot of the sockets past the plate faces. The cut tools
# must not share faces with the plate: coplanar tool faces produce
# boolean results that the OCP kernel sometimes reports as invalid.
_MARGIN = 1.0


class WARectangularBaseConnector:
    """A base connector holding one socket per whole cell of a panel.

    The connector is a rectangular plate in the XY plane, spanning
    [0, width] x [0, height] x [0, base_height] with the same footprint
    as the panel it was built from; its height is the cell's
    ``base_height``. For every whole cell of the panel (a cell that fits
    entirely inside the panel boundary) a socket is cut through the
    plate, aligned to the cell's center and rotation. The socket's
    cross-section is the cell's base polygon offset outward by
    ``tolerance`` with arc joins, so the wall sits exactly
    ``tolerance`` from the cell's base in every direction. The sockets
    are placed with the panel's cell lattice, so the panel's
    ``spacing`` defines the distance between the sockets.

    Attributes:
        panel: The panel whose whole cells are held by this connector.
        tolerance: Uniform clearance between each cell base and its
            socket wall.
    """

    def __init__(
        self,
        panel: WARectangularPanel,
        tolerance: float = 0.2,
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

        Raises:
            ValueError: If panel is not a WARectangularPanel, if its
                base_height is not positive, or if tolerance is not
                positive.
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
        self.panel = panel
        self.tolerance = tolerance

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

        The socket is the cell's base polygon (in the same orientation
        as the lattice places the cell) enlarged by ``tolerance`` in
        every direction, extruded through the full plate with
        ``_MARGIN`` of vertical overshoot past each face.

        Args:
            x: Socket center along the X axis.
            y: Socket center along the Y axis.
            rotation: Socket rotation about the z axis in degrees, as
                given by the panel's cell lattice.

        Returns:
            The socket as a solid.
        """
        n_sides = self.panel.n_sides
        # The socket cross-section is the cell's base polygon offset
        # outward by ``tolerance`` with arc joins: the uniform clearance
        # (Minkowski sum), so the wall sits exactly ``tolerance`` from
        # the cell base everywhere, corners included.
        socket = (
            cadquery.Workplane("XY")
            .workplane(offset=-_MARGIN)
            .polygon(n_sides, self.panel.cell_diameter)
            .offset2D(self.tolerance, kind="arc")
            .extrude(self.panel.base_height + 2.0 * _MARGIN)
            .vals()[0]
        )
        if rotation:
            socket = socket.rotate((0, 0, 0), (0, 0, 1), float(rotation))
        return socket.translate(Vector(float(x), float(y), 0.0))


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
