import sys
sys.path.insert(0, "src")
import math
import cadquery
from cadquery import Vector
from panels import WARectangularPanel

M = 1.0
BASE = 2.0
TOL = 0.2
D = 10.0


def build(n, spacing, lip_h, lip_w, W, H):
    p = WARectangularPanel(n, W, H, 5.0, D, top_radius=0.4,
                           base_height=BASE, spacing=spacing)
    x, y, rot = p.get_connector_positions()
    plate = cadquery.Workplane("XY").box(W, H, BASE).translate(
        (W/2, H/2, BASE/2)).vals()[0]
    tools = []
    for i in range(x.size):
        upper = (cadquery.Workplane("XY").workplane(offset=lip_h)
                 .polygon(n, D).offset2D(TOL, kind="arc")
                 .extrude(BASE + M - lip_h).vals()[0])
        central = (cadquery.Workplane("XY").polygon(n, D)
                   .offset2D(TOL - lip_w, kind="arc")).vals()[0]
        central = cadquery.Face.makeFromWires(central)
        lower = cadquery.Solid.extrudeLinear(
            central.translate(Vector(0, 0, -M)),
            Vector(0, 0, lip_h + M))
        tool = lower.fuse(upper)
        if rot[i]:
            tool = tool.rotate((0, 0, 0), (0, 0, 1), float(rot[i]))
        tools.append(tool.translate(Vector(float(x[i]), float(y[i]), 0.0)))
    tool = tools[0]
    if len(tools) > 1:
        tool = tool.fuse(*tools[1:])
    return plate.cut(tool)


# scan for floating bottom fragments: solids fully inside the plate xy
# and confined to z in [0, lip_h]
bad = 0
for n in (3, 4, 6):
    for W, H in ((20.0, 20.0), (30.0, 20.0), (40.0, 30.0)):
        for spacing in (0.0, 0.5, 1.0, 2.0):
            for lip_w in (0.1, 0.5, 1.0):
                lip_h = 0.5
                conn = build(n, spacing, lip_h, lip_w, W, H)
                if not conn.isValid():
                    print("INVALID", n, W, H, spacing, lip_w)
                    bad += 1
                    continue
                floats = 0
                for s in conn.Solids():
                    b = s.BoundingBox()
                    inside = (b.xmin > 1e-6 and b.xmax < W - 1e-6
                              and b.ymin > 1e-6 and b.ymax < H - 1e-6
                              and b.zmax <= lip_h + 1e-6)
                    if inside:
                        floats += 1
                if floats:
                    print(f"FLOATERS n={n} {W}x{H} sp={spacing} lw={lip_w}: "
                          f"{floats} of {len(conn.Solids())} solids")
                    bad += 1
print("done, bad:", bad)
