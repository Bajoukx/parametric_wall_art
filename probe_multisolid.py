import sys
sys.path.insert(0, "src")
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


# find configs that produce >1 solid and check whether the largest is the
# plate body (touching an edge) and the others are legitimate fragments
count = 0
for n in (3, 4, 6):
    for W, H in ((30.0, 20.0), (30.0, 30.0), (40.0, 40.0)):
        for spacing in (0.0, 1.0, 2.0):
            conn = build(n, spacing, 0.5, 0.5, W, H)
            k = len(conn.Solids())
            if k > 1:
                vols = sorted((s.Volume() for s in conn.Solids()), reverse=True)
                edge = []
                for i, s in enumerate(conn.Solids()):
                    b = s.BoundingBox()
                    touches = (b.xmin < 1e-6 or b.xmax > W - 1e-6
                               or b.ymin < 1e-6 or b.ymax > H - 1e-6)
                    edge.append(touches)
                print(f"n={n} {W}x{H} sp={spacing}: {k} solids, "
                      f"vols={[round(v,1) for v in vols[:4]]}, "
                      f"largest touches edge={edge[0] if vols else '?'}")
                count += 1
print("multi-solid configs found:", count)
