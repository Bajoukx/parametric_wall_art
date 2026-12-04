import sys
sys.path.insert(0, "src")
import math
import cadquery
from cadquery import Vector
from panels import WARectangularPanel

M = 1.0
BASE = 2.0
TOL = 0.2
LIP_H = 0.5
LIP_W = 0.5
D = 10.0


def build(n, spacing, lip_h=LIP_H, lip_w=LIP_W, W=30.0, H=20.0):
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
    return plate.cut(tool), plate, (x, y, rot), p


for n, sp, W, H in [(3, 0.0, 30.0, 20.0), (4, 0.0, 30.0, 20.0),
                    (6, 0.0, 30.0, 20.0),
                    (4, 4.0, 30.0, 20.0), (6, 1.0, 30.0, 30.0)]:
    conn, plate, (x, y, rot), p = build(n, sp, W=W, H=H)
    print(f"n={n} spacing={sp}: solids={len(conn.Solids())} "
          f"valid={conn.isValid()} vol={conn.Volume():.3f}")

# exact volume check with a fully-contained single socket
# n=4 20x20 spacing 2 -> 1 socket at (10,10)
conn, plate, (x, y, rot), p = build(4, 2.0, W=20.0, H=20.0)
n = 4
A0 = 0.5 * n * (D/2)**2 * math.sin(2*math.pi/n)
side = 2*(D/2)*math.sin(math.pi/n)
P0 = n*side
S_area = A0 + P0*TOL + math.pi*TOL**2
d_in = LIP_W - TOL
C_area = A0 - P0*d_in + math.pi*d_in**2
expected = (20*20 - S_area)*(BASE - LIP_H) + (20*20 - C_area)*LIP_H
print(f"\nexact vol n=4: got {conn.Volume():.6f} expected {expected:.6f}")
# bottom strip material check
strip = cadquery.Workplane("XY").box(20, 20, 0.01).translate((10, 10, 0.005)).vals()[0]
got_bot = conn.intersect(strip).Volume()/0.01
print(f"bottom area got {got_bot:.4f} expected {20*20 - C_area:.4f}")
strip2 = cadquery.Workplane("XY").box(20, 20, 0.01).translate((10, 10, 1.505)).vals()[0]
got_top = conn.intersect(strip2).Volume()/0.01
print(f"top area got {got_top:.4f} expected {20*20 - S_area:.4f}")

# seating: cell base at z=LIP_H must not overlap; slightly lower it must
conn, plate, (x, y, rot), p = build(4, 2.0, W=20.0, H=20.0)
for z in (LIP_H, LIP_H - 0.05, 0.0):
    cell = (cadquery.Workplane("XY").workplane(offset=z).polygon(4, D)
            .extrude(BASE).vals()[0])
    cell = cell.translate(Vector(float(x[0]), float(y[0]), 0.0))
    ov = cell.intersect(conn).Volume()
    print(f"cell at z={z}: overlap={ov:.6f}")

# lip presence: material just outside C' at bottom, air inside C'
# point at distance from center: C' boundary ~ D/2 + (TOL - LIP_W) = 5 - 0.3 = 4.7
# S boundary ~ 5 + 0.2 = 5.2
# sample: point (10+4.9, 10) -> in ring; point (10+4.5, 10) -> in hole
def has_material(conn, px, py, z):
    pt = cadquery.Vertex.makeVertex(px, py, z)
    return conn.isInside((px, py, z), 1e-6)
print("ring material (14.9,10,0.25):", conn.isInside((14.9, 10, 0.25), 1e-6))
print("hole air     (14.5,10,0.25):", not conn.isInside((14.5, 10, 0.25), 1e-6))
print("ring above lip (14.9,10,1.0):", not conn.isInside((14.9, 10, 1.0), 1e-6))
