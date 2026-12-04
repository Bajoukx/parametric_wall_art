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

def wires(n, off_from_base):
    # central hole = cell base offset by (tol - lip_width)
    return cadquery.Workplane("XY").polygon(n, D).offset2D(off_from_base, kind="arc").vals()[0]

def build(n, spacing=0.0, lip_w=LIP_W, single=True):
    p = WARectangularPanel(n, 30.0, 20.0, 5.0, D, top_radius=0.4,
                           base_height=BASE, spacing=spacing)
    x, y, rot = p.get_connector_positions()
    plate = cadquery.Workplane("XY").box(30, 20, BASE).translate((15, 10, 1)).vals()[0]
    tools = []
    for i in range(x.size):
        upper = (cadquery.Workplane("XY").workplane(offset=LIP_H)
                 .polygon(n, D).offset2D(TOL, kind="arc")
                 .extrude(BASE + M - LIP_H).vals()[0])
        if single:
            inner = wires(n, TOL - lip_w)
        else:
            inner = (cadquery.Workplane("XY").polygon(n, D)
                     .offset2D(TOL, kind="arc")
                     .offset2D(-lip_w, kind="arc")).vals()[0]
        central = cadquery.Face.makeFromWires(inner)
        lower = cadquery.Solid.extrudeLinear(
            central.translate(Vector(0, 0, -M)),
            Vector(0, 0, LIP_H + M))
        tool = lower.fuse(upper)
        if rot[i]:
            tool = tool.rotate((0, 0, 0), (0, 0, 1), float(rot[i]))
        tools.append(tool.translate(Vector(float(x[i]), float(y[i]), 0.0)))
    tool = tools[0]
    if len(tools) > 1:
        tool = tool.fuse(*tools[1:])
    conn = plate.cut(tool)
    return conn, plate, x.size

# volume model: removed = S_area*(base-lip_h) + C_area*lip_h  per socket
def model(n, xsize, lip_w):
    # cell base polygon area + perimeter
    A0 = 0.5 * n * (D/2)**2 * math.sin(2*math.pi/n)
    side = 2*(D/2)*math.sin(math.pi/n)
    P0 = n*side
    S_area = A0 + P0*TOL + math.pi*TOL**2
    # central hole area = cell base offset by (TOL - lip_w)
    d = TOL - lip_w
    if d >= 0:
        C_area = A0 + P0*d + math.pi*d**2
    else:
        # erosion: A - P*|d| + pi*|d|^2 (approx for convex, arc join)
        C_area = A0 - P0*abs(d) + math.pi*abs(d)**2
    removed = xsize * (S_area*(BASE - LIP_H) + C_area*LIP_H)
    return 30*20*BASE - removed

for n in (3, 4, 6):
    conn, plate, k = build(n, single=True)
    exp = model(n, k, LIP_W)
    print(f"n={n}: solids={len(conn.Solids())} valid={conn.isValid()} "
          f"vol={conn.Volume():.3f} expected~{exp:.3f} (diff {conn.Volume()-exp:.4f})")
    # check lip present: material at bottom annulus, empty at center
    strip_bot = cadquery.Workplane("XY").box(30,20,0.05).translate((15,10,0.025)).vals()[0]
    strip_top = cadquery.Workplane("XY").box(30,20,0.05).translate((15,10,1.975)).vals()[0]
    print(f"   bottom-strip vol={conn.intersect(strip_bot).Volume():.2f} "
          f"top-strip vol={conn.intersect(strip_top).Volume():.2f} "
          f"(bottom should exceed top by ~lip ring area)")

# cell seating check: cell base at z=LIP_H must clear socket wall by TOL
for n in (4,):
    conn, plate, k = build(n)
    p = WARectangularPanel(n, 30.0, 20.0, 5.0, D, top_radius=0.4, base_height=BASE)
    x, y, rot = p.get_connector_positions()
    i = 0
    cell = (cadquery.Workplane("XY").workplane(offset=LIP_H)
            .polygon(n, D).extrude(BASE).vals()[0]
            .translate(Vector(float(x[i]), float(y[i]), 0.0)))
    print(f"\nseating: cell@z={LIP_H} overlap with conn = "
          f"{cell.intersect(conn).Volume():.6f} (expect 0)")
    # distance cell base edge to socket wall
    baseface = [f for f in cell.Faces() if f.Center().z < LIP_H+0.01][0]
    print(f"   gap base->conn = {baseface.distance(conn):.6f} (expect ~{TOL})")
