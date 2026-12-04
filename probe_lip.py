import sys
sys.path.insert(0, "src")
import math
import cadquery
from cadquery import Vector

M = 1.0
BASE = 2.0
TOL = 0.2
LIP_H = 0.5
LIP_W = 0.5
D = 10.0

for n in (3, 4, 6):
    plate = cadquery.Workplane("XY").box(30, 20, BASE).translate(
        (15, 10, BASE / 2)).vals()[0]
    outer = (
        cadquery.Workplane("XY")
        .workplane(offset=LIP_H)
        .polygon(n, D)
        .offset2D(TOL, kind="arc")
        .extrude(BASE - LIP_H + M)
        .vals()[0]
    )
    inner = (
        cadquery.Workplane("XY")
        .workplane(offset=-M)
        .polygon(n, D)
        .offset2D(TOL, kind="arc")
        .offset2D(-LIP_W, kind="arc")
        .extrude(LIP_H + 2 * M)
        .vals()[0]
    )
    tool = outer.fuse(inner)
    print(f"n={n} tool: type={type(tool).__name__} solids={len(tool.Solids())} "
          f"valid={tool.isValid()}")
    conn = plate.cut(tool)
    print(f"  conn: solids={len(conn.Solids())} valid={conn.isValid()} vol={conn.Volume():.3f}")
    # plate volume minus removed
    print(f"  plate vol={plate.Volume():.3f}")
    # check inner area via the tool: measure cross-section of tool at mid-bottom
    # Instead verify lip by measuring connector volume at bottom strip
    strip = cadquery.Workplane("XY").box(30, 20, LIP_H).translate(
        (15, 10, LIP_H / 2)).vals()[0]
    bottom = conn.intersect(strip)
    print(f"  bottom strip (lip+plate) vol={bottom.Volume():.3f} "
          f"expect plate_strip={30*20*LIP_H:.3f} minus ring_removed")
    # ring removed at bottom = S area * LIP_H. S area = offset area of polygon by TOL
    base_area = 0.5 * n * (D / 2) ** 2 * math.sin(2 * math.pi / n)
    base_perim = n * D  # side length = D for polygon? no. polygon diameter D -> side = 2*(D/2)*sin(pi/n)
    side = 2 * (D / 2) * math.sin(math.pi / n)
    perim = n * side
    S_area = base_area + perim * TOL + math.pi * TOL ** 2
    print(f"  S_area={S_area:.3f} bottom expected vol={(30*20*LIP_H - S_area*LIP_H):.3f}")
    print()
