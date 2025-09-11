from __future__ import annotations
from dataclasses import dataclass, asdict
import cadquery as cq

# =============================
# Helpers
# =============================

def _plane_along(p0, p1):
    """Return a cq.Plane whose normal points from p0 to p1."""
    v = cq.Vector(p1[0]-p0[0], p1[1]-p0[1], p1[2]-p0[2])
    L = v.Length
    if L < 1e-9:
        v = cq.Vector(1,0,0); L = 1.0
    n = v.normalized()
    up = cq.Vector(0,0,1)
    if abs(n.dot(up)) > 0.98:
        up = cq.Vector(0,1,0)
    xdir = up.cross(n).normalized()
    return cq.Plane(origin=cq.Vector(*p0), xDir=xdir, normal=n), L

def cylinder_between(p0, p1, r: float):
    """Cylinder of radius r whose axis connects p0->p1."""
    pl, L = _plane_along(p0, p1)
    return cq.Workplane(pl).circle(r).extrude(L)

# =============================
# Param dataclass
# =============================

@dataclass
class BridgeParams:
    kind: str = "girder"  # 'girder' | 'box' | 'truss' | 'cable_stayed' | 'suspension'
    L: float = 60.0
    B: float = 9.0
    nspan: int = 3
    girder_n: int = 4
    deck_th: float = 0.25
    z0: float = 1.8           # deck bottom elevation

    # Girder/box
    girder_H: float = 1.8
    girder_web_t: float = 0.02
    girder_fl_t: float = 0.03
    box_t: float = 0.06       # wall thickness for box‑girder

    # Piers
    pier_H: float = 6.0
    pier_W: float = 1.4
    pier_D: float = 2.0

    # Truss
    truss_H: float = 3.5
    panel_len: float = 4.0
    web_r: float = 0.10       # radius for truss members (cylindrical)

    # Cable‑stayed & suspension
    tower_W: float = 2.8
    tower_D: float = 3.2
    tower_H: float = 20.0
    cable_r: float = 0.10
    hanger_r: float = 0.06
    cable_sag: float = 6.0     # suspension main cable sag at mid‑span

    def d(self):
        return asdict(self)

# =============================
# Base sub‑builders
# =============================

def _mk_deck(L, B, th, z0):
    return cq.Workplane("XY").box(L, B, th).translate((-L/2, 0, z0 + th/2))


def _mk_I_girder(L, W, H, tw, tf):
    web = cq.Workplane("XY").box(L, tw, H)
    ft = cq.Workplane("XY").workplane(offset= H/2 - tf/2).box(L, W, tf)
    fb = cq.Workplane("XY").workplane(offset=-H/2 + tf/2).box(L, W, tf)
    return web.union(ft).union(fb)


def _mk_box_girder(L, B, H, t):
    # simple thin‑walled rectangular tube under deck
    outer = cq.Workplane("XY").box(L, B, H)
    inner = cq.Workplane("XY").box(L-2*t, B-2*t, H-2*t)
    return outer.cut(inner)


def _mk_pier(H, W, D):
    return cq.Workplane("XY").box(W, D, H).translate((0, 0, H/2))


def _mk_tower(W, D, H):
    # two‑legged simple tower (portal)
    leg = cq.Workplane("XY").box(W/3, D, H).translate((0, 0, H/2))
    gap = W/3
    left  = leg.translate((-gap, 0, 0))
    right = leg.translate(( gap, 0, 0))
    beam  = cq.Workplane("XY").box(W, D, W/4).translate((0, 0, H*0.75))
    return left.union(right).union(beam)

# =============================
# Assemblers for each kind
# =============================

def assemble_girder(p: BridgeParams) -> cq.Workplane:
    solid = _mk_deck(p.L, p.B, p.deck_th, p.z0)
    g_spacing = p.B / (p.girder_n + 1)
    for i in range(p.girder_n):
        y = -p.B/2 + (i+1)*g_spacing
        g = _mk_I_girder(p.L, W=g_spacing*0.8, H=p.girder_H, tw=p.girder_web_t, tf=p.girder_fl_t)
        solid = solid.union(g.translate((-p.L/2, y, p.z0 - p.girder_H/2)))
    span = p.L / p.nspan
    for k in range(1, p.nspan):
        x = k*span - p.L/2
        solid = solid.union(_mk_pier(p.pier_H, p.pier_W, p.pier_D).translate((x, 0, 0)))
    return solid


def assemble_box(p: BridgeParams) -> cq.Workplane:
    solid = _mk_deck(p.L, p.B, p.deck_th, p.z0)
    # single large box under deck (as main girder)
    box = _mk_box_girder(p.L, p.B*0.6, H=p.girder_H, t=p.box_t)
    solid = solid.union(box.translate((-p.L/2, 0, p.z0 - p.girder_H/2)))
    span = p.L / p.nspan
    for k in range(1, p.nspan):
        x = k*span - p.L/2
        solid = solid.union(_mk_pier(p.pier_H, p.pier_W, p.pier_D).translate((x, 0, 0)))
    return solid


def assemble_truss(p: BridgeParams) -> cq.Workplane:
    # deck slab + two side trusses (cylindrical bars) + simple piers
    solid = _mk_deck(p.L, p.B, p.deck_th, p.z0)

    yL = -p.B/2 + 0.3
    yR =  p.B/2 - 0.3
    z_bot = p.z0 - 0.4
    z_top = z_bot + p.truss_H
    # chords
    solid = solid.union(cylinder_between((-p.L/2, yL, z_bot), (p.L/2, yL, z_bot), p.web_r))
    solid = solid.union(cylinder_between((-p.L/2, yR, z_bot), (p.L/2, yR, z_bot), p.web_r))
    solid = solid.union(cylinder_between((-p.L/2, yL, z_top), (p.L/2, yL, z_top), p.web_r))
    solid = solid.union(cylinder_between((-p.L/2, yR, z_top), (p.L/2, yR, z_top), p.web_r))
    # panels
    n_panels = max(3, int(round(p.L / p.panel_len)))
    xs = [-p.L/2 + i*(p.L/n_panels) for i in range(n_panels+1)]
    for i in range(n_panels):
        x0, x1 = xs[i], xs[i+1]
        # verticals
        solid = solid.union(cylinder_between((x0, yL, z_bot), (x0, yL, z_top), p.web_r*0.9))
        solid = solid.union(cylinder_between((x0, yR, z_bot), (x0, yR, z_top), p.web_r*0.9))
        # diagonals (alternating)
        if i % 2 == 0:
            solid = solid.union(cylinder_between((x0, yL, z_bot), (x1, yL, z_top), p.web_r*0.8))
            solid = solid.union(cylinder_between((x1, yR, z_bot), (x0, yR, z_top), p.web_r*0.8))
        else:
            solid = solid.union(cylinder_between((x1, yL, z_bot), (x0, yL, z_top), p.web_r*0.8))
            solid = solid.union(cylinder_between((x0, yR, z_bot), (x1, yR, z_top), p.web_r*0.8))
    # end verticals
    solid = solid.union(cylinder_between((xs[-1], yL, z_bot), (xs[-1], yL, z_top), p.web_r*0.9))
    solid = solid.union(cylinder_between((xs[-1], yR, z_bot), (xs[-1], yR, z_top), p.web_r*0.9))

    # piers
    span = p.L / p.nspan
    for k in range(1, p.nspan):
        x = k*span - p.L/2
        solid = solid.union(_mk_pier(p.pier_H, p.pier_W, p.pier_D).translate((x, 0, 0)))
    return solid


def assemble_cable_stayed(p: BridgeParams) -> cq.Workplane:
    # 2 towers (at L/3, 2L/3) + fan cables + slab deck + simple box girder
    solid = _mk_deck(p.L, p.B, p.deck_th, p.z0)
    girder = _mk_box_girder(p.L, p.B*0.5, H=p.girder_H, t=max(0.04, p.box_t*0.8))
    solid = solid.union(girder.translate((-p.L/2, 0, p.z0 - p.girder_H/2)))

    x1 = -p.L/6
    x2 =  p.L/6
    twr1 = _mk_tower(p.tower_W, p.tower_D, p.tower_H).translate((x1, 0, 0))
    twr2 = _mk_tower(p.tower_W, p.tower_D, p.tower_H).translate((x2, 0, 0))
    solid = solid.union(twr1).union(twr2)

    # fan cables from tower top to deck edges
    z_top = p.tower_H
    anchors = [-p.B/2 + 0.6, p.B/2 - 0.6]
    n_anch = 8
    for a in anchors:
        for i in range(n_anch):
            # left fan to left half deck
            t = (i+1)/(n_anch+1)
            xd = -p.L/2 + t*(p.L/2 + x1)
            solid = solid.union(cylinder_between((x1, a, z_top), (xd, a, p.z0 + p.deck_th), p.cable_r))
            # right fan
            xd2 = x2 + t*(p.L/2 - x2)
            solid = solid.union(cylinder_between((x2, a, z_top), (xd2, a, p.z0 + p.deck_th), p.cable_r))

    # piers under towers
    for x in (x1, x2):
        solid = solid.union(_mk_pier(p.pier_H, p.pier_W*1.4, p.pier_D*1.2).translate((x, 0, 0)))
    return solid


def assemble_suspension(p: BridgeParams) -> cq.Workplane:
    # 2 towers (at L/4, 3L/4) + parabolic main cables + vertical hangers + deck + stiffening girder
    solid = _mk_deck(p.L, p.B, p.deck_th, p.z0)
    girder = _mk_I_girder(p.L, W=p.B*0.6, H=p.girder_H, tw=p.girder_web_t, tf=p.girder_fl_t)
    solid = solid.union(girder.translate((-p.L/2, 0, p.z0 - p.girder_H/2)))

    xL = -p.L/4
    xR =  p.L/4

    twL = _mk_tower(p.tower_W, p.tower_D, p.tower_H).translate((xL, 0, 0))
    twR = _mk_tower(p.tower_W, p.tower_D, p.tower_H).translate((xR, 0, 0))
    solid = solid.union(twL).union(twR)

    # main cables as polylines of cylinders on both sides
    anchors = [-p.B/2 + 0.6, p.B/2 - 0.6]
    for a in anchors:
        pts = []
        nseg = 24
        for i in range(nseg+1):
            t = i/nseg
            x = -p.L/2 + t*p.L
            # parabola between tower tops with sag at midspan
            z_tops = p.tower_H
            sag = p.cable_sag
            x0 = 0.0
            z = z_tops - 4*sag*((x - x0)**2 / (p.L**2))
            pts.append((x, a, z))
        # connect segments
        for i in range(nseg):
            solid = solid.union(cylinder_between(pts[i], pts[i+1], p.cable_r))
        # vertical hangers every two segments
        for i in range(2, nseg, 2):
            x, y, zc = pts[i]
            solid = solid.union(cylinder_between((x, y, zc), (x, y, p.z0 + p.deck_th), p.hanger_r))

    # piers under towers
    for x in (xL, xR):
        solid = solid.union(_mk_pier(p.pier_H, p.pier_W*1.4, p.pier_D*1.2).translate((x, 0, 0)))
    return solid

# Dispatcher
ASSEMBLERS = {
    "girder":        assemble_girder,
    "box":           assemble_box,
    "truss":         assemble_truss,
    "cable_stayed":  assemble_cable_stayed,
    "suspension":    assemble_suspension,
}


def assemble_bridge(p: BridgeParams) -> cq.Workplane:
    kind = p.kind
    if kind not in ASSEMBLERS:
        raise ValueError(f"unknown kind: {kind}")
    return ASSEMBLERS[kind](p)
