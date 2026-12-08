"""Mohenjo-daro layout: citadel (west), low channel zone, Lower Town grid (east), river (further east).

World: X = east, Y = north, Z = up, metres.  Floodplain z = 0.
Lower Town street level z = LT_Z (on mud-brick platform), citadel top z = CIT_Z.
"""
import math
import numpy as np
from dataclasses import dataclass, field

LT_Z = 6.5
CIT_Z = 13.0
LT_X0, LT_X1 = 0.0, 640.0
LT_Y0, LT_Y1 = -420.0, 420.0
CIT_X0, CIT_X1 = -430.0, -230.0
CIT_Y0, CIT_Y1 = -200.0, 200.0
RIVER_X = 1000.0      # west bank of the main channel

# main streets (centre, width)
NS_STREETS = [(70.0, 4.5), (232.0, 9.2), (418.0, 4.5), (575.0, 4.2)]    # First Street at x=232
EW_STREETS = [(-268.0, 4.2), (-118.0, 4.0), (32.0, 9.0), (178.0, 4.3), (310.0, 4.0)]  # East Street at y=32
FIRST_STREET_X = 232.0
EAST_STREET_Y = 32.0


@dataclass
class Rect:
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def w(self): return self.x1 - self.x0
    @property
    def h(self): return self.y1 - self.y0
    @property
    def cx(self): return (self.x0 + self.x1) / 2
    @property
    def cy(self): return (self.y0 + self.y1) / 2

    def dist(self, x, y):
        dx = max(self.x0 - x, 0, x - self.x1)
        dy = max(self.y0 - y, 0, y - self.y1)
        return math.hypot(dx, dy)


@dataclass
class House:
    r: Rect
    z: float
    seed: int
    t: float                 # exterior wall thickness
    court: Rect = None
    h1: float = 3.2          # ground floor roof top (relative)
    h2: float = 0.0          # upper storey roof top (relative), 0 = none
    upper_sides: tuple = ()  # which ring sides ('N','S','E','W') carry an upper storey
    door: tuple = None       # (side, offset_along, width)
    parapet: float = 0.0
    kind: str = 'house'      # house | wellcourt | shop | open
    tint: float = 0.0
    lanes: tuple = ()        # sides touching lanes
    streets: tuple = ()      # sides touching streets (with width)


@dataclass
class Layout:
    streets: list = field(default_factory=list)   # (Rect, width, kind)
    lanes: list = field(default_factory=list)     # Rect
    houses: list = field(default_factory=list)
    wells: list = field(default_factory=list)     # (x, y, r_in, public)
    blocks: list = field(default_factory=list)


def _street_rects():
    out = []
    for (x, w) in NS_STREETS:
        out.append((Rect(x - w / 2, LT_Y0, x + w / 2, LT_Y1), w, 'NS'))
    for (y, w) in EW_STREETS:
        out.append((Rect(LT_X0, y - w / 2, LT_X1, y + w / 2), w, 'EW'))
    return out


def _blocks():
    xs = [LT_X0 + 2.0] + sorted([v for x, w in NS_STREETS for v in (x - w / 2, x + w / 2)]) + [LT_X1 - 2.0]
    ys = [LT_Y0 + 2.0] + sorted([v for y, w in EW_STREETS for v in (y - w / 2, y + w / 2)]) + [LT_Y1 - 2.0]
    blocks = []
    for i in range(0, len(xs), 2):
        for j in range(0, len(ys), 2):
            blocks.append(Rect(xs[i], ys[j], xs[i + 1], ys[j + 1]))
    return blocks


def _subdivide(r, rng, lanes, plots, depth=0, lane_p=0.55):
    w, h = r.w, r.h
    area = w * h
    target = rng.uniform(260, 700)
    if (area < target and min(w, h) < 30) or min(w, h) < 11 or depth > 9:
        plots.append(r)
        return
    horiz = w >= h  # split across the longer side
    if abs(w - h) < 4:
        horiz = rng.random() < 0.5
    L = w if horiz else h
    s = L * rng.uniform(0.36, 0.64)
    lane = rng.random() < lane_p * (0.9 ** depth) and L > 24
    gap = rng.uniform(1.3, 2.4) if lane else 0.16
    if horiz:
        a = Rect(r.x0, r.y0, r.x0 + s - gap / 2, r.y1)
        b = Rect(r.x0 + s + gap / 2, r.y0, r.x1, r.y1)
        if lane:
            # dog-leg: lane may stop short of block edge (cul-de-sac)
            y0, y1 = r.y0, r.y1
            if rng.random() < 0.3:
                if rng.random() < 0.5:
                    y1 = r.y0 + h * rng.uniform(0.4, 0.8)
                else:
                    y0 = r.y1 - h * rng.uniform(0.4, 0.8)
            lanes.append(Rect(r.x0 + s - gap / 2, y0, r.x0 + s + gap / 2, y1))
    else:
        a = Rect(r.x0, r.y0, r.x1, r.y0 + s - gap / 2)
        b = Rect(r.x0, r.y0 + s + gap / 2, r.x1, r.y1)
        if lane:
            x0, x1 = r.x0, r.x1
            if rng.random() < 0.3:
                if rng.random() < 0.5:
                    x1 = r.x0 + w * rng.uniform(0.4, 0.8)
                else:
                    x0 = r.x1 - w * rng.uniform(0.4, 0.8)
            lanes.append(Rect(x0, r.y0 + s - gap / 2, x1, r.y0 + s + gap / 2))
    _subdivide(a, rng, lanes, plots, depth + 1, lane_p)
    _subdivide(b, rng, lanes, plots, depth + 1, lane_p)


def _touching(r, rects, tol=0.5):
    sides = []
    for q in rects:
        if abs(r.x0 - q.x1) < tol and min(r.y1, q.y1) - max(r.y0, q.y0) > 1.2:
            sides.append('W')
        if abs(r.x1 - q.x0) < tol and min(r.y1, q.y1) - max(r.y0, q.y0) > 1.2:
            sides.append('E')
        if abs(r.y0 - q.y1) < tol and min(r.x1, q.x1) - max(r.x0, q.x0) > 1.2:
            sides.append('S')
        if abs(r.y1 - q.y0) < tol and min(r.x1, q.x1) - max(r.x0, q.x0) > 1.2:
            sides.append('N')
    return tuple(sorted(set(sides)))


def make_layout(seed=7):
    rng = np.random.default_rng(seed)
    L = Layout()
    L.streets = _street_rects()
    L.blocks = _blocks()
    plots = []
    for b in L.blocks:
        _subdivide(b, rng, L.lanes, plots)
    street_r = [s[0] for s in L.streets]
    block_edges = []
    for b in L.blocks:  # treat block boundary as street side
        pass
    for i, p in enumerate(plots):
        hs = int(rng.integers(0, 2 ** 31 - 1))
        hr = np.random.default_rng(hs)
        # shrink a touch for the double party-wall gap
        r = Rect(p.x0 + 0.07, p.y0 + 0.07, p.x1 - 0.07, p.y1 - 0.07)
        lanes = _touching(r, L.lanes, tol=0.3)
        sts = _touching(r, street_r, tol=2.6)
        big = min(r.w, r.h)
        t = float(np.clip(0.55 + big * 0.028 + hr.normal(0, 0.08), 0.55, 1.4))
        h = House(r=r, z=LT_Z + hr.normal(0, 0.12), seed=hs, t=t, lanes=lanes, streets=sts)
        h.tint = float(hr.random())
        u = hr.random()
        if big < 7.5:
            h.kind = 'small'
        if u < 0.035 and big > 8:
            h.kind = 'wellcourt'
        if h.kind != 'wellcourt' and big > 9.5:
            rd = hr.uniform(3.0, 4.6)
            cx0, cy0 = r.x0 + rd + t * 0.5, r.y0 + rd + t * 0.5
            cx1, cy1 = r.x1 - rd - t * 0.5, r.y1 - rd - t * 0.5
            # asymmetric court
            sh = hr.uniform(-0.15, 0.15)
            if cx1 - cx0 > 3.0 and cy1 - cy0 > 3.0:
                ox = sh * (cx1 - cx0); oy = hr.uniform(-0.15, 0.15) * (cy1 - cy0)
                h.court = Rect(cx0 + max(0, ox), cy0 + max(0, oy), cx1 + min(0, ox), cy1 + min(0, oy))
        h.h1 = float(hr.uniform(3.0, 3.5))
        if h.kind != 'wellcourt' and hr.random() < 0.68:
            h.h2 = float(h.h1 + hr.uniform(2.8, 3.3))
            sides = ['N', 'S', 'E', 'W']
            hr.shuffle(sides)
            k = int(hr.integers(1, 5))
            h.upper_sides = tuple(sides[:k])
        h.parapet = float(hr.choice([0.0, 0.0, 0.18, 0.35, 0.55]))
        # door: prefer lane side, else a side street, never First/East Street if avoidable
        side = None
        if lanes:
            side = lanes[int(hr.integers(0, len(lanes)))]
        elif sts:
            side = sts[int(hr.integers(0, len(sts)))]
        if side:
            edge = r.w if side in ('N', 'S') else r.h
            dw = float(hr.choice([0.99, 1.02, 1.02, 1.08, 1.17]))
            # doorways often at the end of a wall
            off = float(hr.choice([t + 0.15, edge - t - 0.15 - dw, hr.uniform(t + 0.2, max(t + 0.3, edge - t - dw - 0.2))]))
            h.door = (side, max(0.3, min(off, edge - dw - 0.3)), dw)
        L.houses.append(h)
        # wells: ~1 per 3 houses, inside well-rooms or in wellcourts
        if h.kind == 'wellcourt':
            L.wells.append((r.cx, r.cy, float(hr.uniform(0.5, 0.62)), True))
        elif hr.random() < 0.33 and h.court is not None:
            wx = h.court.x0 + 0.9 if hr.random() < 0.5 else h.court.x1 - 0.9
            wy = h.court.y0 + 0.9 if hr.random() < 0.5 else h.court.y1 - 0.9
            L.wells.append((wx, wy, float(hr.uniform(0.45, 0.55)), False))
    return L


def houses_near(L, x, y, radius):
    return [h for h in L.houses if h.r.dist(x, y) < radius]
