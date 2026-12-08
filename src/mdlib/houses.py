"""Build courtyard houses from city.House records at three levels of detail.

LOD0: every exterior/court wall in real bricks (brickwork.wall), timber doors, chutes, pipes.
LOD1: walls as boxes with procedural brick shader, separate roof slabs, parapets, doors, timber galleries.
LOD2: four extruded strips (ring around the court) -- distant city.
"""
import math
import numpy as np
from .util import MeshAccum
from . import brickwork as bw


class BoxAcc:
    """Accumulates boxes (axis aligned, optional yaw) with per-loop UVs projected in metres."""

    def __init__(self):
        self.v = []; self.uv = []; self.n = 0; self.attr = []; self.cur = 0.0

    def box(self, x0, y0, z0, x1, y1, z1, a=None):
        if x1 - x0 < 1e-3 or y1 - y0 < 1e-3 or z1 - z0 < 1e-3:
            return
        self.v.append((x0, y0, z0, x1, y1, z1)); self.attr.append(self.cur if a is None else a)

    def build(self, name, mat, coll=None, ground_z=None):
        from .util import mesh_from_arrays
        if not self.v:
            return None
        B = np.array(self.v, np.float32)
        nb = len(B)
        x0, y0, z0, x1, y1, z1 = B.T
        corners = np.stack([
            np.stack([x0, y0, z0], -1), np.stack([x1, y0, z0], -1), np.stack([x1, y1, z0], -1), np.stack([x0, y1, z0], -1),
            np.stack([x0, y0, z1], -1), np.stack([x1, y0, z1], -1), np.stack([x1, y1, z1], -1), np.stack([x0, y1, z1], -1)], 1)
        q = np.array([[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]], np.int32)
        verts = corners.reshape(-1, 3)
        quads = (q[None] + (np.arange(nb) * 8)[:, None, None]).reshape(-1, 4)
        # uv per loop: project by face axis
        P = verts[quads]  # (F,4,3)
        axis = np.array([2, 2, 1, 0, 1, 0])  # normal axis per face of template
        ax = np.tile(axis, nb)
        uvs = np.empty((len(quads), 4, 2), np.float32)
        for a_, (i, j) in {0: (1, 2), 1: (0, 2), 2: (0, 1)}.items():
            m = ax == a_
            uvs[m, :, 0] = P[m][:, :, i]
            uvs[m, :, 1] = P[m][:, :, j]
        attr = np.repeat(np.array(self.attr, np.float32), 6)
        ob = mesh_from_arrays(name, verts, quads=quads, uvs=uvs.reshape(-1, 2), coll=coll,
                              face_attrs={'tint': attr}, materials=[mat])
        if ground_z is not None:
            ob['ground_z'] = float(ground_z)
        return ob


SIDES = ('S', 'N', 'W', 'E')


def side_strip(h, side):
    """Ring strip rectangle for a side (between exterior and court)."""
    r, c = h.r, h.court
    if c is None:
        return (r.x0, r.y0, r.x1, r.y1)
    return {'S': (r.x0, r.y0, r.x1, c.y0), 'N': (r.x0, c.y1, r.x1, r.y1),
            'W': (r.x0, c.y0, c.x0, c.y1), 'E': (c.x1, c.y0, r.x1, c.y1)}[side]


def side_height(h, side):
    if h.h2 and side in h.upper_sides:
        return h.h2
    return h.h1


def ext_wall_segment(h, side):
    """Exterior wall as (x0,y0,x1,y1) box footprint and its along-axis origin/length."""
    r, t = h.r, h.t
    if side == 'S':
        return (r.x0, r.y0, r.x1, r.y0 + t), 'x'
    if side == 'N':
        return (r.x0, r.y1 - t, r.x1, r.y1), 'x'
    if side == 'W':
        return (r.x0, r.y0 + t, r.x0 + t, r.y1 - t), 'y'
    return (r.x1 - t, r.y0 + t, r.x1, r.y1 - t), 'y'


def _wall_height_along(h, side):
    """Exterior walls rise to the max height of strips they bound."""
    if h.court is None:
        return max(h.h1, h.h2 if h.upper_sides else 0)
    hs = side_height(h, side)
    return hs


def build_lod1(h, acc_brick, acc_roof, acc_plaster, acc_wood, acc_dark, acc_mat, rng=None, door_open=None):
    rng = rng or np.random.default_rng(h.seed)
    z = h.z
    r = h.r
    roof_t = 0.24
    sides = SIDES
    for side in sides:
        (x0, y0, x1, y1), ax = ext_wall_segment(h, side)
        top = z + _wall_height_along(h, side) + (h.parapet if h.parapet else 0.0)
        if h.court is None and h.upper_sides:
            # partial upper storey: only part of the wall rises
            top = z + (h.h2 if side in h.upper_sides else h.h1) + h.parapet
        door = h.door if (h.door and h.door[0] == side) else None
        if door:
            _, off, dw = door
            dh = 2.25 + rng.uniform(-0.1, 0.2)
            a0 = (x0 if ax == 'x' else y0)
            if ax == 'x':
                acc_brick.box(x0, y0, z, x0 + off, y1, top)
                acc_brick.box(x0 + off + dw, y0, z, x1, y1, top)
                acc_brick.box(x0 + off, y0, z + dh, x0 + off + dw, y1, top)
                # lintel beam + door leaf (slightly recessed) + dark interior
                acc_wood.box(x0 + off - 0.12, y0 + 0.02, z + dh - 0.16, x0 + off + dw + 0.12, y1 - 0.02, z + dh)
                inner = y1 - 0.18 if side == 'S' else y0 + 0.08
                acc_dark.box(x0 + off, min(y0, y1) + 0.1, z, x0 + off + dw, max(y0, y1) - 0.1, z + dh)
                if door_open is False or (door_open is None and rng.random() < 0.6):
                    acc_wood.box(x0 + off + 0.02, inner, z + 0.02, x0 + off + dw - 0.02, inner + 0.1, z + dh - 0.17)
            else:
                acc_brick.box(x0, y0, z, x1, y0 + off, top)
                acc_brick.box(x0, y0 + off + dw, z, x1, y1, top)
                acc_brick.box(x0, y0 + off, z + dh, x1, y0 + off + dw, top)
                acc_wood.box(x0 + 0.02, y0 + off - 0.12, z + dh - 0.16, x1 - 0.02, y0 + off + dw + 0.12, z + dh)
                acc_dark.box(x0 + 0.1, y0 + off, z, x1 - 0.1, y0 + off + dw, z + dh)
                inner = x1 - 0.18 if side == 'W' else x0 + 0.08
                if door_open is False or (door_open is None and rng.random() < 0.6):
                    acc_wood.box(inner, y0 + off + 0.02, z + 0.02, inner + 0.1, y0 + off + dw - 0.02, z + dh - 0.17)
            # threshold step
            acc_brick.box(*( (x0 + off - 0.1, y0 - 0.35, z - 0.2, x0 + off + dw + 0.1, y0, z + 0.07) if side == 'S' else
                             (x0 + off - 0.1, y1, z - 0.2, x0 + off + dw + 0.1, y1 + 0.35, z + 0.07) if side == 'N' else
                             (x0 - 0.35, y0 + off - 0.1, z - 0.2, x0, y0 + off + dw + 0.1, z + 0.07) if side == 'W' else
                             (x1, y0 + off - 0.1, z - 0.2, x1 + 0.35, y0 + off + dw + 0.1, z + 0.07)))
        else:
            acc_brick.box(x0, y0, z, x1, y1, top)
        # rare small high windows on upper storeys (lattice -> dark)
        if h.h2 and side in h.upper_sides and rng.random() < 0.35:
            L = (x1 - x0) if ax == 'x' else (y1 - y0)
            for k in range(int(rng.integers(1, 3))):
                s = rng.uniform(1.0, max(1.1, L - 1.6))
                wz0 = z + h.h1 + 1.2
                if ax == 'x':
                    yy = y0 - 0.01 if side == 'S' else y1 - 0.06
                    acc_dark.box(x0 + s, yy, wz0, x0 + s + 0.55, yy + 0.07, wz0 + 0.45)
                else:
                    xx = x0 - 0.01 if side == 'W' else x1 - 0.06
                    acc_dark.box(xx, y0 + s, wz0, xx + 0.07, y0 + s + 0.55, wz0 + 0.45)
    # roofs over ring strips
    for side in (SIDES if h.court is not None else ('S',)):
        sx0, sy0, sx1, sy1 = side_strip(h, side)
        if h.court is None:
            hh = h.h1
            if h.upper_sides:
                # split: upper part on one half
                if 'N' in h.upper_sides or 'S' in h.upper_sides:
                    ym = (sy0 + sy1) / 2
                    up_n = 'N' in h.upper_sides
                    acc_roof.box(sx0 - 0.04, ym if up_n else sy0 - 0.04, z + h.h2 - roof_t, sx1 + 0.04, sy1 + 0.04 if up_n else ym, z + h.h2)
                    acc_roof.box(sx0 - 0.04, sy0 - 0.04 if up_n else ym, z + h.h1 - roof_t, sx1 + 0.04, ym if up_n else sy1 + 0.04, z + h.h1)
                    acc_brick.box(sx0 + 0.05, ym - 0.3, z + h.h1, sx1 - 0.05, ym + 0.3, z + h.h2 - roof_t)
                    continue
                hh = h.h2
            acc_roof.box(sx0 + 0.03, sy0 + 0.03, z + hh - roof_t, sx1 - 0.03, sy1 - 0.03, z + hh)
            continue
        hh = side_height(h, side)
        acc_roof.box(sx0 + 0.03, sy0 + 0.03, z + hh - roof_t, sx1 - 0.03, sy1 - 0.03, z + hh)
        # interior darkness under roof (rooms)
        acc_dark.box(sx0 + h.t, sy0 + h.t if side == 'S' else sy0, z, sx1 - h.t, sy1 - (h.t if side == 'N' else 0), z + hh - roof_t)
    if h.court is not None:
        c = h.court
        ct = 0.45
        # court walls (inner face of ring), with dark doorways to rooms
        for side in SIDES:
            hh = side_height(h, side)
            if side == 'S':
                seg = (c.x0, c.y0 - ct, c.x1, c.y0); L = c.w; ax = 'x'
            elif side == 'N':
                seg = (c.x0, c.y1, c.x1, c.y1 + ct); L = c.w; ax = 'x'
            elif side == 'W':
                seg = (c.x0 - ct, c.y0 - ct, c.x0, c.y1 + ct); L = c.h + 2 * ct; ax = 'y'
            else:
                seg = (c.x1, c.y0 - ct, c.x1 + ct, c.y1 + ct); L = c.h + 2 * ct; ax = 'y'
            x0, y0, x1, y1 = seg
            timber = h.h2 and side in h.upper_sides and (h.seed % 3 == 0)
            low_top = z + (h.h1 if timber else hh) - 0.24
            ndoor = int(rng.integers(1, 3)) if L > 3.5 else 1
            cuts = sorted(rng.uniform(0.4, max(0.5, L - 1.4), ndoor))
            prev = 0.0
            target = acc_plaster if (h.seed % 2 == 0) else acc_brick
            for s in cuts:
                if s < prev + 0.3:
                    continue
                if ax == 'x':
                    target.box(x0 + prev, y0, z, x0 + s, y1, low_top)
                    target.box(x0 + s, y0, z + 2.1, x0 + s + 1.0, y1, low_top)
                else:
                    target.box(x0, y0 + prev, z, x1, y0 + s, low_top)
                    target.box(x0, y0 + s, z + 2.1, x1, y0 + s + 1.0, low_top)
                prev = s + 1.0
            if ax == 'x':
                target.box(x0 + prev, y0, z, x1, y1, low_top)
            else:
                target.box(x0, y0 + prev, z, x1, y1, low_top)
            if timber:
                # upper storey on court side: timber frame + reed screens (gallery)
                zt0 = z + h.h1 - 0.24; zt1 = z + h.h2 - 0.24
                n = max(2, int(L / 1.6))
                for k in range(n + 1):
                    f = k / n
                    if ax == 'x':
                        px = x0 + f * (x1 - x0)
                        acc_wood.box(px - 0.08, y0, zt0, px + 0.08, y1, zt1)
                    else:
                        py = y0 + f * (y1 - y0)
                        acc_wood.box(x0, py - 0.08, zt0, x1, py + 0.08, zt1)
                if ax == 'x':
                    acc_mat.box(x0, (y0 + y1) / 2 - 0.02, zt0 + 0.9, x1, (y0 + y1) / 2 + 0.02, zt1 - 0.1)
                    acc_wood.box(x0, y0 - 0.05, zt0, x1, y1 + 0.05, zt0 + 0.12)
                else:
                    acc_mat.box((x0 + x1) / 2 - 0.02, y0, zt0 + 0.9, (x0 + x1) / 2 + 0.02, y1, zt1 - 0.1)
                    acc_wood.box(x0 - 0.05, y0, zt0, x1 + 0.05, y1, zt0 + 0.12)
            elif h.h2 and side in h.upper_sides:
                if ax == 'x':
                    acc_brick.box(x0, y0, low_top + 0.24 - (hh - h.h1) - 0.0 if False else z + h.h1, x1, y1, z + hh - 0.24)
                else:
                    acc_brick.box(x0, y0, z + h.h1, x1, y1, z + hh - 0.24)
        # step walls where strips of different heights meet (upper rooms' end walls)
        for side in ('W', 'E'):
            hs = side_height(h, side)
            for other in ('S', 'N'):
                ho = side_height(h, other)
                if abs(hs - ho) < 0.1:
                    continue
                sx0, sy0, sx1, sy1 = side_strip(h, side)
                yy = sy0 if other == 'S' else sy1
                acc_brick.box(sx0, yy - 0.25, z + min(hs, ho), sx1, yy + 0.25, z + max(hs, ho))
        # court floor: beaten earth (ground plane) or brick paving
        if (h.seed // 7) % 5 < 2:
            acc_brick.box(c.x0, c.y0, z, c.x1, c.y1, z + 0.06)
        # add awning mats sometimes
        if rng.random() < 0.35 and c.w > 3 and c.h > 3:
            ax0 = c.x0 + rng.uniform(0, c.w * 0.3); ay0 = c.y0 + rng.uniform(0, c.h * 0.3)
            aw = min(c.w - (ax0 - c.x0), rng.uniform(2.0, 3.5)); ah = min(c.h - (ay0 - c.y0), rng.uniform(1.8, 3.0))
            az = z + 2.3
            acc_mat.box(ax0, ay0, az, ax0 + aw, ay0 + ah, az + 0.03)
            for (px, py) in ((ax0, ay0), (ax0 + aw, ay0), (ax0, ay0 + ah), (ax0 + aw, ay0 + ah)):
                acc_wood.box(px - 0.04, py - 0.04, z, px + 0.04, py + 0.04, az)
    # parapets on roof edges
    if h.parapet > 0:
        pt = 0.22
        for side in SIDES:
            (x0, y0, x1, y1), ax = ext_wall_segment(h, side)
            # exterior walls already extend through parapet height: add a mud coping on top
            top = z + (_wall_height_along(h, side) if h.court is not None else (h.h2 if (h.upper_sides and side in h.upper_sides) else h.h1)) + h.parapet
            acc_roof.box(x0 + 0.01, y0 + 0.01, top, x1 - 0.01, y1 - 0.01, top + 0.025)


def build_lod2(h, acc_brick, acc_roof):
    z = h.z
    if h.court is None:
        hh = h.h2 if h.upper_sides else h.h1
        acc_brick.box(h.r.x0, h.r.y0, z, h.r.x1, h.r.y1, z + hh - 0.2)
        acc_roof.box(h.r.x0 - 0.04, h.r.y0 - 0.04, z + hh - 0.2, h.r.x1 + 0.04, h.r.y1 + 0.04, z + hh)
        return
    for side in SIDES:
        sx0, sy0, sx1, sy1 = side_strip(h, side)
        hh = side_height(h, side)
        acc_brick.box(sx0, sy0, z, sx1, sy1, z + hh - 0.2)
        acc_roof.box(sx0, sy0, z + hh - 0.2, sx1, sy1, z + hh)


def build_lod0(h, acc_bricks, acc_roof, acc_plaster, acc_wood, acc_dark, acc_mat, rng=None, door_open=None,
               worn=0.6, chutes=True, core_acc=None, cull=None):
    """Hero house: exterior walls in real bricks.  Court and roofs as LOD1 pieces."""
    rng = rng or np.random.default_rng(h.seed)
    z = h.z
    r, t = h.r, h.t
    for side in SIDES:
        (x0, y0, x1, y1), ax = ext_wall_segment(h, side)
        top_rel = (_wall_height_along(h, side) if h.court is not None else (h.h2 if (h.upper_sides and side in h.upper_sides) else h.h1)) + max(h.parapet, 0.14)
        if ax == 'x':
            p0 = (x0, (y0 + y1) / 2); p1 = (x1, (y0 + y1) / 2)
            if side == 'N':
                p0, p1 = p1, p0
        else:
            p0 = ((x0 + x1) / 2, y0); p1 = ((x0 + x1) / 2, y1)
            if side == 'W':
                p0, p1 = p1, p0
        Lw = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        openings = []
        door = h.door if (h.door and h.door[0] == side) else None
        dh = 2.25
        if door:
            _, off, dw = door
            # convert offset (from low coordinate) to along-wall from p0
            o = off if side in ('S', 'E') else Lw - off - dw
            openings.append((o, dw, -0.1, dh))
        if chutes and h.streets and side in h.streets and rng.random() < 0.8:
            o = rng.uniform(0.8, Lw - 1.2)
            openings.append((o, 0.2, 0.0, 0.45))
            # projecting chute: a gutter brick channel
            ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
            nx, ny = math.sin(ang), -math.cos(ang)   # outward normal (right of direction)
            cx = p0[0] + math.cos(ang) * (o + 0.1) + nx * (t / 2 + 0.12)
            cy = p0[1] + math.sin(ang) * (o + 0.1) + ny * (t / 2 + 0.12)
            acc_wood  # (chute bricks)
            from .brickwork import bricks_to_mesh, brick_rand_color
            C = np.array([[cx, cy, z + 0.03]]); S = np.array([[0.32, 0.2, 0.06]])
            bricks_to_mesh(acc_bricks, C, S, np.array([ang + math.pi / 2]), brick_rand_color(rng, 1), rng.random(1).astype(np.float32))
        bw.wall(acc_bricks, p0, p1, z - 0.3, top_rel + 0.3, t, openings=[(o_, w_, s_ + 0.3, hd_ + 0.3) for (o_, w_, s_, hd_) in openings],
                seed=h.seed % 100000 + ord(side) * 7, worn=worn, straw=0.2, core_acc=core_acc, cull=cull, inner=False,
                eye=(cull[4], cull[5]) if (cull is not None and len(cull) > 5) else None)
        if door:
            o = openings[0][0]
            ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
            ca, sa = math.cos(ang), math.sin(ang)
            nx, ny = sa, -ca
            # timber lintel
            mx = p0[0] + ca * (o + door[2] / 2); my = p0[1] + sa * (o + door[2] / 2)
            hw = door[2] / 2 + 0.15
            xs = sorted([mx - ca * hw - nx * t / 2, mx + ca * hw + nx * t / 2]); ys = sorted([my - sa * hw - ny * t / 2, my + sa * hw + ny * t / 2])
            acc_wood.box(xs[0], ys[0], z + dh - 0.01, xs[1], ys[1], z + dh + 0.17)
            # dark passage behind door
            inset = t * 0.5 + 0.6
            ix, iy = mx - nx * inset, my - ny * inset
            hx = abs(ca) * door[2] / 2 + abs(nx) * 0.6; hy = abs(sa) * door[2] / 2 + abs(ny) * 0.6
            acc_dark.box(ix - hx, iy - hy, z - 0.05, ix + hx, iy + hy, z + dh)
            # door leaf: open (swung inward against jamb) or shut
            leaf_open = door_open if door_open is not None else (rng.random() < 0.55)
            if not leaf_open:
                lx, ly = mx - nx * (t / 2 - 0.12), my - ny * (t / 2 - 0.12)
                hx = abs(ca) * (door[2] / 2 - 0.01) + abs(nx) * 0.045; hy = abs(sa) * (door[2] / 2 - 0.01) + abs(ny) * 0.045
                acc_wood.box(lx - hx, ly - hy, z + 0.01, lx + hx, ly + hy, z + dh - 0.02)
    # everything else as LOD1 minus exterior walls
    h2 = h
    _build_lod1_no_ext(h2, acc_roof, acc_plaster, acc_wood, acc_dark, acc_mat, rng)


def _build_lod1_no_ext(h, acc_roof, acc_plaster, acc_wood, acc_dark, acc_mat, rng):
    class Null:
        def box(self, *a, **k):
            pass
    tmp_brick = BoxAcc()
    # reuse LOD1 builder but discard exterior wall boxes by building into a scratch accumulator,
    # then keep only non-exterior pieces (court walls etc.) via a geometric filter.
    build_lod1(h, tmp_brick, acc_roof, acc_plaster, acc_wood, acc_dark, acc_mat, rng=rng, door_open=False)
    keep = []
    r = h.r
    for b in tmp_brick.v:
        x0, y0, z0, x1, y1, z1 = b
        on_ext = (abs(x0 - r.x0) < 1e-3 or abs(x1 - r.x1) < 1e-3 or abs(y0 - r.y0) < 1e-3 or abs(y1 - r.y1) < 1e-3) and \
                 ((x1 - x0) < h.t + 0.4 or (y1 - y0) < h.t + 0.4)
        if not on_ext and z0 > h.z - 0.25:
            keep.append(b)
    for b in keep:
        acc_plaster.box(*b)


def _outer_face(h, side):
    (x0, y0, x1, y1), ax = ext_wall_segment(h, side)
    if side == 'S':
        return ('x', x0, x1, y0, -1)
    if side == 'N':
        return ('x', x0, x1, y1, 1)
    if side == 'W':
        return ('y', y0, y1, x0, -1)
    return ('y', y0, y1, x1, 1)


def _top_for_side(h, side):
    if h.court is not None:
        return side_height(h, side)
    return h.h2 if (h.upper_sides and side in h.upper_sides) else h.h1


def street_facade(h, acc_wood, acc_terra, cloth_list, rng=None, sides=None):
    """Signature street-wall details: timber beam ends under the roof, projecting terracotta rain spouts,
    flanged terracotta downpipes (57 cm sections), and cloth hung over parapets to dry."""
    rng = rng or np.random.default_rng(h.seed + 17)
    sides = sides or h.streets
    for side in sides:
        ax, a0, a1, f, sgn = _outer_face(h, side)
        L = a1 - a0
        if L < 2.0:
            continue
        tops = [h.h1]
        if h.h2 and (side in h.upper_sides or h.court is None and h.upper_sides):
            tops.append(h.h2)
        def place(s, z, sx, sy, sz, out, acc):
            # s along wall, out: protrusion beyond face
            if ax == 'x':
                acc.box(a0 + s - sx / 2, f + (0 if sgn > 0 else -out), z, a0 + s + sx / 2, f + (out if sgn > 0 else 0), z + sz)
            else:
                acc.box(f + (0 if sgn > 0 else -out), a0 + s - sy / 2, z, f + (out if sgn > 0 else 0), a0 + s + sy / 2, z + sz)
        if rng.random() < 0.1:
            for tz in tops:
                zb = h.z + tz - 0.24 - 0.21 - rng.uniform(0.0, 0.06)
                sp = rng.uniform(0.75, 1.2)
                s = rng.uniform(0.3, sp)
                while s < L - 0.3:
                    if rng.random() < 0.8:
                        out = rng.uniform(0.005, 0.03)
                        sz = rng.uniform(0.15, 0.2)
                        place(s + rng.normal(0, 0.04), zb + rng.normal(0, 0.015), sz, sz, sz, out, acc_wood)
                    s += sp * rng.uniform(0.85, 1.15)
        # rain spouts at the roof edge
        s = rng.uniform(1.5, 4.0)
        while s < L - 1.0:
            zt = h.z + _top_for_side(h, side) - 0.12
            place(s, zt - 0.02, 0.24, 0.24, 0.13, rng.uniform(0.3, 0.45), acc_terra)
            s += rng.uniform(7.0, 13.0)
        # flanged terracotta downpipe from roof to the drain
        if rng.random() < 0.2:
            # pipe set in a vertical chase: only a sliver projects beyond the wall face
            s = rng.uniform(1.0, L - 1.0)
            ztop = h.z + _top_for_side(h, side) - 0.1
            seg = 0.57
            z = h.z + 0.25
            while z < ztop - 0.05:
                ln = min(seg, ztop - z)
                place(s, z, 0.19, 0.19, ln - 0.02, 0.035, acc_terra)
                place(s, z + ln - 0.045, 0.23, 0.23, 0.045, 0.055, acc_terra)   # flange
                z += ln
        # cloth hung over the parapet
        if rng.random() < 0.18:
            s = rng.uniform(1.0, max(1.1, L - 2.5))
            cloth_list.append((h, side, ax, a0 + s, f, sgn, h.z + _top_for_side(h, side) + h.parapet, rng.uniform(1.2, 2.2),
                               rng.uniform(0.7, 1.6), rng.choice(['madder', 'indigo', 'natural', 'natural', 'border', 'madder_dark'])))


def hanging_cloths(cloth_list, coll=None):
    """Build cloth sheets folded over wall tops: top part lies on the coping, the rest hangs with folds."""
    from .util import mesh_from_arrays
    from . import materials as M
    mats = {'madder': M.cloth('cloth_madder', col='A43A2D', dirt=0.2), 'indigo': M.cloth('cloth_indigo', col='2F3E66', dirt=0.2),
            'natural': M.cloth('cloth_natural', col='E6DECB', dirt=0.25), 'border': M.cloth('cloth_border', col='E6DECB', col2='A43A2D', pattern='border', dirt=0.2),
            'madder_dark': M.cloth('cloth_madder_dark', col='6B3A4A', dirt=0.2)}
    out = []
    for k, (h, side, ax, s, f, sgn, ztop, width, drop, key) in enumerate(cloth_list):
        rng = np.random.default_rng(h.seed + k)
        nu, nv = 18, 22
        u = np.linspace(-width / 2, width / 2, nu)
        v = np.linspace(-0.5, drop, nv)   # negative: lying on top toward the roof; positive: hanging
        U, V = np.meshgrid(u, v, indexing='ij')
        fold = 0.035 * np.sin(U * 9 + rng.uniform(0, 6)) * np.clip(V / drop, 0, 1) + 0.01 * np.sin(U * 23)
        # profile: on top (z = ztop+0.01, normal offset into wall) then over the edge and down the face
        n_off = np.where(V < 0, V, 0.025 + fold)          # offset outward from the face
        zz = np.where(V < 0, ztop + 0.02, ztop + 0.02 - V)
        hem = 0.04 * np.sin(U * 5 + 1.0)
        zz = np.where(V > drop - 0.05, zz + hem * 0.2, zz)
        if ax == 'x':
            X = s + U; Y = f + sgn * n_off; Z = zz
        else:
            X = f + sgn * n_off; Y = s + U; Z = zz
        P = np.stack([X, Y, Z], -1).reshape(-1, 3)
        Q = np.array([[i * nv + j, (i + 1) * nv + j, (i + 1) * nv + j + 1, i * nv + j + 1] for i in range(nu - 1) for j in range(nv - 1)])
        uv = np.stack([U.ravel(), V.ravel()], -1)
        ob = mesh_from_arrays(f'hungcloth{k}', P, quads=Q, uvs=uv[Q.ravel()], smooth=True, coll=coll, materials=[mats[key]])
        sol = ob.modifiers.new('sol', 'SOLIDIFY'); sol.thickness = 0.004
        out.append(ob)
    return out
