"""Assemble the city at shot-dependent levels of detail."""
import math
import numpy as np
import bpy
from . import city as C
from . import houses as H
from . import brickwork as bw
from . import materials as M
from .util import MeshAccum, collection, hexcol


def _dist_to_points(h, pts):
    return min(h.r.dist(x, y) for (x, y) in pts)


def frustum_filter(cam_loc, cam_dir, fov_deg, margin=15.0):
    """Return predicate(house) -> bool, True if roughly within the horizontal view cone."""
    cx, cy = cam_loc[0], cam_loc[1]
    dx, dy = cam_dir[0], cam_dir[1]
    n = math.hypot(dx, dy) or 1.0
    dx, dy = dx / n, dy / n
    half = math.radians(fov_deg / 2 + margin)

    def ok(h):
        hx, hy = h.r.cx - cx, h.r.cy - cy
        d = math.hypot(hx, hy)
        if d < 40:
            return True
        ang = math.acos(max(-1, min(1, (hx * dx + hy * dy) / d)))
        rad = math.hypot(h.r.w, h.r.h) / 2
        return ang < half + math.atan2(rad, d)
    return ok


def build_city(layout, focus=((232.0, 32.0),), r0=0.0, r1=120.0, r2=5000.0, visible=None, coll=None,
               door_open=None, clutter_radius=0.0, seed=1, cull=None, facade_radius=80.0):
    """cull: (x, y, z, radius) world sphere where geometric bricks are kept (LOD0 houses)."""
    """r0: LOD0 radius (bricks), r1: LOD1 radius, r2: LOD2 radius.  visible: predicate(house)."""
    coll = coll or collection('City')
    brick_shader = M.brick_procedural('brick_proc', plaster=0.0)
    court_plaster = M.mud_plaster('court_plaster', col='B8A385', dark='94805F')
    roof_mat = M.mud_plaster('roof_mud', col='BDA88A', dark='9C8566')
    dark_mat = M.simple('interior_dark', '2A221C', rough=0.95)
    wood_mat = M.wood('timber', col='5E4430', col2='7A5A3C', weathered=0.35)
    mat_mat = M.reed_mat('reedmat')
    brick_geo_mat = M.brick_mesh('brick_geo')
    A = {k: H.BoxAcc() for k in ('brick', 'roof', 'plaster', 'wood', 'dark', 'mat', 'brick2', 'roof2', 'terra')}
    cloths = []
    geo = MeshAccum()
    counts = [0, 0, 0]
    rng = np.random.default_rng(seed)
    hero = []
    for h in layout.houses:
        if visible is not None and not visible(h):
            continue
        d = _dist_to_points(h, focus)
        for acc_ in A.values():
            acc_.cur = h.tint
        if d < r0:
            H.build_lod0(h, geo, A['roof'], A['plaster'], A['wood'], A['dark'], A['mat'], door_open=door_open,
                         core_acc=A['brick'], cull=cull)
            counts[0] += 1
            hero.append(h)
            H.street_facade(h, A['wood'], A['terra'], cloths)
        elif d < r1:
            H.build_lod1(h, A['brick'], A['roof'], A['plaster'], A['wood'], A['dark'], A['mat'], door_open=door_open)
            counts[1] += 1
            if d < facade_radius:
                H.street_facade(h, A['wood'], A['terra'], cloths)
        elif d < r2:
            H.build_lod2(h, A['brick2'], A['roof2'])
            counts[2] += 1
    print(f'[world] houses LOD0={counts[0]} LOD1={counts[1]} LOD2={counts[2]}')
    objs = {}
    mats = {'brick': brick_shader, 'roof': roof_mat, 'plaster': court_plaster, 'wood': wood_mat,
            'dark': dark_mat, 'mat': mat_mat, 'brick2': brick_shader, 'roof2': roof_mat,
            'terra': M.terracotta('terracotta_fixture', slip='A86A4E', body='B98264', burnish=0.75)}
    if cloths:
        H.hanging_cloths(cloths, coll=coll)
    for k, acc in A.items():
        ob = acc.build('city_' + k, mats[k], coll=coll, ground_z=C.LT_Z)
        if ob:
            objs[k] = ob
    if geo.nv:
        bw.finalize_tris(geo)
        ob = geo.build('city_bricks', coll=coll, materials=[brick_geo_mat])
        ob['ground_z'] = C.LT_Z
        objs['bricks'] = ob
    return objs, hero


def build_wells(layout, focus, radius, coll=None, public_grooves=True):
    acc = MeshAccum()
    n = 0
    for (x, y, r, public) in layout.wells:
        if min(math.hypot(x - fx, y - fy) for fx, fy in focus) > radius:
            continue
        seed = int(abs(x * 31 + y * 17)) % 100000
        rng = np.random.default_rng(seed)
        bw.well_shaft(acc, x, y, C.LT_Z - bw.COURSE, r, 3.0, seed=seed)
        grooves = []
        if public:
            for k in range(int(rng.integers(4, 9))):
                grooves.append((rng.uniform(0, 6.283), rng.uniform(0.008, 0.035), rng.uniform(0.03, 0.06)))
        bw.well_coping_grooved(acc, x, y, C.LT_Z - bw.COURSE + 0.002, r, grooves, seed=seed + 1)
        bw.flat_paving(acc, x - r - 1.2, y - r - 1.2, x + r + 1.2, y + r + 1.2, C.LT_Z + 0.01, seed=seed + 2)
        n += 1
    if n:
        bw.finalize_tris(acc)
        ob = acc.build('wells', coll=coll, materials=[M.brick_mesh('brick_geo')])
        ob['ground_z'] = C.LT_Z
        print('[world] wells', n)
        return ob
    return None


def build_drains(layout, focus, radius, coll=None):
    """Brick-covered drains along both sides of streets near focus points."""
    acc = MeshAccum()
    n = 0
    for (r, w, kind) in layout.streets:
        for side in (-1, 1):
            if kind == 'NS':
                x = r.cx + side * (w / 2 - 0.6)
                for (fx, fy) in focus:
                    if abs(fx - x) < radius:
                        y0 = max(r.y0, fy - radius); y1 = min(r.y1, fy + radius)
                        if y1 > y0:
                            bw.drain(acc, (x, y0), (x, y1), C.LT_Z + 0.03, seed=int(x * 7 + y0) % 9999,
                                     open_segments=[(5.0, 5.6)])
                            n += 1
            else:
                y = r.cy + side * (w / 2 - 0.6)
                for (fx, fy) in focus:
                    if abs(fy - y) < radius:
                        x0 = max(r.x0, fx - radius); x1 = min(r.x1, fx + radius)
                        if x1 > x0:
                            bw.drain(acc, (x0, y), (x1, y), C.LT_Z + 0.03, seed=int(y * 7 + x0) % 9999)
                            n += 1
    if n:
        bw.finalize_tris(acc)
        ob = acc.build('drains', coll=coll, materials=[M.brick_mesh('brick_geo')])
        ob['ground_z'] = C.LT_Z
        return ob
    return None


def citadel_massing(coll=None, exclude=()):
    """Monumental citadel buildings as LOD1 boxes (Great Bath complex, Great Hall, College, Pillared Hall,
    granary-like blocks, and dense courtyard buildings).  Detailed Great Bath lives in greatbath.py."""
    coll = coll or collection('Citadel')
    z = C.CIT_Z
    A = {k: H.BoxAcc() for k in ('brick', 'roof', 'wood', 'dark', 'mat')}
    b, rf, wd, dk = A['brick'], A['roof'], A['wood'], A['dark']
    # Great Bath complex ~55 x 33 m, centred at (-330, 60)
    gbx, gby = -330.0, 60.0
    ox0, oy0, ox1, oy1 = gbx - 16.5, gby - 27.5, gbx + 16.5, gby + 27.5
    # outer walls (2 m thick, ~4.5 m high), rooms ring roofed, open court with tank
    for (x0, y0, x1, y1) in ((ox0, oy0, ox1, oy0 + 2), (ox0, oy1 - 2, ox1, oy1), (ox0, oy0, ox0 + 2, oy1), (ox1 - 2, oy0, ox1, oy1)):
        b.box(x0, y0, z, x1, y1, z + 4.6)
    # east rooms range and north range roofs
    rf.box(ox1 - 8, oy0 + 2, z + 4.3, ox1 - 2, oy1 - 2, z + 4.6)
    rf.box(ox0 + 2, oy1 - 7, z + 4.3, ox1 - 8, oy1 - 2, z + 4.6)
    rf.box(ox0 + 2, oy0 + 2, z + 4.3, ox0 + 7, oy1 - 7, z + 4.6)
    rf.box(ox0 + 7, oy0 + 2, z + 4.3, ox1 - 8, oy0 + 6, z + 4.6)
    # Great Hall podium west of the bath: 46 x 23 m podium (~5 m), timber hall on top
    hx0, hy0 = gbx - 16.5 - 12 - 46, gby - 11.5
    b.box(hx0, hy0, z - 1.0, hx0 + 46, hy0 + 23, z + 5.0)
    for i in range(6):
        for j in range(3):
            pass
    for k in range(9):
        x = hx0 + 2 + k * 5.25
        wd.box(x - 0.18, hy0 + 1, z + 5.0, x + 0.18, hy0 + 22, z + 9.2)
    rf.box(hx0 - 0.5, hy0 - 0.5, z + 9.2, hx0 + 46.5, hy0 + 23.5, z + 9.6)
    dk.box(hx0 + 1, hy0 + 1, z + 5.0, hx0 + 45, hy0 + 22, z + 9.0)
    # College (70 x 24) NE of the Bath across Main Street
    cx0, cy0 = gbx + 22, gby + 20
    b.box(cx0, cy0, z, cx0 + 70, cy0 + 24, z + 7.2)
    rf.box(cx0 - 0.1, cy0 - 0.1, z + 7.2, cx0 + 70.1, cy0 + 24.1, z + 7.5)
    # Pillared hall at south end (27 m square, 20 piers)
    px0, py0 = -350.0, -175.0
    b.box(px0, py0, z, px0 + 27.4, py0 + 1.2, z + 5); b.box(px0, py0 + 26.2, z, px0 + 27.4, py0 + 27.4, z + 5)
    b.box(px0, py0, z, px0 + 1.2, py0 + 27.4, z + 5); b.box(px0 + 26.2, py0, z, px0 + 27.4, py0 + 27.4, z + 5)
    rf.box(px0, py0, z + 5, px0 + 27.4, py0 + 27.4, z + 5.3)
    # dense buildings over the rest of the citadel (avoid the Bath/Hall/College footprints)
    rng = np.random.default_rng(11)
    occupied = [(ox0 - 3, oy0 - 3, ox1 + 3, oy1 + 3), (hx0 - 3, hy0 - 3, hx0 + 49, hy0 + 26),
                (cx0 - 3, cy0 - 3, cx0 + 73, cy0 + 27), (px0 - 3, py0 - 3, px0 + 30, py0 + 30),
                (gbx - 40, gby - 70, gbx + 40, gby - 34)] + list(exclude)  # open court where later stupa stands
    for k in range(260):
        w = rng.uniform(9, 26); hgt = rng.uniform(8, 24)
        x0 = rng.uniform(C.CIT_X0 + 9, C.CIT_X1 - 9 - w); y0 = rng.uniform(C.CIT_Y0 + 9, C.CIT_Y1 - 9 - hgt)
        bx = (x0 - 2, y0 - 2, x0 + w + 2, y0 + hgt + 2)
        if any(not (bx[2] < o[0] or bx[0] > o[2] or bx[3] < o[1] or bx[1] > o[3]) for o in occupied):
            continue
        occupied.append(bx)
        hh = rng.uniform(3.3, 7.0)
        if w > 11 and hgt > 11:
            t = 3.5
            for (a0, b0, a1, b1) in ((x0, y0, x0 + w, y0 + t), (x0, y0 + hgt - t, x0 + w, y0 + hgt), (x0, y0, x0 + t, y0 + hgt), (x0 + w - t, y0, x0 + w, y0 + hgt)):
                b.box(a0, b0, z, a1, b1, z + hh - 0.25)
                rf.box(a0, b0, z + hh - 0.25, a1, b1, z + hh)
        else:
            b.box(x0, y0, z, x0 + w, y0 + hgt, z + hh - 0.25)
            rf.box(x0, y0, z + hh - 0.25, x0 + w, y0 + hgt, z + hh)
    mats = {'brick': M.brick_procedural('brick_proc'), 'roof': M.mud_plaster('roof_mud', col='BDA88A', dark='9C8566'),
            'wood': M.wood('timber', col='5E4430', col2='7A5A3C', weathered=0.35), 'dark': M.simple('interior_dark', '2A221C', rough=0.95),
            'mat': M.reed_mat('reedmat')}
    out = {}
    for k, acc in A.items():
        ob = acc.build('cit_' + k, mats[k], coll=coll, ground_z=C.CIT_Z)
        if ob:
            out[k] = ob
    return out
