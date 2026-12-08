"""People at rest and at work on roof terraces and in courtyards, with simple looping work motions."""
import math
import numpy as np
import bpy
from mathutils import Quaternion, Euler
from . import people as P
from . import crowd as CR
from .houses import side_strip, side_height, SIDES
from .util import collection

# armature-space euler degrees (x: + rotates toward +Y = backward; front is -Y)
POSES = {
    'stand': {'upperarm_L': (0, 34, 0), 'upperarm_R': (0, -34, 0), 'forearm_L': (-12, 0, 0), 'forearm_R': (-12, 0, 0)},
    'kneel_sit': {'thigh_L': (-78, 0, -6), 'thigh_R': (-78, 0, 6), 'shin_L': (150, 0, 0), 'shin_R': (150, 0, 0),
                  'foot_L': (40, 0, 0), 'foot_R': (40, 0, 0), 'spine2': (-6, 0, 0),
                  'upperarm_L': (-25, 30, 0), 'upperarm_R': (-25, -30, 0), 'forearm_L': (-60, 0, 0), 'forearm_R': (-60, 0, 0)},
    'grind': {'thigh_L': (-20, 0, -4), 'thigh_R': (-20, 0, 4), 'shin_L': (100, 0, 0), 'shin_R': (100, 0, 0),
              'foot_L': (60, 0, 0), 'foot_R': (60, 0, 0), 'spine1': (-18, 0, 0), 'spine2': (-18, 0, 0), 'chest': (-8, 0, 0),
              'neck': (10, 0, 0), 'head': (12, 0, 0),
              'upperarm_L': (-65, 20, 0), 'upperarm_R': (-65, -20, 0), 'forearm_L': (-15, 0, 0), 'forearm_R': (-15, 0, 0)},
    'squat': {'thigh_L': (-105, 0, -14), 'thigh_R': (-105, 0, 14), 'shin_L': (140, 0, 0), 'shin_R': (140, 0, 0),
              'foot_L': (-10, 0, 0), 'foot_R': (-10, 0, 0), 'spine2': (-20, 0, 0), 'chest': (-10, 0, 0),
              'upperarm_L': (-50, 25, 0), 'upperarm_R': (-50, -25, 0), 'forearm_L': (-50, 0, 0), 'forearm_R': (-50, 0, 0)},
}
DROP = {'stand': 0.0, 'kneel_sit': -0.47, 'grind': -0.40, 'squat': -0.48}


def pose_person(ch, pose, f0, f1, loc, yaw, rng, work=None):
    """Key a pose with a looping work motion. work: None | 'grind' | 'breathe' | 'talk'."""
    s = float(ch.d['height']) / 1.7
    base = POSES[pose]
    w = P.FCWriter(ch.arm)
    period = rng.uniform(40, 56) if work == 'grind' else rng.uniform(90, 130)
    ph = rng.uniform(0, 6.28)
    step = 4
    for f in range(f0, f1 + 1, step):
        t = 2 * math.pi * (f - f0) / period + ph
        pose_f = {k: list(v) for k, v in base.items()}
        if work == 'grind':
            sw = math.sin(t)
            for k in ('spine1', 'spine2'):
                pose_f[k][0] += -6 * sw
            pose_f['upperarm_L'][0] += -12 * sw; pose_f['upperarm_R'][0] += -12 * sw
            pose_f['forearm_L'][0] += 10 * sw; pose_f['forearm_R'][0] += 10 * sw
        else:
            br = math.sin(t)
            pose_f.setdefault('chest', [0, 0, 0]); pose_f['chest'][0] += 1.2 * br
            pose_f.setdefault('head', [0, 0, 0]); pose_f['head'][2] += 10 * math.sin(t * 0.37 + 1.0)
            pose_f['head'][0] += 3 * math.sin(t * 0.21)
        for b, e in pose_f.items():
            w.setq(b, f, P.armature_delta(ch, b, P.qeuler(*e)))
    w.flush()
    ch.arm.location = (loc[0], loc[1], loc[2] + DROP[pose] * s)
    ch.arm.rotation_euler = (0, 0, yaw)


def populate_roofs(houses, cam, seed=0, n=50, f0=1, f1=400, coll=None, court_frac=0.45, near_radius=220.0):
    rng = np.random.default_rng(seed)
    coll = coll or collection('RoofPeople')
    spots = []
    for h in houses:
        if math.hypot(h.r.cx - cam[0], h.r.cy - cam[1]) > near_radius:
            continue
        sides = SIDES if h.court is not None else ('S',)
        for side in sides:
            sx0, sy0, sx1, sy1 = side_strip(h, side)
            if sx1 - sx0 < 2.0 or sy1 - sy0 < 2.0:
                continue
            hh = side_height(h, side) if h.court is not None else (h.h2 if h.upper_sides else h.h1)
            spots.append(('roof', h, (sx0 + 0.8, sy0 + 0.8, sx1 - 0.8, sy1 - 0.8), h.z + hh))
        if h.court is not None and h.court.w > 3 and h.court.h > 3:
            c = h.court
            spots.append(('court', h, (c.x0 + 0.7, c.y0 + 0.7, c.x1 - 0.7, c.y1 - 0.7), h.z))
    rng.shuffle(spots)
    roof_spots = [s for s in spots if s[0] == 'roof']
    court_spots = [s for s in spots if s[0] == 'court']
    chosen = court_spots[:int(n * court_frac)] + roof_spots[:n - int(n * court_frac)]
    people = []
    for i, (kind, h, (x0, y0, x1, y1), z) in enumerate(chosen):
        if x1 <= x0 or y1 <= y0:
            continue
        group = 1 if rng.random() < 0.6 else int(rng.integers(2, 4))
        cx, cy = rng.uniform(x0, x1), rng.uniform(y0, y1)
        for g in range(group):
            ch = CR.make_person(f'rp{seed}_{i}_{g}', rng, lod='lo', coll=coll)
            pose = rng.choice(['stand', 'kneel_sit', 'grind', 'squat', 'kneel_sit'] if kind == 'court' else ['stand', 'kneel_sit', 'squat', 'stand', 'grind'])
            if ch.body_kind == 'c1':
                pose = rng.choice(['stand', 'squat'])
            work = 'grind' if pose == 'grind' else 'breathe'
            ang = 2 * math.pi * g / group + rng.uniform(-0.4, 0.4)
            px = min(max(cx + 0.7 * math.cos(ang) * (group > 1), x0), x1)
            py = min(max(cy + 0.7 * math.sin(ang) * (group > 1), y0), y1)
            yaw = math.atan2(cy - py, cx - px) + math.pi / 2 if group > 1 else rng.uniform(0, 2 * math.pi)
            pose_person(ch, pose, f0, f1, (px, py, z), yaw, rng, work=work)
            people.append(ch)
            if pose == 'grind':
                _quern(ch, px, py, z, yaw, coll)
    print(f'[roofpeople] {len(people)} people placed')
    return people


def _quern(ch, x, y, z, yaw, coll):
    """Saddle quern (no rotary querns!) with a muller, in front of the kneeling grinder."""
    from .util import mesh_from_arrays, box_arrays
    from . import materials as M
    fx, fy = math.sin(yaw) * 0.0 - math.sin(yaw) * 0.55, -math.cos(yaw) * 0.55
    v, q = box_arrays((0, 0, 0.06), (0.32, 0.55, 0.12))
    v[:, 2] -= 0.03 * np.cos(v[:, 1] / 0.55 * math.pi) * (v[:, 2] > 0.06)
    o = mesh_from_arrays(ch.arm.name + '_quern', v, quads=q, coll=coll, materials=[M.simple('quern_stone', '7E776C', rough=0.8)])
    o.location = (x + fx, y + fy, z)
    o.rotation_euler = (0, 0, yaw)
