"""Populate streets and roofs with townspeople: varied bodies, outfits, adornment, loads, speeds."""
import math
import numpy as np
import bpy
from . import people as P
from .util import collection

MEN = ['m1', 'm2', 'm3']
WOMEN = ['f1', 'f2']


def random_outfit(rng, body):
    if body.startswith('f'):
        skirt = rng.choice(['skirt_knee', 'skirt_ankle'] if body == 'f1' else ['skirt_ankle'])
        return ([(skirt, rng.choice(['indigo', 'natural', 'madder', 'indigo_pale', 'madder_dark', 'stripe'])),
                 ('shawl_upper', rng.choice(['natural', 'bleached', 'natural', 'madder', 'border']))],
                rng.choice(['woman', 'woman', 'woman_rich']), 'woman_bun', False)
    if body == 'c1':
        return ([('loincloth', 'natural')], 'child', 'bun', False)
    lower = rng.choice(['dhoti_knee', 'dhoti_knee', 'dhoti_shin'] + (['loincloth'] if body == 'm1' else []))
    out = [(lower, rng.choice(['natural', 'natural', 'coarse', 'bleached', 'madder', 'indigo']))]
    jew = 'plain'
    if rng.random() < 0.45:
        sh = rng.choice(['natural', 'bleached', 'madder', 'indigo', 'border', 'stripe'])
        if rng.random() < 0.06:
            sh = 'trefoil'; jew = 'elite'
        out.append(('shawl_left', sh))
    return out, jew, 'bun', True


def make_person(name, rng, lod='lo', body=None, coll=None, hair_particles=False):
    body = body or rng.choice(MEN + MEN + WOMEN + WOMEN + ['c1'])
    outfit, jew, hair, beard = random_outfit(rng, body)
    tones = ['8D5B3E', '7A4C33', '6E4430', '5A3A28', '7F5038']
    ch = P.make_character(name, body, lod=lod, outfit=outfit, seed=int(rng.integers(0, 1e6)), coll=coll, hair=hair,
                          beard=beard and rng.random() < 0.8, jewelry=jew, skin_tone=rng.choice(tones),
                          hair_particles=hair_particles)
    ch.body_kind = body
    return ch


def street_walkers(n, x0, x1, y, half_w, f0, f1, seed=0, cam_xy=None, hi_radius=14.0, coll=None, ground_z=0.0,
                   exclude_center=0.0):
    """n people walking along an E-W street, both directions, staying out of the cart track if exclude_center>0."""
    rng = np.random.default_rng(seed)
    coll = coll or collection('Crowd')
    people = []
    for i in range(n):
        dirn = rng.choice([-1, 1])
        lane = rng.uniform(-half_w + 0.8, half_w - 0.8)
        if exclude_center and abs(lane) < exclude_center:
            lane = math.copysign(exclude_center + rng.uniform(0, half_w - exclude_center - 0.8), lane if lane != 0 else 1)
        xs = rng.uniform(x0, x1)
        speed = rng.uniform(0.95, 1.4)
        lod = 'hi' if (cam_xy and math.hypot(xs - cam_xy[0], y + lane - cam_xy[1]) < hi_radius) else 'lo'
        ch = make_person(f'walker{seed}_{i}', rng, lod=lod, coll=coll, hair_particles=False)
        carry = None
        if ch.body_kind.startswith('f') and rng.random() < 0.45:
            carry = 'head'
        elif ch.body_kind.startswith('m') and rng.random() < 0.25:
            carry = 'shoulder'
        wob = rng.uniform(0, 6.28)
        def path(s, xs=xs, dirn=dirn, lane=lane, wob=wob):
            return (xs + dirn * s, y + lane + 0.15 * math.sin(s / 5.0 + wob))
        P.walk(ch, path, f0, f1, speed=speed, seed=int(rng.integers(0, 1e6)), carry=carry,
               ground_fn=lambda x, yy: ground_z, posture=rng.uniform(-2, 6) if ch.body_kind == 'm3' else rng.uniform(-2, 2))
        if carry == 'head':
            _head_pot(ch, rng, coll)
        elif carry == 'shoulder':
            _shoulder_load(ch, rng, coll)
        people.append(ch)
    bpy.context.scene.frame_set(f0)
    for ch in people:
        P.calibrate_pole(ch)
    return people


def _head_pot(ch, rng, coll):
    from . import props as PR
    d = ch.d
    hc = d['head_center']
    pot = PR.make_pot(ch.arm.name + '_hpot', rng.choice(['globular', 'jar']), h=rng.uniform(0.26, 0.36), seed=int(rng.integers(0, 9999)),
                      motif=rng.choice([None, 'bands']), coll=coll)
    # a cloth ring pad (torus) then the pot on top of the head
    pot.location = (hc[0], hc[1] + 0.01, hc[2] + 0.12 * float(d['height']) / 1.7)
    P._bone_parent(pot, ch.arm, 'head')


def _shoulder_load(ch, rng, coll):
    """A bundle or basket carried on the right shoulder."""
    from .street import make_basket
    J = {str(n): p for n, p in zip(ch.d['joint_names'], ch.d['joint_pos'])}
    b = make_basket(ch.arm.name + '_load', r=0.2, h=0.3, coll=coll)
    sh = J['shoulder_R']
    b.location = (sh[0] - 0.02, sh[1] + 0.02, sh[2] + 0.08)
    P._bone_parent(b, ch.arm, 'chest')
