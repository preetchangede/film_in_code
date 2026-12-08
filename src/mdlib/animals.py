"""Zebu oxen, water buffalo, dogs: load SDF-sculpted meshes (build/animals/*.npz), rig, shade, walk (lateral
sequence gait), and the ox cart rig."""
import math
import os
import numpy as np
import bpy
from mathutils import Vector, Quaternion, Euler
from .util import link, hexcol, collection
from .nodes import NB, new_material
from . import people as P
from . import materials as M

ADIR = os.environ.get('MD_ANIMALS', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'build', 'animals'))


def hide_material(name, col, col2, spots=0.0):
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = new_material(name)
    nb = NB(m)
    g = nb.geometry()
    tc = nb.texcoord()
    op = tc.outputs['Object']
    big = nb.noise(op, scale=2.5, detail=4).outputs['Fac']
    hair = nb.noise(nb.vmath('MULTIPLY', op, (1.0, 6.0, 1.0)), scale=90.0, detail=2).outputs['Fac']
    c = nb.mix(nb.smooth(0.35, 0.75, big), hexcol(col2), hexcol(col))
    x, y, z = nb.separate(op)
    # darker lower legs, muzzle and hump shading (zebu)
    c = nb.mix(nb.mul(nb.sub(1.0, nb.smooth(0.2, 0.55, z)), 0.45), c, hexcol('5A5048'))
    c = nb.mix(nb.mul(hair, 0.12), c, hexcol('6E665C'), blend='MULTIPLY')
    dust = nb.noise(op, scale=6.0).outputs['Fac']
    c = nb.mix(nb.mul(nb.smooth(0.5, 0.8, dust), 0.3), c, hexcol('A8957A'))
    nb.output(nb.principled(base=c, rough=0.75, sheen=0.4, sheen_rough=0.6, sss=0.15, sss_radius=(1, 0.4, 0.3), sss_scale=0.02,
                            normal=nb.bump(hair, 0.15, 0.002), spec=0.3))
    return m


def make_animal(name, kind='zebu', lod='lo', coll=None, seed=0):
    coll = coll or collection('Animals')
    d = dict(np.load(os.path.join(ADIR, kind + '.npz')))
    arm = P.make_armature(name, d, coll)
    if kind == 'zebu':
        mat = hide_material('hide_zebu', 'DCD6CA', 'B9B2A4')
    elif kind == 'buffalo':
        mat = hide_material('hide_buffalo', '3A3532', '24211F')
    else:
        mat = hide_material('hide_dog', 'B08A5C', '8A6A44')
    V = d[f'{lod}_verts']; F = d[f'{lod}_faces']
    body = P._mesh(name + '_body', V, F, coll, [mat])
    P._assign_weights(body, [str(b) for b in d['bone_names']], d[f'{lod}_weights'])
    mo = body.modifiers.new('arm', 'ARMATURE'); mo.object = arm
    body.parent = arm
    ch = P.Character(arm, d, body, [], seed)
    return ch


def quad_walk(ch, path_fn, f0, f1, speed=1.0, fps=24, stride=0.75, seed=0, head_nod=1.0, ground_z=0.0):
    """FK lateral-sequence walk: LH 0, LF .25, RH .5, RF .75.  Body follows path_fn(s)->(x,y)."""
    rng = np.random.default_rng(seed)
    w = P.FCWriter(ch.arm)
    ow = P.FCWriter(ch.arm)
    cycle = 2 * stride
    ph0 = rng.uniform(0, 1)
    offs = {'HL': 0.0, 'FL': 0.25, 'HR': 0.5, 'FR': 0.75}
    for f in range(f0, f1 + 1):
        t = (f - f0) / fps
        s = speed * t
        ph = (s / cycle + ph0) % 1.0
        x, y = path_fn(s); x2, y2 = path_fn(s + 0.1)
        yaw = math.atan2(y2 - y, x2 - x) + math.pi / 2
        ow.set('location', 0, f, x); ow.set('location', 1, f, y); ow.set('location', 2, f, ground_z + 0.015 * math.cos(4 * math.pi * ph))
        ow.set('rotation_euler', 2, f, yaw)
        for key, off in offs.items():
            end, side = key[0], key[1]
            p = (ph + off) % 1.0
            # stance 0..0.65 (leg sweeps back), swing 0.65..1 (forward, flexed)
            if p < 0.65:
                sw = 18 - 36 * (p / 0.65)
                flex = 0.0
            else:
                u = (p - 0.65) / 0.35
                sw = -18 + 36 * (0.5 - 0.5 * math.cos(math.pi * u))
                flex = math.sin(math.pi * u)
            nm = f'leg{end}{side}'
            # rotation about armature X: positive pitches the leg forward (toward -Y)
            w.setq(f'{nm}_a', f, P.armature_delta(ch, f'{nm}_a', Quaternion((1, 0, 0), math.radians(-sw))))
            if end == 'F':
                w.setq(f'{nm}_b', f, P.armature_delta(ch, f'{nm}_b', Quaternion((1, 0, 0), math.radians(-flex * 55))))
                w.setq(f'{nm}_d', f, P.armature_delta(ch, f'{nm}_d', Quaternion((1, 0, 0), math.radians(flex * 40))))
            else:
                w.setq(f'{nm}_b', f, P.armature_delta(ch, f'{nm}_b', Quaternion((1, 0, 0), math.radians(flex * 45))))
                w.setq(f'{nm}_c', f, P.armature_delta(ch, f'{nm}_c', Quaternion((1, 0, 0), math.radians(-flex * 40))))
        nod = head_nod * 4 * math.sin(4 * math.pi * ph)
        w.setq('neck', f, P.armature_delta(ch, 'neck', Quaternion((1, 0, 0), math.radians(nod))))
        w.setq('tail', f, P.armature_delta(ch, 'tail', Quaternion((0, 1, 0), math.radians(8 * math.sin(2 * math.pi * ph * 0.5 + 1)))))
    w.flush(); ow.flush()


def ox_cart(path_fn, f0, f1, speed=0.9, fps=24, seed=0, coll=None, ground_z=0.0, driver=True):
    """Pair of zebu under a neck yoke pulling the solid-wheeled cart along path_fn (s = metres from start).
    The cart follows 3.4 m behind the yoke; wheels rotate with distance."""
    from . import props as PR
    coll = coll or collection('Cart')
    cart, wheels, R = PR.make_cart('cart', coll=coll, seed=seed)
    oxen = []
    for k, dx in enumerate((-0.62, 0.62)):
        ox = make_animal(f'ox{k}', 'zebu', lod='hi', coll=coll, seed=seed + k)
        def pf(s, dx=dx):
            x, y = path_fn(s + 0.0); x2, y2 = path_fn(s + 0.1)
            hd = math.atan2(y2 - y, x2 - x)
            # lateral offset (left/right of heading)
            return (x + dx * math.cos(hd + math.pi / 2), y + dx * math.sin(hd + math.pi / 2))
        quad_walk(ox, pf, f0, f1, speed=speed, fps=fps, stride=0.72, seed=seed + 11 * k, ground_z=ground_z)
        oxen.append(ox)
    # cart: pole/yoke at the oxen's neck (yoke at local y=-3.05), axle 3.4 m behind the oxen's shoulders
    cw = P.FCWriter(cart)
    wl = [P.FCWriter(w_) for w_ in wheels]
    for f in range(f0, f1 + 1):
        s = speed * (f - f0) / fps
        sa = s - 2.6   # axle position along path
        x, y = path_fn(sa); x2, y2 = path_fn(sa + 0.1)
        hd = math.atan2(y2 - y, x2 - x)
        cw.set('location', 0, f, x); cw.set('location', 1, f, y); cw.set('location', 2, f, ground_z + 0.008 * math.sin(s * 7.3))
        cw.set('rotation_euler', 2, f, hd + math.pi / 2)
        cw.set('rotation_euler', 1, f, 0.012 * math.sin(s * 3.1))
        for wr in wl:
            wr.set('rotation_euler', 0, f, -sa / R)
    cw.flush(); [x.flush() for x in wl]
    return cart, oxen
