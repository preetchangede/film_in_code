#!/usr/bin/env python3
"""SDF-sculpted animals: humped zebu ox (Bos indicus), water buffalo, pariah dog.  Faces -Y.  Output build/animals/*.npz"""
import os
import sys
import math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_humans import Prim, eval_sdf, polygonise, skin_weights

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'build', 'animals')


def quadruped(kind='zebu'):
    P = []
    add = lambda *a, **k: P.append(Prim(*a, **k))
    J = {}
    if kind == 'zebu':
        H = 1.32          # withers height (without hump)
        L = 1.55          # body length shoulder->pin
        body_r = (0.30, 0.78, 0.36)
        horn = True; hump = True
    elif kind == 'buffalo':
        H = 1.38; L = 1.65; body_r = (0.36, 0.84, 0.40); horn = True; hump = False
    else:  # dog
        H = 0.52; L = 0.62; body_r = (0.11, 0.32, 0.13); horn = False; hump = False
    s = H / 1.32
    zc = H - body_r[2] * 0.9
    # spine joints along y (front = -y)
    J['root'] = np.array([0, L * 0.38, zc + 0.05 * s])
    J['spine'] = np.array([0, 0.0, zc + 0.08 * s])
    J['chest'] = np.array([0, -L * 0.38, zc + 0.05 * s])
    J['neck'] = np.array([0, -L * 0.52, zc + 0.22 * s])
    J['head'] = np.array([0, -L * 0.66, zc + 0.26 * s]) if kind != 'buffalo' else np.array([0, -L * 0.66, zc + 0.12 * s])
    J['head_tip'] = J['head'] + (np.array([0, -0.22, -0.36]) * s if kind != 'dog' else np.array([0, -0.2, -0.04]) * s)
    J['tail'] = np.array([0, L * 0.55, zc + 0.12 * s]); J['tail_tip'] = np.array([0, L * 0.62, 0.35 * s])
    # barrel + chest + hindquarters
    add('ell', ((0, 0.0, zc), np.array(body_r)), 'spine', 0.08)
    add('ell', ((0, -L * 0.33, zc + 0.03 * s), np.array([body_r[0] * 0.95, 0.35 * s, body_r[2] * 1.02])), 'chest', 0.08)
    add('ell', ((0, L * 0.36, zc + 0.04 * s), np.array([body_r[0] * 0.92, 0.32 * s, body_r[2] * 0.95])), 'root', 0.08)
    if kind == 'dog':
        add('ell', ((0, 0.05, zc - 0.02), np.array([0.09, 0.2, 0.09])), 'spine', 0.05)
    if hump:
        add('ell', ((0, -L * 0.37, zc + body_r[2] + 0.04 * s), np.array([0.10, 0.15, 0.15]) * s), 'chest', 0.08)
        add('ell', ((0, -L * 0.31, zc + body_r[2] - 0.02 * s), np.array([0.12, 0.18, 0.10]) * s), 'chest', 0.08)
    # neck & dewlap
    add('cone', (J['chest'] + np.array([0, -0.12 * s, 0.02 * s]), J['head'] + np.array([0, 0.04, -0.02]) * s, 0.24 * s if kind != 'dog' else 0.07, 0.15 * s if kind != 'dog' else 0.05), 'neck', 0.08)
    if kind == 'zebu':
        # dewlap: thin pendulous sheet from throat to brisket
        add('ell', ((0, -L * 0.58, zc - 0.10 * s), np.array([0.032, 0.20, 0.25]) * s), 'neck', 0.05)
        add('ell', ((0, -L * 0.48, zc - 0.22 * s), np.array([0.04, 0.16, 0.18]) * s), 'chest', 0.05)
    # head (long face)
    hd = J['head']; tip = J['head_tip']
    add('cone', (hd, tip, 0.11 * s if kind != 'dog' else 0.055, 0.07 * s if kind != 'dog' else 0.028), 'head', 0.04)
    add('ell', (hd + np.array([0, -0.04, 0.03]) * s, np.array([0.12, 0.10, 0.12]) * s if kind != 'dog' else np.array([0.055, 0.06, 0.05])), 'head', 0.05)  # poll/forehead
    add('ell', (hd + (tip - hd) * 0.35 + np.array([0, 0.03, 0.0]) * s, np.array([0.09, 0.07, 0.10]) * s if kind != 'dog' else np.array([0.04, 0.04, 0.035])), 'head', 0.04)  # jaw
    add('ell', (tip + np.array([0, 0.015, 0.01]) * s, np.array([0.075, 0.06, 0.07]) * s if kind != 'dog' else np.array([0.028, 0.03, 0.028])), 'head', 0.03)  # muzzle
    for sx in (1, -1):
        # ears (zebu: drooping; dog: pricked)
        if kind == 'dog':
            add('cone', (hd + np.array([sx * 0.03, 0.01, 0.04]), hd + np.array([sx * 0.04, 0.02, 0.1]), 0.022, 0.004), 'head', 0.01)
        else:
            add('ell', (hd + np.array([sx * 0.15, 0.04, 0.0]) * s, np.array([0.08, 0.03, 0.035]) * s), 'head', 0.02)
        if horn:
            if kind == 'zebu':
                base = hd + np.array([sx * 0.07, 0.05, 0.10]) * s
                mid = base + np.array([sx * 0.08, 0.02, 0.12]) * s
                end = mid + np.array([sx * 0.02, 0.05, 0.12]) * s
                add('cone', (base, mid, 0.04 * s, 0.028 * s), 'head', 0.02)
                add('cone', (mid, end, 0.028 * s, 0.008 * s), 'head', 0.01)
            else:  # buffalo: wide backward sweeping crescent horns
                base = hd + np.array([sx * 0.08, 0.03, 0.08]) * s
                pts = [base]
                for k in range(1, 6):
                    a = k / 5
                    pts.append(base + np.array([sx * (0.32 * math.sin(a * 1.4)), 0.25 * a, 0.12 * math.sin(a * 2.6)]) * s)
                for k in range(5):
                    add('cone', (pts[k], pts[k + 1], 0.06 * s * (1 - k / 6), 0.06 * s * (1 - (k + 1) / 6) + 0.005), 'head', 0.02)
    # legs: shoulder/hip -> elbow/stifle -> knee/hock -> fetlock -> hoof
    leg_x = body_r[0] * 0.62
    for side, sx in (('L', 1), ('R', -1)):
        for end, yy, fore in (('F', -L * 0.36, True), ('H', L * 0.40, False)):
            top = np.array([sx * leg_x, yy, zc - 0.02 * s])
            if fore:
                j1 = top + np.array([0, -0.01, -0.42]) * s
                j2 = j1 + np.array([0, 0.01, -0.34]) * s
            else:
                j1 = top + np.array([0, -0.10, -0.36]) * s
                j2 = j1 + np.array([0, 0.10, -0.34]) * s
            j3 = np.array([sx * leg_x, j2[1] - 0.02 * s, 0.10 * s])
            j4 = j3 + np.array([0, -0.06, -0.10]) * s
            nm = f'{end}{side}'
            J[f'leg{nm}_0'] = top; J[f'leg{nm}_1'] = j1; J[f'leg{nm}_2'] = j2; J[f'leg{nm}_3'] = j3; J[f'leg{nm}_4'] = j4
            r0 = 0.13 * s if kind != 'dog' else 0.045
            # big muscle mass at the top of the limb (shoulder / thigh)
            add('ell', (top + np.array([sx * 0.02, 0.0, -0.10]) * s, np.array([0.11, 0.20 if fore else 0.24, 0.26]) * s if kind != 'dog' else np.array([0.04, 0.07, 0.09])), f'leg{nm}_a', 0.08)
            add('cone', (top, j1, r0, r0 * 0.62), f'leg{nm}_a', 0.07)
            add('cone', (j1, j2, r0 * 0.6, r0 * 0.36), f'leg{nm}_b', 0.04)
            add('cone', (j2, j3, r0 * 0.36, r0 * 0.33), f'leg{nm}_c', 0.025)
            add('ell', (j3 + np.array([0, -0.02, -0.04]) * s, np.array([r0 * 0.42, r0 * 0.5, 0.06 * s])), f'leg{nm}_d', 0.02)  # hoof
    # tail
    add('cone', (J['tail'], J['tail_tip'], 0.035 * s if kind != 'dog' else 0.02, 0.012 * s if kind != 'dog' else 0.006), 'tail', 0.02)
    bones = [('root', 'root', 'spine', None), ('spine', 'spine', 'chest', 'root'), ('chest', 'chest', 'neck', 'spine'),
             ('neck', 'neck', 'head', 'chest'), ('head', 'head', 'head_tip', 'neck'), ('tail', 'tail', 'tail_tip', 'root')]
    for side in ('L', 'R'):
        for end in ('F', 'H'):
            nm = f'{end}{side}'
            par = 'chest' if end == 'F' else 'root'
            bones += [(f'leg{nm}_a', f'leg{nm}_0', f'leg{nm}_1', par), (f'leg{nm}_b', f'leg{nm}_1', f'leg{nm}_2', f'leg{nm}_a'),
                      (f'leg{nm}_c', f'leg{nm}_2', f'leg{nm}_3', f'leg{nm}_b'), (f'leg{nm}_d', f'leg{nm}_3', f'leg{nm}_4', f'leg{nm}_c')]
    return P, J, bones


def build(kind, h=0.012):
    P, J, bones = quadruped(kind)
    if kind == 'dog':
        h = 0.005
    allp = np.concatenate([np.concatenate([p.bbox[0][None], p.bbox[1][None]]) for p in P])
    lo = allp.min(0) - 0.1; hi = allp.max(0) + 0.1
    D = eval_sdf(P, [], lo, hi, h)
    segs = {b: (J[hh], J[t], par) for b, hh, t, par in bones}
    names = [b[0] for b in bones]
    out = {}
    for tag, nf in (('hi', 50000), ('lo', 12000)):
        V, F = polygonise(D, lo, h, nf)
        W, lab = skin_weights(V, P, segs, names)
        out[f'{tag}_verts'] = V; out[f'{tag}_faces'] = F; out[f'{tag}_weights'] = W.astype(np.float16)
        print(kind, tag, len(V), len(F))
    out['bone_names'] = np.array(names)
    out['bone_heads'] = np.stack([segs[b][0] for b in names]).astype(np.float32)
    out['bone_tails'] = np.stack([segs[b][1] for b in names]).astype(np.float32)
    out['bone_parents'] = np.array([segs[b][2] or '' for b in names])
    jn = sorted(J.keys())
    out['joint_names'] = np.array(jn); out['joint_pos'] = np.stack([J[k] for k in jn]).astype(np.float32)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, kind + '.npz'), **out)


if __name__ == '__main__':
    for k in (sys.argv[1:] or ['zebu', 'buffalo', 'dog']):
        build(k)
