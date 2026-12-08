#!/usr/bin/env python3
"""Quick software preview (matplotlib, flat-shaded orthographic) of a human npz: front / side / back."""
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection


def draw(ax, V, F, view, color, light=np.array([0.4, -0.7, 0.6])):
    if view == 'front':
        P = V[:, [0, 2]]; depth = V[:, 1]; nview = np.array([0, -1, 0])
    elif view == 'side':
        P = V[:, [1, 2]] * np.array([-1, 1]); depth = -V[:, 0]; nview = np.array([1, 0, 0])
    else:
        P = V[:, [0, 2]] * np.array([-1, 1]); depth = -V[:, 1]; nview = np.array([0, 1, 0])
    tri = V[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    vis = n @ nview > 0
    d = depth[F].mean(1)
    order = np.argsort(d)[::-1]
    order = order[vis[order]]
    l = light / np.linalg.norm(light)
    shade = np.clip(n[order] @ l, 0, 1) * 0.75 + 0.25
    cols = np.clip(np.outer(shade, color), 0, 1)
    pc = PolyCollection(P[F[order]], facecolors=cols, edgecolors='none')
    ax.add_collection(pc)


def main(path, out, garments=None):
    d = np.load(path)
    fig, axs = plt.subplots(1, 3, figsize=(12, 7), dpi=110)
    for ax, view in zip(axs, ('front', 'side', 'back')):
        draw(ax, d['hi_verts'], d['hi_faces'], view, np.array([0.55, 0.36, 0.25]))
        for g in (garments or []):
            k = f'g_{g}_verts'
            if k in d:
                # draw garment slightly in front: reuse painter by merging
                pass
        ax.set_aspect('equal'); ax.autoscale(); ax.axis('off'); ax.set_title(view)
    if garments:
        for ax, view in zip(axs, ('front', 'side', 'back')):
            ax.cla()
            V = [d['hi_verts']]; F = [d['hi_faces']]; C = [np.tile([0.55, 0.36, 0.25], (len(d['hi_faces']), 1))]
            off = len(d['hi_verts'])
            for g, col in garments:
                gv = d[f'g_{g}_verts']; gf = d[f'g_{g}_faces'] + off
                V.append(gv); F.append(gf); C.append(np.tile(col, (len(gf), 1))); off += len(gv)
            Vc = np.concatenate(V); Fc = np.concatenate(F); Cc = np.concatenate(C)
            if view == 'front':
                P = Vc[:, [0, 2]]; depth = Vc[:, 1]; nv = np.array([0, -1, 0])
            elif view == 'side':
                P = Vc[:, [1, 2]] * np.array([-1, 1]); depth = -Vc[:, 0]; nv = np.array([1, 0, 0])
            else:
                P = Vc[:, [0, 2]] * np.array([-1, 1]); depth = -Vc[:, 1]; nv = np.array([0, 1, 0])
            tri = Vc[Fc]
            n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
            vis = (n @ nv) > 0
            dd = depth[Fc].mean(1); order = np.argsort(dd)[::-1]; order = order[vis[order]]
            l = np.array([0.4, -0.7, 0.6]); l /= np.linalg.norm(l)
            sh = np.clip(n[order] @ l, 0, 1) * 0.75 + 0.25
            ax.add_collection(PolyCollection(P[Fc[order]], facecolors=np.clip(Cc[order] * sh[:, None], 0, 1), edgecolors='none'))
            ax.set_aspect('equal'); ax.autoscale(); ax.axis('off'); ax.set_title(view)
    plt.tight_layout(); plt.savefig(out); print('saved', out)


if __name__ == '__main__':
    path, out = sys.argv[1], sys.argv[2]
    gs = []
    for g in sys.argv[3:]:
        name, col = g.split(':')
        gs.append((name, np.array([int(col[i:i + 2], 16) / 255 for i in (0, 2, 4)])))
    main(path, out, gs or None)
