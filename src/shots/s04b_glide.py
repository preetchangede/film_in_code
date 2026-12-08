"""S04b - Over the rooftops.  Morning, sun ESE low.  A slow aerial glide ~28 m above the Lower Town heading
ENE: courtyards opening below, flat mud roofs with their clutter, people at work on roofs and in courts,
hearth smoke rising into the sun, the grid of streets running off into the haze toward the river."""
import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import bpy
import numpy as np
from mdlib import util, city as C, world as W, terrain as T, atmos as A, render as R, shot as S
from mdlib import dress as D, vegetation as VG, materials as M, edge as E

SHOT = 's04b_glide'
a = S.args()
util.reset_scene()
L = C.make_layout(7)
SUN_AZ, SUN_EL = 110.0, 13.0
F0, F1 = 1, 240
P0 = (300.0, -105.0, C.LT_Z + 29.0); P1 = (352.0, -82.0, C.LT_Z + 27.0)
d = np.array([math.sin(math.radians(68)), math.cos(math.radians(68))])
T0 = (P0[0] + d[0] * 120, P0[1] + d[1] * 120, C.LT_Z - 6.0)
T1 = (P1[0] + d[0] * 120, P1[1] + d[1] * 120, C.LT_Z - 6.0)
cam = R.camera(lens=28.0, loc=P0, target=T0)
R.key_camera_path(cam, [(F0, P0, T0), (F1, P1, T1)], ease='EASE_IN_OUT')
R.handheld(cam, amount=0.35, seed=8, freq=0.3)

def vis(h):
    dx, dy = h.r.cx - P0[0], h.r.cy - P0[1]
    dist = math.hypot(dx, dy)
    if dist < 40:
        return True
    ang = math.degrees(math.atan2(dx, dy)) - 68.0
    return abs((ang + 180) % 360 - 180) < 50
W.build_city(L, focus=[(P0[0] + 50, P0[1] + 25), (P1[0] + 50, P1[1] + 25)], r0=0, r1=320, r2=6000, visible=vis)
W.citadel_massing()
T.build_ground(fine=6.0)
T.build_water()
T.build_platforms(lower_town=False)
E.build_fringe(sides=('E', 'S'))
near = [h for h in L.houses if vis(h) and h.r.dist(P1[0] + 60, P1[1] + 30) < 260]
D.dress_roofs(L, near, density=1.0)
_, court_trees = D.dress_courts(L, near, tree_prob=0.08)
tc, idx = VG.tree_protos({'babul': 2, 'tamarisk': 2, 'pipal': 2, 'palm': 2}, seed=13)
D.plant_trees(court_trees, tc, idx, {'pipal': 0.35, 'babul': 0.25, 'palm': 0.25, 'tamarisk': 0.15}, seed=5, scale=(0.6, 0.9), name='court_trees')
pts = D.landscape_tree_points(n_river=1200, n_fields=420)
ang = np.degrees(np.arctan2(pts[:, 0] - P0[0], pts[:, 1] - P0[1])) - 68.0
pts = pts[np.abs((ang + 180) % 360 - 180) < 55]
D.plant_trees(pts, tc, idx, {'babul': 0.45, 'tamarisk': 0.4, 'pipal': 0.05, 'palm': 0.1}, seed=2)

rng = np.random.default_rng(14)
courts = [h for h in near if h.court is not None]
rng.shuffle(courts)
for i, h in enumerate(courts[:40]):
    A.smoke_plume(f'smoke{i}', h.court.cx + rng.normal(0, 1), h.court.cy + rng.normal(0, 1), h.z, height=rng.uniform(14, 30), radius=0.4,
                  spread=rng.uniform(3, 6), density=rng.uniform(0.35, 0.75), lean=(-rng.uniform(1, 5), rng.uniform(3, 9)), seed=i)

from mdlib import roofpeople as RP
RP.populate_roofs(near, P0, seed=4, n=60)

A.setup_sky(azimuth=SUN_AZ, elevation=SUN_EL, strength=0.5, sun_disc=True, sun_intensity=0.05, sun_strength=5.2,
            sun_color=(1.0, 0.84, 0.66), dust=2.2, haze_density=0.00005, haze_color=(0.95, 0.87, 0.76), haze_aniso=0.7,
            haze_top=180.0)
R.setup_render(samples=160, exposure=-0.8, bounces=(3, 3, 4, 1), look='AgX - High Contrast')
R.compositor(glare=0.3, glare_threshold=1.0, vignette=0.25)
S.render(SHOT, a, f'{F0}-{F1}')
