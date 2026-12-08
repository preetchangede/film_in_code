"""S04 - First light over the Lower Town.  Sunrise, mid-February (sun az ~106 deg, el ~6 deg).
The crane rises behind the citadel's eastern mud-brick wall, past a watchman's silhouette, and reveals the
whole Lower Town backlit: rim-lit parapets, long shadows toward the lens, hearth smoke glowing in the
low sun, the Indus glinting beyond the fields."""
import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import bpy
import numpy as np
from mdlib import util, city as C, world as W, terrain as T, atmos as A, render as R, shot as S
from mdlib import dress as D, vegetation as VG, materials as M, people as P

SHOT = 's04_reveal'
a = S.args()
util.reset_scene()
L = C.make_layout(7)
SUN_AZ, SUN_EL = 106.0, 6.5

F0, F1 = 1, 312
P0 = (-246.0, -31.0, 15.6); T0 = (380.0, -48.0, 14.0)
PM = (-243.0, -32.0, 22.0); TM = (400.0, -52.0, 6.0)
P1 = (-240.0, -33.0, 34.0); T1 = (420.0, -58.0, -6.0)
cam = R.camera(lens=32.0, loc=P0, target=T0)
R.key_camera_path(cam, [(F0, P0, T0), (int(F1 * 0.5), PM, TM), (F1, P1, T1)])

def vis(h):
    dx, dy = h.r.cx - P1[0], h.r.cy - P1[1]
    ang = math.degrees(math.atan2(dy, dx)) - math.degrees(math.atan2(T1[1] - P1[1], T1[0] - P1[0]))
    return abs((ang + 180) % 360 - 180) < 42
focus = [(60.0, -40.0), (120.0, -40.0)]
W.build_city(L, focus=focus, r0=0, r1=300, r2=6000, visible=vis)
W.citadel_massing(exclude=[(-282.0, -75.0, -236.0, 15.0)])
T.build_ground(fine=5.0)
T.build_water()
T.build_water(z=-1.05, x0=-228, x1=-2, y0=-460, y1=460, material=M.water_river('water_pond', silt='7E7458', rough=0.02, waves=0.4))
T.build_platforms(lower_town=False)
from mdlib import edge as E
E.build_fringe(sides=('W', 'E'))

near = [h for h in L.houses if vis(h) and h.r.cx < 420]
D.dress_roofs(L, near, density=1.1)
D.dress_courts(L, near)

tc, idx = VG.tree_protos({'babul': 3, 'tamarisk': 3, 'pipal': 1, 'palm': 2}, seed=11)
pts = D.landscape_tree_points(n_river=1400, n_fields=420)
ang = np.degrees(np.arctan2(pts[:, 1] - P1[1], pts[:, 0] - P1[0]))
pts = pts[np.abs(ang - math.degrees(math.atan2(T1[1] - P1[1], T1[0] - P1[0]))) < 45]
D.plant_trees(pts, tc, idx, {'babul': 0.45, 'tamarisk': 0.4, 'pipal': 0.05, 'palm': 0.1}, seed=2)

# hearth smoke from courtyards; dawn air is still: tall, slowly leaning plumes
rng = np.random.default_rng(4)
courts = [h for h in near if h.court is not None]
rng.shuffle(courts)
for i, h in enumerate(courts[:34]):
    A.smoke_plume(f'smoke{i}', h.court.cx, h.court.cy, h.z, height=rng.uniform(18, 34), radius=0.45,
                  spread=rng.uniform(3.5, 7), density=rng.uniform(0.35, 0.7), lean=(rng.uniform(2, 6), rng.uniform(4, 10)), seed=i)

# a watchman on the wall, facing the sunrise
ch = P.make_character('watchman', 'm1', lod='hi', outfit=[('dhoti_shin', 'coarse'), ('shawl_left', 'natural')], jewelry='plain', seed=3)
P.pose_static(ch, 1, dict(P.ARMS_DOWN, **{'chest': (2, 0, 0), 'head': (-4, 0, 6)}), loc=(-233.4, -22.0, C.CIT_Z + 4.5), yaw=math.radians(-90 - 8))
P.pose_static(ch, 160, dict(P.ARMS_DOWN, **{'chest': (3.5, 0, -1), 'head': (-2, 0, 14)}))
P.pose_static(ch, 312, dict(P.ARMS_DOWN, **{'chest': (2, 0, 0), 'head': (-5, 0, 4)}))

A.setup_sky(azimuth=SUN_AZ, elevation=SUN_EL, strength=0.45, sun_disc=True, sun_intensity=0.06, sun_strength=4.5,
            sun_color=(1.0, 0.78, 0.55), dust=2.6, haze_density=0.00011, haze_color=(0.95, 0.85, 0.72), haze_aniso=0.7,
            haze_top=200.0, ground_haze=(0.00028, 14.0))
R.setup_render(samples=160, exposure=-0.6, bounces=(3, 3, 4, 1))
R.compositor(glare=0.35, glare_threshold=1.0, vignette=0.25)
S.render(SHOT, a, f'{F0}-{F1}')
