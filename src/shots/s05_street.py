"""S05 - East Street, morning.  Camera low on the 9 m-wide E-W main street, looking east into the low sun
(az ~110, el ~16): blank brick house walls on both sides, covered drains, lane mouths, dust in the light,
an ox cart approaching (added later), walkers.  Dolly back slowly."""
import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import bpy
import numpy as np
from mdlib import util, city as C, world as W, terrain as T, atmos as A, render as R, shot as S
from mdlib import dress as D, vegetation as VG, materials as M, street as ST, crowd as CR, animals as AN

SHOT = 's05_street'
a = S.args()
util.reset_scene()
L = C.make_layout(7)
Y = C.EAST_STREET_Y
Z = C.LT_Z
F0, F1 = 1, 264
X0, X1 = 372.0, 365.5
P0 = (X0, Y - 1.2, Z + 1.35); T0 = (X0 + 60, Y + 0.6, Z + 2.6)
P1 = (X1, Y - 1.1, Z + 1.45); T1 = (X1 + 60, Y + 0.4, Z + 2.5)
cam = R.camera(lens=32.0, loc=P0, target=T0, fstop=4.0, focus=18.0)
R.key_camera_path(cam, [(F0, P0, T0), (F1, P1, T1)], ease='EASE_IN_OUT')
R.handheld(cam, amount=0.6, seed=5)

def vis(h):
    dx, dy = h.r.cx - X1, h.r.cy - Y
    if math.hypot(dx, dy) < 30:
        return True
    ang = math.degrees(math.atan2(dy, dx))
    return abs(ang) < 40
cull = (X0 + 14.0, Y, Z + 2.0, 26.0, X0, Y)   # bricks within 26 m of a point ahead; eye at the camera
W.build_city(L, focus=[(X0 + 12, Y), (X0 + 25, Y)], r0=14.0, r1=260.0, r2=4000.0, visible=vis, cull=cull, door_open=None)
W.citadel_massing()
T.build_ground(fine=6.0)
T.build_platforms()
ST.build_street_detail(L, x0=X1 - 6, x1=X0 + 70, y=Y, seed=3)
ST.street_life_props(L, X0 + 4, X0 + 60, Y, seed=3, awnings=2)
# townspeople and the ox cart coming up the street out of the sun
CR.street_walkers(14, X0 - 3, X0 + 48, Y, 4.0, F0, F1, seed=12, cam_xy=(X0, Y), hi_radius=16.0, ground_z=Z + 0.03,
                  exclude_center=1.4)
AN.ox_cart(lambda s: (X0 + 27.0 - s, Y + 0.25), F0, F1, speed=0.85, ground_z=Z + 0.03)
near = [h for h in L.houses if vis(h) and h.r.dist(X0 + 30, Y) < 160]
D.dress_roofs(L, near, density=1.0)

A.setup_sky(azimuth=110.0, elevation=16.0, strength=0.5, sun_disc=True, sun_intensity=0.05, sun_strength=5.0,
            sun_color=(1.0, 0.84, 0.66), dust=2.2, haze_density=0.00006, haze_color=(0.95, 0.86, 0.74), haze_aniso=0.7,
            haze_top=160.0)
ST.street_dust(X1 - 4, X0 + 80, Y, Z, density=0.006)
R.setup_render(samples=160, exposure=-0.9, bounces=(4, 3, 4, 1), look='AgX - High Contrast')
R.compositor(glare=0.35, glare_threshold=1.0, vignette=0.25)
S.render(SHOT, a, f'{F0}-{F1}')
