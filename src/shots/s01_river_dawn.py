"""S01 - River at first light.  Mid-February, the sun just clear of the far bank's riverine forest
(az ~104 deg, el ~1 deg).  24 mm, 30 cm above the water: a slow glide east along a narrow lane through a
Phragmites / Typha / kans bed on the west bank shelf, opening onto the misty Indus.  A great egret wading at
the lane mouth crouches and lifts off into the light; a line of duck crosses low over the far water.
~10 s (240 frames @ 24 fps)."""
import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import bpy
import numpy as np
from mdlib import util, atmos as A, render as R, shot as S, river as RV
from mdlib.river import W, fbm, smoothstep

SHOT = 's01_river_dawn'
a = S.args()
util.reset_scene()
F0, F1, FPS = 1, 240, 24
SUN_AZ, SUN_EL = 104.0, 1.1

# ------------------------------------------------------------------ lane frame
Y0 = -700.0
XB = float(RV.bank_w(np.array(Y0)))
VIEW_AZ = 88.0
AIM_AZ = 92.0      # camera aims a little right of the lane: lane mouth + egret left third, sun right third
D = np.array([math.sin(math.radians(VIEW_AZ)), math.cos(math.radians(VIEW_AZ))])   # along lane (east, slightly south)
N = np.array([-D[1], D[0]])                                                          # left of lane (north-ish)
P0 = np.array([XB + 15.0, Y0])
YAW = math.atan2(D[1], D[0])


def to_uv(x, y):
    dx = x - P0[0]; dy = y - P0[1]
    return dx * D[0] + dy * D[1], dx * N[0] + dy * N[1]


def to_xy(u, v):
    return P0[0] + u * D[0] + v * N[0], P0[1] + u * D[1] + v * N[1]


LANE_U = np.array([-16.0, -8.0, -2.0, 4.0, 10.0, 16.0, 24.0, 40.0])
LANE_V = np.array([-1.6, -0.8, -0.2, 0.3, 1.0, 1.9, 3.0, 4.5])
LANE_HW = np.array([0.8, 1.0, 1.25, 1.35, 1.6, 2.6, 5.0, 9.0])


def lane(u):
    return np.interp(u, LANE_U, LANE_V), np.interp(u, LANE_U, LANE_HW)


BED_END = 17.0


def s01_terrain(x, y, h):
    u, v = to_uv(x, y)
    region = smoothstep(-60.0, -45.0, v) * smoothstep(60.0, 45.0, v) * smoothstep(-22.0, -17.0, u) * smoothstep(34.0, 24.0, u)
    if not np.any(region > 0):
        return h
    vc, hw = lane(u)
    edge_n = 0.9 * fbm(u / 2.5, v / 2.5, 61, 3)
    dl = np.abs(v - vc) - hw - edge_n           # >0 outside the lane (in the bed)
    bed_end = BED_END + 5.0 * fbm(v / 9.0, 1.3, 62, 3)
    # reed bed: 5-30 cm of water over silt, with emergent hummocks
    hb = W - 0.16 + 0.09 * fbm(x / 1.7, y / 1.7, 63, 4) + 0.14 * smoothstep(0.55, 0.85, fbm(x / 4.0, y / 4.0, 64, 3) + 0.5)
    # lane: a scoured channel, shallowing at the mouth where the egret wades
    hl = W - 0.4 + 0.05 * fbm(x / 3.0, y / 3.0, 65, 3) + 0.17 * smoothstep(6.0, 10.0, u) - 0.06 * smoothstep(15.0, 30.0, u)
    inbed = smoothstep(-0.4, 0.7, dl) * smoothstep(bed_end + 2.0, bed_end - 2.0, u)
    hn = hl * (1 - inbed) + hb * inbed
    # beyond the bed: shallow open water, then the natural slope into the main channel
    mouth = smoothstep(bed_end - 2.0, bed_end + 3.0, u)
    hm = np.minimum(h, W - 0.28 + 0.05 * fbm(x / 5.0, y / 5.0, 66, 2) + 0.35 * smoothstep(-0.2, 0.6, fbm(x / 14.0, y / 9.0, 67, 3)))
    hn = hn * (1 - mouth) + hm * mouth
    # landward: the bed rises onto the bank
    land = smoothstep(-12.0, -17.0, u)
    hn = hn * (1 - land) + np.maximum(h, hn) * land
    return h * (1 - region) + hn * region


RV.FEATURES.append(s01_terrain)

# ------------------------------------------------------------------ camera
CAM_Z = W + 0.30
path = [(F0, 0.0, -0.05), (int(F1 * 0.5), 3.3, 0.15), (F1, 6.4, 0.45)]
cam_keys = []
for (f, u, v) in path:
    x, y = to_xy(u, v)
    ar = math.radians(AIM_AZ)
    tx, ty = x + 30.0 * math.sin(ar), y + 30.0 * math.cos(ar)
    cam_keys.append((f, (x, y, CAM_Z), (tx, ty, CAM_Z + 30.0 * math.tan(math.radians(2.4)))))
cam = R.camera(lens=24.0, loc=cam_keys[0][1], target=cam_keys[0][2], fstop=3.2, focus=10.0, clip=(0.02, 20000.0))
R.key_camera_path(cam, [(f, l, t, None, fo) for (f, l, t), fo in zip(cam_keys, (10.6, 7.6, 9.0))])
# floating-camera micro motion (boat/slider on water): slow bob and roll
for f in range(F0, F1 + 1, 6):
    tt = f / FPS
    cam.delta_location = (0, 0, 0.008 * math.sin(tt * 1.3) + 0.004 * math.sin(tt * 3.1 + 1))
    cam.keyframe_insert('delta_location', index=2, frame=f)
R.handheld(cam, amount=0.45, seed=3, freq=0.35)

# ------------------------------------------------------------------ terrain + water
gmat = RV.ground_material('river_ground_s01', fields=False)
RV.build_ground('Ground', origin=tuple(P0), yaw=YAW, u_range=(-3500, 4000), v_range=(-4200, 4200),
                core_u=(-24, 46), core_v=(-26, 26), fine=0.12, growth=1.07, coarse_max=70.0, material=gmat)
EGRET0 = np.array(to_xy(10.6, 1.05))
T_TAKE = 112 / FPS
wmat = RV.water_material('indus_water_s01', rings=[(EGRET0[0], EGRET0[1], T_TAKE, 0.006), (EGRET0[0], EGRET0[1], T_TAKE + 0.45, 0.004),
                                                   (EGRET0[0] + 0.12, EGRET0[1] + 0.05, 1.2, 0.0018), (EGRET0[0] - 0.1, EGRET0[1], 2.9, 0.0015)],
                         ripple=1.0)
RV.build_water('River', origin=tuple(P0), yaw=YAW, u_range=(-3000, 6000), v_range=(-6000, 6000),
               core_u=(-1.0, 16.0), core_v=(-5.5, 5.5), fine=0.045, growth=1.055, coarse_max=80.0, material=wmat)

# ------------------------------------------------------------------ reed beds
rng = np.random.default_rng(11)
rc, ridx = RV.reed_protos(seed=5, counts={'phrag': 6, 'typha': 4, 'kans': 4, 'sedge': 3, 'dead': 3, 'phrag_short': 2})


def sample(u0, u1, v0, v1, dens, jitter=1.0):
    area = (u1 - u0) * (v1 - v0)
    n = int(area * dens)
    return rng.uniform(u0, u1, n), rng.uniform(v0, v1, n)


P = []; K = []; Sc = []; Rz = []; Tl = []
weights = {'phrag': 0.5, 'typha': 0.18, 'kans': 0.13, 'dead': 0.05, 'phrag_short': 0.14}


def add(u, v, kinds, scale=(0.8, 1.2), tilt=0.06):
    x, y = to_xy(u, v)
    z = RV.river_height(x, y)
    kk = list(kinds.keys()); ww = np.array([kinds[k] for k in kk], float); ww /= ww.sum()
    for i in range(len(u)):
        kind = rng.choice(kk, p=ww)
        P.append((x[i], y[i], min(z[i], W + 0.25) if kind != 'kans' else z[i]))
        K.append(int(rng.choice(ridx[kind])))
        patch = 0.72 + 0.5 * smoothstep(-0.3, 0.4, float(RV.fbm(u[i] / 4.5, v[i] / 4.5, 77, 3)))
        Sc.append(rng.uniform(*scale) * patch); Rz.append(rng.uniform(0, 6.283)); Tl.append(rng.normal(0, tilt, 2))


# near bed (dense), with the lane kept clear
u, v = sample(-16, BED_END + 6, -32, 32, 3.2)
vc, hw = lane(u)
x, y = to_xy(u, v)
en = 0.9 * RV.fbm(u / 2.5, v / 2.5, 61, 3)
dl = np.abs(v - vc) - hw - en
bed_end = BED_END + 5.0 * RV.fbm(v / 9.0, 1.3, 62, 3)
keep = (dl > 0.15) & (u < bed_end) & (rng.random(len(u)) < 0.35 + 0.65 * smoothstep(0.1, 1.2, dl))
# thin out patches (clearings) and far rows
keep &= RV.fbm(u / 6.0, v / 6.0, 70, 3) > -0.35
add(u[keep], v[keep], weights)
# lane-edge fringe: sedges, typha and leaning dead stems right at the waterline (foreground wipes)
u, v = sample(-6, BED_END, -8, 8, 3.0)
vc, hw = lane(u)
dl = np.abs(v - vc) - hw - 0.9 * RV.fbm(u / 2.5, v / 2.5, 61, 3)
keep = (dl > -0.25) & (dl < 0.5)
add(u[keep], v[keep], {'sedge': 0.35, 'typha': 0.3, 'dead': 0.2, 'phrag_short': 0.15}, scale=(0.7, 1.1), tilt=0.12)
# hero foreground clumps passing close to the lens
for (uu, vv, kind, s) in ((2.6, -1.55, 'typha', 1.0), (4.8, 1.85, 'phrag', 0.95), (7.4, -1.5, 'sedge', 1.2),
                          (1.4, 1.5, 'sedge', 1.0), (9.0, 2.75, 'typha', 1.05), (5.9, -1.75, 'phrag_short', 1.0)):
    add(np.array([uu]), np.array([vv]), {kind: 1.0}, scale=(s, s), tilt=0.03)
# open water beyond the bed: scattered islands of reed on shallows
u, v = sample(BED_END, 70, -45, 45, 0.25)
x, y = to_xy(u, v)
z = RV.river_height(x, y)
keep = (z > W - 0.25) & (RV.fbm(u / 9.0, v / 9.0, 71, 3) > 0.1) & ((np.abs(v - lane(u)[0]) > 6.0) | (u > 34))
add(u[keep], v[keep], {'phrag': 0.6, 'typha': 0.3, 'dead': 0.1})
# reed fringes along the west-bank shelf north and south of the bed and along the far bank
ys = rng.uniform(Y0 - 900, Y0 + 900, 5000)
xs = RV.bank_w(ys) + rng.uniform(0, 30, len(ys))
zz = RV.river_height(xs, ys)
uu, vv = to_uv(xs, ys)
keep = (zz > W - 0.35) & (zz < W + 0.6) & (np.abs(vv) > 30)
add(uu[keep], vv[keep], {'phrag': 0.6, 'typha': 0.2, 'kans': 0.2})
ys = rng.uniform(Y0 - 1500, Y0 + 1500, 4500)
xs = RV.bank_e(ys) - rng.uniform(-6, 40, len(ys))
zz = RV.river_height(xs, ys)
uu, vv = to_uv(xs, ys)
keep = (zz > W - 0.3) & (zz < W + 1.2)
add(uu[keep], vv[keep], {'phrag': 0.4, 'kans': 0.5, 'typha': 0.1}, scale=(0.9, 1.4))
# bela: kans on the higher sand bars
xs = rng.uniform(XB + 60, RV.bank_e(np.array(Y0)) - 30, 9000); ys = rng.uniform(Y0 - 900, Y0 + 900, 9000)
zz = RV.river_height(xs, ys)
uu, vv = to_uv(xs, ys)
ang = np.degrees(np.arctan2(vv, uu))
keep = (zz > W + 0.35) & (np.abs(ang) < 55)
add(uu[keep], vv[keep], {'kans': 0.8, 'phrag': 0.2}, scale=(0.9, 1.5))
P = np.array(P); tilt = np.array(Tl)
from mdlib import vegetation as VG
VG.scatter('Reeds', rc, P, rot_z=np.array(Rz), scale=np.array(Sc), pick=np.array(K), tilt=tilt)
print('[s01] reed clumps', len(P))

# ------------------------------------------------------------------ riverine forest (far bank) + tamarisk on bars
tc, tidx = RV.tree_protos({'bhan': 4, 'tamarisk': 4, 'babul': 3, 'jand': 2, 'ber': 2, 'tamarisk_shrub': 3}, seed=21)
TP = RV.riverine_tree_points(seed=5, y_range=(Y0 - 3000, Y0 + 3000), n_west=0, n_east=2400)
uu, vv = to_uv(TP[:, 0], TP[:, 1])
ang = np.degrees(np.arctan2(vv, uu))
TP = TP[(np.abs(ang) < 60) & (uu > 0)]
pk = RV.pick_species(rng, tidx, {'bhan': 0.35, 'tamarisk': 0.3, 'babul': 0.15, 'jand': 0.1, 'ber': 0.1}, len(TP))
VG.scatter('FarForest', tc, TP, pick=pk, scale=rng.uniform(0.85, 1.45, len(TP)), tilt=rng.normal(0, 0.04, (len(TP), 2)))
xs = rng.uniform(XB + 60, RV.bank_e(np.array(Y0)) - 30, 6000); ys = rng.uniform(Y0 - 900, Y0 + 900, 6000)
zz = RV.river_height(xs, ys)
uu, vv = to_uv(xs, ys)
keep = (zz > W + 0.6) & (np.abs(np.degrees(np.arctan2(vv, uu))) < 55) & (RV.fbm(xs / 30, ys / 30, 72, 2) > 0.05)
SP = np.column_stack([xs[keep], ys[keep], zz[keep] - 0.05])
VG.scatter('BarShrubs', tc, SP, pick=RV.pick_species(rng, tidx, {'tamarisk_shrub': 0.8, 'tamarisk': 0.2}, len(SP)),
           scale=rng.uniform(0.7, 1.2, len(SP)))
print('[s01] trees', len(TP), 'shrubs', len(SP))

# ------------------------------------------------------------------ floating debris near the lens
dc, dg = RV.debris_protos(seed=3)
u, v = sample(-1, 22, -4, 4, 0.9)
vc, hw = lane(u)
keep = np.abs(v - vc) < hw + 0.4
x, y = to_xy(u[keep], v[keep])
picks = []
for i in range(len(x)):
    g = rng.choice(['leaf', 'leaf', 'leaf', 'twig', 'reed', 'reed', 'foam', 'mat'], p=None)
    picks.append(int(rng.choice(dg[g])))
RV.scatter_floating('Debris', dc, np.column_stack([x, y, np.full(len(x), W + 0.002)]), np.array(picks),
                    scale=rng.uniform(0.6, 1.3, len(x)), speed=rng.uniform(0.15, 0.45, len(x)))

# ------------------------------------------------------------------ the egret
eg = RV.make_egret('egret', scale=1.0)
fr = np.arange(F0, F1 + 1)
nF = len(fr)
loc = np.zeros((nF, 3)); yaw = np.zeros(nF); pitch = np.zeros(nF); roll = np.zeros(nF)
flap = np.zeros(nF); wrist = np.zeros(nF); fold = np.ones(nF); legs = np.zeros(nF); nfl = np.zeros(nF); nre = np.zeros(nF)
BED_Z = float(RV.river_height(np.array(EGRET0[0]), np.array(EGRET0[1])))
STAND_Z = BED_Z + 0.54 + 0.01        # feet on the silt, body centre above
print('[s01] egret water depth', W - BED_Z)
f_crouch, f_jump = 100, 112
pos = np.array([EGRET0[0], EGRET0[1], STAND_Z])
vel = np.zeros(3)
heading = 22.0
for i, f in enumerate(fr):
    t = (f - F0) / FPS
    if f < f_crouch:
        loc[i] = pos + np.array([0, 0, 0.004 * math.sin(t * 1.7)])
        heading = 8.0 + 12 * math.sin(t * 0.45)
        yaw[i] = -heading; pitch[i] = 14.0
        nre[i] = 0.12 + 0.1 * math.sin(t * 0.9) ** 2
        fold[i] = 1.0
    elif f < f_jump:
        k = (f - f_crouch) / (f_jump - f_crouch)
        e = k * k * (3 - 2 * k)
        loc[i] = pos + np.array([0, 0, -0.09 * e])
        heading = 8.0 + 40 * e
        yaw[i] = -heading; pitch[i] = 14.0 - 22 * e
        nre[i] = 0.12 + 0.55 * e
        fold[i] = 1.0 - 0.85 * smoothstep(0.35, 1.0, k)
        flap[i] = 55 * smoothstep(0.5, 1.0, k)
        legs[i] = -8 * e
    else:
        tt = (f - f_jump) / FPS
        # trajectory: burst up, then accelerate away toward the light, climbing
        spd = 0.9 + 4.8 * smoothstep(0.0, 2.6, tt)
        heading = 48.0 + 70.0 * smoothstep(0.0, 2.2, tt) + 5 * math.sin(tt * 0.7)
        hr = math.radians(heading)
        climb = 0.42 * (1 - math.exp(-tt / 0.3)) + 0.25 * tt + 0.1 * tt * tt
        if i > 0 and fr[i - 1] >= f_jump:
            pos2 = loc[i - 1] + np.array([math.sin(hr), math.cos(hr), 0]) * spd / FPS
        else:
            pos2 = pos + np.array([0, 0, -0.09])
        pos2[2] = STAND_Z - 0.09 + climb
        loc[i] = pos2
        yaw[i] = -heading
        pitch[i] = -8 + 30 * math.exp(-tt / 0.6) * smoothstep(0, 0.15, tt) + 4
        roll[i] = -14 * smoothstep(0.3, 1.2, tt) * (1 - smoothstep(1.8, 3.0, tt))
        hz = 2.7 - 0.6 * smoothstep(0.5, 2.5, tt)
        amp = 58 - 16 * smoothstep(0.5, 2.5, tt)
        ph = 2 * math.pi * hz * tt + math.pi / 2
        flap[i] = amp * math.sin(ph) + 8
        wrist[i] = 22 * math.sin(ph - 0.9) + 6
        fold[i] = 0.15 * (1 - smoothstep(0.0, 0.12, tt))
        legs[i] = -8 - 82 * smoothstep(0.15, 0.9, tt)
        nre[i] = 0.67 * (1 - smoothstep(0.1, 0.7, tt))
        nfl[i] = smoothstep(0.25, 1.1, tt)
RV.egret_pose_keys(eg, fr, dict(loc=loc, yaw=yaw, pitch=pitch, roll=roll, flap=flap, wrist=wrist, fold=fold,
                                legs=legs, neck_flight=nfl, neck_reach=nre))

# ------------------------------------------------------------------ distant birds: a line of duck low over the far water,
# a pair of egrets crossing, crows over the far forest
bcoll = util.collection('Flocks')
dark = RV._mat('rv_bird_dark', lambda n: RV._simple(n, '2A2622', 0.6))
white = RV._mat('rv_egret_plumage', RV.plumage_material)
ducks = [RV.make_small_bird(f'duck{i}', bcoll, dark, span=0.85, body_len=0.5) for i in range(11)]
off = np.array([[-(i % 2) * 0.8 - i * 0.25, -i * 1.6, 0.1 * i] for i in range(11)])


def duck_path(t):
    x, y = to_xy(170.0, 150.0 - 14.0 * t)
    return (x, y, W + 3.0 + 0.4 * math.sin(t * 0.5)), 190.0 - 7


RV.animate_flock(ducks, duck_path, F0, F1, flap_hz=5.5, flap_amp=35, offsets=off, seed=4, glide=0.05)
eg2 = [RV.make_small_bird(f'egret_far{i}', bcoll, white, span=1.55, body_len=0.42) for i in range(2)]


def egret_path(t):
    x, y = to_xy(95.0 + 1.0 * t, -80.0 + 4.6 * t)
    return (x, y, W + 9.0 + 0.6 * t), 5.0


RV.animate_flock(eg2, egret_path, F0, F1, flap_hz=2.1, flap_amp=40, offsets=np.array([[0, 0, 0], [2.5, -3.0, 0.6]]), seed=7, glide=0.3)
crows = [RV.make_small_bird(f'crow{i}', bcoll, dark, span=0.95, body_len=0.45) for i in range(5)]


def crow_path(t):
    x, y = to_xy(600.0, -260.0 + 9.0 * t)
    return (x, y, W + 26.0 + 2 * math.sin(t * 0.6)), 10.0


RV.animate_flock(crows, crow_path, F0, F1, flap_hz=3.4, flap_amp=38,
                 offsets=np.array([[0, 0, 0], [4, -3, 1], [-3, -6, -1], [7, -9, 2], [1, -13, 0]]), seed=9, glide=0.2)

# ------------------------------------------------------------------ atmosphere: river mist + dawn haze
cx, cy = to_xy(55.0, 5.0)
RV.mist('MistNear', (cx, cy), (150.0, 110.0), yaw=YAW, height=4.0, density=0.11, falloff=0.32, scale=0.07,
        stretch=(1.0, 0.4, 1.0), drift=(0.22, -0.15), thresh=(0.5, 0.78), wisp=0.9, wisp_scale=5.0, aniso=0.65, edge=0.18,
        seed=1.0, step=0.15)
cx, cy = to_xy(300.0, 0.0)
RV.mist('MistMid', (cx, cy), (420.0, 700.0), yaw=YAW, height=9.0, density=0.02, falloff=1.1, scale=0.012,
        stretch=(1.0, 0.3, 1.0), drift=(0.4, -0.2), thresh=(0.45, 0.75), wisp=0.7, wisp_scale=7.0, aniso=0.65, edge=0.12,
        seed=2.0, step=0.8)
cx, cy = to_xy(650.0, 0.0)
RV.mist('MistFar', (cx, cy), (700.0, 1700.0), yaw=YAW, height=14.0, density=0.005, falloff=2.0, scale=0.005,
        stretch=(1.0, 0.3, 1.0), drift=(0.5, -0.2), thresh=(0.42, 0.72), wisp=0.6, wisp_scale=9.0, aniso=0.62, edge=0.1,
        seed=4.0, step=2.5)
A.setup_sky(azimuth=SUN_AZ, elevation=SUN_EL, strength=0.45, sun_disc=True, sun_intensity=0.1, sun_strength=2.6,
            sun_color=(1.0, 0.55, 0.3), dust=1.6, air=1.0, haze_density=0.00006, haze_color=(0.97, 0.86, 0.74),
            haze_aniso=0.72, haze_top=260.0, ground_haze=(0.00012, 14.0))
R.setup_render(samples=160, exposure=-0.35, bounces=(3, 3, 6, 1), clamp_indirect=6.0)
scn = bpy.context.scene
scn.cycles.volume_max_steps = 512
scn.cycles.transparent_max_bounces = 24
R.compositor(glare=0.45, glare_threshold=0.9, vignette=0.3)
S.render(SHOT, a, f'{F0}-{F1}')
