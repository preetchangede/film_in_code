"""Ripple simulation for still water (Great Bath tank) + refracted-sunlight caustics.

Pure numpy (runs inside Blender's Python or locally).

Model
-----
Linear capillary-gravity waves on a rectangular basin with reflective (Neumann) walls, solved spectrally:
the field is mirror-extended to a periodic 2Nx x 2Ny domain (even extension == cosine basis == Neumann walls),
and every Fourier mode is advanced EXACTLY as a damped oscillator with the full dispersion relation

    w(k)^2 = (g k + sigma/rho k^3) tanh(k d)

so a plunging foot radiates a proper dispersive ring train (short capillary ripples run ahead of slower,
longer gravity waves) that reflects off the tank walls.  Forcing is an applied surface depression D(x, t)
(moving obstacles: legs, torso, hands) handled as a piecewise-constant equilibrium shift, plus faint wind
noise injected into a narrow band of short wavelengths, mostly downwind.

Outputs per frame
-----------------
* height field h (m) and its normal map (object-space, RGB = n*0.5+0.5, 16-bit PNG, Non-Color);
* a caustic "gobo" for a spot-light projector placed along the mean refracted sun direction: every surface
  sample refracts a sun ray through the simulated surface (Snell + Fresnel), the ray is traced to the actual
  tank receivers (sloped floor, stairs, ledges, walls), attenuated by Beer-Lambert absorption along its
  underwater path (RGB), masked by sun visibility above the water, and splatted into projector space.
  Flat, unshadowed water gives gobo == Fresnel transmittance (~0.97); focusing gives > 1.
"""
import math
import os
import struct
import zlib
import numpy as np

G = 9.81
SIGMA_RHO = 7.2e-5      # surface tension / density (m^3 s^-2)


# ------------------------------------------------------------------------------------------------ PNG I/O
def png16(path, arr, vmax=1.0):
    """Write a 16-bit PNG.  arr (H,W) or (H,W,3) floats in [0, vmax]; row 0 = BOTTOM (Blender convention)."""
    a = np.asarray(arr, np.float64) / vmax
    a = np.clip(a, 0.0, 1.0)
    a = (a * 65535.0 + 0.5).astype('>u2')[::-1]           # flip so the first PNG row is the image top
    if a.ndim == 2:
        h, w = a.shape; ctype = 0; ch = 1
    else:
        h, w, ch = a.shape; ctype = 2 if ch == 3 else 6
    raw = np.zeros((h, 1 + w * ch * 2), np.uint8)
    raw[:, 1:] = a.reshape(h, -1).view(np.uint8)
    comp = zlib.compress(raw.tobytes(), 3)

    def chunk(t, d):
        c = struct.pack('>I', len(d)) + t + d
        return c + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
    hdr = struct.pack('>IIBBBBB', w, h, 16, ctype, 0, 0, 0)
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        f.write(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', hdr) + chunk(b'IDAT', comp) + chunk(b'IEND', b''))
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------ helpers
def _mirror(f):
    """(ny,nx) -> (2ny,2nx) even extension."""
    top = np.concatenate([f, f[:, ::-1]], 1)
    return np.concatenate([top, top[::-1]], 0)


def _conv_axis(a, k, ax):
    r = len(k) // 2
    pad = [(0, 0)] * a.ndim
    pad[ax] = (r, r)
    ap = np.pad(a, pad, mode='edge')
    out = np.zeros_like(a)
    n = a.shape[ax]
    for i, w in enumerate(k):
        sl = [slice(None)] * a.ndim
        sl[ax] = slice(i, i + n)
        out += w * ap[tuple(sl)]
    return out


# ------------------------------------------------------------------------------------------------ simulation
class RippleSim:
    """Spectral capillary-gravity ripple tank on [x0,x1] x [y0,y1] (metres), reflective walls."""

    def __init__(self, x0, x1, y0, y1, dx=0.02, depth=1.35, damping=0.12, visc=2.0e-6, seed=0,
                 wind_dir_deg=45.0, wind_amp=0.0, wind_band=(0.025, 0.11), wind_corr=0.9):
        self.x0, self.x1, self.y0, self.y1, self.dx = x0, x1, y0, y1, dx
        self.nx = int(round((x1 - x0) / dx)); self.ny = int(round((y1 - y0) / dx))
        self.dx = (x1 - x0) / self.nx
        self.dy = (y1 - y0) / self.ny
        self.xc = x0 + (np.arange(self.nx) + 0.5) * self.dx
        self.yc = y0 + (np.arange(self.ny) + 0.5) * self.dy
        kx = 2 * np.pi * np.fft.rfftfreq(2 * self.nx, self.dx)
        ky = 2 * np.pi * np.fft.fftfreq(2 * self.ny, self.dy)
        KX, KY = np.meshgrid(kx, ky)
        k = np.hypot(KX, KY)
        self.k = k
        w2 = (G * k + SIGMA_RHO * k ** 3) * np.tanh(k * depth)
        self.w = np.sqrt(w2)
        self.gam = damping + 4.0 * visc * k ** 2        # energy loss: films, wall friction, viscosity
        self.H = np.zeros(k.shape, complex)
        self.V = np.zeros(k.shape, complex)
        self.E = np.zeros(k.shape, complex)
        self.rng = np.random.default_rng(seed)
        # wind: narrow band of short ripples, mostly downwind (cos^4 spread)
        th = math.radians(wind_dir_deg)
        ang = np.arctan2(KY, KX)
        band = (k > 2 * np.pi / wind_band[1]) & (k < 2 * np.pi / wind_band[0])
        spread = np.clip(np.cos(ang - th), 0, 1) ** 4 + 0.08
        nb_ = max(1, int(band.sum()))
        # scale so that the physical rms of one velocity kick is ~wind_amp (m/s) regardless of grid size
        self.wind_w = band * spread * wind_amp * (4 * self.nx * self.ny) / math.sqrt(2 * nb_)
        self.wind_state = np.zeros(k.shape, complex)
        self.wind_corr = wind_corr
        self.t = 0.0
        self.X, self.Y = np.meshgrid(self.xc, self.yc)

    def depression(self, blobs):
        """blobs: list of (x, y, rx, ry, amp) -> applied depression field D (ny,nx), positive = water pushed down."""
        D = np.zeros((self.ny, self.nx))
        for (bx, by, rx, ry, a) in blobs:
            if a == 0:
                continue
            i0 = max(0, int((bx - 4 * rx - self.x0) / self.dx)); i1 = min(self.nx, int((bx + 4 * rx - self.x0) / self.dx) + 2)
            j0 = max(0, int((by - 4 * ry - self.y0) / self.dy)); j1 = min(self.ny, int((by + 4 * ry - self.y0) / self.dy) + 2)
            if i1 <= i0 or j1 <= j0:
                continue
            X = self.X[j0:j1, i0:i1]; Y = self.Y[j0:j1, i0:i1]
            D[j0:j1, i0:i1] += a * np.exp(-((X - bx) / rx) ** 2 - ((Y - by) / ry) ** 2)
        return D

    def step(self, dt, D=None):
        """Advance by dt with the applied depression D (or None = no change)."""
        if D is not None:
            self.E = np.fft.rfft2(_mirror(-D))
        # wind kicks (AR(1) noise in the band) added to the velocity spectrum
        if self.wind_w.any():
            n = (self.rng.standard_normal(self.k.shape) + 1j * self.rng.standard_normal(self.k.shape))
            self.wind_state = self.wind_corr * self.wind_state + math.sqrt(1 - self.wind_corr ** 2) * n
            self.V += self.wind_w * self.wind_state * math.sqrt(dt)
        a = self.gam * 0.5
        wd = np.sqrt(np.maximum(self.w ** 2 - a ** 2, 1e-12))
        y0 = self.H - self.E
        v0 = self.V
        B = (v0 + a * y0) / wd
        ea = np.exp(-a * dt)
        c, s = np.cos(wd * dt), np.sin(wd * dt)
        y = ea * (y0 * c + B * s)
        v = ea * (v0 * c + (-a * B - wd * y0) * s)
        self.H = y + self.E
        self.V = v
        self.t += dt

    def height(self):
        return np.fft.irfft2(self.H, s=(2 * self.ny, 2 * self.nx))[:self.ny, :self.nx]

    def slopes(self):
        h = self.height()
        hy, hx = np.gradient(h, self.dy, self.dx)
        return h, hx, hy


def normal_map(hx, hy):
    n = np.stack([-hx, -hy, np.ones_like(hx)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n * 0.5 + 0.5


# ------------------------------------------------------------------------------------------------ geometry for caustics
def ray_boxes(O, D, boxes, tmax):
    """Nearest positive hit distance of rays (O,D) (N,3) against AABBs (M,6) -> t (N,), inf where none."""
    best = np.full(len(O), np.inf)
    invD = 1.0 / np.where(np.abs(D) < 1e-12, 1e-12, D)
    for b in boxes:
        lo = np.array(b[:3]); hi = np.array(b[3:])
        t1 = (lo - O) * invD; t2 = (hi - O) * invD
        tn = np.minimum(t1, t2).max(1); tf = np.maximum(t1, t2).min(1)
        hit = (tf >= np.maximum(tn, 0.0)) & (tn < best) & (tn < tmax)
        best = np.where(hit, np.maximum(tn, 0.0), best)
    return best


def sun_visibility(xs, ys, z, sun, occluders, chunk=60000):
    """1 where the sun is visible from points (xs,ys,z) (flattened), 0 where an occluder box blocks it."""
    P = np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, z)], -1)
    d = np.asarray(sun, float); d = d / np.linalg.norm(d)
    vis = np.ones(len(P))
    occ = np.asarray(occluders, float)
    for i in range(0, len(P), chunk):
        O = P[i:i + chunk] + d * 1e-3
        D = np.broadcast_to(d, O.shape)
        # cull boxes that cannot be hit: need box max z above origin
        t = ray_boxes(O, D, occ, 1e9)
        vis[i:i + chunk] = np.isinf(t)
    return vis.reshape(xs.shape)


def refract(dirs, n, eta):
    """dirs: incident unit dirs (N,3) travelling toward the surface; n: surface normals (N,3) pointing up.
    Returns transmitted dirs and Fresnel transmittance."""
    cosi = -(dirs * n).sum(1)
    k = 1 - eta ** 2 * (1 - cosi ** 2)
    k = np.maximum(k, 0)
    cost = np.sqrt(k)
    t = eta * dirs + (eta * cosi - cost)[:, None] * n
    # exact Fresnel for unpolarised light
    n1, n2 = 1.0, 1.0 / eta
    rs = ((n1 * cosi - n2 * cost) / (n1 * cosi + n2 * cost)) ** 2
    rp = ((n1 * cost - n2 * cosi) / (n1 * cost + n2 * cosi)) ** 2
    T = 1 - 0.5 * (rs + rp)
    return t / np.linalg.norm(t, axis=1, keepdims=True), T


class CausticProjector:
    """Spot-light gobo that reproduces refracted-sun caustics on underwater receivers.

    floor: (c0, cx, cy) plane z = c0 + cx*x + cy*y (tank floor);  solids: AABBs of submerged masonry
    (stairs, ledges) and the four walls;  sun: unit vector TO the sun;  z_w: water level.
    The spot light sits at P_L = C - D * t0 (t0 = refracted direction for flat water), looking along t0.
    """

    def __init__(self, sim, z_w, floor, solids, sun, occluders=(), sigma=(0.42, 0.10, 0.16), dist=150.0,
                 px=0.011, margin=0.25, sample=0.01, center=None, seed=0):
        self.sim, self.z_w, self.floor, self.solids = sim, z_w, floor, np.asarray(solids, float)
        s = np.asarray(sun, float); self.sun = s / np.linalg.norm(s)
        self.sigma = np.asarray(sigma, float)
        self.eta = 1.0 / 1.333
        t0, T0 = refract(-self.sun[None], np.array([[0, 0, 1.0]]), self.eta)
        self.t0 = t0[0]; self.T0 = T0[0]
        cx = 0.5 * (sim.x0 + sim.x1) if center is None else center[0]
        cy = 0.5 * (sim.y0 + sim.y1) if center is None else center[1]
        self.C = np.array([cx, cy, z_w - 0.7])
        self.dist = dist
        self.PL = self.C - self.t0 * dist
        # light frame: local -Z = t0; local Y = projection of world +Y (tank long axis)
        zl = -self.t0
        yl = np.array([0, 1.0, 0]) - zl * zl[1]
        yl /= np.linalg.norm(yl)
        xl = np.cross(yl, zl)
        self.R = np.stack([xl, yl, zl], 1)      # columns = local axes in world
        self.sample = sample
        # jittered (stratified) sample grid on the water surface: no moire against the gobo pixels
        rng = np.random.default_rng(seed)
        xs = np.arange(sim.x0 + sample / 2, sim.x1, sample)
        ys = np.arange(sim.y0 + sample / 2, sim.y1, sample)
        self.SX, self.SY = np.meshgrid(xs, ys)
        self.SX = self.SX + rng.uniform(-0.5, 0.5, self.SX.shape) * sample
        self.SY = self.SY + rng.uniform(-0.5, 0.5, self.SY.shape) * sample
        self.vis = np.ones(self.SX.shape)
        if len(occluders):
            self.vis = sun_visibility(self.SX, self.SY, z_w + 0.002, self.sun, occluders)
        # gobo window: bounds of the flat-water hits in light space (+ margin)
        self.u0 = self.v0 = -1.0; self.u1 = self.v1 = 1.0
        self.res_u = self.res_v = 2
        g = self._hits(np.zeros_like(self.SX), np.zeros_like(self.SX))
        u, v = g[0], g[1]
        m = margin / dist
        self.u0, self.u1 = u.min() - m, u.max() + m
        self.v0, self.v1 = v.min() - m, v.max() + m
        self.res_u = int(math.ceil((self.u1 - self.u0) * dist / px))
        self.res_v = int(math.ceil((self.v1 - self.v0) * dist / px))
        pix_u = (self.u1 - self.u0) / self.res_u * dist
        pix_v = (self.v1 - self.v0) / self.res_v * dist
        # flat-water ray density per gobo pixel -> weight per ray
        self.w_ray = (sample ** 2 * abs(self.t0[2])) / (pix_u * pix_v)

    def light_rotation_euler(self):
        """Euler XYZ for the Blender spot object (its -Z along t0)."""
        from mathutils import Matrix
        return Matrix(self.R.tolist()).to_euler('XYZ')

    def spot_energy(self, sun_strength):
        return sun_strength * 4 * math.pi * self.dist ** 2

    def _interp(self, f):
        """Bilinear sample of a sim-grid field at the surface sample points."""
        sim = self.sim
        fx = (self.SX - sim.x0) / sim.dx - 0.5
        fy = (self.SY - sim.y0) / sim.dy - 0.5
        i0 = np.clip(np.floor(fx).astype(int), 0, sim.nx - 2); j0 = np.clip(np.floor(fy).astype(int), 0, sim.ny - 2)
        ax = np.clip(fx - i0, 0, 1); ay = np.clip(fy - j0, 0, 1)
        return (f[j0, i0] * (1 - ax) * (1 - ay) + f[j0, i0 + 1] * ax * (1 - ay) +
                f[j0 + 1, i0] * (1 - ax) * ay + f[j0 + 1, i0 + 1] * ax * ay)

    def _hits(self, gx, gy, hh=0.0):
        gx = np.ravel(gx); gy = np.ravel(gy)
        n = np.stack([-gx, -gy, np.ones_like(gx)], -1)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        d_in = np.broadcast_to(-self.sun, n.shape)
        t, T = refract(d_in, n, self.eta)
        O = np.stack([self.SX.ravel(), self.SY.ravel(), self.z_w + np.ravel(hh) * np.ones(len(gx))], -1)
        w = T * self.vis.ravel()
        keep = w > 1e-4
        O, t, w = O[keep], t[keep], w[keep]
        c0, cxx, cyy = self.floor
        den = t[:, 2] - cxx * t[:, 0] - cyy * t[:, 1]
        tf = (c0 + cxx * O[:, 0] + cyy * O[:, 1] - O[:, 2]) / np.where(np.abs(den) < 1e-9, -1e-9, den)
        tf = np.where(tf > 0, tf, np.inf)
        tb = ray_boxes(O, t, self.solids, 50.0)
        th = np.minimum(tf, tb)
        ok = np.isfinite(th)
        O, t, w, th = O[ok], t[ok], w[ok], th[ok]
        P = O + t * th[:, None]
        q = (P - self.PL) @ self.R
        u = q[:, 0] / -q[:, 2]; v = q[:, 1] / -q[:, 2]
        return u, v, w, th

    def trace(self, hx, hy, h=None):
        """Return the RGB gobo (res_v, res_u, 3) for the given surface slopes (sim grid)."""
        gx = self._interp(hx); gy = self._interp(hy)
        hh = self._interp(h) if h is not None else 0.0
        u, v, w, th = self._hits(gx, gy, hh)
        att = np.exp(-th[:, None] * self.sigma[None, :])          # Beer-Lambert, RGB
        W = w[:, None] * att * self.w_ray
        fx = (u - self.u0) / (self.u1 - self.u0) * self.res_u - 0.5
        fy = (v - self.v0) / (self.v1 - self.v0) * self.res_v - 0.5
        i0 = np.floor(fx).astype(int); j0 = np.floor(fy).astype(int)
        ax = fx - i0; ay = fy - j0
        nu, nv = self.res_u, self.res_v
        img = np.zeros((nu * nv, 3))
        for di, dj, ww in ((0, 0, (1 - ax) * (1 - ay)), (1, 0, ax * (1 - ay)), (0, 1, (1 - ax) * ay), (1, 1, ax * ay)):
            ii = i0 + di; jj = j0 + dj
            m = (ii >= 0) & (ii < nu) & (jj >= 0) & (jj < nv)
            idx = jj[m] * nu + ii[m]
            for c in range(3):
                img[:, c] += np.bincount(idx, weights=(W[m, c] * ww[m]), minlength=nu * nv)
        img = img.reshape(nv, nu, 3)
        return _conv_axis(_conv_axis(img, _gk(1.0), 0), _gk(1.0), 1)

    def uv_mapping(self):
        """((su, ou), (sv, ov)) so that image_u = u * su + ou with u = n.x / -n.z in light space (same for v)."""
        su = 1.0 / (self.u1 - self.u0); sv = 1.0 / (self.v1 - self.v0)
        return (su, -self.u0 * su), (sv, -self.v0 * sv)


def _gk(sigma):
    r = max(1, int(3 * sigma + 0.5))
    x = np.arange(-r, r + 1)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


# ------------------------------------------------------------------------------------------------ driver
def run(sim, frames_out, n_frames, fps, blobs_fn, on_frame, substeps=1, preroll=8.0):
    """Advance the sim over frames 1..n_frames.  blobs_fn(frame_float) -> blob list.
    on_frame(frame, sim) is called after stepping to each frame in frames_out (the state AT that frame).
    preroll: seconds of wind-only spin-up before frame 1 (so the surface is already alive)."""
    dt = 1.0 / fps / substeps
    D0 = sim.depression(blobs_fn(1.0))
    for _ in range(int(preroll * fps)):
        sim.step(1.0 / fps, D0)
    want = set(frames_out)
    last = max(want) if want else n_frames
    for f in range(1, last + 1):
        for s in range(substeps):
            tf = f - 1 + (s + 1) / substeps
            sim.step(dt, sim.depression(blobs_fn(tf)))
        if f in want:
            on_frame(f, sim)
