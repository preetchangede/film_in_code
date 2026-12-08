"""Calibration 2: shadow bearing from (a) sun lamp only, (b) Nishita sky sun only.  Top-down camera.
Image up = north, right = east.  Expected shadow bearing = sun azimuth + 180."""
import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import bpy
import numpy as np
from mdlib import util, atmos, render as R
from mdlib.util import mesh_from_arrays, box_arrays

AZ, EL = 106.0, 20.0


def scene(lamp, skysun):
    util.reset_scene()
    R.setup_render(res=(400, 400), samples=32, motion_blur=False, denoise=True)
    v = np.array([[-80, -80, 0], [80, -80, 0], [80, 80, 0], [-80, 80, 0]], float)
    mesh_from_arrays('ground', v, quads=np.array([[0, 1, 2, 3]]))
    v, q = box_arrays((0, 0, 5), (0.8, 0.8, 10))
    mesh_from_arrays('pole', v, quads=q)
    atmos.setup_sky(azimuth=AZ, elevation=EL, sun_lamp=lamp, sun_strength=5.0, strength=1.0 if skysun else 0.05,
                    sun_disc=skysun, sun_intensity=1.0)
    cam = R.camera(lens=20, loc=(0, 0, 60), target=(0, 0, 0))
    cam.rotation_mode = 'XYZ'; cam.rotation_euler = (0, 0, 0)


for tag, lamp, skysun in (('lamp', True, False), ('sky', False, True)):
    scene(lamp, skysun)
    scn = bpy.context.scene
    scn.render.filepath = f'/content/film/out/calib/top_{tag}.png'
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(scn.render.filepath)
    px = np.array(img.pixels[:]).reshape(img.size[1], img.size[0], 4)[..., :3].sum(-1)  # row 0 = bottom
    best = None
    for b in range(0, 360, 2):
        br = math.radians(b)
        vals = [px[int(200 + math.cos(br) * rr), int(200 + math.sin(br) * rr)] for rr in range(15, 60)]
        m = float(np.mean(vals))
        if best is None or m < best[0]:
            best = (m, b)
    print(f'[calib2] {tag}: shadow bearing {best[1]} deg (expected {(AZ + 180) % 360:.0f})  mean={px.mean():.3f}', flush=True)
