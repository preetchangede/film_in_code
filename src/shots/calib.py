"""Calibration: is the Nishita sun disc where atmos.sun_dir() says?  Camera aims at the computed sun
direction; the brightest pixel should sit at the image centre (u,v ~ 0.5)."""
import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import bpy
import numpy as np
from mdlib import util, atmos, render as R

for az, el in ((104.0, 12.0), (250.0, 25.0)):
    util.reset_scene()
    R.setup_render(res=(320, 320), samples=8, motion_blur=False, denoise=False)
    scn = bpy.context.scene
    w, sky, sun = atmos.setup_sky(azimuth=az, elevation=el, sun_lamp=True)
    d = atmos.sun_dir(az, el)
    cam = R.camera(lens=18, loc=(0, 0, 0), target=d)
    scn.render.filepath = f'/content/film/out/calib/sun_{int(az)}.exr'
    scn.render.image_settings.file_format = 'OPEN_EXR'
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(scn.render.filepath)
    px = np.array(img.pixels[:]).reshape(img.size[1], img.size[0], 4)
    lum = px[..., :3].sum(-1)
    y, x = np.unravel_index(np.argmax(lum), lum.shape)
    print(f'[calib] az={az} el={el} brightest at u={x / img.size[0]:.3f} v={y / img.size[1]:.3f} max={lum.max():.1f} '
          f'mean={lum.mean():.3f} sun_rotation={math.degrees(sky.sun_rotation):.1f}', flush=True)
