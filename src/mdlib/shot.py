"""Shot runner: argument parsing and render dispatch shared by all shot scripts.

Args after '--':
  --frames A-B      render animation range (PNG sequence)
  --stills 1,48,96  render specific frames only
  --pct 50          resolution percentage
  --samples N       override samples
  --out DIR         output directory (default /content/film/out/<shot>)
  --save-blend      save the .blend for inspection
"""
import argparse
import os
import sys
import time
import bpy


def args():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument('--frames', default=None)
    p.add_argument('--stills', default=None)
    p.add_argument('--pct', type=int, default=100)
    p.add_argument('--samples', type=int, default=None)
    p.add_argument('--out', default=None)
    p.add_argument('--save-blend', action='store_true')
    p.add_argument('--variant', default='')
    p.add_argument('--dry', action='store_true')
    p.add_argument('--nocomp', action='store_true')
    p.add_argument('--denoiser', default=None)
    return p.parse_args(argv)


def render(shot, a, default_frames):
    scn = bpy.context.scene
    out = a.out or f'/content/film/out/{shot}'
    os.makedirs(out, exist_ok=True)
    if a.samples:
        scn.cycles.samples = a.samples
    scn.render.resolution_percentage = a.pct
    if a.denoiser == 'off':
        scn.cycles.use_denoising = False
    elif a.denoiser == 'optix':
        scn.cycles.denoiser = 'OPTIX'
    elif a.denoiser == 'oidn_cpu':
        scn.cycles.denoising_use_gpu = False
    if a.nocomp:
        scn.render.use_compositing = False
    from .atmos import drive_time_nodes
    drive_time_nodes(scn.render.fps)
    if a.save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out, f'{shot}.blend'))
    t0 = time.time()
    if a.dry:
        nm = sum(len(o.data.polygons) for o in bpy.data.objects if o.type == 'MESH')
        print(f'[shot] {shot} DRY: objects={len(bpy.data.objects)} polys={nm}', flush=True)
        return
    if a.stills:
        for f in [int(x) for x in a.stills.split(',')]:
            scn.frame_set(f)
            scn.render.filepath = os.path.join(out, f'still_{f:04d}.png')
            t = time.time()
            bpy.ops.render.render(write_still=True)
            print(f'[shot] {shot} still {f} {time.time() - t:.1f}s', flush=True)
    else:
        fr = a.frames or default_frames
        s, e = [int(x) for x in fr.split('-')]
        scn.frame_start, scn.frame_end = s, e
        scn.render.filepath = os.path.join(out, 'f_')
        bpy.ops.render.render(animation=True)
    print(f'[shot] {shot} done in {time.time() - t0:.1f}s', flush=True)
