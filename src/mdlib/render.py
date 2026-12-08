"""Cycles/OptiX render configuration, colour management, compositor, camera helpers."""
import math
import os
import bpy
from .util import link


def setup_gpu(device='OPTIX'):
    prefs = bpy.context.preferences.addons['cycles'].preferences
    ok = False
    for dev_type in (device, 'CUDA'):
        try:
            prefs.compute_device_type = dev_type
            prefs.get_devices()
            n = 0
            for d in prefs.devices:
                d.use = (d.type == dev_type)
                n += d.use
            if n:
                ok = True
                print(f'[render] using {dev_type}: {[d.name for d in prefs.devices if d.use]}')
                break
        except Exception as e:
            print('[render] device err', dev_type, e)
    bpy.context.scene.cycles.device = 'GPU' if ok else 'CPU'
    return ok


def setup_render(res=(1920, 804), samples=128, adaptive=0.015, fps=24, motion_blur=True, shutter=0.5,
                 bounces=(3, 4, 8, 1), exposure=0.0, look='AgX - Medium High Contrast', clamp_indirect=8.0,
                 denoise=True, persistent=True, volume_step=None, film_transparent=False, pct=100,
                 caustics=False, fast_gi=False, seed_anim=True):
    scn = bpy.context.scene
    scn.render.engine = 'CYCLES'
    setup_gpu()
    c = scn.cycles
    c.samples = samples
    c.use_adaptive_sampling = adaptive > 0
    c.adaptive_threshold = adaptive if adaptive > 0 else 0.01
    c.adaptive_min_samples = 0
    c.use_denoising = denoise
    try:
        c.denoiser = 'OPENIMAGEDENOISE'
        c.denoising_use_gpu = True
        c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
        c.denoising_prefilter = 'ACCURATE'
        c.denoising_quality = 'HIGH'
    except Exception as e:
        print('[render] denoise cfg', e)
    d, g, tr, v = bounces
    c.diffuse_bounces = d
    c.glossy_bounces = g
    c.transmission_bounces = tr
    c.volume_bounces = v
    c.transparent_max_bounces = 16
    c.max_bounces = max(d, g, tr) + 2
    c.sample_clamp_direct = 0.0
    c.sample_clamp_indirect = clamp_indirect
    c.caustics_reflective = caustics
    c.caustics_refractive = caustics
    c.blur_glossy = 1.0
    c.use_light_tree = True
    c.use_animated_seed = seed_anim
    if volume_step:
        c.volume_step_rate = volume_step
        c.volume_preview_step_rate = volume_step
    c.volume_max_steps = 256
    if fast_gi:
        c.use_fast_gi = True
    scn.render.use_persistent_data = persistent
    scn.render.resolution_x, scn.render.resolution_y = res
    scn.render.resolution_percentage = pct
    scn.render.fps = fps
    scn.render.use_motion_blur = motion_blur
    scn.render.motion_blur_shutter = shutter
    scn.render.film_transparent = film_transparent
    scn.render.image_settings.file_format = 'PNG'
    scn.render.image_settings.color_depth = '16'
    scn.render.image_settings.color_mode = 'RGB'
    scn.view_settings.view_transform = 'AgX'
    try:
        scn.view_settings.look = look
    except TypeError:
        scn.view_settings.look = 'None'
    scn.view_settings.exposure = exposure
    scn.view_settings.gamma = 1.0
    scn.display_settings.display_device = 'sRGB'
    scn.sequencer_colorspace_settings.name = 'sRGB'
    return scn


def compositor(glare=0.35, glare_threshold=1.2, vignette=0.25, lens_disp=0.006, mist_fog=None):
    """Bloom/halation, subtle lateral chromatic aberration, vignette.  mist_fog=(color, strength) uses mist pass."""
    scn = bpy.context.scene
    scn.use_nodes = True
    nt = scn.node_tree
    nt.nodes.clear()
    rl = nt.nodes.new('CompositorNodeRLayers')
    comp = nt.nodes.new('CompositorNodeComposite')
    img = rl.outputs['Image']
    if mist_fog:
        scn.view_layers[0].use_pass_mist = True
        col, strength = mist_fog
        mx = nt.nodes.new('CompositorNodeMixRGB')
        mx.blend_type = 'MIX'
        rgb = nt.nodes.new('CompositorNodeRGB')
        rgb.outputs[0].default_value = (*col, 1)
        mul = nt.nodes.new('CompositorNodeMath'); mul.operation = 'MULTIPLY'; mul.use_clamp = True
        nt.links.new(rl.outputs['Mist'], mul.inputs[0]); mul.inputs[1].default_value = strength
        nt.links.new(mul.outputs[0], mx.inputs[0])
        nt.links.new(img, mx.inputs[1]); nt.links.new(rgb.outputs[0], mx.inputs[2])
        img = mx.outputs[0]
    if glare > 0:
        gl = nt.nodes.new('CompositorNodeGlare')
        gl.glare_type = 'FOG_GLOW'
        gl.quality = 'HIGH'
        try:
            gl.mix = -1.0 + glare * 2 if glare < 1 else 1.0
        except Exception:
            pass
        try:
            gl.threshold = glare_threshold
            gl.size = 9
        except Exception:
            pass
        # Blender 4.2+ glare has 'Strength' style inputs on some versions
        for nm, val in (('Strength', glare), ('Threshold', glare_threshold)):
            if nm in gl.inputs:
                gl.inputs[nm].default_value = val
        nt.links.new(img, gl.inputs[0])
        img = gl.outputs[0]
    if lens_disp > 0:
        ld = nt.nodes.new('CompositorNodeLensdist')
        try:
            ld.use_fit = True
        except Exception:
            pass
        if 'Dispersion' in ld.inputs:
            ld.inputs['Dispersion'].default_value = lens_disp
            ld.inputs['Distortion'].default_value = 0.004
        nt.links.new(img, ld.inputs[0])
        img = ld.outputs[0]
    if vignette > 0:
        em = nt.nodes.new('CompositorNodeEllipseMask')
        em.width = 1.05; em.height = 1.25
        bl = nt.nodes.new('CompositorNodeBlur')
        bl.size_x = 400; bl.size_y = 400; bl.filter_type = 'GAUSS'
        try:
            bl.use_relative = True; bl.factor_x = 25; bl.factor_y = 25
        except Exception:
            pass
        nt.links.new(em.outputs[0], bl.inputs[0])
        mp = nt.nodes.new('CompositorNodeMapRange')
        mp.inputs[1].default_value = 0.0; mp.inputs[2].default_value = 1.0
        mp.inputs[3].default_value = 1.0 - vignette; mp.inputs[4].default_value = 1.0
        nt.links.new(bl.outputs[0], mp.inputs[0])
        mul = nt.nodes.new('CompositorNodeMixRGB'); mul.blend_type = 'MULTIPLY'
        mul.inputs[0].default_value = 1.0
        nt.links.new(img, mul.inputs[1]); nt.links.new(mp.outputs[0], mul.inputs[2])
        img = mul.outputs[0]
    nt.links.new(img, comp.inputs[0])


def camera(name='Cam', lens=35.0, loc=(0, 0, 2), target=None, fstop=None, focus=None, sensor=36.0,
           clip=(0.05, 20000.0), shift=(0.0, 0.0)):
    cd = bpy.data.cameras.new(name)
    cd.lens = lens
    cd.sensor_width = sensor
    cd.sensor_fit = 'HORIZONTAL'
    cd.clip_start, cd.clip_end = clip
    cd.shift_x, cd.shift_y = shift
    cam = bpy.data.objects.new(name, cd)
    link(cam)
    cam.location = loc
    if target is not None:
        from .util import look_at
        look_at(cam, target)
    if fstop:
        cd.dof.use_dof = True
        cd.dof.aperture_fstop = fstop
        cd.dof.aperture_blades = 7
        cd.dof.aperture_ratio = 1.0
        if isinstance(focus, (int, float)):
            cd.dof.focus_distance = focus
        elif focus is not None:
            cd.dof.focus_object = focus
    bpy.context.scene.camera = cam
    return cam


def key_camera_path(cam, keys, interp='BEZIER', ease='EASE_IN_OUT'):
    """keys: list of (frame, loc(3), target(3) or None, lens or None, focus or None)."""
    from .util import look_at
    for k in keys:
        f, loc, tgt = k[0], k[1], k[2]
        cam.location = loc
        cam.keyframe_insert('location', frame=f)
        if tgt is not None:
            look_at(cam, tgt)
            cam.keyframe_insert('rotation_quaternion', frame=f)
        if len(k) > 3 and k[3]:
            cam.data.lens = k[3]
            cam.data.keyframe_insert('lens', frame=f)
        if len(k) > 4 and k[4]:
            cam.data.dof.focus_distance = k[4]
            cam.data.dof.keyframe_insert('focus_distance', frame=f)
    for ad in (cam.animation_data, cam.data.animation_data):
        if ad and ad.action:
            for fc in _fcurves(ad.action):
                for kp in fc.keyframe_points:
                    kp.interpolation = interp
                    kp.easing = ease
                    kp.handle_left_type = 'AUTO_CLAMPED'
                    kp.handle_right_type = 'AUTO_CLAMPED'


def _fcurves(action):
    try:
        return list(action.fcurves)
    except AttributeError:
        out = []
        for layer in action.layers:
            for strip in layer.strips:
                for cb in strip.channelbags:
                    out += list(cb.fcurves)
        return out


def handheld(cam, amount=1.0, seed=0, freq=0.6):
    """Subtle operator breathing via noise modifiers on rotation (applied to an Euler parent)."""
    for i, amp in enumerate((0.0030, 0.0022, 0.0040)):
        cam.keyframe_insert('delta_rotation_euler', index=i, frame=1)
    for fc in _fcurves(cam.animation_data.action):
        if fc.data_path != 'delta_rotation_euler':
            continue
        amp = (0.0030, 0.0022, 0.0040)[fc.array_index] * amount
        for k, (sc, st) in enumerate(((24.0 / freq, 1.0), (24.0 / (freq * 2.9), 0.45))):
            m = fc.modifiers.new('NOISE')
            m.scale = sc
            m.strength = amp * st * 2.0
            m.phase = seed * 13.1 + fc.array_index * 7.7 + k * 3.3
            m.blend_type = 'ADD'


def set_frames(start, end):
    scn = bpy.context.scene
    scn.frame_start = start
    scn.frame_end = end


def output(path):
    bpy.context.scene.render.filepath = path
