"""Sky, sun, haze, mist, smoke and night sky."""
import math
import bpy
import numpy as np
from .nodes import NB, new_material
from .util import hexcol, link

# Mohenjo-daro 27.33 N, mid-February: sunrise az ~104 deg (from N, clockwise), noon elevation ~50 deg.


def sun_dir(azimuth_deg, elevation_deg):
    """Azimuth from north clockwise (compass). Returns unit vector pointing TO the sun (X east, Y north)."""
    az = math.radians(azimuth_deg); el = math.radians(elevation_deg)
    return (math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el))


def setup_sky(azimuth=104.0, elevation=8.0, strength=1.0, air=1.0, dust=2.5, ozone=1.0,
              sun_disc=True, sun_intensity=1.0, sun_lamp=True, sun_strength=None, sun_color=None,
              sun_angle=0.53, haze_density=0.0, haze_color=(0.85, 0.8, 0.72), haze_aniso=0.55,
              altitude=50.0, night=False, stars=0.0, moon=None, sky_tint=None, haze_top=220.0, ground_haze=None):
    scn = bpy.context.scene
    w = bpy.data.worlds.new('World')
    scn.world = w
    w.use_nodes = True
    nb = NB(w.node_tree)
    out = nb.node('ShaderNodeOutputWorld')
    sky = nb.node('ShaderNodeTexSky', sky_type='NISHITA')
    sky.sun_elevation = math.radians(elevation)
    # Blender's sun_rotation: angle around Z from +X? (0 = sun in +Y? empirically: rotation measured from +Y toward +X... )
    # Nishita: sun_rotation 0 points the sun towards -Y? We set it to match compass azimuth with X=east, Y=north.
    sky.sun_rotation = sun_rotation_for(azimuth)
    sky.altitude = altitude
    sky.air_density = air
    sky.dust_density = dust
    sky.ozone_density = ozone
    sky.sun_disc = sun_disc
    sky.sun_intensity = sun_intensity
    sky.sun_size = math.radians(0.545)
    bg = nb.node('ShaderNodeBackground')
    col = sky.outputs['Color']
    if sky_tint is not None:
        col = nb.mix(1.0, col, sky_tint, blend='MULTIPLY')
    if stars > 0:
        col = nb.node('ShaderNodeMix', data_type='RGBA', blend_type='ADD')
        nb.set(col.inputs[0], 1.0)
        nb.set(col.inputs[6], sky.outputs['Color'] if sky_tint is None else nb.mix(1.0, sky.outputs['Color'], sky_tint, blend='MULTIPLY'))
        nb.set(col.inputs[7], star_field(nb, stars))
        col = col.outputs[2]
    nb.set(bg.inputs['Color'], col)
    nb.set(bg.inputs['Strength'], strength)
    nb.link(bg.outputs[0], out.inputs['Surface'])
    if haze_density > 0:
        # NOTE: an infinite world volume would extinguish the sky and the sun lamp completely;
        # use a finite atmospheric slab instead.
        haze_box(haze_density, haze_color, haze_aniso, z1=haze_top, ground_layer=ground_haze)
    sun = None
    if sun_lamp:
        ld = bpy.data.lights.new('Sun', 'SUN')
        ld.angle = math.radians(sun_angle)
        ld.energy = sun_strength if sun_strength is not None else 4.0
        if sun_color:
            ld.color = sun_color
        sun = bpy.data.objects.new('Sun', ld)
        link(sun)
        d = sun_dir(azimuth, elevation)
        from mathutils import Vector
        sun.rotation_mode = 'QUATERNION'
        sun.rotation_quaternion = Vector(d).to_track_quat('Z', 'Y')
    return w, sky, sun


def haze_box(density, color=(0.85, 0.8, 0.72), aniso=0.55, extent=(-6000, -6000, 7000, 6000), z0=-10.0, z1=220.0,
             name='Haze', ground_layer=None):
    """Homogeneous aerial-perspective slab (fast in Cycles).  ground_layer=(density, top) adds a denser low layer."""
    from .util import mesh_from_arrays, box_arrays
    objs = []
    layers = [(name, density, z0, z1)]
    if ground_layer:
        layers.append((name + '_low', ground_layer[0], z0, ground_layer[1]))
    for nm, dens, a, b in layers:
        v, q = box_arrays(((extent[0] + extent[2]) / 2, (extent[1] + extent[3]) / 2, (a + b) / 2),
                          (extent[2] - extent[0], extent[3] - extent[1], b - a))
        ob = mesh_from_arrays(nm, v, quads=q)
        m = new_material(nm + '_mat')
        nbb = NB(m)
        vol = nbb.node('ShaderNodeVolumePrincipled')
        nbb.set(vol.inputs['Color'], (*color, 1.0))
        nbb.set(vol.inputs['Density'], dens)
        nbb.set(vol.inputs['Anisotropy'], aniso)
        nbb.output(volume=vol)
        ob.data.materials.append(m)
        ob.visible_shadow = True
        objs.append(ob)
    return objs


def sun_rotation_for(azimuth_deg):
    """Nishita sun_rotation for a compass azimuth (X=east, Y=north).  Verified on Blender 4.5 / Cycles by
    shadow-bearing calibration (src/shots/calib2.py): the sky sun sits at compass azimuth == sun_rotation."""
    return math.radians(azimuth_deg) % (2 * math.pi)


def star_field(nb, strength=1.0):
    """Procedural stars + Milky Way band on the world sphere (direction-based)."""
    tc = nb.node('ShaderNodeTexCoord')
    d = tc.outputs['Generated']  # world: direction
    # stars: voronoi points at high scale on direction
    v = nb.voronoi(d, scale=420.0, feature='F1', rand=1.0)
    dist = v.outputs['Distance']
    br = nb.separate(v.outputs['Color'])[0]
    star = nb.mul(nb.sub(1.0, nb.smooth(0.0, 0.06, dist)), nb.pw(br, 14.0))
    v2 = nb.voronoi(d, scale=1200.0, feature='F1', rand=1.0)
    star2 = nb.mul(nb.sub(1.0, nb.smooth(0.0, 0.08, v2.outputs['Distance'])), nb.pw(nb.separate(v2.outputs['Color'])[0], 8.0))
    # milky way: band around a tilted great circle
    tilt = nb.vmath('DOT_PRODUCT', d, (0.35, -0.55, 0.76))
    band = nb.sub(1.0, nb.smooth(0.0, 0.28, nb.absf(tilt)))
    cloud = nb.noise(d, scale=6.0, detail=8, rough=0.65).outputs['Fac']
    dust = nb.noise(d, scale=14.0, detail=6, rough=0.6).outputs['Fac']
    mw = nb.mul(band, nb.mul(nb.smooth(0.42, 0.75, cloud), nb.smooth(0.35, 0.6, dust)))
    x, y, z = nb.separate(d)
    above = nb.smooth(-0.02, 0.12, z)
    tot = nb.add(nb.mul(star, 3.0), nb.add(nb.mul(star2, 0.6), nb.mul(mw, 0.25)))
    tot = nb.mul(tot, nb.mul(above, strength))
    col = nb.mix(nb.separate(v.outputs['Color'])[1], (1.0, 0.85, 0.7, 1), (0.75, 0.85, 1.0, 1))
    return nb.mix(1.0, col, (0, 0, 0, 1), blend='MULTIPLY') if False else _scale_col(nb, col, tot)


def _scale_col(nb, col, s):
    n = nb.node('ShaderNodeVectorMath', operation='SCALE')
    nb.set(n.inputs[0], col)
    nb.set(n.inputs['Scale'], s)
    return n.outputs['Vector']


def mist_volume(name, x0, y0, x1, y1, z0, z1, density=0.02, color=(0.9, 0.92, 0.95), falloff=4.0,
                noise_scale=0.01, aniso=0.3, coll=None, anim_speed=0.0):
    """Ground-hugging mist: box domain, density decays with height, broken by noise."""
    from .util import mesh_from_arrays, box_arrays
    v, q = box_arrays(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), (x1 - x0, y1 - y0, z1 - z0))
    ob = mesh_from_arrays(name, v, quads=q, coll=coll)
    m = new_material(name + '_mat')
    nb = NB(m)
    g = nb.geometry()
    pos = g.outputs['Position']
    x, y, z = nb.separate(pos)
    t = nb.node('ShaderNodeValue')
    shift = nb.combine(nb.mul(t.outputs[0], anim_speed), nb.mul(t.outputs[0], anim_speed * 0.3), 0.0)
    p = nb.vmath('ADD', pos, shift)
    n = nb.noise(p, scale=noise_scale, detail=5, rough=0.6).outputs['Fac']
    hz = nb.sub(z, z0)
    fall = nb.math('EXPONENT', nb.mul(hz, -1.0 / falloff * 2.3))
    dens = nb.mul(nb.mul(fall, nb.smooth(0.38, 0.7, n)), density)
    vol = nb.node('ShaderNodeVolumePrincipled')
    nb.set(vol.inputs['Color'], (*color, 1))
    nb.set(vol.inputs['Density'], dens)
    nb.set(vol.inputs['Anisotropy'], aniso)
    nb.output(volume=vol)
    m['time_node'] = t.name
    ob.data.materials.append(m)
    ob.visible_shadow = True
    return ob


def smoke_plume(name, x, y, z, height=25.0, radius=1.2, spread=6.0, density=0.6, lean=(3.0, 1.0),
                color=(0.55, 0.53, 0.5), coll=None, seed=0, glow=0.0):
    """Hearth/kiln smoke column: tall box domain; density = noise * cone envelope, leaning with wind."""
    from .util import mesh_from_arrays, box_arrays
    lx, ly = lean
    bx0 = min(x - spread, x + lx * 1.2 - spread); bx1 = max(x + spread, x + lx * 1.2 + spread)
    by0 = min(y - spread, y + ly * 1.2 - spread); by1 = max(y + spread, y + ly * 1.2 + spread)
    v, q = box_arrays(((bx0 + bx1) / 2, (by0 + by1) / 2, z + height / 2), (bx1 - bx0, by1 - by0, height))
    ob = mesh_from_arrays(name, v, quads=q, coll=coll)
    m = new_material(name + '_mat')
    nb = NB(m)
    g = nb.geometry()
    pos = g.outputs['Position']
    px, py, pz = nb.separate(pos)
    t = nb.node('ShaderNodeValue')
    tv = t.outputs[0]
    hz = nb.div(nb.sub(pz, z), height)  # 0..1
    # centre line leaning with height (wind), slight curl
    cx = nb.add(x, nb.mul(nb.pw(nb.mx(hz, 0.0), 1.4), lx))
    cy = nb.add(y, nb.mul(nb.pw(nb.mx(hz, 0.0), 1.4), ly))
    rad = nb.add(radius, nb.mul(nb.pw(nb.mx(hz, 0.0), 0.8), spread))
    dd = nb.vmath('LENGTH', nb.combine(nb.sub(px, cx), nb.sub(py, cy), 0.0))
    env = nb.sub(1.0, nb.smooth(0.3, 1.0, nb.div(dd, rad)))
    rise = nb.combine(0.0, 0.0, nb.mul(tv, -1.2))
    p2 = nb.vmath('ADD', pos, rise)
    n = nb.noise(p2, scale=0.25, detail=6, rough=0.6, dist=0.8, dims='4D', w=nb.add(nb.mul(tv, 0.05), seed * 1.7)).outputs['Fac']
    fade = nb.mul(nb.smooth(0.0, 0.04, hz), nb.sub(1.0, nb.smooth(0.55, 1.0, hz)))
    dens = nb.mul(nb.mul(env, nb.smooth(0.42, 0.72, n)), nb.mul(fade, density))
    dens = nb.mul(dens, nb.maprange(hz, 0, 1, 1.0, 0.25))
    vol = nb.node('ShaderNodeVolumePrincipled')
    nb.set(vol.inputs['Color'], (*color, 1))
    nb.set(vol.inputs['Density'], dens)
    nb.set(vol.inputs['Anisotropy'], 0.45)
    if glow:
        nb.set(vol.inputs['Emission Strength'], nb.mul(nb.sub(1.0, nb.smooth(0.0, 0.15, hz)), glow))
        nb.set(vol.inputs['Emission Color'], (1.0, 0.45, 0.15, 1))
    nb.output(volume=vol)
    m['time_node'] = t.name
    ob.data.materials.append(m)
    return ob


def drive_time_nodes(fps=24.0):
    """Drive every material Value node registered as mat['time_node'] with scene time (seconds)."""
    for m in bpy.data.materials:
        if 'time_node' in m.keys() and m.node_tree and m['time_node'] in m.node_tree.nodes:
            n = m.node_tree.nodes[m['time_node']]
            if n.outputs[0].is_linked or True:
                try:
                    n.outputs[0].driver_remove('default_value')
                except Exception:
                    pass
                fc = n.outputs[0].driver_add('default_value')
                fc.driver.expression = f'frame/{fps}'
