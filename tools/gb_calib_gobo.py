"""Calibration (Great Bath agent): which space does TexCoord.Normal use in a Cycles spot-light shader?
Renders a top view of a plane lit by a spot rotated 30 deg about Z.  Red where n.x/(-n.z)>0, green where n.y/(-n.z)>0,
blue stripe where |x/z| < 0.02 (thin cross along local Y axis)."""
import bpy, math, sys, os
from mathutils import Vector
bpy.ops.wm.read_factory_settings(use_empty=True)
scn = bpy.context.scene
argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
out = argv[0] if argv else '/content/film/out/gb_calib'
os.makedirs(out, exist_ok=True)
me = bpy.data.meshes.new('pl'); me.from_pydata([(-6, -6, 0), (6, -6, 0), (6, 6, 0), (-6, 6, 0)], [], [(0, 1, 2, 3)])
pl = bpy.data.objects.new('pl', me); scn.collection.objects.link(pl)
m = bpy.data.materials.new('w'); m.use_nodes = True
me.materials.append(m)
# marker: small cube at +X (east) to orient the image
bpy.ops.mesh.primitive_cube_add(size=0.6, location=(4.5, 0, 0.3))
bpy.ops.mesh.primitive_cube_add(size=0.3, location=(0, 4.5, 0.15))
for rot, tag in ((0.0, 'r0'), (30.0, 'r30'), (-30.0, 'tiltx')):
    for o in list(bpy.data.objects):
        if o.type == 'LIGHT':
            bpy.data.objects.remove(o)
    ld = bpy.data.lights.new('spot', 'SPOT'); ld.spot_size = math.radians(70); ld.spot_blend = 0.0; ld.shadow_soft_size = 0.0
    ld.energy = 30000
    try: ld.use_soft_falloff = False
    except Exception: pass
    lo = bpy.data.objects.new('spot', ld); scn.collection.objects.link(lo)
    lo.location = (0, 0, 10)
    if tag == 'tiltx':
        lo.rotation_euler = (math.radians(20), 0, 0)
    else:
        lo.rotation_euler = (0, 0, math.radians(rot))
    ld.use_nodes = True
    nt = ld.node_tree; nt.nodes.clear()
    tc = nt.nodes.new('ShaderNodeTexCoord'); sep = nt.nodes.new('ShaderNodeSeparateXYZ')
    nt.links.new(tc.outputs['Normal'], sep.inputs[0])
    def mathn(op, a, b):
        n = nt.nodes.new('ShaderNodeMath'); n.operation = op
        for i, v in enumerate((a, b)):
            if isinstance(v, (int, float)): n.inputs[i].default_value = v
            else: nt.links.new(v, n.inputs[i])
        return n.outputs[0]
    negz = mathn('MULTIPLY', sep.outputs[2], -1.0)
    u = mathn('DIVIDE', sep.outputs[0], negz); v = mathn('DIVIDE', sep.outputs[1], negz)
    r = mathn('GREATER_THAN', u, 0.0); g = mathn('GREATER_THAN', v, 0.0)
    b = mathn('LESS_THAN', mathn('ABSOLUTE', u, 0.0), 0.02)
    cmb = nt.nodes.new('ShaderNodeCombineColor')
    nt.links.new(mathn('ADD', mathn('MULTIPLY', r, 0.8), 0.1), cmb.inputs[0])
    nt.links.new(mathn('ADD', mathn('MULTIPLY', g, 0.8), 0.1), cmb.inputs[1])
    nt.links.new(mathn('ADD', mathn('MULTIPLY', b, 0.9), 0.05), cmb.inputs[2])
    em = nt.nodes.new('ShaderNodeEmission'); nt.links.new(cmb.outputs[0], em.inputs['Color'])
    o = nt.nodes.new('ShaderNodeOutputLight'); nt.links.new(em.outputs[0], o.inputs[0])
    cd = bpy.data.cameras.new('c'); cd.type = 'ORTHO'; cd.ortho_scale = 13
    cam = bpy.data.objects.new('c', cd); scn.collection.objects.link(cam); cam.location = (0, 0, 20); scn.camera = cam
    scn.render.engine = 'CYCLES'
    prefs = bpy.context.preferences.addons['cycles'].preferences
    try:
        prefs.compute_device_type = 'CUDA'; prefs.get_devices()
        for d in prefs.devices: d.use = d.type == 'CUDA'
        scn.cycles.device = 'GPU'
    except Exception as e: print(e)
    scn.cycles.samples = 16; scn.render.resolution_x = scn.render.resolution_y = 256
    scn.view_settings.view_transform = 'Standard'
    scn.render.filepath = os.path.join(out, f'still_{tag}.png')
    bpy.ops.render.render(write_still=True)
    print('done', tag)
