"""Tiny DSL for building shader node graphs in code.

Sockets may be passed as numbers, tuples or node outputs; helpers create math nodes.
"""
import bpy


class NB:
    def __init__(self, mat_or_tree, clear=True):
        if isinstance(mat_or_tree, bpy.types.Material):
            mat_or_tree.use_nodes = True
            self.t = mat_or_tree.node_tree
        else:
            self.t = mat_or_tree
        if clear:
            self.t.nodes.clear()
        self.x = 0

    # ------------------------------------------------------------------ basics
    def node(self, kind, inputs=None, **props):
        n = self.t.nodes.new(kind)
        n.location = (self.x, 0)
        self.x += 30
        for k, v in props.items():
            setattr(n, k, v)
        for k, v in (inputs or {}).items():
            self.set(n.inputs[k], v)
        return n

    def out(self, n, name=None):
        if hasattr(n, 'outputs') and not isinstance(n, bpy.types.NodeSocket):
            if name is None:
                for o in n.outputs:
                    if o.enabled:
                        return o
                return n.outputs[0]
            return n.outputs[name]
        return n

    def set(self, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.t.links.new(v, sock)
        elif isinstance(v, bpy.types.Node):
            self.t.links.new(self.out(v), sock)
        else:
            try:
                sock.default_value = v
            except (TypeError, ValueError):
                if isinstance(v, (int, float)):
                    sock.default_value = [v] * len(sock.default_value)
                else:
                    raise

    def link(self, a, b):
        self.t.links.new(self.out(a), b)

    # ------------------------------------------------------------------ math
    def math(self, op, a, b=None, c=None, clamp=False):
        n = self.node('ShaderNodeMath', operation=op, use_clamp=clamp)
        self.set(n.inputs[0], a)
        if b is not None:
            self.set(n.inputs[1], b)
        if c is not None:
            self.set(n.inputs[2], c)
        return n.outputs[0]

    def add(self, a, b): return self.math('ADD', a, b)
    def sub(self, a, b): return self.math('SUBTRACT', a, b)
    def mul(self, a, b): return self.math('MULTIPLY', a, b)
    def div(self, a, b): return self.math('DIVIDE', a, b)
    def mad(self, a, b, c): return self.math('MULTIPLY_ADD', a, b, c)
    def floor(self, a): return self.math('FLOOR', a)
    def fract(self, a): return self.math('FRACT', a)
    def absf(self, a): return self.math('ABSOLUTE', a)
    def mn(self, a, b): return self.math('MINIMUM', a, b)
    def mx(self, a, b): return self.math('MAXIMUM', a, b)
    def pw(self, a, b): return self.math('POWER', a, b)
    def sin(self, a): return self.math('SINE', a)
    def modf(self, a, b): return self.math('FLOORED_MODULO', a, b)
    def lt(self, a, b): return self.math('LESS_THAN', a, b)
    def gt(self, a, b): return self.math('GREATER_THAN', a, b)
    def clamp01(self, a): return self.math('MULTIPLY', a, 1.0, clamp=True)

    def smooth(self, e0, e1, x):
        n = self.node('ShaderNodeMapRange', interpolation_type='SMOOTHSTEP')
        self.set(n.inputs['Value'], x)
        self.set(n.inputs['From Min'], e0)
        self.set(n.inputs['From Max'], e1)
        return n.outputs['Result']

    def maprange(self, x, a0, a1, b0, b1, clamp=True):
        n = self.node('ShaderNodeMapRange', clamp=clamp)
        self.set(n.inputs['Value'], x)
        self.set(n.inputs['From Min'], a0)
        self.set(n.inputs['From Max'], a1)
        self.set(n.inputs['To Min'], b0)
        self.set(n.inputs['To Max'], b1)
        return n.outputs['Result']

    def vmath(self, op, a, b=None, scale=None):
        n = self.node('ShaderNodeVectorMath', operation=op)
        self.set(n.inputs[0], a)
        if b is not None:
            self.set(n.inputs[1], b)
        if scale is not None:
            self.set(n.inputs['Scale'], scale)
        out = n.outputs['Value'] if op in ('DOT_PRODUCT', 'LENGTH', 'DISTANCE') else n.outputs['Vector']
        return out

    def combine(self, x, y, z):
        n = self.node('ShaderNodeCombineXYZ')
        self.set(n.inputs[0], x); self.set(n.inputs[1], y); self.set(n.inputs[2], z)
        return n.outputs[0]

    def separate(self, v):
        n = self.node('ShaderNodeSeparateXYZ')
        self.set(n.inputs[0], v)
        return n.outputs[0], n.outputs[1], n.outputs[2]

    def mix(self, fac, a, b, blend='MIX', dtype='RGBA', clamp=True):
        n = self.node('ShaderNodeMix', data_type=dtype, blend_type=blend, clamp_result=clamp)
        if dtype == 'RGBA':
            self.set(n.inputs[0], fac); self.set(n.inputs[6], a); self.set(n.inputs[7], b)
            return n.outputs[2]
        if dtype == 'FLOAT':
            self.set(n.inputs[0], fac); self.set(n.inputs[2], a); self.set(n.inputs[3], b)
            return n.outputs[0]
        self.set(n.inputs[0], fac); self.set(n.inputs[4], a); self.set(n.inputs[5], b)
        return n.outputs[1]

    def ramp(self, fac, stops, interp='LINEAR'):
        """stops: list of (pos, (r,g,b,a))"""
        n = self.node('ShaderNodeValToRGB')
        cr = n.color_ramp
        cr.interpolation = interp
        while len(cr.elements) > len(stops):
            cr.elements.remove(cr.elements[-1])
        while len(cr.elements) < len(stops):
            cr.elements.new(0.5)
        for e, (p, c) in zip(cr.elements, stops):
            e.position = p
            e.color = c if len(c) == 4 else (*c, 1.0)
        self.set(n.inputs[0], fac)
        return n.outputs[0]

    # ------------------------------------------------------------------ textures
    def noise(self, vec=None, scale=5.0, detail=4.0, rough=0.5, lac=2.0, dist=0.0, dims='3D', w=None, ntype='FBM', normalize=True):
        n = self.node('ShaderNodeTexNoise', noise_dimensions=dims)
        try:
            n.noise_type = ntype
            n.normalize = normalize
        except Exception:
            pass
        if vec is not None:
            self.set(n.inputs['Vector'], vec)
        if w is not None and dims in ('1D', '4D'):
            self.set(n.inputs['W'], w)
        self.set(n.inputs['Scale'], scale)
        self.set(n.inputs['Detail'], detail)
        self.set(n.inputs['Roughness'], rough)
        self.set(n.inputs['Lacunarity'], lac)
        self.set(n.inputs['Distortion'], dist)
        return n

    def voronoi(self, vec=None, scale=5.0, feature='F1', metric='EUCLIDEAN', rand=1.0, dims='3D', w=None, smooth=None, detail=0.0):
        n = self.node('ShaderNodeTexVoronoi', feature=feature, distance=metric, voronoi_dimensions=dims)
        if vec is not None:
            self.set(n.inputs['Vector'], vec)
        if w is not None:
            self.set(n.inputs['W'], w)
        self.set(n.inputs['Scale'], scale)
        self.set(n.inputs['Randomness'], rand)
        try:
            self.set(n.inputs['Detail'], detail)
        except KeyError:
            pass
        if smooth is not None:
            self.set(n.inputs['Smoothness'], smooth)
        return n

    def white(self, vec, dims='3D'):
        n = self.node('ShaderNodeTexWhiteNoise', noise_dimensions=dims)
        self.set(n.inputs['Vector'], vec)
        return n

    def wave(self, vec=None, scale=5.0, distortion=0.0, detail=2.0, wtype='BANDS', direction='X', profile='SIN', phase=0.0):
        n = self.node('ShaderNodeTexWave', wave_type=wtype, bands_direction=direction, wave_profile=profile)
        if vec is not None:
            self.set(n.inputs['Vector'], vec)
        self.set(n.inputs['Scale'], scale)
        self.set(n.inputs['Distortion'], distortion)
        self.set(n.inputs['Detail'], detail)
        self.set(n.inputs['Phase Offset'], phase)
        return n

    def geometry(self):
        return self.node('ShaderNodeNewGeometry')

    def texcoord(self):
        return self.node('ShaderNodeTexCoord')

    def attr(self, name, kind='GEOMETRY'):
        n = self.node('ShaderNodeAttribute', attribute_name=name, attribute_type=kind)
        return n

    def objinfo(self):
        return self.node('ShaderNodeObjectInfo')

    def bump(self, height, strength=1.0, distance=0.01, normal=None):
        n = self.node('ShaderNodeBump')
        self.set(n.inputs['Height'], height)
        self.set(n.inputs['Strength'], strength)
        self.set(n.inputs['Distance'], distance)
        if normal is not None:
            self.set(n.inputs['Normal'], normal)
        return n.outputs['Normal']

    def principled(self, **kw):
        n = self.node('ShaderNodeBsdfPrincipled')
        names = {
            'base': 'Base Color', 'rough': 'Roughness', 'metal': 'Metallic', 'ior': 'IOR',
            'normal': 'Normal', 'sss': 'Subsurface Weight', 'sss_radius': 'Subsurface Radius',
            'sss_scale': 'Subsurface Scale', 'spec': 'Specular IOR Level', 'coat': 'Coat Weight',
            'coat_rough': 'Coat Roughness', 'sheen': 'Sheen Weight', 'sheen_tint': 'Sheen Tint',
            'sheen_rough': 'Sheen Roughness', 'trans': 'Transmission Weight', 'alpha': 'Alpha',
            'emit': 'Emission Color', 'emit_str': 'Emission Strength', 'aniso': 'Anisotropic',
            'coat_normal': 'Coat Normal',
        }
        for k, v in kw.items():
            self.set(n.inputs[names.get(k, k)], v)
        return n

    def output(self, surface=None, volume=None, displacement=None, target='ALL'):
        n = self.node('ShaderNodeOutputMaterial', target=target)
        if surface is not None:
            self.set(n.inputs['Surface'], surface)
        if volume is not None:
            self.set(n.inputs['Volume'], volume)
        if displacement is not None:
            self.set(n.inputs['Displacement'], displacement)
        return n

    def displacement(self, height, scale=0.01, mid=0.5, normal=None):
        n = self.node('ShaderNodeDisplacement')
        self.set(n.inputs['Height'], height)
        self.set(n.inputs['Scale'], scale)
        self.set(n.inputs['Midlevel'], mid)
        if normal is not None:
            self.set(n.inputs['Normal'], normal)
        return n.outputs[0]

    def mixshader(self, fac, a, b):
        n = self.node('ShaderNodeMixShader')
        self.set(n.inputs[0], fac)
        self.set(n.inputs[1], a)
        self.set(n.inputs[2], b)
        return n.outputs[0]

    def addshader(self, a, b):
        n = self.node('ShaderNodeAddShader')
        self.set(n.inputs[0], a)
        self.set(n.inputs[1], b)
        return n.outputs[0]

    def hsv(self, col, h=0.5, s=1.0, v=1.0):
        n = self.node('ShaderNodeHueSaturation')
        self.set(n.inputs['Hue'], h); self.set(n.inputs['Saturation'], s)
        self.set(n.inputs['Value'], v); self.set(n.inputs['Color'], col)
        return n.outputs[0]


def new_material(name):
    m = bpy.data.materials.get(name)
    if m is None:
        m = bpy.data.materials.new(name)
    m.use_nodes = True
    return m
