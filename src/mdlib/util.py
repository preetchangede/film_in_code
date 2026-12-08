"""Core helpers: scene reset, fast numpy->mesh, collections, RNG."""
import math
import bpy
import numpy as np


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scn = bpy.context.scene
    scn.unit_settings.system = 'METRIC'
    return scn


def collection(name, parent=None):
    if name in bpy.data.collections:
        return bpy.data.collections[name]
    c = bpy.data.collections.new(name)
    (parent or bpy.context.scene.collection).children.link(c)
    return c


def link(obj, coll=None):
    (coll or bpy.context.scene.collection).objects.link(obj)
    return obj


def mesh_from_arrays(name, verts, faces=None, quads=None, tris=None, smooth=False,
                     uvs=None, coll=None, face_attrs=None, point_attrs=None, materials=None,
                     mat_index=None, obj=True):
    """Build a mesh fast.  verts: (N,3).  Either quads (M,4), tris (M,3) or a list `faces`
    of variable length.  uvs: per-loop (L,2).  face_attrs: {name: (M,) float or (M,3) color}."""
    verts = np.asarray(verts, dtype=np.float32).reshape(-1, 3)
    me = bpy.data.meshes.new(name)
    if faces is not None and quads is None and tris is None:
        me.from_pydata(verts.tolist(), [], [list(map(int, f)) for f in faces])
    else:
        idx = np.asarray(quads if quads is not None else tris, dtype=np.int32)
        k = idx.shape[1]
        me.vertices.add(len(verts))
        me.vertices.foreach_set("co", verts.ravel())
        me.loops.add(idx.size)
        me.loops.foreach_set("vertex_index", idx.ravel())
        me.polygons.add(len(idx))
        me.polygons.foreach_set("loop_start", np.arange(0, idx.size, k, dtype=np.int32))
        me.update(calc_edges=True)
    if uvs is not None:
        uvl = me.uv_layers.new(name="UVMap")
        uvl.data.foreach_set("uv", np.asarray(uvs, dtype=np.float32).ravel())
    if face_attrs:
        for an, arr in face_attrs.items():
            arr = np.asarray(arr, dtype=np.float32)
            if arr.ndim == 1:
                a = me.attributes.new(an, 'FLOAT', 'FACE')
                a.data.foreach_set("value", arr)
            else:
                a = me.attributes.new(an, 'FLOAT_VECTOR', 'FACE')
                a.data.foreach_set("vector", arr[:, :3].ravel())
    if point_attrs:
        for an, arr in point_attrs.items():
            arr = np.asarray(arr, dtype=np.float32)
            if arr.ndim == 1:
                a = me.attributes.new(an, 'FLOAT', 'POINT')
                a.data.foreach_set("value", arr)
            else:
                a = me.attributes.new(an, 'FLOAT_VECTOR', 'POINT')
                a.data.foreach_set("vector", arr[:, :3].ravel())
    if materials:
        for m in materials:
            me.materials.append(m)
        if mat_index is not None:
            me.polygons.foreach_set("material_index", np.asarray(mat_index, dtype=np.int32))
    if smooth:
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), dtype=bool))
    me.validate(clean_customdata=False)
    if not obj:
        return me
    ob = bpy.data.objects.new(name, me)
    link(ob, coll)
    return ob


def box_arrays(c, s, bevel=0.0):
    """Axis-aligned box centred at c with size s -> (verts, quads)."""
    cx, cy, cz = c
    sx, sy, sz = [x * 0.5 for x in s]
    v = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                  [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], dtype=np.float32)
    v = v * np.array([sx, sy, sz]) + np.array([cx, cy, cz])
    q = np.array([[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])
    return v, q


class MeshAccum:
    """Accumulate many small quad/tri primitives into one mesh with per-face attributes."""

    def __init__(self):
        self.v = []
        self.q = []
        self.t = []
        self.nv = 0
        self.fa_q = {}
        self.fa_t = {}
        self.mi_q = []
        self.mi_t = []

    def add(self, verts, quads=None, tris=None, attrs=None, mat=0):
        verts = np.asarray(verts, dtype=np.float32)
        if quads is not None and len(quads):
            q = np.asarray(quads, dtype=np.int32) + self.nv
            self.q.append(q)
            self.mi_q.append(np.full(len(q), mat, np.int32))
            for k, val in (attrs or {}).items():
                self.fa_q.setdefault(k, []).append(np.broadcast_to(np.asarray(val, np.float32), (len(q),) + np.shape(val)).copy())
        if tris is not None and len(tris):
            t = np.asarray(tris, dtype=np.int32) + self.nv
            self.t.append(t)
            self.mi_t.append(np.full(len(t), mat, np.int32))
            for k, val in (attrs or {}).items():
                self.fa_t.setdefault(k, []).append(np.broadcast_to(np.asarray(val, np.float32), (len(t),) + np.shape(val)).copy())
        self.v.append(verts)
        self.nv += len(verts)

    def add_batch(self, verts, quads, attrs=None, mat=0):
        """verts (B,V,3), quads (Q,4) local indices shared by every element; attrs {k:(B,)}"""
        B, V, _ = verts.shape
        off = (np.arange(B, dtype=np.int32) * V + self.nv)[:, None, None]
        q = (np.asarray(quads, np.int32)[None] + off).reshape(-1, 4)
        self.v.append(verts.reshape(-1, 3).astype(np.float32))
        self.q.append(q)
        self.mi_q.append(np.full(len(q), mat, np.int32))
        nq = len(quads)
        for k, val in (attrs or {}).items():
            val = np.asarray(val, np.float32)
            self.fa_q.setdefault(k, []).append(np.repeat(val, nq, axis=0))
        self.nv += B * V

    def build(self, name, coll=None, materials=None, smooth=False):
        if self.nv == 0:
            return None
        verts = np.concatenate(self.v)
        objs = []
        # quads and tris go into one mesh via from_pydata only if tris exist; prefer quads
        if self.t:
            # convert tris to degenerate-free polygons via generic path
            faces = []
            if self.q:
                faces += np.concatenate(self.q).tolist()
            faces += np.concatenate(self.t).tolist()
            fa = {}
            keys = set(self.fa_q) | set(self.fa_t)
            for k in keys:
                parts = []
                if self.q:
                    parts += self.fa_q.get(k, [])
                parts += self.fa_t.get(k, [])
                fa[k] = np.concatenate(parts)
            mi = np.concatenate(self.mi_q + self.mi_t) if (self.mi_q or self.mi_t) else None
            return mesh_from_arrays(name, verts, faces=faces, coll=coll, face_attrs=fa,
                                    materials=materials, mat_index=mi, smooth=smooth)
        q = np.concatenate(self.q)
        fa = {k: np.concatenate(v) for k, v in self.fa_q.items()}
        mi = np.concatenate(self.mi_q)
        return mesh_from_arrays(name, verts, quads=q, coll=coll, face_attrs=fa,
                                materials=materials, mat_index=mi, smooth=smooth)


def look_at(obj, target, roll=0.0):
    from mathutils import Vector
    d = Vector(target) - obj.location
    obj.rotation_mode = 'QUATERNION'
    q = d.to_track_quat('-Z', 'Y')
    obj.rotation_quaternion = q
    if roll:
        from mathutils import Quaternion
        obj.rotation_quaternion = q @ Quaternion((0, 0, 1), roll)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def hexcol(h, alpha=1.0):
    """sRGB hex -> linear RGBA tuple."""
    h = h.lstrip('#')
    c = [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    lin = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    return (lin[0], lin[1], lin[2], alpha)


def rng(seed):
    return np.random.default_rng(seed)
