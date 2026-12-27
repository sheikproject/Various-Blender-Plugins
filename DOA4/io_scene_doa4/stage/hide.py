"""Stage objects that fade out while they stand between the camera and the fighters.

The game's own system: a stage's dat holds a test mesh per object ('XVP' block); every frame
82549A30 tests the line from the camera to each fighter and a ball round the camera against
them, moves the object's opacity by 0.1, and the draw function 8254A8F8 uses it. A new stage gets
the same block and one record per object, with a mark doa4mods 1.13 looks for at the file's end."""

import struct
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from ..exporting.buffers import _decode_strip_triangles
from ..formats.resources import _decl_info, _find_model_bases, _read_resource_data_offsets
from ..formats.stage_dat import _dat_trailer
from ..formats.vertex import D3D_FLOAT3

MARK = b"D4HI"
MAX_HIDE = 250                      # the render object keeps its entry in one byte, FF = none
NEAR = 20.0                         # metres from the floor: a camera is never behind anything further away
BIG = 40.0                          # radius: the game's own lists have pieces up to 35 m (KYN two of 49), no surroundings


def _objects(raw, xprbase=0xC):
    """{object number: (vertices, triangles)} of a stage tpr, in game space"""
    mdl, tm = _find_model_bases(raw, xprbase)
    vt, it, _vr, _ir = _read_resource_data_offsets(raw, xprbase)
    out = {}
    tab = struct.unpack_from('>L', raw, mdl + 0x20)[0]
    for k in range(struct.unpack_from('>L', raw, mdl + 0x14)[0]):
        ob = mdl + struct.unpack_from('>L', raw, mdl + tab + 4 * k)[0]
        mc, mt = struct.unpack_from('>L', raw, ob + 0x14)[0], struct.unpack_from('>L', raw, ob + 0x20)[0]
        V, F, n, solid = [], [], 0, 0
        for mo in struct.unpack_from('>%dL' % mc, raw, ob + mt) if mc else ():
            _m, _u, d, _z, st, cn = struct.unpack_from('>6L', raw, ob + mo)
            di = _decl_info(raw, xprbase, mdl, k, d)
            pl = next(((o, dt) for o, dt, u, l, _p in di['layers'] if u == 0 and l == 0), None)
            if pl is None or pl[1] != D3D_FLOAT3 or not di['idx_count']:
                continue
            idx = struct.unpack_from('>%dH' % di['idx_count'], raw, tm + it[int(di['ibuf_index'])])
            tris = _decode_strip_triangles(list(idx[st:st + cn]))
            used = sorted({i for t in tris for i in t})
            if struct.unpack_from('>L', raw, ob + mo + 0x50)[0] != 1 or struct.unpack_from('>L', raw, ob + mo + 0x58)[0] != 1:
                solid += len(tris)                          # added light (a glow) hides nothing
            if not used:
                continue
            at = {i: n + j for j, i in enumerate(used)}
            vb, size = tm + vt[int(di['vbuf_index'])], int(di['vsize'])
            V += [struct.unpack_from('>3f', raw, vb + i * size + pl[0]) for i in used]
            F += [tuple(at[i] for i in t) for t in tris]
            n = len(V)
        if F and 2 * solid >= len(F):
            # corners of one place are one point: the test mesh stays small
            v, inv = np.unique(np.array(V, np.float32), axis=0, return_inverse=True)
            f = inv.reshape(-1)[np.array(F)]
            f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
            if len(f):
                out[k] = (v, f)
    return out


def _floor(dat, start):
    """the collision floor of the new stage: (vertices, triangles), or a flat 60 m square without one"""
    if start and start.get('offset') is not None:
        at = int(start['offset'])
        v0, t0 = struct.unpack_from('>2L', dat, at)
        V = np.frombuffer(dat, '>f4', int(start['nv']) * 4, at + v0).reshape(-1, 4)[:, :3].astype(np.float64)   # x y z 1
        T = np.frombuffer(dat, '>u2', int(start['nt']) * 4, at + t0).reshape(-1, 4)[:, :3].astype(np.int64)
        T = T[(T < len(V)).all(1)]
        if len(T):
            return V, T
    return np.array([(-30, 0, -30), (30, 0, -30), (30, 0, 30), (-30, 0, 30)], float), np.array([(0, 1, 2), (0, 2, 3)])


def _choose(objs, V, T, skip):
    """(objects that may fade, objects left out because the fighters stand on them)"""
    floor = BVHTree.FromPolygons(V.tolist(), T.tolist())
    spots = V[T].mean(1)
    spots = spots[::max(1, len(spots) // 60)]
    top = float(V[:, 1].max()) + 50.0
    fade, ground = [], []
    for k, (v, f) in objs.items():
        if k in skip:
            continue
        p = v[f].astype(np.float64)
        n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        area = np.linalg.norm(n, axis=1) / 2
        flat = np.abs(n[:, 1]) / 2 > 0.7 * area
        c, stood = p.mean(1), 0.0
        for i in np.nonzero(flat & (area > 1e-6))[0]:
            h = floor.ray_cast(Vector((c[i, 0], top, c[i, 2])), Vector((0, -1, 0)))
            if h[0] is not None and abs(h[0].y - c[i, 1]) < 0.35:
                stood += area[i]
        if np.linalg.norm((v.max(0) - v.min(0)) / 2) > BIG:
            continue
        if stood > 1.0 and (stood > 0.05 * area.sum() or stood > 20.0):
            ground.append(k)
            continue
        t = BVHTree.FromPolygons(v.tolist(), f.tolist())
        if any(t.find_nearest(Vector(s), NEAR)[0] is not None for s in spots):
            fade.append(k)
    return fade, ground


def _light(v, f, few=60):
    """the same shape with fewer triangles: the game goes over all of them, several times a frame, and nobody sees
    the mesh. Half of the triangles go, unless that moves a point of the shape by more than 0.25 m"""
    if len(f) <= few:
        return v, f
    me = bpy.data.meshes.new("doa_hide")
    me.from_pydata(v.tolist(), [], f.tolist())
    ob = bpy.data.objects.new("doa_hide", me)
    bpy.context.scene.collection.objects.link(ob)
    mod = ob.modifiers.new("fewer", 'DECIMATE')
    best = (v, f)
    try:
        for part in (0.75, 0.6, 0.5):
            mod.ratio = max(part, few / len(f))
            m2 = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
            m2.calc_loop_triangles()
            v2 = np.array([q.co[:] for q in m2.vertices], np.float32).reshape(-1, 3)
            f2 = np.array([t.vertices[:] for t in m2.loop_triangles], np.int64).reshape(-1, 3)
            if not len(f2) or len(f2) >= len(f):
                break
            tree = BVHTree.FromPolygons(v2.tolist(), f2.tolist())
            if max(tree.find_nearest(q)[3] for q in v[np.unique(f)].tolist()) > 0.25:
                break
            best = (v2, f2)
    finally:
        bpy.data.objects.remove(ob)
        bpy.data.meshes.remove(me)
    return best


def _block(objs, fade, base):
    """the 'XVP' block, the manager (0xA0) and its records (0xB0 each) for file offset `base`"""
    out = bytearray(struct.pack('>4s4s2LL', b"\0XVP", b"0010", 0, 0, len(fade)) + bytes(4 * len(fade)))
    out += bytes(-len(out) % 8)
    for i, k in enumerate(fade):
        v, f = _light(*objs[k])
        struct.pack_into('>L', out, 0x14 + 4 * i, len(out))
        c = (v.min(0) + v.max(0)) / 2
        r = float(np.linalg.norm(v - c, axis=1).max())
        tri = 0x20 + 4 + 12 * len(v)
        out += struct.pack('>4s4s2L4f', b"\0LPV", b"1010", 0x20, tri, *(float(x) for x in c), r)
        out += struct.pack('>L', len(v)) + v.astype('>f4').tobytes()
        out += struct.pack('>L', len(f)) + f.astype('>u4').tobytes()
        out += bytes(-len(out) % 8)
    out += bytes(-(base + len(out)) % 16)
    man = base + len(out)
    out += bytes(0xA0)
    one = struct.pack('>16f', 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)
    for i, k in enumerate(fade):
        # entry, seen twice, opacity twice, lowest opacity, no condition, on, line test, the render object
        out += struct.pack('>3L3f3LL2L', i, 1, 1, 1.0, 1.0, 0.0, 0, 1, 1, k, 0, 0) + one + one
    return bytes(out) + struct.pack('>3L4s', base, man, len(fade), MARK)


def add_hide_block(tpr, dat, start, report):
    """write the fade data of a new stage's objects into its dat"""
    raw = Path(dat).read_bytes()
    end = _dat_trailer(raw)[2]
    tail, body = raw[end:], raw[:end]
    if body[-4:] == MARK:                                # an earlier export's block
        body = body[:struct.unpack_from('>L', body, len(body) - 16)[0]]
    body += bytes(-len(body) % 16)
    skip = {int(o.name[3:].split('.')[0]) for o in bpy.data.objects
            if (o.get("DOA_DRAWN_BY_MODS") or o.get("DOA_NO_FADE")) and o.name[:3] == "OBJ" and o.name[3:].split('.')[0].isdigit()}
    objs = _objects(Path(tpr).read_bytes())
    fade, ground = _choose(objs, *_floor(raw, start), skip)
    if len(fade) > MAX_HIDE:
        report['warnings'].append("%d objects could fade out in front of the camera, the game takes %d: the rest "
                                  "always stay visible" % (len(fade), MAX_HIDE))
        fade = fade[:MAX_HIDE]
    Path(dat).write_bytes(body + (_block(objs, fade, len(body)) if fade else b"") + tail)
    report['_fade'] = fade
    report['warnings'].append(
        "%d objects fade out while they stand between the camera and the fighters, as in the game's own stages. A "
        "whole object fades at once, so keep walls and props as separate objects. Objects the fighters stand on never "
        "fade%s" % (len(fade), ": " + ", ".join("OBJ%02d" % k for k in ground[:12]) if ground else ""))
