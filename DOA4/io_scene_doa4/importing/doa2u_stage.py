"""Stages of Dead or Alive 2 Ultimate (.xpr)."""

import math
import os
import struct

import bpy
import numpy as np

from ..formats.vertex import _game_to_blender_axes
from ..stage.collision_kinds import _coll_material


# ---------------------------------------------------------------------------
# Main importer
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# DOA2 Ultimate (Xbox) stages - stage_XX.xpr (XPR0, little-endian)
# Reader from the user's doa2u_xpr_importer 0.6.1 (same format notes):
#   XPR0 {magic, total, header size}; user data at 0x0C holds 'MDL\0' at
#   0x14: +4 object count, object table at 0x28 (absolute offsets). OBJ:
#   +0x10 bounding sphere, +0x20 {vertex count, vertex offset, index count,
#   index offset}; 32-byte vertices {pos, normal, uv} (36 with a blend
#   weight when OBJ+4 == 1); u16 strips; material blocks from OBJ+0xA0
#   (0x8000000x tag, +4 size, +0x64 stages, +0x6C ARGB, +0x70 texture,
#   last 16 bytes {stride, first index, triangles, cull}). D3D texture
#   headers follow the user data (common & 0x70000 == 0x40000, 20 bytes):
#   +4 data offset (after the header), +0xC format word, +0x10 size.
# ---------------------------------------------------------------------------
class _D2UTex(object):
    def __init__(self, index, fmt, width, height, offset):
        self.index, self.fmt, self.width, self.height, self.offset = index, fmt, width, height, offset


class _D2UPart(object):
    def __init__(self, index):
        self.index = index
        self.positions, self.normals, self.uvs, self.submeshes = [], [], [], []
        self.colors = None     # Pre-lit stage pieces (D3DCOLOR per vertex)


def _d2u_strip(idx, start, end):
    tris = []
    for i in range(start, end - 2):
        a, b, c = idx[i], idx[i + 1], idx[i + 2]
        if a == b or b == c or a == c:
            continue
        # D3D: clockwise front faces - Blender's counter-clockwise order (the
        # stored normals agree; v3.60.0 had them reversed)
        tris.append((a, b, c) if not ((i - start) & 1) else (a, c, b))
    return tris


def _d2u_read(d):
    u = lambda o: struct.unpack_from('<I', d, o)[0]
    if d[:4] != b'XPR0' or d[0x14:0x18] != b'MDL\x00':
        raise ValueError("not a DOA2 Ultimate XPR0 model")
    hsize, ud_size, n = u(8), u(0x10), u(0x18)
    offs = struct.unpack_from('<%dI' % n, d, 0x28)
    parts = []
    for i, o in enumerate(offs):
        if d[o:o + 4] != b'OBJ\x00':
            raise ValueError("bad OBJ at 0x%X" % o)
        p = _D2UPart(i)
        if u(o + 0x20) != 0 and u(o + 0x30) != 0 and u(o + 4) == 0:
            # BOTH buffers (AG1N 34 = the pavilion floor, 93, 141, 142, 149): lit
            # 32-byte vertices at +0x20 and pre-lit 24-byte ones at +0x30; each block's trailer
            # stride says which (0x20 lit, 0x10018 pre-lit). Before, only the lit one was read:
            # the pavilion's wood / stone floor (pre-lit) was lost, its shadow-map layer kept.
            nv, vb, ni, ib = struct.unpack_from('<4I', d, o + 0x20)
            nv2, vb2, ni2, ib2 = struct.unpack_from('<4I', d, o + 0x30)
            cols = []
            for k in range(nv2):
                x, y, z, c, tu, tv = struct.unpack_from('<3fI2f', d, vb2 + 24 * k)
                cols.append(((c >> 16) & 255, (c >> 8) & 255, c & 255, (c >> 24) & 255))
            mean = tuple(int(sum(c[j] for c in cols) / max(len(cols), 1)) for j in range(3)) + (255,)
            for k in range(nv):
                v = struct.unpack_from('<8f', d, vb + 32 * k)
                p.positions.append(v[0:3]); p.normals.append(v[3:6]); p.uvs.append((v[6], 1.0 + v[7]))
            p.colors = [mean] * nv
            for k in range(nv2):
                x, y, z, c, tu, tv = struct.unpack_from('<3fI2f', d, vb2 + 24 * k)
                p.positions.append((x, y, z)); p.normals.append((0.0, 1.0, 0.0)); p.uvs.append((tu, 1.0 + tv))
            p.colors += cols
            idx = struct.unpack_from('<%dH' % ni, d, ib)
            idx2 = tuple(k + nv for k in struct.unpack_from('<%dH' % ni2, d, ib2))
            b = o + 0xA0
            while (u(b) & 0xFFFFFFF0) == 0x80000000:
                flags, size = u(b) & 0xF, u(b + 4)
                nst, argb = u(b + 0x64), u(b + 0x6C)
                tex = u(b + 0x70) if nst > 0 else None
                stride, start, ntri, cull = struct.unpack_from('<4I', d, b + size - 16)
                ix, nix = (idx2, ni2) if stride & 0x10000 else (idx, ni)
                col = (((argb >> 16) & 255) / 255.0, ((argb >> 8) & 255) / 255.0, (argb & 255) / 255.0)
                mat_a = struct.unpack_from('<f', d, b + 0x2C)[0]
                op0 = u(b + 0x78) if nst > 0 else 0
                p.submeshes.append((tex, bool(flags & 1), _d2u_strip(ix, start, min(nix, start + ntri + 2)), cull == 0, col,
                                    bool(flags & 1) and op0 == 3, max(0.0, min(1.0, mat_a))))
                b += size
            parts.append(p)
            continue
        if u(o + 0x20) == 0 and u(o + 0x30) != 0:
            # Pre-lit stage pieces (AG1N: 92 of 200, the whole architecture) keep
            # their buffers at +0x30: 24-byte vertices {pos, D3DCOLOR baked light, uv}
            nv, vb, ni, ib = struct.unpack_from('<4I', d, o + 0x30)
            p.colors = []
            for k in range(nv):
                x, y, z, c, tu, tv = struct.unpack_from('<3fI2f', d, vb + 24 * k)
                p.positions.append((x, y, z))
                p.normals.append((0.0, 1.0, 0.0))
                p.uvs.append((tu, 1.0 + tv))
                p.colors.append(((c >> 16) & 255, (c >> 8) & 255, c & 255, (c >> 24) & 255))
            blended, st = False, None
        else:
            nv, vb, ni, ib = struct.unpack_from('<4I', d, o + 0x20)
            blended = u(o + 4) == 1
            st = 36 if blended else 32
        for k in range(nv if st else 0):
            v = struct.unpack_from('<9f' if blended else '<8f', d, vb + st * k)
            if blended:
                v = v[0:3] + v[4:9]
            p.positions.append(v[0:3])
            p.normals.append(v[3:6])
            p.uvs.append((v[6], v[7] if blended else 1.0 + v[7]))
        idx = struct.unpack_from('<%dH' % ni, d, ib)
        b = o + 0xA0
        while (u(b) & 0xFFFFFFF0) == 0x80000000:
            flags, size = u(b) & 0xF, u(b + 4)
            nst, argb = u(b + 0x64), u(b + 0x6C)
            tex = u(b + 0x70) if nst > 0 else None
            _stride, start, ntri, cull = struct.unpack_from('<4I', d, b + size - 16)
            col = (((argb >> 16) & 255) / 255.0, ((argb >> 8) & 255) / 255.0, (argb & 255) / 255.0)
            # D3DMATERIAL8 at +0x20 (diffuse alpha +0x2C: DOA2's see-through water,
            # streams, glass - their DXT1 textures have no alpha) and stage 0's colour op
            # (+0x78: 3 = added on top - fireflies, lantern glows)
            mat_a = struct.unpack_from('<f', d, b + 0x2C)[0]
            op0 = u(b + 0x78) if nst > 0 else 0
            p.submeshes.append((tex, bool(flags & 1), _d2u_strip(idx, start, min(ni, start + ntri + 2)), cull == 0, col,
                                bool(flags & 1) and op0 == 3, max(0.0, min(1.0, mat_a))))
            b += size
        parts.append(p)
    texs, o = [], 0x14 + ud_size
    while o + 4 <= len(d):
        common = u(o)
        if common == 0xFFFFFFFF:
            break
        if common & 0x00070000 == 0x00040000:
            fw, size = u(o + 12), u(o + 16)
            w, h = 1 << ((fw >> 20) & 0xF), 1 << ((fw >> 24) & 0xF)
            if size:
                w, h = (size & 0xFFF) + 1, ((size >> 12) & 0xFFF) + 1
            texs.append(_D2UTex(len(texs), (fw >> 8) & 0xFF, w, h, hsize + u(o + 4)))
            o += 20
        else:
            o += 12
    return parts, texs


def _d2u_dxt(d, o, w, h, fmt):
    """DXT1 / 3 / 5 (Xbox: linear blocks) -> (h, w, 4) uint8, top row first."""
    bw, bh = max(1, w // 4), max(1, h // 4)
    bsz = 8 if fmt == 0x0C else 16
    blk = np.frombuffer(d, np.uint8, bw * bh * bsz, o).reshape(bw * bh, bsz)
    cb = blk[:, -8:]
    c0 = cb[:, 0].astype(np.uint32) | (cb[:, 1].astype(np.uint32) << 8)
    c1 = cb[:, 2].astype(np.uint32) | (cb[:, 3].astype(np.uint32) << 8)
    bits = (cb[:, 4].astype(np.uint32) | (cb[:, 5].astype(np.uint32) << 8) | (cb[:, 6].astype(np.uint32) << 16)
            | (cb[:, 7].astype(np.uint32) << 24))

    def c565(c):
        r, g, b = (c >> 11) & 31, (c >> 5) & 63, c & 31
        return np.stack([(r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)], 1).astype(np.int32)
    a, b = c565(c0), c565(c1)
    four = (c0 > c1) | (fmt != 0x0C)
    pal = np.zeros((len(blk), 4, 4), np.int32)
    pal[:, 0, :3], pal[:, 1, :3] = a, b
    pal[:, 2, :3] = np.where(four[:, None], (2 * a + b) // 3, (a + b) // 2)
    pal[:, 3, :3] = np.where(four[:, None], (a + 2 * b) // 3, 0)
    pal[:, :, 3] = 255
    pal[:, 3, 3] = np.where(four, 255, 0)
    sel = (bits[:, None] >> (2 * np.arange(16, dtype=np.uint32))[None, :]) & 3
    px = np.take_along_axis(pal, sel[:, :, None].astype(np.int64).repeat(4, 2), 1)      # (n, 16, 4)
    if fmt == 0x0F:
        a0, a1 = blk[:, 0].astype(np.int32), blk[:, 1].astype(np.int32)
        ab = np.zeros(len(blk), np.uint64)
        for k in range(6):
            ab |= blk[:, 2 + k].astype(np.uint64) << np.uint64(8 * k)
        ap = np.zeros((len(blk), 8), np.int32)
        ap[:, 0], ap[:, 1] = a0, a1
        big = a0 > a1
        for i in range(6):
            ap[:, 2 + i] = np.where(big, ((6 - i) * a0 + (i + 1) * a1) // 7,
                                    (((4 - i) * a0 + (i + 1) * a1) // 5) if i < 4 else (0 if i == 4 else 255))
        asel = ((ab[:, None] >> (np.uint64(3) * np.arange(16, dtype=np.uint64))[None, :]) & np.uint64(7)).astype(np.int64)
        px[:, :, 3] = np.take_along_axis(ap, asel, 1)
    elif fmt == 0x0E:
        ab = np.zeros(len(blk), np.uint64)
        for k in range(8):
            ab |= blk[:, k].astype(np.uint64) << np.uint64(8 * k)
        px[:, :, 3] = (((ab[:, None] >> (np.uint64(4) * np.arange(16, dtype=np.uint64))[None, :]) & np.uint64(15))
                       .astype(np.int32) * 17)
    out = px.reshape(bh, bw, 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(bh * 4, bw * 4, 4)
    return out[:h, :w].astype(np.uint8)


def _d2u_unswizzle_idx(w, h):
    mx = my = 0
    bit, i, j = 1, 1, 1
    while i < w or j < h:
        if i < w:
            mx |= bit
            bit <<= 1
            i <<= 1
        if j < h:
            my |= bit
            bit <<= 1
            j <<= 1

    def spread(n, m):
        out = np.zeros(n, np.int64)
        v = np.arange(n, dtype=np.int64)
        k = 0
        while m:
            low = m & -m
            out |= np.where((v >> k) & 1, low, 0)
            k += 1
            m &= m - 1
        return out
    return spread(w, mx)[None, :] | spread(h, my)[:, None]


def _d2u_texture(d, t):
    """(h, w, 4) uint8 RGBA top row first, or None."""
    w, h, o, f = t.width, t.height, t.offset, t.fmt
    try:
        if f in (0x0C, 0x0E, 0x0F):
            return _d2u_dxt(d, o, w, h, f)
        bpp = {0x06: 4, 0x07: 4, 0x04: 2, 0x05: 2, 0x02: 2, 0x03: 2, 0x28: 2}.get(f)
        if bpp is None:
            return None
        src = np.frombuffer(d, np.uint8, w * h * bpp, o).reshape(-1, bpp)[_d2u_unswizzle_idx(w, h).ravel()]
        if bpp == 4:
            px = src[:, [2, 1, 0, 3]].copy()
            if f == 0x07:
                px[:, 3] = 255
        else:
            v = src[:, 0].astype(np.int32) | (src[:, 1].astype(np.int32) << 8)
            if f in (0x05, 0x28):
                r, g, b = (v >> 11) & 31, (v >> 5) & 63, v & 31
                px = np.stack([(r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2), np.full_like(v, 255)], 1)
            elif f in (0x02, 0x03):
                px = np.stack([((v >> 10) & 31) * 255 // 31, ((v >> 5) & 31) * 255 // 31, (v & 31) * 255 // 31,
                               np.where((f == 0x03) | (v & 0x8000 != 0), 255, 0)], 1)
            else:
                px = np.stack([((v >> 8) & 15) * 17, ((v >> 4) & 15) * 17, (v & 15) * 17, ((v >> 12) & 15) * 17], 1)
        return px.reshape(h, w, 4).astype(np.uint8)
    except Exception:
        return None


def import_doa2u_stage(filepath):
    """A DOA2 Ultimate stage (.xpr) into a collection: one mesh per
    OBJ (named OBJnnn), its textures as packed images, materials per texture
    (DOA2U colour-key blue made transparent on alpha blocks) and, when the
    sXX_dat.bin is next to it, its collision. Returns the collection."""
    d = open(filepath, "rb").read()
    parts, texs = _d2u_read(d)
    stem = os.path.splitext(os.path.basename(filepath))[0]
    col = bpy.data.collections.new("DOA2U_" + stem)
    bpy.context.scene.collection.children.link(col)
    col["DOA2U_XPR_FILE"] = os.path.abspath(filepath)
    images = {}
    for t in texs:
        px = _d2u_texture(d, t)
        if px is None:
            continue
        img = bpy.data.images.new("%s_tex%03d" % (stem, t.index), t.width, t.height, alpha=True)
        img.pixels.foreach_set((px[::-1].astype(np.float32) / 255.0).ravel())
        img.update()
        try:
            img.pack()
        except Exception:
            pass
        img["DOA2U_FORMAT"] = int(t.fmt)
        images[t.index] = img
    mats = {}

    def material(tex, alpha, two_sided, color, additive=False, mat_a=1.0):
        mat_a = round(mat_a, 3)
        key = ((tex, alpha, two_sided) if tex is not None else ('col', round(color[0], 3), round(color[1], 3),
                                                                  round(color[2], 3), alpha, two_sided)) + (additive, mat_a)
        m = mats.get(key)
        if m is not None:
            return m
        m = bpy.data.materials.new("%s_%s%s%s%s%s" % (stem, ("tex%03d" % tex) if tex is not None else "colour",
                                                      "_alpha" if alpha else "", "" if two_sided else "_1side",
                                                      "_add" if additive else "",
                                                      ("_a%02d" % int(round(mat_a * 100))) if mat_a < 0.999 else ""))
        if additive:
            m["DOA2U_ADDITIVE"] = True             # The stage export makes it Additive
        if mat_a < 0.999:
            m["DOA_DIFFUSE_ALPHA"] = mat_a         # Written to the block's diffuse alpha (+0x8C)
        if m.node_tree is None:
            m.use_nodes = True
        nt = m.node_tree
        bsdf = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)
        img = images.get(tex) if tex is not None else None
        if bsdf is not None:
            if "Roughness" in bsdf.inputs:
                bsdf.inputs["Roughness"].default_value = 0.8
            if img is not None:
                tn = nt.nodes.new('ShaderNodeTexImage')
                tn.image = img
                tn.location = (-350, 250)
                nt.links.new(tn.outputs["Color"], bsdf.inputs["Base Color"])
                if alpha and mat_a < 0.999:
                    mul = nt.nodes.new('ShaderNodeMath')
                    mul.operation = 'MULTIPLY'
                    mul.inputs[1].default_value = mat_a
                    mul.location = (-120, 0)
                    nt.links.new(tn.outputs["Alpha"], mul.inputs[0])
                    nt.links.new(mul.outputs[0], bsdf.inputs["Alpha"])
                elif alpha:
                    nt.links.new(tn.outputs["Alpha"], bsdf.inputs["Alpha"])
            else:
                bsdf.inputs["Base Color"].default_value = (color[0], color[1], color[2], 1.0)
                if alpha and mat_a < 0.999:
                    bsdf.inputs["Alpha"].default_value = mat_a
        if alpha:
            for attr, val in (("surface_render_method", 'DITHERED'), ("blend_method", 'HASHED')):
                try:
                    setattr(m, attr, val)
                except Exception:
                    pass
        m.use_backface_culling = not two_sided
        mats[key] = m
        return m
    made = 0
    for p in parts:
        faces, fmat, used = [], [], []
        for tex, alpha, tris, two_sided, color, additive, mat_a in p.submeshes:
            m = material(tex, alpha, two_sided, color, additive, mat_a)
            if m not in used:
                used.append(m)
            for f in tris:
                faces.append(f)
                fmat.append(used.index(m))
        if not faces:
            continue
        me = bpy.data.meshes.new("OBJ%03d" % p.index)
        me.from_pydata([_game_to_blender_axes(*v) for v in p.positions], [], faces)
        for m in used:
            me.materials.append(m)
        me.polygons.foreach_set("material_index", fmat[:len(me.polygons)])
        uvl = me.uv_layers.new(name="UVMap")
        lv = np.empty(len(me.loops), np.int64)
        me.loops.foreach_get("vertex_index", lv)
        uv = np.asarray(p.uvs, np.float64)[lv]
        uv[:, 1] = 1.0 - uv[:, 1]
        uvl.data.foreach_set("uv", uv.astype(np.float32).ravel())
        try:
            me.shade_smooth()
        except AttributeError:
            pass
        me.validate()
        me.update()
        if p.colors is not None:
            # baked lighting -> the colour attribute the stage export writes as D3DCOLOR
            ca = me.color_attributes.new("Col", 'BYTE_COLOR', 'POINT')
            _flat = (np.asarray(p.colors, np.float32) / 255.0).ravel()
            try:
                ca.data.foreach_set("color_srgb", _flat)
            except (AttributeError, TypeError):
                ca.data.foreach_set("color", _flat)
        else:
            try:
                me.normals_split_custom_set_from_vertices([_game_to_blender_axes(*n) for n in p.normals])
            except Exception:
                pass
        ob = bpy.data.objects.new(me.name, me)
        ob["DOA2U_OBJECT"] = p.index
        col.objects.link(ob)
        made += 1
    print("DOA4 DOA2U import: %s - %d objects, %d / %d textures" % (stem, made, len(images), len(texs)))
    # The stage's outline (sXX_dat.bin beside it) as a wall mesh
    dat = os.path.join(os.path.dirname(filepath), "s%s_dat.bin" % stem[len("stage_"):]) \
        if stem.lower().startswith("stage_") else ""
    if dat and os.path.isfile(dat):
        try:
            for ob in _d2u_outline_mesh(dat, stem):
                col.objects.link(ob)
        except Exception as exc:
            print("DOA4 DOA2U import: outline not read (%s)" % exc)
    return col


def _d2u_outline_mesh(dat_path, stem):
    """DOA2U sXX_dat.bin of the simple layout (word 0 = 4 pointers: grid,
    outline, edges, end; little-endian): the outline list and the edge list
    each start with one word, then vertices {x, wall height, z} and edges
    {u16 a, b, angle, u8 kind, u8 flags}. Returns [wall mesh, limit mesh]:
    one quad per edge from the floor to the edge's height (kind 0xFE = the
    outer limit; WAL: 80 limit, 43 wall edges, heights 1-4 m). Other
    layouts (AG1N: 0x20-byte header with collision sections) -> []."""
    d = open(dat_path, "rb").read()
    u = lambda o: struct.unpack_from('<L', d, o)[0]
    n_ptr = u(0)
    if n_ptr != 4:
        print("DOA4 DOA2U import: %s has the sectioned collision layout - not read yet" % os.path.basename(dat_path))
        return []
    ptrs = [u(4 + 4 * k) for k in range(n_ptr)]
    vo, eo = ptrs[1] + 4, ptrs[2] + 4
    nv = (eo - vo) // 12
    V = [struct.unpack_from('<3f', d, vo + 12 * k) for k in range(nv)]
    E = [struct.unpack_from('<3H2B', d, eo + 8 * k) for k in range((ptrs[3] - eo) // 8)]
    out = []
    for label, want in (("walls", lambda k: k != 0xFE), ("limits", lambda k: k == 0xFE)):
        verts, faces, kinds, heights = [], [], [], []
        for a, b, ang, kind, _fl in E:
            if a >= nv or b >= nv or not want(kind):
                continue
            pa, pb = V[a], V[b]
            i0 = len(verts)
            for (x, h, z), y in ((pa, 0.0), (pb, 0.0), (pb, pb[1]), (pa, pa[1])):
                verts.append(_game_to_blender_axes(x, y, z))
                heights.append(h)
            # The face's front = the walkable side. DOA2U's angle is that side's
            # direction (-sin, -cos) (WAL: inner walls and the limit box all face the
            # middle); the quad a, b, b-top, a-top faces (-dz, dx) in game x / z.
            t = ang / 65536.0 * 2.0 * math.pi
            dx, dz = pb[0] - pa[0], pb[2] - pa[2]
            if (-dz) * -math.sin(t) + dx * -math.cos(t) >= 0:
                faces.append((i0, i0 + 1, i0 + 2, i0 + 3))
            else:
                faces.append((i0, i0 + 3, i0 + 2, i0 + 1))
            kinds.append(kind)
        if not faces:
            continue
        me = bpy.data.meshes.new("%s DOA2U %s" % (stem, label))
        me.from_pydata(verts, [], faces)
        me.update()
        at = me.attributes.new("doa2u_kind", 'INT', 'FACE')
        at.data.foreach_set("value", kinds)
        # the edge's height on its vertices (doa_h) and its DOA2U type as the wall's collision
        # material, both read by the collision export instead of the donor stage's values
        me.attributes.new("doa_h", 'FLOAT', 'POINT').data.foreach_set("value", heights)
        mats = {}
        for k in kinds:
            if k not in mats:
                mats[k] = len(me.materials)
                me.materials.append(_coll_material('wall', (k << 8 | k, 0x7F010100)))
        me.polygons.foreach_set("material_index", [mats[k] for k in kinds])
        ob = bpy.data.objects.new(me.name, me)
        ob["DOA2U_DAT"] = os.path.abspath(dat_path)
        ob.display_type = 'WIRE'
        out.append(ob)
    return out
