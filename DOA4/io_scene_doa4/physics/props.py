"""Things that fall off in a fight, such as hats."""

import struct

import bpy
from bpy.props import BoolProperty, EnumProperty

from ..exporting.buffers import _decl_material_blocks
from ..exporting.material_match import _block_bytes
from ..exporting.object_info import _mdlinfo_resource, _objinfo_base
from ..exporting.tangents import _add_buffer_entry, _chunk_append, _res_base, _sub_with_uv1
from ..formats.bones import BONES_NAMES
from ..formats.resources import (
    _align, _append_resource, _decl_info, _find_model_bases, _mdl_resource_index,
    _read_resource_data_offsets)
from .cat_edit import _cat_insert_swing


# ---------------------------------------------------------------------------
# Detachable props (hats that fall off), .cat swing type 0
# ---------------------------------------------------------------------------
# Type 0 record (0x3C; setup 8233F568, runtime 0xE0 each): +0 mode (1 / 4 / 5
# a prop that comes off, 3 its companion, 0 / 2 fixed), +1 fighter bone, +4..
# +0x18 six floats (physics), +0x1C position on the bone (game axes), +0x2C
# three u16 angles, +0x32 the TPR object it draws (0x1000 | n for the low-
# detail one), +0x34 (mode 4) / +0x38 (mode 5) extras. Every shipped prop is
# four entries: {type 0 prop, type -2 companion} for the high-detail object,
# the same for the low one. The object is a root Hie node (identity, no
# parent) not in the .cat slot table, its vertices around its own origin.
PROP_DONORS = {
    # Bass's hat (bas00): mode 1, comes off after hits
    'BASS': ['010100283f8000003e99999a3b16bb993eb333333d99999a3ca3d70a000000003e0985f03d86c2270000000000000000000000230000000000000000',
             '0301000000000000000000000000000000000000000000003ca3d70a000000003e0985f03d86c2270000000000000000000000230000000000000000',
             '010100283f8000003e99999a3b16bb993eb333333d99999a3ca3d70a000000003e0985f03d86c2270000000000000000000010260000000000000000',
             '0301000000000000000000000000000000000000000000003ca3d70a000000003e0985f03d86c2270000000000000000000010260000000000000000'],
    # Tina's hat (tin00): mode 5
    'TINA': ['050100283f8000003e99999a3b16bb993eb333333ec28f5c3dcccccd000000003e178d503cf5c28f00000000044400000000003d000000003c23d70a',
             '0301000000000000000000000000000000000000000000003dcccccd000000003e23d70a3eae147b00000000038e00000000003d0000000000000000',
             '050100283f8000003e99999a3b16bb993eb333333ec28f5c3dcccccd000000003e178d503cf5c28f000000000444000000001040000000003c23d70a',
             '0301000000000000000000000000000000000000000000003dcccccd000000003e23d70a3eae147b00000000038e0000000010400000000000000000'],
}


# The hit that knocks a prop off (8233F8C8, at 8233FE08) launches
# it away from the attacker at clamp((distance - rec+4) * rec+8, 0.0001,
# 0.075) per frame - Bass's and Tina's both 1.0 / 0.3, the user's mask "went
# flying". With rec+8 = 0 it comes off at the minimum speed and falls; the
# other way off (enough hits, 82340E5C) keeps half the body's motion.
PROP_DONORS['DROP'] = [h[:16] + "00000000" + h[24:] if h[:2] != "03" else h for h in PROP_DONORS['BASS']]
PROP_STYLE_ITEMS = (
    ('DROP', "Falls off", "Comes off after hits and drops to the floor (Bass's record without the launch)"),
    ('BASS', "Flies off (Bass's hat)", "Comes off after hits and is thrown away from the hit (bas00's record: mode 1)"),
    ('TINA', "Like Tina's hat", "Tina's (tin00) record: mode 5"),
)


def _add_prop_object(raw, xprbase, k, uv2=False):
    """A new object at the end of the TPR copied from object k's layout: one
    decl with new VBUF / IBUF resources (the last of each, as the game counts
    them), one material block, an ObjInfo with one record and a root Hie
    node. The export then writes the prop's mesh into it. Returns its
    number."""
    mdl, tm = _find_model_bases(raw, xprbase)
    num = struct.unpack_from('>L', raw, mdl + 0x14)[0]
    di = _decl_info(raw, xprbase, mdl, k, 0)
    vt, it, vri, iri = _read_resource_data_offsets(raw, xprbase)
    vr, ir = vri[int(di['vbuf_index'])], iri[int(di['ibuf_index'])]
    vdesc = bytes(raw[xprbase + struct.unpack_from('>L', raw, xprbase + 4 + vr * 16 + 4)[0]:][
                  :struct.unpack_from('>L', raw, xprbase + 4 + vr * 16 + 8)[0]])
    idesc = bytes(raw[xprbase + struct.unpack_from('>L', raw, xprbase + 4 + ir * 16 + 4)[0]:][
                  :struct.unpack_from('>L', raw, xprbase + 4 + ir * 16 + 8)[0]])
    ob = di['objbase']
    head = bytearray(raw[ob:ob + 0x40])
    gd = di['declbase']
    gd_bytes = bytearray(raw[gd:gd + struct.unpack_from('>L', raw, gd + 0x10)[0]])
    blk = bytearray(_block_bytes(raw, _decl_material_blocks(raw, ob, 0)[0]))
    vlist, _vres = _add_buffer_entry(raw, xprbase, b'VBUF', vdesc)
    ilist, _ires = _add_buffer_entry(raw, xprbase, b'IBUF', idesc)
    tm = _find_model_bases(raw, xprbase)[1]
    vs = int(di['vsize'])
    if uv2:             # A second UV set (shaders 0x0C / 0x28)
        gt = struct.unpack_from('>L', gd_bytes, 0x20)[0]
        so = struct.unpack_from('>L', gd_bytes, gt)[0]
        nsub, _ds, vs = _sub_with_uv1(bytes(gd_bytes[so:so + di['data_size'] + 8]), di)
        gd_bytes = gd_bytes[:so] + nsub
        gd_bytes += bytes(_align(len(gd_bytes), 16) - len(gd_bytes))
        struct.pack_into('>L', gd_bytes, 0x10, len(gd_bytes))
    vres = _read_resource_data_offsets(raw, xprbase)[2][vlist]
    ires = _read_resource_data_offsets(raw, xprbase)[3][ilist]
    _append_resource(raw, vres, bytes(vs * 3), xprbase, tm, declared_size=_align(vs * 3, 16) + 2)
    tm = _find_model_bases(raw, xprbase)[1]
    _append_resource(raw, ires, struct.pack('>3H', 0, 1, 2), xprbase, tm)
    # ObjGeo: header, material table, GeoDecl (one decl), the block
    sub = struct.unpack_from('>L', gd_bytes, 0x20)[0]
    sub = struct.unpack_from('>L', gd_bytes, sub)[0]
    ds = struct.unpack_from('>L', gd_bytes, sub)[0]
    struct.pack_into('>L', gd_bytes, sub + 0x08, ilist)
    struct.pack_into('>L', gd_bytes, sub + 0x0C, 3)
    struct.pack_into('>L', gd_bytes, sub + 0x14, 3)
    struct.pack_into('>L', gd_bytes, sub + ds, vlist)
    struct.pack_into('>L', blk, 0x00, 0)
    struct.pack_into('>L', blk, 0x08, 0)
    struct.pack_into('>2L', blk, 0x10, 0, 3)
    gd_at = 0x50
    blk_at = _align(gd_at + len(gd_bytes), 16)
    obj = bytearray(head) + bytearray(0x10) + gd_bytes
    obj += bytes(blk_at - len(obj)) + blk
    obj += bytes(_align(len(obj), 16) - len(obj))
    struct.pack_into('>3L', obj, 0x10, len(obj), 1, 1)
    struct.pack_into('>L', obj, 0x20, 0x40)
    struct.pack_into('>L', obj, 0x28, gd_at)
    struct.pack_into('>L', obj, 0x34, num)
    struct.pack_into('>L', obj, 0x40, blk_at)
    _chunk_append(raw, xprbase, lambda: (_mdl_resource_index(raw, xprbase), _find_model_bases(raw, xprbase)[0]),
                  bytes(obj))
    # ObjInfo: the template's with its first record only
    ib = _objinfo_base(raw, xprbase, k)
    rtab = struct.unpack_from('>L', raw, ib + 0x20)[0]
    rec = bytearray(raw[ib + struct.unpack_from('>L', raw, ib + rtab)[0]:][:0x50])
    struct.pack_into('>L', rec, 0, 0)
    ihead = bytearray(raw[ib:ib + rtab])
    rec_at = _align(rtab + 4, 16)
    info = ihead + bytearray(rec_at - rtab) + rec
    struct.pack_into('>L', info, rtab, rec_at)
    struct.pack_into('>3L', info, 0x10, len(info), 1, 1)
    _chunk_append(raw, xprbase, lambda: _mdlinfo_resource(raw, xprbase), bytes(info))
    # Hie: a root node with identity
    node = bytearray(0x50)
    struct.pack_into('>16f', node, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)
    struct.pack_into('>HhH', node, 0x40, num, -1, 0)
    _chunk_append(raw, xprbase, lambda: _res_base(raw, xprbase, b"Hie\0"), bytes(node))
    return num


def _add_props_to_cat(cat, props, report):
    """The type 0 records of the props: per prop the donor's four entries
    (PROP_DONORS) with its object (high) / 0x1000 | object (low), fighter
    bone and position. props: [{'name', 'obj', 'bone', 'pos' (game axes,
    from the bone), 'style'}]. Entries at the end of the swing list,
    records before MPV, in 0x100 blocks (_cat_insert_swing; type 0 holds no
    pointers)."""
    if not props or bytes(cat[:4]) != b"CAT\0":
        return cat, 0
    d = bytearray(cat)
    u = lambda o: struct.unpack_from('>L', d, o)[0]
    recs = []
    for pr in props:
        donor = [bytearray.fromhex(h) for h in PROP_DONORS.get(pr['style'], PROP_DONORS['BASS'])]
        main_pos = struct.unpack_from('>3f', donor[0], 0x1C)
        for j, r in enumerate(donor):
            pos = struct.unpack_from('>3f', r, 0x1C)
            if r[0] != 3:
                newp = pr['pos']
                struct.pack_into('>3H', r, 0x2C, 0, 0, 0)       # the mesh carries its own turn
            else:
                newp = tuple(pr['pos'][c] + pos[c] - main_pos[c] for c in range(3))
            struct.pack_into('>3f', r, 0x1C, *newp)
            r[1] = int(pr['bone'])
            struct.pack_into('>H', r, 0x32, (0x1000 | int(pr.get('obj_low', pr['obj']))) if j >= 2 else int(pr['obj']))
            recs.append((0 if j % 2 == 0 else -2, bytes(r)))
    base = u(8)
    if base:
        T = base
        while d[T] != 0xFF:
            T += 8
        d = bytearray(_cat_insert_swing(d, T, _align(8 * len(recs) + 8, 0x100)))
    else:
        T = u(0xC) or u(0x14) or _align(len(d), 0x100)
        d.extend(bytes(max(0, T - len(d))))
        d = bytearray(_cat_insert_swing(d, T, _align(8 * len(recs) + 8, 0x100)))
        struct.pack_into('>L', d, 8, T)
        base = T
    d[T + 8 * len(recs)] = 0xFF
    A = u(0xC) or u(0x14)
    if not A:
        d.extend(bytes(_align(len(d), 0x100) - len(d)))
        A = len(d)
    blob = b''.join(r + bytes(0x40 - len(r)) for _t, r in recs)
    d = bytearray(_cat_insert_swing(d, A, _align(len(blob), 0x100)))
    d[A:A + len(blob)] = blob
    for i, (t, _r) in enumerate(recs):
        struct.pack_into('>bBBBL', d, T + 8 * i, t, 0, 0, 0, A + 0x40 * i - base)
    for pr in props:
        report['warnings'].append("prop %s: objects %d / %d (low detail) on %s at %s" % (
            pr['name'], pr['obj'], pr.get('obj_low', pr['obj']),
            BONES_NAMES[int(pr['bone'])],
            tuple(round(x, 3) for x in pr['pos'])))
    return bytes(d), len(props)


class DOA_OT_prop(bpy.types.Operator):
    bl_idname = "doa.prop"
    bl_label = "Make Detachable Prop"
    bl_description = ("The selected meshes fall off during a fight, like Tina's hat. Put the mesh's origin where "
                      "it touches the body, for a hat at its bottom")
    bl_options = {'REGISTER', 'UNDO'}

    clear: BoolProperty(default=False, options={'HIDDEN'})
    bone: EnumProperty(name="On bone", default='Head',
                       items=[(b, b, "") for b in ("Head", "Chest", "Hips", "LeftHand", "RightHand")])

    @classmethod
    def poll(cls, context):
        return any(o.type == 'MESH' for o in context.selected_objects)

    def execute(self, context):
        n = 0
        for ob in context.selected_objects:
            if ob.type != 'MESH':
                continue
            if self.clear:
                for k in ("DOA_PROP", "DOA_PROP_BONE"):
                    if k in ob:
                        del ob[k]
            else:
                if 'DOA_OBJECT_INDEX' in ob:
                    self.report({'ERROR'}, "%s is one of the game's pieces: use a mesh of your own" % ob.name)
                    return {'CANCELLED'}
                ob["DOA_PROP"] = 'DROP'
                ob["DOA_PROP_BONE"] = self.bone
            n += 1
        self.report({'INFO'}, "%d prop(s) %s" % (n, "cleared" if self.clear else "set"))
        return {'FINISHED'}
