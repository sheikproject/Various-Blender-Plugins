"""Vertex layouts with tangents and extra UV sets, added when a material needs them."""

import struct

from .buffers import _decl_material_blocks
from .material_match import _block_bytes, _block_texture_list
from .object_info import _mdlinfo_resource, _objinfo_base
from .vertex_layouts import SHADER_LAYOUT, _decl_layout
from ..formats.resources import (
    _align, _append_resource, _decl_info, _find_model_bases, _header_insert, _mdl_resource_index,
    _read_resource_data_offsets)


def _add_buffer_entry(raw, xprbase, rtype, desc):
    """Add one VBUF / IBUF resource at the end of its type's run (descriptor
    after the run's last one), with the USER 0 directory's counts / starts
    updated (see _add_textures). Returns its index in that type's list."""
    count = struct.unpack_from('>L', raw, xprbase)[0]
    entries = [list(struct.unpack_from('>4s3L', raw, xprbase + 4 + i * 16)) for i in range(count)]
    run = [i for i, e in enumerate(entries) if e[0] == rtype]
    if not run:
        raise ValueError("Internal: no %s resources" % rtype.decode())
    ins = run[-1] + 1
    desc_at = xprbase + entries[run[-1]][1] + entries[run[-1]][2]
    tab_at = xprbase + 4 + ins * 16
    old_tm = xprbase + struct.unpack_from('>L', raw, xprbase - 0x0C + 4)[0]
    n_d = len(desc)
    raw[desc_at:desc_at] = desc
    raw[tab_at:tab_at] = b'\0' * 16

    def moved(off_rel):
        return off_rel + 16 + (n_d if xprbase + off_rel >= desc_at else 0)
    new_entries = entries[:ins] + [None] + entries[ins:]
    new_rel = moved(desc_at - xprbase) - n_d
    for i, e in enumerate(new_entries):
        if e is None:
            struct.pack_into('>4s3L', raw, xprbase + 4 + i * 16, rtype, new_rel, n_d,
                             moved(entries[run[-1]][3]) if xprbase + entries[run[-1]][3] >= tab_at
                             else entries[run[-1]][3])
            continue
        t, off, size, name = e
        struct.pack_into('>4s3L', raw, xprbase + 4 + i * 16, t, moved(off), size,
                         moved(name) if xprbase + name >= tab_at else name)
    struct.pack_into('>L', raw, xprbase, count + 1)
    u0 = xprbase + struct.unpack_from('>L', raw, xprbase + 4 + 4)[0]
    u0_size = struct.unpack_from('>L', raw, xprbase + 4 + 8)[0]
    words = list(struct.unpack_from('>%dL' % (u0_size // 4), raw, u0))
    for q in range(2, min(len(words), 8) - 1, 2):
        c, st = words[q], words[q + 1]
        if (c, st) == (len(run), run[0]):
            words[q] = c + 1
        elif st >= ins:
            words[q + 1] = st + 1
    struct.pack_into('>%dL' % len(words), raw, u0, *words)
    pool = old_tm + 16 + n_d
    last = pool
    while last > tab_at and raw[last - 1] == 0:
        last -= 1
    new_tm = max(old_tm, _align(last, 0x1000))
    if new_tm < pool:
        del raw[new_tm:pool]
    elif new_tm > pool:
        raw[pool:pool] = b'\0' * (new_tm - pool)
    struct.pack_into('>L', raw, xprbase - 0x0C + 4, new_tm - xprbase)
    return len(run), ins


def _make_decl_writable(raw, xprbase, key):
    """Give a declaration writable copies (decl +0x20 = 1: the game
    draws and writes physics results into vbuf + 1 / + 2; 82377B18 drops
    writes to a decl without them). Its vertices move to three new VBUF
    resources at the end of the VBUF run - base and both copies - since the
    copies must follow the base. kat.blend: tin00's Head / Chest pieces had
    none, every hair and scarf chain stayed put. Returns True if done."""
    mdl, tm = _find_model_bases(raw, xprbase)
    di = _decl_info(raw, xprbase, mdl, key[0], key[1])
    if di['extra'] or di['data_size'] < 0x24:
        return False
    vt, _it, vri, _iri = _read_resource_data_offsets(raw, xprbase)
    vl = int(di['vbuf_index'])
    vr = vri[vl]
    off_, size_ = struct.unpack_from('>2L', raw, xprbase + 4 + vr * 16 + 4)
    vdesc = bytes(raw[xprbase + off_:xprbase + off_ + size_])
    n = int(di['vert_count']) * int(di['vsize'])
    data = bytes(raw[tm + vt[vl]:tm + vt[vl] + n])
    lists = []
    for _k in range(3):
        lists.append(_add_buffer_entry(raw, xprbase, b'VBUF', vdesc)[0])
    if lists != list(range(lists[0], lists[0] + 3)):
        raise ValueError("Internal: writable copies are not consecutive (%s)" % lists)
    for li in lists:
        tm = _find_model_bases(raw, xprbase)[1]
        res = _read_resource_data_offsets(raw, xprbase)[2][li]
        _append_resource(raw, res, data, xprbase, tm, declared_size=_align(len(data), 16) + 2)
    mdl, tm = _find_model_bases(raw, xprbase)
    di = _decl_info(raw, xprbase, mdl, key[0], key[1])
    struct.pack_into('>L', raw, di['subbase'] + di['data_size'], lists[0])
    struct.pack_into('>L', raw, di['subbase'] + 0x20, 1)
    return True


def _chunk_append(raw, xprbase, chunk_base_fn, blob):
    """Append a child (object / ObjInfo / Hie node) to a MdlGeo / MdlInfo /
    Hie chunk: the child after the chunk's last byte, its offset at the end
    of the chunk's table (the children move down 16 when the table needs the
    room). Returns the new child's offset in the chunk."""
    ri, base = chunk_base_fn()
    size, num = struct.unpack_from('>2L', raw, base + 0x10)
    tab = struct.unpack_from('>L', raw, base + 0x20)[0]
    offs = list(struct.unpack_from('>%dL' % num, raw, base + tab))
    first = min(offs) if offs else _align(tab + 4, 16)
    if tab + 4 * (num + 1) > first:
        _header_insert(raw, xprbase, base + first, b'\0' * 16, grow_entry=ri)
        ri, base = chunk_base_fn()
        offs = [o + 16 for o in offs]
        size += 16
    end = _align(max(size, max(offs) if offs else 0), 16)
    _header_insert(raw, xprbase, base + size, b'\0' * (end - size) + blob, grow_entry=ri)
    ri, base = chunk_base_fn()
    raw[base + end:base + end + len(blob)] = blob
    offs.append(end)
    struct.pack_into('>%dL' % len(offs), raw, base + tab, *offs)
    struct.pack_into('>3L', raw, base + 0x10, end + len(blob), num + 1, num + 1)
    return end


def _res_base(raw, xprbase, magic):
    count = struct.unpack_from('>L', raw, xprbase)[0]
    for i in range(count):
        t, off, _s, _n = struct.unpack_from('>4s3L', raw, xprbase + 4 + i * 16)
        if t == b'USER' and raw[xprbase + off:xprbase + off + len(magic)] == magic:
            return i, xprbase + off
    raise ValueError("Internal: %s chunk not found" % magic)


def _prop_template(raw, xprbase, tangent):
    """An object to copy the new prop object's layout from: one decl without
    writable copies or blend weights, its first block the usual shader for
    that decl (0x34 with tangents, else 0x20); the smallest."""
    mdl = _find_model_bases(raw, xprbase)[0]
    num = struct.unpack_from('>L', raw, mdl + 0x14)[0]
    best = None
    for k in range(num):
        try:
            di = _decl_info(raw, xprbase, mdl, k, 0)
            if struct.unpack_from('>L', raw, di['declbase'] + 0x14)[0] != 1 or di['extra']:
                continue
            us = [u for _o, _d, u, _l, _p in di['layers']]
            if 1 in us or (6 in us) != tangent:
                continue
            mbs = _decl_material_blocks(raw, di['objbase'], 0)
            if not mbs or struct.unpack_from('>L', raw, mbs[0] + 0x30)[0] != (0x34 if tangent else 0x20):
                continue
            if best is None or di['vert_count'] < best[0]:
                best = (di['vert_count'], k)
        except Exception:
            continue
    return best[1] if best else None


def _resequence_vbufs(raw, xprbase):
    """VBUF resource rows reordered so declaration n's base buffer
    (and its 2 writable copies) are VBUF number sum(1 + 2 * extra) of the
    declarations before it - how the game finds them; the declarations'
    stored numbers updated. Returns how many rows moved (0: in order)."""
    mdl = _find_model_bases(raw, xprbase)[0]
    num = struct.unpack_from('>L', raw, mdl + 0x14)[0]
    decls = []
    for k in range(num):
        try:
            nd = struct.unpack_from('>L', raw, _decl_info(raw, xprbase, mdl, k, 0)['declbase'] + 0x14)[0]
        except Exception:
            continue
        for d in range(nd):
            di = _decl_info(raw, xprbase, mdl, k, d)
            decls.append((di, 1 + 2 * (1 if di['extra'] else 0)))
    count = struct.unpack_from('>L', raw, xprbase)[0]
    rows = [bytes(raw[xprbase + 4 + i * 16:xprbase + 20 + i * 16]) for i in range(count)]
    run = [i for i, r in enumerate(rows) if r[:4] == b'VBUF']
    order, used, seq = [], set(), 0
    for di, nb in decls:
        cur = int(di['vbuf_index'])
        for j in range(nb):
            c = cur + j
            if c >= len(run) or c in used:
                return 0          # not a layout this can sort out: leave it
            order.append(c)
            used.add(c)
        seq += nb
    order += [c for c in range(len(run)) if c not in used]
    if order == list(range(len(run))):
        return 0
    for pos, c in enumerate(order):
        raw[xprbase + 4 + run[pos] * 16:xprbase + 20 + run[pos] * 16] = rows[run[c]]
    seq = 0
    for di, nb in decls:
        struct.pack_into('>L', raw, di['subbase'] + di['data_size'], seq)
        seq += nb
    return sum(1 for pos, c in enumerate(order) if pos != c)


def _chunk_replace_child(raw, xprbase, chunk_base_fn, idx, blob):
    """Child `idx` of a MdlGeo / MdlInfo chunk replaced by `blob`,
    appended after the chunk's last byte (the old bytes stay, unused)."""
    ri, base = chunk_base_fn()
    size = struct.unpack_from('>L', raw, base + 0x10)[0]
    num = struct.unpack_from('>L', raw, base + 0x14)[0]
    tab = struct.unpack_from('>L', raw, base + 0x20)[0]
    offs = list(struct.unpack_from('>%dL' % num, raw, base + tab))
    end = _align(max(size, max(offs) if offs else 0), 16)
    _header_insert(raw, xprbase, base + size, b'\0' * (end - size) + blob, grow_entry=ri)
    ri, base = chunk_base_fn()
    raw[base + end:base + end + len(blob)] = blob
    offs[idx] = end
    struct.pack_into('>%dL' % len(offs), raw, base + tab, *offs)
    struct.pack_into('>L', raw, base + 0x10, end + len(blob))
    return end


def _tangent_template(raw, xprbase, blends):
    """v3.66.0: (object, decl) whose layout a new declaration with tangents
    copies: tangents, blend weights iff `blends`, no writable copies, first
    block shader 0x34; the smallest vertex."""
    mdl = _find_model_bases(raw, xprbase)[0]
    num = struct.unpack_from('>L', raw, mdl + 0x14)[0]
    best = None
    for k in range(num):
        try:
            nd = struct.unpack_from('>L', raw, _decl_info(raw, xprbase, mdl, k, 0)['declbase'] + 0x14)[0]
        except Exception:
            continue
        for d in range(nd):
            try:
                di = _decl_info(raw, xprbase, mdl, k, d)
                us = [u for _o, _dt, u, _l, _p in di['layers']]
                if 6 not in us or (1 in us) != bool(blends) or di['extra']:
                    continue
                mbs = _decl_material_blocks(raw, di['objbase'], d)
                if not mbs or struct.unpack_from('>L', raw, mbs[0] + 0x30)[0] != 0x34:
                    continue
                roles = {r for _s, _m, _t, r in _block_texture_list(raw, mbs[0])}
                odd = bool(roles - {'diffuse', 'normal', 'light', 'specular', 'detail'})
                if best is None or (odd, di['vsize']) < best[0]:
                    best = ((odd, di['vsize']), (k, d))
            except Exception:
                continue
    return best[1] if best else None


def _plain_decl_template(raw, xprbase, blends):
    """v3.72.0: (object, decl) whose layout a new PLAIN declaration copies:
    no tangents, one UV set, blend weights iff `blends`, no writable copies,
    first block shader 0x20 (colour only); the smallest vertex."""
    mdl = _find_model_bases(raw, xprbase)[0]
    num = struct.unpack_from('>L', raw, mdl + 0x14)[0]
    best = None
    for k in range(num):
        try:
            nd = struct.unpack_from('>L', raw, _decl_info(raw, xprbase, mdl, k, 0)['declbase'] + 0x14)[0]
        except Exception:
            continue
        for d in range(nd):
            try:
                di = _decl_info(raw, xprbase, mdl, k, d)
                us = [u for _o, _dt, u, _l, _p in di['layers']]
                if 6 in us or us.count(5) != 1 or (1 in us) != bool(blends) or di['extra']:
                    continue
                mbs = _decl_material_blocks(raw, di['objbase'], d)
                if not mbs or struct.unpack_from('>L', raw, mbs[0] + 0x30)[0] != 0x20:
                    continue
                roles = {r for _s, _m, _t, r in _block_texture_list(raw, mbs[0])}
                odd = bool(roles - {'diffuse', 'specular'})
                if best is None or (odd, di['vsize']) < best[0]:
                    best = ((odd, di['vsize']), (k, d))
            except Exception:
                continue
    return best[1] if best else None


def _sub_with_uv1(sub, di, weights=None):
    """A plain declaration's bytes (position, normal, UV0) with a
    second UV set, as every shipped 2-UV declaration has it: UV1 behind UV0
    at 32, blend weights last. Returns (bytes, data size, vertex size)."""
    sizes = _decl_layer_sizes(di)
    keep = [list(l) + [sizes[l[0]]] for l in sorted(di['layers'], key=lambda l: l[0])]
    w = next((l for l in keep if l[2] == 1), None)
    lays = [l for l in keep if l[2] != 1]
    uv0 = next(l for l in lays if l[2] == 5)
    lays.append([0, uv0[1], 5, 1, 0, uv0[5]])
    if weights is not None:
        lays.append([0, weights[0], 1, 0, 0, weights[1]])
    elif w is not None:
        lays.append(w)
    n = len(di['layers'])
    out, pos = bytearray(sub[:0x30]), 0
    for l in lays:
        out += struct.pack('>2LH2B', pos, l[1], l[2], l[3], l[4])
        pos += l[5]
    out += bytes(sub[0x30 + n * 0x0C:0x30 + (n + 1) * 0x0C])
    out += bytes(_align(len(out), 16) - len(out))
    ds = len(out)
    out += struct.pack('>2L', struct.unpack_from('>L', sub, int(di['data_size']))[0], pos)
    struct.pack_into('>L', out, 0x00, ds)
    struct.pack_into('>L', out, 0x10, len(lays) + 1)
    return out, ds, pos


def _uv2_decl_template(raw, xprbase, blends):
    """v3.80.0: (object, decl) whose layout a new 2-UV declaration copies
    (shaders 0x28 / 0x0C): position, normal, two UV sets, no tangents; one
    with blend weights iff `blends` first, else one without (the weights are
    added by _add_tangent_decl - tin01's only 2-UV declaration, the face,
    has none); a 0x28 first block before others; the smallest vertex."""
    mdl = _find_model_bases(raw, xprbase)[0]
    num = struct.unpack_from('>L', raw, mdl + 0x14)[0]
    best = None
    for k in range(num):
        try:
            nd = struct.unpack_from('>L', raw, _decl_info(raw, xprbase, mdl, k, 0)['declbase'] + 0x14)[0]
        except Exception:
            continue
        for d in range(nd):
            try:
                di = _decl_info(raw, xprbase, mdl, k, d)
                if _decl_layout(di) != 'uv2':
                    continue
                w = any(u == 1 for _o, _dt, u, _l, _p in di['layers'])
                if w and not blends:
                    continue
                mbs = _decl_material_blocks(raw, di['objbase'], d)
                if not mbs:
                    continue
                sh = struct.unpack_from('>L', raw, mbs[0] + 0x30)[0]
                if SHADER_LAYOUT.get(sh) != 'uv2':
                    continue
                rank = (0 if w == bool(blends) else 1, 0 if sh == 0x28 else 1, int(di['vsize']))
                if best is None or rank < best[0]:
                    best = (rank, (k, d))
            except Exception:
                continue
    if best is None:
        # None in this model (kas02): a plain one, _add_tangent_decl
        # gives it the second UV set
        for k in range(num):
            try:
                di = _decl_info(raw, xprbase, mdl, k, 0)
                if _decl_layout(di) != 'uv1' or any(u == 1 for _o, _dt, u, _l, _p in di['layers']):
                    continue
                mbs = _decl_material_blocks(raw, di['objbase'], 0)
                if mbs and struct.unpack_from('>L', raw, mbs[0] + 0x30)[0] == 0x20:
                    return (k, 0, 'uv1+')
            except Exception:
                continue
    return best[1] if best else None


def _is_color_decl(raw, xprbase, mdl, k, d):
    """a stage declaration with light painted on its corners: position, colour, UV0 (24 bytes, shader 4)"""
    di = _decl_info(raw, xprbase, mdl, k, d)
    if sorted((u, l) for _o, _dt, u, l, _p in di['layers']) != [(0, 0), (5, 0), (10, 0)]:
        return False
    mbs = _decl_material_blocks(raw, di['objbase'], d)
    return bool(mbs) and all(struct.unpack_from('>L', raw, mb + 0x30)[0] == 4 for mb in mbs)


def _color_decl_template(raw, xprbase):
    """(object, decl, 'col') a new declaration with painted light is copied from, or None"""
    mdl = _find_model_bases(raw, xprbase)[0]
    for k in range(struct.unpack_from('>L', raw, mdl + 0x14)[0]):
        try:
            if _is_color_decl(raw, xprbase, mdl, k, 0):
                return (k, 0, 'col')
        except Exception:
            continue
    return None


def _decl_layer_sizes(di):
    """{layer position: byte size} of a declaration (from the offsets)."""
    offs = sorted({o for o, _t, _u, _i, _p in di['layers']})
    size = {}
    for o, _t, _u, _i, _p in di['layers']:
        nxt = [x for x in offs if x > o]
        size[o] = (nxt[0] if nxt else int(di['vsize'])) - o
    return size


def _add_tangent_decl(raw, xprbase, obj, tkey, writable=False, like_decl=0):
    """A new declaration (with tangents) in object `obj`, laid out
    as tkey's: new VBUF / IBUF (3 placeholder vertices, the export writes
    the real ones), tkey's first block (decl index / range set) and its
    ObjInfo record. The object and its ObjInfo are rebuilt at the end of
    their chunks. Returns the new decl's index."""
    mdl, tm = _find_model_bases(raw, xprbase)
    dt = _decl_info(raw, xprbase, mdl, tkey[0], tkey[1])
    sub_t = bytearray(raw[dt['subbase']:dt['subbase'] + dt['data_size'] + 8])
    # The blend weights in the extended piece's own format (cri00
    # Chest* = 0x1A2360, four weights; a two-weight template's left the
    # writer nothing to put them in - zero weights, the clothes exploded to
    # the origin in game). Layers keep the template's order, offsets and the
    # vertex size are laid out again.
    do = _decl_info(raw, xprbase, mdl, obj, like_decl)
    own_w = next(((t, _decl_layer_sizes(do)[o]) for o, t, u, _i, _p in do['layers'] if u == 1), None)
    tsz = _decl_layer_sizes(dt)
    lays = [list(l) for l in dt['layers']]
    vs_new = int(dt['vsize'])
    if own_w is not None:
        pos = 0
        for l in sorted(lays, key=lambda l: l[0]):
            size = tsz[l[0]]
            if l[2] == 1:
                l[1], size = own_w
            l[0] = pos
            pos += size
        vs_new = pos
        for j, l in enumerate(lays):
            struct.pack_into('>2LH2B', sub_t, 0x30 + j * 0x0C, l[0], l[1], l[2], l[3], l[4])
        struct.pack_into('>L', sub_t, dt['data_size'] + 4, vs_new)
    ds_t = int(dt['data_size'])
    if len(tkey) > 2:
        sub_t, ds_t, vs_new = _sub_with_uv1(raw[dt['subbase']:dt['subbase'] + dt['data_size'] + 8], dt, own_w)
    elif own_w is not None and not any(l[2] == 1 for l in lays):
        # The template has no blend weights (tin01's 2-UV face
        # declaration) but the piece blends: its weights element is added
        # after the others, as every shipped weighted declaration has it
        # (0x28: position, normal, UV0, UV1, weights - 48 bytes)
        n_ = len(lays)
        end_rec = bytes(sub_t[0x30 + n_ * 0x0C:0x30 + (n_ + 1) * 0x0C])
        nsub = bytearray(sub_t[:0x30])
        for l in lays + [[vs_new, own_w[0], 1, 0, 0]]:
            nsub += struct.pack('>2LH2B', l[0], l[1], l[2], l[3], l[4])
        nsub += end_rec
        nsub += bytes(_align(len(nsub), 16) - len(nsub))
        ds_t = len(nsub)
        vs_new += own_w[1]
        nsub += struct.pack('>2L', struct.unpack_from('>L', sub_t, int(dt['data_size']))[0], vs_new)
        struct.pack_into('>L', nsub, 0x00, ds_t)
        struct.pack_into('>L', nsub, 0x10, n_ + 2)
        sub_t = nsub
    sub_t = bytes(sub_t)
    blk_t = bytearray(_block_bytes(raw, _decl_material_blocks(raw, dt['objbase'], tkey[1])[0]))
    ib_t = _objinfo_base(raw, xprbase, tkey[0])
    rt_t = struct.unpack_from('>L', raw, ib_t + 0x20)[0]
    rec_t = bytearray(raw[ib_t + struct.unpack_from('>L', raw, ib_t + rt_t)[0]:][:0x50])
    vt, it, vri, iri = _read_resource_data_offsets(raw, xprbase)
    vr, ir = vri[int(dt['vbuf_index'])], iri[int(dt['ibuf_index'])]
    vdesc = bytes(raw[xprbase + struct.unpack_from('>L', raw, xprbase + 4 + vr * 16 + 4)[0]:][
                  :struct.unpack_from('>L', raw, xprbase + 4 + vr * 16 + 8)[0]])
    idesc = bytes(raw[xprbase + struct.unpack_from('>L', raw, xprbase + 4 + ir * 16 + 4)[0]:][
                  :struct.unpack_from('>L', raw, xprbase + 4 + ir * 16 + 8)[0]])
    vlist, _vres = _add_buffer_entry(raw, xprbase, b'VBUF', vdesc)
    ilist, _ires = _add_buffer_entry(raw, xprbase, b'IBUF', idesc)
    vs = vs_new
    tm = _find_model_bases(raw, xprbase)[1]
    _append_resource(raw, _read_resource_data_offsets(raw, xprbase)[2][vlist], bytes(vs * 3), xprbase, tm,
                     declared_size=_align(vs * 3, 16) + 2)
    tm = _find_model_bases(raw, xprbase)[1]
    _append_resource(raw, _read_resource_data_offsets(raw, xprbase)[3][ilist], struct.pack('>3H', 0, 1, 2),
                     xprbase, tm)
    # the object, rebuilt
    mdl, tm = _find_model_bases(raw, xprbase)
    d0 = _decl_info(raw, xprbase, mdl, obj, 0)
    ob, gd = d0['objbase'], d0['declbase']
    u = lambda o: struct.unpack_from('>L', raw, o)[0]
    osize, nb, btab = u(ob + 0x10), u(ob + 0x14), u(ob + 0x20)
    gsize, nd, gtab = u(gd + 0x10), u(gd + 0x14), u(gd + 0x20)
    boffs = [u(ob + btab + 4 * j) for j in range(nb)]
    soffs = [u(gd + gtab + 4 * j) for j in range(nd)]
    subs = []
    for j, so in enumerate(soffs):
        e = soffs[j + 1] if j + 1 < nd else gsize
        subs.append(bytes(raw[gd + so:gd + e]))
    blocks = [bytes(raw[ob + bo:ob + (boffs[j + 1] if j + 1 < nb else osize)]) for j, bo in enumerate(boffs)]
    new_sub = bytearray(sub_t)
    # v3.66.1: +0x04 stays as the template's (1 in every shipped declaration;
    # 0 made the game / viewer explode the new pieces)
    struct.pack_into('>L', new_sub, 0x08, ilist)
    struct.pack_into('>L', new_sub, 0x0C, 3)
    struct.pack_into('>L', new_sub, 0x14, 3)
    if len(new_sub) >= 0x24:
        struct.pack_into('>L', new_sub, 0x20, 0)
    struct.pack_into('>L', new_sub, ds_t, vlist)
    new_sub += bytes(_align(len(new_sub), 16) - len(new_sub))
    # GeoDecl: its header, a table of nd + 1, the old subs, the new one
    ghead = bytearray(raw[gd:gd + gtab])
    tab_len = _align(4 * (nd + 1), 16)
    g = bytearray(ghead) + bytes(tab_len)
    new_soffs = []
    for sb in subs + [bytes(new_sub)]:
        g += bytes(_align(len(g), 16) - len(g))
        new_soffs.append(len(g))
        g += sb
    g += bytes(_align(len(g), 16) - len(g))
    struct.pack_into('>%dL' % (nd + 1), g, gtab, *new_soffs)
    struct.pack_into('>L', g, 0x10, len(g))
    struct.pack_into('>L', g, 0x14, nd + 1)
    if struct.unpack_from('>L', ghead, 0x18)[0] == nd:
        struct.pack_into('>L', g, 0x18, nd + 1)
    nb_ = bytearray(blk_t)
    struct.pack_into('>L', nb_, 0x00, nb)
    struct.pack_into('>L', nb_, 0x08, nd)
    struct.pack_into('>2L', nb_, 0x10, 0, 3)
    head = bytearray(raw[ob:ob + 0x40])
    o2 = bytearray(head) + bytes(_align(4 * (nb + 1), 16))
    gd_at = len(o2)
    o2 += g
    new_boffs = []
    for bb in blocks + [bytes(nb_)]:
        o2 += bytes(_align(len(o2), 16) - len(o2))
        new_boffs.append(len(o2))
        o2 += bb
    o2 += bytes(_align(len(o2), 16) - len(o2))
    struct.pack_into('>%dL' % (nb + 1), o2, 0x40, *new_boffs)
    struct.pack_into('>3L', o2, 0x10, len(o2), nb + 1, nb + 1)
    struct.pack_into('>L', o2, 0x20, 0x40)
    struct.pack_into('>L', o2, 0x28, gd_at)
    _chunk_replace_child(raw, xprbase, lambda: (_mdl_resource_index(raw, xprbase), _find_model_bases(raw, xprbase)[0]),
                         obj, bytes(o2))
    # ObjInfo: one more record
    ib = _objinfo_base(raw, xprbase, obj)
    isize, nr, rtab = u(ib + 0x10), u(ib + 0x14), u(ib + 0x20)
    roffs = [u(ib + rtab + 4 * j) for j in range(nr)]
    recs = [bytes(raw[ib + ro:ib + ro + 0x50]) for ro in roffs]
    struct.pack_into('>L', rec_t, 0, nr)
    info = bytearray(raw[ib:ib + rtab]) + bytes(_align(4 * (nr + 1), 16))
    new_roffs = []
    for rb_ in recs + [bytes(rec_t)]:
        info += bytes(_align(len(info), 16) - len(info))
        new_roffs.append(len(info))
        info += rb_
    info += bytes(_align(len(info), 16) - len(info))
    struct.pack_into('>%dL' % (nr + 1), info, rtab, *new_roffs)
    struct.pack_into('>3L', info, 0x10, len(info), nr + 1, nr + 1)
    _chunk_replace_child(raw, xprbase, lambda: _mdlinfo_resource(raw, xprbase), obj, bytes(info))
    if writable:
        _make_decl_writable(raw, xprbase, (obj, nd))
    return nd


class _NeedTangentDecls(Exception):
    def __init__(self, objs):
        Exception.__init__(self, "pieces need declarations with tangents")
        self.objs = objs
