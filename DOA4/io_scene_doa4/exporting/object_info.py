"""Per-object records: bone pairs, material passes and bounds."""

import struct

import numpy as np

from .buffers import _decode_strip_triangles
from ..formats.resources import (
    _align, _decl_info, _find_model_bases, _header_insert, _read_resource_data_offsets)
from ..formats.vertex import D3D_FLOAT3


def objinfo_bone_pairs(raw, xprbase=0xC):
    """{object: (bone object 0, bone object 1)} from MdlInfo ObjInfo +0x90 /
    +0x92: the two bones a skinned part blends between, in blend-weight
    order (DOA4 Decomp Mdl_ObjectBones; the stages' skinned parts use them
    with a FLOAT2 BLENDWEIGHT, 825729C0). Rigid objects (equal or out of
    range) are left out."""
    try:
        _i, base = _mdlinfo_resource(raw, xprbase)
    except ValueError:
        return {}
    if raw[base + 8] != 0xFF:
        return {}
    n_obj = 0
    for i in range(struct.unpack_from('>L', raw, xprbase)[0]):
        t, off, _s, _n = struct.unpack_from('>4s3L', raw, xprbase + 4 + i * 16)
        if t == b'USER' and raw[xprbase + off:xprbase + off + 7] == b'MdlGeo\0':
            n_obj = struct.unpack_from('>L', raw, xprbase + off + 0x14)[0]
    count = struct.unpack_from('>L', raw, base + 0x14)[0]
    tab = base + struct.unpack_from('>L', raw, base + 0x20)[0]
    out = {}
    for o in range(count):
        c = base + struct.unpack_from('>L', raw, tab + 4 * o)[0]
        a, b = struct.unpack_from('>2H', raw, c + 0x90)
        if a != b and a < n_obj and b < n_obj:
            out[o] = (a, b)
    return out


def _mdlinfo_resource(raw, xprbase):
    """(resource index, absolute base) of the MdlInfo USER chunk."""
    count = struct.unpack_from('>L', raw, xprbase)[0]
    for i in range(count):
        t, off, _s, _n = struct.unpack_from('>4s3L', raw, xprbase + 4 + i * 16)
        if t == b'USER' and raw[xprbase + off:xprbase + off + 7] == b'MdlInfo':
            return i, xprbase + off
    raise ValueError("Internal: MdlInfo chunk not found")


def _objinfo_base(raw, xprbase, object_index):
    _ri, mi = _mdlinfo_resource(raw, xprbase)
    tab = struct.unpack_from('>L', raw, mi + 0x20)[0]
    return mi + struct.unpack_from('>L', raw, mi + tab + 4 * object_index)[0]


def _record_pass(block_bytes):
    """ObjInfo record +8 (draw pass) and +0x10 for a material block:
    8 when blended without alpha test, else 2; +0x10 = 1 on blended
    double-sided blocks (shipped convention)."""
    blend = struct.unpack_from('>L', block_bytes, 0x50)[0]
    atest = struct.unpack_from('>L', block_bytes, 0x60)[0]
    cull = struct.unpack_from('>L', block_bytes, 0x70)[0]
    alpha = bool(blend) and not atest
    return (8 if alpha else 2), (1 if alpha and cull == 0 else 0)


def _sync_objinfo_masks(raw, xprbase, object_indices):
    """ObjInfo object header +0x4C = OR of its records' +8 (draw
    passes) and +0x50 = OR of their +0x10 - 14900 of 14901 shipped objects
    (209 files). The game draws an object in a pass only when the header
    has it: blocks added in pass 8 (ryu01's copied ponytails, hel00 DOA2's
    skirt flaps) to an object whose header said 2 were never drawn."""
    for k in sorted(set(object_indices)):
        try:
            ib = _objinfo_base(raw, xprbase, k)
            cnt = struct.unpack_from('>L', raw, ib + 0x14)[0]
            rtab = struct.unpack_from('>L', raw, ib + 0x20)[0]
            rofs = struct.unpack_from('>%dL' % cnt, raw, ib + rtab)
        except Exception:
            continue
        m8 = m10 = 0
        for r in rofs:
            m8 |= struct.unpack_from('>L', raw, ib + r + 8)[0]
            m10 |= struct.unpack_from('>L', raw, ib + r + 0x10)[0]
        if cnt:
            struct.pack_into('>2L', raw, ib + 0x4C, m8, m10)


def _set_block_record_pass(raw, xprbase, object_index, block_addr):
    """Record +8 / +0x10 of an existing block whose render states changed."""
    mdlbase = _find_model_bases(raw, xprbase)[0]
    tab = struct.unpack_from('>L', raw, mdlbase + 0x20)[0]
    ob = mdlbase + struct.unpack_from('>L', raw, mdlbase + tab + 4 * object_index)[0]
    mc = struct.unpack_from('>L', raw, ob + 0x14)[0]
    mt = struct.unpack_from('>L', raw, ob + 0x20)[0]
    offs = struct.unpack_from('>%dL' % mc, raw, ob + mt)
    if block_addr - ob not in offs:
        return
    m = offs.index(block_addr - ob)
    ib = _objinfo_base(raw, xprbase, object_index)
    cnt = struct.unpack_from('>L', raw, ib + 0x14)[0]
    if m >= cnt:
        return
    rtab = struct.unpack_from('>L', raw, ib + 0x20)[0]
    r = ib + struct.unpack_from('>L', raw, ib + rtab + 4 * m)[0]
    p8, p10 = _record_pass(bytes(raw[block_addr:block_addr + 0x80]))
    struct.pack_into('>L', raw, r + 8, p8)
    struct.pack_into('>L', raw, r + 0x10, p10)


def _add_objinfo_records(raw, xprbase, object_index, template_positions, blocks=None):
    """MdlInfo has an ObjInfo chunk per object with one 0x50-byte record per
    material (same count as the ObjGeo, records back to back after their
    offset table; all 400 objects of the 7 sample files). The game reads one
    per material block, so blocks added to the ObjGeo need records too -
    v3.23.0-4 didn't add them and every export with new materials crashed
    on console. New records are copies of their template block's record
    (material index renumbered); _update_bounds() fills in the bounds."""
    ri, mi = _mdlinfo_resource(raw, xprbase)
    num = struct.unpack_from('>L', raw, mi + 0x14)[0]
    tab = struct.unpack_from('>L', raw, mi + 0x20)[0]
    offs = list(struct.unpack_from('>%dL' % num, raw, mi + tab))
    ib = mi + offs[object_index]
    size, cnt = struct.unpack_from('>2L', raw, ib + 0x10)
    rtab = struct.unpack_from('>L', raw, ib + 0x20)[0]
    rofs = struct.unpack_from('>%dL' % cnt, raw, ib + rtab)
    recs = [bytes(raw[ib + r:ib + r + 0x50]) for r in rofs]
    for k, tpl in enumerate(template_positions):
        r = bytearray(recs[tpl])
        struct.pack_into('>L', r, 0, cnt + k)
        if blocks is not None and k < len(blocks):
            # v3.48.0: +8 is the draw pass - 8 for alpha-blended blocks
            # without alpha test, else 2 (1583 shipped blocks, ryu01 / aya00
            # / hel05 / kas00 / tin00 / zac02 / ...). A copy of an opaque
            # template's record put ryu01's added (blended) ponytails in the
            # opaque pass: characters and other alpha behind them vanished.
            b_ = blocks[k]
            blend, atest = struct.unpack_from('>L', b_, 0x50)[0], struct.unpack_from('>L', b_, 0x60)[0]
            struct.pack_into('>L', r, 8, 8 if (blend and not atest) else 2)
            # +0x10: 1 on blended double-sided blocks (ryu01's own hair, obj34:
            # +8 = 8, +0x10 = 1; 644 of 736 shipped blended cull-0 blocks).
            # Console R4: the added ponytail block with +8 = 8 but +0x10 = 0
            # (copied from an opaque template) was not drawn at all.
            cull_ = struct.unpack_from('>L', b_, 0x70)[0]
            struct.pack_into('>L', r, 0x10, 1 if (blend and not atest and cull_ == 0) else
                             (0 if blend and not atest else struct.unpack_from('>L', r, 0x10)[0]))
        recs.append(bytes(r))
    n = len(recs)
    head = bytearray(raw[ib:ib + rtab])
    rec_start = _align(rtab + 4 * n, 16)
    body = bytearray(rec_start - rtab)
    struct.pack_into('>%dL' % n, body, 0, *[rec_start + 0x50 * i for i in range(n)])
    new = head + body + b''.join(recs)
    struct.pack_into('>3L', new, 0x10, len(new), n, n)
    delta = len(new) - size
    if delta:
        _header_insert(raw, xprbase, ib + size, b'\0' * delta, grow_entry=ri)
        mi = _mdlinfo_resource(raw, xprbase)[1]
        struct.pack_into('>L', raw, mi + 0x10, struct.unpack_from('>L', raw, mi + 0x10)[0] + delta)
        for k in range(num):          # By position, not index
            if offs[k] > offs[object_index]:
                struct.pack_into('>L', raw, mi + tab + 4 * k, offs[k] + delta)
    raw[ib:ib + len(new)] = new


def _update_bounds(raw, xprbase, object_indices):
    """Recompute ObjInfo bounds from the written geometry: per material
    record words 8-18 and the object header words 24-34 hold the AABB of
    the vertices it draws, in game space - centre, |half extents|, centre
    with 1.0, half extents (matches all 390 material and 131 object records
    of ayaAA/aya00/aya05 to 4e-5). The game culls with them, so added
    geometry outside the old box could vanish off screen edges."""
    mdlbase, tmcloffs = _find_model_bases(raw, xprbase)
    vt, it, _vr, _ir = _read_resource_data_offsets(raw, xprbase)
    gnum = struct.unpack_from('>L', raw, mdlbase + 0x14)[0]
    gtab = struct.unpack_from('>L', raw, mdlbase + 0x20)[0]
    for k in sorted(set(object_indices)):
        ob = mdlbase + struct.unpack_from('>L', raw, mdlbase + gtab + 4 * k)[0]
        ib = _objinfo_base(raw, xprbase, k)
        mc = struct.unpack_from('>L', raw, ob + 0x14)[0]
        if mc == 0 or struct.unpack_from('>L', raw, ib + 0x14)[0] != mc:
            continue
        mtab = struct.unpack_from('>L', raw, ob + 0x20)[0]
        rtab = struct.unpack_from('>L', raw, ib + 0x20)[0]
        rofs = struct.unpack_from('>%dL' % mc, raw, ib + rtab)
        lo_all, hi_all = None, None
        for m, mo in enumerate(struct.unpack_from('>%dL' % mc, raw, ob + mtab)):
            _mi, _u, d, _z, st, cn = struct.unpack_from('>6L', raw, ob + mo)
            di = _decl_info(raw, xprbase, mdlbase, k, d)
            pl = next(((o, dt) for o, dt, u, l, _p in di['layers'] if u == 0x0 and l == 0), None)
            if pl is None or pl[1] != D3D_FLOAT3 or not di['idx_count']:
                continue
            idx = struct.unpack_from('>%dH' % di['idx_count'], raw, tmcloffs + it[int(di['ibuf_index'])])
            used = sorted({i for t in _decode_strip_triangles(list(idx[st:st + cn])) for i in t})
            if not used:
                used = [idx[st]] if cn and idx[st] != 0xFFFF else [0]
            vb = tmcloffs + vt[int(di['vbuf_index'])]
            pts = np.array([struct.unpack_from('>3f', raw, vb + i * int(di['vsize']) + pl[0]) for i in used])
            lo, hi = pts.min(0), pts.max(0)
            c, h = (lo + hi) / 2, (hi - lo) / 2
            _put_bounds(raw, ib + rofs[m] + 0x20, c, h)
            lo_all = lo if lo_all is None else np.minimum(lo_all, lo)
            hi_all = hi if hi_all is None else np.maximum(hi_all, hi)
        if lo_all is not None:
            c, h = (lo_all + hi_all) / 2, (hi_all - lo_all) / 2
            _put_bounds(raw, ib + 0x60, c, h)


def _put_bounds(raw, at, c, h):
    vals = (c[0], c[1], c[2], float(np.linalg.norm(h)), c[0], c[1], c[2], 1.0, h[0], h[1], h[2])
    old = struct.unpack_from('>11f', raw, at)
    if max(abs(a - b) for a, b in zip(old, vals)) > 2e-4:   # stored boxes differ from recomputed by up to 4e-5
        struct.pack_into('>11f', raw, at, *vals)
