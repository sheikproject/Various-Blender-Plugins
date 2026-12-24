"""Leaving out materials and textures nothing uses."""

import struct

from .material_match import _block_texture_list
from .object_info import _mdlinfo_resource
from ..formats.resources import (
    _align, _decl_info, _find_model_bases, _header_delete, _iter_blocks, _read_resource_data_offsets,
    _repack_pool)


def _block_is_empty(raw, xprbase, mb, decl_ibuf):
    """A material that draws nothing: no indices, or the one degenerate
    triangle the exporter points unused / hidden materials at."""
    st, cn = struct.unpack_from('>2L', raw, mb + 0x10)
    if cn == 0:
        return True
    if cn != 3 or decl_ibuf is None:
        return False
    a, b, c = struct.unpack_from('>3H', raw, decl_ibuf + 2 * st)
    return a == b == c


def _remove_unused_materials(raw, xprbase):
    """Drop material blocks that draw nothing (deleted pieces, materials no
    face uses any more), keeping one per declaration - no shipped object or
    declaration is without one. The one kept for an empty declaration loses
    its textures (-1, "none", as the shadow pieces' layers). Then every
    texture no material uses is removed and the pool repacked. Returns
    (blocks removed, textures removed)."""
    mdlbase, tmcloffs = _find_model_bases(raw, xprbase)
    _vt, it, _vr, _ir = _read_resource_data_offsets(raw, xprbase)
    removed_blocks = 0
    for k, ob, blocks in list(_iter_blocks(raw, xprbase)):
        if not blocks:
            continue
        dl = struct.unpack_from('>L', raw, ob + 0x28)[0]
        ndecl = struct.unpack_from('>L', raw, ob + dl + 0x14)[0] if dl else 0
        ibufs = {}
        for d in range(ndecl):
            di = _decl_info(raw, xprbase, mdlbase, k, d)
            ibufs[d] = tmcloffs + it[int(di['ibuf_index'])] if int(di['ibuf_index']) < len(it) else None
        keep, first_of = [], {}
        for pos, mb in enumerate(blocks):
            d = struct.unpack_from('>L', raw, mb + 0x08)[0]
            first_of.setdefault(d, pos)
        empty = [_block_is_empty(raw, xprbase, mb, ibufs.get(struct.unpack_from('>L', raw, mb + 8)[0]))
                 for mb in blocks]
        for pos, mb in enumerate(blocks):
            d = struct.unpack_from('>L', raw, mb + 0x08)[0]
            decl_all_empty = all(empty[p] for p, b2 in enumerate(blocks)
                                 if struct.unpack_from('>L', raw, b2 + 8)[0] == d)
            if not empty[pos] or (decl_all_empty and first_of[d] == pos):
                keep.append(pos)
                if empty[pos]:
                    tc, to = struct.unpack_from('>2L', raw, mb + 0x18)
                    for t in range(tc):
                        struct.pack_into('>L', raw, mb + to + t * 0x40 + 8, 0xFFFFFFFF)
        if len(keep) == len(blocks):
            continue
        ri, mi = _mdlinfo_resource(raw, xprbase)
        inum = struct.unpack_from('>L', raw, mi + 0x14)[0]
        itab = struct.unpack_from('>L', raw, mi + 0x20)[0]
        ioffs = list(struct.unpack_from('>%dL' % inum, raw, mi + itab))
        ib = mi + ioffs[k]
        size, cnt = struct.unpack_from('>2L', raw, ib + 0x10)
        if cnt != len(blocks):
            continue      # records not one per material: leave the object alone
        removed_blocks += len(blocks) - len(keep)
        # ObjGeo: shorter mesh table in place (the dropped blocks' bytes stay
        # as dead space inside the object; the game reaches blocks only
        # through the table), meshes renumbered
        mt = struct.unpack_from('>L', raw, ob + 0x20)[0]
        offs = struct.unpack_from('>%dL' % len(blocks), raw, ob + mt)
        struct.pack_into('>%dL' % len(keep), raw, ob + mt, *[offs[p] for p in keep])
        struct.pack_into('>%dL' % (len(blocks) - len(keep)), raw, ob + mt + 4 * len(keep),
                         *([0] * (len(blocks) - len(keep))))
        struct.pack_into('>2L', raw, ob + 0x14, len(keep), len(keep))
        for new, p in enumerate(keep):
            struct.pack_into('>L', raw, blocks[p], new)
        # ObjInfo: rebuilt with only the kept records, back to back
        rtab = struct.unpack_from('>L', raw, ib + 0x20)[0]
        rofs = struct.unpack_from('>%dL' % cnt, raw, ib + rtab)
        recs = []
        for new, p in enumerate(keep):
            r = bytearray(raw[ib + rofs[p]:ib + rofs[p] + 0x50])
            struct.pack_into('>L', r, 0, new)
            recs.append(bytes(r))
        n = len(recs)
        head = bytearray(raw[ib:ib + rtab])
        rec_start = _align(rtab + 4 * n, 16)
        body = bytearray(rec_start - rtab)
        struct.pack_into('>%dL' % n, body, 0, *[rec_start + 0x50 * i for i in range(n)])
        new = head + body + b''.join(recs)
        struct.pack_into('>3L', new, 0x10, len(new), n, n)
        delta = size - len(new)
        raw[ib:ib + len(new)] = new
        if delta:
            _header_delete(raw, xprbase, ib + len(new), delta)
            ri, mi = _mdlinfo_resource(raw, xprbase)
            _t, _o, rsize, _nm = struct.unpack_from('>4s3L', raw, xprbase + 4 + ri * 16)
            struct.pack_into('>L', raw, xprbase + 4 + ri * 16 + 8, rsize - delta)
            struct.pack_into('>L', raw, mi + 0x10, struct.unpack_from('>L', raw, mi + 0x10)[0] - delta)
            for j in range(inum):         # By position, not index
                if ioffs[j] > ioffs[k]:
                    struct.pack_into('>L', raw, mi + itab + 4 * j, ioffs[j] - delta)
        mdlbase, tmcloffs = _find_model_bases(raw, xprbase)
        _vt, it, _vr, _ir = _read_resource_data_offsets(raw, xprbase)

    # textures no material uses
    used = set()
    for _k, _ob, blocks in _iter_blocks(raw, xprbase):
        for mb in blocks:
            for _s, _m, tid, _r in _block_texture_list(raw, mb):
                used.add(tid)
    count = struct.unpack_from('>L', raw, xprbase)[0]
    entries = [struct.unpack_from('>4s3L', raw, xprbase + 4 + i * 16) for i in range(count)]
    tex = [i for i, e in enumerate(entries) if e[0] in (b'TX2D', b'TX3D', b'TXCM')]
    gone = [n for n, i in enumerate(tex) if n not in used]
    if not gone:
        _repack_pool(raw, xprbase)
        return removed_blocks, 0
    gone_entries = [tex[n] for n in gone]
    _repack_pool(raw, xprbase, drop=set(gone_entries))
    # renumber the layers
    shift = [0] * (len(tex) + 1)
    for n in range(len(tex)):
        shift[n + 1] = shift[n] + (1 if n in gone else 0)
    for _k, _ob, blocks in _iter_blocks(raw, xprbase):
        for mb in blocks:
            tc, to = struct.unpack_from('>2L', raw, mb + 0x18)
            for t in range(tc):
                tid = struct.unpack_from('>L', raw, mb + to + t * 0x40 + 8)[0]
                if tid != 0xFFFFFFFF and tid < len(tex):
                    struct.pack_into('>L', raw, mb + to + t * 0x40 + 8, tid - shift[tid])
    # descriptors, then table entries (highest first so positions hold)
    for i in sorted(gone_entries, reverse=True):
        _t, off, size, _n = struct.unpack_from('>4s3L', raw, xprbase + 4 + i * 16)
        _header_delete(raw, xprbase, xprbase + off, size)
        struct.pack_into('>L', raw, xprbase + 4 + i * 16 + 8, 0)
    for i in sorted(gone_entries, reverse=True):
        _header_delete(raw, xprbase, xprbase + 4 + i * 16, 16)
    # USER 0 directory: TX2D count, later runs' starts
    u0 = xprbase + struct.unpack_from('>L', raw, xprbase + 4 + 4)[0]
    u0_size = struct.unpack_from('>L', raw, xprbase + 4 + 8)[0]
    words = list(struct.unpack_from('>%dL' % (u0_size // 4), raw, u0))
    r = len(gone_entries)
    for p in range(2, min(len(words), 8) - 1, 2):
        c, st = words[p], words[p + 1]
        if (c, st) == (len(tex), tex[0]):
            words[p] = c - r
        elif st > tex[0]:
            words[p + 1] = st - r
    struct.pack_into('>%dL' % len(words), raw, u0, *words)
    # a removed descriptor in the middle of the payloads would leave the
    # others' offsets fine (fixed above); keep the pool page aligned
    return removed_blocks, r
