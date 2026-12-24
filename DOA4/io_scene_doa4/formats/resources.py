"""The resource table of a .tpr: entries, offsets, free space, adding and moving blocks."""

import struct


def _align(value, alignment=0x1000):
    return (value + alignment - 1) & ~(alignment - 1)


def _read_resource_entries(raw, xprbase):
    count = struct.unpack_from('>L', raw, xprbase)[0]
    entries = []
    for i in range(count):
        typ, roff, rsize = struct.unpack_from('>4s2L', raw, xprbase + 4 + i * 0x10)
        entries.append((typ, roff, rsize))
    return entries


def _read_resource_data_offsets(raw, xprbase):
    """Return compact VBUF/IBUF lists plus their ACTUAL XPR2 resource-table indices.

    The declaration stores VBUFindex/IBUFindex as indices into the compact lists
    used by the original importer, not as direct indices into the XPR2 resource
    table.  This distinction is critical: in aya00.tpr the first VBUF is resource
    entry 63 and the first IBUF is resource entry 188.
    """
    count = struct.unpack_from('>L', raw, xprbase)[0]
    vtxoffs, idxoffs = [], []
    vtx_resource_indices, idx_resource_indices = [], []
    for resource_index in range(count):
        rtype, roffs, rsize = struct.unpack_from('>4s2L', raw, xprbase + 4 + resource_index * 0x10)
        if rtype not in (b'VBUF', b'IBUF'):
            continue
        base = xprbase + roffs
        dataoff = struct.unpack_from('>L', raw, base + rsize - 8)[0]
        if rtype == b'VBUF':
            vtxoffs.append(dataoff - 3)
            vtx_resource_indices.append(resource_index)
        else:
            idxoffs.append(dataoff)
            idx_resource_indices.append(resource_index)
    return vtxoffs, idxoffs, vtx_resource_indices, idx_resource_indices


def _find_model_bases(raw, xprbase):
    hdr = xprbase - 0x0C
    mdlbase = struct.unpack_from('>L', raw, hdr + 0x24)[0] + xprbase
    tmcloffs = xprbase + struct.unpack_from('>L', raw, hdr + 0x04)[0]
    return mdlbase, tmcloffs


def _decl_info(raw, xprbase, mdlbase, object_index, decl_index):
    num = struct.unpack_from('>L', raw, mdlbase + 0x14)[0]
    tab = struct.unpack_from('>L', raw, mdlbase + 0x20)[0]
    objoffs = struct.unpack_from('>%dL' % num, raw, mdlbase + tab)
    if not (0 <= object_index < num):
        raise ValueError("Invalid TPR object index %d" % object_index)
    objbase = mdlbase + objoffs[object_index]
    decl_off = struct.unpack_from('>L', raw, objbase + 0x28)[0]
    if decl_off == 0:
        raise ValueError("Object %d has no declaration block" % object_index)
    declbase = objbase + decl_off
    declnum = struct.unpack_from('>L', raw, declbase + 0x14)[0]
    decltab = struct.unpack_from('>L', raw, declbase + 0x20)[0]
    decloffs = struct.unpack_from('>%dL' % declnum, raw, declbase + decltab)
    if not (0 <= decl_index < declnum):
        raise ValueError("Invalid declaration index %d" % decl_index)
    subbase = declbase + decloffs[decl_index]
    data_size, has_morph, ibuf_index, idx_count, layer_count, vert_count, prim_idx_count = struct.unpack_from('>7L', raw, subbase)
    layers = [struct.unpack_from('>2LH2B', raw, subbase + 0x30 + j * 0x0C) for j in range(max(0, layer_count - 1))]
    vbuf_index, vsize = struct.unpack_from('>2L', raw, subbase + data_size)
    # +0x20: extra vertex buffer pairs - the writable copies the game draws
    # and writes hair / cloth / morph results into (DOA4 Decomp costumes.md);
    # they follow the decl's VBUF: vbuf_index + 1 .. + 2 * extra
    extra = struct.unpack_from('>L', raw, subbase + 0x20)[0] if data_size >= 0x24 else 0
    return dict(objbase=objbase, declbase=declbase, subbase=subbase, data_size=data_size, ibuf_index=ibuf_index,
                extra=extra if extra < 8 else 0,
                idx_count=idx_count, layer_count=layer_count, vert_count=vert_count,
                prim_idx_count=prim_idx_count, vbuf_index=vbuf_index, vsize=vsize,
                layers=layers)


def _append_aligned(blob, data, alignment=0x1000):
    new_pos = _align(len(blob), alignment)
    if new_pos > len(blob):
        blob.extend(b'\0' * (new_pos - len(blob)))
    pos = len(blob)
    blob.extend(data)
    return pos


def _append_resource(raw, resource_index, data, xprbase, tmcloffs,
                     declared_size=None):
    """Grow the TPR: put a VBUF/IBUF's new data at the end of the data pool
    and point the resource at it. Every file checked (ayaAA, aya00-05) is
    exactly header + XPR2 datasize, with buffers 0x1000-aligned from the
    pool start and the file padded to a multiple of 0x800; this keeps all
    three true. The old span is simply left unused."""
    typ = struct.unpack_from('>4s', raw, xprbase + 4 + resource_index * 0x10)[0]
    pos = _append_aligned(raw, data, 0x1000)
    raw.extend(b'\0' * (_align(len(raw), 0x800) - len(raw)))
    struct.pack_into('>L', raw, xprbase - 0x0C + 8, len(raw) - tmcloffs)
    _patch_resource_pointer(
        raw, xprbase, resource_index, pos, tmcloffs, vbuf=(typ == b'VBUF'),
        data_size=len(data) if declared_size is None else declared_size
    )
    return pos


def _texture_region_starts(raw, xprbase, tmcloffs):
    """Read-only mirror of parsetextures()'s offset math, used only to find
    where texture pixel data begins in the shared TMCL data pool.

    VBUF/IBUF data and texture pixel data are both carved out of the same
    pool (both are offsets from the same tmcloffs/txblockoffs base - see
    import_now() computing txblockoffset the same way it computes tmcloffs),
    so a texture blob can legitimately sit right after the last IBUF. Any
    capacity computation that only looks at same-type neighbours can
    therefore overestimate how much room the last VBUF/IBUF actually has.
    This does not decode texture data, only where each one starts.
    """
    count = struct.unpack_from('>L', raw, xprbase)[0]
    txblockoffs = tmcloffs
    starts = []
    for i in range(count):
        rtype, texinfooff, _texunk0, _texnameoff = struct.unpack_from(
            '>4s3L', raw, xprbase + 4 + i * 0x10
        )
        if rtype not in (b'TX2D', b'TX3D', b'TXCM'):
            continue
        infbase = xprbase + texinfooff
        if struct.unpack_from('>L', raw, infbase)[0] == 0x030001:
            infbase -= 0xC
        in_buff_offset = (
            txblockoffs + struct.unpack_from('>L', raw, infbase + 0x20)[0]
        ) & 0xFFFFF000
        if i == 0:
            tempoffset = in_buff_offset - txblockoffs
            if tempoffset != 0:
                in_buff_offset = txblockoffs
                txblockoffs -= tempoffset
        starts.append(in_buff_offset)
    return starts


def _resource_capacity_map(raw, xprbase, tmcloffs):
    """Return the original in-file allocation span for each VBUF/IBUF block.

    The boundary used to size each block is the nearest *other* occupant in
    the shared data pool - same-type sibling, opposite-type sibling, or a
    texture's pixel data - not just the next same-type sibling. Treating same
    -type siblings as the only neighbours let the last VBUF/last IBUF claim
    everything up to EOF, which is wrong whenever texture data (or the other
    buffer type) actually follows it; see _texture_region_starts().
    """
    count = struct.unpack_from('>L', raw, xprbase)[0]
    items = []
    for resource_index in range(count):
        rtype, roff, rsize = struct.unpack_from(
            '>4s2L', raw, xprbase + 4 + resource_index * 0x10
        )
        if rtype not in (b'VBUF', b'IBUF'):
            continue
        base = xprbase + roff
        stored = struct.unpack_from('>L', raw, base + rsize - 8)[0]
        abspos = tmcloffs + stored - (3 if rtype == b'VBUF' else 0)
        data_size = struct.unpack_from('>L', raw, base + rsize - 4)[0]
        items.append((resource_index, rtype, abspos, data_size))

    all_starts = sorted(set(
        [it[2] for it in items] + _texture_region_starts(raw, xprbase, tmcloffs)
    ))

    capacity = {}
    for resource_index, rtype, abspos, data_size in items:
        # Nearest boundary strictly after this resource's own start, among
        # every occupant type sharing the pool.
        # A VBUF's declared size is align16(vertex bytes) + 2, so when the next
        # occupant starts right at the aligned end, those 2 bytes are the
        # next occupant's first bytes (20 VBUFs in aya01-04). Capacity is the
        # real gap; it never extends past the next occupant.
        later = [p for p in all_starts if p > abspos]
        if later:
            capacity[resource_index] = min(later) - abspos
        else:
            capacity[resource_index] = max(data_size, len(raw) - abspos)
    return capacity


def _patch_resource_pointer(raw, xprbase, resource_index, absolute_data_pos,
                            tmcloffs, vbuf=False, data_size=None):
    typ, roff, rsize = struct.unpack_from(
        '>4s2L', raw, xprbase + 4 + resource_index * 0x10
    )
    base = xprbase + roff
    stored = absolute_data_pos - tmcloffs + (3 if vbuf else 0)
    if stored < 0 or stored > 0xFFFFFFFF:
        raise ValueError("Resource data offset out of range")
    struct.pack_into('>L', raw, base + rsize - 8, stored)
    if data_size is not None:
        struct.pack_into('>L', raw, base + rsize - 4, int(data_size))


def _write_resource_in_place(raw, resource_index, data, xprbase, tmcloffs,
                             capacity_map, declared_size=None):
    """Write data into the resource's original span (zero-filling the rest of
    the span) and point the resource at it. declared_size, when given, is
    stored as the resource's data size instead of len(data)."""
    typ, roff, rsize = struct.unpack_from(
        '>4s2L', raw, xprbase + 4 + resource_index * 0x10
    )
    base = xprbase + roff
    stored = struct.unpack_from('>L', raw, base + rsize - 8)[0]
    abspos = tmcloffs + stored - (3 if typ == b'VBUF' else 0)
    capacity = capacity_map.get(resource_index, 0)
    if len(data) > capacity:
        return False, abspos, capacity

    raw[abspos:abspos + capacity] = b'\0' * capacity
    raw[abspos:abspos + len(data)] = data
    _patch_resource_pointer(
        raw, xprbase, resource_index, abspos, tmcloffs,
        vbuf=(typ == b'VBUF'),
        data_size=len(data) if declared_size is None else declared_size
    )
    return True, abspos, capacity


# ---------------------------------------------------------------------------
# Texture writing (inverse of parsetextures()/Untile360())
# ---------------------------------------------------------------------------

def _texture_entries(raw, xprbase, tmcloffs):
    """One dict per texture, in the same order (and with the same data-start
    math) as parsetextures(), so index k matches a material's texglobidx."""
    count = struct.unpack_from('>L', raw, xprbase)[0]
    out = []
    starts = _texture_region_starts(raw, xprbase, tmcloffs)
    for i in range(count):
        rtype, texinfooff, _u, _n = struct.unpack_from('>4s3L', raw, xprbase + 4 + i * 0x10)
        if rtype not in (b'TX2D', b'TX3D', b'TXCM'):
            continue
        infbase = xprbase + texinfooff
        if struct.unpack_from('>L', raw, infbase)[0] == 0x030001:
            infbase -= 0xC
        w20, w24 = struct.unpack_from('>2L', raw, infbase + 0x20)
        out.append({
            'resource': i, 'type': rtype, 'fmt': w20 & 0xFF, 'info': infbase,
            'width': 1 + (w24 & 0x1FFF), 'height': 1 + ((w24 >> 13) & 0x1FFF),
            'start': starts[len(out)],
        })
    return out


# --- XPR2 header growth ------------------------------------------------------
# Header = XPR2 (magic, size, datasize, count) + a resource table of
# (type, offset, size, name offset) with offsets relative to xprbase (0x0C),
# then the payloads: USER chunks (USER 1 = MdlGeo), TX2D descriptors, VBUF
# and IBUF descriptors. The data pool starts at xprbase + size (0x1000
# aligned); every pool reference is relative to that start. Chunks
# (MdlGeo, ObjGeo, GeoDecl) share one header: magic, 0xff000100, header
# size 0x30, total size (+0x10), count (+0x14) and count again (+0x18),
# table offset (+0x20); objects are contiguous and size == span in every
# sample file. Inserting bytes therefore needs: table offsets/sizes fixed,
# the enclosing chunk sizes fixed, and the pool kept 0x1000-aligned.

def _header_insert(raw, xprbase, at, data, grow_entry=None):
    """Insert data at absolute header position `at`, fixing the resource
    table, and keep the data pool 0x1000-aligned (using the zero slack before
    it, or growing the header by whole 0x1000 pages - pool-relative offsets
    are unaffected either way)."""
    n = len(data)
    count = struct.unpack_from('>L', raw, xprbase)[0]
    old_tm = xprbase + struct.unpack_from('>L', raw, xprbase - 0x0C + 4)[0]
    if not (xprbase + 4 + count * 16 <= at <= old_tm):
        raise ValueError("Internal: header insert outside the header")
    raw[at:at] = data
    for i in range(count):
        e = xprbase + 4 + i * 16
        off, size, name = struct.unpack_from('>3L', raw, e + 4)
        if xprbase + off >= at and i != grow_entry:
            off += n
        if i == grow_entry:
            size += n
        if xprbase + name >= at:
            name += n
        struct.pack_into('>3L', raw, e + 4, off, size, name)
    # Put the pool back on a page boundary after the last header byte.
    pool = old_tm + n
    last = pool
    while last > at + n and raw[last - 1] == 0:
        last -= 1
    new_tm = max(old_tm, _align(last, 0x1000))
    if new_tm < pool:
        del raw[new_tm:pool]
    elif new_tm > pool:
        raw[pool:pool] = b'\0' * (new_tm - pool)
    struct.pack_into('>L', raw, xprbase - 0x0C + 4, new_tm - xprbase)


def _mdl_resource_index(raw, xprbase):
    mdlbase = _find_model_bases(raw, xprbase)[0]
    count = struct.unpack_from('>L', raw, xprbase)[0]
    for i in range(count):
        t, off, size, _n = struct.unpack_from('>4s3L', raw, xprbase + 4 + i * 16)
        if xprbase + off == mdlbase:
            return i
    raise ValueError("Internal: MdlGeo resource not found")


# --- Unused materials / textures and pool repacking ---------------

def _pool_resources(raw, xprbase):
    """[(kind, entry index, pool offset, byte size)] of every resource with
    data in the pool. Textures span to the next resource (mips and tile
    padding are not covered by a size formula); buffers their exact size."""
    count = struct.unpack_from('>L', raw, xprbase)[0]
    tm = xprbase + struct.unpack_from('>L', raw, xprbase - 0x0C + 4)[0]
    out = []
    for i in range(count):
        t, off, size, _n = struct.unpack_from('>4s3L', raw, xprbase + 4 + i * 16)
        b = xprbase + off
        if t in (b'TX2D', b'TX3D', b'TXCM'):
            out.append(('TX', i, struct.unpack_from('>L', raw, b + 0x14)[0] & ~0xFFF, None))
        elif t in (b'VBUF', b'IBUF'):
            st, sz = struct.unpack_from('>2L', raw, b + size - 8)
            out.append((t.decode(), i, st & ~3, sz & ~3))
    starts = sorted({r[2] for r in out} | {len(raw) - tm})
    return [(k, i, off, (starts[starts.index(off) + 1] - off) if n is None else n)
            for k, i, off, n in out]


def _repack_pool(raw, xprbase, drop=()):
    """Rebuild the data pool from what the header references, in pool order,
    every resource on a 0x1000 boundary - the layout of the shipped files
    (166 of the 167 character / stage packages come out byte-identical; the
    other one was an older export of this plugin, which left the data of
    relocated buffers behind). Entries in `drop` lose their data."""
    tm = xprbase + struct.unpack_from('>L', raw, xprbase - 0x0C + 4)[0]
    res = [r for r in _pool_resources(raw, xprbase) if r[1] not in drop]
    placed, pool = {}, bytearray()
    for kind, i, off, n in sorted(res, key=lambda r: (r[2], r[1])):
        if off not in placed:
            pool.extend(b'\0' * (_align(len(pool), 0x1000) - len(pool)))
            placed[off] = len(pool)
            pool.extend(raw[tm + off:tm + off + n])
        new = placed[off]
        _t, eo, size, _n = struct.unpack_from('>4s3L', raw, xprbase + 4 + i * 16)
        b = xprbase + eo
        if kind == 'TX':
            w5 = struct.unpack_from('>L', raw, b + 0x14)[0]
            struct.pack_into('>L', raw, b + 0x14, new | (w5 & 0xFFF))
        else:
            st = struct.unpack_from('>L', raw, b + size - 8)[0]
            struct.pack_into('>L', raw, b + size - 8, new | (st & 3))
    del raw[tm:]
    raw.extend(pool)
    raw.extend(b'\0' * (_align(len(raw), 0x800) - len(raw)))
    struct.pack_into('>L', raw, xprbase - 0x0C + 8, len(raw) - tm)


def _header_delete(raw, xprbase, at, n):
    """Remove n header bytes at absolute position `at` (a resource table
    entry or payload bytes nothing points into any more) and put n zero
    bytes back right before the pool, so the pool does not move."""
    count = struct.unpack_from('>L', raw, xprbase)[0]
    tm = xprbase + struct.unpack_from('>L', raw, xprbase - 0x0C + 4)[0]
    if not (xprbase + 4 <= at and at + n <= tm):
        raise ValueError("Internal: header delete outside the header")
    table_end = xprbase + 4 + count * 16
    del raw[at:at + n]
    raw[tm - n:tm - n] = b'\0' * n
    if at < table_end:                       # whole table entries removed
        count -= n // 16
        struct.pack_into('>L', raw, xprbase, count)
    for i in range(count):
        e = xprbase + 4 + i * 16
        off, size, name = struct.unpack_from('>3L', raw, e + 4)
        if xprbase + off >= at:
            off -= n
        if xprbase + name >= at:
            name -= n
        struct.pack_into('>3L', raw, e + 4, off, size, name)


def _iter_blocks(raw, xprbase):
    """(object index, object base, [block addresses]) for every object."""
    mdlbase = _find_model_bases(raw, xprbase)[0]
    num = struct.unpack_from('>L', raw, mdlbase + 0x14)[0]
    tab = struct.unpack_from('>L', raw, mdlbase + 0x20)[0]
    for k in range(num):
        ob = mdlbase + struct.unpack_from('>L', raw, mdlbase + tab + 4 * k)[0]
        mc = struct.unpack_from('>L', raw, ob + 0x14)[0]
        mt = struct.unpack_from('>L', raw, ob + 0x20)[0]
        yield k, ob, [ob + o for o in struct.unpack_from('>%dL' % mc, raw, ob + mt)]
