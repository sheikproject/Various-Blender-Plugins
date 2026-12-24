"""Physics records of a .cat: chains, cloth, sheets, rings, pendulums and bone objects."""

import math
import os
import struct

from .bones import BONES_NAMES


def parse_cat_physics_grids(filename):
    """Best-effort extraction of MULTI_CLOTH physics/cloth grid node
    positions from a CAT file, for use as visual reference markers only
    (NOT a simulation - see below).

    Confirmed structure (verified against ayaAA.cat and cross-checked
    against doa4.xex, which has a real jump table dispatching on these
    exact tag strings - MULTI_CLOTH/CLOTH_DATA/GRID_DATA are genuine
    engine tags, not coincidental):
      MULTI_CLOTH header: count at +0x18, table offset at +0x1C, `count`
      relative offsets to CLOTH_DATA entries.
      CLOTH_DATA header: name string at +0x14, PROPERTY block offset at
      +0x20, GRID_DATA block offset at +0x24.
      GRID_DATA header: offset to a nested "GRID" tag at +0x14.
      GRID node array: starts 0x10 bytes after the "GRID" tag, each node a
      48-byte record: 4 big-endian floats (x, y, z, w) followed by 8
      unsigned ints. w == 1.0 (to a tight tolerance) for every real node;
      this is used as an end-of-array signature since no explicit node
      count field was identified with confidence.

    What this does NOT tell us (and why nothing here drives a simulation):
    the executable confirms cloth/grid positions get computed through
    dedicated matrix-math and a Mersenne-Twister-style RNG (for wind/
    turbulence) at runtime - the stiffness/damping/connectivity that
    actually animates these nodes lives in code and in the PROPERTY block
    (not decoded here), not in a form this function extracts. The
    positions returned are the game's rest-pose grid layout only.
    """
    grids = []  # list of dicts: {"name": str, "positions": [(x,y,z), ...]}
    if not os.path.isfile(filename):
        return grids

    with open(filename, "rb") as f:
        raw = f.read()

    def u32(off):
        if off + 4 > len(raw):
            return None
        return struct.unpack_from(">L", raw, off)[0]

    multi_off = raw.find(b"MULTI_CLOTH")
    if multi_off == -1:
        return grids

    try:
        count = u32(multi_off + 0x18)
        table_off = u32(multi_off + 0x1C)
        if not count or not table_off or count > 64:
            return grids

        for i in range(count):
            entry_off = u32(multi_off + table_off + i * 4)
            if entry_off is None:
                continue
            cloth_base = multi_off + entry_off
            if raw[cloth_base:cloth_base + 10] != b"CLOTH_DATA":
                continue

            name_off = u32(cloth_base + 0x14)
            name = "cloth%d" % i
            if name_off:
                name_base = cloth_base + name_off
                end = raw.find(b"\x00", name_base)
                if 0 <= end - name_base <= 32:
                    candidate = raw[name_base:end].decode("ascii", "replace")
                    if candidate.isprintable() and candidate.strip():
                        name = candidate

            grid_data_off = u32(cloth_base + 0x24)
            if not grid_data_off:
                continue
            grid_data_base = cloth_base + grid_data_off
            if raw[grid_data_base:grid_data_base + 9] != b"GRID_DATA":
                continue

            grid_tag_rel = u32(grid_data_base + 0x14)
            if not grid_tag_rel:
                continue
            grid_tag_base = grid_data_base + grid_tag_rel
            if raw[grid_tag_base:grid_tag_base + 4] != b"GRID":
                continue

            positions = []
            pos = grid_tag_base + 0x10
            while pos + 48 <= len(raw) and len(positions) < 4096:
                x, y, z, w = struct.unpack_from(">4f", raw, pos)
                if abs(w - 1.0) > 1e-4:
                    break
                positions.append((x, y, z))
                pos += 48
            n_nodes = len(positions)

            # EDGE / TRIANGLE connectivity (added this round - previously
            # only node positions were extracted, per-cloth surface topology
            # was flagged as "found but not parsed").
            #
            # Both tables are TAG-DELIMITED, not self-terminating: the
            # record count has to come from (next_tag_offset - this_tag_
            # offset), not from scanning for an all-zero record - a
            # same-value-looking real record can appear mid-table and a
            # zero-scan stops early. Bounded this way, decode is 95.6-99.9%
            # clean (integer, in-range node index) across all 12 cloths
            # probed in ayaAA.cat + hak08.cat; the remaining fraction is
            # boundary alignment padding between sections, not bad data.
            #
            # EDGE record (16 bytes): u32 byte-offset-into-GRID-node-array,
            # f32 rest length (meters - matches real inter-node spacing),
            # u32 kind (small integer, 1-4 seen - probably which of the
            # cloth grid's structural/shear neighbor directions this is;
            # NOT decoded further), u32 padding. Only one endpoint is
            # stored explicitly per record; the record's own position in
            # the table encodes the other (implicit) endpoint under some
            # scheme not yet reverse-engineered - so this is edge-adjacency
            # data, not yet a directly usable (nodeA, nodeB) edge list.
            #
            # TRIANGLE record (12 bytes): three u32 byte-offsets, same
            # node-index formula as EDGE. This one IS immediately usable:
            # each record is a complete (i, j, k) triangle into the node
            # array.
            def _node_idx(off):
                return (off - 0x10) / 48.0

            edges = []
            triangles = []
            edge_tag = raw.find(b"EDGE", pos, pos + 64)
            if edge_tag != -1:
                tri_tag_bound = raw.find(b"TRIANGLE", edge_tag, edge_tag + 400000)
                if tri_tag_bound != -1:
                    ep = edge_tag + 16
                    n_edge_recs = (tri_tag_bound - ep) // 16
                    for k in range(n_edge_recs):
                        off_, restlen, kind, _pad = struct.unpack_from(">LfLL", raw, ep + k * 16)
                        idx = _node_idx(off_)
                        if abs(idx - round(idx)) < 1e-6 and 0 <= round(idx) < n_nodes:
                            edges.append((round(idx), restlen, kind))

                    tri_tag = tri_tag_bound
                    face_tag_bound = raw.find(b"FACE_TABLE", tri_tag, tri_tag + 800000)
                    if face_tag_bound != -1:
                        tp = tri_tag + 16
                        n_tri_recs = (face_tag_bound - tp) // 12
                        for k in range(n_tri_recs):
                            a, b, c = struct.unpack_from(">3L", raw, tp + k * 12)
                            ia, ib, ic = _node_idx(a), _node_idx(b), _node_idx(c)
                            if all(abs(x - round(x)) < 1e-6 and 0 <= round(x) < n_nodes for x in (ia, ib, ic)):
                                triangles.append((round(ia), round(ib), round(ic)))

            if positions:
                grids.append({"name": name, "positions": positions,
                               "edges": edges, "triangles": triangles})
    except (struct.error, IndexError):
        # Best-effort: any structural surprise just means no physics
        # preview for this file, never a failed import.
        return grids

    return grids


# ---------------------------------------------------------------------------
# Texture helpers
# ---------------------------------------------------------------------------

def parse_cat_cloth_writes(filename):
    """Exact cloth bindings: every CLOTH_DATA piece of the
    MULTI_CLOTH chunk with its GRID nodes, the vertices each node writes
    (GRID_WRITE) and the nodes pinned to bones (FIX_GRID). Layout (all 173
    pieces of the 70 cloth .cat files; node -> vertex positions match the
    model to 0 m on ayaAA, hak08, bra01, hel03):
      CLOTH_DATA +0x14 name, +0x24 GRID_DATA, +0x2C FIX_GRID, +0x30 GRID_WRITE
      GRID_WRITE +0x14 list offset, +0x18 target OBJECT, +0x20 node count,
        +0x24 written-vertex count; list: 0x80000000 | node, then one word
        per vertex it writes: decl << 24 | byte offset in that decl's buffer
      FIX_GRID +0x14 entry offset, +0x1C count; entries 0x20: rest position
        (vec4), 1, node byte offset in GRID (node = (off - 0x10) / 48),
        fighter bone (BONES_NAMES), 0.
    Returns [{name, obj, positions, writes {node: [(decl, off)]}, fixed
    [(node, bone)]}]."""
    out = []
    if not filename or not os.path.isfile(filename):
        return out
    d = open(filename, "rb").read()
    u32 = lambda o: struct.unpack_from(">L", d, o)[0] if o + 4 <= len(d) else 0
    mc = d.find(b"MULTI_CLOTH")
    if mc < 0:
        return out
    cnt, tab = u32(mc + 0x18), u32(mc + 0x1C)
    if not 0 < cnt <= 64:
        return out
    for i in range(cnt):
        try:
            c0 = mc + u32(mc + tab + 4 * i)
            if d[c0:c0 + 10] != b"CLOTH_DATA":
                continue
            name = "cloth%d" % i
            no = u32(c0 + 0x14)
            if no:
                e = d.find(b"\x00", c0 + no)
                cand = d[c0 + no:e].decode("ascii", "replace") if 0 <= e - (c0 + no) <= 32 else ""
                if cand.isprintable() and cand.strip():
                    name = cand
            gd = c0 + u32(c0 + 0x24)
            if d[gd:gd + 9] != b"GRID_DATA":
                continue
            gt = gd + u32(gd + 0x14)
            positions, q = [], gt + 0x10
            node_lists = []
            while q + 48 <= len(d) and len(positions) < 8192:
                x, y, z, w = struct.unpack_from(">4f", d, q)
                if abs(w - 1.0) > 1e-4:
                    break
                positions.append((x, y, z))
                node_lists.append((u32(q + 0x10), u32(q + 0x14)))
                q += 48
            # Each node's springs (node +0x10 count, +0x14 offset
            # from GRID_DATA; 16-byte entries {node offset from GRID_DATA,
            # rest length, type, 0}): type 1 joins grid neighbours, 2 the
            # diagonals, 3 the node two steps along (bend). korAA: every
            # rest length is the nodes' distance.
            springs, bad_s = [], 0
            for a_, (cnt_, off_) in enumerate(node_lists):
                if not 0 < cnt_ <= 64 or gd + off_ + 16 * cnt_ > len(d):
                    continue
                for k_ in range(cnt_):
                    noff, ln, ty = struct.unpack_from(">LfL", d, gd + off_ + 16 * k_)
                    b_ = (gd + noff - (gt + 0x10)) / 48.0
                    if b_ != int(b_) or not 0 <= b_ < len(positions):
                        bad_s += 1
                        continue
                    b_ = int(b_)
                    dist_ = math.dist(positions[a_], positions[b_])
                    if abs(dist_ - ln) > max(0.002, 0.05 * ln):
                        bad_s += 1
                        continue
                    springs.append((a_, b_, int(ty)))
            if bad_s > 0.1 * max(1, len(springs)):
                springs = []
            # TRIANGLE records (three node byte offsets) give the
            # node neighbours the importer chains the node bones along
            tris = []
            et = d.find(b"EDGE", q, q + 64)
            tt = d.find(b"TRIANGLE", et, et + 400000) if et >= 0 else -1
            ft = d.find(b"FACE_TABLE", tt, tt + 800000) if tt >= 0 else -1
            if ft >= 0:
                for p in range(tt + 16, ft - 11, 12):
                    tri = [(x - 0x10) / 48.0 for x in struct.unpack_from(">3L", d, p)]
                    if all(t == int(t) and 0 <= t < len(positions) for t in tri):
                        tris.append(tuple(int(t) for t in tri))
            gw_off = u32(c0 + 0x30)
            if not gw_off:
                continue
            gw = c0 + gw_off
            if d[gw:gw + 10] != b"GRID_WRITE":
                continue
            obj, nwrite = u32(gw + 0x18), u32(gw + 0x24)
            writes, node, n, q = {}, None, 0, gw + u32(gw + 0x14)
            while n < nwrite and q + 4 <= len(d):
                w = u32(q)
                q += 4
                if w & 0x80000000:
                    node = w & 0x7FFFFFFF
                    if node >= len(positions):
                        break
                elif node is not None:
                    writes.setdefault(node, []).append(((w >> 24) & 0x7F, w & 0xFFFFFF))
                    n += 1
            fixed = []
            fg_off = u32(c0 + 0x2C)
            if fg_off and d[c0 + fg_off:c0 + fg_off + 8] == b"FIX_GRID":
                fg = c0 + fg_off
                q, fc = fg + u32(fg + 0x14), u32(fg + 0x1C)
                for k in range(min(fc, 4096)):
                    noff, bone = u32(q + 0x20 * k + 0x14), u32(q + 0x20 * k + 0x18)
                    ni = (noff - 0x10) / 48.0
                    if ni == int(ni) and 0 <= ni < len(positions):
                        fixed.append((int(ni), int(bone)))
            out.append({"name": name, "obj": int(obj), "positions": positions, "writes": writes,
                        "fixed": fixed, "write_count": n, "triangles": tris, "springs": springs})
        except struct.error:
            continue
    return out


def parse_cat_object_chains(filename):
    """Swing chains (type 1) whose output moves whole OBJECTS (the
    importer's vertex chains skip them: 108 records in Bass, Brad Wong, Ein,
    Christie, Hayate ...). Record (DOA4 Decomp chr_phys.c chain_init):
    +0 segments, +1 fighter bone (0x80+ virtual), +2 object, +3 mode, +4
    segment length, +0x14 root and +0x24 rest direction (mode 0: angles in
    degrees) in the bone's space, +0x4C output list: modes 0, 2, 3 one u16
    object per segment, mode 1 per segment a list (0x8000 = another
    follows, 0xFFFD skipped); objects are the low 11 bits."""
    chains = []
    if not filename or not os.path.isfile(filename):
        return chains
    d = open(filename, "rb").read()
    if d[:4] != b"CAT\0" or len(d) < 0x20:
        return chains
    u32 = lambda o: struct.unpack_from(">L", d, o)[0]
    u16 = lambda o: struct.unpack_from(">H", d, o)[0]
    base = u32(8)
    if not 0x10 <= base < len(d) - 8:
        return chains
    o = base
    while o + 8 <= len(d) and d[o] != 0xFF:
        kind, off = struct.unpack_from(">b", d, o)[0], u32(o + 4)
        o += 8
        if kind != 1:
            continue
        r = base + off
        if r + 0x68 > len(d):
            continue
        count, bone, mode = d[r], d[r + 1], d[r + 3]
        out_rel = u32(r + 0x4C)
        if not out_rel or base + out_rel + 2 > len(d) or not 0 < count <= 64:
            continue
        q = base + out_rel
        if u16(q) in (0xFFFE, 0xFFFF):
            continue                               # vertex / attach chains: the other importer
        segs = []
        try:
            for _i in range(count):
                if mode == 1:
                    if u16(q) == 0xFFFD:
                        q += 2
                    objs = []
                    w = u16(q)
                    q += 2
                    while w & 0x8000:
                        objs.append(w & 0x7FF)
                        w = u16(q)
                        q += 2
                    objs.append(w & 0x7FF)
                    segs.append(objs)
                else:
                    segs.append([u16(q) & 0x7FF])
                    q += 2
        except struct.error:
            continue
        chains.append({"record": r, "count": count, "bone": bone, "object": d[r + 2], "mode": mode,
                       "length": struct.unpack_from(">f", d, r + 4)[0],
                       "root": struct.unpack_from(">3f", d, r + 0x14),
                       "dir": struct.unpack_from(">3f", d, r + 0x24), "segments": segs})
    return chains


def _cat_word_groups(d, q, n):
    """`n` vertex groups from a .cat word list at `q`: each word is decl << 24
    | byte offset in that decl's buffer, bit 0 = another word follows in the
    same group (82335EE8). A group starting with 0xFFFFFFFF ends the list
    early (the game stops writing there). Returns (groups, end)."""
    groups = []
    while len(groups) < n and q + 4 <= len(d):
        w = struct.unpack_from(">L", d, q)[0]
        if w == 0xFFFFFFFF:
            break
        q += 4
        g = [w & ~1]
        while w & 1 and q + 4 <= len(d):
            w = struct.unpack_from(">L", d, q)[0]
            q += 4
            g.append(w & ~1)
        groups.append(g)
    return groups, q


def _cat_offset_lists(d, q, n):
    """`n` lists of vec3 offsets, each ended by an entry whose x is 999.0."""
    out = []
    while len(out) < n and q + 16 <= len(d):
        cur = []
        while q + 16 <= len(d):
            v = struct.unpack_from(">4f", d, q)
            q += 16
            if abs(v[0] - 999.0) < 1e-3:
                break
            cur.append(v[:3])
        out.append(cur)
    return out


def _cat_records(d, kinds):
    """(kind, table base, record offset) of the .cat swing table entries."""
    if d[:4] != b"CAT\0" or len(d) < 0x20:
        return []
    base = struct.unpack_from(">L", d, 8)[0]
    out, o = [], base
    while 0x10 <= base and o + 8 <= len(d) and d[o] != 0xFF:
        kind, off = struct.unpack_from(">b", d, o)[0], struct.unpack_from(">L", d, o + 4)[0]
        o += 8
        if kind in kinds:
            out.append((kind, base, base + off))
    return out


def parse_cat_sheets(filename, data=None):
    """Type 2 swing records - cloth sheets around one bone: trouser legs,
    skirts, coats, sleeves (177 in 71 costumes; jan00's 2 trouser legs,
    hak00's hakama). Setup 8233C058 / step 8233D648 (v3.39.0, from the code):
      +0 / +1 (axis) / +3 flags, +2 fighter bone, +4 object (low 11 bits),
      +6 rows along the bone (max 30), +7 columns around it (max 24),
      +0xC flags, +0x10-0x34 parameters, +0x38 per-column floats, +0x3C
      per-row floats, +0x40 per-row angles, +0x44 per-row centres (vec4),
      +0x48 vertex words, +0x54 per-row anchor vertices, +0x5C offsets.
    The grid has rows x cols nodes (row-major). 8233B680 writes node k's
    position into the k-th group of the +0x48 words; with +0xC & 0x180 and
    a +0x5C list, 8233B8B8 instead walks a 999-ended offset list per node
    and writes node + node frame * offset into one group per offset.
    Returns [{record, bone, object, rows, cols, nodes: [[(offset | None,
    words), ...] per node]}]."""
    out = []
    if data is not None:
        d = bytes(data)
    elif not filename or not os.path.isfile(filename):
        return out
    else:
        d = open(filename, "rb").read()
    for _k, base, r in _cat_records(d, (2,)):
        if r + 0x60 > len(d):
            continue
        rows = d[r + 6] if d[r + 6] <= 30 else 29
        cols = d[r + 7] if d[r + 7] <= 24 else 23
        flags = struct.unpack_from(">L", d, r + 0xC)[0]
        lw, lo = struct.unpack_from(">L", d, r + 0x48)[0], struct.unpack_from(">L", d, r + 0x5C)[0]
        nodes = [[] for _ in range(rows * cols)]
        if lw:
            if flags & 0x180 and lo:
                offs = _cat_offset_lists(d, base + lo, rows * cols)
                groups, _e = _cat_word_groups(d, base + lw, sum(len(x) for x in offs))
                k = 0
                for ni, lst in enumerate(offs):
                    for e in lst:
                        if k < len(groups):
                            nodes[ni].append((e, groups[k]))
                        k += 1
            else:
                groups, _e = _cat_word_groups(d, base + lw, rows * cols)
                for ni, g in enumerate(groups):
                    nodes[ni].append((None, g))
        out.append({"record": r, "bone": d[r + 2], "object": struct.unpack_from(">H", d, r + 4)[0] & 0x7FF,
                    "rows": rows, "cols": cols, "flags": flags, "nodes": nodes})
    return out


def parse_cat_point_rings(filename, data=None):
    """Type 5 swing records (168 in 47 costumes - aya00's shorts
    hems, trouser cuffs, skirt edges): a ring of free points around one
    bone, each moving on its own. Setup 823369DC / step 823438B8 and its
    writers 82343DB8 / 82343FB8:
      +0 fighter bone, +2 object (low 11 bits), +0x1C points (vec4 in the
      bone's space, ended by x = 999.0), +0x20 optional offset lists, +0x24
      vertex words, +0x28 normal list.
    Without +0x20 point k writes its position into the k-th word group; with
    it, every point walks a 999-ended offset list and writes point + frame *
    offset into one group per offset. Returns [{record, bone, object,
    points, nodes: [[(offset | None, words), ...] per point]}]."""
    out = []
    if data is not None:
        d = bytes(data)
    elif not filename or not os.path.isfile(filename):
        return out
    else:
        d = open(filename, "rb").read()
    for _k, base, r in _cat_records(d, (5,)):
        if r + 0x2C > len(d):
            continue
        lp, lo, lw = struct.unpack_from(">3L", d, r + 0x1C)
        if not lp or not lw:
            continue
        pts, q = [], base + lp
        while q + 16 <= len(d) and len(pts) < 1024:
            v = struct.unpack_from(">4f", d, q)
            q += 16
            if abs(v[0] - 999.0) < 1e-3:
                break
            pts.append(v[:3])
        nodes = [[] for _ in pts]
        if lo:
            offs = _cat_offset_lists(d, base + lo, len(pts))
            groups, _e = _cat_word_groups(d, base + lw, sum(len(x) for x in offs))
            k = 0
            for ni, lst in enumerate(offs):
                for e in lst:
                    if k < len(groups):
                        nodes[ni].append((e, groups[k]))
                    k += 1
        else:
            groups, _e = _cat_word_groups(d, base + lw, len(pts))
            for ni, g in enumerate(groups):
                nodes[ni].append((None, g))
        out.append({"record": r, "bone": d[r], "object": struct.unpack_from(">H", d, r + 2)[0] & 0x7FF,
                    "points": pts, "nodes": nodes})
    return out


def parse_cat_pendulums(filename, data=None, kind_wanted=1):
    """Swing/pendulum chains from the CAT physics table.

    kind_wanted=15 (v3.39.0) reads the type 15 chains instead (12 in bas01,
    tin01, zac00; setup 82344CD0, writer 82345750): the same joint blocks and
    vertex words, with the joint count at +0, the fighter bone at +4, the
    parameters at +8 and the five list offsets at +0x68.

    Layout (verified on ayaAA, aya00, aya01, aya03, aya04 - every chain's
    vertices fit their joint frames rigidly to <=1e-6 m):
      header u32 @+8 = table base. Table: 8-byte entries (u8 kind, 3 pad,
      u32 offset relative to the table base), ended by 0xFF / 0x00.
      kind 1 = chain record, 0x68 bytes:
        +0x00 u8 joint count, u8 parent bone type (BONES_NAMES), u16 flags
        +0x04 4 x f32 parameters (first = segment length)
        +0x14 vec3 pivot (parent-bone local, game axes), +0x24 vec3
        +0x34 4 x f32 parameters
        +0x48 u32 A (collision shapes), B (target word), C (offset floats),
              D (vertex list), E (end of vertex list); all relative to the
              table base.
      B -> u32 0xFFFF0000 | obj (unclassified object) or 0xFFFE0000 | obj
           (CAT-classified body part); low 12 bits = TPR object index
           (bits 12-15: flags, 0x1 seen on aya02's second chain group).
      C -> one block per joint of vec4 vertex offsets in that joint's frame,
           each block ended by a vec4 whose x is 999.0.
      D -> one u32 per offset: bits 24-30 decl index, low 24 bits = byte
           offset into that decl's vertex buffer; bit 0 set = the next word
           is a seam duplicate sharing the same offset.
    Returns a list of dicts; malformed records are skipped, never guessed.
    """
    chains = []
    if data is not None:
        d = bytes(data)
    else:
        if not filename or not os.path.isfile(filename):
            return chains
        with open(filename, "rb") as f:
            d = f.read()
    if d[:4] != b"CAT\0" or len(d) < 0x20:
        return chains
    u32 = lambda o: struct.unpack_from(">L", d, o)[0]
    base = u32(8)
    if not (0x10 <= base < len(d) - 8):
        return chains
    o = base
    # Only 0xFF ends the list (823460B0); type 0 entries are real
    # records, and stopping at them lost 30 chains (bra01, gen01, bas02 ...)
    while o + 8 <= len(d) and d[o] != 0xFF:
        kind, off = d[o], u32(o + 4)
        o += 8
        if kind != kind_wanted:
            continue
        r = base + off
        if r + (0x7C if kind == 15 else 0x68) > len(d):
            continue
        try:
            if kind == 15:
                nj, bone_type = d[r], d[r + 4]
                params = struct.unpack_from(">4f", d, r + 8)
                pivot, params2 = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)
                A, B, C, D, E = (base + x for x in struct.unpack_from(">5L", d, r + 0x68))
            else:
                nj, bone_type = d[r], d[r + 1]
                params = struct.unpack_from(">4f", d, r + 4)
                pivot = struct.unpack_from(">3f", d, r + 0x14)
                params2 = struct.unpack_from(">4f", d, r + 0x34)
                A, B, C, D, E = (base + x for x in struct.unpack_from(">5L", d, r + 0x48))
            if not (0 < nj <= 64) or max(B, C, D) + 4 > len(d):
                continue
            target = u32(B)
            if (target >> 16) not in (0xFFFF, 0xFFFE):
                continue
            blocks, cur, p = [], [], C
            while len(blocks) < nj and p + 16 <= len(d):
                v = struct.unpack_from(">4f", d, p)
                p += 16
                if abs(v[0] - 999.0) < 1e-3:
                    blocks.append(cur)
                    cur = []
                else:
                    cur.append(v[:3])
                if len(cur) > 4096:
                    break
            if len(blocks) != nj:
                continue
            n = sum(len(b) for b in blocks)
            words, p = [], D
            while len(words) < n and p + 4 <= len(d):
                w = u32(p)
                p += 4
                if w == 0xFFFFFFFF:
                    break
                grp = [w & ~1]
                while w & 1 and p + 4 <= len(d):
                    w = u32(p)
                    p += 4
                    grp.append(w & ~1)
                words.append(grp)
            if len(words) != n:
                continue
        except struct.error:
            continue
        chains.append({
            "record": r, "joint_count": nj, "bone_type": bone_type,
            "flags": struct.unpack_from(">H", d, r + 2)[0],
            "params": params, "pivot": pivot, "params2": params2,
            # low 12 bits = object index; aya02's second group (after its
            # kind-250 entry) sets 0x1000 on top (0x1018 -> OBJ24), meaning
            # not yet known - kept as target_flags.
            "target_obj": target & 0x0FFF, "target_flags": (target >> 12) & 0xF,
            "target_classified": (target >> 16) == 0xFFFE,
            "blocks": blocks, "words": words,
        })
    return chains


def parse_cat_bone_objects(filename):
    """Type 3 swing records (28 in the costumes - aya00's hip mask):
    an object drawn on a fighter bone with a fixed offset and turn. Setup
    82343618, draw 82343698 (verified in the emulator):
      +0 u16 object (low 11 bits; 0x1000 = drawn in the special passes),
      +2 mode (1-3 draw), +3 fighter bone, +4 vec3 offset, +0x14 / +0x16 /
      +0x18 u16 angles about x / y / z (0x10000 = 360 degrees).
    Drawn with Rx * Ry * Rz * T(offset) * bone (row vectors), i.e. a vertex
    is turned about x, then y, then z, moved by the offset, then by the bone.
    Returns [{record, object, mode, bone, offset, angles (radians)}]."""
    out = []
    if not filename or not os.path.isfile(filename):
        return out
    d = open(filename, "rb").read()
    for _k, _base, r in _cat_records(d, (3,)):
        if r + 0x1C > len(d):
            continue
        mode, bone = d[r + 2], d[r + 3]
        if mode not in (1, 2, 3) or bone >= len(BONES_NAMES):
            continue
        ang = tuple(struct.unpack_from(">H", d, r + 0x14 + 2 * i)[0] * (2.0 * math.pi / 65536.0) for i in range(3))
        out.append({"record": r, "object": struct.unpack_from(">H", d, r)[0] & 0x7FF, "mode": mode,
                    "bone": bone, "offset": struct.unpack_from(">3f", d, r + 4), "angles": ang})
    return out
