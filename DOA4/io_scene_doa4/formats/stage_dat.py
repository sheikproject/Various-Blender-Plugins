"""Stage data file (sXX_dat.bin): sections, collision, outlines and motion tracks."""

import struct

import numpy as np


def _dat_sections(raw):
    """sXX_dat.bin header: section offsets, u32[header[0] / 4] (DOA4 Decomp
    stg_coll.c / stg_skel.c); 0 = unused. Returns [(index, start, end)]."""
    if len(raw) < 4:
        return []
    count = struct.unpack_from(">L", raw, 0)[0] // 4
    if not 0 < count <= 4096 or count * 4 > len(raw):
        return []
    offs = [struct.unpack_from(">L", raw, 4 * i)[0] for i in range(count)]
    size = len(raw)
    own, _moved, tstart = _dat_trailer(raw)
    if own is not None:
        offs.append(own)               # The plugin's own section, index = header count
    size = tstart
    used = sorted(o for o in offs if 0 < o < size)
    out = []
    for i, o in enumerate(offs):
        if not 0 < o < size:
            continue
        nxt = next((u for u in used if u > o), size)
        out.append((i, o, nxt))
    return out


DAT_TRAILER = b"DCOLSEC2"


def _dat_trailer(raw):
    """The plugin's trailer at the end of a stage file: (offset of
    its own collision section on a stage the game gives none, or None;
    {offsets of collision sections whose parts it moved to the end of the
    file}; where the trailer starts = the file's real end). Layout: u32
    moved offsets, u32 own offset (0 none), u32 moved count, 'DCOLSEC2'.
    Nothing else in the file moves: the xex start reads the own section at
    its offset, a moved section keeps its header (its offsets just point
    further on)."""
    n = len(raw)
    if n < 16 or bytes(raw[-8:]) != DAT_TRAILER:
        return None, set(), n
    own, cnt = struct.unpack_from(">2L", raw, n - 16)
    t = n - 16 - 4 * cnt
    if cnt > 4096 or t < 0:
        return None, set(), n
    moved = set(struct.unpack_from(">%dL" % cnt, raw, t)) if cnt else set()
    return (own if 0 < own < t else None), moved, t


def _dat_own_section(raw):
    return _dat_trailer(raw)[0]


def _dat_part_bounds(raw):
    """Every section start and collision part offset of a stage file: where
    a part moved to the end of the file (v3.41.0) stops."""
    count = struct.unpack_from(">L", raw, 0)[0] // 4 if len(raw) >= 4 else 0
    offs = [struct.unpack_from(">L", raw, 4 * i)[0] for i in range(min(count, 4096))]
    own, moved, tstart = _dat_trailer(raw)
    if own is not None:
        offs.append(own)
    out = {tstart}
    for o in offs:
        if not 0 < o < tstart:
            continue
        out.add(o)
        if o + 0x28 <= tstart and (struct.unpack_from(">L", raw, o)[0] == 0x28 or o in moved):
            for k in range(10):
                v = struct.unpack_from(">L", raw, o + 4 * k)[0]
                if v:
                    out.add(o + v)
    return sorted(out)


def _parse_stage_collision_mesh(raw, base=0x10, end=None):
    """Collision section (header word 0 = 0x28, DOA4 Decomp stg_coll.c).
    Up to 10 offsets from the section start (v3.29.0, checked on all 65
    collision sections of the 33 stages):
      0 vertices {f32 x, y, z, u32 attr}   1 triangles {u16 a, b, c, flags}
      2 grid (see _coll_grid_cells)          3 outline vertices f32 x, y, z
      4 outline edges {u16 a, b, facing angle, type, u32 flags}
      5-8 (MK, NY, RN: 9 / 10 offsets) a second mesh (5 vertices, 6
          triangles) and a second outline (7 vertices, 8 edges)
      9 (MK only) a short u16 list, kept as it is.
    The triangles are floors and slopes (all but ~130 of ~10000 face up);
    the walls are the outline edges. Each part runs to the next offset
    (before v3.29.0 the outline was read to the section end, which lost the
    16 outlines of MK, MK2, NY, NY2, RN, HEL 1 and TS2 0). None if the
    section does not fit."""
    end = len(raw) if end is None else end
    if base + 0x28 > end:
        return None
    if struct.unpack_from(">L", raw, base)[0] != 0x28 and base not in _dat_trailer(raw)[1]:
        return None
    rel = []
    for i in range(10):
        v = struct.unpack_from(">L", raw, base + i * 4)[0]
        if v == 0:
            break
        rel.append(v)
    ptrs = [base + v for v in rel]
    if len(ptrs) >= 3 and ptrs == sorted(ptrs) and ptrs[-1] >= end and ptrs[-1] < len(raw):
        # Parts moved to the end of the file (the section's header
        # stays): the last one runs to the next known offset
        end = next((b for b in _dat_part_bounds(raw) if b > ptrs[-1]), len(raw))
    if len(ptrs) < 3 or ptrs != sorted(ptrs) or ptrs[-1] > end:
        return None

    def span(k):
        return ptrs[k], (ptrs[k + 1] if k + 1 < len(ptrs) else end)

    def mesh_part(kv, kt):
        a, b = span(kv)
        c, d = span(kt)
        nv, nt = (b - a) // 16, (d - c) // 8
        if nv <= 0 or nt <= 0:
            return None
        vr = np.frombuffer(raw, dtype=">f4", count=nv * 4, offset=a).reshape(-1, 4)
        verts = vr[:, :3].astype(np.float64)
        attr = np.frombuffer(raw, dtype=">u4", count=nv * 4, offset=a).reshape(-1, 4)[:, 3]
        tr = np.frombuffer(raw, dtype=">u2", count=nt * 4, offset=c).reshape(-1, 4)
        if not np.all(np.isfinite(verts)) or tr[:, :3].max() >= nv:
            return None
        return {"verts": verts, "vattr": attr.astype(np.int64), "tris": tr[:, :3].astype(np.int64),
                "tflags": tr[:, 3].astype(np.int64)}

    def outline_part(kv, ke):
        a, b = span(kv)
        c, d = span(ke)
        nv, ne = (b - a) // 12, (d - c) // 12
        if nv <= 0 or ne <= 0:
            return None
        ov = np.frombuffer(raw, dtype=">f4", count=nv * 3, offset=a).reshape(-1, 3).astype(np.float64)
        rec = [struct.unpack_from(">HHHHL", raw, c + 12 * i) for i in range(ne)]
        while rec and not any(rec[-1]):
            rec.pop()                               # zero padding after the last edge
        rec = [r for r in rec if r[0] < nv and r[1] < nv]
        if not np.all(np.isfinite(ov)) or not rec:
            return None
        return ov, rec

    m = mesh_part(0, 1)
    if m is None:
        return None
    out = dict(m, kind="mesh", pointers=ptrs, end=end)
    if len(ptrs) >= 5:
        o = outline_part(3, 4)
        if o is not None:
            out["outline_verts"], out["outline_edges"] = o
    if len(ptrs) >= 9:
        m2 = mesh_part(5, 6)
        if m2 is not None:
            out["mesh2"] = m2
        o2 = outline_part(7, 8)
        if o2 is not None:
            out["outline2"] = o2
    return out


def _parse_stage_outline(raw, base, end):
    """Outline section (header word 0 = 0x18: sAQU, sPOL, sKYR): offsets of
    an 83 x 83 u16 grid, f32 x, y, z vertices and 8-byte edges {u16 a, b,
    facing angle, type} running to the section end. None if it does not fit."""
    if base + 0x10 > end or struct.unpack_from(">L", raw, base)[0] != 0x18:
        return None
    p_grid, p_vert, p_edge = (base + x for x in struct.unpack_from(">3L", raw, base))
    n_grid = 83 * 83
    if not (p_grid + n_grid * 2 <= p_vert <= p_edge <= end):
        return None
    grid = np.frombuffer(raw, dtype=">u2", count=n_grid, offset=p_grid).reshape(83, 83)
    nv = (p_edge - p_vert) // 12
    verts = np.frombuffer(raw, dtype=">f4", count=nv * 3, offset=p_vert).reshape(-1, 3).astype(np.float64)
    # Records are 8 bytes from p_edge itself (sAQU: 124 records)
    ne = (end - p_edge) // 8
    rec = np.frombuffer(raw, dtype=">u2", count=ne * 4, offset=p_edge).reshape(-1, 4)
    edges = [(int(r[0]), int(r[1]), int(r[2]), int(r[3])) for r in rec]
    bad = [e for e in edges if e[0] >= nv or e[1] >= nv]
    edges = [e for e in edges if e[0] < nv and e[1] < nv]
    if not np.all(np.isfinite(verts)):
        return None
    return {"kind": "outline", "grid": grid, "verts": verts, "edges": edges,
            "dropped_edges": len(bad)}


def stage_dat_tracks(raw):
    """Motion tracks of a sXX_dat.bin (DOA4 Decomp stg_skel.c STG_Track):
    {u32 frames, u32 stride}, then per frame the root position and one euler
    rotation (x, y, z radians) per bone, depth first. [(section, frames, bones, offset)]."""
    out = []
    for i, o, e in _dat_sections(raw):
        if o + 8 > e:
            continue
        frames, stride = struct.unpack_from(">2L", raw, o)
        if 0 < frames <= 100000 and stride and stride % 12 == 0 and stride <= 12 * 49 \
                and o + 8 + frames * stride <= e:
            out.append((i, frames, stride // 12 - 1, o + 8))
    return out


def parse_stage_collision(path):
    """Every collision / outline section of a sXX_dat.bin, in section order:
    [(section index, parsed dict)]. (Before v3.27.0 only the section at 0x10
    was read: TC has 13 collision sections, RN 6, DS and MK 5.)"""
    raw = open(path, "rb").read()
    out = []
    for i, o, e in _dat_sections(raw):
        col = _parse_stage_collision_mesh(raw, o, e) or _parse_stage_outline(raw, o, e)
        if col is not None:
            out.append((i, col))
    if not out:
        raise ValueError("no collision section in %s" % path)
    return out
