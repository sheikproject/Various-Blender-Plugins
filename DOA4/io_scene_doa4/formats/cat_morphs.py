"""Shape data of a .cat (MPV / MPP): bust, face and hand poses."""

import math
import os
import struct

import numpy as np


_MPP_CACHE = {}


def parse_cat_mpv_mpp(filename):
    """_parse_cat_mpv_mpp, once per file (an export asked for it 21
    times, 40% of 4mod's export time)."""
    try:
        st = os.stat(filename)
        key = (os.path.abspath(str(filename)), st.st_mtime_ns, st.st_size)
    except (OSError, TypeError, ValueError):
        return _parse_cat_mpv_mpp(filename)
    if key not in _MPP_CACHE:
        while len(_MPP_CACHE) > 3:
            _MPP_CACHE.pop(next(iter(_MPP_CACHE)))
        _MPP_CACHE[key] = _parse_cat_mpv_mpp(filename)
    got = _MPP_CACHE[key]
    return [dict(e) for e in got] if isinstance(got, list) else got


def _parse_cat_mpv_mpp(filename):
    """Decode the MPV/MPP morph-target system (found this round, not in
    any earlier DOA3/DOA4 notes - both tags are only 3 characters, which
    is why every previous tag-string scan in this project missed them:
    the scans all required 4+ characters).

    Structure, confirmed against hak08.cat:
      - exactly one "MPV\\0" tag. Its header is a small pointer table (not
        vertex data itself) - a handful of (marker, offset) pairs, offset
        relative to the MPV tag's own position, each pointing at one
        "MPP\\0" tag elsewhere in the file. This is the "shared" part:
        one MPV ties together every MPP entry.
      - each "MPP\\0" tag is a per-target-object entry: tag + 5 header
        words (A, B, C, D, E) + an (E+1)-entry offset table (relative to
        the MPP tag's own position, same convention as MULTI_CLOTH's
        table) defining E data blocks. E is the real block count - an
        earlier pass misread this as the 4th header word and got "2
        blocks" instead of the real 24; always read all 5 words.
      - block 0 of an MPP entry is usually a flagged vertex-offset index
        list: each u32 is (flag_byte << 24 | byte_offset), byte_offset
        being a multiple of 12 (one XYZ f32 triple) into the game's
        global per-character vertex pool (i.e. divide by 12 for a vertex
        index, consistent across every object in the TPR, not just the
        one this MPP targets).
      - the remaining blocks are either more index data (same flagged-
        offset shape) or real float payload - XYZ triples, tightly
        bounded (seen: roughly [-1,1]), zero NaN/Inf. On hak08.cat, two
        structurally-identical 24-block MPP entries (almost certainly a
        mirrored L/R cloth pair) sit alongside one differently-shaped
        3-block MPP entry whose float blocks are hand-scale XYZ data
        with real left/right internal mirroring - the hand/finger target
        this file's costume-select clip actually animates.

    Returns a list of dicts, one per MPP entry:
        {"tag_offset": int,
         "header": {"A":.., "B":.., "C":.., "D":.., "E":..},
         "blocks": [ {"start":.., "end":.., "size":..,
                       "kind": "index" | "float" | "unknown",
                       # kind == "index":
                       "indices": [(flag, vertex_index), ...],
                       # kind == "float":
                       "triples": [(x,y,z), ...]}, ... ]}
    Best-effort: any structural surprise drops that one block/entry
    (kind "unknown", or the entry is skipped) rather than raising, since
    this is exploratory-format territory, not a confirmed spec.
    """
    result = []
    if not filename or not os.path.isfile(filename):
        return result
    with open(filename, "rb") as f:
        raw = f.read()

    mpv_pos = raw.find(b"MPV\x00")
    if mpv_pos == -1:
        return result

    def read_u32(p):
        return struct.unpack_from(">L", raw, p)[0] if p + 4 <= len(raw) else None

    # Walk MPV's small pointer table (16 words past the tag is plenty of
    # slack - confirmed entries on hak08.cat sit within the first 15).
    mpp_positions = []
    for i in range(16):
        w = read_u32(mpv_pos + 4 + i * 4)
        if w is None:
            break
        target = mpv_pos + w
        if 0 < w < len(raw) - 4 and raw[target:target + 4] == b"MPP\x00":
            mpp_positions.append(target)

    def classify_block(bstart, bend):
        size = bend - bstart
        if size <= 0 or size % 4 != 0:
            return {"start": bstart, "end": bend, "size": size, "kind": "unknown"}
        n = size // 4
        words = struct.unpack_from(">%dL" % n, raw, bstart)

        # Index-block test: every word's top byte in a small flag set,
        # and the low 24 bits a clean multiple of 12 for the large
        # majority of entries (matches confirmed hak08.cat data at
        # ~90-100% per flag group; real files may vary, so this stays a
        # majority test rather than requiring 100%).
        flags = [w >> 24 for w in words]
        plausible_flag = sum(1 for fl in flags if fl in (0, 1, 128, 129, 130)) / n
        if plausible_flag > 0.9:
            clean12 = sum(1 for w in words if (w & 0xFFFFFF) % 12 == 0)
            if clean12 / n > 0.85:
                indices = [(w >> 24, (w & 0xFFFFFF) // 12) for w in words if (w & 0xFFFFFF) % 12 == 0]
                return {"start": bstart, "end": bend, "size": size, "kind": "index", "indices": indices}

        # Float-block test: reinterpret as f32 and check it's real,
        # bounded payload (not misaligned noise - noise shows frequent
        # NaN/Inf and a much wider magnitude spread).
        try:
            floats = struct.unpack_from(">%df" % n, raw, bstart)
        except struct.error:
            return {"start": bstart, "end": bend, "size": size, "kind": "unknown"}
        bad = sum(1 for x in floats if math.isnan(x) or math.isinf(x))
        if bad / n < 0.01 and all(abs(x) <= 4.0 for x in floats if not (math.isnan(x) or math.isinf(x))):
            # The 1% tolerance above is a per-block acceptance test, not
            # a promise every value is clean - a block can still pass it
            # while containing a handful of real NaN/Inf floats. Drop any
            # triple touched by one before returning: a single NaN in a
            # point cloud fed into SVD-based fitting (see _rigid_icp)
            # doesn't just corrupt that one point, it corrupts the shared
            # mean/covariance and makes the whole fit fail non-obviously
            # (confirmed in practice: numpy.linalg.LinAlgError: SVD did
            # not converge, from a downstream call that had no way to
            # know one of its input points was NaN).
            triples = [
                t for t in (floats[i:i + 3] for i in range(0, n - 2, 3))
                if all(not (math.isnan(x) or math.isinf(x)) for x in t)
            ]
            return {"start": bstart, "end": bend, "size": size, "kind": "float", "triples": triples}

        return {"start": bstart, "end": bend, "size": size, "kind": "unknown"}

    for tag_pos in mpp_positions:
        fields = struct.unpack_from(">5L", raw, tag_pos + 4)
        header = dict(zip("ABCDE", fields))
        n_blocks = header["E"]
        if n_blocks == 0 or n_blocks > 200:
            continue
        try:
            offs = struct.unpack_from(">%dL" % (n_blocks + 1), raw, tag_pos + 24)
        except struct.error:
            continue
        blocks = []
        for i in range(n_blocks):
            bstart, bend = tag_pos + offs[i], tag_pos + offs[i + 1]
            if bstart >= bend or bend > len(raw):
                continue
            blocks.append(classify_block(bstart, bend))
        # v3.47.0: +0x14 is the number of TARGETS; the table at +0x18 holds
        # the index list and then all of them (binder 82374E98), so the last
        # target was missing. It is as long as the others (all 163 costumes:
        # the MPV chunk ends exactly after it).
        if len(blocks) == n_blocks and n_blocks >= 2:
            bstart = tag_pos + offs[n_blocks]
            bend = bstart + blocks[-1]["size"]
            if bend <= len(raw):
                blocks.append(classify_block(bstart, bend))
        result.append({"tag_offset": tag_pos, "header": header, "blocks": blocks,
                       "obj_index": header["C"], "_raw": raw})

    return result


def mpp_decode_entry(entry):
    """Structural decode of one MPP entry (see v3.18.0 changelog).

    Returns None if the entry does not have the expected shape, otherwise
        {"obj": int, "groups": [[(decl, byte_offset), ...], ...],
         "targets": [Nx3 float64 game-space arrays, one per block >= 1]}
    targets[0] is the rest pose, targets[1:] are morph targets. Normals in
    D==2 entries are dropped (positions only).
    """
    raw = entry.get("_raw")
    blocks = entry.get("blocks") or []
    if raw is None or len(blocks) < 2:
        return None
    hdr = entry["header"]
    stride = 2 if hdr["D"] == 2 else 1
    b0 = blocks[0]
    if b0["size"] <= 0 or b0["size"] % 4:
        return None
    words = struct.unpack_from(">%dL" % (b0["size"] // 4), raw, b0["start"])
    groups, cur = [], []
    for x in words:
        if x == 0xFFFFFFFF:
            break
        fl = x >> 24
        if fl & 0x7C:
            return None
        if (fl & 0x80) and cur:
            groups.append(cur)
            cur = []
        cur.append((fl & 0x7F, x & 0xFFFFFF))
    if cur:
        groups.append(cur)
    if not groups:
        return None
    targets = []
    for b in blocks[1:]:
        need = 12 * stride * len(groups)
        # Float blocks may carry up to 15 bytes of zero padding after the
        # last point (ayaAA: 8 bytes). hak08 has none.
        if b["size"] < need or b["size"] - need >= 16:
            return None
        if b["size"] > need and any(
            raw[b["start"] + need + q] for q in range(b["size"] - need)
        ):
            return None
        f = np.frombuffer(raw, dtype=">f4", count=3 * stride * len(groups),
                          offset=b["start"]).reshape(-1, 3).astype(np.float64)
        pos = f[0::2] if stride == 2 else f
        if not np.all(np.isfinite(pos)):
            return None
        targets.append(pos)
    return {"obj": hdr["C"], "groups": groups, "targets": targets}


def _cat_pose_maps(cat_path):
    """.cat command 0x500: {'hand': {pose: key}, 'trans': {(a, b): (c, d)},
    'eyes': {pose: key}, 'mouth': {pose: key}} (missing parts empty)."""
    out = {"hand": {}, "trans": {}, "eyes": {}, "mouth": {}}
    try:
        d = open(cat_path, "rb").read()
    except OSError:
        return out
    u = lambda o: struct.unpack_from(">L", d, o)[0]
    pairs = lambda p, n: {struct.unpack_from(">b", d, p + 2 * i)[0]: struct.unpack_from(">b", d, p + 2 * i + 1)[0]
                          for i in range(n)}
    try:
        if d[:4] != b"CAT\0":
            return out
        c, a = u(4), None
        while 0 < c and c + 8 <= len(d):
            w = u(c)
            if not w:
                break
            if (w & 0xFFFF) == 0x500:
                a = u(c + 4)
            c += 4 * ((d[c] & 3) + 1)
        if a is None or u(a) != 0x617061:      # 'apa'
            return out
        cnt = u(a + 4)
        if cnt > 0 and u(a + 8):
            e = u(a + 8)
            out["hand"] = pairs(u(e + 4), u(e))
            for k in range(u(e + 8)):
                src, p = struct.unpack_from(">lL", d, u(e + 12) + 8 * k)
                while True:
                    to, typ, x, y = struct.unpack_from(">4b", d, p)
                    if to == -1:
                        break
                    if typ == 0:
                        out["trans"][(src, to)] = out["trans"][(to, src)] = (-1, -1)
                    elif typ == 1:
                        out["trans"][(src, to)] = out["trans"][(to, src)] = (x, -1)
                    elif typ == 2:
                        out["trans"][(src, to)] = (x, y)
                        out["trans"][(to, src)] = (y, x)
                    p += 4
        for k, part in ((1, "eyes"), (2, "mouth")):
            if cnt > k and u(a + 8 + 4 * k):
                r = u(a + 8 + 4 * k)
                out[part] = pairs(u(r + 4), u(r))
    except struct.error:
        pass
    return out
