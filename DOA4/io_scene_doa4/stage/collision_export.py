"""Writing a stage's collision."""

from pathlib import Path
import math
import os
import struct

import numpy as np

from ..formats.stage_dat import (
    DAT_TRAILER, _dat_sections, _dat_trailer, _parse_stage_collision_mesh, _parse_stage_outline,
    parse_stage_collision)
from .collision_grid import (
    COLL_DENSE_TRIS, _coll_build_grid, _coll_fit_layout, _coll_game_layout, _coll_grid_cells,
    _coll_grid_enlarge, _coll_mesh_data, _coll_outer_box, _coll_outline_data, _coll_simplify_floor,
    _coll_split_ceilings)
from .collision_meshes import _coll_floor_data, _coll_wall_data
from .xex_patches import COLL_COUNT_SITES, XEX_STAGE_START_SLOTS


def _coll_build_section(parts):
    """A whole collision section from its objects (AQU, POL, DAN,
    TCR, KYR - the game's code gives them none; the plugin's start in the
    xex reads this one): floor, a grid laid out round it (1 m cells, wider
    when the floor is big), walls. Returns (bytes, start info)."""
    empty = {"verts": np.zeros((0, 3)), "vattr": np.zeros(0, dtype=np.int64),
             "tris": np.zeros((0, 3), dtype=np.int64)}
    fl, wl = parts.get(0, []), parts.get(3, [])
    if fl:
        verts, va, tris, tfl = _coll_floor_data(fl, empty)
    else:
        tris = []
    if not tris:
        # walls only: a 1 mm floor triangle at the centre (the ground query
        # falls back to the default height 0 everywhere else)
        verts = np.array([(0.0, 0.0, 0.0), (0.001, 0.0, 0.0), (0.0, 0.0, 0.001)])
        va, tris, tfl = [0x01000000] * 3, [(0, 2, 1)], [0]
    if wl:
        ov, recs = _coll_wall_data(wl, None, None, 'wall')
    else:
        ov, recs = np.zeros((1, 3)), []
    lo = np.floor(verts[:, [0, 2]].min(0)) - 1.0
    hi = np.ceil(verts[:, [0, 2]].max(0)) + 1.0
    # A SQUARE grid. The collision start passes the two cell counts to
    # the floor's SetGrid swapped (doa4mods 0.50 BuildCollStart and the xex
    # cave start alike: the floor object got +0x58 = Z count, +0x5C = X count,
    # KYO's own start stores X first), so on a non-square grid every lookup
    # missed and the ground query fell back to its flat default (0 m): an
    # uneven floor came out flat in game. WAL's 22 x 22 grid hid it.
    # Equal counts are right either way (DOA4 emulator: A3 garden heights).
    cs = 1.0
    while max(math.ceil((hi[0] - lo[0]) / cs), math.ceil((hi[1] - lo[1]) / cs)) ** 2 > 16384:
        cs *= 2.0
    nx = nz = int(max(math.ceil((hi[0] - lo[0]) / cs), math.ceil((hi[1] - lo[1]) / cs)))
    layout = (float(lo[0]), float(lo[1]), cs, cs, nx, nz)
    grid = _coll_build_grid(verts, tris, nx * nz, [0x8000] * (nx * nz), margin=0, layout=layout)
    blobs = [b''.join(struct.pack('>3fL', float(v[0]), float(v[1]), float(v[2]), int(a) & 0xFFFFFFFF)
                      for v, a in zip(verts, va)),
             b''.join(struct.pack('>4H', t[0], t[1], t[2], int(f) & 0xFFFF) for t, f in zip(tris, tfl)),
             grid,
             b''.join(struct.pack('>3f', *(float(x) for x in v)) for v in ov),
             b''.join(struct.pack('>HHHHL', *r) for r in recs)]
    # The second mesh (parts 5-8, as MK / NY / RN have; doa4mods 0.56
    # 'collision2'): DOA2's secondary floor carried over - the fight code asks
    # its triangles' area byte (flags >> 8; 824FE7F0 tests 0x0A / 0x0D, 0x0E =
    # none: DOA2's cell types 10 / 13 / 14). MK's is the market's ceiling and
    # faces down. No grid (the game's starts give it none).
    m2l, w2l = parts.get(5, []), parts.get(7, [])
    two = None
    if m2l:
        v2, va2, t2, tf2 = _coll_floor_data(m2l, empty)
        if len(t2):
            if w2l:
                ov2, recs2 = _coll_wall_data(w2l, None, None, 'wall')
            else:
                ov2, recs2 = np.zeros((1, 3)), []
            blobs += [b''.join(struct.pack('>3fL', float(v[0]), float(v[1]), float(v[2]), int(a) & 0xFFFFFFFF)
                               for v, a in zip(v2, va2)),
                      b''.join(struct.pack('>4H', t[0], t[1], t[2], int(f) & 0xFFFF) for t, f in zip(t2, tf2)),
                      b''.join(struct.pack('>3f', *(float(x) for x in v)) for v in ov2),
                      b''.join(struct.pack('>HHHHL', *r) for r in recs2)]
            two = {'nv2': len(v2), 'nt2': len(t2), 'ne2': len(recs2),
                   'height2': float(np.asarray(v2, dtype=np.float64)[:, 1].min())}
    hdr = bytearray(0x28)
    body = bytearray()
    for k, b in enumerate(blobs):
        struct.pack_into('>L', hdr, 4 * k, 0x28 + len(body))
        body += b + b'\x00' * ((-len(b)) % 4)
    struct.pack_into('>L', hdr, 0, 0x28)
    start = {'nv': len(verts), 'nt': len(tris), 'ne': len(recs), 'layout': layout, 'height': 0.0}
    if two:
        start.update(two)
    return bytes(hdr + body), start


# A collision part whose objects were all deleted (or left with no
# faces) is emptied: the floor keeps the game's counts with one degenerate
# triangle repeated (shipped TS has such triangles) and an empty grid, so no
# query finds a floor there (the floor object's default height applies, as
# on AQU); walls get count 0 in the xex where the plugin knows the
# instruction and, for an unpatched xex, zero-length open edges (kind 0:
# the move query skips them). Before, a deleted section / part kept its
# original data - KYN's lower level stayed whole in a full stage port.
COLL_CLEARED = "cleared"


def _coll_imported_parts(dat_src):
    """{(section, part)} the importer makes objects for in a stage file:
    floor 0 and walls 3 of every mesh section, the second mesh 5 / walls 7
    where present."""
    out = set()
    try:
        secs = parse_stage_collision(dat_src)
    except ValueError:
        return out
    for si, col in secs:
        if col.get("kind") != "mesh":
            continue
        out.add((int(si), 0))
        if "outline_verts" in col:
            out.add((int(si), 3))
        if "mesh2" in col:
            out.add((int(si), 5))
        if "outline2" in col:
            out.add((int(si), 7))
    return out


def export_stage_collision(dat_src, objects, dat_out, report, cleared=(), dat_name=None):
    """Write the edited collision of a sXX_dat.bin (every part).

    Exact: no part changes size (vertices moved, flags / attributes edited)
    - written in place; an unedited file comes back byte-identical.
    Rebuilt: any part changes size (faces or wall edges added / removed,
    a new floor from "Make collision from mesh", walls from "Generate
    walls"): the section is laid out again from its parts. The floor's grid
    is rebuilt (+2 cell margin, _coll_build_grid); the floor must stay
    within the file's X / Z bounds, and two unused anchor vertices keep
    those bounds exactly (the game derives the grid size from them - it is
    not stored). The rebuilt section goes to the end of the file (only its
    header entry moves); the first section only takes a rebuild that fits
    its own space (its offset is the header size).

    v3.40.0: the stage code's counts are no longer a limit where the plugin
    knows the instruction (COLL_COUNT_SITES): more vertices / triangles /
    walls than the file had are written as they are and the counts go to
    report['_xex'][file] for the xex. Stages without collision (AQU, POL,
    DAN, TCR, KYR) get a whole new section, read by a start the plugin
    puts in the xex."""
    raw = bytearray(Path(dat_src).read_bytes())
    secs = {i: (o, e) for i, o, e in _dat_sections(raw)}
    src_name = os.path.basename(dat_src)
    if src_name.endswith(".orig"):
        src_name = src_name[:-5]
    # Written into another stage slot - the counts / start are that
    # slot's (a source with its own collision code moved to a slot without
    # one keeps its sections; the slot's start reads the plugin's section)
    dat_name = dat_name or src_name
    sites = COLL_COUNT_SITES.get(dat_name, {})
    own_start = dat_name in XEX_STAGE_START_SLOTS
    xinfo = report.setdefault('_xex', {}).setdefault(dat_name, {'counts': {}, 'start': None, 'raised': False})

    def game_counts(si, part, used, orig, what):
        """The counts the game will read for a part: the file's (fewer are
        padded) or, past them, the used ones - raised in the xex."""
        keys = tuple(k for k, _v in what)
        if all(u <= o for u, o in zip(used, orig)):
            res = tuple(orig)
        elif all(k in {s[0] for s in sites.get((si, part), ())} for k in keys):
            res = tuple(used)
            xinfo['raised'] = True
        else:
            return None
        if (si, part) in sites:
            xinfo['counts'][(si, part)] = dict(zip(keys, res))
        return res

    by_sec = {}
    for ob in objects:
        si = ob.get("DOA_COLL_SECTION")
        if si is not None and (int(si) in secs or own_start):
            by_sec.setdefault(int(si), {}).setdefault(int(ob.get("DOA_COLL_PART", 0 if ob.get("DOA_COLL_KIND") == "mesh"
                                                                   else 3)), []).append(ob)
    for si, part in sorted(cleared):
        if int(si) in secs:
            by_sec.setdefault(int(si), {}).setdefault(int(part), COLL_CLEARED)
    new_secs = {}
    for si, parts in sorted(by_sec.items()):
        o, e = secs.get(si, (None, None))
        col = _parse_stage_collision_mesh(raw, o, e) if o is not None else None
        if own_start and (col is not None or o is None) and (parts.get(0) or parts.get(3)):
            if si != struct.unpack_from('>L', raw, 0)[0] // 4:
                raise ValueError("%s: the collision made for this stage must be section %d (re-make it with "
                                 "DOA4 > Collision)" % (dat_name, struct.unpack_from('>L', raw, 0)[0] // 4))
            # the plugin's own section on a stage without collision: built
            # whole, its counts and grid go into the start in the xex
            data, start = _coll_build_section(parts)
            if xinfo['start'] is not None and xinfo['start']['section'] != si:
                raise ValueError("%s: one collision section per stage without collision (sections %d and %d)" % (
                    dat_name, xinfo['start']['section'], si))
            start['section'] = si
            xinfo['start'] = start
            new_secs[si] = data
            report.setdefault('collision', []).append((si, "new section", 5, len(data)))
            continue
        if o is None:
            continue
        if col is None:
            # 0x18 outline sections (AQU, POL, KYR): vertex moves only
            obl = parts.get(-1)
            c18 = _parse_stage_outline(raw, o, e)
            if not obl or c18 is None:
                continue
            ob = obl[0]
            if ob.get("DOA_COLL_V2"):
                ov, recs = _coll_wall_data(obl, c18['verts'], c18['edges'], 'edge18')
                if len(ov) != len(c18['verts']) or sorted(frozenset(r[:2]) for r in recs) != \
                        sorted(frozenset(r[:2]) for r in c18['edges']):
                    report['warnings'].append("%s: edges added or removed; this section type takes vertex "
                                              "moves only - kept" % ob.name)
                    continue
                vb = o + struct.unpack_from('>L', raw, o + 4)[0]
                for i, v in enumerate(ov):
                    if not np.array_equal(v, c18['verts'][i]):
                        struct.pack_into('>3f', raw, vb + 12 * i, *(float(x) for x in v))
                report.setdefault('collision', []).append((si, "outline", len(ov), 0))
                continue
            me = ob.data
            if len(me.vertices) != len(c18['verts']):
                report['warnings'].append("%s: outline vertex count changed; this section type takes "
                                          "vertex moves only - kept" % ob.name)
                continue
            co = np.empty(len(me.vertices) * 3)
            me.vertices.foreach_get("co", co)
            h = [0.0] * len(me.vertices)
            if me.attributes.get("doa_h") is not None:
                me.attributes["doa_h"].data.foreach_get("value", h)
            vb = o + struct.unpack_from('>L', raw, o + 4)[0]
            for i, (x, y, _z) in enumerate(co.reshape(-1, 3).tolist()):
                struct.pack_into('>3f', raw, vb + 12 * i, x, float(h[i]), -y)
            report.setdefault('collision', []).append((si, "outline", len(me.vertices), 0))
            continue
        P = col['pointers']
        span = lambda k: (P[k], P[k + 1] if k + 1 < len(P) else col['end'])
        blobs = {k: bytes(raw[span(k)[0]:span(k)[1]]) for k in range(len(P))}
        new_blobs = dict(blobs)
        changed_size = False
        # floor mesh (parts 0, 1, grid 2)
        floor_v, floor_t = col['verts'], [tuple(int(i) for i in t) for t in col['tris']]
        obl = parts.get(0)
        ob = obl[0] if obl and obl is not COLL_CLEARED else None
        tris = None
        if ob is not None:
            if ob.get("DOA_COLL_V2"):
                obl, ceil = _coll_split_ceilings(obl)
                for c in ceil:
                    report['warnings'].append(
                        "%s: left out - this game has no ceilings, fighters would stand on top of it (the highest "
                        "face over a spot is the floor)" % c.name)
                ob = obl[0]
            verts, va, tris, tfl = (_coll_floor_data(obl, col) if ob.get("DOA_COLL_V2") else _coll_mesh_data(ob))
            wl = parts.get(3)
            if not wl:
                box = _coll_outer_box(col.get('outline_verts'), col.get('outline_edges'))
            elif wl is COLL_CLEARED or not wl[0].get("DOA_COLL_V2"):
                box = None
            else:
                box = _coll_outer_box(*_coll_wall_data(wl, col.get('outline_verts'), col.get('outline_edges'), 'wall'))
            if len(tris) > COLL_DENSE_TRIS:
                n0 = len(tris)
                if box is not None:             # nobody gets past the outer limits
                    xz = np.asarray(verts, dtype=np.float64)[np.asarray(tris)][:, :, [0, 2]]
                    inside = ((xz.max(1) >= box[0] - 1.0) & (xz.min(1) <= box[1] + 1.0)).all(1)
                    if inside.any():
                        tris = [t for t, k in zip(tris, inside) if k]
                        tfl = [f for f, k in zip(tfl, inside) if k]
                verts, va, tris, tfl, err = _coll_simplify_floor(verts, va, tris, tfl)
                report['warnings'].append(
                    "%s: section %d's floor has %d triangles (the game's own have at most about 1000) - written "
                    "simplified to %d, heights within %.1f cm on 95%% of it; the scene is not changed" % (
                        dat_name, si, n0, len(tris), err * 100))
        if obl is COLL_CLEARED or (ob is not None and not tris):
            # no floor left: the game's counts, one degenerate triangle on
            # one point below the old floor, every grid cell empty (its
            # 0x8000 flag kept)
            n = _coll_grid_cells(raw, o, [x - o for x in P])
            if n is None:
                raise ValueError("%s: collision grid of section %d not understood" % (dat_name, si))
            cv = np.asarray(col['verts'], dtype=np.float64)
            pt = (float(cv[:, 0].mean()), float(cv[:, 1].min()) - 100.0, float(cv[:, 2].mean()))
            new_blobs[0] = struct.pack('>3fL', pt[0], pt[1], pt[2], 0) * len(col['verts'])
            new_blobs[1] = struct.pack('>4H', 0, 0, 0, 0) * len(col['tris'])
            grid = b''.join(struct.pack('>2H', 0, struct.unpack_from('>H', raw, P[2] + 4 * c + 2)[0] & 0x8000)
                            for c in range(n))
            new_blobs[2] = grid + b'\xff' * max(0, len(blobs[2]) - len(grid))
            floor_v, floor_t = np.array([pt]), []
            game_counts(si, 0, (len(col['verts']), len(col['tris'])), (len(col['verts']), len(col['tris'])),
                        (('v', 0), ('t', 0)))
            report['warnings'].append("%s: section %d has no floor faces left - its floor was emptied" % (
                dat_name, si))
            ob = None
        if ob is not None:
            nv0, nt0 = len(col['verts']), len(col['tris'])
            gc = game_counts(si, 0, (len(verts), len(tris)), (nv0, nt0), (('v', 0), ('t', 0)))
            if gc is None:
                raise ValueError(
                    "%s: %d vertices / %d triangles, but the game reads exactly %d / %d for this "
                    "collision section (the counts are constants in the stage's code, and this one is not "
                    "known to the plugin). Use at most that many - fewer is fine" % (
                        ob.name, len(verts), len(tris), nv0, nt0))
            nv0, nt0 = gc
            same_topo = (len(verts) == len(col['verts']) and len(tris) == len(col['tris'])
                         and all(tuple(int(i) for i in a) == tuple(b) for a, b in zip(col['tris'], tris)))
            xz_moved = float(np.abs(verts[:, [0, 2]] - col['verts'][:, [0, 2]]).max()) if same_topo else 1.0
            floor_v, floor_t = verts, tris
            vb, tb = bytearray(), bytearray()
            for i, v in enumerate(verts):
                a = int(va[i]) if i < len(va) else 0
                if same_topo and a == (int(col['vattr'][i]) & 0x7FFFFFFF):
                    a = int(col['vattr'][i])            # keep the file's top bit
                if i < len(col['verts']) and np.array_equal(v, col['verts'][i]):
                    # numerically unchanged: the file's own bytes (axis flips
                    # turn +0.0 into -0.0)
                    vb += blobs[0][16 * i:16 * i + 12] + struct.pack('>L', a & 0xFFFFFFFF)
                    continue
                vb += struct.pack('>3fL', float(v[0]), float(v[1]), float(v[2]), a & 0xFFFFFFFF)
            for t, f in zip(tris, tfl):
                tb += struct.pack('>4H', t[0], t[1], t[2], int(f) & 0xFFFF)
            # the game reads exactly nv0 / nt0: fill up with copies of the
            # last vertex and the first triangle (never listed in the grid,
            # so never queried)
            for _i in range(nv0 - len(verts)):
                vb += struct.pack('>3fL', float(verts[-1][0]), float(verts[-1][1]), float(verts[-1][2]), 0)
            for _i in range(nt0 - len(tris)):
                tb += struct.pack('>4H', tris[0][0], tris[0][1], tris[0][2], int(tfl[0]) & 0xFFFF)
            if not (same_topo and xz_moved <= 0.01):
                n = _coll_grid_cells(raw, o, [x - o for x in P])
                if n is None:
                    raise ValueError("%s: collision grid of section %d not understood" % (ob.name, si))
                flags = [struct.unpack_from('>H', raw, P[2] + 4 * c + 2)[0] & 0x8000 for c in range(n)]
                fitted = _coll_fit_layout(raw, o, [x - o for x in P], n, col['verts'],
                                          [tuple(int(i) for i in t) for t in col['tris']])
                layout = _coll_game_layout(n, col['verts'], fitted) or fitted
                gx0, gz0, gs, _gs, gnx, gnz = layout
                nlo, nhi = verts[:, [0, 2]].min(0), verts[:, [0, 2]].max(0)
                if box is not None:
                    # floor past the outer limits needs no grid: the cells stay small
                    nlo, nhi = np.maximum(nlo, box[0] - 0.5), np.minimum(nhi, box[1] + 0.5)
                if (nlo[0] < gx0 - 0.01 or nlo[1] < gz0 - 0.01 or nhi[0] > gx0 + gnx * gs + 0.01
                        or nhi[1] > gz0 + gnz * gs + 0.01):
                    # The grid set in the stage's code grows (doa4mods
                    # `grid =` lines) where its float loads are known
                    big = _coll_grid_enlarge(dat_name, si, layout, nlo, nhi)
                    if big is None:
                        raise ValueError(
                            "%s: the collision floor reaches outside the section's grid (x %.2f..%.2f, z "
                            "%.2f..%.2f, set in the stage's code; new x %.2f..%.2f, z %.2f..%.2f). The plugin "
                            "can make the grid bigger only on RAY, BAB, BO, PRO and TC's floors 1/3/5/7 so "
                            "far - keep it inside here" % (ob.name, gx0, gx0 + gnx * gs, gz0, gz0 + gnz * gs,
                                                          nlo[0], nhi[0], nlo[1], nhi[1]))
                    layout, gvals = big
                    xinfo.setdefault('grid', {})[si] = gvals
                    report['warnings'].append(
                        "%s: the floor reaches past the stage's grid (x %.2f..%.2f, z %.2f..%.2f) - the grid "
                        "becomes x %g..%g, z %g..%g with %g m cells (the grid lines in the .ini, doa4mods 0.67 or "
                        "later)" % (ob.name, gx0, gx0 + gnx * gs, gz0, gz0 + gnz * gs, layout[0],
                                    layout[0] + gnx * layout[2], layout[1], layout[1] + gnz * layout[2], layout[2]))
                # the game's own layout: each triangle in the cells its
                # bounds touch (no margin needed)
                try:
                    grid = _coll_build_grid(verts, tris, n, flags, margin=0, layout=layout)
                except ValueError:
                    raise ValueError(
                        "%s: %d collision triangles are too many for the section's grid (its lists are "
                        "addressed with 16-bit offsets: 64 KB). Use fewer / bigger faces" % (ob.name, len(tris)))
                if len(grid) < len(blobs[2]):
                    grid = grid + b'\xff' * (len(blobs[2]) - len(grid))   # same size: nothing moves
                new_blobs[2] = grid
            new_blobs[0], new_blobs[1] = bytes(vb), bytes(tb)
        # outlines (walls) and the second mesh
        for pv, pe in ((3, 4), (7, 8)):
            obl = parts.get(pv)
            if obl and obl is not COLL_CLEARED and pe >= len(P):
                report['warnings'].append("%s: section %d of the file has no %swall part - %s not written" % (
                    dat_name, si, "2nd " if pv == 7 else "", ", ".join(o.name for o in obl)))
            if not obl or pe >= len(P):
                continue
            ov0 = col.get('outline_verts') if pv == 3 else (col.get('outline2') or (None, None))[0]
            orc = col.get('outline_edges') if pv == 3 else (col.get('outline2') or (None, None))[1]
            ob = obl[0] if obl is not COLL_CLEARED else None
            recs = []
            if ob is not None:
                if ob.get("DOA_COLL_V2"):
                    ov, recs = _coll_wall_data(obl, ov0, orc, 'wall')
                else:
                    ov, recs = _coll_outline_data(ob, ov0, orc, floor_v if pv == 3 else None,
                                                  floor_t if pv == 3 else [])
            if not recs:
                # no walls left: count 0 where the xex instruction is known;
                # the file keeps the old count of zero-length open edges on
                # one point (kind 0, skipped by the move query) for an
                # unpatched xex
                n_e0 = len(orc) if orc is not None else 0
                nv = len(ov0) if ov0 is not None else 1
                fp = (np.asarray(ov0, dtype=np.float64)[:, :3].mean(0) if ov0 is not None and len(ov0)
                      else np.zeros(3))
                new_blobs[pv] = struct.pack('>3f', float(fp[0]), float(fp[1]) - 100.0, float(fp[2])) * max(1, nv)
                eb = struct.pack('>HHHHL', 0, 0, 0, 0x0000, 0x7F010100) * n_e0
                old_e = blobs[pe]
                n_old = (len(old_e) // 12) * 12
                if len(eb) == n_old:
                    eb = eb + old_e[n_old:]
                new_blobs[pe] = eb
                if any(w == 'e' for w, _va, _o in sites.get((si, pv), ())):
                    xinfo['counts'][(si, pv)] = {'e': 0}
                report['warnings'].append("%s: section %d has no walls left%s - its walls were emptied" % (
                    dat_name, si, " (2nd)" if pv == 7 else ""))
                continue
            new_blobs[pv] = b''.join(
                blobs[pv][12 * i:12 * i + 12] if ov0 is not None and i < len(ov0) and np.array_equal(v, ov0[i])
                else struct.pack('>3f', *(float(x) for x in v)) for i, v in enumerate(ov))
            n_e0 = len(orc) if orc is not None else len(recs)
            if orc is not None and recs == list(orc):
                # the same walls: the part's bytes as they are (the last
                # part runs to the next section and can hold bytes after
                # the records - MK2, NY2)
                new_blobs[pe] = blobs[pe]
                game_counts(si, pv, (n_e0,), (n_e0,), (('e', 0),))
                continue
            gc = game_counts(si, pv, (len(recs),), (n_e0,), (('e', 0),))
            if gc is None:
                raise ValueError(
                    "%s: %d wall edges, but the game reads exactly %d for this section (a constant in the "
                    "stage's code, not known to the plugin for this one). Use at most that many - fewer is "
                    "fine" % (ob.name, len(recs), n_e0))
            n_e0 = gc[0]
            if recs and len(recs) < n_e0:
                recs = list(recs) + [recs[0]] * (n_e0 - len(recs))   # a doubled wall changes nothing
            if ov0 is not None and len(ov) < len(ov0):
                new_blobs[pv] += new_blobs[pv][-12:] * (len(ov0) - len(ov))   # unused copies
            eb = b''.join(struct.pack('>HHHHL', *r) for r in recs)
            old_e = blobs[pe]
            n_old = (len(old_e) // 12) * 12
            if len(eb) == n_old:
                eb = eb + old_e[n_old:]                  # the part's own padding
            new_blobs[pe] = eb
        obl = parts.get(5)
        ob = obl[0] if obl and obl is not COLL_CLEARED else None
        if obl is COLL_CLEARED and len(P) > 6 and col.get('mesh2') is not None:
            m2 = col['mesh2']
            cv = np.asarray(m2['verts'], dtype=np.float64)
            pt = (float(cv[:, 0].mean()), float(cv[:, 1].min()) - 100.0, float(cv[:, 2].mean()))
            new_blobs[5] = struct.pack('>3fL', pt[0], pt[1], pt[2], 0) * len(m2['verts'])
            new_blobs[6] = struct.pack('>4H', 0, 0, 0, 0) * len(m2['tris'])
            report['warnings'].append("%s: section %d's second floor was emptied" % (dat_name, si))
        if ob is not None and len(P) > 6:
            m2 = col.get('mesh2')
            verts, va, tris, tfl = (_coll_floor_data(obl, m2) if ob.get("DOA_COLL_V2") and m2 is not None
                                    else _coll_mesh_data(ob))
            vb = bytearray()
            for i, v in enumerate(verts):
                a = int(va[i]) if i < len(va) else 0
                if m2 is not None and i < len(m2['vattr']) and a == (int(m2['vattr'][i]) & 0x7FFFFFFF):
                    a = int(m2['vattr'][i])
                if m2 is not None and i < len(m2['verts']) and np.array_equal(v, m2['verts'][i]):
                    vb += blobs[5][16 * i:16 * i + 12] + struct.pack('>L', a & 0xFFFFFFFF)
                    continue
                vb += struct.pack('>3fL', float(v[0]), float(v[1]), float(v[2]), a & 0xFFFFFFFF)
            n2v, n2t = (len(m2['verts']), len(m2['tris'])) if m2 is not None else (len(verts), len(tris))
            gc = game_counts(si, 5, (len(verts), len(tris)), (n2v, n2t), (('v', 0), ('t', 0)))
            if gc is None:
                raise ValueError(
                    "%s: %d vertices / %d triangles, but the game reads exactly %d / %d for this collision "
                    "mesh (constants in the stage's code). Use at most that many" % (
                        ob.name, len(verts), len(tris), n2v, n2t))
            n2v, n2t = gc
            if tris:
                for _i in range(n2v - len(verts)):
                    vb += struct.pack('>3fL', float(verts[-1][0]), float(verts[-1][1]), float(verts[-1][2]), 0)
                tris = list(tris) + [tris[0]] * (n2t - len(tris))
                tfl = list(tfl) + [tfl[0]] * (n2t - len(tfl))
            new_blobs[5] = bytes(vb)
            new_blobs[6] = b''.join(struct.pack('>4H', t[0], t[1], t[2], int(f) & 0xFFFF) for t, f in zip(tris, tfl))
        changed_size = any(len(new_blobs[k]) != len(blobs[k]) for k in blobs)
        if not changed_size:
            for k, b in new_blobs.items():
                raw[span(k)[0]:span(k)[0] + len(b)] = b
            report.setdefault('collision', []).append((si, "exact", len(P), 0))
            continue
        hdr = bytearray(0x28)
        body = bytearray()
        rel = []
        for k in range(len(P)):
            rel.append(0x28 + len(body))
            body += new_blobs[k]
            body += b'\x00' * ((-len(body)) % 4)
        struct.pack_into('>%dL' % len(rel), hdr, 0, *rel)
        new_secs[si] = bytes(hdr + body)
        report.setdefault('collision', []).append((si, "rebuilt", len(P), len(body)))
    raw = bytearray(raw)          # a fresh buffer: numpy views of the old one block resizing
    # No section moves (v3.29-3.40 moved every section after a grown
    # one down, or grew the header for AQU's new section - RAY's spectators
    # broke: something in the stage reads its data at fixed places). A
    # section that no longer fits keeps its 0x28 header where it is and its
    # parts go to the end of the file (the game adds the header's offsets to
    # the section start - any distance works); the plugin's own section on a
    # stage without collision goes to the end, found by the trailer.
    head = struct.unpack_from('>L', raw, 0)[0]
    own_idx = head // 4
    own_old, moved_secs, tstart = _dat_trailer(raw)
    del raw[tstart:]                                 # the trailer is written again below
    own_at = own_old if own_idx not in new_secs else None
    for si, data in sorted(new_secs.items()):
        o, e = secs.get(si, (None, None))
        if si == own_idx:
            if own_old is not None and own_old >= max(moved_secs | {0}):
                del raw[own_old:]                    # the last block: written again in its place
            raw.extend(bytes((-len(raw)) % 16))
            own_at = len(raw)
            raw.extend(data)
            if xinfo['start'] is not None:
                xinfo['start']['offset'] = own_at
            continue
        if len(data) <= e - o:
            raw[o:o + len(data)] = data              # fits: in place
            raw[o + len(data):e] = bytes(e - o - len(data))
            moved_secs.discard(o)
            continue
        # all its parts to the end of the file, in order (exact part sizes);
        # its header stays and is listed in the trailer
        raw.extend(bytes((-len(raw)) % 16))
        tail = len(raw)
        hdr = bytearray(data[:0x28])
        for k in range(10):
            v = struct.unpack_from('>L', hdr, 4 * k)[0]
            if v:
                struct.pack_into('>L', hdr, 4 * k, tail + v - 0x28 - o)
        raw.extend(data[0x28:])
        raw[o:o + 0x28] = hdr
        raw[o + 0x28:e] = bytes(e - o - 0x28)
        moved_secs.add(o)
        report['warnings'].append("%s: collision section %d grew - its parts went to the end of the file, "
                                  "nothing else moved" % (dat_name, si))
    if new_secs or own_at is not None or moved_secs:
        raw.extend(bytes((-len(raw)) % 16))
    if own_at is not None or moved_secs:
        ms = sorted(moved_secs)
        raw.extend(struct.pack('>%dL' % len(ms), *ms) + struct.pack('>2L', own_at or 0, len(ms)) + DAT_TRAILER)
    Path(dat_out).parent.mkdir(parents=True, exist_ok=True)
    Path(dat_out).write_bytes(bytes(raw))
    return report
