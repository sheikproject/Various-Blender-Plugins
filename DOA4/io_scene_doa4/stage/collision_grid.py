"""The search grid the game finds collision with."""

from collections import Counter
from pathlib import Path
import math
import os
import struct

import bpy
import mathutils.kdtree
import numpy as np
from mathutils import Vector

from ..formats.stage_dat import _dat_sections, _parse_stage_collision_mesh
from .collision_kinds import _coll_attr, _coll_world_co


# --- Stage collision export ----------------------------------------

def _coll_grid_cells(raw, sec, p):
    """Cell count of a collision section's grid (section pointer 2 .. 3):
    a table of {u16 list offset (bytes, from the end of the table), u16 count
    | 0x8000 flag} per cell, then the lists (u16 triangle numbers, each list
    padded to 4 bytes with 0xFFFF). The count is the one that makes table +
    lists fill the region exactly (one solution in all 64 shipped sections)."""
    g0, g1 = sec + p[2], sec + p[3]
    gbytes = g1 - g0
    hw = struct.unpack_from('>%dH' % (gbytes // 2), raw, g0)
    if hw[0] != 0:
        return None
    for n in range(1, gbytes // 4 + 1):
        off, cnt = hw[2 * (n - 1)], hw[2 * (n - 1) + 1] & 0x7FFF
        if 4 * n + off + ((2 * cnt + 3) & ~3) != gbytes:
            continue
        exp, ok = 0, True
        for c in range(n):
            o2, c2 = hw[2 * c], hw[2 * c + 1] & 0x7FFF
            if o2 != exp:
                ok = False
                break
            exp = o2 + ((2 * c2 + 3) & ~3)
        if ok:
            return n
    return None


# Collision grid layouts as the stages' own code sets them (collision object
# 82E76500 vtable +0x10, 825504F8: xmin, xmax, zmin, zmax, cell size, nx,
# nz; cell = ix * nz + iz). Read from every call in doa4.xex; the cell
# counts match the shipped sections (RAY -15..15, 1 m, 30 x 30).
COLL_GRID_LAYOUTS = (
    (-172, 44, -62, 242, 2, 108, 152),
    (-116, 116, -116, 116, 2, 116, 116),
    (-62, 74, -62, 64, 2, 68, 63),
    (-52, 48, -24, 58, 2, 50, 41),
    (-46, 35, -57, 9, 1, 81, 66),
    (-46, 58, -66, 8, 2, 52, 37),
    (-44, 66, -22, 22, 2, 55, 22),
    (-42.9, 37.62, -36.96, 35.64, 0.66, 122, 110),
    (-40, 40, -36, 36, 2, 40, 36),
    (-40, 42, -18, 58, 2, 41, 38),
    (-36, 36, -40, 40, 2, 36, 40),
    (-36, 41, -47, 22, 1, 77, 69),
    (-36, 42, -28, 46, 2, 39, 37),
    (-35.1, 35.75, -36.4, 39.65, 0.65, 109, 116),
    (-34, 30, -76, -16, 2, 32, 30),
    (-31, 21.5, 16, 54.5, 0.5, 105, 77),
    (-28.5, 31.5, -16.5, 36.5, 0.5, 120, 106),
    (-28, 0, -10, 10, 2, 14, 10),
    (-28, 4, -18, 2, 2, 16, 10),
    (-28, 16, -42, 12, 2, 22, 27),
    (-27.5, 27, -62, -7.5, 0.5, 109, 109),
    (-26.4, 29.6, -48.8, 2.4, 0.8, 69, 63),
    (-23, 23, -23, 23, 0.5, 92, 92),
    (-22, 2, 16, 42, 2, 12, 13),
    (-22, 22, -22, 22, 2, 22, 22),
    (-21.7, 21.7, -21.7, 21.7, 0.35, 124, 123),
    (-21, 19, -17, 27, 1, 40, 44),
    (-20, 20, -20, 20, 2, 20, 20),
    (-20, 20, -14, 14, 2, 20, 14),
    (-20, 26, -32, 36, 2, 23, 34),
    (-20, 40, -18, 10, 2, 30, 14),
    (-19.5, 19.5, -35, 31.5, 0.5, 78, 133),
    (-19.5, 20, -18, 17.5, 0.5, 79, 71),
    (-18.4, 18.4, -18.4, 18.4, 0.8, 45, 45),
    (-18, 20, -20, 32, 2, 19, 26),
    (-17.5, 14, -14.5, 17, 0.5, 63, 63),
    (-17.5, 16.5, 9, 43.5, 0.5, 68, 69),
    (-17, 17, -17.5, 11.5, 0.5, 68, 58),
    (-16, 4, -28, 0, 2, 10, 14),
    (-16, 16, -40, 17, 0.5, 64, 114),
    (-16, 16, -40, 18, 2, 16, 29),
    (-16, 16, -21, 17, 0.5, 64, 76),
    (-16, 20, -28, 4, 2, 18, 16),
    (-15.5, 14.5, -2, 24, 0.5, 60, 52),
    (-15, 15, -15, 15, 1, 30, 30),
    (-14, 6, -20, 14, 2, 10, 17),
    (-10, 10, -24, 0, 2, 10, 12),
    (-8, 8, -4, 14, 2, 8, 9),
    (-8, 8, 6, 28, 2, 8, 11),
    (-8, 15, 22, 41.5, 0.5, 46, 39),
    (-6, 10, -24, -12, 2, 8, 6),
    (-0.5, 20.5, 33, 57, 0.5, 42, 48),
    (6, 36, -20, -10, 2, 15, 5),
    (68, 168, 110, 208, 2, 50, 49),
    (72, 148, 114, 190, 2, 38, 38),
    (96, 106, 156, 168, 2, 5, 6),
    (96, 124, 136, 164, 2, 14, 14),
)


# Where a section's SetGrid floats come from in its stage start (Rev 1
# lfs addresses; f1..f5 = x min, x max, z min, z max, cell). The game finds no
# floor outside the grid (82550670 gives an empty cell past nx / nz), so floor
# reaching out of it needs a bigger grid: doa4mods 0.62 `grid = <lfs> <value>`
# points the lfs at a value of its own. These starts load x and z from the same
# constants; the cell count stays (the grid table keeps its size), the cells grow.
COLL_GRID_SITES = {
    'sRAY_dat.bin': {0: {'x0': 0x8269916C, 'x1': 0x82699160, 'z0': 0x8269916C, 'z1': 0x82699160, 'cell': 0x82699158}},
    'sBAB_dat.bin': {0: {'x0': 0x825812C4, 'x1': 0x825812B8, 'z0': 0x825812C4, 'z1': 0x825812B8, 'cell': 0x825812B0}},
    'sBO_dat.bin': {0: {'x0': 0x82587114, 'x1': 0x82587108, 'z0': 0x82587114, 'z1': 0x82587108, 'cell': 0x82587100}},
    'sPRO_dat.bin': {0: {'x0': 0x8267F458, 'x1': 0x8267F44C, 'z0': 0x8267F458, 'z1': 0x8267F44C, 'cell': 0x8267F444}},
    'sTC_dat.bin': {
        1: {'x0': 0x826C7954, 'x1': 0x826C7948, 'z0': 0x826C7954, 'z1': 0x826C7948, 'cell': 0x826C7940},
        3: {'x0': 0x826C7CBC, 'x1': 0x826C7CB0, 'z0': 0x826C7CBC, 'z1': 0x826C7CB0, 'cell': 0x826C7CA8},
        5: {'x0': 0x826C8024, 'x1': 0x826C8018, 'z0': 0x826C8024, 'z1': 0x826C8018, 'cell': 0x826C8010},
        7: {'x0': 0x826C838C, 'x1': 0x826C8380, 'z0': 0x826C838C, 'z1': 0x826C8380, 'cell': 0x826C8378}},
}


def _coll_grid_enlarge(dat_name, si, layout, lo, hi):
    """A grid layout holding x lo[0]..hi[0], z lo[1]..hi[1] with the section's
    own cell counts (whole-metre bounds, 1/8 m cells: exact in the game's
    floats), and the values for its lfs sites; None where the sites are not
    known."""
    sites = COLL_GRID_SITES.get(dat_name, {}).get(int(si))
    if not sites:
        return None
    gx0, gz0, gs, _gs, nx, nz = layout
    x0 = min(gx0, math.floor(float(lo[0]) - 0.5))
    z0 = min(gz0, math.floor(float(lo[1]) - 0.5))
    x1 = max(gx0 + nx * gs, math.ceil(float(hi[0]) + 0.5))
    z1 = max(gz0 + nz * gs, math.ceil(float(hi[1]) + 0.5))
    if sites['x0'] == sites['z0']:
        x0 = z0 = min(x0, z0)
    if sites['x1'] == sites['z1']:
        x1 = z1 = max(x1, z1)
    cell = math.ceil(max((x1 - x0) / nx, (z1 - z0) / nz) * 8.0) / 8.0
    x1, z1 = x0 + nx * cell, z0 + nz * cell
    if sites['x1'] == sites['z1']:
        x1 = z1 = max(x1, z1)
    vals = {}
    for key, v in (('x0', x0), ('x1', x1), ('z0', z0), ('z1', z1), ('cell', cell)):
        vals[sites[key]] = float(v)
    return (float(x0), float(z0), float(cell), float(cell), nx, nz), vals


def _coll_game_layout(n, verts, fitted=None):
    """The game's grid layout for a section of n cells: the table entry with
    nx * nz = n that holds the section's vertices (closest to the fitted
    layout when several do), as (x0, z0, sx, sz, nx, nz); None if none."""
    lo, hi = verts[:, [0, 2]].min(0), verts[:, [0, 2]].max(0)
    best = None
    for x0, x1, z0, z1, cell, nx, nz in COLL_GRID_LAYOUTS:
        if nx * nz != n:
            continue
        out = max(0.0, x0 - lo[0], z0 - lo[1], hi[0] - x1, hi[1] - z1)
        d = out + (abs(fitted[0] - x0) + abs(fitted[1] - z0) if fitted else 0.0)
        if best is None or d < best[0]:
            best = (d, (float(x0), float(z0), float(cell), float(cell), int(nx), int(nz)))
    return best[1] if best is not None and best[0] < 4.0 else None


def _coll_budget(ob):
    """Counts the game takes for this collision object's part, from its
    sXX_dat.bin (the stages' code passes them as constants): {'verts',
    'tris'} for a floor / second mesh, {'edges'} for walls; None if unknown."""
    path = str(ob.get("DOA_COLL_FILE", ""))
    if os.path.isfile(path + ".orig"):
        path = path + ".orig"
    si, part = ob.get("DOA_COLL_SECTION"), int(ob.get("DOA_COLL_PART", 0))
    if not path or si is None or not os.path.isfile(path):
        return None
    try:
        raw = Path(path).read_bytes()
        sec = {i: (o, e) for i, o, e in _dat_sections(raw)}.get(int(si))
        col = _parse_stage_collision_mesh(raw, sec[0], sec[1]) if sec else None
    except Exception:
        return None
    if col is None:
        return None
    if part == 0:
        return {'verts': len(col['verts']), 'tris': len(col['tris'])}
    if part == 5 and col.get('mesh2') is not None:
        return {'verts': len(col['mesh2']['verts']), 'tris': len(col['mesh2']['tris'])}
    if part == 3 and col.get('outline_edges') is not None:
        return {'edges': len(col['outline_edges'])}
    if part == 7 and col.get('outline2') is not None:
        return {'edges': len(col['outline2'][1])}
    return None


def _coll_tri_count(me):
    return sum(max(0, len(p.vertices) - 2) for p in me.polygons)


def _coll_grid_layout(verts, n):
    """Grid layout from the vertex bounds: the factorisation nx * nz = n
    whose cells come closest to square, cells spanning the bounds (z-major).
    It matches 80-98% of the shipped lists, so rebuilt lists use a margin."""
    xs, zs = verts[:, 0], verts[:, 2]
    x0, x1, z0, z1 = float(xs.min()), float(xs.max()), float(zs.min()), float(zs.max())
    best = None
    for nx in range(1, n + 1):
        if n % nx:
            continue
        nz = n // nx
        sx, sz = (x1 - x0) / nx or 1.0, (z1 - z0) / nz or 1.0
        r = max(sx, sz) / min(sx, sz)
        if best is None or r < best[0]:
            best = (r, nx, nz, sx, sz)
    _r, nx, nz, sx, sz = best
    return x0, z0, sx, sz, nx, nz


def _coll_fit_layout(raw, sec, p, n, verts, tris):
    """The section's own grid layout, fitted to its original cell lists:
    per axis the cell size and origin under which the listed triangles
    overlap their cells best (z-major order; nx x nz near the bounds'
    aspect). Shipped grids fit 94-100% (RAY: 1 m cells from -15, BRI 2 m
    from -20); the rest are triangles the game lists one cell further, as
    a margin. Returns (x0, z0, sx, sz, nx, nz)."""
    g0 = sec + p[2]
    hw = struct.unpack_from('>%dH' % (2 * n), raw, g0)
    tb = np.array([[verts[list(t), 0].min(), verts[list(t), 0].max(),
                    verts[list(t), 2].min(), verts[list(t), 2].max()] for t in tris])
    ex = float(verts[:, 0].max() - verts[:, 0].min()) or 1.0
    ez = float(verts[:, 2].max() - verts[:, 2].min()) or 1.0
    best_all = None
    for nx in [d for d in range(1, n + 1) if n % d == 0]:
        nz = n // nx
        if abs(math.log((nx / nz) / (ex / ez))) > math.log(1.6):
            continue
        pairs = []
        for c in range(n):
            off, cnt = hw[2 * c], hw[2 * c + 1] & 0x7FFF
            for ti in struct.unpack_from('>%dH' % cnt, raw, g0 + 4 * n + off):
                if ti < len(tris):
                    pairs.append((ti, c // nz, c % nz))
        if not pairs:
            continue
        P = np.array(pairs)
        res = []
        for axis, cnt, lo_, hi_ in ((0, nx, verts[:, 0].min(), verts[:, 0].max()),
                                    (1, nz, verts[:, 2].min(), verts[:, 2].max())):
            ext = float(hi_ - lo_) or 1.0
            a = tb[P[:, 0], 2 * axis]
            b = tb[P[:, 0], 2 * axis + 1]
            idx = P[:, 1 + axis]
            best = None
            for S in np.linspace(ext / cnt * 0.97, (ext / (cnt - 1) if cnt > 1 else ext) * 1.03, 120):
                for off in np.linspace(-S, 0.0, 30):
                    x0 = lo_ + off
                    if x0 + cnt * S < hi_ - 1e-3:
                        continue
                    ok = float(np.mean((a <= x0 + (idx + 1) * S + 1e-4) & (b >= x0 + idx * S - 1e-4)))
                    if best is None or ok > best[0]:
                        best = (ok, float(S), float(x0))
            res.append(best)
        if None in res:
            continue
        score = res[0][0] * res[1][0]
        if best_all is None or score > best_all[0]:
            best_all = (score, nx, nz, res)
    if best_all is None:
        x0, z0, sx, sz, nx, nz = _coll_grid_layout(verts, n)
        return x0, z0, sx, sz, nx, nz
    _sc, nx, nz, res = best_all
    return res[0][2], res[1][2], res[0][1], res[1][1], nx, nz


# The shipped grids list a triangle in every cell it overlaps once the cell
# is grown by 0.10 m on each side (all 65 sections: none missing, none extra)
COLL_GRID_REACH = 0.10


def _tri_overlaps_cell(t, cx, cz, sx, sz, eps=1e-4):
    """Separating-axis test of a triangle (3 x (x, z)) against the cell
    [cx, cx + sx] x [cz, cz + sz]."""
    if (t[:, 0].max() < cx - eps or t[:, 0].min() > cx + sx + eps or
            t[:, 1].max() < cz - eps or t[:, 1].min() > cz + sz + eps):
        return False
    corners = ((cx, cz), (cx + sx, cz), (cx, cz + sz), (cx + sx, cz + sz))
    for k in range(3):
        ax, az = t[k]
        bx, bz = t[(k + 1) % 3]
        nxx, nzz = bz - az, ax - bx            # edge normal
        tp = [nxx * x + nzz * z for x, z in t]
        cp = [nxx * x + nzz * z for x, z in corners]
        if max(tp) < min(cp) - eps * (abs(nxx) + abs(nzz)) or min(tp) > max(cp) + eps * (abs(nxx) + abs(nzz)):
            return False
    return True


def _coll_build_grid(verts, tris, n, flags, margin=2, layout=None):
    """Table + lists for n cells: every triangle in each cell its bounding
    box (grown by `margin` cells) touches - a superset of the cells it
    really touches, so a floor / wall query finds it whatever the exact
    origin the game uses. Cell flags (0x8000) are kept from the file."""
    x0, z0, sx, sz, nx, nz = layout or _coll_grid_layout(verts, n)
    cells = [[] for _ in range(n)]
    g = COLL_GRID_REACH if margin == 0 else 0.0
    for ti, t in enumerate(tris):
        p = verts[list(t)]
        i0 = max(0, int(math.floor((p[:, 0].min() - g - x0) / sx)) - margin)
        i1 = min(nx - 1, int(math.floor((p[:, 0].max() + g - x0) / sx)) + margin)
        j0 = max(0, int(math.floor((p[:, 2].min() - g - z0) / sz)) - margin)
        j1 = min(nz - 1, int(math.floor((p[:, 2].max() + g - z0) / sz)) + margin)
        tri2 = p[:, [0, 2]]
        for i in range(i0, i1 + 1):
            for j in range(j0, j1 + 1):
                if margin == 0 and not _tri_overlaps_cell(tri2, x0 + i * sx - g, z0 + j * sz - g,
                                                          sx + 2 * g, sz + 2 * g):
                    continue       # bounds touch, the triangle doesn't
                cells[i * nz + j].append(ti)
    if sum(2 * (len(lst) + len(lst) % 2) for lst in cells) > 0xFFFF:
        raise ValueError("collision grid lists are too long; the 16-bit offsets allow 65535 bytes")
    table, lists = bytearray(), bytearray()
    for c, lst in enumerate(cells):
        table += struct.pack('>2H', len(lists), (len(lst) & 0x7FFF) | (flags[c] if c < len(flags) else 0))
        lists += struct.pack('>%dH' % len(lst), *lst)
        if len(lst) % 2:
            lists += b'\xff\xff'
    if len(lists) > 0xFFFF:
        raise ValueError("collision grid lists are %d bytes; the 16-bit offsets allow 65535" % len(lists))
    return bytes(table + lists)


# --- dense floors and ceilings -------------------------------------
# The ground query takes the highest triangle over a point whatever its
# winding (emulated: a ceiling 6 m over RAY's arena gives a floor height of
# 6 m) and tries every triangle of the cell; shipped floors have at most 1055
# triangles and 32 per cell.
COLL_DENSE_TRIS = 3000


def _coll_bvh(verts, tris):
    from mathutils.bvhtree import BVHTree
    return BVHTree.FromPolygons([tuple(float(c) for c in v) for v in verts], [tuple(int(i) for i in t) for t in tris])


def _coll_top(bvh, pts):
    """Height of the highest surface at each (x, z); nan where there is none."""
    out = np.full(len(pts), np.nan)
    down = Vector((0.0, -1.0, 0.0))
    for i, (x, z) in enumerate(pts):
        hit = bvh.ray_cast(Vector((float(x), 1000.0, float(z))), down)
        if hit[0] is not None:
            out[i] = hit[0].y
    return out


def _coll_split_ceilings(obs):
    """(objects to write, ceiling objects left out): a new object whose faces
    all look down, over a floor, would be the floor the fighters stand on."""
    up_v, up_t, down = [], [], []
    for ob in obs:
        me = ob.data
        if not len(me.polygons):
            continue
        co, _M = _coll_world_co(ob)
        g = np.stack([co[:, 0], co[:, 2], -co[:, 1]], 1).astype(np.float64)
        tris = np.array([(p.vertices[0], p.vertices[k], p.vertices[k + 1]) for p in me.polygons
                         for k in range(1, len(p.vertices) - 1)])
        ny = np.cross(g[tris[:, 1]] - g[tris[:, 0]], g[tris[:, 2]] - g[tris[:, 0]])[:, 1]
        own = me.attributes.get("doa_rec")
        shipped = len(ob.get("DOA_COLL_KEEP_TRIS", [])) or (
            own is not None and own.domain == 'FACE' and any(_coll_attr(me, "doa_rec", 0, len(me.polygons))))
        if not shipped and (ny <= 0).all():
            down.append((ob, g[tris].mean(1)))
        else:
            up_t.extend((tris[ny > 0] + sum(len(v) for v in up_v)).tolist())
            up_v.append(g)
    if not down or not up_t:
        return list(obs), []
    bvh = _coll_bvh(np.concatenate(up_v), up_t)
    out = []
    for ob, cen in down:
        if np.nanmax(np.append(cen[:, 1] - _coll_top(bvh, cen[:, [0, 2]]), -1.0)) > 1.0:
            out.append(ob)
    return [o for o in obs if o not in out], out


def _coll_outer_box(verts, recs):
    """((x0, z0), (x1, z1)) of the section's outer limits (wall kind FE) when
    they form a closed ring - no fighter gets past them; None otherwise."""
    if verts is None or not recs:
        return None
    deg, pts = {}, []
    for r in recs:
        if int(r[3]) != 0xFEFE:
            continue
        for i in (int(r[0]), int(r[1])):
            p = (float(verts[i][0]), float(verts[i][2]))
            k = (round(p[0], 2), round(p[1], 2))
            deg[k] = deg.get(k, 0) + 1
            pts.append(p)
    if len(deg) < 3 or any(n % 2 for n in deg.values()):
        return None
    a = np.array(pts)
    return a.min(0), a.max(0)


def _coll_simplify_floor(verts, va, tris, tfl):
    """A floor of at most about COLL_DENSE_TRIS triangles with the same top
    surface: triangles under another one are dropped (never found by the
    game), the rest is collapsed as far as the heights stay within 2 cm on
    95 % of it. Returns (verts, attributes, tris, flags, 95 % error)."""
    verts = np.asarray(verts, dtype=np.float64)
    T = np.asarray(tris, dtype=np.int64)
    bvh = _coll_bvh(verts, T)
    P = verts[T]
    seen = np.zeros(len(T), dtype=bool)
    for w in ((1 / 3, 1 / 3, 1 / 3), (.8, .1, .1), (.1, .8, .1), (.1, .1, .8), (.45, .45, .1), (.45, .1, .45),
              (.1, .45, .45)):
        left = np.nonzero(~seen)[0]
        q = P[left, 0] * w[0] + P[left, 1] * w[1] + P[left, 2] * w[2]
        h = _coll_top(bvh, q[:, [0, 2]])
        seen[left] = np.isnan(h) | (h <= q[:, 1] + 2e-3)
    T, fl = T[seen], np.asarray(tfl, dtype=np.int64)[seen]
    kinds = sorted(set(fl.tolist()))
    # test points: each triangle once, and as many spread over the area
    P = verts[T]
    cen = P.mean(1)[:, [0, 2]]
    ar = np.abs(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])[:, 1]) + 1e-12
    rng = np.random.default_rng(1)
    pick = rng.choice(len(T), size=8000, p=ar / ar.sum())
    r = rng.random((8000, 2))
    r[r.sum(1) > 1] = 1 - r[r.sum(1) > 1]
    spread = (P[pick, 0] + (P[pick, 1] - P[pick, 0]) * r[:, :1] + (P[pick, 2] - P[pick, 0]) * r[:, 1:])[:, [0, 2]]
    pts = np.concatenate([cen, spread])
    h0 = _coll_top(bvh, pts)
    best = None
    me = bpy.data.meshes.new("doa_coll_tmp")
    ob = bpy.data.objects.new("doa_coll_tmp", me)
    try:
        me.from_pydata(verts.tolist(), [], T.tolist())
        for _k in kinds:
            me.materials.append(None)
        me.polygons.foreach_set("material_index", [kinds.index(f) for f in fl.tolist()])
        me.update()
        bpy.context.scene.collection.objects.link(ob)
        mod = ob.modifiers.new("d", 'DECIMATE')
        mod.use_collapse_triangulate = True
        for want in (COLL_DENSE_TRIS, COLL_DENSE_TRIS * 1.5, COLL_DENSE_TRIS * 2.25):
            mod.ratio = min(1.0, want / len(T))
            bpy.context.view_layer.update()
            ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
            m2 = ev.to_mesh()
            v2 = np.array([v.co[:] for v in m2.vertices], dtype=np.float32).astype(np.float64).reshape(-1, 3)
            t2 = [(tuple(p.vertices), kinds[min(p.material_index, len(kinds) - 1)]) for p in m2.polygons
                  if len(p.vertices) == 3]
            ev.to_mesh_clear()
            h = _coll_top(_coll_bvh(v2, [t for t, _f in t2]), pts)
            ok = ~np.isnan(h0)
            lost = float((ok & np.isnan(h)).sum()) / max(1, ok.sum())
            err = float(np.percentile(np.abs(h - h0)[ok & ~np.isnan(h)], 95)) if (ok & ~np.isnan(h)).any() else 9.9
            best = (v2, t2, err)
            if (err <= 0.02 and lost <= 0.005) or mod.ratio >= 1.0:
                break
    finally:
        bpy.data.objects.remove(ob)
        bpy.data.meshes.remove(me)
    v2, t2, err = best
    used = sorted({i for t, _f in t2 for i in t})
    new = {i: k for k, i in enumerate(used)}
    kd = mathutils.kdtree.KDTree(len(verts))
    for i, v in enumerate(verts):
        kd.insert(Vector([float(c) for c in v]), i)
    kd.balance()
    out_v = v2[used]
    out_a = [va[kd.find(Vector([float(c) for c in v]))[1]] for v in out_v]
    return out_v, out_a, [tuple(new[i] for i in t) for t, _f in t2], [f for _t, f in t2], err


# --- collision export / editing helpers ---------------------------

def _coll_angle_u16(dx, dz):
    """Outline edge angle of the direction (dx, dz): atan2(-dz, dx) in u16
    turns - every one of the 8938 shipped edges is this direction or the
    reverse (+0x8000); the reverse when the walkable side is on the left."""
    return int(round(math.atan2(-dz, dx) / (2 * math.pi) * 65536)) & 0xFFFF


def _coll_left_of(ax, az, bx, bz, px, pz):
    """True when (px, pz) is on the left of a->b (the side test used to
    work out the angle convention on the shipped stages)."""
    mx, mz = (ax + bx) / 2, (az + bz) / 2
    return (bx - ax) * (pz - mz) - (bz - az) * (px - mx) > 0


def _coll_on_floor(verts, tris, x, z):
    for t in tris:
        p = verts[list(t)]
        d = (p[1][2] - p[2][2]) * (p[0][0] - p[2][0]) + (p[2][0] - p[1][0]) * (p[0][2] - p[2][2])
        if abs(d) < 1e-12:
            continue
        l0 = ((p[1][2] - p[2][2]) * (x - p[2][0]) + (p[2][0] - p[1][0]) * (z - p[2][2])) / d
        l1 = ((p[2][2] - p[0][2]) * (x - p[2][0]) + (p[0][0] - p[2][0]) * (z - p[2][2])) / d
        if l0 >= -1e-6 and l1 >= -1e-6 and 1 - l0 - l1 >= -1e-6:
            return True
    return False


def _coll_edge_angle(a, b, floor_verts, floor_tris, centre):
    """Angle of a new wall edge a->b (game x, z): the walkable side (the
    floor 5 cm off the edge, else the floor's centre) on the right."""
    dx, dz = b[0] - a[0], b[2] - a[2]
    L = math.hypot(dx, dz) or 1.0
    mx, mz = (a[0] + b[0]) / 2, (a[2] + b[2]) / 2
    nx, nz = -dz / L * 0.05, dx / L * 0.05
    p1 = (mx + nx, mz + nz)
    floor_left = None
    if floor_verts is not None and len(floor_tris):
        s1 = _coll_on_floor(floor_verts, floor_tris, *p1)
        s2 = _coll_on_floor(floor_verts, floor_tris, mx - nx, mz - nz)
        if s1 != s2:
            floor_left = _coll_left_of(a[0], a[2], b[0], b[2], *(p1 if s1 else (mx - nx, mz - nz)))
    if floor_left is None:
        floor_left = _coll_left_of(a[0], a[2], b[0], b[2], centre[0], centre[1])
    ang = _coll_angle_u16(dx, dz)
    return (ang + 0x8000) & 0xFFFF if floor_left else ang


def _coll_mesh_data(ob):
    """(game vertices, vertex attrs, triangles, triangle flags) of an edited
    collision mesh object; faces with more corners are fanned, a new face
    takes the most common flag."""
    me = ob.data
    M = np.array(ob.matrix_basis if ob.parent is None else ob.matrix_world)
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    verts = np.stack([co[:, 0], co[:, 2], -co[:, 1]], axis=1)
    va = [0] * len(me.vertices)
    if me.attributes.get("doa_attr") is not None:
        me.attributes["doa_attr"].data.foreach_get("value", va)
    fl = [0] * len(me.polygons)
    if me.attributes.get("doa_flags") is not None and me.attributes["doa_flags"].domain == 'FACE':
        me.attributes["doa_flags"].data.foreach_get("value", fl)
    common = Counter(fl).most_common(1)[0][0] if fl else 0
    tris, tfl = [], []
    for p in me.polygons:
        vs = list(p.vertices)
        f = fl[p.index] if p.index < len(fl) else common
        for i in range(1, len(vs) - 1):
            tris.append((vs[0], vs[i], vs[i + 1]))
            tfl.append(f)
    return verts, va, tris, tfl


def _coll_outline_data(ob, orig_verts, orig_recs, floor_verts, floor_tris):
    """(game vertices, edge records) of an edited outline (walls) object.
    Edges between the same two points as a file record keep that record
    (all of them: BAB stores its ring twice); new edges get the angle of
    _coll_edge_angle and the type / flags of the nearest file edge."""
    me = ob.data
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    h = [0.0] * len(me.vertices)
    if me.attributes.get("doa_h") is not None:
        me.attributes["doa_h"].data.foreach_get("value", h)
    verts = np.stack([co[:, 0], np.array(h, dtype=np.float64), -co[:, 1]], axis=1)
    if orig_recs and len(verts) == len(orig_verts):
        pairs = {frozenset(e.vertices) for e in me.edges}
        if pairs == {frozenset((r[0], r[1])) for r in orig_recs}:
            return verts, list(orig_recs)             # same walls: the file's records as they are
    key = lambda p: (round(float(p[0]), 3), round(float(p[2]), 3))
    by_pair = {}
    for r in orig_recs or ():
        by_pair.setdefault(frozenset((key(orig_verts[r[0]]), key(orig_verts[r[1]]))), []).append(r)
    centre = (float(verts[:, 0].mean()), float(verts[:, 2].mean())) if len(verts) else (0.0, 0.0)
    if floor_verts is not None and len(floor_verts):
        centre = (float(floor_verts[:, 0].mean()), float(floor_verts[:, 2].mean()))
    recs = []
    for e in me.edges:
        a, b = e.vertices
        pk = frozenset((key(verts[a]), key(verts[b])))
        old = by_pair.get(pk)
        if old:
            for r in old:
                same_dir = key(orig_verts[r[0]]) == key(verts[a])
                recs.append((a, b, r[2], r[3], r[4]) if same_dir else (b, a, r[2], r[3], r[4]))
            continue
        typ, flags = 0x00FF, 0x7F010100
        if orig_recs:
            mx, mz = (verts[a][0] + verts[b][0]) / 2, (verts[a][2] + verts[b][2]) / 2
            near = min(orig_recs, key=lambda r: ((orig_verts[r[0]][0] + orig_verts[r[1]][0]) / 2 - mx) ** 2 +
                       ((orig_verts[r[0]][2] + orig_verts[r[1]][2]) / 2 - mz) ** 2)
            typ, flags = near[3], near[4]
        recs.append((a, b, _coll_edge_angle(verts[a], verts[b], floor_verts, floor_tris, centre), typ, flags))
    return verts, recs
