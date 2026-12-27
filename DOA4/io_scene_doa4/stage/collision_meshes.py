"""Reading floors and walls from Blender meshes."""

import bpy
import numpy as np

from .collision_grid import _coll_angle_u16, _coll_tri_count
from .collision_kinds import (
    COLL_DROP_HEIGHT, COLL_DROP_VALUE, COLL_FLOOR_CLASSES, COLL_WALL_CLASSES, COLL_WALL_HEIGHT, _FENCE_KINDS, _coll_attr, _coll_display,
    _coll_floor_classes, _coll_set_face_materials, _coll_tag, _coll_value_of, _coll_wall_class,
    _coll_world_co, _i32)


def _coll_floor_objects(name, m, path, collection, part):
    """One object per floor class that has faces (see COLL_FLOOR_CLASSES).
    Vertices carry their file index (doa_vi) and attribute word (doa_attr),
    faces their triangle (doa_rec, index + 1) and type (material)."""
    V, T, F, A = m["verts"], m["tris"], m["tflags"], m["vattr"]
    cls = _coll_floor_classes(V, T)
    # triangles with a repeated corner (TS has 7) can't be faces: kept on
    # the first object and put back in their place on export
    degen = [[i, int(T[i][0]), int(T[i][1]), int(T[i][2]), int(F[i])] for i, k in enumerate(cls) if k < 0]
    limits = {"DOA_COLL_LIMIT_TRIS": len(T), "DOA_COLL_LIMIT_VERTS": len(V)}
    obs = []
    for c, label in enumerate(COLL_FLOOR_CLASSES):
        idx = [i for i, k in enumerate(cls) if k == c]
        if not idx:
            continue
        used = sorted({int(v) for i in idx for v in T[i]})
        remap = {v: j for j, v in enumerate(used)}
        me = bpy.data.meshes.new("%s %s" % (name, label))
        me.from_pydata([(V[v][0], -V[v][2], V[v][1]) for v in used], [],
                       [tuple(remap[int(v)] for v in T[i]) for i in idx])
        me.attributes.new("doa_vi", "INT", "POINT").data.foreach_set("value", used)
        me.attributes.new("doa_attr", "INT", "POINT").data.foreach_set("value", [_i32(A[v]) for v in used])
        if len(me.polygons) == len(idx):
            me.attributes.new("doa_rec", "INT", "FACE").data.foreach_set("value", [i + 1 for i in idx])
        ob = bpy.data.objects.new(me.name, me)
        _coll_set_face_materials(ob, 'floor', [int(F[i]) for i in idx])
        _coll_display(ob)
        _coll_tag(ob, path, "mesh", part, label, limits)
        if degen and not obs:
            ob["DOA_COLL_KEEP_TRIS"] = [x for d in degen for x in d]
        collection.objects.link(ob)
        obs.append(ob)
    return obs


def _coll_ground_heights(floor, xs, zs):
    """Floor height (game y) under each (x, z): the highest floor triangle
    there, else the nearest floor vertex; 0 without a floor."""
    out = np.zeros(len(xs))
    if floor is None or not len(floor[1]):
        return out
    V, T = floor
    P = V[np.asarray(T, dtype=np.int64)]
    x0, z0 = P[:, 0, 0], P[:, 0, 2]
    e1x, e1z = P[:, 1, 0] - x0, P[:, 1, 2] - z0
    e2x, e2z = P[:, 2, 0] - x0, P[:, 2, 2] - z0
    det = e1x * e2z - e2x * e1z
    ok = np.abs(det) > 1e-12
    det = np.where(ok, det, 1.0)
    for i, (x, z) in enumerate(zip(xs, zs)):
        px, pz = x - x0, z - z0
        u = (px * e2z - e2x * pz) / det
        v = (e1x * pz - px * e1z) / det
        hit = ok & (u >= -1e-4) & (v >= -1e-4) & (u + v <= 1 + 1e-4)
        if hit.any():
            y = P[:, 0, 1] + u * (P[:, 1, 1] - P[:, 0, 1]) + v * (P[:, 2, 1] - P[:, 0, 1])
            out[i] = float(np.max(y[hit]))
        else:
            d = (V[:, 0] - x) ** 2 + (V[:, 2] - z) ** 2
            out[i] = float(V[int(np.argmin(d)), 1])
    return out


def _coll_wall_objects(name, verts, recs, path, collection, kind, part, floor=None):
    """Walls as faces: one quad per edge record standing on the floor (bottom
    = the edge, COLL_WALL_HEIGHT tall), its front facing the walkable side
    the record's angle gives; one object per wall class with faces.
    Bottom vertices carry their file index (doa_vi; tops -1) and the file's
    middle float (doa_h), faces their record (doa_rec, index + 1)."""
    g = _coll_ground_heights(floor, verts[:, 0], verts[:, 2])
    limits = {"DOA_COLL_LIMIT_EDGES": len(recs)}
    groups = {}
    for ri, r in enumerate(recs):
        c = _coll_wall_class(int(r[3]), int(r[4])) if kind == 'wall' else (3 if (int(r[3]) >> 8) == 0xFE else 0)
        groups.setdefault(c, []).append(ri)
    obs = []
    labels = COLL_WALL_CLASSES if kind == 'wall' else ("Outline edges", "", "", "Outer limits", "", "", "")
    for c in sorted(groups):
        co, vi, hh, faces, rec_of, vals = [], [], [], [], [], []
        bot = {}

        def bottom(v):
            if v not in bot:
                bot[v] = len(co)
                co.append((float(verts[v][0]), -float(verts[v][2]), float(g[v])))
                vi.append(int(v))
                hh.append(float(verts[v][1]))
            return bot[v]
        for ri in groups[c]:
            r = recs[ri]
            a, b = int(r[0]), int(r[1])
            if a == b:
                continue
            dx, dz = verts[b][0] - verts[a][0], verts[b][2] - verts[a][2]
            diff = (int(r[2]) - _coll_angle_u16(dx, dz)) & 0xFFFF
            walk_left = 0x4000 < diff < 0xC000
            wx, wz = (-dz, dx) if walk_left else (dz, -dx)      # walkable side, game x / z
            ia, ib = bottom(a), bottom(b)
            ta = len(co)
            co.append((co[ia][0], co[ia][1], co[ia][2] + COLL_WALL_HEIGHT))
            co.append((co[ib][0], co[ib][1], co[ib][2] + COLL_WALL_HEIGHT))
            vi += [-1, -1]
            hh += [hh[ia], hh[ib]]
            ex, ey = co[ib][0] - co[ia][0], co[ib][1] - co[ia][1]
            if ey * wx - ex * (-wz) >= 0:                     # (b - a) x up faces the walkable side
                faces.append((ia, ib, ta + 1, ta))
            else:
                faces.append((ia, ta, ta + 1, ib))
            rec_of.append(ri + 1)
            vals.append((int(r[3]), int(r[4])) if kind == 'wall' else int(r[3]))
        me = bpy.data.meshes.new("%s %s" % (name, labels[c]))
        me.from_pydata(co, [], faces)
        me.attributes.new("doa_vi", "INT", "POINT").data.foreach_set("value", vi)
        me.attributes.new("doa_h", "FLOAT", "POINT").data.foreach_set("value", hh)
        if len(me.polygons) == len(rec_of):
            me.attributes.new("doa_rec", "INT", "FACE").data.foreach_set("value", rec_of)
        ob = bpy.data.objects.new(me.name, me)
        _coll_set_face_materials(ob, kind, vals)
        _coll_display(ob)
        _coll_tag(ob, path, "outline", part, labels[c], limits)
        ob["DOA_COLL_WALLS"] = 1
        collection.objects.link(ob)
        obs.append(ob)
    return obs


class _CollVerts:
    """Output vertices of one part: the file's first (each keeps its index
    while some object still has it at its place), then moved ones in their
    old slot, then new ones (merged by position)."""

    def __init__(self, orig, key):
        self.orig = orig
        self.key = key
        self.out = [list(map(float, v)) for v in orig]
        self.at = {}
        for i, v in enumerate(orig):
            self.at.setdefault(key(v), i)
        self.used = set()
        self.extra = {}

    def place(self, items):
        """items: [(token, game xyz, file index or -1)] -> {token: index}"""
        res, rest = {}, []
        for tok, g, vi in items:
            k = self.key(g)
            if 0 <= vi < len(self.orig) and self.key(self.orig[vi]) == k:
                res[tok] = vi
            elif k in self.at:
                res[tok] = self.at[k]
            else:
                rest.append((tok, g, vi))
                continue
            self.used.add(res[tok])
        for tok, g, vi in rest:
            k = self.key(g)
            if k in self.extra:
                res[tok] = self.extra[k]
            elif 0 <= vi < len(self.orig) and vi not in self.used:
                self.out[vi] = list(g)
                self.used.add(vi)
                self.extra[k] = res[tok] = vi
            else:
                self.extra[k] = res[tok] = len(self.out)
                self.out.append(list(g))
        return res


def _coll_floor_data(obs, part):
    """(vertices, attributes, triangles, flags) of a floor part from its
    objects: faces fanned into triangles, the type from the material
    (doa_flags for older scenes); triangles still on their file triangle
    keep its place and corner order (unedited = byte-identical)."""
    ov = part["verts"]
    vs = _CollVerts(ov, lambda v: (float(np.float32(v[0])), float(np.float32(v[1])), float(np.float32(v[2]))))
    oattr = [int(x) & 0xFFFFFFFF for x in part["vattr"]]
    attr_of = {}
    tri_items = []
    for oi, ob in enumerate(obs):
        me = ob.data
        co, M = _coll_world_co(ob)
        nvi = _coll_attr(me, "doa_vi", -1, len(me.vertices))
        nat = _coll_attr(me, "doa_attr", 0x01000000, len(me.vertices))
        items = [((oi, i), (float(co[i, 0]), float(co[i, 2]), -float(co[i, 1])), int(nvi[i]))
                 for i in range(len(me.vertices))]
        idx = vs.place(items)
        for i in range(len(me.vertices)):
            j = idx[(oi, i)]
            if j >= len(oattr) or j not in attr_of:
                attr_of[j] = int(nat[i]) & 0xFFFFFFFF
        rec = _coll_attr(me, "doa_rec", 0, len(me.polygons)) if me.attributes.get("doa_rec") is not None and \
            me.attributes["doa_rec"].domain == 'FACE' else [0] * len(me.polygons)
        fl = _coll_attr(me, "doa_flags", 0, len(me.polygons)) if me.attributes.get("doa_flags") is not None and \
            me.attributes["doa_flags"].domain == 'FACE' else [0] * len(me.polygons)
        slot_val = [_coll_value_of(s.material, 'floor') for s in ob.material_slots]
        for p in me.polygons:
            mi = p.material_index
            f = slot_val[mi][1] if mi < len(slot_val) and slot_val[mi] is not None else int(fl[p.index])
            v = [idx[(oi, k)] for k in p.vertices]
            for k in range(1, len(v) - 1):
                tri_items.append((int(rec[p.index]) - 1 if len(v) == 3 else -1, (v[0], v[k], v[k + 1]), f))
    out_v = np.array(vs.out, dtype=np.float64).reshape(-1, 3)
    va = [attr_of.get(j, oattr[j] if j < len(oattr) else 0x01000000) for j in range(len(out_v))]
    otris = [tuple(int(i) for i in t) for t in part["tris"]]
    kept, new, taken = [], [], set()
    for ob in obs:
        kt = list(ob.get("DOA_COLL_KEEP_TRIS", []))
        for k in range(0, len(kt) - 4, 5):
            rid = int(kt[k])
            if rid < len(otris) and rid not in taken:
                kept.append((rid, otris[rid], int(kt[k + 4])))
                taken.add(rid)
    for rid, t, f in tri_items:
        if t[0] == t[1] or t[1] == t[2] or t[0] == t[2]:
            continue
        if 0 <= rid < len(otris) and rid not in taken:
            o = otris[rid]
            rots = (t, (t[1], t[2], t[0]), (t[2], t[0], t[1]))
            if o in rots:
                kept.append((rid, o, f))
                taken.add(rid)
                continue
        new.append((t, f))
    kept.sort(key=lambda x: x[0])
    tris = [t for _r, t, _f in kept] + [t for t, _f in new]
    tfl = [f for _r, _t, f in kept] + [f for _t, f in new]
    return out_v, va, tris, tfl


def _coll_wall_data(obs, orig_verts, orig_recs, kind):
    """(game vertices, records) of a wall part from its wall-face objects:
    each face is one record, its two lowest corners the edge (in loop
    order), its type the face's material, the walkable side its front.
    Faces still on their file record keep it as it was."""
    ov = orig_verts if orig_verts is not None else np.zeros((0, 3))
    vs = _CollVerts(ov, lambda v: (float(np.float32(v[0])), float(np.float32(v[2]))))
    kept, new, taken = [], [], set()
    common = None
    if orig_recs:
        common = (int(orig_recs[0][3]), int(orig_recs[0][4])) if kind == 'wall' else int(orig_recs[0][3])
    faces = []
    # A new drop edge lies under the floor, each end from the face's foot there (v4.1.5). Where it meets a wall
    # both use one point: it must keep the edge's height, or that end of the edge acts as a wall (v4.1.1)
    drop_top, spot = {}, lambda x, z: (round(x, 3), round(z, 3))

    def top_over(co, verts, k):
        """The face's height over its corner k. On sloped ground the two ends differ (v4.1.3: both got the higher
        one, and an end over 1.2 m acts as a wall)."""
        over = [float(co[j, 2]) for j in verts if np.hypot(co[j, 0] - co[k, 0], co[j, 1] - co[k, 1]) < 0.01]
        return max(over) if max(over) - min(float(co[j, 2]) for j in verts) > 0.3 else max(float(co[j, 2]) for j in verts)
    for ob in obs if kind == 'wall' else ():
        me = ob.data
        co, _M = _coll_world_co(ob)
        nvi = _coll_attr(me, "doa_vi", -1, len(me.vertices))
        slot_val = [_coll_value_of(s.material, kind) for s in ob.material_slots]
        for p in me.polygons:
            val = slot_val[p.material_index] if p.material_index < len(slot_val) else None
            if val is None or tuple(val[1]) != COLL_DROP_VALUE or any(int(nvi[k]) >= 0 for k in p.vertices):
                continue
            for k in p.vertices:
                foot = min(float(co[j, 2]) for j in p.vertices if np.hypot(co[j, 0] - co[k, 0], co[j, 1] - co[k, 1]) < 0.01)
                q = spot(float(co[k, 0]), -float(co[k, 1]))
                drop_top[q] = min(drop_top.get(q, 1e9), foot + COLL_DROP_HEIGHT)
    for oi, ob in enumerate(obs):
        me = ob.data
        co, M = _coll_world_co(ob)
        nvi = _coll_attr(me, "doa_vi", -1, len(me.vertices))
        hh = _coll_attr(me, "doa_h", float('nan'), len(me.vertices))
        rec = _coll_attr(me, "doa_rec", 0, len(me.polygons)) if me.attributes.get("doa_rec") is not None and \
            me.attributes["doa_rec"].domain == 'FACE' else [0] * len(me.polygons)
        slot_val = [_coll_value_of(s.material, kind) for s in ob.material_slots]
        bottoms, tops = set(), {}
        for p in me.polygons:
            v = list(p.vertices)
            if len(v) < 2:
                continue
            base = [i for i in range(len(v)) if int(nvi[v[i]]) >= 0]
            if len(base) != 2:                         # else the two lowest corners
                base = sorted(range(len(v)), key=lambda i: (co[v[i], 2], i))[:2]
            i0, i1 = sorted(base)
            if (i1 - i0) % len(v) != 1 and len(v) > 2:
                i0, i1 = i1, i0
            mi = p.material_index
            val = slot_val[mi][1] if mi < len(slot_val) and slot_val[mi] is not None else common
            n = M[:3, :3] @ np.array(p.normal)
            faces.append((oi, v[i0], v[i1], val, int(rec[p.index]) - 1, (n[0], -n[1])))
            bottoms.update((v[i0], v[i1]))
            for k in (v[i0], v[i1]) if isinstance(val, tuple) and (int(val[0]) >> 8) in _FENCE_KINDS else ():
                top = top_over(co, v, k)
                if top - float(co[k, 2]) > 0.3:
                    tops[k] = max(tops.get(k, top), top)

        def h_of(i, x, z):
            if i in tops and int(nvi[i]) < 0:          # A new fence-kind wall's top
                return float(np.float32(tops[i]))
            if int(nvi[i]) < 0 and spot(x, z) in drop_top:
                return float(np.float32(drop_top[spot(x, z)]))
            h = hh[i]
            if h == h:
                return float(np.float32(h))
            vi = int(nvi[i])
            if 0 <= vi < len(ov):
                return float(ov[vi][1])
            if len(ov):
                return float(ov[int(np.argmin((ov[:, 0] - x) ** 2 + (ov[:, 2] - z) ** 2)), 1])
            return 0.0
        items = []
        for i in sorted(bottoms):
            x, z = float(co[i, 0]), -float(co[i, 1])
            items.append(((oi, i), (x, h_of(i, x, z), z), int(nvi[i])))
        idx = vs.place(items)
        faces = [(f if f[0] != oi else (oi, idx[(oi, f[1])], idx[(oi, f[2])]) + f[3:]) for f in faces]
    for oi, ia, ib, val, rid, w in faces:
        if ia == ib:
            continue
        if val is None:
            val = (0x00FF, 0x7F010100) if kind == 'wall' else 0x00FF
        tf = tuple(val) if kind == 'wall' else (val,)
        if orig_recs and 0 <= rid < len(orig_recs) and rid not in taken:
            r = orig_recs[rid]
            if {int(r[0]), int(r[1])} == {ia, ib} and tuple(int(x) for x in r[3:3 + len(tf)]) == tf:
                kept.append((rid, tuple(r)))
                taken.add(rid)
                continue
        a, b = vs.out[ia], vs.out[ib]
        dx, dz = b[0] - a[0], b[2] - a[2]
        ang = _coll_angle_u16(dx, dz)
        if w[0] * (-dz) + w[1] * dx > 0:              # front on the left of a -> b
            ang = (ang + 0x8000) & 0xFFFF
        new.append((ia, ib, ang) + tf)
    kept.sort(key=lambda x: x[0])
    recs = [r for _i, r in kept] + new
    out = vs.out
    if len(out) > len(ov):
        used = {int(i) for r in recs for i in r[:2]}
        free = [i for i in range(len(ov)) if i not in used]
        remap = {}
        for j in range(len(ov), len(out)):
            if free:
                remap[j] = free.pop(0)
                out[remap[j]] = out[j]
        if remap:
            recs = [(remap.get(r[0], r[0]), remap.get(r[1], r[1])) + tuple(r[2:]) for r in recs]
            keep_n = len(ov) + sum(1 for j in range(len(ov), len(out)) if j not in remap)
            order = list(range(len(ov))) + [j for j in range(len(ov), len(out)) if j not in remap]
            pos = {j: k for k, j in enumerate(order)}
            out = [out[j] for j in order]
            recs = [(pos[r[0]], pos[r[1]]) + tuple(r[2:]) for r in recs]
    return np.array(out, dtype=np.float64).reshape(-1, 3), recs


def _coll_part_limits(ob):
    """(used, limit, what) for the file part of a collision object, summed
    over all its objects."""
    if ob is None or not ob.get("DOA_COLL_KIND"):
        return []
    same = [o for o in bpy.data.objects if o.get("DOA_COLL_FILE") == ob.get("DOA_COLL_FILE")
            and o.get("DOA_COLL_SECTION") == ob.get("DOA_COLL_SECTION")
            and o.get("DOA_COLL_PART") == ob.get("DOA_COLL_PART") and o.type == 'MESH']
    out = []
    if ob.get("DOA_COLL_KIND") == "mesh" and "DOA_COLL_LIMIT_TRIS" in ob:
        out.append((sum(_coll_tri_count(o.data) for o in same), int(ob["DOA_COLL_LIMIT_TRIS"]), "triangles"))
    if ob.get("DOA_COLL_KIND") == "outline" and "DOA_COLL_LIMIT_EDGES" in ob and int(ob.get("DOA_COLL_PART", 3)) != -1:
        out.append((sum(len(o.data.polygons) for o in same), int(ob["DOA_COLL_LIMIT_EDGES"]), "wall faces"))
    return out
