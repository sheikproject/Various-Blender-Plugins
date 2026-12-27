"""Make Collision and the collision checks."""

from collections import Counter
from pathlib import Path
import os
import struct

import bpy
import numpy as np
from mathutils import Vector

from ..formats.stage_dat import _dat_sections, _parse_stage_collision_mesh
from .collision_grid import _coll_tri_count
from .collision_kinds import (
    COLL_WALL_HEIGHT, _COLL_TYPE, _coll_add_slot, _coll_display, _coll_material, _coll_obj_kind,
    _coll_objects, _coll_set_face_materials, _coll_stage_value, _coll_type_value, _coll_value_of,
    _coll_wall_class, _coll_world_co)
from .xex_patches import COLL_COUNT_SITES, XEX_STAGE_START_SLOTS


def _coll_sections(context):
    """{section: {part: [objects]}} of the stage being edited."""
    out = {}
    for o in _coll_objects(context):
        out.setdefault(int(o["DOA_COLL_SECTION"]), {}).setdefault(int(o.get("DOA_COLL_PART", 0)), []).append(o)
    return out


def _coll_pick_section(secs, center, part):
    """The section whose floor lies under / nearest the point (game x, z)
    and has the part."""
    best = None
    for si, parts in secs.items():
        # A new floor also goes where every floor was deleted
        # Walls also go where every wall object was deleted (the
        # file's section still has its wall part)
        if part not in parts and not (part in (0, 3) and (0 in parts or 3 in parts)):
            continue
        floors = parts.get(0) or parts.get(part) or parts.get(3)
        pts = np.vstack([_coll_world_co(o)[0] for o in floors if len(o.data.vertices)] or [np.zeros((1, 3))])
        lo, hi = pts[:, :2].min(0), pts[:, :2].max(0)
        out = max(0.0, lo[0] - center[0], center[0] - hi[0], lo[1] - center[1], center[1] - hi[1])
        area = float(np.prod(hi - lo))
        if best is None or (out, area) < best[0]:
            best = ((out, area), si)
    return best[1] if best else None


def _coll_raisable(ob, part):
    """True when the game's count for this collision part can go past the
    file's: the plugin knows the instruction that holds it (v3.40.0,
    COLL_COUNT_SITES) or writes the stage's start itself (AQU, POL...)."""
    if ob is None:
        return False
    name = os.path.basename(str(ob.get("DOA_COLL_FILE", "")))
    if name in XEX_STAGE_START_SLOTS:
        return True
    si = ob.get("DOA_COLL_SECTION")
    return si is not None and bool(COLL_COUNT_SITES.get(name, {}).get((int(si), int(part))))


def _coll_section_usage(parts):
    """[(what, used, limit, raisable)] of one section."""
    out = []
    fl = parts.get(0, [])
    if fl and "DOA_COLL_LIMIT_TRIS" in fl[0]:
        out.append(("Floor triangles", sum(_coll_tri_count(o.data) for o in fl), int(fl[0]["DOA_COLL_LIMIT_TRIS"]),
                    _coll_raisable(fl[0], 0)))
    if fl and "DOA_COLL_LIMIT_VERTS" in fl[0]:
        pts = [np.round(_coll_world_co(o)[0], 4) for o in fl if len(o.data.vertices)]
        nv = len(np.unique(np.vstack(pts), axis=0)) if pts else 0
        out.append(("Floor vertices", nv, int(fl[0]["DOA_COLL_LIMIT_VERTS"]), _coll_raisable(fl[0], 0)))
    wl = parts.get(3, [])
    if wl and "DOA_COLL_LIMIT_EDGES" in wl[0]:
        out.append(("Walls", sum(len(o.data.polygons) for o in wl), int(wl[0]["DOA_COLL_LIMIT_EDGES"]),
                    _coll_raisable(wl[0], 3)))
    return out


def _coll_own_section(secs):
    """(stage file, section index) of the plugin's own collision section on a
    stage the game gives none (AQU, POL, DAN, TCR, KYR - v3.40.0): the one
    already made, else the first index past the file's header."""
    files = {str(o.get("DOA_COLL_FILE", "")) for d in secs.values() for l in d.values() for o in l}
    dat = next((f for f in sorted(files) if os.path.basename(f) in XEX_STAGE_START_SLOTS), None)
    if dat is None:
        return None
    for si, d in sorted(secs.items()):
        if 0 in d or 3 in d:
            return dat, si
    src = dat + ".orig" if os.path.isfile(dat + ".orig") else dat
    try:
        head = struct.unpack('>L', Path(src).read_bytes()[:4])[0]
    except (OSError, struct.error):
        return None
    return dat, head // 4


def _coll_tag_new(ob, dat, si, part, cls, secs):
    """Tag a collision object of the plugin's own section and put it with
    that section's other objects (a new collection the first time)."""
    ob["DOA_COLL_FILE"] = dat
    ob["DOA_COLL_KIND"] = "mesh" if part in (0, 5) else "outline"
    ob["DOA_COLL_PART"] = part
    ob["DOA_COLL_SECTION"] = si
    ob["DOA_COLL_V2"] = 1
    if part in (3, 7):
        ob["DOA_COLL_WALLS"] = 1
    ob["DOA_COLL_CLASS"] = cls
    _coll_display(ob)
    others = [o for d in secs.get(si, {}).values() for o in d]
    if others:
        for c in others[0].users_collection:
            c.objects.link(ob)
        return
    any_ob = next((o for d in secs.values() for l in d.values() for o in l), None)
    parent = None
    if any_ob is not None and any_ob.users_collection:
        sec_col = any_ob.users_collection[0]
        parent = next((c for c in bpy.data.collections if sec_col.name in c.children), None)
    sc = bpy.data.collections.new("%s_collision section %02d" % (os.path.splitext(os.path.basename(dat))[0], si))
    sc["DOA_COLL_SECTION_COLLECTION"] = 1
    (parent or bpy.context.scene.collection).children.link(sc)
    sc.objects.link(ob)


def _coll_free_open_edges(walls, need, keep):
    """Delete up to `need` open-edge wall faces (kind < 0x0F: the game's
    movement ignores them) from the section's wall objects other than
    `keep`; returns how many went."""
    import bmesh
    gone = 0
    for o in walls:
        if gone >= need or o in keep:
            continue
        vals = [_coll_value_of(s.material, 'wall') for s in o.material_slots]
        bm = bmesh.new()
        bm.from_mesh(o.data)
        dead = []
        for f in bm.faces:
            v = vals[f.material_index] if f.material_index < len(vals) else None
            if v is not None and _coll_wall_class(*v[1]) == 6 and gone + len(dead) < need:
                dead.append(f)
        if dead:
            bmesh.ops.delete(bm, geom=dead, context='FACES')
            bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
            bm.to_mesh(o.data)
            gone += len(dead)
        bm.free()
    return gone


def _coll_source_faces(ob, depsgraph):
    """World-space triangles of a mesh with its modifiers: (verts Nx3,
    [(i, j, k)], face normals)."""
    import bmesh
    ev = ob.evaluated_get(depsgraph)
    me = ev.to_mesh()
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.transform(ob.matrix_world)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.verts.index_update()
    V = np.array([v.co[:] for v in bm.verts]).reshape(-1, 3)
    T = [tuple(v.index for v in f.verts) for f in bm.faces]
    N = np.array([f.normal[:] for f in bm.faces]).reshape(-1, 3)
    bm.free()
    ev.to_mesh_clear()
    return V, T, N


def _coll_file_floor(path, si):
    """(triangle centres in Blender space, flags) of the floor in the
    section's file."""
    path = path + ".orig" if os.path.isfile(path + ".orig") else path
    try:
        raw = Path(path).read_bytes()
        o, e = {i: (a, b) for i, a, b in _dat_sections(raw)}[int(si)]
        col = _parse_stage_collision_mesh(raw, o, e)
        v = np.asarray(col['verts'], dtype=np.float64)
        c = v[np.array([[int(i) for i in t[:3]] for t in col['tris']])].mean(1)
        return np.stack([c[:, 0], -c[:, 2], c[:, 1]], 1), [int(f) for f in col['tflags']]
    except Exception:
        return np.zeros((0, 3)), []


def _coll_floor_from(name, V, T, N, typ, ref_obs, ref_file=None):
    """A floor collision mesh from triangles: the upward ones (ceiling: the
    downward ones), each with the flag of the nearest existing floor face
    (the file's where the scene has none left: ref_file = path, section)."""
    keep = [i for i in range(len(T)) if (N[i][2] < -0.1 if typ in ('CEILING', 'CEILING2') else N[i][2] > 0.1)]
    if not keep and typ in ('FLOOR', 'STAIRS', 'SLIPPERY'):
        # A mesh whose faces all look down: turned over
        keep = [i for i in range(len(T)) if N[i][2] < -0.1]
        T = [t[::-1] for t in T]
    if not keep:
        return None
    used = sorted({v for i in keep for v in T[i]})
    remap = {v: j for j, v in enumerate(used)}
    co = np.array([V[v] for v in used], dtype=np.float64).reshape(-1, 3)
    if typ == 'STAIRS' and len(co) >= 3:
        # the game's stairs are ramps (RAY's ring, NY): the treads go onto
        # the plane that fits them best, risers are dropped (not upward)
        A = np.c_[co[:, 0], co[:, 1], np.ones(len(co))]
        k, *_r = np.linalg.lstsq(A, co[:, 2], rcond=None)
        co[:, 2] = A @ k
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(c) for c in co], [], [tuple(remap[v] for v in T[i]) for i in keep])
    cs, vals = [], []
    for o in ref_obs:
        co, _M = _coll_world_co(o)
        sv = [_coll_value_of(s.material, 'floor') for s in o.material_slots]
        for p in o.data.polygons:
            v = sv[p.material_index] if p.material_index < len(sv) else None
            if v is not None:
                cs.append(co[list(p.vertices)].mean(0))
                vals.append(v[1])
    flags = []
    if not cs and ref_file is not None:
        cs, vals = _coll_file_floor(*ref_file)
    C = np.array(cs).reshape(-1, 3)
    for i in keep:
        c = V[list(T[i])].mean(0)
        # the second mesh: area 0A (what the fight code asks it for) unless the
        # stage's own second mesh gives the nearest face's value
        flags.append(vals[int(np.argmin(((C - c) ** 2).sum(1)))] if len(C) else (0x0A00 if typ == 'CEILING2' else 0))
    ob = bpy.data.objects.new(name, me)
    _coll_set_face_materials(ob, 'floor', flags)
    return ob


def _coll_walls_from(name, V, T, N, value):
    """Wall faces from a mesh: every standing face gives one wall along its
    lowest edge, its front where the face points; a flat mesh gives walls
    along its open border, fronts towards the mesh."""
    H = COLL_WALL_HEIGHT
    edges = []
    # A standing face hanging over a surface of the same mesh (more
    # than 15 cm: NY's floating stair planks, things over the ring floor) is
    # no wall - it made an invisible fence on the floor under it
    from mathutils.bvhtree import BVHTree
    bvh = BVHTree.FromPolygons([tuple(map(float, v)) for v in V], [tuple(map(int, t)) for t in T])
    ground = float(np.min(np.asarray(V)[:, 2])) if len(V) else 0.0      # nothing below: the mesh's lowest level
    for i, t in enumerate(T):
        if abs(N[i][2]) >= 0.5:
            continue
        p = [V[k] for k in t]
        best = min(((p[a][2] + p[b][2], a, b) for a, b in ((0, 1), (1, 2), (2, 0))), key=lambda x: x[0])
        a, b = p[best[1]], p[best[2]]
        # only a bottom edge (both ends at the face's lowest height): the
        # upper triangle of a split quad has none
        if max(a[2], b[2]) > min(q[2] for q in p) + 0.01 or np.hypot(b[0] - a[0], b[1] - a[1]) < 1e-3:
            continue
        nh = np.hypot(N[i][0], N[i][1]) or 1.0
        # A sliver (a thin plank's side, under 5 cm) is no wall - NY's
        # spiral stairs (floating planks) became a star of fences
        if max(q[2] for q in p) - min(q[2] for q in p) < 0.05:
            continue
        hung = False
        for f in (0.25, 0.5, 0.75):
            m = a + (b - a) * f
            o = Vector((float(m[0] + 0.05 * N[i][0] / nh), float(m[1] + 0.05 * N[i][1] / nh), float(m[2] - 0.02)))
            hit = bvh.ray_cast(o, Vector((0.0, 0.0, -1.0)))
            if (hit[3] <= 0.15) if hit[0] is not None else (m[2] <= ground + 0.15):
                break
        else:
            hung = True
        if hung:
            continue
        edges.append((a, b, N[i][:2]))
    if not edges:
        use = Counter()
        for i, t in enumerate(T):
            if N[i][2] > 0.1:
                for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                    use[frozenset((a, b))] += 1
        for i, t in enumerate(T):
            if N[i][2] <= 0.1:
                continue
            c = V[list(t)].mean(0)
            for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                if use[frozenset((a, b))] == 1:
                    edges.append((V[a], V[b], (c - (V[a] + V[b]) / 2)[:2]))
    co, faces, seen = [], [], set()
    for a, b, w in edges:
        e = b - a
        if e[1] * w[0] - e[0] * w[1] < 0:              # (b - a) x up must face w
            a, b = b, a
        k = (tuple(np.round(a, 3)), tuple(np.round(b, 3)))
        if k in seen:
            continue
        seen.add(k)
        n = len(co)
        co += [tuple(a), tuple(b), (b[0], b[1], b[2] + H), (a[0], a[1], a[2] + H)]
        faces.append((n, n + 1, n + 2, n + 3))
    if not faces:
        return None
    me = bpy.data.meshes.new(name)
    me.from_pydata(co, [], faces)
    me.attributes.new("doa_h", "FLOAT", "POINT").data.foreach_set(
        "value", [co[4 * (i // 4) + (i % 4 if i % 4 < 2 else 3 - i % 4)][2] for i in range(len(co))])
    ob = bpy.data.objects.new(name, me)
    _coll_set_face_materials(ob, 'wall', [value] * len(faces))
    return ob


def _coll_landing_floor(wall, floors, width=2.0):
    """v3.90.16: (V, T, N) of floor strips `width` m wide behind the wall faces
    of `wall` (the side away from their front) where no floor lies 1 m behind;
    MK / BRI / TC fences all have floor on both sides - with none, knocked
    fighters went over into nothing. None when every face has floor behind."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    pts, tris = [], []
    for f in floors:
        if f is None or f.type != 'MESH' or not len(f.data.vertices):
            continue
        co, _M = _coll_world_co(f)
        f.data.calc_loop_triangles()
        n0 = len(pts)
        pts += [Vector(c) for c in co]
        tris += [tuple(n0 + i for i in t.vertices) for t in f.data.loop_triangles]
    bvh = BVHTree.FromPolygons(pts, tris) if tris else None
    co, _M = _coll_world_co(wall)
    V, T = [], []
    for p in wall.data.polygons:
        v = list(p.vertices)
        if len(v) < 3:
            continue
        a, b = sorted(v, key=lambda i: co[i, 2])[:2]
        A, B = Vector(co[a]), Vector(co[b])
        n = Vector((p.normal.x, p.normal.y, 0.0))
        if n.length < 1e-6:
            continue
        back = -n.normalized()
        mid = (A + B) / 2 + back
        if bvh is not None and bvh.ray_cast(mid + Vector((0, 0, 50.0)), Vector((0, 0, -1.0)), 100.0)[0] is not None:
            continue
        k = len(V)
        V += [A[:], B[:], (B + back * width)[:], (A + back * width)[:]]
        V[k + 2] = (V[k + 2][0], V[k + 2][1], B.z)
        V[k + 3] = (V[k + 3][0], V[k + 3][1], A.z)
        T += [(k, k + 1, k + 2), (k, k + 2, k + 3)]
    if not T:
        return None
    V = np.array(V, dtype=np.float64)
    N = []
    for t in T:
        nn = np.cross(V[t[1]] - V[t[0]], V[t[2]] - V[t[0]])
        N.append(nn / (np.linalg.norm(nn) + 1e-12))
    T = [t if N[i][2] >= 0 else t[::-1] for i, t in enumerate(T)]
    N = [nn if nn[2] >= 0 else -nn for nn in N]
    return V, T, np.array(N)


def _coll_orient_walls(ob, floors):
    """Turn each wall face's front (the game's walkable side) to the
    floor: the side with floor under it, else the side towards the floor's
    middle. A mesh with its normals out (a ring round a platform) made walls
    whose walkable side was outside - fighters walked out through them.
    Returns how many faces turned."""
    import bmesh
    from mathutils.bvhtree import BVHTree
    pts, tris = [], []
    for f in floors:
        if f is None or f.type != 'MESH' or not len(f.data.vertices):
            continue
        co, _M = _coll_world_co(f)
        f.data.calc_loop_triangles()
        n0 = len(pts)
        pts += [tuple(map(float, v)) for v in co]
        tris += [tuple(n0 + i for i in t.vertices) for t in f.data.loop_triangles]
    if not tris:
        return 0
    bvh = BVHTree.FromPolygons(pts, tris)
    mid = np.asarray(pts).mean(0)
    M = ob.matrix_world
    R = M.to_3x3()
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    flip = []
    for f in bm.faces:
        n = R @ f.normal
        h = Vector((n.x, n.y, 0.0))
        if h.length < 1e-6:
            continue
        h.normalize()
        ws = [M @ v.co for v in f.verts]
        zlo = min(w.z for w in ws)
        bot = [w for w in ws if w.z <= zlo + 0.01] or ws
        c = sum(bot, Vector()) / len(bot)

        def floor_at(sign):
            o = Vector((c.x + sign * 0.3 * h.x, c.y + sign * 0.3 * h.y, c.z + 1.0))
            return bvh.ray_cast(o, Vector((0.0, 0.0, -1.0)), 3.0)[0] is not None
        front, back = floor_at(1), floor_at(-1)
        if front == back:
            if front:
                continue                  # floor both sides: as modelled
            back = (mid[0] - c.x) * h.x + (mid[1] - c.y) * h.y < 0
            front = not back
        if back and not front:
            flip.append(f)
    if flip:
        bmesh.ops.reverse_faces(bm, faces=flip)
        bm.to_mesh(ob.data)
        ob.data.update()
    bm.free()
    return len(flip)


def _coll_adopt(ob, like, cls):
    """Tag a new collision object like an existing one of the same part and
    put it in that one's collection."""
    for k in ("DOA_COLL_FILE", "DOA_COLL_KIND", "DOA_COLL_PART", "DOA_COLL_SECTION", "DOA_COLL_V2",
              "DOA_COLL_WALLS", "DOA_COLL_LIMIT_TRIS", "DOA_COLL_LIMIT_VERTS", "DOA_COLL_LIMIT_EDGES"):
        if k in like:
            ob[k] = like[k]
    ob["DOA_COLL_CLASS"] = cls
    _coll_display(ob)
    for c in like.users_collection:
        c.objects.link(ob)


class DOA_OT_coll_make(bpy.types.Operator):
    """Turn the selected meshes into collision of the chosen type (the
    originals stay as they are). Selected collision objects / faces (Edit
    Mode) are changed to the type"""
    bl_idname = "doa.coll_make"
    bl_label = "Make Collision"
    bl_description = ("Turn copies of the selected meshes into collision of this type. In Edit Mode on a "
                      "collision mesh, give the selected faces this type")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        import bmesh
        s = context.scene.doa_settings
        fam, value = _coll_type_value(s)
        label = _COLL_TYPE[s.coll_type][1]
        secs = _coll_sections(context)
        if not secs:
            self.report({'ERROR'}, "Import the stage (with its sXX_dat.bin) first")
            return {'CANCELLED'}
        if fam == 'wall':
            value = _coll_stage_value(secs, s.coll_type, value)
        ob = context.active_object
        if ob is not None and ob.mode == 'EDIT':
            kind = _coll_obj_kind(ob)
            if kind is None:
                self.report({'ERROR'}, "In Edit Mode this works on a collision object's faces; "
                                       "for any other mesh use Object Mode")
                return {'CANCELLED'}
            if fam != kind:
                self.report({'ERROR'}, "%s is a %s; select whole objects in Object Mode to turn them into %s"
                            % (ob.name, "wall" if kind != 'floor' else "floor", label))
                return {'CANCELLED'}
            if fam == 'floor' and value is None:
                self.report({'INFO'}, "Floors, stairs and ceilings are the same in game - the face's shape "
                                      "decides; nothing to change")
                return {'CANCELLED'}
            slot = _coll_add_slot(ob, _coll_material(fam, value))
            bm = bmesh.from_edit_mesh(ob.data)
            n = 0
            for f in bm.faces:
                if f.select:
                    f.material_index = slot
                    n += 1
            bmesh.update_edit_mesh(ob.data)
            self.report({'INFO'}, "%d wall faces are now %s" % (n, label))
            return {'FINISHED'}
        srcs = [o for o in context.selected_objects if o.type == 'MESH' and o.get("DOA_COLL_KIND") != 'grid']
        if not srcs:
            self.report({'ERROR'}, "Select the meshes to make collision from")
            return {'CANCELLED'}
        dg = context.evaluated_depsgraph_get()
        part = 0 if fam == 'floor' else 3
        if s.coll_type == 'CEILING2':
            part = 5                      # The second mesh (MK's ceiling)
        made, changed, removed, notes = [], 0, [], []
        turned = 0

        def landing(wall, si, sfile):
            # Fences get floor behind them (MK, BRI, TC all have it)
            if s.coll_type != 'FENCE':
                return
            land = _coll_landing_floor(wall, secs[si].get(0, []))
            if land is None:
                return
            lf = _coll_floor_from(wall.name + " landing", *land, 'FLOOR', secs[si].get(0, []), (sfile, si))
            if lf is None:
                return
            fl_like = secs[si][0][0] if secs[si].get(0) else None
            if fl_like is not None:
                _coll_adopt(lf, fl_like, "Floor")
            else:
                _coll_tag_new(lf, sfile, si, 0, "Floor", secs)
            secs[si].setdefault(0, []).append(lf)
            made.append((si, lf))
            notes.append("%s: landing floor made behind it" % wall.name)

        for src in srcs:
            kind = _coll_obj_kind(src)
            if kind == 'edge18':
                notes.append("%s: this stage's outline takes vertex moves only" % src.name)
                continue
            if kind == fam and (fam == 'wall' or value is not None):
                slot = _coll_add_slot(src, _coll_material(fam, value))
                for p in src.data.polygons:
                    p.material_index = slot
                if part == 3:
                    turned += _coll_orient_walls(src, secs.get(int(src.get("DOA_COLL_SECTION", -1)), {}).get(0, []))
                    ssi = int(src.get("DOA_COLL_SECTION", -1))
                    if ssi in secs:
                        landing(src, ssi, str(src.get("DOA_COLL_FILE", "")))
                changed += 1
                continue
            if kind == fam:
                changed += 1
                continue
            V, T, N = _coll_source_faces(src, dg)
            c = V.mean(0) if len(V) else np.zeros(3)
            own = _coll_own_section(secs)
            if own is not None:
                si = own[1]               # AQU, POL...: the plugin's own section
            else:
                si = int(src["DOA_COLL_SECTION"]) if kind is not None else _coll_pick_section(secs, (c[0], -c[1]),
                                                                                              part)
            # No 'section has no wall objects' refusal (NY with its
            # walls deleted refused every new wall); the export says when
            # the file's section has no place for them
            if own is None and si is None:
                notes.append("%s: no collision section here" % src.name)
                continue
            like = secs[si][part][0] if secs.get(si, {}).get(part) else None
            sib = next((o for l_ in secs.get(si, {}).values() for o in l_), None)
            sfile = own[0] if own is not None else str(sib.get("DOA_COLL_FILE", ""))
            name = "%s %s" % (src.name if kind is None else src.name.split(" section")[0], label)
            new = (_coll_floor_from(name, V, T, N, s.coll_type, secs.get(si, {}).get(part, []),
                                     (sfile, si) if part == 0 else None) if fam == 'floor'
                   else _coll_walls_from(name, V, T, N, value))
            if new is not None and fam == 'floor' and value is not None:
                _coll_set_face_materials(new, 'floor', [value] * len(new.data.polygons))
            if new is None:
                notes.append("%s: no %s faces" % (src.name, "downward" if s.coll_type in ('CEILING', 'CEILING2') else
                                                   "upward" if fam == 'floor' else "standing or border"))
                continue
            if like is not None:
                _coll_adopt(new, like, label)
            else:
                _coll_tag_new(new, sfile, si, part, label, secs)
            secs.setdefault(si, {}).setdefault(part, []).append(new)
            made.append((si, new))
            if part == 3:
                turned += _coll_orient_walls(new, secs[si].get(0, []))
                landing(new, si, sfile)
            if kind is not None:                 # a collision object changed family
                for p_, l_ in secs[si].items():
                    if src in l_:
                        l_.remove(src)
                removed.append(src.name)
                bpy.data.objects.remove(src)
        freed = 0
        for si in sorted({si for si, _o in made}):
            for what, used, limit, raisable in _coll_section_usage(secs[si]):
                if used <= limit or raisable:
                    continue            # raisable: the export raises the game's count in the xex
                if what == "Walls":
                    freed += _coll_free_open_edges(secs[si][3], used - limit, [o for _s, o in made])
                    used = sum(len(o.data.polygons) for o in secs[si][3])
                if used > limit:
                    notes.append("section %d: %d %s, the game reads at most %d - delete %d" % (
                        si, used, what.lower(), limit, used - limit))
        for o in context.selected_objects:
            o.select_set(False)
        for _si, o in made:
            o.select_set(True)
            context.view_layer.objects.active = o
        msg = "%d collision objects made, %d changed to %s" % (len(made), changed, label)
        if freed:
            msg += "; %d open edges (no wall) removed to make room" % freed
        if turned:
            msg += "; %d wall faces turned to face the floor (the walkable side)" % turned
        if notes:
            msg += " | " + "; ".join(notes)
        self.report({'WARNING'} if notes else {'INFO'}, msg)
        return {'FINISHED'} if made or changed else {'CANCELLED'}


class DOA_OT_coll_toggle(bpy.types.Operator):
    """Show or hide the stage's collision"""
    bl_idname = "doa.coll_toggle"
    bl_label = "Show / Hide Collision"
    bl_description = "Show or hide the stage's collision meshes"

    def execute(self, context):
        objs = [o for o in _coll_objects(context) if o.name in context.view_layer.objects]
        hide = any(not o.hide_get() for o in objs)
        for o in objs:
            o.hide_set(hide)
        return {'FINISHED'}
