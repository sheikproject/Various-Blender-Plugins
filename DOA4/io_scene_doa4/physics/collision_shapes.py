"""The shapes hair and cloth bump into."""

import math
import struct

import bpy
import numpy as np

from ..exporting.scene import _find_doa_model_collection, _iter_collection_tree, _mesh_tier
from ..formats.bones import BONES_NAMES
from ..formats.cat_physics import parse_cat_pendulums
from .chain_presets import NEWCHAIN_HIPS_SHAPES, NEWCHAIN_SHORT_PANEL


# ---------------------------------------------------------------------------
# Physics collision shapes (.cat). Swing chains (type 1, record
# +0x48) and cloth sheets (type 2, record +0x4C) push their points out of a
# list of shapes in fighter-bone space (82339498; DOA4 Decomp chr_phys.c):
# 0x1C-byte entries {u8 bone, u8 type, 2 bytes, 6 floats}, type 0xFF ends.
# Bones 0-31 are the fighter bones (BONES_NAMES), 0x82-0x89 virtual bones the
# game turns off the limbs (82335A18). A list is often shared by records.
# ---------------------------------------------------------------------------
COLL_SHAPE_NAMES = {0: "box", 1: "rounded box", 2: "capsule", 3: "sphere", 4: "ellipsoid",
                    5: "keep-inside box", 6: "inside capsule", 7: "cone"}


# virtual bone -> (source fighter bone, rx, ry, rz) in 0x10000 = 360 degrees
COLL_VIRTUAL_BONES = {0x84: (8, 0, -0x4000, 0), 0x85: (4, 0, 0x4000, 0), 0x82: (6, -0x4000, 0, -0x4000),
                      0x83: (7, -0x4000, 0x8000, 0x4000), 0x88: (14, 0, 0x4000, 0), 0x89: (10, 0, -0x4000, 0),
                      0x86: (12, -0x4000, 0, 0x4000), 0x87: (13, -0x4000, 0x8000, -0x4000)}


def parse_cat_collision_lists(data):
    """{list offset (from the swing base): {'owners': [(kind, record, field)],
    'shapes': [{'bone', 'type', 'pad', 'params'}]}} of a .cat's bytes."""
    out = {}
    if len(data) < 0x20 or data[:4] != b"CAT\0":
        return out
    base = struct.unpack_from('>L', data, 8)[0]
    if not base:
        return out
    o = base
    while o + 8 <= len(data) and data[o] != 0xFF:
        kind = struct.unpack_from('>b', data, o)[0]
        off = struct.unpack_from('>L', data, o + 4)[0]
        o += 8
        field = {1: 0x48, 2: 0x4C}.get(kind)
        if field is None or off == 0xFFFFFFFF or base + off + field + 4 > len(data):
            continue
        rec = base + off
        lo = struct.unpack_from('>L', data, rec + field)[0]
        if not lo or base + lo >= len(data):
            continue
        ent = out.get(lo)
        if ent is None:
            shapes, q = [], base + lo
            while q + 0x1C <= len(data) and data[q + 1] != 0xFF and len(shapes) < 64:
                shapes.append({'bone': data[q], 'type': data[q + 1], 'pad': bytes(data[q + 2:q + 4]),
                               'params': struct.unpack_from('>6f', data, q + 4)})
                q += 0x1C
            ent = out[lo] = {'owners': [], 'shapes': shapes}
        ent['owners'].append((kind, rec, field))
    return out


def _coll_virtual_matrix(vbone):
    """3x3 (row-vector) turn from a virtual bone's space to its source bone's
    (82335930: dst = RotZ(-rz) * RotY(-ry) * RotX(-rx) * src)."""
    _src, rx, ry, rz = COLL_VIRTUAL_BONES[vbone]
    m = np.eye(3)
    for axis, ang in ((0, -rx), (1, -ry), (2, -rz)):
        a = ang * (2.0 * math.pi / 65536.0)
        c, s_ = math.cos(a), math.sin(a)
        r = np.eye(3)
        if axis == 0:
            r[1, 1], r[1, 2], r[2, 1], r[2, 2] = c, s_, -s_, c
        elif axis == 1:
            r[0, 0], r[0, 2], r[2, 0], r[2, 2] = c, -s_, s_, c
        else:
            r[0, 0], r[0, 1], r[1, 0], r[1, 1] = c, s_, -s_, c
        m = r @ m
    return m


def _coll_shape_points(stype, a):
    """Wire mesh (verts, edges) of a shape, in its bone's (game) space."""
    verts, edges = [], []

    def ring(centre_fn, n=16):
        i0 = len(verts)
        for k in range(n):
            t = 2.0 * math.pi * k / n
            verts.append(centre_fn(math.cos(t), math.sin(t)))
            edges.append((i0 + k, i0 + (k + 1) % n))
        return i0

    if stype in (0, 1, 5):
        x0, x1, y0, y1, z0, z1 = a
        for k in range(8):
            verts.append((x1 if k & 1 else x0, y1 if k & 2 else y0, z1 if k & 4 else z0))
        edges = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
    elif stype in (3, 4):
        cx, cy, cz = a[0], a[1], a[2]
        rx, ry, rz = (a[3], a[3], a[3]) if stype == 3 else (a[3], a[4], a[5])
        ring(lambda c, s_: (cx + rx * c, cy + ry * s_, cz))
        ring(lambda c, s_: (cx + rx * c, cy, cz + rz * s_))
        ring(lambda c, s_: (cx, cy + ry * c, cz + rz * s_))
    elif stype in (2, 6):
        k = int(a[0])
        r = a[3]

        def P(axial, u, w):          # capsule_axes(): u / w are the centre coordinates a1 / a2
            if k < 1:
                return (axial, w, u)     # axial x, u = z, w = y
            if k == 1:
                return (u, axial, w)     # axial y, u = x, w = z
            return (u, w, axial)         # axial z, u = x, w = y
        for ax in (a[4], a[5]):
            ring(lambda c, s_, ax=ax: P(ax, a[1] + r * c, a[2] + r * s_))
        for sgn, ax in ((-1.0, a[4]), (1.0, a[5])):      # half circles over the ends
            for plane in (0, 1):
                i0 = len(verts)
                for j in range(9):
                    t = math.pi * j / 8
                    du, dw = r * math.cos(t), sgn * r * math.sin(t)
                    verts.append(P(ax + dw, a[1] + (du if plane == 0 else 0.0), a[2] + (du if plane == 1 else 0.0)))
                    if j:
                        edges.append((i0 + j - 1, i0 + j))
        for j in range(0, 16, 4):
            edges.append((j, 16 + j))
    elif stype == 7:
        i0 = ring(lambda c, s_: (a[0] + a[2] * c, a[1] + a[2] * s_, a[4]))
        i1 = ring(lambda c, s_: (a[0] + a[3] * c, a[1] + a[3] * s_, a[5]))
        for j in range(0, 16, 4):
            edges.append((i0 + j, i1 + j))
    return verts, edges


def _coll_fit_params(stype, pts, old):
    """Shape parameters back from its (edited) wire points in bone space."""
    P = np.asarray(pts, dtype=np.float64)
    lo, hi = P.min(0), P.max(0)
    c, h = (lo + hi) / 2.0, (hi - lo) / 2.0
    if stype in (0, 1, 5):
        return (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
    if stype == 3:
        return (c[0], c[1], c[2], float(h.mean()), old[4], old[5])
    if stype == 4:
        return (c[0], c[1], c[2], h[0], h[1], h[2])
    if stype in (2, 6):
        k = int(old[0])
        ia, iu, iw = ((0, 2, 1), (1, 0, 2), (2, 0, 1))[min(max(k, 0), 2)]
        r = float((h[iu] + h[iw]) / 2.0)
        return (old[0], c[iu], c[iw], r, lo[ia] + r, hi[ia] - r)
    if stype == 7:
        z0, z1 = lo[2], hi[2]
        d = np.hypot(P[:, 0] - c[0], P[:, 1] - c[1])
        near0 = np.abs(P[:, 2] - z0) < 1e-4 + 1e-3 * (z1 - z0)
        near1 = np.abs(P[:, 2] - z1) < 1e-4 + 1e-3 * (z1 - z0)
        r0 = float(d[near0].max()) if near0.any() else old[2]
        r1 = float(d[near1].max()) if near1.any() else old[3]
        return (c[0], c[1], r0, r1, z0, z1)
    return tuple(old)


def _coll_bone_frame(arm_obj, cleanname, bone):
    """(Blender rest bone name, 4x4 world matrix of the shape's bone space:
    bone head, game axes, virtual turn) or (None, None)."""
    from mathutils import Matrix as _Mx
    src, turn = bone, np.eye(3)
    if bone >= 0x80:
        if bone not in COLL_VIRTUAL_BONES:
            return None, None
        src = COLL_VIRTUAL_BONES[bone][0]
        turn = _coll_virtual_matrix(bone)       # p_src = p_v (row) @ turn
    if src >= len(BONES_NAMES):
        return None, None
    bn = "%s-%s" % (cleanname, BONES_NAMES[src])
    b = arm_obj.data.bones.get(bn)
    if b is None:
        return None, None
    A = np.array(((1.0, 0, 0), (0, 0, -1.0), (0, 1.0, 0)))     # game -> Blender axes
    R = A @ turn.T
    head = arm_obj.matrix_world @ b.head_local
    M = _Mx.Identity(4)
    for i in range(3):
        for j in range(3):
            M[i][j] = float(R[i, j])
        M[i][3] = float(head[i])
    return bn, M


def _import_cat_collisions(arm_obj, cleanname, catfile, model_collection):
    """One wire object per shape, parented to its bone (follows the pose);
    move / scale / edit it, duplicate it to add one to the same list,
    delete it to remove it."""
    try:
        data = open(catfile, 'rb').read()
    except OSError:
        return 0
    lists = parse_cat_collision_lists(data)
    if not lists:
        return 0
    col = bpy.data.collections.new("%s Collisions" % cleanname)
    (model_collection or bpy.context.scene.collection).children.link(col)
    if model_collection is not None:
        model_collection["DOA_COLL_IMPORTED"] = True
    n = 0
    for li, (lo, ent) in enumerate(sorted(lists.items())):
        owners = ", ".join("%s@0x%X" % ("chain" if k == 1 else "sheet", r) for k, r, _f in ent['owners'])
        for si, sh in enumerate(ent['shapes']):
            bn, M = _coll_bone_frame(arm_obj, cleanname, sh['bone'])
            if bn is None:
                continue
            verts, edges = _coll_shape_points(sh['type'], sh['params'])
            me = bpy.data.meshes.new("doa_coll")
            me.from_pydata(verts, edges, [])
            nm = "%s_coll%02d_%02d_%s" % (cleanname, li, si, COLL_SHAPE_NAMES.get(sh['type'], "shape%d" % sh['type']))
            ob = bpy.data.objects.new(nm, me)
            col.objects.link(ob)
            ob.display_type = 'WIRE'
            ob.hide_render = True
            ob.show_in_front = True
            ob.matrix_world = M
            # ride the bone (rest pose: the shape stays where it was put)
            pb = arm_obj.pose.bones.get(bn)
            mw = ob.matrix_world.copy()
            ob.parent = arm_obj
            ob.parent_type = 'BONE'
            ob.parent_bone = bn
            ob.matrix_world = mw
            ob["DOA_COLL_LIST"] = int(lo)
            ob["DOA_COLL_INDEX"] = si
            ob["DOA_COLL_TYPE"] = int(sh['type'])
            ob["DOA_COLL_BONE"] = int(sh['bone'])
            ob["DOA_COLL_PAD"] = int.from_bytes(sh['pad'], 'big')
            ob["DOA_COLL_PARAMS"] = [float(x) for x in sh['params']]
            ob["DOA_COLL_USED_BY"] = owners
            n += 1
    print("DOA4 import: %d physics collision shapes in %d lists -> collection %s" % (n, len(lists), col.name))
    return n


def _coll_clean_name(arm_obj):
    """The model name the importer prefixed its bones with ("kas00")."""
    if arm_obj is None:
        return ""
    # Not the low / shadow skeleton's "lo" / "sh" when the model's
    # own bones are there: "lo" has no Head, so the Head shapes counted as
    # never imported (doubled on every export, back after deleting them)
    n = {}
    for b in arm_obj.data.bones:
        if "-" in b.name and b.name.split("-", 1)[1] in BONES_NAMES:
            p = b.name.split("-", 1)[0]
            n[p] = n.get(p, 0) + 1
    if not n:
        return arm_obj.name
    own = arm_obj.name.split(".")[0]
    if own in n:
        return own
    return next((p for p in n if p not in ("lo", "sh")), next(iter(n)))


def _coll_rest_world(ob, arm_obj):
    """An object's world matrix with its armature in rest pose."""
    if ob.parent is arm_obj and ob.parent_type == 'BONE' and ob.parent_bone in arm_obj.data.bones:
        from mathutils import Matrix as _Mx
        b = arm_obj.data.bones[ob.parent_bone]
        return (arm_obj.matrix_world @ b.matrix_local @ _Mx.Translation((0.0, b.length, 0.0))
                @ ob.matrix_parent_inverse @ ob.matrix_basis)
    return ob.matrix_world.copy()


def _coll_obj_entry(o, arm_obj, cleanname):
    """A shape object's 0x1C list entry - its parameters fitted
    again from the wire when it was moved / scaled / edited."""
    stype, bone = int(o["DOA_COLL_TYPE"]), int(o["DOA_COLL_BONE"])
    old = tuple(float(x) for x in o["DOA_COLL_PARAMS"])
    bn, M = _coll_bone_frame(arm_obj, cleanname, bone)
    params = old
    if bn is not None and len(o.data.vertices):
        W = _coll_rest_world(o, arm_obj)
        Minv = M.inverted()
        pts = [tuple(Minv @ (W @ v.co)) for v in o.data.vertices]
        fit = _coll_fit_params(stype, pts, old)
        ref = _coll_fit_params(stype, _coll_shape_points(stype, old)[0], old)
        if max(abs(float(x) - float(y)) for x, y in zip(fit, ref)) > 2e-4:
            params = tuple(float(x) for x in fit)
    return struct.pack('>BBH6f', bone, stype, int(o.get("DOA_COLL_PAD", 0)) & 0xFFFF, *params)


def _coll_were_imported(arm_obj, cleanname, objs):
    """True when this model's collision shapes were imported as
    objects, so a list without any was deleted by the user. None: the .blend
    holds nothing that says so (imported before v3.45, or the whole
    collection deleted in a .blend older than v3.90.26)."""
    col = _find_doa_model_collection(arm_obj)
    if col is not None and ("DOA_COLL_IMPORTED" in col or "DOA_CAT_CRC" in col):
        return True
    if any(o.type == 'MESH' and int(o.get("DOA_COLL_LIST", -1)) >= 0 for o in objs):
        return True
    nm = "%s Collisions" % cleanname
    if col is not None and any(c.name == nm or c.name.startswith(nm + ".") for c in _iter_collection_tree(col)):
        return True
    return None


def _coll_all_deleted(arm_obj, cleanname, lists, objs):
    """The file had shapes, they were imported and none is left."""
    return (any(ent['shapes'] for ent in lists.values())
            and not any(o.type == 'MESH' and int(o.get("DOA_COLL_LIST", -1)) >= 0 for o in objs)
            and bool(_coll_were_imported(arm_obj, cleanname, objs)))


def _coll_list_entries(arm_obj, cleanname, ent, mine):
    """A file list's entries with its shape objects (mine) as they
    are: shapes on bones the model has no bone for stay as in the file."""
    mine = sorted(mine, key=lambda o: (int(o.get("DOA_COLL_INDEX", 999)), o.name))
    by_idx = {}
    for o in mine:
        by_idx.setdefault(int(o.get("DOA_COLL_INDEX", 999)), []).append(o)
    order = []
    for i, sh in enumerate(ent['shapes']):
        if _coll_bone_frame(arm_obj, cleanname, sh['bone'])[0] is None:
            order.append(sh)
        else:
            order.extend(by_idx.pop(i, []))
    for rest in by_idx.values():
        order.extend(rest)
    entries = []
    for o in order:
        if isinstance(o, dict):
            entries.append(struct.pack('>BBH6f', o['bone'], o['type'], int.from_bytes(o['pad'], 'big'), *o['params']))
        else:
            entries.append(_coll_obj_entry(o, arm_obj, cleanname))
    return entries


def _coll_user_shapes(objs, arm_obj, cleanname, cid):
    """Entries of the shapes added for chains made in Blender
    (DOA_COLL_LIST -1) that chain cid collides with (DOA_COLL_CHAINS "all"
    or a comma list of chain numbers)."""
    out = []
    for o in sorted(objs, key=lambda o: o.name):
        if o.type != 'MESH' or "DOA_COLL_LIST" not in o or int(o["DOA_COLL_LIST"]) != -1:
            continue
        ch = str(o.get("DOA_COLL_CHAINS", "all")).replace(" ", "")
        if ch != "all" and str(int(cid)) not in ch.split(","):
            continue
        out.append(_coll_obj_entry(o, arm_obj, cleanname))
    return out


def _coll_cache_prepare(cat, objs, cache):
    """The file's lists and the scene's shape objects per list."""
    if 'lists' not in cache:
        cache['lists'] = parse_cat_collision_lists(cat) if cat else {}
    if 'by_list' not in cache:
        by = {}
        for o in objs:
            if o.type == 'MESH' and "DOA_COLL_LIST" in o:
                by.setdefault(int(o["DOA_COLL_LIST"]), []).append(o)
        cache['by_list'] = by
        cache['live'] = {}


def _coll_live_list(arm_obj, cleanname, cache, lo):
    """A file list's entries with its shape objects as they are."""
    if lo not in cache['live']:
        cache['imported'] = _coll_were_imported(arm_obj, cleanname, [o for l_ in cache['by_list'].values() for o in l_])
        ent = cache['lists'].get(lo)
        mine = cache['by_list'].get(lo)
        if ent is None:
            cache['live'][lo] = []
        elif mine or cache.get('imported'):
            cache['live'][lo] = _coll_list_entries(arm_obj, cleanname, ent, mine or [])
        else:
            cache['live'][lo] = [struct.pack('>BBH6f', sh['bone'], sh['type'], int.from_bytes(sh['pad'], 'big'),
                                             *sh['params']) for sh in ent['shapes']]
    return cache['live'][lo]


def _nearest_chain(d, cands, root):
    """The file chain whose root (record +0x14, the body bone's
    game space) is nearest to `root` - a chain made in Blender in place of
    one (kas02's sword laces / scarf) gets that one's settings and collision
    list, not the first chain on the same bone's (hips sphere + one thigh:
    the laces went through the arm, the scarf through the body)."""
    best = None
    for c in cands or ():
        try:
            r = struct.unpack_from('>3f', d, int(c['record']) + 0x14)
        except Exception:
            continue
        dd = sum((float(r[i]) - float(root[i])) ** 2 for i in range(3))
        if best is None or dd < best[0]:
            best = (dd, c)
    return best[1] if best else None


def _coll_list_for_chain(d, chains, bone, root):
    """The collision list a chain made in Blender takes: the list
    of the nearest file chain on its bone, of ANY kind (kas02's sword laces
    are object chains with the arm capsules - before, only vertex chains
    counted and the laces got a hips + thigh list); with none on its bone,
    the list with the most shapes that has one on the bone (the scarf on
    Chest). None: keep the template's."""
    same = [c for c in chains if c['bone_type'] == bone]
    if same and root is not None:
        c = _nearest_chain(d, same, root)
        if c is not None:
            lo = struct.unpack_from('>L', d, int(c['record']) + 0x48)[0]
            if lo:
                return lo
    if not same:
        best = None
        for lo, ent in parse_cat_collision_lists(bytes(d)).items():
            if any(sh['bone'] == bone for sh in ent['shapes']):
                k = (len(ent['shapes']), -lo)
                if best is None or k > best[0]:
                    best = (k, lo)
        if best:
            return best[1]
    return None


def _newchain_coll_plan(arm_obj, cleanname, cat, objs, cid, bones, bi, seg_len, cache):
    """The collision list a chain made in Blender gets on export,
    by _add_new_chains' rules: [(0x1C entry, source)], source = the file
    list's offset, 'torso', 'panel', 'hips' or 'user'. cache: a dict kept
    while nothing changes ('live' / 'by_list' dropped when objects move)."""
    _coll_cache_prepare(cat, objs, cache)
    if 'fchains' not in cache:
        try:
            fch = parse_cat_pendulums(None, data=cat) if cat else []
        except Exception:
            fch = []
        cache['fchains'] = fch
        cache['vchains'] = [c for c in fch if c['target_classified']]
        best = None
        for lo_, ent_ in cache['lists'].items():
            legs_ = sum(1 for sh_ in ent_['shapes'] if sh_['bone'] in (6, 7, 12, 13) or 0x82 <= sh_['bone'] <= 0x89)
            if legs_ and any(sh_['bone'] == 2 for sh_ in ent_['shapes']) and (best is None or legs_ > best[0]):
                best = (legs_, lo_)
        cache['leg_list'] = best[1] if best else None

    def live(lo):
        return _coll_live_list(arm_obj, cleanname, cache, lo)

    none_left = _coll_all_deleted(arm_obj, cleanname, cache['lists'], objs)

    def fitted(key, fn):
        if none_left:
            return b''
        if key not in cache:
            try:
                cache[key] = fn(arm_obj, cleanname, objs)
            except Exception:
                cache[key] = b''
        return cache[key]

    split = lambda b: [bytes(b[o:o + 0x1C]) for o in range(0, len(b) - 0x1B, 0x1C)]
    bname = BONES_NAMES[bi] if bi < len(BONES_NAMES) else ""
    nj = len(bones)
    like = int(bones[0].get("DOA_NEWCHAIN_LIKE", -1))
    like = like if like >= 0 else None
    fch, vch = cache['fchains'], cache['vchains']
    tpl = fch[like] if like is not None and like < len(fch) else None
    panel = bname == "Hips" and like is None and seg_len * nj < NEWCHAIN_SHORT_PANEL
    if tpl is None and not panel:
        same = [c for c in vch if c['bone_type'] == bi]
        _rt = None
        try:
            _bn, _M = _coll_bone_frame(arm_obj, cleanname, bi)
            if _M is not None:
                _rt = tuple(_M.inverted() @ (arm_obj.matrix_world @ bones[0].head_local))
        except Exception:
            _rt = None
        tpl = (_nearest_chain(cat, same, _rt) if _rt is not None else None) or (same or vch or [None])[0]
    lo = None
    if tpl is not None:
        lo = struct.unpack_from('>L', cat, int(tpl['record']) + 0x48)[0]
        if like is None and not panel:
            try:
                _bn, _M = _coll_bone_frame(arm_obj, cleanname, bi)
                _rt = tuple(_M.inverted() @ (arm_obj.matrix_world @ bones[0].head_local)) if _M is not None else None
            except Exception:
                _rt = None
            lo = _coll_list_for_chain(cat, fch, bi, _rt) or lo
    elif panel and not fitted('panel', _panel_leg_shapes):
        lo = cache['leg_list']
    out = []
    if lo is not None:
        out += [(e, lo) for e in live(lo)]
        if bname in ("Chest", "Head") and fitted('torso', _torso_shape):
            out.append((fitted('torso', _torso_shape), 'torso'))
    elif panel and fitted('panel', _panel_leg_shapes):
        out += [(e, 'panel') for e in split(fitted('panel', _panel_leg_shapes))]
    elif not none_left and (bname == "Hips" or bname == "Chest" and seg_len * nj >= NEWCHAIN_SHORT_PANEL):
        out += [(e, 'hips') for e in split(NEWCHAIN_HIPS_SHAPES)]
    out += [(e, 'user') for e in _coll_user_shapes(objs, arm_obj, cleanname, cid)]
    return out


def _write_cat_collisions(cat, model_objects, arm_obj, cleanname, report):
    """Shapes edited / added / deleted in Blender back into the .cat: a list
    that keeps its length is rewritten in place, a longer one goes to the
    end of the file and its records are pointed at it (_cat_lists_into_swing
    then moves it into the swing section). Unedited shapes keep their bytes."""
    lists = parse_cat_collision_lists(cat)
    if not lists or arm_obj is None:
        return cat
    obs = [o for o in model_objects if o.type == 'MESH' and "DOA_COLL_LIST" in o]
    if not obs and not any(True for _ in lists):
        return cat
    by_list = {}
    for o in obs:
        by_list.setdefault(int(o["DOA_COLL_LIST"]), []).append(o)
    data = bytearray(cat)
    base = struct.unpack_from('>L', data, 8)[0]
    changed = 0
    imported = _coll_were_imported(arm_obj, cleanname, model_objects)
    if not imported and not obs and any(ent['shapes'] for ent in lists.values()):
        report['warnings'].append(
            "physics: no collision shapes in this .blend - the original ones are kept (deleted them on purpose? "
            "add an empty collection named \"%s Collisions\" to the model)" % cleanname)
    A_inv = np.array(((1.0, 0, 0), (0, 0, 1.0), (0, -1.0, 0)))
    for lo, ent in sorted(lists.items()):
        mine = by_list.get(lo)
        if mine is None:
            if not imported:
                continue         # a list whose shapes were never imported: as it is
            mine = []            # Every shape of it was deleted
        # shapes on bones this model has no bone for (a head-only extra
        # part's Hips shapes) were never imported: they stay as they are
        entries = _coll_list_entries(arm_obj, cleanname, ent, mine)
        new = b''.join(entries) + struct.pack('>BBH6f', 0, 0xFF, 0, 0, 0, 0, 0, 0, 0)
        old_bytes = b''.join(struct.pack('>BBH6f', sh['bone'], sh['type'], int.from_bytes(sh['pad'], 'big'),
                                         *sh['params']) for sh in ent['shapes'])
        if b''.join(entries) == old_bytes:
            continue
        changed += 1
        at = base + lo
        if len(entries) <= len(ent['shapes']):
            data[at:at + len(new)] = new
        else:
            data.extend(b'\0' * ((-len(data)) % 16))
            nlo = len(data) - base
            data.extend(new)
            for _k, rec, field in ent['owners']:
                struct.pack_into('>L', data, rec + field, nlo)
    if changed:
        report['cat_collision_lists_written'] = changed
    return bytes(data)


def _panel_leg_shapes(arm_obj, cleanname, meshes):
    """Collision list entries (0x1C each, no end marker) for skirt
    panels: a capsule on each thigh / shin, in the virtual leg bones' space
    (0x82 / 0x86 thighs, 0x83 / 0x87 shins: axis z along the limb, as the
    importer shows aya01's), fitted to the high-poly vertices weighted at
    least 0.6 to the leg bone - centre = their median, axis range = their
    extent, radius = 85th percentile of their distance to the axis."""
    out = bytearray()
    if arm_obj is None:
        return bytes(out)
    for vb in (0x82, 0x83, 0x86, 0x87):
        bn, M = _coll_bone_frame(arm_obj, cleanname, vb)
        if M is None:
            continue
        Mi = M.inverted()
        pts = []
        for o in meshes:
            if o.type != 'MESH' or _mesh_tier(o) != 'high':
                continue
            g = o.vertex_groups.get(bn)
            if g is None:
                continue
            for v in o.data.vertices:
                if any(x.group == g.index and x.weight >= 0.6 for x in v.groups):
                    pts.append(tuple(Mi @ (o.matrix_world @ v.co)))
        if len(pts) < 8:
            continue
        P = np.array(pts, dtype=np.float64)
        cu, cw = float(np.median(P[:, 0])), float(np.median(P[:, 1]))
        r = float(np.percentile(np.hypot(P[:, 0] - cu, P[:, 1] - cw), 95)) + 0.01    # v3.54.0: + skirt thickness
        a0, a1 = float(P[:, 2].min()), float(P[:, 2].max())
        out += struct.pack('>BBBB6f', vb, 2, 0, 0, 2.0, cu, cw, r, a0, a1)
    return bytes(out)


def _torso_shape(arm_obj, cleanname, meshes):
    """A collision list entry (0x1C) - an ellipsoid on Chest fitted
    to the high-poly vertices weighted >= 0.6 to Chest, in the bone's space:
    centre = the box middle, radii scaled so 95 % of them are inside, + 1 cm
    (the cloth's own thickness). b'' when the model has no such vertices."""
    if arm_obj is None:
        return b''
    bn, M = _coll_bone_frame(arm_obj, cleanname, 0)
    if M is None:
        return b''
    Mi = M.inverted()
    pts = []
    for o in meshes:
        if o.type != 'MESH' or _mesh_tier(o) != 'high':
            continue
        g = o.vertex_groups.get(bn)
        if g is None:
            continue
        for v in o.data.vertices:
            if any(x.group == g.index and x.weight >= 0.6 for x in v.groups):
                pts.append(tuple(Mi @ (o.matrix_world @ v.co)))
    if len(pts) < 16:
        return b''
    P = np.array(pts, dtype=np.float64)
    c = (P.min(0) + P.max(0)) / 2.0
    r = np.maximum((P.max(0) - P.min(0)) / 2.0, 0.02)
    k = float(np.percentile(np.sqrt((((P - c) / r) ** 2).sum(1)), 95))
    r = r * max(k, 0.5) + 0.01
    return struct.pack('>BBH6f', 0, 4, 0, *(float(x) for x in c), *(float(x) for x in r))
