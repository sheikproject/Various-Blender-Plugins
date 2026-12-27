"""What of the Blender scene belongs to the model: collections, pieces, joints and tiers."""

from pathlib import Path
import os
import struct

import bpy
from mathutils import Matrix, Vector

from ..formats.bones import BODY_PARENT, BONES_NAMES, TWIST_OF
from ..formats.cat import parse_cat
from ..formats.resources import _decl_info, _find_model_bases
from ..formats.vertex import _game_to_blender_axes
from ..physics.cloth_format import CLOTH_PIN_GROUP


def _iter_collection_tree(col):
    yield col
    for child in col.children:
        yield from _iter_collection_tree(child)


def _iter_model_objects(model_col):
    """Yield objects from the entire DOA4 model collection tree."""
    seen = set()
    for col in _iter_collection_tree(model_col):
        for ob in col.objects:
            if ob.as_pointer() not in seen:
                seen.add(ob.as_pointer())
                yield ob


def _find_doa_model_collection(obj):
    """Find the root DOA4 model collection even when obj lives in High/Low/Shadow subcollections."""
    # Fast path: the importer stores the source TPR directly on every mesh.
    src_hint = str(obj.get('DOA_TPR_FILE', '')) if obj is not None else ''

    # Prefer the actual model root carrying DOA_TPR_FILE. We search from the scene
    # root so nested High/Low/Shadow/Skeleton collections are handled correctly.
    roots = list(bpy.context.scene.collection.children)
    for root in roots:
        for col in _iter_collection_tree(root):
            if not col.get('DOA_TPR_FILE'):
                continue
            if src_hint and os.path.normcase(os.path.abspath(str(col['DOA_TPR_FILE']))) == os.path.normcase(os.path.abspath(src_hint)):
                return col

    # Fallback: if the object is linked into a model root and the object metadata
    # is missing for some reason, search for a collection containing the object.
    if obj is not None:
        for root in roots:
            for col in _iter_collection_tree(root):
                if obj.name in col.objects and col.get('DOA_TPR_FILE'):
                    return col

    # Final fallback for manually moved meshes: search all collections.
    for col in bpy.data.collections:
        if col.get('DOA_TPR_FILE'):
            if src_hint:
                if os.path.normcase(os.path.abspath(str(col['DOA_TPR_FILE']))) == os.path.normcase(os.path.abspath(src_hint)):
                    return col
            elif obj is not None and obj.name in col.objects:
                return col

    return None


def _collection_source_and_registry(obj):
    col = _find_doa_model_collection(obj)
    if col is None:
        raise ValueError(
            "Could not find the DOA4 model collection. Select a mesh/armature imported from a TPR, "
            "or keep the DOA4_<model> collection intact."
        )
    return str(col['DOA_TPR_FILE']), col


# ---------------------------------------------------------------------------
# General export: every mesh in the model's collections
# ---------------------------------------------------------------------------

def _body_bone(arm_obj, name):
    """Bone name as the game sees it: physics bones (cloth nodes, swing
    joints) map to their nearest ancestor with a HieLay index (v3.20.1)."""
    bone = arm_obj.data.bones.get(name) if arm_obj else None
    if bone is None and arm_obj is not None and '-' in str(name):
        # Another model's bone (kasAA-Head in ayaAA): the same body bone here
        suf = '-' + str(name).split('-', 1)[1]
        bone = next((b for b in arm_obj.data.bones if b.name.endswith(suf) and "DOA_HIELAY_INDEX" in b), None)
    if bone is not None and bone.get("DOA_BUST"):
        return None              # Bust bones drive the morph, no skin weight
    while bone is not None and (bone.get("DOA_PHYSICS_NODE") or bone.get("DOA_SWING_JOINT") is not None
                                or "DOA_HIELAY_INDEX" not in bone):
        bone = bone.parent
    return bone.name if bone is not None else None


def _object_joint(ob, arm_obj):
    """The joint a base-model piece is bound to: its vertex group (mapped to
    a body bone) carrying the most total weight."""
    totals = {}
    names = [vg.name for vg in ob.vertex_groups]
    for v in ob.data.vertices:
        for g in v.groups:
            if g.weight > 0 and g.group < len(names):
                b = _body_bone(arm_obj, names[g.group])
                if b:
                    totals[b] = totals.get(b, 0.0) + g.weight
    if not totals and ob.parent_type == 'BONE' and ob.parent_bone:
        b = _body_bone(arm_obj, ob.parent_bone)
        return b
    return max(totals, key=totals.get) if totals else None


# --- the exporter -----------------------------------------------------------------

def _mesh_tier(ob):
    for col in ob.users_collection:
        name = col.name.lower()
        if name.startswith('low'):
            return 'low'
        if name.startswith('shadow'):
            return 'shadow'
        if name.startswith('other'):
            return 'unclassified'
    return 'high'


def _hielay_placements(raw, xprbase):
    """{object index: Blender matrix} where the importer places each game
    object: CAT tiers at the bone's accumulated translation, "Other"
    objects at the full bone matrix (same arithmetic as import_now, on the
    file's original parents). An added mesh that replaces a deleted piece
    is moved into this space."""
    hb = struct.unpack_from('>L', raw, xprbase - 0x0C + 0x44)[0] + xprbase
    n = struct.unpack_from('>L', raw, hb + 0x14)[0]
    offs = struct.unpack_from('>%dL' % n, raw, hb + struct.unpack_from('>L', raw, hb + 0x20)[0])
    ents = []
    for o in offs:
        f = struct.unpack_from('>16f', raw, hb + o)
        m = Matrix([f[0:4], f[4:8], f[8:12], f[12:16]]).transposed()
        idx, parent = struct.unpack_from('>2H', raw, hb + o + 64)
        ents.append((idx, parent, m))
    A = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))
    out = {}
    for i, (idx, parent, m) in enumerate(ents):
        if idx in out:
            continue
        loc, world, p, seen = m.decompose()[0].copy(), m.copy(), parent, {i}
        while p != 0xFFFF and p < len(ents) and p not in seen:
            seen.add(p)
            loc += ents[p][2].decompose()[0]
            world = ents[p][2] @ world
            p = ents[p][1]
        out[idx] = (Matrix.Translation(Vector(_game_to_blender_axes(*loc))), A @ world @ A.inverted())
    return out


def _stage_nodes_to_world(raw, xprbase, objs):
    """HieLay nodes of the stage objects in `objs` -> identity; the
    other nodes keep their world matrix (their local one is recomputed when
    a parent changed). Returns the number of nodes written."""
    hb = struct.unpack_from('>L', raw, xprbase - 0x0C + 0x44)[0] + xprbase
    n = struct.unpack_from('>L', raw, hb + 0x14)[0]
    offs = struct.unpack_from('>%dL' % n, raw, hb + struct.unpack_from('>L', raw, hb + 0x20)[0])
    ents = []
    for o in offs:
        f = struct.unpack_from('>16f', raw, hb + o)
        idx, parent = struct.unpack_from('>2H', raw, hb + o + 64)
        ents.append((hb + o, idx, parent, Matrix([f[0:4], f[4:8], f[8:12], f[12:16]]).transposed()))

    def world(i, mats):
        M, p, s_ = mats[i].copy(), ents[i][2], {i}
        while p != 0xFFFF and p < len(ents) and p not in s_:
            s_.add(p)
            M = mats[p] @ M
            p = ents[p][2]
        return M
    old = [e[3] for e in ents]
    W_old = [world(i, old) for i in range(len(ents))]
    new = list(old)
    W_new = list(W_old)
    # parents first: walk by depth
    depth = []
    for i in range(len(ents)):
        d_, p, s_ = 0, ents[i][2], {i}
        while p != 0xFFFF and p < len(ents) and p not in s_:
            s_.add(p)
            d_ += 1
            p = ents[p][2]
        depth.append(d_)
    written = 0
    for i in sorted(range(len(ents)), key=lambda i: depth[i]):
        p = ents[i][2]
        PW = W_new[p] if (p != 0xFFFF and p < len(ents)) else Matrix.Identity(4)
        target = Matrix.Identity(4) if ents[i][1] in objs else W_old[i]
        loc = PW.inverted_safe() @ target
        W_new[i] = PW @ loc
        if any(abs(loc[r][c] - old[i][r][c]) > 1e-6 for r in range(4) for c in range(4)):
            new[i] = loc
            struct.pack_into('>16f', raw, ents[i][0], *[v for row in loc.transposed() for v in row])
            written += 1
    return written


def _piece_chain(arm_obj, cleanname, bntype, bnsubtype):
    """Bones a piece's blend weights refer to, as the importer reads them
    (v3.22.1): w0 = the piece's own body bone, w1 = its body parent (the
    forearm twist for forearms and wrist pieces)."""
    if arm_obj is None or not (0 <= bntype < len(BONES_NAMES)):
        return []
    base = BONES_NAMES[bntype]
    is_joint = (bnsubtype & 0xFF) == 0x91
    if base.endswith("ForeArm") and not is_joint:
        second = TWIST_OF[base]
    elif base.endswith("Hand") and is_joint:
        second = TWIST_OF[base]
    else:
        second = BODY_PARENT.get(base)
    chain = ["%s-%s" % (cleanname, n) for n in (base, second) if n]
    return [n for n in chain if n in arm_obj.data.bones]


def _repair_attached_bones(arm_obj, raw, xprbase):
    """Scenes made before: an extra part placed on its costume had
    the bones joined to the head (kasAA-LeftEyeBall) lifted twice, and with
    the head's end its collision shapes - they were exported 0.47 m too
    high. Puts such bones back. Returns their names."""
    if arm_obj is None or not arm_obj.get("DOA_ATTACHED_TO"):
        return []
    hb = struct.unpack_from('>L', raw, xprbase - 0x0C + 0x44)[0] + xprbase
    n = struct.unpack_from('>L', raw, hb + 0x14)[0]
    offs = struct.unpack_from('>%dL' % n, raw, hb + struct.unpack_from('>L', raw, hb + 0x20)[0])
    ents = [struct.unpack_from('>2H', raw, hb + o + 64) for o in offs]
    places = _hielay_placements(raw, xprbase)
    bone = {int(b["DOA_HIELAY_INDEX"]): b for b in arm_obj.data.bones if "DOA_HIELAY_INDEX" in b}
    fix = {}
    for i, (idx, parent) in enumerate(ents):
        b, p = bone.get(i), bone.get(parent)
        if b is None or p is None or b.parent != p or not b.use_connect or ents[parent][1] != 0xFFFF:
            continue
        lift = p.head_local - places[ents[parent][0]][0].translation
        off = b.head_local - p.head_local - (places[idx][0].translation - places[ents[parent][0]][0].translation)
        if lift.length > 0.01 and (off - lift).length < 2e-3:
            fix[b.name] = off.copy()
    if not fix:
        return []
    vl = bpy.context.view_layer
    prev = vl.objects.active
    mode = prev.mode if prev is not None else 'OBJECT'
    try:
        if mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        vl.objects.active = arm_obj
        bpy.ops.object.mode_set(mode='EDIT')
        ebs = arm_obj.data.edit_bones
        for name, off in fix.items():
            eb = ebs[name]
            h, t = eb.head - off, eb.tail - off
            eb.head, eb.tail = h, t
            eb.parent.tail = h
        bpy.ops.object.mode_set(mode='OBJECT')
    except RuntimeError as exc:             # hidden armature: nothing to edit it with
        print("DOA4: attached bones not repaired:", exc)
        fix = {}
    finally:
        vl.objects.active = prev
        if prev is not None and mode != 'OBJECT' and prev.mode != mode:
            bpy.ops.object.mode_set(mode=mode)
    vl.update()
    return sorted(fix)


def _cat_prop_places(catb, arm_obj):
    """v3.90.26: {object: world position} of the detachable props (type 0
    records: hats, a tiara). Their meshes are around their own origin; the
    game puts them on the bone, the import left them inside the hips."""
    out = {}
    if arm_obj is None or catb[:4] != b"CAT\0":
        return out
    base = struct.unpack_from('>L', catb, 8)[0]
    p = base
    while base and p + 8 <= len(catb) and catb[p] != 0xFF:
        r = base + struct.unpack_from('>L', catb, p + 4)[0]
        if catb[p] == 0 and r + 0x34 <= len(catb) and catb[r] in (1, 4, 5) and catb[r + 1] < len(BONES_NAMES):
            pos = struct.unpack_from('>3f', catb, r + 0x1C)
            nm = "-" + BONES_NAMES[catb[r + 1]]
            b = next((b for b in arm_obj.data.bones if b.name.endswith(nm) and "DOA_HIELAY_INDEX" in b
                      and not b.name.startswith(("lo-", "sh-"))), None)
            if b is not None and all(abs(x) < 5.0 for x in pos):
                out.setdefault(struct.unpack_from('>H', catb, r + 0x32)[0] & 0xFFF,
                               arm_obj.matrix_world @ b.head_local + Vector(_game_to_blender_axes(*pos)))
        p += 8
    return out


def _attached_places(raw, xprbase, places, arm_obj):
    """An extra part (kasAA) imported next to its costume was lifted
    onto the neck (_attach_extra_part): its pieces are there in the scene, not
    where the file has them. Before, a mesh put into such a head was exported
    that much (0.467 m) too high."""
    if arm_obj is None or not arm_obj.get("DOA_ATTACHED_TO") or not places:
        return places
    hb = struct.unpack_from('>L', raw, xprbase - 0x0C + 0x44)[0] + xprbase
    n = struct.unpack_from('>L', raw, hb + 0x14)[0]
    offs = struct.unpack_from('>%dL' % n, raw, hb + struct.unpack_from('>L', raw, hb + 0x20)[0])
    ents = [struct.unpack_from('>2H', raw, hb + o + 64) for o in offs]
    bone = {int(b["DOA_HIELAY_INDEX"]): b for b in arm_obj.data.bones if "DOA_HIELAY_INDEX" in b}
    out, done = dict(places), set()
    for i, (idx, parent) in enumerate(ents):
        if idx in done or idx not in places:
            continue
        done.add(idx)
        r, seen = i, {i}
        while ents[r][1] != 0xFFFF and ents[r][1] < n and ents[r][1] not in seen:
            r = ents[r][1]
            seen.add(r)
        b = bone.get(r)
        if b is None or ents[r][0] not in places:
            continue
        d = arm_obj.matrix_world @ b.head_local - places[ents[r][0]][0].translation
        if d.length > 1e-4:
            out[idx] = tuple(Matrix.Translation(d) @ M for M in places[idx])
    return out


def _file_pieces(raw, xprbase, cat_path, cleanname, arm_obj):
    """Every declaration in the TPR, whether or not its mesh is still in the
    scene: {(object, decl): {name, names, tier, sub, bone, joint, chain,
    placement}}. Names follow import_now ("aya00-LeftArm*", decl suffix
    "_01"; the first declaration may also carry "_00")."""
    skel, hascat = parse_cat(cat_path) if cat_path and os.path.isfile(cat_path) else ([{}, {}, {}], False)
    try:
        places = _hielay_placements(raw, xprbase)
    except Exception:
        places = {}
    places = _attached_places(raw, xprbase, places, arm_obj)
    if cat_path and os.path.isfile(cat_path):
        for k_, w_ in _cat_prop_places(Path(cat_path).read_bytes(), arm_obj).items():
            if k_ in places:
                places[k_] = (Matrix.Translation(w_),) * 2
    mdlbase = _find_model_bases(raw, xprbase)[0]
    num = struct.unpack_from('>L', raw, mdlbase + 0x14)[0]
    tab = struct.unpack_from('>L', raw, mdlbase + 0x20)[0]
    pieces = {}
    for k, oo in enumerate(struct.unpack_from('>%dL' % num, raw, mdlbase + tab)):
        ob = mdlbase + oo
        dl = struct.unpack_from('>L', raw, ob + 0x28)[0]
        if not dl:
            continue
        ndecl = struct.unpack_from('>L', raw, ob + dl + 0x14)[0]
        tier, bntype, sub = 'unclassified', -1, -1
        name = "OBJ%02d" % k
        for section in range(3):
            if hascat and k in skel[section]:
                bntype, sub = skel[section][k]
                tier = ('high', 'low', 'shadow')[section]
                name = "%s-%s%s" % ({0: cleanname, 1: "lo", 2: "sh"}[section],
                                    BONES_NAMES[bntype] if bntype < len(BONES_NAMES) else "%x" % bntype,
                                    {0x90: "", 0x91: "*"}.get(sub & 0xFF, "#"))
                break
        bone = arm_obj.data.bones.get(name) if arm_obj is not None else None
        if tier != 'unclassified' and 0 <= bntype < len(BONES_NAMES):
            joint = _body_bone(arm_obj, "%s-%s" % (cleanname, BONES_NAMES[bntype]))
        else:
            joint = None
        tr, full = places.get(k, (Matrix.Identity(4), Matrix.Identity(4)))
        for d in range(ndecl):
            names = {"%s_%02x" % (name, d)} | ({name} if d == 0 else set())
            try:
                blends = any(u == 0x1 for _o, _t, u, _l, _p in _decl_info(raw, xprbase, mdlbase, k, d)['layers'])
            except Exception:
                blends = False
            pieces[(k, d)] = {'name': name if d == 0 else "%s_%02x" % (name, d), 'names': names,
                              'tier': tier, 'sub': sub, 'bone': bone, 'joint': joint, 'blends': blends,
                              'chain': _piece_chain(arm_obj, cleanname, bntype, sub) if tier != 'unclassified' else [],
                              'placement': tr if tier != 'unclassified' else full}
    # An object the CAT does not list, on a game bone no listed piece
    # uses (aya01 objects 5 / 19 on the eye bones Bone007 / Bone021), carries
    # that bone - before it had no joint, eyes weighted to the eye bones found
    # no piece and went rigid into Head
    if arm_obj is not None:
        try:
            hb = struct.unpack_from('>L', raw, xprbase - 0x0C + 0x44)[0] + xprbase
            hn = struct.unpack_from('>L', raw, hb + 0x14)[0]
            hoffs = struct.unpack_from('>%dL' % hn, raw, hb + struct.unpack_from('>L', raw, hb + 0x20)[0])
            obj_ent = {}
            for i, o in enumerate(hoffs):
                obj_ent.setdefault(struct.unpack_from('>H', raw, hb + o + 64)[0], i)
        except Exception:
            obj_ent = {}
        by_ent = {int(b["DOA_HIELAY_INDEX"]): b for b in arm_obj.data.bones if "DOA_HIELAY_INDEX" in b}
        used = {pc['joint'] for pc in pieces.values() if pc['joint']}
        for key, pc in pieces.items():
            if pc['tier'] != 'unclassified' or key[0] not in obj_ent:
                continue
            b = by_ent.get(obj_ent[key[0]])
            if b is None or b.get("DOA_PHYSICS_NODE") or b.get("DOA_SWING_JOINT") is not None or b.get("DOA_BUST"):
                continue
            if b.name in used or not b.name.startswith(cleanname + "-"):
                continue
            pc.update(tier='high', joint=b.name, chain=[b.name], bone=b, adopted=True)
    return pieces


def _world_matrix(ob):
    """An object's world matrix. matrix_world is only refreshed for objects
    in the view layer: in an excluded collection (Low/Shadow Poly often are)
    it keeps whatever was saved, e.g. the origin for every aya00 lo-/sh-
    piece. Unparented objects use their own transform."""
    return ob.matrix_basis.copy() if ob.parent is None else ob.matrix_world.copy()


def _plain_name(name):
    """Object name without Blender's .001 duplicate suffix."""
    if len(name) > 4 and name[-4] == '.' and name[-3:].isdigit():
        return name[:-4]
    return name


def _chain_weights(me, ob, arm_obj, chain):
    """Per-vertex (w0, w1) of a mesh's vertex groups folded onto a piece's
    weight chain: a group on chain bone i goes to w_i (physics/twist bones
    count as their body bone, a hand counts as the forearm twist). v3.47.0:
    any other bone goes to the chain bone nearest it in the skeleton (a
    vertex 50/50 Chest / Hips in a face that went to LeftUpLeg* = UpLeg +
    Hips: Chest -> Hips); before, everything else went to the piece's own
    bone (the Chest half moved with the thigh)."""
    names = [vg.name for vg in ob.vertex_groups]
    target = {}
    for i, b in enumerate(chain[:2]):
        target[b] = i
    if len(chain) > 1 and arm_obj is not None and arm_obj.data.bones[chain[1]].get("DOA_TWIST_BONE"):
        hand = chain[1][:-len("ForeArmTwist")] + "Hand"
        target.setdefault(hand, 1)
        # The forearm itself goes with the twist (its wrist end, exported
        # as the forearm), not to the hand - in a hand piece (Hand* = hand +
        # twist) the forearm was as near the hand as the twist and fell to w0:
        # wrist / bracelet vertices painted ForeArm + Twist bent with the hand
        _fa = arm_obj.data.bones[chain[1]].parent
        if _fa is not None:
            target.setdefault(_fa.name, 1)
    def nearest(b):
        if b is None or b in target or arm_obj is None or b not in arm_obj.data.bones:
            return target.get(b, 0)
        up = [b] + [x.name for x in arm_obj.data.bones[b].parent_recursive]
        best = None
        for cb, i in target.items():
            if cb not in arm_obj.data.bones:
                continue
            cu = [cb] + [x.name for x in arm_obj.data.bones[cb].parent_recursive]
            common = next((x for x in up if x in cu), None)
            if common is None:
                continue
            d = up.index(common) + cu.index(common)
            if best is None or d < best[0]:
                best = (d, i)
        return best[1] if best else 0
    gi = []
    for n in names:
        if n in target:
            gi.append(target[n])
        elif arm_obj is not None and n in arm_obj.data.bones and arm_obj.data.bones[n].get("DOA_BUST"):
            gi.append(-1)        # Bust weights are morph weights
        else:
            b = _body_bone(arm_obj, n) if arm_obj is not None else None
            gi.append(nearest(b))
    out = []
    for v in me.vertices:
        w = [0.0, 0.0]
        for g in v.groups:
            if g.weight > 0 and g.group < len(gi) and gi[g.group] >= 0:
                w[gi[g.group]] += g.weight
        s = w[0] + w[1]
        out.append((w[0] / s, w[1] / s) if s > 1e-8 else (1.0, 0.0))
    return out


def _split_long_edges(items, limit):
    """Cut edges longer than `limit` metres (world size) in the
    export copies of new stage meshes, until none is left; loop data (UVs,
    colours) is interpolated, so the look stays. Returns faces added."""
    import bmesh
    added = 0
    for ob, me in items:
        M = _world_matrix(ob)
        lim = limit
        if len(me.vertices):
            ws = [M @ v.co for v in me.vertices]
            if max(max(w.x for w in ws) - min(w.x for w in ws), max(w.y for w in ws) - min(w.y for w in ws)) > 300.0:
                # Sky domes too, in bigger pieces: their triangles beside /
                # behind the camera cross its plane and the console drops them whole
                lim = limit * 8.0
        bm = bmesh.new()
        bm.from_mesh(me)
        n0 = len(bm.faces)
        for _it in range(10):
            longs = [e for e in bm.edges if e.link_faces and (M @ e.verts[0].co - M @ e.verts[1].co).length > lim]
            if not longs:
                break
            res = bmesh.ops.subdivide_edges(bm, edges=longs, cuts=1, use_grid_fill=False)
            bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
        added += len(bm.faces) - n0
        bm.to_mesh(me)
        bm.free()
    return added


def _model_collection_for(context):
    """The DOA4_<model> collection to export: the one holding the active or
    a selected object, else the only one in the scene."""
    roots = [c for c in bpy.data.collections if c.get('DOA_TPR_FILE')]
    for ob in [context.active_object] + list(context.selected_objects):
        if ob is None:
            continue
        for col in roots:
            if any(o == ob for o in _iter_model_objects(col)):
                return col
    in_scene = [c for c in roots if any(c == x for x in _iter_collection_tree(context.scene.collection))]
    if len(in_scene) == 1:
        return in_scene[0]
    if not in_scene:
        raise ValueError("No imported DOA4 model in this scene.")
    raise ValueError("Several DOA4 models in the scene; select an object of the one to export.")


def _game_bones(arm_obj):
    return [b for b in arm_obj.data.bones if "DOA_HIELAY_INDEX" in b and not b.get("DOA_PHYSICS_NODE")
            and b.get("DOA_SWING_JOINT") is None and not b.get("DOA_BUST")]


def _eye_game_bone(arm_obj, bone):
    """An eye bone the user added (no game index) -> the game bone
    nearest to it when that one is nearer than the head bone (aya01: Bone007 /
    Bone021 sit at the eyes). Before, the eyes went onto Head and never moved."""
    if arm_obj is None or bone is None or "DOA_HIELAY_INDEX" in bone:
        return None
    h = bone.head_local
    gb = [b for b in _game_bones(arm_obj) if b.name != bone.name]
    if not gb:
        return None
    best = min(gb, key=lambda b: (b.head_local - h).length)
    head = next((b for b in gb if b.name.endswith("-Head")), None)
    if head is not None and (head.head_local - h).length <= (best.head_local - h).length:
        return None
    return best.name


def _cloth_fallback_bone(ob, arm_obj):
    """A cloth with no body-bone weights at all (only DOA_CLOTH_PART /
    PIN: Saki's ponytail) hangs on the body bone nearest its pins (else its
    middle). Before, it had no bone, was 'left static' and its faces went into
    an unrelated object."""
    if arm_obj is None or ob is None or ob.type != 'MESH' or not len(ob.data.vertices):
        return None
    pg = ob.vertex_groups.get(CLOTH_PIN_GROUP)
    pts = [ob.matrix_world @ v.co for v in ob.data.vertices
           if pg is not None and any(g.group == pg.index and g.weight >= 0.5 for g in v.groups)]
    if not pts:
        pts = [ob.matrix_world @ v.co for v in ob.data.vertices]
    c = sum(pts, Vector()) / len(pts)
    M = arm_obj.matrix_world
    best, bd = None, None
    for b in _game_bones(arm_obj):
        a_, t_ = M @ b.head_local, M @ b.tail_local
        d = t_ - a_
        f = 0.0 if d.length_squared < 1e-12 else max(0.0, min(1.0, (c - a_).dot(d) / d.length_squared))
        dist = (a_ + d * f - c).length
        if bd is None or dist < bd:
            best, bd = b.name, dist
    return best
