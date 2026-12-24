"""Making face and hand shape keys from a model's own bones."""

import os
import re

import bpy
import numpy as np
from bpy.props import EnumProperty, StringProperty
from mathutils import Matrix, Quaternion, Vector

from ..exporting.originals import _source_tpr_bytes
from ..exporting.scene import _file_pieces, _iter_model_objects, _world_matrix
from .morphs import _mpp_labels
from ..formats.cat_morphs import mpp_decode_entry, parse_cat_mpv_mpp
from ..formats.vertex import _game_to_blender_axes
from ..physics.model_cat import _model_cat
from ..ui.settings import _model_collection_for_safe


# ---------------------------------------------------------------------------
# Shape keys for models that have none (faces / hands rigged with
# bones in their own game). The game's own shapes (the model's original .tpr +
# .cat) say how the fingers, lids and lips move; the mesh's bones are posed
# like them and the pose is stored as the shape key the game plays.
_SK_PARTS = (('eyes', "Eyes", "Eyes - "), ('mouth', "Mouth", "Mouth - "),
             ('rhand', "Right Hand", "Right hand - "), ('lhand', "Left Hand", "Left hand - "))
_SK_REF = {}
_SK_NAMES = {'eyes': r"lid|blink|brow", 'mouth': r"lip|jaw|mouth|cheek|chin|smile|teeth_?low|tongue",
             'hand': r"thumb|index|middle|ring|pinky|little|finger|knuckle|digit|metacarp"}
_SK_BODY = r"neck|spine|chest|should|clav|head$|root|hips|pelvis|arm|elbow|wrist"


def _sk_rows(col):
    """{part: [key name]} of the shapes the model's .cat plays."""
    cat = _model_cat(col)
    if not cat or not os.path.isfile(cat):
        return {}
    k = ('rows', cat, os.path.getmtime(cat))
    if k not in _SK_REF:
        lab = _mpp_labels(cat, str(col.get("DOA_CLEAN_NAME", "") or col.get("DOA_MODEL_NAME", "") or ""))
        _SK_REF[k] = {p: [v for _t, v in sorted(lab.items()) if v.startswith(pre)] for p, _n, pre in _SK_PARTS}
    return _SK_REF[k]


def _sk_reference(col, part):
    """(rest points, {key name: moved points}) of one part, world space, from
    the files the model was imported from."""
    cat = _model_cat(col)
    src = str(col.get("DOA_TPR_FILE", "") or "")
    k = ('ref', cat, os.path.getmtime(cat), part)
    if k in _SK_REF:
        return _SK_REF[k]
    raw = bytes(_source_tpr_bytes(col, src)[0])
    model = str(col.get("DOA_CLEAN_NAME", "") or col.get("DOA_MODEL_NAME", "") or "")
    arm = next((o for o in _iter_model_objects(col) if o.type == 'ARMATURE'), None)
    pieces = _file_pieces(raw, 0x0C, cat, model, arm)
    labels = _mpp_labels(cat, model)
    pre = next(p_[2] for p_ in _SK_PARTS if p_[0] == part)
    for e in parse_cat_mpv_mpp(cat):
        tag = int(e['tag_offset'])
        names = {b: n for (t, b), n in labels.items() if t == tag}
        if not any(n.startswith(pre) for n in names.values()):
            continue
        dec = mpp_decode_entry(e)
        if not dec:
            continue
        pl = [pieces.get((int(dec['obj']), int(g[0][0]))) for g in dec['groups']]
        ok = [i for i, p in enumerate(pl) if p is not None and p.get('placement') is not None]
        world = lambda t: np.array([tuple(pl[i]['placement'] @ Vector(_game_to_blender_axes(*map(float, t[i]))))
                                    for i in ok])
        tg = dec['targets']
        out = (world(tg[0]), {n: world(tg[b - 1]) for b, n in sorted(names.items()) if b - 1 < len(tg)})
        _SK_REF[k] = out
        return out
    raise ValueError("no %s shapes in %s" % (pre[:-3].lower(), os.path.basename(cat)))


def _sk_tree(pts):
    from mathutils.kdtree import KDTree
    kd = KDTree(len(pts))
    for i, p in enumerate(pts):
        kd.insert(p, i)
    kd.balance()
    return kd


def _sk_verts(ob):
    n = len(ob.data.vertices)
    co = np.empty(n * 3)
    ob.data.vertices.foreach_get("co", co)
    M = np.array(_world_matrix(ob))
    return co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]


def _sk_bones(ob, part, rest):
    """[(bone, centre, vertex weights)] of the mesh's own finger / face bones
    in the part's area, parents first. Body bones, physics bones and the bone
    all of them hang on (the hand, the head) are left out."""
    arm = ob.find_armature()
    if arm is None:
        return None, []
    P = _sk_verts(ob)
    W = {}
    gn = {g.index: g.name for g in ob.vertex_groups}
    for v in ob.data.vertices:
        for g in v.groups:
            if g.weight > 0.01 and g.group in gn:
                W.setdefault(gn[g.group], []).append((v.index, g.weight))
    size = float(np.max(rest.max(0) - rest.min(0)))
    lo, hi = rest.min(0) - 0.25 * size, rest.max(0) + 0.25 * size
    cand = {}
    for name, l_ in W.items():
        b = arm.data.bones.get(name)
        if (b is None or "DOA_HIELAY_INDEX" in b or b.get("DOA_PHYSICS_NODE") or b.get("DOA_SWING_JOINT") is not None
                or b.get("DOA_NEWCHAIN") is not None or b.get("DOA_CLOTH_NODE") is not None or b.get("DOA_BUST")):
            continue
        ids, w = np.array([i for i, _w in l_]), np.array([w_ for _i, w_ in l_])
        c = (P[ids] * (w ** 2)[:, None]).sum(0) / (w ** 2).sum()
        cand[name] = (b, c, ids, w)
    # by name where the rig names them (Kaycee's lids sit 10 cm higher than
    # the game's, her head is bigger), else by place
    rx = _SK_NAMES['hand' if part in ('rhand', 'lhand') else part]
    reach = 0.25 if part in ('eyes', 'mouth') else 0.25 * size
    ok = lambda c, r: (c >= rest.min(0) - r).all() and (c <= rest.max(0) + r).all()
    named = {n: t for n, t in cand.items() if re.search(rx, n, re.I) and ok(t[1], reach)}
    other = r"|".join(v for k_, v in _SK_NAMES.items() if v != rx)
    if part in ('rhand', 'lhand'):
        named = {n: t for n, t in named.items() if (t[1][0] > 0) == (rest[:, 0].mean() > 0)}
    cand = named or {n: t for n, t in cand.items() if (t[1] >= lo).all() and (t[1] <= hi).all()
                     and not re.search(_SK_BODY + "|" + other, n, re.I)}
    up = lambda b: [p.name for p in b.parent_recursive]
    if len(cand) > 1 and not named:
        root = [n for n in cand if all(n == m or n in up(cand[m][0]) for m in cand)]
        for n in root:
            del cand[n]
    if part in ('rhand', 'lhand'):
        for n in [n for n in cand if re.search(r"hand|wrist|palm|forearm|elbow|lowerarm", n, re.I)
                  and any(n in up(cand[m][0]) for m in cand)]:
            del cand[n]
    else:       # eyeballs are pieces of their own in the game
        for n in [n for n in cand if re.search(r"eye_?ball|_eye$|^eye_?[lr]?$|pupil|iris", n, re.I)]:
            del cand[n]
    return arm, sorted(cand.values(), key=lambda t: len(t[0].parent_recursive))


def _sk_face_scale(ob, col):
    """How big the game's face is next to the mesh's: the lids' distance."""
    try:
        rest, keys = _sk_reference(col, 'eyes')
        _arm, bones = _sk_bones(ob, 'eyes', rest)
        _f, s = _sk_align(ob, 'eyes', bones, rest, keys)
        return float(s[0])
    except Exception:
        return 1.0


def _sk_align(ob, part, bones, rest, keys, face=1.0):
    """p -> the same spot on the game's own hand / face (offset + scale), and
    the scale. From the lids and the mouth where the bones name them, else the
    size of the moving area."""
    move = np.zeros(len(rest))
    for t in keys.values():
        move = np.maximum(move, np.linalg.norm(t - rest, axis=1))
    P = _sk_verts(ob)
    if part in ('rhand', 'lhand'):
        # the finger vertices laid onto the game's hand (nearest points, the
        # same turn / size / offset for all): it does not matter how much of
        # the hand the bones cover
        sel = np.unique(np.concatenate([ids for _b, _c, ids, _w in bones]))
        a = P[sel[::max(1, len(sel) // 600)]]
        kd = _sk_tree(rest)
        S, Rm, T = 1.0, np.eye(3), np.zeros(3)
        for _ in range(25):
            q = a @ Rm.T * S + T
            hit = [kd.find(p) for p in q]
            d = np.array([h[2] for h in hit])
            k = d <= np.quantile(d, 0.8) + 1e-9
            x, y = a[k], rest[[h[1] for h in hit]][k]
            cx, cy = x.mean(0), y.mean(0)
            U, sv, Vt = np.linalg.svd((x - cx).T @ (y - cy))
            f = np.array([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
            Rm = Vt.T @ np.diag(f) @ U.T
            S = float(np.clip((sv * f).sum() / max(((x - cx) ** 2).sum(), 1e-12), 0.6, 1.6))
            T = cy - cx @ Rm.T * S
        return (lambda p: p @ Rm.T * S + T), (S, Rm)
    rx = r"lid|blink" if part == 'eyes' else r"lip|mouth|jaw"
    cs = [c for b, c, _i, _w in bones if re.search(rx, b.name, re.I)]
    w = move ** 2
    if not cs or w.sum() <= 0:
        return (lambda p: p), np.ones(3)
    mid = lambda q, w_: (q * w_[:, None]).sum(0) / max(w_.sum(), 1e-12)
    if part == 'eyes':
        L, R = [c for c in cs if c[0] > 0.004], [c for c in cs if c[0] < -0.004]
        rl, rr = rest[:, 0] > 0.004, rest[:, 0] < -0.004
        if L and R and w[rl].sum() > 0 and w[rr].sum() > 0:
            ml, mr, gl, gr = np.mean(L, 0), np.mean(R, 0), mid(rest[rl], w[rl]), mid(rest[rr], w[rr])
            s = float(np.clip((gl[0] - gr[0]) / max(ml[0] - mr[0], 1e-4), 0.3, 2.0))
            ca, cb = (ml + mr) / 2, (gl + gr) / 2
            return (lambda p: (p - ca) * s + cb), np.full(3, s)
    ca, cb = np.mean(cs, 0), mid(rest, w)
    return (lambda p: (p - ca) * face + cb), np.full(3, face)


def _sk_pose(ob, arm, part, bones, rest, keys, key, strength=1.0, face=1.0):
    """Poses the bones as the game's shape `key`. Returns how many moved."""
    fit, scale = _sk_align(ob, part, bones, rest, keys, face)
    tgt = keys[key]
    D = tgt - rest
    Wm = arm.matrix_world
    Wi = Wm.inverted()
    heads = {b.name: np.array(Wm @ b.head_local) for b, _c, _i, _w in bones}
    kd = V = None
    delta, moved = {}, 0              # bone -> world matrix applied to its rest place
    for b, c, _ids, _w in bones:
        par = next((p.name for p in b.parent_recursive if p.name in delta), None)
        base = delta[par] if par else Matrix.Identity(4)
        if part in ('rhand', 'lhand'):
            # the bone's own vertices where the game's shape takes them
            h = heads[b.name]
            S, Rm = scale
            if kd is None:
                kd, V = _sk_tree(rest), _sk_verts(ob)
            k = _w > 0.5 * _w.max()
            q0 = fit(V[_ids[k]])
            w = _w[k]
            q1 = np.empty_like(q0)
            for i, p in enumerate(q0):
                near = kd.find_n(p, 4)
                g = np.array([1.0 / (n[2] + 5e-4) ** 2 for n in near])
                q1[i] = p + (D[[n[1] for n in near]] * g[:, None]).sum(0) / g.sum()
            if len(q0) < 3:
                delta[b.name] = base
                continue
            p0, p1 = (q0 * w[:, None]).sum(0) / w.sum(), (q1 * w[:, None]).sum(0) / w.sum()
            U, _S, Vt = np.linalg.svd(((q0 - p0) * w[:, None]).T @ (q1 - p1))
            R = Vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
            R = Rm.T @ R @ Rm
            q = Matrix(R.tolist()).to_quaternion()
            if q.w < 0:
                q.negate()
            q = Quaternion((1, 0, 0, 0)).slerp(q, strength) if strength <= 1.0 else Quaternion(q.axis, q.angle * strength)
            at = base @ Vector(h)     # the joint stays on its parent
            M = Matrix.Translation(at) @ q.to_matrix().to_4x4() @ Matrix.Translation(-Vector(h))
            moved += q.angle > 0.01
        else:
            d = np.linalg.norm(rest - fit(c), axis=1)
            sg = 0.008
            if d.min() > 0.03:
                delta[b.name] = base
                continue
            g = np.exp(-0.5 * (d / max(sg, d.min())) ** 2)
            if re.search(r"lid|blink|jaw|lower", b.name, re.I) and not re.search(r"lid.*low|low.*lid", b.name, re.I):
                # a lid / jaw bone carries the whole lid / jaw: its moving edge counts
                g = g * np.linalg.norm(D, axis=1) ** 2 + 1e-12 * g
            v = (D * g[:, None]).sum(0) / max(g.sum(), 1e-20) / scale * strength
            M = Matrix.Translation(Vector(v))
            moved += float(np.linalg.norm(v)) > 2e-4
        delta[b.name] = M
    want = {n: Wi @ M @ Wm @ arm.data.bones[n].matrix_local for n, M in delta.items()}
    for b, _c, _i, _w in bones:
        chain = [p for p in b.parent_recursive]
        par = chain[0] if chain else None
        top = next((p for p in chain if p.name in want), None)
        own = b.matrix_local
        if top is not None:           # bones between (not posed) follow their posed ancestor
            own = want[top.name] @ top.matrix_local.inverted() @ own
        arm.pose.bones[b.name].matrix_basis = own.inverted() @ want[b.name]
        _ = par
    return moved


def _sk_clear_pose(arm, bones):
    for b, _c, _i, _w in bones:
        arm.pose.bones[b.name].matrix_basis = Matrix.Identity(4)


def _sk_store(context, ob, arm, bones, name):
    """The bones' pose as shape key `name` (made or replaced); weights and the
    mesh itself are not touched. Returns the largest movement in metres."""
    keep = {pb.name: pb.matrix_basis.copy() for pb in arm.pose.bones}
    mine = {b.name for b, _c, _i, _w in bones}
    mods = [(m, m.show_viewport) for m in ob.modifiers if m.type != 'ARMATURE']
    vals = [(k, k.value) for k in ob.data.shape_keys.key_blocks] if ob.data.shape_keys else []
    only, mode = ob.show_only_shape_key, arm.data.pose_position
    try:
        for m, _s in mods:
            m.show_viewport = False
        for k, _v in vals:
            k.value = 0.0
        ob.show_only_shape_key = False
        arm.data.pose_position = 'POSE'
        co = []
        for posed in (True, False):
            for pb in arm.pose.bones:
                pb.matrix_basis = keep[pb.name] if posed and pb.name in mine else Matrix.Identity(4)
            context.view_layer.update()
            ev = ob.evaluated_get(context.evaluated_depsgraph_get()).data
            a = np.empty(len(ev.vertices) * 3)
            ev.vertices.foreach_get("co", a)
            co.append(a.reshape(-1, 3))
    finally:
        for pb in arm.pose.bones:
            pb.matrix_basis = keep[pb.name]
        for m, s_ in mods:
            m.show_viewport = s_
        for k, v_ in vals:
            k.value = v_
        ob.show_only_shape_key, arm.data.pose_position = only, mode
    return _sk_write(ob, name, co[0] - co[1])


def _sk_write(ob, name, d):
    d = np.where(np.linalg.norm(d, axis=1, keepdims=True) > 1e-5, d, 0.0)
    if ob.data.shape_keys is None:
        ob.shape_key_add(name="Basis", from_mix=False)
    kb = ob.data.shape_keys.key_blocks.get(name)
    if kb is None:
        kb = ob.shape_key_add(name=name, from_mix=False)
        kb.value = 0.0
    a = np.empty(len(d) * 3)
    ob.data.shape_keys.reference_key.data.foreach_get("co", a)
    kb.data.foreach_set("co", (a.reshape(-1, 3) + d).ravel())
    ob.data.update()
    return float(np.linalg.norm(d, axis=1).max()) if len(d) else 0.0


def _sk_transfer(ob, rest, tgt, strength=1.0):
    """No bones: every vertex moves like the game's points next to it (only
    right where the two hands / faces lie on each other). Object-space moves,
    and the median distance to the game's surface."""
    P = _sk_verts(ob)
    kd = _sk_tree(rest)
    lo, hi = rest.min(0) - 0.02, rest.max(0) + 0.02
    out, dist = np.zeros_like(P), []
    D = tgt - rest
    for i in np.nonzero(((P >= lo) & (P <= hi)).all(1))[0]:
        near = kd.find_n(P[i], 6)
        d0 = near[0][2]
        dist.append(d0)
        if d0 > 0.02:
            continue
        w = np.array([1.0 / (n[2] + 5e-4) ** 2 for n in near])
        out[i] = (D[[n[1] for n in near]] * w[:, None]).sum(0) / w.sum() * min(1.0, (0.02 - d0) / 0.01)
    Mi = np.array(_world_matrix(ob).to_3x3().inverted())
    return out @ Mi.T * strength, (float(np.median(dist)) if dist else 1.0)


class DOA_OT_shape_make(bpy.types.Operator):
    """Shape keys of a rigged face / hand (see above _SK_PARTS)"""
    bl_idname = "doa.shape_make"
    bl_label = "Make Shape Keys"
    bl_description = "Make the shape keys the game uses for faces and hands from the model's own bones"
    bl_options = {'REGISTER', 'UNDO'}
    action: EnumProperty(items=(
        ('ALL', "Make All", "Pose the mesh's finger / face bones like every shape of the game and store each one"),
        ('MISSING', "Make Missing", "Only the shapes the mesh does not have yet"),
        ('POSE', "Pose", "Pose the bones like this shape of the game - correct it in Pose Mode, then store it"),
        ('STORE', "Store", "Store the bones' pose as this shape key"),
        ('COPY', "Copy Active Key", "Copy the mesh's active shape key (its own blink, for example) to this shape"),
        ('FOLD', "Give Weights To The Hand / Head",
         "When the shapes are done: the finger / face bones' weights go to the bone they hang on (the game has no "
         "such bones)")))
    part: StringProperty(default="")
    key: StringProperty(default="")

    @classmethod
    def description(cls, context, p):
        return next(i[2] for i in (
            ('ALL', "", "Pose the mesh's finger / face bones like every shape of the game and store each one "
                        "(replaces the ones it has). Without such bones the moves are copied from the game's mesh"),
            ('MISSING', "", "Like Make All, only the shapes the mesh does not have yet"),
            ('POSE', "", "Pose the bones like this shape of the game. Correct it in Pose Mode, then store it"),
            ('STORE', "", "Store the pose the bones have now as this shape key"),
            ('COPY', "", "Copy the mesh's active shape key (its own blink, for example) to this shape"),
            ('FOLD', "", "Last step: the finger / face bones' weights go to the bone they hang on (hand, head); "
                         "the game has no such bones")) if i[0] == p.action)

    @classmethod
    def poll(cls, context):
        return _sk_mesh(context) is not None

    def execute(self, context):
        ob = _sk_mesh(context)
        col = _model_collection_for_safe(context)
        part = self.part or context.scene.doa_sk_part
        if col is None:
            self.report({'ERROR'}, "Import the DOA4 model these shapes are for first")
            return {'CANCELLED'}
        act = context.active_object
        mode = act.mode if act is not None else 'OBJECT'
        if self.action == 'COPY':
            kb = ob.active_shape_key
            if kb is None or kb == ob.data.shape_keys.reference_key or kb.name == self.key:
                self.report({'ERROR'}, "Pick the shape key to copy in the mesh's shape key list first")
                return {'CANCELLED'}
            a, b = (np.empty(len(ob.data.vertices) * 3) for _ in range(2))
            kb.data.foreach_get("co", a)
            ob.data.shape_keys.reference_key.data.foreach_get("co", b)
            nm = kb.name
            _sk_write(ob, self.key, (a - b).reshape(-1, 3))
            self.report({'INFO'}, "%s copied to %s" % (nm, self.key))
            return {'FINISHED'}
        try:
            rest, keys = _sk_reference(col, part)
        except Exception as exc:
            self.report({'ERROR'}, "Game shapes not read: %s" % exc)
            return {'CANCELLED'}
        arm, bones = _sk_bones(ob, part, rest)
        st = context.scene.doa_sk_strength
        face = _sk_face_scale(ob, col) if part == 'mouth' and bones else 1.0
        if mode == 'EDIT':
            bpy.ops.object.mode_set(mode='OBJECT')
        if self.action in ('ALL', 'MISSING'):
            have = ob.data.shape_keys.key_blocks if ob.data.shape_keys else {}
            names = [k for k in keys if self.action == 'ALL' or k not in have]
            most, far = 0.0, 0.0
            for k in names:
                if bones:
                    _sk_clear_pose(arm, bones)
                    _sk_pose(ob, arm, part, bones, rest, keys, k, st, face)
                    most = max(most, _sk_store(context, ob, arm, bones, k))
                else:
                    d, far = _sk_transfer(ob, rest, keys[k], st)
                    most = max(most, _sk_write(ob, k, d))
            if bones:
                _sk_clear_pose(arm, bones)
            how = "%d bones" % len(bones) if bones else "no finger / face bones: moves copied from the game's mesh"
            if not bones and far > 0.01:
                self.report({'WARNING'}, "%d shape keys, but the mesh lies %.1f cm from the game's: line it up with the "
                            "model first" % (len(names), far * 100))
            elif names and most < 1e-4:
                self.report({'WARNING'}, "Nothing moved (%s): is the mesh lined up with the model?" % how)
            else:
                self.report({'INFO'}, "%d shape keys (%s). Check them, correct with Pose / Store" % (len(names), how))
            return {'FINISHED'}
        if not bones:
            self.report({'ERROR'}, "%s has no finger / face bones here - use Make All" % ob.name)
            return {'CANCELLED'}
        if self.action == 'POSE':
            if ob.data.shape_keys is not None:
                for k in ob.data.shape_keys.key_blocks:
                    k.value = 0.0         # else the stored shape adds to the pose
            arm.data.pose_position = 'POSE'
            _sk_clear_pose(arm, bones)
            n = _sk_pose(ob, arm, part, bones, rest, keys, self.key, st, face)
            self.report({'INFO'}, "%s: %d of %d bones posed" % (self.key, n, len(bones)))
        elif self.action == 'STORE':
            d = _sk_store(context, ob, arm, bones, self.key)
            _sk_clear_pose(arm, bones)
            ob.active_shape_key_index = ob.data.shape_keys.key_blocks.find(self.key)
            self.report({'INFO'}, "%s stored (moves up to %.1f cm)" % (self.key, d * 100))
        else:
            _sk_clear_pose(arm, bones)
            mine = {b.name for b, _c, _i, _w in bones}
            n = 0
            for b, _c, ids, w in bones:
                up = next((p.name for p in b.parent_recursive if p.name not in mine), None)
                if up is None:
                    continue
                to = ob.vertex_groups.get(up) or ob.vertex_groups.new(name=up)
                for i, w_ in zip(ids, w):
                    to.add([int(i)], float(w_), 'ADD')
                ob.vertex_groups.remove(ob.vertex_groups[b.name])
                n += 1
            self.report({'INFO'}, "%d finger / face bones folded" % n)
        return {'FINISHED'}


def _sk_mesh(context):
    """The mesh to work on: the active one, or (posing) the selected / only
    one on the active armature."""
    o = context.active_object
    if o is not None and o.type == 'MESH':
        return o
    if o is not None and o.type == 'ARMATURE':
        ms = [x for x in context.scene.objects if x.type == 'MESH' and x.find_armature() == o]
        return next((x for x in ms if x.select_get()), None) or (ms[0] if len(ms) == 1 else None)
    return None
