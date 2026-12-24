"""Buttons that make, copy, select and reset chains."""

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty
from mathutils import Vector

from ..exporting.scene import _body_bone, _plain_name, _world_matrix
from ..formats.bones import BONES_NAMES
from ..importing.armature import attach_armature
from .chain_bones import _is_game_bone, _newchain_tail
from .chain_presets import CHAIN_PRESETS, NEWCHAIN_MAX_JOINTS, NEWCHAIN_SETTING_NAMES
from .chain_settings import (
    CLOTH_PRESET_ITEMS, _active_chain, _chain_preset_items, _cloth_preset_vals, _gravity_ui,
    _newchain_like_items, _orig_chain_ui, _orig_chains)
from .model_cat import _doa_part_armature
from .preview import _phys_preview_reset


class DOA_OT_chain_preset(bpy.types.Operator):
    bl_idname = "doa.chain_preset"
    bl_label = "Physics Preset"
    bl_description = ("Give this chain the movement of a chain from the game. The names say which body part and "
                      "costumes it comes from, and how long that chain is")
    bl_options = {'REGISTER', 'UNDO'}

    kind: StringProperty(default='', options={'HIDDEN'})
    chain: IntProperty(default=-1, options={'HIDDEN'})
    preset: EnumProperty(name="Preset", items=_chain_preset_items)

    @classmethod
    def poll(cls, context):
        return _doa_part_armature(context) is not None

    def execute(self, context):
        arm = _doa_part_armature(context)
        got = _active_chain(arm, self.kind, self.chain)
        if got is None:
            return {'CANCELLED'}
        kind, rec, bones = got
        b0 = bones[0]
        vals = next((v for k, _l, v in CHAIN_PRESETS if k == self.preset), None)
        if kind == 'orig':
            if not _orig_chain_ui(arm, bones, rec, reset=vals is None):
                self.report({'ERROR'}, "The model's .cat file was not found")
                return {'CANCELLED'}
        else:
            _gravity_ui(b0)
        for i, n_ in enumerate(NEWCHAIN_SETTING_NAMES):
            if kind == 'new':
                b0["DOA_NEWCHAIN_" + n_.upper()] = -1.0 if vals is None else float(vals[i])
            elif vals is not None and "DOA_ORIGCHAIN_" + n_.upper() in b0:
                b0["DOA_ORIGCHAIN_" + n_.upper()] = float(vals[i])
        _phys_preview_reset(arm)
        return {'FINISHED'}


class DOA_OT_orig_cloth_preset(bpy.types.Operator):
    bl_idname = "doa.orig_cloth_preset"
    bl_label = "Cloth Preset"
    bl_description = "Give this cloth the movement of another cloth in the game. Its collision shapes stay its own"
    bl_options = {'REGISTER', 'UNDO'}

    chain: IntProperty(default=-1, options={'HIDDEN'})
    preset: EnumProperty(name="Preset", items=(("ORIGINAL", "Original", "The values in the file"),)
                         + CLOTH_PRESET_ITEMS[1:])

    @classmethod
    def poll(cls, context):
        return _doa_part_armature(context) is not None

    def execute(self, context):
        arm = _doa_part_armature(context)
        got = _active_chain(arm, 'orig', self.chain)
        if got is None or not _orig_chain_ui(arm, got[2], got[1], reset=self.preset == 'ORIGINAL'):
            self.report({'ERROR'}, "The model's .cat file was not found")
            return {'CANCELLED'}
        if self.preset != 'ORIGINAL':
            for n_, v in _cloth_preset_vals(self.preset).items():
                got[2][0]["DOA_ORIGCHAIN_" + n_.upper()] = float(v)
        return {'FINISHED'}


class DOA_OT_chain_gravity(bpy.types.Operator):
    bl_idname = "doa.chain_gravity"
    bl_label = "Reset Settings"
    bl_description = ("Undo your changes: a new chain goes back to automatic, an original one to the values in "
                      "the file")
    bl_options = {'REGISTER', 'UNDO'}

    kind: StringProperty(default='', options={'HIDDEN'})
    chain: IntProperty(default=-1, options={'HIDDEN'})

    @classmethod
    def poll(cls, context):
        return _doa_part_armature(context) is not None

    def execute(self, context):
        return _chain_reset(context, self.kind, self.chain)


def _chain_reset(context, kind, chain):
    arm = _doa_part_armature(context)
    got = _active_chain(arm, kind, chain)
    if got is None:
        return {'CANCELLED'}
    kind, rec, bones = got
    if kind == 'orig':
        _orig_chain_ui(arm, bones, rec, reset=True)
    else:
        _gravity_ui(bones[0])
        for n_ in NEWCHAIN_SETTING_NAMES:
            bones[0]["DOA_NEWCHAIN_" + n_.upper()] = -1.0
    _phys_preview_reset(arm)
    return {'FINISHED'}


class DOA_OT_chain_from_original(bpy.types.Operator):
    """New physics chains for added hair copied from the game's own
    (ryu01: two more ponytails weighted to the original ponytail chains swung
    round the original's root). Edit Mode on the mesh, select the added
    vertices: for every original chain they are weighted to, a new chain of
    bones is laid through them (joint j at the middle of the selected
    vertices on the original's joint j), set to copy that chain's settings
    and collision shapes, and the selected vertices' weights move onto it."""
    bl_idname = "doa.chain_from_original"
    bl_label = "Chain From Original"
    bl_description = ("For a copied piece of hair, such as a second ponytail. In Edit Mode select the copy, then "
                      "press this: it gets its own bones and moves like the original. Do it once for each copy")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        ob = context.active_object
        return ob is not None and ob.type == 'MESH' and ob.mode == 'EDIT' and ob.find_armature() is not None

    def execute(self, context):
        ob = context.active_object
        arm = ob.find_armature()
        bpy.ops.object.mode_set(mode='OBJECT')
        sel = [v for v in ob.data.vertices if v.select]
        if not sel:
            bpy.ops.object.mode_set(mode='EDIT')
            self.report({'ERROR'}, "Select the added hair's vertices")
            return {'CANCELLED'}
        gname = {g.index: g.name for g in ob.vertex_groups}
        orig = {}
        for b in arm.data.bones:
            if b.get("DOA_SWING_CHAIN") is not None:
                orig[b.name] = (int(b["DOA_SWING_CHAIN"]), int(b.get("DOA_SWING_JOINT", 0)))
            elif b.get("DOA_NEWCHAIN") is not None:
                orig[b.name] = (None, None)
        W = ob.matrix_world
        Ai = arm.matrix_world.inverted()
        # separate pieces of hair (two copied ponytails on the same chains)
        sel_set = {v.index for v in sel}
        par = {i: i for i in sel_set}

        def find(i):
            while par[i] != i:
                par[i] = par[par[i]]
                i = par[i]
            return i
        for e in ob.data.edges:
            a_, b_ = e.vertices
            if a_ in sel_set and b_ in sel_set:
                ra, rb = find(a_), find(b_)
                if ra != rb:
                    par[ra] = rb
        # hair is many separate cards: the selection is ONE piece of hair (run
        # once per copied ponytail)
        island = {i: 0 for i in sel_set}
        pts = {}            # (island, chain) -> joint -> [armature-space points]
        for v in sel:
            best = None
            for g in v.groups:
                n = gname.get(g.group)
                if n in orig and orig[n][0] is not None and g.weight > 0.0 and (best is None or g.weight > best[0]):
                    best = (g.weight, orig[n])
            if best is not None:
                ci, j = best[1]
                pts.setdefault((island[v.index], ci), {}).setdefault(j, []).append(Ai @ (W @ v.co))
        if not pts:
            bpy.ops.object.mode_set(mode='EDIT')
            self.report({'ERROR'}, "The selected vertices are not weighted to any of the costume's own chains")
            return {'CANCELLED'}
        used = [int(b["DOA_NEWCHAIN"]) for b in arm.data.bones if b.get("DOA_NEWCHAIN") is not None]
        next_id = max(used + [0]) + 1
        first_of = {}
        chain_bones = {}
        for b in arm.data.bones:
            if b.get("DOA_SWING_CHAIN") is not None:
                chain_bones.setdefault(int(b["DOA_SWING_CHAIN"]), {})[int(b.get("DOA_SWING_JOINT", 0))] = b
                if int(b.get("DOA_SWING_JOINT", 0)) == 0:
                    first_of[int(b["DOA_SWING_CHAIN"])] = b
        # A duplicate of the imported piece moved / rotated as an object (helAB's
        # side ponytails) carries the original chain's joints along with it - same shape
        # and segment lengths as the original, every joint kept. Before, the joints sat in
        # the middle of the vertices on each original joint: uneven segments the game
        # record evens out (the copy's chain came out bent away from its hair) and joints
        # with no vertex of their own were skipped.
        carry = None
        if "DOA_OBJECT_INDEX" in ob:
            ref = next((o for o in bpy.data.objects if o is not ob and o.type == 'MESH'
                        and o.get("DOA_OBJECT_INDEX") == ob.get("DOA_OBJECT_INDEX")
                        and o.get("DOA_DECL_INDEX") == ob.get("DOA_DECL_INDEX")
                        and o.name == _plain_name(ob.name)), None)
            if ref is not None:
                T = _world_matrix(ob) @ _world_matrix(ref).inverted_safe()
                if max(abs(T[i][j] - (1.0 if i == j else 0.0)) for i in range(4) for j in range(4)) > 1e-5:
                    carry = Ai @ T @ arm.matrix_world
        prev_active = context.view_layer.objects.active
        context.view_layer.objects.active = arm
        bpy.ops.object.mode_set(mode='EDIT')
        eb = arm.data.edit_bones
        made, mapping, ids = [], {}, {}
        for ik in sorted(pts):
            if sum(len(x) for x in pts[ik].values()) < 3:
                continue
            ci = ik[1]
            if carry is not None and chain_bones.get(ci):
                joints = sorted(chain_bones[ci])
                heads = [carry @ chain_bones[ci][j].head_local for j in joints]
            else:
                joints = sorted(pts[ik])
                heads = [sum(pts[ik][j], Vector()) / len(pts[ik][j]) for j in joints]
            parent = first_of.get(ci).parent.name if first_of.get(ci) is not None and first_of[ci].parent else None
            cid = next_id
            next_id += 1
            ids[ik] = cid
            prev = None
            for n_, (j, h) in enumerate(zip(joints, heads)):
                name = "%s_copy%02d_%02d" % (arm.name, cid, n_)
                b = eb.new(name)
                b.head = h
                if n_ + 1 < len(heads):
                    b.tail = heads[n_ + 1]
                elif n_ > 0:
                    b.tail = h + (h - heads[n_ - 1])
                else:
                    b.tail = h + Vector((0.0, 0.0, -0.04))
                if (b.tail - b.head).length < 1e-4:
                    b.tail = b.head + Vector((0.0, 0.0, -0.04))
                if prev is not None:
                    b.parent = prev
                    b.use_connect = False
                elif parent is not None and parent in eb:
                    b.parent = eb[parent]
                prev = b
                mapping[(ik[0], ci, j)] = name
                made.append(name)
        bpy.ops.object.mode_set(mode='OBJECT')
        for ik, cid in ids.items():
            for name in [m for (is_, c_, j_), m in mapping.items() if (is_, c_) == ik]:
                b = arm.data.bones[name]
                n_ = int(name.rsplit("_", 1)[1])
                b["DOA_NEWCHAIN"] = cid
                b["DOA_NEWCHAIN_JOINT"] = n_
                if n_ == 0:
                    b["DOA_NEWCHAIN_LIKE"] = ik[1]
                    _gravity_ui(b)
        # the selected vertices' chain weights move to the new bones
        for name in mapping.values():
            if name not in ob.vertex_groups:
                ob.vertex_groups.new(name=name)
        gi = {g.name: g for g in ob.vertex_groups}
        for v in sel:
            for g in list(v.groups):
                n = gname.get(g.group)
                if n in orig and orig[n][0] is not None:
                    k_ = (island[v.index], orig[n][0], orig[n][1])
                    if k_ in mapping:
                        gi[mapping[k_]].add([v.index], g.weight, 'ADD')
                        gi[n].remove([v.index])
        context.view_layer.objects.active = prev_active
        bpy.ops.object.mode_set(mode='EDIT')
        self.report({'INFO'}, "%d new chain(s), %d bones, copying chain(s) %s" % (
            len(ids), len(made), ", ".join(sorted({str(k_[1]) for k_ in ids}))))
        return {'FINISHED'}


def make_chain_from_mesh(arm, ob, verts, n_bones=4, name=None):
    """A swing chain along the vertices `verts` of `ob` (see the
    changelog). Returns (bone names, chain id)."""
    from mathutils import Vector
    M = ob.matrix_world
    P = np.array([tuple(M @ ob.data.vertices[i].co) for i in verts])
    if len(P) < 4:
        raise ValueError("select more of the part")
    c = P.mean(0)
    _u, _s, vt = np.linalg.svd(P - c, full_matrices=False)
    ax = vt[0]
    t = (P - c) @ ax
    # the body bone it hangs from: the deforming body bone nearest the part
    bodies = [b for b in arm.data.bones if b.name.split('-', 1)[-1] in BONES_NAMES
              and not b.name.startswith(("lo-", "sh-")) and not b.get("DOA_TWIST_BONE")]
    if not bodies:
        raise ValueError("no body bones")
    Wm = arm.matrix_world

    def seg_d(p, b):
        A, B = np.array(Wm @ b.head_local), np.array(Wm @ b.tail_local)
        AB = B - A
        tt = np.clip(((p - A) @ AB) / max(AB @ AB, 1e-12), 0.0, 1.0)
        return np.linalg.norm(A + tt[..., None] * AB - p, axis=-1) if p.ndim > 1 else np.linalg.norm(A + tt * AB - p)
    ends = (P[t <= np.percentile(t, 5)].mean(0), P[t >= np.percentile(t, 95)].mean(0))
    # the body bone the part is weighted to now (a DOAX2 ear: Head) wins
    cnt = {}
    for i in verts:
        for g in ob.data.vertices[i].groups:
            if g.group < len(ob.vertex_groups) and g.weight > 0.5:
                cnt[ob.vertex_groups[g.group].name] = cnt.get(ob.vertex_groups[g.group].name, 0) + 1
    own = [b for b in bodies if b.name == max(cnt, key=cnt.get)] if cnt else []
    best = min(((seg_d(e, b), k, b) for k, e in enumerate(ends) for b in (own or bodies)), key=lambda x: x[0])
    _d, root_end, body = best
    if root_end == 1:
        t = -t
    lo, hi = t.min(), t.max()
    edges = np.linspace(lo, hi, n_bones + 1)
    joints = []
    for k in range(n_bones + 1):
        a_, b_ = edges[max(0, k - 1)], edges[min(n_bones, k + 1)]
        sel = (t >= min(a_, edges[k])) & (t <= max(b_, edges[k]))
        q = P[sel] if sel.any() else P
        w = np.exp(-((t[sel] if sel.any() else t) - edges[k]) ** 2 / max(((hi - lo) / n_bones) ** 2 * 0.25, 1e-12))
        joints.append((q * w[:, None]).sum(0) / max(w.sum(), 1e-12))
    base = name or ("%s_chain" % ob.name.split('-', 1)[-1].replace('*', 'J'))
    prefix = body.name.split('-', 1)[0]
    mode = bpy.context.object.mode if bpy.context.object else 'OBJECT'
    if mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    for o in bpy.context.selected_objects:
        o.select_set(False)
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode='EDIT')
    inv = Wm.inverted()
    names, parent = [], arm.data.edit_bones[body.name]
    for k in range(n_bones):
        nm = "%s-%s%d" % (prefix, base, k)
        j_ = 2
        while nm in arm.data.edit_bones:
            nm = "%s-%s%d_%d" % (prefix, base, k, j_)
            j_ += 1
        eb = arm.data.edit_bones.new(nm)
        eb.head = inv @ Vector(joints[k])
        eb.tail = inv @ Vector(joints[k + 1])
        if (eb.tail - eb.head).length < 1e-4:
            eb.tail = eb.head + Vector((0, 0, 0.01))
        eb.parent = parent
        eb.use_connect = k > 0
        parent = eb
        names.append(nm)
    bpy.ops.object.mode_set(mode='OBJECT')
    # weights: between the two bones around each vertex
    s_ = (t - lo) / max(hi - lo, 1e-12) * n_bones
    groups = [ob.vertex_groups.get(n) or ob.vertex_groups.new(name=n) for n in names]
    for vi, sv in zip(verts, s_):
        v = ob.data.vertices[vi]
        for g in list(v.groups):
            if g.group < len(ob.vertex_groups) and ob.vertex_groups[g.group].name not in names:
                ob.vertex_groups[g.group].remove([vi])
        k = int(min(n_bones - 1, max(0, np.floor(sv - 0.5))))
        f = float(np.clip(sv - 0.5 - k, 0.0, 1.0))
        if k + 1 < n_bones:
            groups[k].add([vi], 1.0 - f, 'REPLACE')
            groups[k + 1].add([vi], f, 'REPLACE')
        else:
            groups[k].add([vi], 1.0, 'REPLACE')
    if not any(m.type == 'ARMATURE' for m in ob.modifiers):
        attach_armature(ob, arm)
    bones = [arm.data.bones[n] for n in names]
    cid = 1 + max([int(b["DOA_NEWCHAIN"]) for b in arm.data.bones if b.get("DOA_NEWCHAIN") is not None], default=0)
    for j, b in enumerate(bones):
        b["DOA_NEWCHAIN"] = cid
        b["DOA_NEWCHAIN_JOINT"] = j
    bones[0]["DOA_NEWCHAIN_LIKE"] = -1
    for n_ in ("GRAVITY", "DAMPING", "FOLLOW", "STIFFNESS"):
        bones[0]["DOA_NEWCHAIN_" + n_] = -1.0
    return names, cid


class DOA_OT_mesh_chain(bpy.types.Operator):
    """The selected part of the mesh (Edit Mode) swings: bones along
    it, weighted to them, made a game swing chain (tails, ears, ribbons)"""
    bl_idname = "doa.mesh_chain"
    bl_label = "Chain From Mesh"
    bl_description = ("For tails, ears and ribbons without bones. In Edit Mode select the part, then press this: "
                      "it gets bones and weights and swings in game")
    bl_options = {'REGISTER', 'UNDO'}
    bones: IntProperty(name="Bones", default=4, min=2, max=8)

    @classmethod
    def poll(cls, context):
        o = context.active_object
        return o is not None and o.type == 'MESH' and o.mode == 'EDIT' and o.find_armature() is not None

    def execute(self, context):
        ob = context.active_object
        bpy.ops.object.mode_set(mode='OBJECT')
        sel = [v.index for v in ob.data.vertices if v.select]
        arm = ob.find_armature()
        try:
            names, cid = make_chain_from_mesh(arm, ob, sel, self.bones)
        except Exception as exc:
            bpy.context.view_layer.objects.active = ob
            bpy.ops.object.mode_set(mode='EDIT')
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        for o in context.selected_objects:
            o.select_set(False)
        ob.select_set(True)
        context.view_layer.objects.active = ob
        self.report({'INFO'}, "Chain %d: %d bones from %s (%d vertices)" % (cid, len(names), names[0], len(sel)))
        return {'FINISHED'}


class DOA_OT_phys_chain(bpy.types.Operator):
    bl_idname = "doa.phys_chain"
    bl_label = "Make Physics Chain"
    bl_description = ("Make the selected bones swing in game. Select one row of bones, each the child of the one "
                      "before. The first must be the child of a body bone. Meshes weighted to them move along")
    bl_options = {'REGISTER', 'UNDO'}

    clear: BoolProperty(default=False, options={'HIDDEN'})
    like: EnumProperty(name="Settings of", items=_newchain_like_items,
                       description="Copy the settings and collision of this chain")
    gravity: FloatProperty(name="Gravity", default=-1.0, min=-1.0, soft_max=0.05, precision=4,
                           description="How strongly it is pulled down. -1 = as the copied chain")
    damping: FloatProperty(name="Damping", default=-1.0, min=-1.0, max=1.0,
                           description="Higher = it swings longer. -1 = as the copied chain")
    follow: FloatProperty(name="Follow", default=-1.0, min=-1.0, soft_max=1.0,
                          description="How far it stays behind when the body moves. -1 = as the copied chain")
    stiffness: FloatProperty(name="Stiffness", default=-1.0, min=-1.0, soft_max=1.0,
                             description="How strongly it goes back to its modelled shape. -1 = as the copied chain")

    @classmethod
    def poll(cls, context):
        ob = context.active_object
        return ob is not None and ob.type == 'ARMATURE'

    def execute(self, context):
        arm = context.active_object
        mode = arm.mode
        if mode == 'POSE':
            names = [pb.name for pb in (context.selected_pose_bones or []) if pb.id_data == arm]
        elif mode == 'EDIT':
            names = [eb.name for eb in (context.selected_editable_bones or [])]
        else:
            # Blender 5 keeps the selection on the pose bones
            names = [pb.name for pb in arm.pose.bones if getattr(pb, 'select', getattr(pb.bone, 'select', False))]
        if mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        try:
            return self._run(arm, [arm.data.bones[n] for n in names if n in arm.data.bones])
        finally:
            if mode != 'OBJECT':
                bpy.ops.object.mode_set(mode=mode)

    def _run(self, arm, bones):
        if not bones:
            self.report({'ERROR'}, "Select the chain's bones (Pose or Edit Mode)")
            return {'CANCELLED'}
        if self.clear:
            ids = {int(b["DOA_NEWCHAIN"]) for b in bones if b.get("DOA_NEWCHAIN") is not None}
            for b in arm.data.bones:
                if b.get("DOA_NEWCHAIN") is not None and int(b["DOA_NEWCHAIN"]) in ids:
                    for k in [k for k in b.keys() if k.startswith("DOA_NEWCHAIN")]:
                        del b[k]
            self.report({'INFO'}, "Cleared %d physics chain(s)" % len(ids))
            return {'FINISHED'}
        bones.sort(key=lambda b: len(b.parent_recursive))
        # Several separate strands selected (both wings): a chain each
        names = {b.name for b in bones}
        roots = [b for b in bones if b.parent is None or b.parent.name not in names]
        if len(roots) > 1:
            done = []
            for r_ in [b.name for b in roots]:
                line = [arm.data.bones[b.name] for b in bones
                        if b.name == r_ or any(p.name == r_ for p in b.parent_recursive)]
                if self._run(arm, line) != {'FINISHED'}:
                    return {'FINISHED'} if done else {'CANCELLED'}
                done.append(r_)
            self.report({'INFO'}, "%d physics chains made (%s) - weight a mesh to them and export"
                        % (len(done), ", ".join(done)))
            return {'FINISHED'}
        # The bones below the last selected one come along (one
        # click on a chain's first bone makes the whole chain)
        bones += [b for b in _newchain_tail(bones[-1], {b.name for b in bones}) if b not in bones]
        for a, b in zip(bones, bones[1:]):
            if b.parent != a:
                self.report({'ERROR'}, "%s is not the child of %s: select one parent-to-child chain" % (b.name, a.name))
                return {'CANCELLED'}
        game = [b.name for b in bones if _is_game_bone(b)]
        if game:
            self.report({'ERROR'}, "%s is one of the game's bones: add new bones for the chain" % game[0])
            return {'CANCELLED'}
        body = _body_bone(arm, bones[0].parent.name) if bones[0].parent else None
        if body is None:
            self.report({'ERROR'}, "Parent %s to a body bone (e.g. ...-Hips or the hair's ...-Head)" % bones[0].name)
            return {'CANCELLED'}
        if len(bones) > NEWCHAIN_MAX_JOINTS:
            self.report({'ERROR'}, "%d bones: the game moves up to %d per chain" % (len(bones), NEWCHAIN_MAX_JOINTS))
            return {'CANCELLED'}
        old = {int(b["DOA_NEWCHAIN"]) for b in bones if b.get("DOA_NEWCHAIN") is not None}
        for b in arm.data.bones:          # re-making a chain replaces it
            if b.get("DOA_NEWCHAIN") is not None and int(b["DOA_NEWCHAIN"]) in old:
                for k in [k for k in b.keys() if k.startswith("DOA_NEWCHAIN")]:
                    del b[k]
        cid = 1 + max([int(b["DOA_NEWCHAIN"]) for b in arm.data.bones if b.get("DOA_NEWCHAIN") is not None],
                      default=0)
        for j, b in enumerate(bones):
            b["DOA_NEWCHAIN"] = cid
            b["DOA_NEWCHAIN_JOINT"] = j
        b0 = bones[0]
        b0["DOA_NEWCHAIN_LIKE"] = int(self.like)
        for n_ in ("gravity", "damping", "follow", "stiffness"):
            b0["DOA_NEWCHAIN_" + n_.upper()] = float(getattr(self, n_))
        _gravity_ui(b0)
        self.report({'INFO'}, "Physics chain %d: %d bones on %s - weight a mesh to them and export"
                    % (cid, len(bones), body))
        return {'FINISHED'}


def _chain_mesh_names(arm, bones):
    """The meshes weighted to a chain's bones."""
    names = {b.name for b in bones}
    return sorted({o.name for o in bpy.data.objects if o.type == 'MESH' and o.find_armature() is arm
                   and any(o.vertex_groups.get(n) is not None for n in names)})


class DOA_OT_select_chain(bpy.types.Operator):
    """Select this chain's bones (Pose Mode) to see which one it is"""
    bl_idname = "doa.select_chain"
    bl_label = "Select Chain"
    bl_description = "Select this one and show its settings below"
    bl_options = {'REGISTER', 'UNDO'}

    kind: StringProperty(default='orig', options={'HIDDEN'})
    chain: IntProperty(default=0, options={'HIDDEN'})

    def execute(self, context):
        arm = _doa_part_armature(context)
        if arm is None:
            return {'CANCELLED'}
        got = _active_chain(arm, self.kind, self.chain) if self.chain >= 0 else None
        if got is None:
            return {'CANCELLED'}
        bones = got[2]
        if self.kind == 'orig':
            _orig_chain_ui(arm, bones, got[1])
        try:
            if context.view_layer.objects.active is not arm:
                if context.mode != 'OBJECT':
                    bpy.ops.object.mode_set(mode='OBJECT')
                for o in context.selected_objects:
                    o.select_set(False)
                arm.select_set(True)
                context.view_layer.objects.active = arm
            if arm.mode != 'POSE':
                bpy.ops.object.mode_set(mode='POSE')
        except RuntimeError:
            pass
        if arm.hide_get():
            arm.hide_set(False)
        def _sel(b, v):            # Blender 4.x: Bone.select; 5.x: PoseBone.select
            tgt = b if hasattr(b, "select") else arm.pose.bones.get(b.name)
            if tgt is not None:
                for k in ("select", "select_head", "select_tail"):
                    if hasattr(tgt, k):
                        setattr(tgt, k, v)
        for b in arm.data.bones:
            _sel(b, False)
        for b in bones:
            _sel(b, True)
            if getattr(b, "hide", False):
                b.hide = False
        arm.data.bones.active = bones[0]
        if self.kind == 'orig' and _orig_chains(arm)[got[1]][0] == 'cloth':
            return {'FINISHED'}
        self.report({'INFO'}, "%s chain %d: %s (mesh %s)" % ("original" if self.kind == 'orig' else "new",
                                                            _orig_chains(arm)[got[1]][1] if self.kind == 'orig' else self.chain,
                                                            ", ".join(b.name for b in bones),
                                                            ", ".join(_chain_mesh_names(arm, bones)) or "none"))
        return {'FINISHED'}
