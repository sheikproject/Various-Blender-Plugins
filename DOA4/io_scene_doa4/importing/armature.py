"""Building the armature of an imported model."""

import bpy
import numpy as np
from mathutils import Vector

from ..formats.bones import BONES_NAMES, BONES_UNCONNECTED, END_BONES


def _mesh_components(me):
    """Connected-component id per vertex (union-find over mesh edges)."""
    n = len(me.vertices)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    ne = len(me.edges)
    if ne:
        ev = np.empty(ne * 2, dtype=np.int32)
        me.edges.foreach_get("vertices", ev)
        for a, b in ev.reshape(-1, 2):
            ra, rb = find(int(a)), find(int(b))
            if ra != rb:
                parent[ra] = rb
    return np.array([find(i) for i in range(n)], dtype=np.int64)


def _rebuild_bone_tails(arm_data):
    """Aim every non-physics bone tail sensibly (edit mode). See v3.18.1."""
    eb = arm_data.edit_bones
    real = [b for b in eb if not b.get("DOA_PHYSICS_NODE")]
    MIN_LEN = 0.01
    for b in real:
        b.use_connect = False
    for b in real:
        kids = [c for c in b.children if not c.get("DOA_PHYSICS_NODE")
                and (c.head - b.head).length > 1e-3]
        pdir = None
        if b.parent is not None and (b.head - b.parent.head).length > 1e-4:
            pdir = (b.head - b.parent.head).normalized()
        chosen = None
        if kids:
            if pdir is not None:
                chosen = max(kids, key=lambda c: (c.head - b.head).normalized().dot(pdir))
            else:
                chosen = max(kids, key=lambda c: (c.head - b.head).length)
        if chosen is not None:
            b.tail = chosen.head.copy()
            b["DOA_TAIL_CHILD"] = chosen.name
            continue
        # leaf (or all children coincide with the head)
        cur = b.tail - b.head
        if cur.length >= MIN_LEN and b.get("DOA_TAIL_FROM_TABLE"):
            continue
        if pdir is not None:
            b.tail = b.head + pdir * max(MIN_LEN, min(0.05, (b.head - b.parent.head).length * 0.4))
        elif cur.length < MIN_LEN:
            b.tail = b.head + Vector((0, 0, 0.05))
    for b in real:
        ch = b.get("DOA_TAIL_CHILD")
        if ch and ch in eb and (eb[ch].head - b.tail).length < 1e-6 and eb[ch].parent == b:
            eb[ch].use_connect = True


def _assign_bone_collections(arm_obj):
    """Physics nodes / LOD bones into their own collections (Blender 4.0+)."""
    arm = arm_obj.data
    if not hasattr(arm, "collections"):
        return
    def coll(n, visible=True):
        c = arm.collections.get(n) or arm.collections.new(n)
        c.is_visible = visible
        return c
    for b in arm.bones:
        if b.get("DOA_PHYSICS_NODE"):
            coll("Physics nodes", False).assign(b)
        elif b.get("DOA_SWING_JOINT") is not None:
            coll("Swing chains").assign(b)
        elif b.name.startswith("lo-"):
            coll("Low poly").assign(b)
        elif b.name.startswith("sh-"):
            coll("Shadow").assign(b)
        else:
            coll("Main").assign(b)


def _attach_extra_part(arm_obj, cleanname, hie_lays, hieidx_to_bonename):
    """Extra parts (helAA, kasAA, ...: heads, hair) sit on the costume's
    skeleton: a slotted Hie root goes where the costume's bone of the same
    slot and tier is (DOA4 Decomp costumes.md / chr_viewer pose_node -
    helAA's head root is modelled at the origin and only reaches the neck
    this way; ayaAA's root carries the offset already). Needs the costume
    (e.g. hel00) imported first; moves the part's bones and meshes."""
    import re
    if not re.fullmatch(r"[a-z]{3}[A-Z]{2}", cleanname):
        return
    costume = next((o for o in bpy.data.objects if o.type == "ARMATURE" and o is not arm_obj
                    and re.fullmatch(re.escape(cleanname[:3]) + r"\d\d", o.name.split(".")[0])), None)
    if costume is None:
        print("DOA4 import: %s is an extra part; import its costume (%s00 ...) first to place it on the body"
              % (cleanname, cleanname[:3]))
        return
    moves = {}
    for hidx, h in enumerate(hie_lays):
        objidx, parentidx, _kids, _m, rigtype, bntype, bnsubtype = h[:7]
        if parentidx != 0xFFFF or rigtype not in (0, 1, 2) or not (0 <= bntype < len(BONES_NAMES)):
            continue
        prefix = {0: costume.name.split(".")[0], 1: "lo", 2: "sh"}[rigtype]
        target = costume.data.bones.get("%s-%s" % (prefix, BONES_NAMES[bntype]))
        own = arm_obj.data.bones.get(hieidx_to_bonename.get(hidx, ""))
        if target is None or own is None:
            continue
        delta = (costume.matrix_world @ target.head_local) - (arm_obj.matrix_world @ own.head_local)
        if delta.length > 1e-4:
            moves[own.name] = delta
    if not moves:
        arm_obj["DOA_ATTACHED_TO"] = costume.name
        return
    moved = {}
    for name, delta in moves.items():
        for b in [arm_obj.data.bones[name]] + list(arm_obj.data.bones[name].children_recursive):
            moved.setdefault(b.name, delta)
    prev = bpy.context.view_layer.objects.active
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    # From the old places - moving a bone also moves the ends joined
    # to it (kasAA-LeftEyeBall and the head's collision shapes went up twice)
    ebs = arm_obj.data.edit_bones
    was = {name: (ebs[name].head.copy(), ebs[name].tail.copy()) for name in moved}
    d3 = arm_obj.matrix_world.inverted().to_3x3()
    for name, delta in moved.items():
        ebs[name].head, ebs[name].tail = (p + d3 @ delta for p in was[name])
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.objects.active = prev
    for ob in bpy.data.objects:
        if ob.type != "MESH" or ob.find_armature() is not arm_obj or not ob.vertex_groups:
            continue
        hit = [moved[g.name] for g in ob.vertex_groups if g.name in moved]
        if hit:
            mw = ob.matrix_world.copy()
            mw.translation += hit[0]
            ob.matrix_world = mw
            ob["DOA_ATTACH_OFFSET"] = list(hit[0])
    arm_obj["DOA_ATTACHED_TO"] = costume.name
    print("DOA4 import: %s placed on %s (%d roots moved, e.g. %.3f m)" %
          (cleanname, costume.name, len(moves), next(iter(moves.values())).length))


def create_armature(name, hie_lays, maxbonelevel, xray_bones=True, target_collection=None):
    arm_data = bpy.data.armatures.new(name + "Amt")
    arm_data.display_type = "STICK"

    arm_obj = bpy.data.objects.new(name, arm_data)
    (target_collection or bpy.context.collection).objects.link(arm_obj)

    if xray_bones:
        arm_obj.show_in_front = True

    bpy.context.view_layer.objects.active = arm_obj
    arm_obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")

    # Maps HieLay array index -> the bone name Blender actually assigned it
    # (which can differ from the requested name if there was a collision).
    # Used for parent lookups instead of trusting a shared bonename string,
    # since non-CAT-classified bones don't have a unique name of their own.
    bone_name_by_hieidx = {}

    # range(maxbonelevel + 1): bonelevel is a 0-based depth (root == 0), so
    # the deepest level actually present *is* maxbonelevel. The previous
    # range(maxbonelevel) never reached it, silently dropping the deepest
    # tier of the hierarchy - exactly where finger/toe-tip-style leaf bones
    # would sit even after the fix below.
    # Tracks which parent bone names already have a connected child, so at
    # most one child per parent ever uses use_connect=True.
    connected_parent_names = set()

    for level in range(maxbonelevel + 1):
        for hidx, h in enumerate(hie_lays):
            objidx, parentidx, bchildren, hmatrix, rigtype, bntype, bnsubtype, bonename, bonelevel, loc = h
            if bonelevel != level:
                continue

            # Bones CAT classifies as high-poly/"normal" keep their exact
            # existing name (cleanname-BoneType) - unchanged from before,
            # since other code (vertex-group fallback, etc.) depends on
            # that exact string. Every other HieLay entry - CAT-classified
            # as low-poly/shadow/"prime", or not CAT-classified at all - now
            # also gets a bone instead of being silently dropped. This is
            # the actual fix for "missing bones": CAT only ever classifies
            # a coarse set of ~15 representative bones per character, but
            # real skeletons have far more (86 total vs 14 previously
            # created for aya02.tpr; 60 vs 16 for hel00.tpr) - fingers,
            # spine segments, and physics/attachment bones live entirely in
            # that gap.
            is_primary = (
                rigtype == 0 and bnsubtype == 0x90 and bntype not in (0x18, 0x19)
            )
            if is_primary:
                bone_name = bonename
                if bone_name in arm_data.edit_bones:
                    # Another HieLay entry already claimed this exact name
                    # (e.g. a duplicate high-poly classification) - keep the
                    # existing bone, just record it so children still find
                    # the right parent.
                    bone_name_by_hieidx[hidx] = bone_name
                    continue
            else:
                bone_name = bonename if bonename != "somebone" else "%s-Bone%03d" % (name, hidx)

            bone = arm_data.edit_bones.new(bone_name)
            bone.head = loc
            bone.tail = loc + Vector(END_BONES.get(bntype, (0, 0, 0.05)))
            if bntype in END_BONES:
                bone["DOA_TAIL_FROM_TABLE"] = True
            bone["DOA_HIELAY_INDEX"] = int(hidx)
            bone_name_by_hieidx[hidx] = bone.name  # actual name, post any Blender auto-rename

            if parentidx != 0xFFFF:
                parent_name = bone_name_by_hieidx.get(parentidx)
                if parent_name and parent_name in arm_data.edit_bones:
                    parent = arm_data.edit_bones[parent_name]
                    bone.parent = parent
                    # use_connect forces this bone's head to track the
                    # parent's tail for as long as it's set - fine for one
                    # child, but a second connected child drags the first
                    # one's head along with it too. Only the first child of
                    # each parent gets to connect; every sibling after it
                    # keeps its own independently-computed head position.
                    if bntype not in BONES_UNCONNECTED and parent_name not in connected_parent_names:
                        parent.tail = bone.head
                        bone.use_connect = True
                        connected_parent_names.add(parent_name)

    _rebuild_bone_tails(arm_data)
    bpy.ops.object.mode_set(mode="OBJECT")
    for _b in arm_data.bones:
        for _k in ("DOA_TAIL_FROM_TABLE", "DOA_TAIL_CHILD"):
            if _k in _b:
                del _b[_k]
    _assign_bone_collections(arm_obj)
    arm_obj.select_set(False)
    return arm_obj


def attach_armature(obj, arm_obj):
    mod = obj.modifiers.new(arm_obj.name + "RigModif", "ARMATURE")
    mod.object = arm_obj
    mod.use_bone_envelopes = False
    mod.use_vertex_groups = True
