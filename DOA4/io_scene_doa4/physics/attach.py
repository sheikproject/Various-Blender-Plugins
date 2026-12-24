"""Moving meshes from another armature to the model's."""

import bpy

from .chain_settings import _gravity_ui
from .model_cat import _doa_part_armature


_FOREIGN_BONE_ALIASES = {
    "pelvis": "Hips", "hip": "Hips", "hips": "Hips", "waist": "Hips",
    "spine": "Chest", "chest": "Chest", "body": "Chest", "neck": "Neck", "head": "Head",
    "upperarm_r": "RightArm", "arm_r": "RightArm", "forearm_r": "RightForeArm", "lowerarm_r": "RightForeArm",
    "hand_r": "RightHand", "thigh_r": "RightUpLeg", "upleg_r": "RightUpLeg", "shin_r": "RightLeg",
    "calf_r": "RightLeg", "leg_r": "RightLeg", "foot_r": "RightFoot",
    "upperarm_l": "LeftArm", "arm_l": "LeftArm", "forearm_l": "LeftForeArm", "lowerarm_l": "LeftForeArm",
    "hand_l": "LeftHand", "thigh_l": "LeftUpLeg", "upleg_l": "LeftUpLeg", "shin_l": "LeftLeg",
    "calf_l": "LeftLeg", "leg_l": "LeftLeg", "foot_l": "LeftFoot",
    "eye_r": "Head", "eye_l": "Head",
}


class DOA_OT_attach_foreign(bpy.types.Operator):
    """Meshes skinned to another skeleton (a DOA2 / other game import
    lined up with the model, e.g. hel00 DOA2's hik00_skel ponytail on
    Chain00_0-9) were never exported - only meshes on the model's armature
    are. This moves the selected meshes onto it: body bones by name (Hips,
    Chest, Head, UpperArm_R -> RightArm, ...); bones the model has no match
    for (hair / cloth chains) are copied into the armature as a physics
    chain made in Blender, same place, same weights."""
    bl_idname = "doa.attach_foreign"
    bl_label = "Attach To Model Skeleton"
    bl_description = ("The selected meshes belong to another armature. Move them to this model's armature: body "
                      "bones are matched by name, and extra bones (hair, cloth) become physics chains")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        arm = _doa_part_armature(context)
        return arm is not None and any(o.type == 'MESH' and o.find_armature() not in (None, arm)
                                       for o in context.selected_objects)

    def execute(self, context):
        arm = _doa_part_armature(context)
        model = next((b.name[:-len("-Hips")] for b in arm.data.bones if b.name.endswith("-Hips")), arm.name)
        obs = [o for o in context.selected_objects if o.type == 'MESH' and o.find_armature() not in (None, arm)]
        if context.object is not None and context.object.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        Ad = arm.matrix_world.inverted()
        used = {}
        for o in obs:
            fa = o.find_armature()
            names = {g.index: g.name for g in o.vertex_groups}
            u = used.setdefault(fa.name, set())
            for v in o.data.vertices:
                for g in v.groups:
                    if g.weight > 0.0 and names.get(g.group) in fa.data.bones:
                        u.add(names[g.group])

        def body_match(fb):
            for cand in (fb.name, model + "-" + fb.name,
                         model + "-" + _FOREIGN_BONE_ALIASES.get(fb.name.lower(), "?")):
                if cand in arm.data.bones:
                    return cand
            return None
        mapping, new_bones = {}, []
        next_id = max([int(b["DOA_NEWCHAIN"]) for b in arm.data.bones if b.get("DOA_NEWCHAIN") is not None] + [0]) + 1
        prev_sel = list(context.selected_objects)
        for fa_name, u in used.items():
            fa = bpy.data.objects[fa_name]
            M = Ad @ fa.matrix_world
            need = set(u)
            for n in list(u):              # chain bones need their parents too
                b = fa.data.bones[n].parent
                while b is not None and body_match(b) is None:
                    need.add(b.name)
                    b = b.parent
            for fb in fa.data.bones:
                if fb.name in need:
                    m = body_match(fb)
                    if m is not None:
                        mapping[(fa_name, fb.name)] = m
            chains = [fb for fb in fa.data.bones if fb.name in need and (fa_name, fb.name) not in mapping
                      and (fb.parent is None or (fa_name, fb.parent.name) in mapping or fb.parent.name not in need)]
            if not chains:
                continue
            context.view_layer.objects.active = arm
            bpy.ops.object.mode_set(mode='EDIT')
            eb = arm.data.edit_bones
            made = []
            for root in chains:
                cid = next_id
                next_id += 1
                anc = root.parent
                while anc is not None and (fa_name, anc.name) not in mapping:
                    anc = anc.parent
                parent_name = mapping.get((fa_name, anc.name)) if anc is not None else None
                if parent_name is None:
                    parent_name = min((b for b in eb if b.name.startswith(model + "-")),
                                      key=lambda b: (b.head - M @ root.head_local).length).name
                stack, j = [(root, eb[parent_name])], 0
                while stack:
                    fb, par = stack.pop(0)
                    name = "%s_%s" % (model, fb.name)
                    k = 1
                    while name in eb:
                        name = "%s_%s.%d" % (model, fb.name, k)
                        k += 1
                    nb = eb.new(name)
                    nb.head = M @ fb.head_local
                    nb.tail = M @ fb.tail_local
                    nb.parent = par
                    nb.use_connect = False
                    mapping[(fa_name, fb.name)] = name
                    made.append((name, cid, j))
                    j += 1
                    kids = [c for c in fb.children if c.name in need]
                    if kids:
                        stack.append((kids[0], nb))     # one chain: the first child line
            bpy.ops.object.mode_set(mode='OBJECT')
            for name, cid, j in made:
                b = arm.data.bones[name]
                b["DOA_NEWCHAIN"] = cid
                b["DOA_NEWCHAIN_JOINT"] = j
                if j == 0:
                    b["DOA_NEWCHAIN_LIKE"] = -1
                    _gravity_ui(b)
            new_bones += [n for n, _c, _j in made]
        for o in prev_sel:
            o.select_set(True)
        hp = None
        for c in bpy.data.collections:
            if c.name.startswith("High") and any(o.type == 'MESH' and o.find_armature() == arm for o in c.objects):
                hp = c
                break
        moved = []
        for o in obs:
            fa = o.find_armature()
            for g in list(o.vertex_groups):
                tgt = mapping.get((fa.name, g.name))
                if tgt is None or tgt == g.name:
                    continue
                if tgt in o.vertex_groups:
                    dst = o.vertex_groups[tgt]
                    for v in o.data.vertices:
                        for gg in v.groups:
                            if gg.group == g.index and gg.weight > 0.0:
                                dst.add([v.index], gg.weight, 'ADD')
                    o.vertex_groups.remove(g)
                else:
                    g.name = tgt
            mw = o.matrix_world.copy()
            for md in o.modifiers:
                if md.type == 'ARMATURE' and md.object == fa:
                    md.object = arm
            if o.parent == fa:
                o.parent = arm
                o.parent_type = 'OBJECT'
                o.matrix_world = mw
            if hp is not None and hp not in o.users_collection:
                for c in list(o.users_collection):
                    c.objects.unlink(o)
                hp.objects.link(o)
            moved.append(o.name)
        self.report({'INFO'}, "%d mesh(es) on %s, %d new chain bone(s)" % (len(moved), arm.name, len(new_bones)))
        return {'FINISHED'}
