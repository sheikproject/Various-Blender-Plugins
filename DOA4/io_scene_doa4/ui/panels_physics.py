"""Panels: Physics and what is under it."""

import bpy

from ..exporting.scene import _body_bone
from ..physics.attach import DOA_OT_attach_foreign
from ..physics.bust import DOA_OT_bust_bones, DOA_OT_weight_bust
from ..physics.chain_bones import _newchain_bones
from ..physics.chain_operators import (
    DOA_OT_chain_from_original, DOA_OT_chain_gravity, DOA_OT_chain_preset, DOA_OT_mesh_chain,
    DOA_OT_orig_cloth_preset, DOA_OT_phys_chain, DOA_OT_select_chain, _chain_mesh_names)
from ..physics.chain_presets import NEWCHAIN_AUTO, NEWCHAIN_SETTINGS
from ..physics.chain_settings import (
    CLOTH_PRESET_ITEMS, _chain_settings, _new_preset_label, _orig_chains, _orig_file_settings,
    _orig_preset_label, _orig_rows, _same_setting)
from ..physics.cloth_format import CLOTH_PART_GROUP, CLOTH_PIN_GROUP
from ..physics.cloth_operators import (
    DOA_OT_cloth_pin, DOA_OT_cloth_preset, DOA_OT_cloth_wind_add, DOA_OT_make_cloth)
from ..physics.collision_operators import DOA_OT_coll_add_shape, DOA_OT_coll_show, _COLL_MARK
from ..physics.taunt_effects import DOA_OT_taunt_effect, effect_of
from ..physics.model_cat import _arm_cat, _doa_part_armature
from ..physics.preview import DOA_OT_phys_preview_reset
from ..physics.props import DOA_OT_prop
from .common import DOA_PT_base, _say


def _draw_coll_tools(lay, context):
    box = lay.column()
    row = box.row(align=True)
    row.prop(context.scene.doa_settings, "phys_coll_shape", text="")
    row.operator_menu_enum(DOA_OT_coll_add_shape.bl_idname, "target", text="Add Shape", icon="ADD")
    box.operator(DOA_OT_coll_show.bl_idname, icon="RESTRICT_SELECT_OFF")
    arm = _doa_part_armature(context)
    if _COLL_MARK.get('lines') and arm is not None and _COLL_MARK.get('arm') == arm.name:
        col = box.column(align=True)
        for ln in _COLL_MARK['lines']:
            col.label(text=ln)


class DOA_PT_physics(DOA_PT_base, bpy.types.Panel):
    bl_idname = "DOA_PT_physics"
    bl_label = "Physics"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        lay = self.layout
        ob = context.active_object
        if ob is not None and ob.type == 'MESH':
            self.draw_mesh(context, lay, ob)
        elif ob is not None and ob.type == 'ARMATURE':
            self.draw_bones(lay)
        else:
            _say(lay, context, "Select a mesh to make cloth or props, or the armature to make chains.", "INFO")
        lay.separator()
        lay.label(text="Taunt Effects")
        row = lay.row(align=True)
        row.operator_menu_enum(DOA_OT_taunt_effect.bl_idname, "place", text="Fire", icon="LIGHT_POINT").effect = 'FIRE'
        row.operator_menu_enum(DOA_OT_taunt_effect.bl_idname, "place", text="Light", icon="LIGHT_SUN").effect = 'LIGHT'
        if ob is not None and ob.get("DOA_FIRE_BONE"):
            _say(lay, context, ("The arrow shows where the flame starts and which way it goes. Move, turn or scale it. "
                                if effect_of(ob) == 'FIRE' else "The light shines here. Move or scale the sphere. ")
                 + "It follows the %s." % ob["DOA_FIRE_BONE"], "INFO")

    @staticmethod
    def draw_prop_row(lay):
        row = lay.row(align=True)
        row.operator(DOA_OT_prop.bl_idname, icon="MOD_PHYSICS", text="Make It Fall Off in Fights").clear = False
        row.operator(DOA_OT_prop.bl_idname, icon="X", text="").clear = True

    def draw_mesh(self, context, lay, ob):
        own = ob.find_armature()
        if own is not None and own != _doa_part_armature(context):
            box = lay.box()
            _say(box, context, "This mesh belongs to another armature (%s) and will not be exported." % own.name, "ERROR")
            box.operator(DOA_OT_attach_foreign.bl_idname, text="Move It to the Model's Armature", icon="LINKED")
        row = lay.row(align=True)
        row.scale_y = 1.3
        row.operator(DOA_OT_make_cloth.bl_idname, icon="MOD_CLOTH").clear = False
        row.operator(DOA_OT_make_cloth.bl_idname, icon="X", text="").clear = True
        if ob.get("DOA_CLOTH") is not None:
            self.draw_cloth(context, lay.box(), ob)
        col = lay.column(align=True)
        col.operator(DOA_OT_mesh_chain.bl_idname, text="Make This Part Swing", icon="MOD_SIMPLEDEFORM")
        col.operator(DOA_OT_chain_from_original.bl_idname, text="Copied Hair: Swing Like the Original", icon="DUPLICATE")
        col.operator(DOA_OT_weight_bust.bl_idname, icon="MOD_VERTEX_WEIGHT")
        if ob.mode != 'EDIT':
            _say(lay, context, "The two swing buttons work in Edit Mode, on the selected part of the mesh.", "INFO")
        self.draw_prop_row(lay)
        if ob.get("DOA_PROP"):
            lay.label(text="Falls off the %s after some hits" % ob.get("DOA_PROP_BONE", "Head"), icon="CHECKMARK")

    @staticmethod
    def draw_cloth(context, box, ob):
        pins, part = ob.vertex_groups.get(CLOTH_PIN_GROUP), ob.vertex_groups.get(CLOTH_PART_GROUP)
        if ob.mode == 'EDIT':
            box.label(text="This mesh is cloth", icon="CHECKMARK")
        else:
            count = lambda vg: sum(1 for v in ob.data.vertices for g in v.groups if g.group == vg.index
                                   and g.weight >= 0.5)
            box.label(text="Cloth: %d points, %d held" % (
                count(part) if part is not None else len(ob.data.vertices), count(pins) if pins is not None else 0),
                icon="CHECKMARK")
        if pins is None:
            _say(box, context, "Nothing holds this cloth in place. Press Make Cloth again.", "ERROR")
        if ob.mode == 'EDIT':
            box.operator(DOA_OT_cloth_pin.bl_idname, text="Hold Selected in Place", icon="PINNED")
        cur = str(ob.get("DOA_CLOTH_PRESET", "auto"))
        box.operator_menu_enum(DOA_OT_cloth_preset.bl_idname, "preset", text="Preset: " + next(
            (it[1] for it in CLOTH_PRESET_ITEMS if it[0] == cur), cur))
        col = box.column(align=True)
        for key, label in (("DOA_CLOTH_GRAVITY", "Gravity"), ("DOA_CLOTH_DAMPING", "Damping"), ("DOA_CLOTH_WIND", "Wind")):
            if key in ob:
                col.prop(ob, '["%s"]' % key, text=label + (" (from preset)" if ob[key] < 0 else ""))
        if "DOA_CLOTH_WIND" not in ob:
            box.operator(DOA_OT_cloth_wind_add.bl_idname, icon="FORCE_WIND")
        _say(box, context, "-1 means: use the preset's value.", "INFO")

    def draw_bones(self, lay):
        row = lay.row()
        row.scale_y = 1.5
        row.operator(DOA_OT_phys_chain.bl_idname, icon="CON_SPLINEIK", text="Make Selected Bones Swing").clear = False
        lay.operator(DOA_OT_bust_bones.bl_idname, icon="BONE_DATA")


class DOA_PT_phys_sub(DOA_PT_base):
    bl_parent_id = "DOA_PT_physics"
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        return _doa_part_armature(context) is not None


def _preview_row(lay, scene, prop, text):
    row = lay.row(align=True)
    row.scale_y = 1.3
    row.prop(scene, prop, toggle=True, icon="PAUSE" if getattr(scene, prop) else "PLAY", text=text)
    row.operator(DOA_OT_phys_preview_reset.bl_idname, text="", icon="FILE_REFRESH")


def _pick_row(col, text, active, kind, chain):
    """A line of a chain list, with the button that selects it."""
    row = col.row(align=True)
    row.label(text=text, icon="RADIOBUT_ON" if active else "RADIOBUT_OFF")
    op = row.operator(DOA_OT_select_chain.bl_idname, text="", icon="RESTRICT_SELECT_OFF")
    op.kind, op.chain = kind, chain


def _settings_head(box, text, kind, chain):
    row = box.row(align=True)
    row.label(text=text, icon="PREFERENCES")
    op = row.operator(DOA_OT_chain_gravity.bl_idname, text="", icon="LOOP_BACK")
    op.kind, op.chain = kind, chain


class DOA_PT_phys_new(DOA_PT_phys_sub, bpy.types.Panel):
    """The chains made in Blender."""
    bl_idname = "DOA_PT_phys_new"
    bl_label = "New Chains"

    def draw(self, context):
        lay = self.layout
        arm = _doa_part_armature(context)
        chains = _newchain_bones(arm)
        if not chains:
            _say(lay, context, "You have not made any yet. Add a row of bones, make the first one a child of a body bone, "
                 "weight a mesh to them, select them and press Make Selected Bones Swing.", "INFO")
            return
        act = arm.data.bones.active.name if arm.data.bones.active is not None else None
        mine = next((cid for cid, bones in chains.items() if act in {b.name for b in bones}), None)
        col = lay.column(align=True)
        for cid, bones in sorted(chains.items()):
            body = _body_bone(arm, bones[0].parent.name) if bones[0].parent else None
            _pick_row(col, "Chain %d: %d bones on %s" % (cid, len(bones), str(body or "?").split('-', 1)[-1]),
                      cid == mine, 'new', cid)
        box = lay.box()
        if mine is None:
            _say(box, context, "Click the arrow beside a chain to change its settings.", "INFO")
        else:
            b0 = chains[mine][0]
            _settings_head(box, "Chain %d" % mine, 'new', mine)
            op = box.operator_menu_enum(DOA_OT_chain_preset.bl_idname, "preset", text="Preset: " + _new_preset_label(b0))
            op.kind, op.chain = 'new', mine
            auto = _chain_settings(arm, chains[mine])
            col = box.column(align=True)
            for name, label, _desc, *_r in NEWCHAIN_SETTINGS:
                key = "DOA_NEWCHAIN_" + name.upper()
                if key in b0:
                    col.prop(b0, '["%s"]' % key, slider=True,
                             text=label + (" (auto %.3g)" % auto[name] if b0[key] <= NEWCHAIN_AUTO else ""))
            _say(box, context, "-1 means automatic.", "INFO")
        _preview_row(lay, context.scene, "doa_phys_preview", "Preview New Chains")
        lay.operator(DOA_OT_phys_chain.bl_idname, icon="X", text="Remove Selected Chains").clear = True


ORIG_KIND_NAMES = {'swing': "Chain", 'object': "Moving pieces", 'strap': "Strap", 'cloth': "Cloth"}


class DOA_PT_phys_orig(DOA_PT_phys_sub, bpy.types.Panel):
    """The physics that came with the file."""
    bl_idname = "DOA_PT_phys_orig"
    bl_label = "Original Physics (from the file)"

    def draw(self, context):
        lay = self.layout
        arm = _doa_part_armature(context)
        chains = _orig_chains(arm)
        if not chains:
            _say(lay, context, "This model has no chains or cloth of its own that can be edited.", "INFO")
            return
        act = arm.data.bones.active.name if arm.data.bones.active is not None else None
        order = list(ORIG_KIND_NAMES)
        mine = next((rec for rec, (_k, _n, bones) in chains.items() if any(b.name == act for b in bones)), None)
        col = lay.column(align=True)
        for rec, (kind, n, bones) in sorted(chains.items(), key=lambda kv: (order.index(kv[1][0]), kv[1][1])):
            if kind == 'cloth':
                text = "Cloth %s: %d points" % (n, len(bones))
            else:
                body = str(_body_bone(arm, bones[0].name) or "?").split('-', 1)[-1]
                text = "%s %d: %d bones on %s" % (ORIG_KIND_NAMES[kind], n, len(bones), body)
            _pick_row(col, text, rec == mine, 'orig', rec)
        box = lay.box()
        catb = _arm_cat(arm)[0]
        file_ = _orig_file_settings(catb, mine) if mine is not None else {}
        if mine is None:
            _say(box, context, "Click the arrow beside a line to change its settings.", "INFO")
        elif not file_:
            _say(box, context, "The model's .cat file was not found. It has to be where it was at the import.", "ERROR")
        else:
            kind, n, bones = chains[mine]
            b0 = bones[0]
            _settings_head(box, "%s %s" % (ORIG_KIND_NAMES[kind], n), 'orig', mine)
            if not any(k.startswith("DOA_ORIGCHAIN_") for k in b0.keys()):
                op = box.operator(DOA_OT_select_chain.bl_idname, text="Edit Settings", icon="PREFERENCES")
                op.kind, op.chain = 'orig', mine
            else:
                preset = "Preset: " + _orig_preset_label(arm, mine, b0)
                if kind == 'cloth':
                    box.operator_menu_enum(DOA_OT_orig_cloth_preset.bl_idname, "preset", text=preset).chain = mine
                else:
                    op = box.operator_menu_enum(DOA_OT_chain_preset.bl_idname, "preset", text=preset)
                    op.kind, op.chain = 'orig', mine
                    meshes = ", ".join(_chain_mesh_names(arm, bones))
                    if meshes:
                        _say(box, context, "Moves: " + meshes)
                col = box.column(align=True)
                for name, label, _desc, *_r in _orig_rows(catb, mine):
                    key = "DOA_ORIGCHAIN_" + name.upper()
                    if key in b0 and name in file_:
                        col.prop(b0, '["%s"]' % key, slider=True, text=label + (
                            "" if _same_setting(b0[key], file_[name]) else " (was %.3g)" % file_[name]))
        _preview_row(lay, context.scene, "doa_phys_preview_orig", "Preview Original Physics")
        if any(k != 'swing' for k, _n, _b in chains.values()):
            _say(lay, context, "The preview only moves the lines called Chain. The others move in game.", "INFO")


class DOA_PT_phys_coll(DOA_PT_phys_sub, bpy.types.Panel):
    """Physics collision shapes"""
    bl_idname = "DOA_PT_phys_coll"
    bl_label = "Collision Shapes"

    def draw(self, context):
        _draw_coll_tools(self.layout, context)
