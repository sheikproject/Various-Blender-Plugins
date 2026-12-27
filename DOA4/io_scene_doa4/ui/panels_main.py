"""Panels: Import, Motion, Weights, Collision and Export."""

import os

import bpy

from ..exporting.operators import EXPORT_OT_tpr
from ..importing.operators import IMPORT_OT_tpr
from ..motion.operators import (
    DOA_OT_mot_import, DOA_OT_stage_motion, _doa_stage_armature, _mot_used_slots, _stage_tracks_cached)
from ..physics.bust import DOA_OT_weight_bust
from ..physics.joint_weights import DOA_OT_blend_joints
from ..physics.model_cat import _doa_body_armature
from ..stage.collision_kinds import _COLL_TYPE, _coll_objects
from ..stage.collision_make import DOA_OT_coll_make, DOA_OT_coll_toggle, _coll_section_usage, _coll_sections
from ..stage.xex_patches import FREE_STAGE_SLOTS
from .common import DOA_PT_base, _say
from .settings import _model_collection_for_safe, _slot_objs_text


class DOA_PT_main(DOA_PT_base, bpy.types.Panel):
    bl_idname = "DOA_PT_main"
    bl_label = "Import"

    def draw(self, context):
        s = context.scene.doa_settings
        col = self.layout.column(align=True)
        col.prop(s, "load_textures")
        col.prop(s, "make_smooth")
        col.prop(s, "create_skeleton")
        col.prop(s, "xray_bones")
        op = self.layout.operator(IMPORT_OT_tpr.bl_idname, text="Import Model or Stage", icon="FILE_FOLDER")
        op.load_textures, op.make_smooth = s.load_textures, s.make_smooth
        op.create_skeleton, op.xray_bones = s.create_skeleton, s.xray_bones


class DOA_PT_motion(DOA_PT_base, bpy.types.Panel):
    bl_idname = "DOA_PT_motion"
    bl_label = "Motion"

    def draw(self, context):
        s = context.scene.doa_settings
        lay = self.layout
        lay.prop(s, "mot_path", text="")
        row = lay.row(align=True)
        row.operator(DOA_OT_mot_import.bl_idname, text="", icon="TRIA_LEFT").step = -1
        row.prop(s, "mot_slot")
        row.operator(DOA_OT_mot_import.bl_idname, text="", icon="TRIA_RIGHT").step = 1
        lay.operator(DOA_OT_mot_import.bl_idname, text="Load Motion", icon="ACTION").step = 0
        path = bpy.path.abspath(s.mot_path)
        if os.path.isfile(path):
            slots = _mot_used_slots(path)
            lay.label(text=("%d motions, numbers %d to %d" % (len(slots), slots[0], slots[-1])) if slots else "This file has no motions")
        arm = _doa_body_armature(context)
        act = arm.animation_data.action if arm is not None and arm.animation_data else None
        if act is not None and "DOA_MOT_SLOT" in act:
            lay.label(text="Motion %d, %d frames" % (act["DOA_MOT_SLOT"],
                      context.scene.frame_end - context.scene.frame_start + 1))
        sarm = _doa_stage_armature(context)
        if sarm is not None:
            tracks = _stage_tracks_cached(sarm["DOA_STAGE_DAT"])
            if tracks:
                box = lay.box()
                box.label(text="Stage motions (%s)" % os.path.basename(sarm["DOA_STAGE_DAT"]), icon="ARMATURE_DATA")
                row = box.row(align=True)
                row.operator(DOA_OT_stage_motion.bl_idname, text="", icon="TRIA_LEFT").step = -1
                row.prop(s, "stage_track")
                row.operator(DOA_OT_stage_motion.bl_idname, text="", icon="TRIA_RIGHT").step = 1
                box.prop(s, "stage_skel")
                cur = next((tr for tr in tracks if tr[0] == s.stage_track), None)
                box.label(text=("%d frames, %d bones" % (cur[1], cur[2])) if cur else
                          "%d tracks, sections %d-%d" % (len(tracks), tracks[0][0], tracks[-1][0]))
                box.operator(DOA_OT_stage_motion.bl_idname, text="Load Stage Motion", icon="ACTION").step = 0
        row = lay.row(align=True)
        playing = context.screen is not None and context.screen.is_animation_playing
        row.operator("screen.animation_play", text="Pause" if playing else "Play",
                     icon="PAUSE" if playing else "PLAY")
        row.operator("screen.frame_jump", text="", icon="REW").end = False


class DOA_PT_weights(DOA_PT_base, bpy.types.Panel):
    bl_idname = "DOA_PT_weights"
    bl_label = "Weights"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        row = self.layout.row()
        row.scale_y = 1.5
        row.operator(DOA_OT_blend_joints.bl_idname, icon="MOD_VERTEX_WEIGHT")
        self.layout.operator(DOA_OT_weight_bust.bl_idname, icon="MOD_VERTEX_WEIGHT")


class DOA_PT_export(DOA_PT_base, bpy.types.Panel):
    bl_idname = "DOA_PT_export"
    bl_label = "Export"

    def draw(self, context):
        s = context.scene.doa_settings
        lay = self.layout
        col = lay.column(align=True)
        col.prop(s, "allow_grow")
        col.prop(s, "write_textures")
        col.prop(s, "lod_mode")
        col.prop(s, "remove_unused")
        op = lay.operator(EXPORT_OT_tpr.bl_idname, text="Export TPR", icon="EXPORT")
        op.allow_grow, op.write_textures, op.lod_mode = s.allow_grow, s.write_textures, s.lod_mode
        op.remove_unused = s.remove_unused
        op.game_xex = s.game_xex
        _stc = _model_collection_for_safe(context)
        if _stc is not None and os.path.basename(str(_stc.get('DOA_TPR_FILE', ''))).lower().startswith("stage_"):
            lay.prop(s, "stage_patches")
            op.stage_patches = s.stage_patches
            lay.prop(s, "stage_split")
            op.stage_split = s.stage_split
            lay.prop(s, "stage_keep")
            op.stage_keep = s.stage_keep
            lay.prop(s, "stage_cull")
            op.stage_cull = s.stage_cull
            lay.prop(s, "stage_slot")
            op.stage_slot = s.stage_slot
            if s.stage_slot == 'NEW':
                for k in ("stage_name", "stage_picture", "stage_below", "stage_hidden"):
                    lay.prop(s, k)
                    setattr(op, k, getattr(s, k))
                if s.stage_patches != 'DOA4MODS':
                    _say(lay, context, "A new stage only works with the doa4mods plugin: set Loaded by to it.", "ERROR")
                elif not s.stage_name.strip():
                    _say(lay, context, "Type a name for the stage first.", "ERROR")
            elif s.stage_slot in FREE_STAGE_SLOTS:
                _say(lay, context, "Unused stage: the game draws its objects %s." % _slot_objs_text(s.stage_slot), "INFO")
                lay.prop(s, "stage_menu", text="Name and picture of" if s.stage_patches == 'DOA4MODS' else "Menu entry")
                op.stage_menu = s.stage_menu
        _mc = next((c for c in bpy.data.collections if c.get("DOA_CAT_FLAVOR") == 'DOAX2'), None)
        if _mc is not None:
            # The model came with a Dead or Alive Xtreme 2 .cat
            box = lay.box()
            box.label(text="Dead or Alive Xtreme 2 model: exported for DOA4", icon="INFO")
            for note in str(_mc.get("DOA_CAT_NOTES", "")).split("; "):
                if note:
                    box.label(text=note)
        if (_coll_objects(context) or s.stage_slot in FREE_STAGE_SLOTS) and s.stage_patches == 'XEX':
            lay.prop(s, "game_xex")
        _say(lay, context, "Everything in the model's collection is exported.", "INFO")


class DOA_PT_collision(DOA_PT_base, bpy.types.Panel):
    bl_idname = "DOA_PT_collision"
    bl_label = "Collision"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        lay = self.layout
        secs = _coll_sections(context)
        if not secs:
            _say(lay, context, "For stages only. Import one with its sXX_dat.bin file beside it.", "INFO")
            return
        s = context.scene.doa_settings
        if not any(0 in d or 3 in d for d in secs.values()):
            _say(lay, context, "This stage has no collision in the game. What you make here is added on export.", "INFO")
        lay.prop(s, "coll_type", text="Type")
        if s.coll_type == 'BREAKABLE':
            lay.prop(s, "coll_break_state")
        _say(lay, context, _COLL_TYPE[s.coll_type][2])
        ob = context.active_object
        edit = ob is not None and ob.mode == 'EDIT'
        lay.scale_y = 1.0
        row = lay.row()
        row.scale_y = 1.5
        row.operator(DOA_OT_coll_make.bl_idname, icon="MOD_PHYSICS",
                     text="Set Selected Faces" if edit else "Make Collision from Selected")
        usage = {si: _coll_section_usage(secs[si]) for si in sorted(secs)}
        box = lay.box() if any(usage.values()) else None
        for si in usage:
            for what, used, limit, raisable in usage[si]:
                r = box.row()
                r.alert = used > limit and not raisable
                r.label(text="Part %d %s: %d of %d%s" % (si, what.lower(), used, limit,
                                                        " (more is fine)" if used > limit and raisable else ""),
                        icon="ERROR" if r.alert else "CHECKMARK")
        lay.operator(DOA_OT_coll_toggle.bl_idname, icon="HIDE_OFF")
