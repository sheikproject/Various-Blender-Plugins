"""Buttons that load motions."""

import os

import bpy
from bpy.props import IntProperty, StringProperty
from bpy_extras.io_utils import ImportHelper

from ..formats.stage_dat import stage_dat_tracks
from .apply import import_mot
from .mot_file import parse_mot
from .stage_motion import import_stage_motion, stage_skeletons
from ..physics.model_cat import _doa_body_armature


class IMPORT_OT_doa_mot(bpy.types.Operator, ImportHelper):
    bl_idname = "import_anim.doa_mot"
    bl_description = "Import a Dead or Alive 4 motion (.mot) onto the selected DOA4 armature"
    bl_label = "Import DOA4 Motion"
    filename_ext = ".mot"
    filter_glob: StringProperty(default="*.mot", options={"HIDDEN"})
    slot: IntProperty(name="Motion slot", description="Index in the .mot slot table (the console lists used slots)",
                      default=1, min=0, max=9999)
    filepath: StringProperty(name="File Path", maxlen=1024, default="")

    def execute(self, context):
        arm = context.active_object
        if arm is None or arm.type != "ARMATURE":
            arm = next((o for o in context.selected_objects if o.type == "ARMATURE"), None)
        if arm is None:
            arm = next((o for o in bpy.data.objects if o.type == "ARMATURE" and
                        any(b.name.endswith("-Hips") for b in o.data.bones)), None)
        if arm is None:
            self.report({"ERROR"}, "Select the body armature (import aya00.tpr etc. first)")
            return {"CANCELLED"}
        try:
            import_mot(self.filepath, arm, self.slot, context.scene.frame_start)
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, "Motion %d imported" % self.slot)
        return {"FINISHED"}

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}


# ---------------------------------------------------------------------------
# Sidebar panel: View3D > Sidebar (N) > DOA4. Everything lives here;
# the File > Import/Export and object context menu entries were removed.
# ---------------------------------------------------------------------------
_MOT_CACHE = {}


def _mot_used_slots(path):
    """Used slot indices of a .mot file (cached by path + mtime)."""
    try:
        key = (os.path.abspath(path), os.path.getmtime(path))
    except OSError:
        return []
    if key not in _MOT_CACHE:
        _MOT_CACHE.clear()
        _MOT_CACHE[key] = sorted(parse_mot(path))
    return _MOT_CACHE[key]


class DOA_OT_mot_import(bpy.types.Operator):
    bl_idname = "doa.mot_import"
    bl_label = "Import Motion"
    bl_description = "Play this motion on the model. The arrows go to the previous or next motion in the file"
    bl_options = {"REGISTER", "UNDO"}
    step: IntProperty(default=0, options={"HIDDEN"})

    def execute(self, context):
        s = context.scene.doa_settings
        path = bpy.path.abspath(s.mot_path)
        if not os.path.isfile(path):
            self.report({"ERROR"}, "Choose a .mot file first")
            return {"CANCELLED"}
        arm = _doa_body_armature(context)
        if arm is None:
            self.report({"ERROR"}, "Import a body model (e.g. aya00.tpr) first")
            return {"CANCELLED"}
        slots = _mot_used_slots(path)
        if not slots:
            self.report({"ERROR"}, "No motions in %s" % os.path.basename(path))
            return {"CANCELLED"}
        if self.step:
            later = [x for x in slots if (x > s.mot_slot if self.step > 0 else x < s.mot_slot)]
            if later:
                s.mot_slot = min(later) if self.step > 0 else max(later)
            else:
                s.mot_slot = slots[0] if self.step > 0 else slots[-1]
        elif s.mot_slot not in slots:
            s.mot_slot = min(slots, key=lambda x: abs(x - s.mot_slot))
        try:
            import_mot(path, arm, s.mot_slot, context.scene.frame_start)
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        context.scene.frame_set(context.scene.frame_start)
        self.report({"INFO"}, "Motion slot %d" % s.mot_slot)
        return {"FINISHED"}


_STAGE_TRACKS = {}


def _stage_tracks_cached(path):
    try:
        key = (os.path.abspath(path), os.path.getmtime(path))
    except OSError:
        return []
    if key not in _STAGE_TRACKS:
        _STAGE_TRACKS.clear()
        with open(path, "rb") as fh:
            _STAGE_TRACKS[key] = stage_dat_tracks(fh.read())
    return _STAGE_TRACKS[key]


def _doa_stage_armature(context):
    ob = context.active_object
    cands = ([ob] if ob is not None and ob.type == "ARMATURE" else []) + \
        [o for o in bpy.data.objects if o.type == "ARMATURE"]
    return next((o for o in cands if o.get("DOA_STAGE_DAT") and os.path.isfile(o["DOA_STAGE_DAT"])), None)


class DOA_OT_stage_motion(bpy.types.Operator):
    bl_idname = "doa.stage_motion"
    bl_label = "Load Stage Motion"
    bl_description = "Play one of the stage's own motions (people, animals, helicopter) on its skeleton"
    bl_options = {"REGISTER", "UNDO"}
    step: IntProperty(default=0, options={"HIDDEN"})

    def execute(self, context):
        s = context.scene.doa_settings
        arm = _doa_stage_armature(context)
        if arm is None:
            self.report({"ERROR"}, "Import a stage with its sXX_dat.bin first")
            return {"CANCELLED"}
        tracks = [tr[0] for tr in _stage_tracks_cached(arm["DOA_STAGE_DAT"])]
        if not tracks:
            self.report({"ERROR"}, "This stage has no motion tracks")
            return {"CANCELLED"}
        if self.step:
            later = [x for x in tracks if (x > s.stage_track if self.step > 0 else x < s.stage_track)]
            s.stage_track = (min(later) if self.step > 0 else max(later)) if later else \
                (tracks[0] if self.step > 0 else tracks[-1])
        elif s.stage_track not in tracks:
            s.stage_track = min(tracks, key=lambda x: abs(x - s.stage_track))
        skels = stage_skeletons(arm["DOA_TPR_FILE"])
        root = skels[s.stage_skel - 1][0] if 0 < s.stage_skel <= len(skels) else None
        try:
            import_stage_motion(arm, arm["DOA_STAGE_DAT"], s.stage_track, root, context.scene.frame_start)
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        context.scene.frame_set(context.scene.frame_start)
        self.report({"INFO"}, "Stage track %d" % s.stage_track)
        return {"FINISHED"}
