"""Panels: shape keys and face expressions."""

import json

import bpy

from ..faces.expressions import DOA_OT_face_area, DOA_OT_face_build, DOA_OT_face_clear, DOA_OT_face_load
from ..faces.shape_helper import DOA_OT_shape_make, _sk_mesh, _sk_rows
from .common import DOA_PT_base, _say
from .settings import _model_collection_for_safe


class DOA_PT_face(DOA_PT_base, bpy.types.Panel):
    bl_idname = "DOA_PT_face"
    bl_label = "Face Expressions"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        lay = self.layout
        ob = context.active_object
        if ob is None or ob.type != 'MESH':
            _say(lay, context, "Select the face mesh.", "INFO")
            return
        _say(lay, context, "1. In Edit Mode select the faces of the drawn eyes and press Eyes. Then do the same for the "
             "mouth. Leave out cheeks and forehead.")
        row = lay.row(align=True)
        n_e = len(json.loads(ob.get("DOA_FACE_EYES", "[]")))
        n_m = len(json.loads(ob.get("DOA_FACE_MOUTH", "[]")))
        row.operator(DOA_OT_face_area.bl_idname, text="Eyes (%d)" % n_e, icon="HIDE_OFF").part = 'eyes'
        row.operator(DOA_OT_face_area.bl_idname, text="Mouth (%d)" % n_m, icon="MESH_PLANE").part = 'mouth'
        if not len(ob.doa_face_shapes):
            return
        _say(lay, context, "2. Pick a picture for each expression.")
        lay.operator(DOA_OT_face_load.bl_idname, icon="FILE_FOLDER")
        for part in ("eyes", "mouth"):
            box = lay.box()
            box.label(text=part.capitalize() + " (empty = no change)")
            for it in ob.doa_face_shapes:
                if it.part == part:
                    row = box.row(align=True)
                    row.label(text=it.label)
                    row.prop(it, "image", text="")
        _say(lay, context, "3. Put them on the face.")
        row = lay.row(align=True)
        row.scale_y = 1.3
        row.operator(DOA_OT_face_build.bl_idname, icon="CHECKMARK")
        row.operator(DOA_OT_face_clear.bl_idname, text="", icon="X")
        _say(lay, context, "Load a motion to see when the game shows them.", "INFO")


class DOA_PT_shapes(DOA_PT_base, bpy.types.Panel):
    """v3.90.24"""
    bl_idname = "DOA_PT_shapes"
    bl_label = "Face / Hand Shape Keys"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        lay = self.layout
        ob = _sk_mesh(context)
        if ob is None:
            _say(lay, context, "Select the face or hand mesh.", "INFO")
            return
        rows = _sk_rows(_model_collection_for_safe(context))
        sc = context.scene
        lay.prop(sc, "doa_sk_part", expand=True)
        names = rows.get(sc.doa_sk_part) or []
        if not names:
            _say(lay, context, "The game has no shapes of this kind for this model.", "INFO")
            if sc.doa_sk_part in ('eyes', 'mouth'):
                _say(lay, context, "Faces are in the head file, for example ayaAA or kasAA.")
            return
        have = ob.data.shape_keys.key_blocks if ob.data.shape_keys else {}
        lay.prop(sc, "doa_sk_strength", slider=True)
        row = lay.row(align=True)
        row.scale_y = 1.3
        for a, t in (('ALL', "Make All"), ('MISSING', "Make Missing (%d)" % sum(n not in have for n in names))):
            op = row.operator(DOA_OT_shape_make.bl_idname, text=t, icon="SHAPEKEY_DATA" if a == 'ALL' else "NONE")
            op.action, op.part = a, sc.doa_sk_part
        box = lay.box().column(align=True)
        box.label(text="Buttons: pose, store the pose, copy")
        for n in names:
            r = box.row(align=True)
            r.label(text=n.split(" - ", 1)[-1], icon="CHECKMARK" if n in have else "BLANK1")
            for a, ic in (('POSE', "POSE_HLT"), ('STORE', "FILE_TICK"), ('COPY', "COPYDOWN")):
                op = r.operator(DOA_OT_shape_make.bl_idname, text="", icon=ic)
                op.action, op.part, op.key = a, sc.doa_sk_part, n
        op = lay.operator(DOA_OT_shape_make.bl_idname, text="Finish: Weights to Hand / Head", icon="GROUP_VERTEX")
        op.action, op.part = 'FOLD', sc.doa_sk_part
