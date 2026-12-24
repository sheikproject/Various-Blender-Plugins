"""The Import Model or Stage button."""

import bpy
from bpy.props import BoolProperty, StringProperty
from bpy_extras.io_utils import ImportHelper

from .model import import_now


class IMPORT_OT_tpr(bpy.types.Operator, ImportHelper):
    bl_idname = "import_scene.tpr42"
    bl_description = "Open a character, item or stage of the game (.tpr, .tp) or a stage of Dead or Alive 2 Ultimate (.xpr)"
    bl_label = "Import Model or Stage"
    filename_ext = ".tpr"
    filter_glob: StringProperty(
        default="*.tpr;*.tp;*.gmd;*.xpr",
        options={"HIDDEN"},
    )

    load_textures: BoolProperty(
        name="Load textures",
        description="Extract and build Blender materials",
        default=True,
    )
    make_smooth: BoolProperty(
        name="Smooth shading",
        description="Mark imported polygons smooth",
        default=True,
    )
    sew_submeshes: BoolProperty(
        name="Sew sharp edges",
        description="Kept for compatibility; imported parts remain CAT-separated",
        default=False,
    )
    create_skeleton: BoolProperty(
        name="Import skeleton",
        description="Build the CAT/HieLay armature",
        default=True,
    )
    xray_bones: BoolProperty(
        name="Bones in front",
        description="Display the armature through the mesh",
        default=True,
    )
    filepath: StringProperty(
        name="File Path",
        description="Path of the TPR file",
        maxlen=1024,
        default="",
    )

    def execute(self, context):
        try:
            import_now([
                self.filepath,
                self.load_textures,
                self.sew_submeshes,
                self.xray_bones,
                self.create_skeleton,
                True,   # import_low_poly - always import every CAT tier
                True,   # import_shadow_poly
                True,   # import_other
                self.make_smooth,
            ])
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            raise
        self.report({"INFO"}, "TPR import finished")
        return {"FINISHED"}

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}
