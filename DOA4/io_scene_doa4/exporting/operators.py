"""The Export TPR button."""

import json

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, StringProperty
from bpy_extras.io_utils import ExportHelper

from .. import bl_info
from .model import export_model
from .options import LOD_MODE_ITEMS
from .scene import _model_collection_for
from ..materials.nodes import DOA_ROLE_LABELS


class EXPORT_OT_tpr(bpy.types.Operator, ExportHelper):
    """Export every mesh in the model's collections (imported, edited,
    joined or new) into the TPR"""
    bl_idname = "export_scene.doa_tpr"
    bl_label = "Export TPR"
    bl_description = "Write the model with all your changes to a .tpr file, and its .cat file beside it"
    bl_options = {'REGISTER'}
    filename_ext = ".tpr"
    filter_glob: StringProperty(default="*.tpr", options={'HIDDEN'})

    filepath: StringProperty(name="Output TPR", subtype='FILE_PATH')
    allow_grow: BoolProperty(name="Allow file growth", default=True,
                             description="Append data that no longer fits at the end of the TPR. "
                                         "Off keeps the file size and fails if it doesn't fit")
    write_textures: BoolProperty(name="Write textures", default=True,
                                 description="Also write new and changed textures. Off: the textures in the file stay")
    lod_mode: EnumProperty(name="Low poly / shadow models", default='OFF', items=LOD_MODE_ITEMS)
    remove_unused: BoolProperty(name="Only used materials", default=True,
                                description="Leave out materials and textures that nothing uses any more, "
                                            "so the file stays small")
    game_xex: StringProperty(name="Game xex", subtype='FILE_PATH', default="",
                             description="default.xex the stage's collision counts / start are patched into "
                                         "(empty: the default.xex in or above the stage's folder)")
    stage_slot: StringProperty(name="Stage slot", default="")
    stage_menu: StringProperty(name="Menu entry", default="NONE")
    stage_name: StringProperty(name="Stage name", default="")
    stage_picture: StringProperty(name="Picture", default="")
    stage_below: StringProperty(name="Stage below", default="")
    stage_hidden: BoolProperty(name="Only reached by falling", default=False)
    stage_patches: StringProperty(name="Game patches", default="DOA4MODS")
    stage_split: FloatProperty(name="Split triangles over (m)", default=0.0, min=0.0)
    stage_keep: StringProperty(name="Keep stage objects", default="")
    stage_cull: StringProperty(name="Culling", default="MATERIAL")

    def invoke(self, context, event):
        try:
            col = _model_collection_for(context)
            self.filepath = str(col['DOA_TPR_FILE'])
        except Exception:
            pass
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        try:
            if context.mode != 'OBJECT':
                bpy.ops.object.mode_set(mode='OBJECT')
            col = _model_collection_for(context)
            rep = export_model(context, col, self.filepath, self.allow_grow, self.write_textures, self.lod_mode,
                               self.remove_unused, self.game_xex,
                               '' if self.stage_slot in ('', 'SAME') else self.stage_slot, self.stage_menu,
                               stage_name=self.stage_name, stage_picture=bpy.path.abspath(self.stage_picture),
                               stage_below=self.stage_below, stage_hidden=self.stage_hidden,
                               stage_patches=self.stage_patches, stage_split=self.stage_split,
                               stage_keep=self.stage_keep, stage_cull=self.stage_cull)
            print("DOA4 export:", json.dumps({k: v for k, v in rep.items() if k != 'warnings' and not k.startswith('_')}, default=str))
            for w in rep['warnings']:
                print("DOA4 export warning:", w)
            grown = rep['size_after'] - rep['size_before']
            msg = ("TPR export (plugin %d.%d.%d): " % tuple(bl_info["version"])) + ("%d pieces written, %d hidden, %d new materials, %d new textures, "
                   "%d textures updated; %s" % (
                       len(rep['written']), len(rep['hidden']), rep['new_blocks'], rep['new_textures'],
                       len(rep['textures_written']),
                       ("file grew by %d KB" % (grown // 1024)) if grown else "same file size"))
            if rep.get('removed_materials') or rep.get('removed_textures'):
                msg += "; %d unused materials and %d textures left out" % (
                    rep.get('removed_materials', 0), rep.get('removed_textures', 0))
            if rep.get('lod_rebuilt'):
                msg += "; %s rebuilt from high-poly" % "/".join(rep['lod_rebuilt'])
            _made = sum(1 for w in rep['warnings'] if w.startswith("physics chain ") and ": made (" in w)
            _lost = [w.split("(", 1)[1].split(")", 1)[0] for w in rep['warnings']
                     if w.startswith("physics chain ") and "not made" in w]
            if _made or _lost:
                msg += "; %d physics chains made" % _made
                if _lost:
                    msg += ", %d NOT (no weights: %s%s)" % (len(_lost), ", ".join(_lost[-3:]),
                                                            " ..." if len(_lost) > 3 else "")
            if '_too_big' in rep:
                msg += "; %d KB is over the game's own %d KB: needs the doa4mods plugin (DOA4Mods folder)" % rep['_too_big']
            if '_bust_points' in rep:
                msg += "; bust moves %d points" % rep['_bust_points']
            if rep['warnings']:
                msg += " (%d warnings, see console)" % len(rep['warnings'])
            self.report({'WARNING'} if rep['warnings'] else {'INFO'}, msg)
            return {'FINISHED'}
        except Exception as exc:
            import traceback
            traceback.print_exc()
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


class EXPORT_OT_tpr_material_audit(bpy.types.Operator):
    """Print the imported material texture roles to the Blender console."""
    bl_idname = "object.doa_tpr_material_audit"
    bl_label = "Audit DOA4 TPR Material Maps"
    bl_description = "Print what each texture of the model is used for to Blender's console"

    def execute(self, context):
        ob = context.active_object
        if ob is None:
            self.report({'ERROR'}, "Select an imported TPR mesh")
            return {'CANCELLED'}
        print("\n=== DOA4 material audit: %s ===" % ob.name)
        for slot_index, slot in enumerate(ob.material_slots):
            mat = slot.material
            print("Material", slot_index, mat.name if mat else '<none>')
            if not mat or not mat.use_nodes:
                continue
            for node in mat.node_tree.nodes:
                if node.bl_idname != 'ShaderNodeTexImage' or node.image is None:
                    continue
                print("  %-16s %-22s game texture %s, map type %s, UV slot %s" % (
                      DOA_ROLE_LABELS.get(node.get('DOA_ROLE', ''), node.label or node.name), node.image.name,
                      node.get('DOA_TEX_GLOBAL_INDEX', '-'), node.get('DOA_MAP_TYPE', '-'),
                      node.get('DOA_TEX_SLOT', '-')))
        self.report({'INFO'}, "Material audit printed to the Blender console")
        return {'FINISHED'}
