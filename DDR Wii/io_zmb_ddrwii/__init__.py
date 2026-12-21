bl_info = {
    "name": "DDR Wii ZMB/ZAB",
    "author": "Reverse-engineered from DDR Wii",
    "version": (1, 14, 0),
    "blender": (3, 0, 0),
    "location": "File > Import/Export  |  3D View > Sidebar (N) > DDR Wii",
    "description": "Import/export HP2-HP5, Winx and DDR Wii character/stage ZMB, whole stage/character .bin files, TPL textures and custom ZAB animations",
    "category": "Import-Export",
}

import os

import bpy
from bpy.props import StringProperty, BoolProperty, FloatProperty, IntProperty, CollectionProperty, EnumProperty
from bpy_extras.io_utils import ImportHelper, ExportHelper
from bpy.types import PropertyGroup

from . import zmb_reader
from . import zmb_writer
from . import zmb_stage_writer
from . import zab_reader
from . import zab_writer
from . import ui_bin_textures
from . import ui_stage_params
from . import ui_material_passes


# ─────────────────────────────────────────────────────────────────────────────
# Texture Slot property group
# Stored on the armature object as a CollectionProperty.
# Each slot maps tex_idx (position in list) → texture name used in the ZMB.
# The exporter iterates this list in order so tex[0]=slot[0].name, etc.
# ─────────────────────────────────────────────────────────────────────────────

def _tex_slot_renamed(self, context):
    """Renaming a slot renames the images / material nodes that show it, so the
    new name is what every exporter writes."""
    old, new = self.prev_name, self.tex_name
    self.prev_name = new
    if not old or old == new:
        return
    arm = self.id_data
    try:
        index = next(i for i, s in enumerate(arm.ddrwii_tex_slots) if s == self)
    except StopIteration:
        return
    from . import zmb_texnames
    zmb_texnames.rename_everywhere(arm, index, old, new)


class DDRWii_TexSlot(PropertyGroup):
    tex_name: StringProperty(
        name="Texture Name",
        description="Texture name written in the ZMB (e.g. body.tga, at most 31 "
                    "characters). The game loads TPL textures by INDEX matching this "
                    "list. Renaming also renames the images that show this slot",
        default="",
        update=_tex_slot_renamed,
    )
    prev_name: StringProperty(options={"HIDDEN"})


class DDRWII_OT_TexSlotAdd(bpy.types.Operator):
    bl_idname  = "ddrwii.tex_slot_add"
    bl_label   = "Add Texture Slot"
    bl_description = "Add a new texture slot to the ordered list"
    def execute(self, context):
        arm = context.active_object
        if arm and arm.type == 'ARMATURE':
            arm.ddrwii_tex_slots.add()
        return {'FINISHED'}


class DDRWII_OT_TexSlotRemove(bpy.types.Operator):
    bl_idname  = "ddrwii.tex_slot_remove"
    bl_label   = "Remove Texture Slot"
    bl_description = "Remove the selected texture slot"
    index: IntProperty()
    def execute(self, context):
        arm = context.active_object
        if arm and arm.type == 'ARMATURE':
            arm.ddrwii_tex_slots.remove(self.index)
        return {'FINISHED'}


class DDRWII_OT_TexSlotMoveUp(bpy.types.Operator):
    bl_idname  = "ddrwii.tex_slot_move_up"
    bl_label   = "Move Up"
    bl_description = "Move this texture slot up (lower index)"
    index: IntProperty()
    def execute(self, context):
        arm = context.active_object
        if arm and arm.type == 'ARMATURE' and self.index > 0:
            arm.ddrwii_tex_slots.move(self.index, self.index - 1)
        return {'FINISHED'}


class DDRWII_OT_TexSlotMoveDown(bpy.types.Operator):
    bl_idname  = "ddrwii.tex_slot_move_down"
    bl_label   = "Move Down"
    bl_description = "Move this texture slot down (higher index)"
    index: IntProperty()
    def execute(self, context):
        arm = context.active_object
        if arm and arm.type == 'ARMATURE':
            slots = arm.ddrwii_tex_slots
            if self.index < len(slots) - 1:
                slots.move(self.index, self.index + 1)
        return {'FINISHED'}


class DDRWII_OT_TexSlotAutoFill(bpy.types.Operator):
    bl_idname  = "ddrwii.tex_slot_autofill"
    bl_label   = "Auto-Fill from Meshes"
    bl_description = ("Clear the list and repopulate from the textures found "
                      "in meshes attached to this armature")
    def execute(self, context):
        arm = context.active_object
        if not arm or arm.type != 'ARMATURE':
            self.report({'WARNING'}, "Select an armature first"); return {'CANCELLED'}
        import os, json
        seen = []
        # Preserve the exact source order first. Animated eye/mouth frames may
        # not all be loaded as Blender images at the current timeline frame.
        try:
            for name in json.loads(arm.get("zmb_texture_names_json", "[]")):
                if name not in seen:
                    seen.append(name)
        except Exception:
            pass
        for obj in bpy.data.objects:
            if obj.type != 'MESH': continue
            if obj.parent != arm and not any(m.object == arm for m in obj.modifiers if m.type=='ARMATURE'):
                continue
            for slot in obj.material_slots:
                m = slot.material
                if not m or not m.use_nodes: continue
                for nd in m.node_tree.nodes:
                    if nd.type != 'TEX_IMAGE':
                        continue
                    try:
                        for _nm in json.loads(nd.get("zmb_texture_anim_names", "[]")):
                            if _nm not in seen:
                                seen.append(_nm)
                    except Exception:
                        pass
                    _nm = ""
                    if nd.image:
                        _nm = nd.image.name
                    elif nd.label and not nd.label.startswith("ZMB animated:"):
                        _nm = nd.label
                    if _nm:
                        while os.path.splitext(_nm)[1]: _nm = os.path.splitext(_nm)[0]
                        base = _nm + '.tga'
                        if base not in seen: seen.append(base)
        arm.ddrwii_tex_slots.clear()
        for nm in seen:
            s = arm.ddrwii_tex_slots.add()
            s.tex_name = nm
        self.report({'INFO'}, f"Found {len(seen)} texture(s)")
        return {'FINISHED'}


# ─────────────────────────────────────────────────────────────────────────────
# ZMB Import operator
# ─────────────────────────────────────────────────────────────────────────────

class ZMB_OT_Import(bpy.types.Operator, ImportHelper):
    bl_idname = "import_mesh.zmb_ddrwii"
    bl_label  = "Import DDR Wii ZMB"
    bl_description = "Load a Dance Dance Revolution Wii .zmb model file"
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".zmb"
    filter_glob: StringProperty(default="*.zmb", options={"HIDDEN"})

    import_skeleton: BoolProperty(
        name="Import Skeleton",
        description="Create an armature from the bone hierarchy",
        default=True,
    )
    import_all_submeshes: BoolProperty(
        name="Import All Sub-meshes",
        description="Import every material sub-mesh",
        default=True,
    )
    force_stage: BoolProperty(
        name="Force Stage Stream Layout",
        description="Use stage position/normal/RGBA8/UV streams even when the node name is not stage-like",
        default=False,
        options={"HIDDEN"},
    )
    load_textures: BoolProperty(
        name="Load TPL Textures",
        description="Decode the TPL that holds this block's texture slots (same name, the "
                    "next numbered block, or the only TPL with a matching slot count) and "
                    "apply its GX wrap/filter modes. Images you already loaded by name win",
        default=True,
    )
    tpl_path: StringProperty(
        name="TPL Override",
        description="Optional explicit .tpl for the texture slots",
        default="",
        subtype="FILE_PATH",
    )
    shading_style: EnumProperty(
        name="Shading",
        description="How materials are previewed",
        items=(
            ("GAME", "Game (unlit)",
             "Texture x vertex color, as CzanModel renders it: textured passes' "
             "lighting registers are forced to white at load, so lighting saturates"),
            ("LIT", "Lit preview", "Use a Principled BSDF so the model reacts to scene lights"),
        ),
        default="GAME",
    )

    def execute(self, context):
        try:
            zmb_reader.load(context, self.filepath,
                            import_skeleton=self.import_skeleton,
                            import_all_submeshes=self.import_all_submeshes,
                            force_stage=self.force_stage,
                            load_textures=self.load_textures,
                            tpl_path=self.tpl_path,
                            shading_style=self.shading_style)
            self.report({"INFO"}, f"ZMB imported: {self.filepath}")
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            import traceback; traceback.print_exc()
        return {"FINISHED"}


# ─────────────────────────────────────────────────────────────────────────────
# ZAB Import operator
# ─────────────────────────────────────────────────────────────────────────────

class ZAB_OT_Import(bpy.types.Operator, ImportHelper):
    bl_idname = "import_anim.zab_ddrwii"
    bl_label  = "Import DDR Wii ZAB"
    bl_description = "Load a Dance Dance Revolution Wii .zab animation file onto the active armature"
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".zab"
    filter_glob: StringProperty(default="*.zab", options={"HIDDEN"})

    fps: FloatProperty(
        name="FPS",
        description="ZAB playback rate. CZAN animations use 60 ticks per second",
        default=60.0,
        min=1.0,
        max=120.0,
    )

    load_numbered_playlist: BoolProperty(
        name="Load Numbered ZAB Playlist",
        description=(
            "Load the contiguous numbered files sharing this name, such as "
            "Mot1.zab, Mot2.zab, Mot3.zab, and concatenate their metadata-defined "
            "inclusive tick ranges into one Blender Action"
        ),
        default=False,
    )

    def execute(self, context):
        try:
            imported, skipped, last_frame, segment_count = zab_reader.load_zab(
                context,
                self.filepath,
                fps=self.fps,
                load_numbered_playlist=self.load_numbered_playlist,
            )
            context.scene.frame_end = max(context.scene.frame_end, last_frame)
            self.report({"INFO"},
                f"ZAB imported: {imported} exact-name channels, {skipped} skipped, "
                f"{segment_count} segment(s), last frame {last_frame}.")
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            import traceback; traceback.print_exc()
        return {"FINISHED"}


# ─────────────────────────────────────────────────────────────────────────────
# ZAB Export operator
# ─────────────────────────────────────────────────────────────────────────────

class ZAB_OT_Export(bpy.types.Operator, ExportHelper):
    bl_idname = "export_anim.zab_ddrwii"
    bl_label = "Export DDR Wii ZAB"
    bl_description = (
        "Export the active Blender Action as a CZAN ZAB using the matching "
        "source ZMB hierarchy and exact node names"
    )
    bl_options = {"REGISTER"}

    filename_ext = ".zab"
    filter_glob: StringProperty(default="*.zab", options={"HIDDEN"})

    source_zmb: StringProperty(
        name="Source ZMB",
        description=(
            "Matching ZMB used as the authority for channel names, hierarchy and "
            "bind matrices. Leave empty to use the path stored on the armature"
        ),
        default="",
        subtype="FILE_PATH",
    )
    template_zab: StringProperty(
        name="Template ZAB",
        description=(
            "Optional retail ZAB whose unknown header metadata, channel order and "
            "flags are preserved. Imported Actions select their source automatically"
        ),
        default="",
        subtype="FILE_PATH",
    )
    tick_rate: IntProperty(
        name="Ticks per Second",
        description="CZAN animation sampling rate; retail ZAB animations use 60",
        default=60, min=1, max=240,
    )
    use_scene_range: BoolProperty(
        name="Use Scene Frame Range",
        description="Export scene Start/End instead of the active Action's range",
        default=False,
    )
    only_animated_bones: BoolProperty(
        name="Only Directly Animated Bones",
        description=(
            "Export only bones with Action F-curves and their ancestors. Disabled "
            "exports every source-mapped node, which is safest for constraints"
        ),
        default=False,
    )
    reduce_constant_tracks: BoolProperty(
        name="Reduce Constant Tracks",
        description="Store unchanging translation, rotation and scale as endpoint keys",
        default=True,
    )
    constant_tolerance: FloatProperty(
        name="Constant Tolerance",
        description="Maximum component difference considered an unchanging track",
        default=1.0e-6, min=0.0, max=0.01, precision=7,
    )
    write_object_indices: BoolProperty(
        name="Write Node Indices",
        description=(
            "Write ZMB node indices into channels without template metadata. Retail "
            "HP/Winx files normally use -1 and resolve exact channel names"
        ),
        default=False,
    )

    def invoke(self, context, event):
        obj = context.active_object
        arm = obj if obj and obj.type == "ARMATURE" else (
            obj.parent if obj and obj.parent and obj.parent.type == "ARMATURE" else None)
        if arm is not None:
            source = str(arm.get("zmb_source_path", ""))
            if source:
                self.source_zmb = source
            action = arm.animation_data.action if arm.animation_data else None
            if action is not None:
                try:
                    import json as _json
                    segments = _json.loads(str(action.get("zab_segments_json", "")))
                    if segments and segments[0].get("path"):
                        self.template_zab = str(segments[0]["path"])
                except Exception:
                    pass
                if not self.filepath:
                    self.filepath = action.name.rsplit("_", 1)[0] + ".zab"
        return super().invoke(context, event)

    def execute(self, context):
        try:
            result = zab_writer.save(
                context, self.filepath,
                source_zmb=self.source_zmb.strip() or None,
                template_zab=self.template_zab.strip() or None,
                tick_rate=self.tick_rate,
                use_scene_range=self.use_scene_range,
                only_animated_bones=self.only_animated_bones,
                reduce_constant_tracks=self.reduce_constant_tracks,
                constant_tolerance=self.constant_tolerance,
                write_object_indices=self.write_object_indices,
            )
            self.report({"INFO"},
                f"ZAB exported: {result['channels']} channels, "
                f"{result['frame_count']} inclusive frames, {result['bytes']} bytes")
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            import traceback; traceback.print_exc()
            return {"CANCELLED"}
        return {"FINISHED"}


# ─────────────────────────────────────────────────────────────────────────────
# ZMB Export operator
# ─────────────────────────────────────────────────────────────────────────────

class ZMB_OT_Export(bpy.types.Operator, ExportHelper):
    bl_idname = "export_mesh.zmb_ddrwii"
    bl_label  = "Export DDR Wii ZMB"
    bl_description = "Save the selected object as a DDR Wii .zmb model file"
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".zmb"
    filter_glob: StringProperty(default="*.zmb", options={"HIDDEN"})

    zmb_source: StringProperty(
        name="Source ZMB",
        description="Path to the original ZMB file to base the export on. "
                    "Required when all meshes are Blender-native (no source ZMB mesh). "
                    "Leave empty to auto-detect from imported meshes or armature.",
        default="",
        subtype="FILE_PATH",
    )

    def invoke(self, context, event):
        # Pre-fill zmb_source from the active armature if available
        for o in ([context.active_object] + list(context.selected_objects)):
            if o is None: continue
            arm = o if o.type == "ARMATURE" else (o.parent if o.parent and o.parent.type == "ARMATURE" else None)
            if arm:
                sp = arm.get("zmb_source_path","")
                if sp:
                    self.zmb_source = sp
                    break
        return super().invoke(context, event)

    def execute(self, context):
        active = context.active_object

        # Accept: active mesh, active armature, or any selected mesh/armature
        obj = None
        if active is not None:
            if active.type == "MESH":
                obj = active
            elif active.type == "ARMATURE":
                # Use first mesh child of the armature
                for child in active.children:
                    if child.type == "MESH":
                        obj = child
                        break

        # Fallback: any selected mesh
        if obj is None:
            for o in context.selected_objects:
                if o.type == "MESH":
                    obj = o
                    break

        if obj is None:
            self.report({"ERROR"}, "Select a mesh or armature to export.")
            return {"CANCELLED"}

        try:
            zmb_writer.save(context, self.filepath, obj,
                            explicit_src=self.zmb_source.strip() or None)
            self.report({"INFO"}, f"ZMB exported: {self.filepath}")
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            import traceback; traceback.print_exc()
        return {"FINISHED"}


# ─────────────────────────────────────────────────────────────────────────────
# Stage ZMB Export operator
# ─────────────────────────────────────────────────────────────────────────────

class ZMB_OT_ExportStage(bpy.types.Operator, ExportHelper):
    bl_idname = "export_mesh.zmb_ddrwii_stage"
    bl_label  = "Export Stage ZMB"
    bl_description = "Save the selected stage model using the stage-only ZMB exporter"
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".zmb"
    filter_glob: StringProperty(default="*.zmb", options={"HIDDEN"})

    zmb_source: StringProperty(
        name="Source Stage ZMB",
        description="Original stage ZMB file to preserve texture/material/node layout from.",
        default="",
        subtype="FILE_PATH",
    )

    def invoke(self, context, event):
        for o in ([context.active_object] + list(context.selected_objects)):
            if o is None:
                continue
            sp = o.get("zmb_source_path", "")
            if not sp and o.parent:
                sp = o.parent.get("zmb_source_path", "")
            if sp:
                self.zmb_source = sp
                break
        return super().invoke(context, event)

    def execute(self, context):
        obj = context.active_object
        if obj is None:
            for o in context.selected_objects:
                if o.type in {"MESH", "ARMATURE"}:
                    obj = o
                    break
        if obj is None:
            self.report({"ERROR"}, "Select a stage mesh or stage armature to export.")
            return {"CANCELLED"}
        try:
            zmb_stage_writer.save(context, self.filepath, obj,
                                  explicit_src=self.zmb_source.strip() or None)
            self.report({"INFO"}, f"Stage ZMB exported: {self.filepath}")
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            import traceback; traceback.print_exc()
            return {"CANCELLED"}
        return {"FINISHED"}


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar panel  (N-panel > "DDR Wii" tab)
# ─────────────────────────────────────────────────────────────────────────────

class DDRWII_PT_CharacterPanel(bpy.types.Panel):
    """Character models — skinned meshes with bones (CHRxxx_body / head)."""
    bl_label       = "Character Model"
    bl_idname      = "DDRWII_PT_character"
    bl_space_type  = "VIEW_3D"
    bl_region_type = "UI"
    bl_category    = "DDR Wii"

    def draw(self, context):
        layout = self.layout
        col = layout.column(align=True)

        col.label(text="ZMB / ZAB", icon="MESH_DATA")
        col.operator(ZMB_OT_Import.bl_idname,    text="Import ZMB",  icon="IMPORT")
        col.operator(ZMB_OT_Export.bl_idname,    text="Export ZMB",  icon="EXPORT")
        col.separator()
        col.operator(ZAB_OT_Import.bl_idname,    text="Import ZAB",  icon="ARMATURE_DATA")
        col.operator(ZAB_OT_Export.bl_idname,    text="Export ZAB",  icon="EXPORT")

        col.separator()
        col.label(text="Custom Mesh", icon="OUTLINER_OB_MESH")
        col.operator(ZMB_OT_AttachMesh.bl_idname, text="Attach Mesh to Armature", icon="LINKED")

        col.separator()
        col.label(text="Skeleton Tools", icon="BONE_DATA")
        col.operator(DDRWII_OT_MatchBones.bl_idname,
                     text="Match Bones to Reference ZMB", icon="SNAP_ON")

        col.separator()
        col.label(text="Porting", icon="FILE_REFRESH")
        col.operator(DDRWII_OT_ConvertFaceHP5.bl_idname,
                     text="Convert HP2-HP4 Face to HP5", icon="SHADING_TEXTURE")


class DDRWII_PT_TexTablePanel(bpy.types.Panel):
    """Ordered texture table for ZMB export.
    tex[0] in the ZMB = slot[0] here, tex[1] = slot[1], etc.
    The game loads TPL textures by index, so order must match the .tpl file."""
    bl_label       = "Texture Table"
    bl_idname      = "DDRWII_PT_tex_table"
    bl_space_type  = "VIEW_3D"
    bl_region_type = "UI"
    bl_category    = "DDR Wii"
    bl_parent_id   = "DDRWII_PT_character"
    bl_options     = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        arm = context.active_object
        if not arm or arm.type != 'ARMATURE':
            layout.label(text="Select an armature", icon="INFO")
            return

        slots = arm.ddrwii_tex_slots
        layout.operator(DDRWII_OT_TexSlotAutoFill.bl_idname,
                        text="Auto-Fill from Meshes", icon="FILE_REFRESH")

        box = layout.box()
        if not slots:
            box.label(text="No texture slots defined", icon="ERROR")
        for i, slot in enumerate(slots):
            row = box.row(align=True)
            row.label(text=f"[{i:02d}]", icon="TEXTURE")
            row.prop(slot, "tex_name", text="",
                     icon="ERROR" if len(slot.tex_name) > 31 else "NONE")
            # Move up/down
            up   = row.operator(DDRWII_OT_TexSlotMoveUp.bl_idname,   text="", icon="TRIA_UP")
            down = row.operator(DDRWII_OT_TexSlotMoveDown.bl_idname,  text="", icon="TRIA_DOWN")
            rm   = row.operator(DDRWII_OT_TexSlotRemove.bl_idname,    text="", icon="X")
            up.index = i; down.index = i; rm.index = i

        row = layout.row()
        row.operator(DDRWII_OT_TexSlotAdd.bl_idname, text="Add Slot", icon="ADD")



# ─────────────────────────────────────────────────────────────────────────────
# Material settings panel
# User-discovered flags at mat entry +0x10 and +0x11:
#   +0x10 byte: 0x01 = shaded,  0x00 = shadeless
#   +0x11 byte: 0x00 = backface culling ON, 0x01 = OFF/raw no-cull
# ─────────────────────────────────────────────────────────────────────────────

class DDRWII_PT_MatPanel(bpy.types.Panel):
    """Per-material ZMB rendering flags (shading, backface culling)."""
    bl_label       = "Material Settings"
    bl_idname      = "DDRWII_PT_mat_settings"
    bl_space_type  = "VIEW_3D"
    bl_region_type = "UI"
    bl_category    = "DDR Wii"
    bl_parent_id   = "DDRWII_PT_character"
    bl_options     = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        obj = context.active_object
        if not obj or obj.type not in ('MESH', 'ARMATURE'):
            layout.label(text="Select a mesh or armature", icon="INFO")
            return
        # Collect materials from active mesh or all meshes under active armature
        mats = []
        if obj.type == 'MESH':
            mats = [s.material for s in obj.material_slots if s.material]
        elif obj.type == 'ARMATURE':
            seen = set()
            for child in obj.children:
                if child.type == 'MESH':
                    for s in child.material_slots:
                        if s.material and s.material.name not in seen:
                            mats.append(s.material)
                            seen.add(s.material.name)
        if not mats:
            layout.label(text="No materials found", icon="INFO")
            return
        for mat in mats:
            box = layout.box()
            row = box.row()
            row.label(text=mat.name, icon="MATERIAL")
            col = box.column(align=True)
            col.prop(mat, "ddrwii_shading", text="Shading Mode")
            col.prop(mat, "ddrwii_backface_culling", text="Culling Mode")
            col.prop(mat, "ddrwii_blend_mode", text="Blend")
            if mat.ddrwii_blend_mode != '0':
                col.prop(mat, "ddrwii_alpha_test_any", text="Alpha Test > 0 (else > 160)")
            col.prop(mat, "ddrwii_preview_material_animation", text="Preview Material Animation")
            if bool(mat.get("zmb_video_monitor", False)) or mat.ddrwii_video_monitor:
                monitor = col.box()
                monitor.label(text="Runtime Movie Monitor", icon="SEQUENCE")
                monitor.prop(mat, "ddrwii_video_monitor", text="Treat as THP Monitor")
                monitor.prop(mat, "ddrwii_thp_path", text="Associated THP")
                monitor.label(text="THP path is runtime metadata; ZMB keeps only the monitor texture slot.", icon="INFO")
            if mat.get("zmb_material_metadata_valid", False):
                meta = col.column(align=True)
                meta.label(text=f"Root: {int(mat.get('zmb_mat_idx', 0))}  "
                                f"v{float(mat.get('zmb_material_version', 0.0)):.1f}")
                if mat.get("zmb_reflection_texture", ""):
                    meta.label(text=f"Reflection: {mat.get('zmb_reflection_texture')}", icon="SHADING_RENDERED")
                try:
                    import json as _json
                    _root = _json.loads(mat.get("zmb_material_json", "{}"))
                    _passes = []
                    def _walk(_p):
                        _passes.append(_p)
                        for _c in _p.get("children", []): _walk(_c)
                    _walk(_root)
                    _anim = [p for p in _passes if p.get("texture_anim_count", 0)]
                    _uv = [p for p in _passes if p.get("uv_anim_count", 0)
                           or abs(float(p.get("uv_scroll_u", p.get("uv_scroll_rate", 0.0)))) > 1e-12
                           or abs(float(p.get("uv_scroll_v", 0.0))) > 1e-12]
                    if _anim:
                        meta.label(text="Texture animation: " + ", ".join(
                            f"{p.get('texture_anim_count')} frames" for p in _anim), icon="RENDER_ANIMATION")
                    if _uv:
                        meta.label(text="UV animation keyed on the ZMB texture-matrix node", icon="UV")
                except Exception:
                    pass


# ─────────────────────────────────────────────────────────────────────────────
# Bone Match-by-Location operator
# ─────────────────────────────────────────────────────────────────────────────

class DDRWII_OT_MatchBones(bpy.types.Operator):
    """Rename bones (and vertex groups on child meshes) in the active armature
    so each bone takes the name of the nearest bone in a chosen reference
    armature that is also in the scene."""
    bl_idname      = "ddrwii.match_bones"
    bl_label       = "Match Bones to Reference"
    bl_description = ("Rename every bone in the active armature to the name of "
                      "the nearest-position bone in the chosen reference armature, "
                      "then rename matching vertex groups on all child meshes.")
    bl_options = {'REGISTER', 'UNDO'}

    def _arm_items(self, context):
        act = context.active_object
        act_nm = act.name if act else ""
        items = [(o.name, o.name, "") for o in bpy.data.objects
                 if o.type == 'ARMATURE' and o.name != act_nm]
        return items or [("__NONE__", "(no other armatures in scene)", "")]

    ref_armature: bpy.props.EnumProperty(
        name="Reference Armature",
        description="Armature already in the scene whose bone names are the target",
        items=_arm_items,
    )
    distance_threshold: FloatProperty(
        name="Max Distance",
        description="Bones farther than this (Blender units) are not renamed",
        default=0.5, min=0.0, soft_max=5.0,
    )
    rename_vertex_groups: BoolProperty(
        name="Also Rename Vertex Groups",
        description="Rename matching vertex groups on child meshes in lockstep",
        default=True,
    )

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=340)

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "ref_armature")
        layout.prop(self, "distance_threshold")
        layout.prop(self, "rename_vertex_groups")

    def execute(self, context):
        import mathutils

        arm_obj = context.active_object
        if not arm_obj or arm_obj.type != 'ARMATURE':
            self.report({'ERROR'}, "Active object must be an armature"); return {'CANCELLED'}

        if self.ref_armature == "__NONE__":
            self.report({'ERROR'}, "No reference armature available"); return {'CANCELLED'}

        ref_obj = bpy.data.objects.get(self.ref_armature)
        if not ref_obj or ref_obj.type != 'ARMATURE':
            self.report({'ERROR'}, f"Armature not found: {self.ref_armature}"); return {'CANCELLED'}

        # Reference bone positions (head in local/bone space)
        ref_bones = {b.name: b.head_local for b in ref_obj.data.bones}
        if not ref_bones:
            self.report({'WARNING'}, "Reference armature has no bones"); return {'CANCELLED'}

        # Build rename map
        rename_map = {}
        for bone in arm_obj.data.bones:
            bpos = bone.head_local
            best_name, best_dist = None, self.distance_threshold + 1.0
            for ref_nm, rpos in ref_bones.items():
                d = (mathutils.Vector(rpos) - mathutils.Vector(bpos)).length
                if d < best_dist:
                    best_dist = d; best_name = ref_nm
            if best_name and best_dist <= self.distance_threshold and best_name != bone.name:
                rename_map[bone.name] = best_name

        if not rename_map:
            self.report({'INFO'}, "No bones within threshold — nothing renamed")
            return {'CANCELLED'}

        # Rename bones via Edit Mode
        bpy.ops.object.mode_set(mode='EDIT')
        for old_nm, new_nm in rename_map.items():
            eb = arm_obj.data.edit_bones.get(old_nm)
            if eb:
                eb.name = new_nm
        bpy.ops.object.mode_set(mode='OBJECT')

        # Rename vertex groups on child meshes
        if self.rename_vertex_groups:
            for child in arm_obj.children:
                if child.type != 'MESH':
                    continue
                for old_nm, new_nm in rename_map.items():
                    vg = child.vertex_groups.get(old_nm)
                    if vg:
                        vg.name = new_nm

        self.report({'INFO'}, f"Renamed {len(rename_map)} bones" +
                    (" + vertex groups" if self.rename_vertex_groups else ""))
        return {'FINISHED'}

class DDRWII_PT_StagePanel(bpy.types.Panel):
    """Stage / background models — static meshes without skeleton (STGxxx)."""
    bl_label       = "Stage Model"
    bl_idname      = "DDRWII_PT_stage"
    bl_space_type  = "VIEW_3D"
    bl_region_type = "UI"
    bl_category    = "DDR Wii"

    def draw(self, context):
        layout = self.layout
        col = layout.column(align=True)
        col.label(text="Stage ZMB", icon="WORLD")
        import_op = col.operator(ZMB_OT_Import.bl_idname, text="Import Stage ZMB", icon="IMPORT")
        import_op.force_stage = True
        col.operator(ZMB_OT_ExportStage.bl_idname, text="Export Stage ZMB", icon="EXPORT")
        col.operator(ZAB_OT_Import.bl_idname, text="Import Stage ZAB", icon="ARMATURE_DATA")
        col.operator(ZAB_OT_Export.bl_idname, text="Export Stage ZAB", icon="EXPORT")
        obj = context.active_object
        arm = obj if obj and obj.type == 'ARMATURE' else (obj.parent if obj and obj.parent and obj.parent.type == 'ARMATURE' else None)
        if arm and int(arm.get("zmb_dynamic_texture_count", 0)):
            col.label(text=f"Runtime texture slots: {int(arm.get('zmb_dynamic_texture_count', 0))}", icon="SEQUENCE")


# ─────────────────────────────────────────────────────────────────────────────
# Registration
# ─────────────────────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────────────────────
# Attach External Mesh operator
# ─────────────────────────────────────────────────────────────────────────────

class ZMB_OT_AttachMesh(bpy.types.Operator, ImportHelper):
    """Import an external mesh (FBX/OBJ/etc) and attach it to the active
    ZMB armature using the skeleton's existing weights."""
    bl_idname  = "import_mesh.zmb_attach_external"
    bl_label   = "Attach Mesh to ZMB Armature"
    bl_description = ("Import an FBX, OBJ, or other mesh and link it to the "
                      "active ZMB armature so it exports with the skeleton")
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".fbx;.obj;.glb;.gltf;.dae;.stl;.ply"
    filter_glob: StringProperty(
        default="*.fbx;*.obj;*.glb;*.gltf;*.dae;*.stl;*.ply",
        options={"HIDDEN"},
    )
    node_name: StringProperty(
        name="Node Name",
        description="ZMB node name to use for this mesh (e.g. wd_06_body). Leave blank to use the filename.",
        default="",
    )
    zmb_source: StringProperty(
        name="ZMB Source File",
        description="Path to the ZMB file this mesh will be exported into",
        default="",
        subtype="FILE_PATH",
    )
    def invoke(self, context, event):
        # Pre-fill zmb_source from active armature if available
        arm = context.active_object
        if arm and arm.type == "ARMATURE":
            # Try to find zmb_source_path from any child mesh
            for child in arm.children:
                sp = child.get("zmb_source_path", "")
                if sp:
                    self.zmb_source = sp
                    break
        return super().invoke(context, event)

    def execute(self, context):
        import os, tempfile

        # ── Find active armature ──────────────────────────────────────────────
        arm_obj = None
        for o in [context.active_object] + list(context.selected_objects):
            if o and o.type == "ARMATURE":
                arm_obj = o; break
        if arm_obj is None:
            # Try parent of selected mesh
            for o in context.selected_objects:
                if o.type == "MESH" and o.parent and o.parent.type == "ARMATURE":
                    arm_obj = o.parent; break
        if arm_obj is None:
            self.report({"ERROR"}, "Select or activate the ZMB armature first.")
            return {"CANCELLED"}

        # ── Import the external file ──────────────────────────────────────────
        before = set(bpy.data.objects.keys())
        ext = os.path.splitext(self.filepath)[1].lower()
        try:
            if ext == ".fbx":
                bpy.ops.import_scene.fbx(filepath=self.filepath)
            elif ext in (".obj",):
                bpy.ops.wm.obj_import(filepath=self.filepath)
            elif ext in (".glb", ".gltf"):
                bpy.ops.import_scene.gltf(filepath=self.filepath)
            elif ext == ".dae":
                bpy.ops.wm.collada_import(filepath=self.filepath)
            else:
                bpy.ops.wm.obj_import(filepath=self.filepath)
        except Exception as e:
            self.report({"ERROR"}, f"Import failed: {e}")
            return {"CANCELLED"}

        after  = set(bpy.data.objects.keys())
        # Separate new meshes from new armatures/other objects
        new_all  = [bpy.data.objects[n] for n in (after - before)]
        new_objs = [o for o in new_all if o.type == "MESH"]
        new_arms = [o for o in new_all if o.type == "ARMATURE"]

        if not new_objs:
            self.report({"ERROR"}, "No mesh objects were imported.")
            return {"CANCELLED"}

        # Remove any armatures that came with the imported file
        for foreign_arm in new_arms:
            # Clear parent on its mesh children first
            for child in list(foreign_arm.children):
                if child.type == "MESH":
                    child.parent = None
            bpy.data.objects.remove(foreign_arm, do_unlink=True)

        node_name = self.node_name.strip() or os.path.splitext(os.path.basename(self.filepath))[0]

        # Build a global map: unique material name → mat index (order of first encounter)
        # so meshes without _matN in their name still get correct unique indices
        import re as _re
        _mat_name_to_idx = {}
        _next_mat_idx = 0
        for obj in sorted(new_objs, key=lambda o: o.name):
            # Try name first
            _mn = _re.search(r'_mat(\d+)', obj.name)
            if _mn:
                _midx = int(_mn.group(1))
                for slot in obj.material_slots:
                    if slot.material and slot.material.name not in _mat_name_to_idx:
                        _mat_name_to_idx[slot.material.name] = _midx
            else:
                for slot in obj.material_slots:
                    if slot.material and slot.material.name not in _mat_name_to_idx:
                        _mat_name_to_idx[slot.material.name] = _next_mat_idx
                        _next_mat_idx += 1

        attached = 0
        for i, obj in enumerate(new_objs):
            # Determine mat_idx: name → material name → import order
            _mn = _re.search(r'_mat(\d+)', obj.name)
            if _mn:
                mat_idx = int(_mn.group(1))
            else:
                mat_idx = None
                for slot in obj.material_slots:
                    if slot.material:
                        mat_idx = _mat_name_to_idx.get(slot.material.name, i)
                        break
                if mat_idx is None:
                    mat_idx = i

            # Rename: keep node_name prefix, preserve matN and smN
            _sm = _re.search(r'_sm(\d+)', obj.name)
            sm_idx = int(_sm.group(1)) if _sm else i
            obj.name = f"{node_name}_mat{mat_idx}_sm{sm_idx}"
            obj.data.name = obj.name

            # Mark as Blender-native
            obj["zmb_source_path"] = ""
            for slot in obj.material_slots:
                m = slot.material
                if m:
                    m["zmb_source_path"] = ""
                    m["zmb_mat_idx"] = mat_idx

            # Warn if no vertex groups match the armature bones
            bone_names_set = {b.name for b in arm_obj.data.bones}
            has_matching = any(vg.name in bone_names_set for vg in obj.vertex_groups)
            if not has_matching:
                self.report({"WARNING"},
                    f"'{obj.name}' has no vertex groups matching armature bones. "
                    "Paint weights in Weight Paint mode before exporting.")

            # Clear any existing parent (e.g. FBX armature) and modifiers
            obj.parent = None
            obj.matrix_parent_inverse.identity()
            for mod in list(obj.modifiers):
                obj.modifiers.remove(mod)

            # Parent to ZMB armature
            obj.parent = arm_obj
            obj.matrix_parent_inverse = arm_obj.matrix_world.inverted()
            mod = obj.modifiers.new("Armature", "ARMATURE")
            mod.object = arm_obj

            # Move to same collection as armature
            for col in list(obj.users_collection):
                col.objects.unlink(obj)
            for col in arm_obj.users_collection:
                col.objects.link(obj)

            attached += 1

        self.report({"INFO"},
            f"Attached {attached} mesh(es) as '{node_name}'. "
            "Assign weights if needed, then export ZMB.")
        return {"FINISHED"}


class DDRWII_OT_ConvertFaceHP5(bpy.types.Operator, ImportHelper):
    """Convert an HP2/HP3/HP4 character's eye and mouth animation to the HP5
    layout: the frame sets become root passes with their own UVs, and every
    costume's eye/mouth frames get the skin baked in (opaque), as Konami did
    for the HP4 characters shipped in HP5"""
    bl_idname = "ddrwii.convert_face_hp5"
    bl_label = "Convert HP2-HP4 Face to HP5"
    bl_options = {"REGISTER"}

    filename_ext = ".bin"
    # Blender's browser filter only matches extensions reliably: a name
    # prefix ("CHR*.bin") hid every file.  The pick is checked in execute.
    filter_glob: StringProperty(default="*.bin", options={"HIDDEN"})

    output_dir: StringProperty(
        name="Output Folder",
        description="Write converted copies here. Leave empty to rewrite the .bin "
                    "files in place (a .bak of each original is kept)",
        default="",
        subtype="DIR_PATH",
    )

    def draw(self, context):
        layout = self.layout
        layout.label(text="Pick the model .bin (CHRxx00 / CHRxx0)")
        layout.label(text="or one of its costume .bin files.")
        layout.label(text="Its costume .bin files next to it are converted too.")
        layout.prop(self, "output_dir")

    def execute(self, context):
        from . import zmb_face_hp5
        try:
            model = zmb_face_hp5.resolve_model_bin(self.filepath)
            costumes = zmb_face_hp5.costume_bins(model)
            result = zmb_face_hp5.convert_character(
                model, costumes,
                out_dir=bpy.path.abspath(self.output_dir).strip() if self.output_dir else "")
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        for line in result.log:
            print("[DDR Wii face->HP5]", line)
            if line.startswith("WARNING"):
                self.report({"WARNING"}, line)
        self.report({"INFO"}, "Converted %d face set(s); wrote %s" % (
            len(result.face_sets), ", ".join(os.path.basename(p) for p in result.written)))
        return {"FINISHED"}


classes = (
    DDRWII_OT_ConvertFaceHP5,
    DDRWii_TexSlot,
    DDRWII_OT_TexSlotAdd,
    DDRWII_OT_TexSlotRemove,
    DDRWII_OT_TexSlotMoveUp,
    DDRWII_OT_TexSlotMoveDown,
    DDRWII_OT_TexSlotAutoFill,
    ZMB_OT_Import,
    ZAB_OT_Import,
    ZAB_OT_Export,
    ZMB_OT_Export,
    ZMB_OT_ExportStage,
    ZMB_OT_AttachMesh,
    DDRWII_PT_CharacterPanel,
    DDRWII_PT_TexTablePanel,
    DDRWII_PT_MatPanel,
    DDRWII_PT_StagePanel,
    DDRWII_OT_MatchBones,
)

def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    # Texture table stored on Object (armature) so it persists with the .blend file
    bpy.types.Object.ddrwii_tex_slots = CollectionProperty(type=DDRWii_TexSlot)
    # Per-material flags
    bpy.types.Material.ddrwii_shading = BoolProperty(
        name="Shading Mode",
        description="Enabled: Model is shaded. "
                    "Disabled: Model is shadeless.",
        default=True,
    )
    bpy.types.Material.ddrwii_backface_culling = BoolProperty(
        name="Culling Mode",
        description="Enabled: Backface On. "
                    "Disabled: Backface Off.",
        default=False,
    )
    bpy.types.Material.ddrwii_blend_mode = EnumProperty(
        name="Blend Mode",
        description="GX blend selector stored in pass byte +0x12 (low 7 bits)",
        items=(
            ("0", "Normal", "SRCALPHA/INVSRCALPHA with depth write and no alpha test"),
            ("1", "Additive", "SRCALPHA/ONE, no depth write"),
            ("2", "Darken", "ZERO/INVSRCALPHA: darkens what is behind by alpha"),
            ("3", "Alpha Blend", "SRCALPHA/INVSRCALPHA with alpha test"),
        ),
        default="0",
    )
    bpy.types.Material.ddrwii_alpha_test_any = BoolProperty(
        name="Alpha Test > 0",
        description="Pass byte +0x12 bit 7: discard only alpha 0 instead of alpha <= 160",
        default=False,
    )
    bpy.types.Material.ddrwii_preview_material_animation = BoolProperty(
        name="Preview Material Animation",
        description="Preview timed texture-frame animation (eye/mouth sets stay on frame 1)",
        default=True,
    )
    bpy.types.Material.ddrwii_video_monitor = BoolProperty(
        name="THP Monitor",
        description="This material uses a runtime movie/monitor texture slot",
        default=False,
    )
    bpy.types.Material.ddrwii_thp_path = StringProperty(
        name="Associated THP",
        description="Optional external .thp used by game scripts/runtime. The path is not stored inside the ZMB",
        default="",
        subtype="FILE_PATH",
    )
    ui_bin_textures.register()
    ui_stage_params.register()
    ui_material_passes.register()
    zmb_reader.register_handlers()


def unregister():
    zmb_reader.unregister_handlers()
    ui_material_passes.unregister()
    ui_stage_params.unregister()
    ui_bin_textures.unregister()
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
    del bpy.types.Object.ddrwii_tex_slots
    del bpy.types.Material.ddrwii_shading
    del bpy.types.Material.ddrwii_backface_culling
    del bpy.types.Material.ddrwii_preview_material_animation
    del bpy.types.Material.ddrwii_blend_mode
    del bpy.types.Material.ddrwii_alpha_test_any
    del bpy.types.Material.ddrwii_video_monitor
    del bpy.types.Material.ddrwii_thp_path
