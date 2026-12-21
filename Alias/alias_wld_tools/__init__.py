bl_info = {
    "name": "Alias WLD Tools v0.4.20",
    "author": "SheikP",
    "version": (0, 4, 20),
    "blender": (3, 6, 0),
    "location": "File > Import/Export > Alias Character WLD / Alias Level Scene WLD",
    "description": "Import/export Alias WLDs with custom CAT geometry, textures, and collision",
    "category": "Import-Export",
}

from pathlib import Path
import sys
import json

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty, StringProperty
from bpy_extras.io_utils import ExportHelper, ImportHelper

from .character_v023.blender_export import export_named_model_wld
from .character_v023.blender_import import import_wld
from .character_v023.template_store import (
    choose_template_for_scene,
    export_scope_objects,
    resolve_rig_path,
    store_template_file,
    tag_imported_scene,
)
from .character_v023.wld_parser import WldError, WldFile
from .level_blender import (
    create_custom_static_collisions,
    export_alias_level,
    import_alias_level,
    refresh_alias_level_collisions,
)
from .level_format import LevelFormatError

GAME_SCALE = 0.01

def _active_level_root(context):
    root_name = context.scene.get("alias_level_active_root") if context is not None else None
    root = bpy.data.collections.get(str(root_name)) if root_name else None
    if root is not None and root.get("alias_level_root"):
        return root
    active = getattr(context, "active_object", None) if context is not None else None
    if active is not None:
        for collection in getattr(active, "users_collection", ()):
            if collection.get("alias_level_root"):
                return collection
    roots = [collection for collection in bpy.data.collections if collection.get("alias_level_root")]
    return roots[0] if len(roots) == 1 else None


def _level_export_message(result):
    safety_static = int(result.get("safety_preserved_static_collisions", 0))
    safety_boxes = int(result.get("safety_preserved_collisions", 0))
    safety_parts = []
    if safety_static:
        safety_parts.append(f"{safety_static} source collision face(s)")
    if safety_boxes:
        safety_parts.append(f"{safety_boxes} source collision box(es)")
    safety_text = ", safety-preserved " + " and ".join(safety_parts) if safety_parts else ""
    return (
        f"Exported {result['meshes']} existing meshes ({result['rebuilt_meshes']} rebuilt, "
        f"{result['added_meshes']} added, {result['deleted_meshes']} deleted), "
        f"{result['deleted_static_collisions']} imported static faces deleted{safety_text}, "
        f"{result['added_static_collision_triangles']} custom collision triangle(s), and "
        f"{result.get('added_textures', 0)} new CAT texture(s) to "
        f"{Path(result['scene_wld']).name}, {Path(result['structure_cat']).name} and "
        f"{Path(result['payload_cat']).name}"
    )


class IMPORT_SCENE_OT_alias_wld(bpy.types.Operator, ImportHelper):
    bl_idname = "import_scene.alias_wld_v043"
    bl_label = "Import Alias Character WLD"
    bl_options = {"UNDO", "PRESET"}

    filename_ext = ".wld"
    filter_glob: StringProperty(default="*.wld", options={"HIDDEN"})

    import_armature: BoolProperty(name="Import Armature and Weights", default=True)
    pack_textures: BoolProperty(name="Pack Textures into Blend", default=False)
    skeleton_filepath: StringProperty(
        name="Skeleton / Animation WLD",
        description="Optional FemAnim.wld or MaleAnim.wld; when empty the matching file is found beside the model WLD",
        subtype="FILE_PATH",
        default="",
    )
    import_animations: BoolProperty(
        name="Import Animations",
        description="Create Blender Actions from the selected FemAnim.wld or MaleAnim.wld",
        default=False,
    )
    animation_profile: EnumProperty(
        name="Animation Profile",
        items=(
            ("AUTO", "Automatic", "Choose the matching profile automatically"),
            ("sydanim", "Sydney", "Use the sydanim rig and clip set"),
            ("female", "Female NPC", "Use the female rig and clip set"),
            ("anna", "Anna", "Use the anna rig and clip set"),
            ("hair", "Hair", "Use the embedded hair rig"),
            ("thug", "Male Thug", "Use the MaleAnim thug rig and clip set"),
            ("sark", "Sark", "Use the MaleAnim sark rig and clip set"),
        ),
        default="AUTO",
    )
    animation_filter: StringProperty(
        name="Animation Name Filter",
        description="Wildcard such as SYD_NAV_MV_STND_*",
        default="*",
    )
    animation_bake_step: IntProperty(
        name="Animation Bake Step",
        default=1,
        min=1,
        max=30,
    )

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "import_armature")
        layout.prop(self, "pack_textures")
        layout.prop(self, "skeleton_filepath")
        layout.separator()
        layout.prop(self, "import_animations")
        if self.import_animations:
            layout.prop(self, "animation_profile")
            layout.prop(self, "animation_filter")
            layout.prop(self, "animation_bake_step")

    def execute(self, context):
        source_path = Path(self.filepath)
        requested_rig = bpy.path.abspath(self.skeleton_filepath) if self.skeleton_filepath else ""
        rig_path = resolve_rig_path(source_path, requested_rig)
        rig_string = str(rig_path) if rig_path is not None else ""

        previous_object_ids = {
            obj.as_pointer() if hasattr(obj, "as_pointer") else id(obj)
            for obj in bpy.data.objects
        }
        previous_collection_ids = {
            collection.as_pointer() if hasattr(collection, "as_pointer") else id(collection)
            for collection in bpy.data.collections
        }

        try:
            result = import_wld(
                context=context,
                filepath=self.filepath,
                scale=GAME_SCALE,
                pack_textures=self.pack_textures,
                import_armature=self.import_armature,
                import_animations=self.import_animations,
                animation_filepath=rig_string,
                animation_profile=self.animation_profile,
                animation_filter=self.animation_filter,
                animation_bake_step=self.animation_bake_step,
            )
        except (WldError, OSError, ValueError, RuntimeError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}

        # Export support is attached only after the unchanged importer has
        # finished creating all meshes. A template-storage problem must never
        # turn a successful model import into another skeleton-only failure.
        if result.get("models", 0):
            try:
                parsed_source = result.get("source_wld")
                parsed_rig = result.get("animation_wld")
                stored = store_template_file(
                    source_path,
                    rig_path,
                    parsed_source=parsed_source,
                    parsed_rig=parsed_rig,
                )
                model_names = [model.name for model in parsed_source.models]
                tag_imported_scene(
                    stored,
                    model_names,
                    previous_object_ids,
                    previous_collection_ids,
                    parsed_wld=parsed_source,
                )
            except (WldError, OSError, ValueError, RuntimeError) as error:
                self.report({"WARNING"}, f"Models imported, but export template storage failed: {error}")

        timings = result.get("timings", {})
        total_seconds = float(timings.get("total", 0.0))
        self.report(
            {"INFO"},
            f"Imported {result['models']} model(s), {result['materials']} material(s), "
            f"{result['bones']} bones and {result['actions']} action(s) in {total_seconds:.2f}s",
        )
        return {"FINISHED"}


class EXPORT_SCENE_OT_alias_wld(bpy.types.Operator, ExportHelper):
    bl_idname = "export_scene.alias_wld_v043"
    bl_label = "Export Alias Character WLD"
    bl_options = {"PRESET"}

    filename_ext = ".wld"
    filter_glob: StringProperty(default="*.wld", options={"HIDDEN"})
    export_object_names: StringProperty(default="", options={"HIDDEN"})

    def invoke(self, context, event):
        try:
            scope = export_scope_objects(context)
            self.export_object_names = json.dumps([obj.name for obj in scope])
        except Exception as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}

        if not self.filepath:
            try:
                stored, _, _ = choose_template_for_scene(context, scope)
                stem = Path(stored.source_name).stem or "alias"
            except Exception:
                stem = "alias"
            self.filepath = bpy.path.abspath(f"//{stem}_mod.wld")
        return ExportHelper.invoke(self, context, event)

    def execute(self, context):
        try:
            try:
                object_names = json.loads(self.export_object_names) if self.export_object_names else None
            except Exception:
                object_names = None
            result = export_named_model_wld(
                context=context,
                output_filepath=bpy.path.abspath(self.filepath),
                object_names=object_names,
            )
        except (WldError, OSError, ValueError, RuntimeError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}

        self.report(
            {"INFO"},
            f"Replaced {result['replaced_models']} of {result['models']} model slot(s), "
            f"{result['materials']} material surface(s), {result['textures']} texture(s) and "
            f"{result['vertices']} vertices",
        )
        return {"FINISHED"}



class IMPORT_SCENE_OT_alias_level(bpy.types.Operator, ImportHelper):
    bl_idname = "import_scene.alias_level_scene_v043"
    bl_label = "Import Alias Level Scene WLD"
    bl_options = {"UNDO", "PRESET"}

    filename_ext = ".wld"
    filter_glob: StringProperty(default="*_s.wld", options={"HIDDEN"})
    pack_textures: BoolProperty(name="Pack Textures into Blend", default=False)
    import_collisions: BoolProperty(name="Import Collision Boxes", default=True)

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "pack_textures")
        layout.prop(self, "import_collisions")
        box = layout.box()
        box.label(text="Select the main level file, for example tattoo_s.wld.")
        box.label(text="The engine-linked _s.cat and _p.cat files are resolved automatically.")

    def execute(self, context):
        scene_wld = Path(bpy.path.abspath(self.filepath))
        try:
            result = import_alias_level(
                context,
                scene_wld,
                pack_textures=self.pack_textures,
                import_collisions=self.import_collisions,
            )
        except (LevelFormatError, OSError, ValueError, RuntimeError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.report(
            {"INFO"},
            f"Imported {result['meshes']} meshes, {result['materials']} materials, "
            f"{result['textures']} textures, {result['collisions']} object collision boxes and "
            f"{result['static_collisions']} static wall/door collision faces from "
            f"{Path(result['scene_wld']).name} in {result['seconds']:.2f}s",
        )
        return {"FINISHED"}


class EXPORT_SCENE_OT_alias_level(bpy.types.Operator):
    bl_idname = "export_scene.alias_level_scene_v043"
    bl_label = "Export Alias Level Scene WLD"
    bl_description = "Choose a folder and export the level WLD plus both CAT files"
    bl_options = {"PRESET"}

    directory: StringProperty(
        name="Export Folder",
        description="Folder receiving the level WLD and both CAT files",
        subtype="DIR_PATH",
    )
    filter_folder: BoolProperty(default=True, options={"HIDDEN"})
    allow_source_overwrite: BoolProperty(
        name="Allow Overwriting Originals",
        description="Dangerous: normally export to a separate mod folder",
        default=False,
    )

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "allow_source_overwrite")
        box = layout.box()
        box.label(text="The original level filename is kept automatically.")
        box.label(text="The selected folder receives *_s.wld, *_s.cat and *_p.cat.")
        box.label(text="Deleted scene objects are removed; new meshes and textures are added.")

    def invoke(self, context, event):
        root = _active_level_root(context)
        if root is None:
            self.report({"ERROR"}, "select an object from the Alias level you want to export")
            return {"CANCELLED"}
        source_text = root.get("alias_level_scene_path") or root.get("alias_level_master_path")
        if not source_text:
            self.report({"ERROR"}, "the imported level does not contain its source WLD path")
            return {"CANCELLED"}
        source = Path(str(source_text))
        if not self.directory:
            self.directory = str(source.parent / "AliasLevelExport")
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        root = _active_level_root(context)
        if root is None:
            self.report({"ERROR"}, "select an object from the Alias level you want to export")
            return {"CANCELLED"}
        source_text = root.get("alias_level_scene_path") or root.get("alias_level_master_path")
        if not source_text:
            self.report({"ERROR"}, "the imported level does not contain its source WLD path")
            return {"CANCELLED"}
        folder = Path(bpy.path.abspath(self.directory))
        destination = folder / Path(str(source_text)).name
        try:
            result = export_alias_level(
                context,
                destination,
                allow_source_overwrite=self.allow_source_overwrite,
            )
        except (LevelFormatError, OSError, ValueError, RuntimeError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.report({"INFO"}, _level_export_message(result))
        return {"FINISHED"}


class SCENE_OT_alias_refresh_level_collisions(bpy.types.Operator):
    bl_idname = "scene.alias_refresh_level_collisions_v047"
    bl_label = "Repair / Refresh Collisions from Source"
    bl_description = (
        "Rebuild only the collision helper objects from the original level WLD; "
        "all edited level meshes remain untouched"
    )
    bl_options = {"UNDO"}

    def execute(self, context):
        try:
            result = refresh_alias_level_collisions(context)
        except (LevelFormatError, OSError, ValueError, RuntimeError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.report(
            {"INFO"},
            f"Prepared {result['collisions']} collision boxes from {Path(result['source']).name}: "
            f"{result['migrated']} object boxes migrated, {result['added']} object boxes restored, "
            f"{result['preserved_deletions']} object-box deletion(s) preserved, "
            f"{result['static_collisions']} imported static faces loaded, and "
            f"{result.get('custom_static_preserved', 0)} custom collision object(s) preserved; "
            f"all level meshes unchanged",
        )
        return {"FINISHED"}


class SCENE_OT_alias_create_custom_static_collisions(bpy.types.Operator):
    bl_idname = "scene.alias_create_custom_static_collisions_v0410"
    bl_label = "Create Collision"
    bl_description = (
        "Create editable static collision from selected meshes; the source mesh cell is "
        "kept automatically and the collision may extend beyond retail grid bounds"
    )
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        try:
            result = create_custom_static_collisions(
                context,
                material_index=0,
                shape=context.scene.alias_level_collision_shape,
                target_entry="AUTO",
                minimum_thickness=0.02,
            )
        except (LevelFormatError, OSError, ValueError, RuntimeError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        label = "simple box" if result["shape"] == "BOX" else "exact mesh"
        cells = ", ".join(Path(entry.split(" ", 1)[-1]).stem for entry in result["entries"])
        self.report(
            {"INFO"},
            f"Created {result['objects']} {label} collision object(s), "
            f"{result['triangles']} triangle(s), cell: {cells}",
        )
        return {"FINISHED"}


class VIEW3D_PT_alias_level_tools(bpy.types.Panel):
    bl_label = "Alias WLD Tools"
    bl_idname = "VIEW3D_PT_alias_level_tools_v0413"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Alias"

    @classmethod
    def poll(cls, context):
        # Keep the panel visible in an empty scene so import is available
        # before a level has been loaded.
        return context is not None

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        root = _active_level_root(context)

        io_box = layout.box()
        io_box.label(text="Import / Export", icon="FILE_FOLDER")
        row = io_box.row(align=True)
        row.operator(
            IMPORT_SCENE_OT_alias_wld.bl_idname,
            text="Import Character",
            icon="IMPORT",
        )
        row.operator(
            IMPORT_SCENE_OT_alias_level.bl_idname,
            text="Import Level",
            icon="IMPORT",
        )

        row = io_box.row(align=True)
        row.operator(
            EXPORT_SCENE_OT_alias_wld.bl_idname,
            text="Export Character",
            icon="EXPORT",
        )
        level_export = row.row(align=True)
        level_export.enabled = root is not None
        level_export.operator(
            EXPORT_SCENE_OT_alias_level.bl_idname,
            text="Export Level",
            icon="EXPORT",
        )

        if root is None:
            io_box.label(text="Import or select an Alias level to enable level export.")
            return
        source = root.get("alias_level_scene_path") or root.get("alias_level_master_path")
        if source:
            io_box.label(text=f"Level: {Path(str(source)).name}")

        active = context.active_object
        if active is not None and active.type == "MESH" and not active.get("alias_collision") and not active.get("alias_static_collision"):
            mesh_box = layout.box()
            mesh_box.label(text=f"Selected Mesh: {active.name}", icon="MESH_DATA")
            mesh_box.prop(active, "alias_level_render_class_override", text="Render Class")
            render_class = str(active.alias_level_render_class_override)
            descriptions = {
                "AUTO": (
                    "Automatic: keep an imported level class; custom meshes use Standard (0).",
                    "Use this unless the mesh needs a specific engine pass.",
                ),
                "0": (
                    "0 Standard: ordinary opaque or cutout level geometry.",
                    "Use this for custom models, walls, props and most textured meshes.",
                ),
                "1": (
                    "1 Unknown / special: not used by the Tattoo level samples.",
                    "Only copy it from a retail mesh known to require class 1.",
                ),
                "2": (
                    "2 Glass / translucent: alpha-blended level geometry.",
                    "It can make an opaque model look bright, washed out or see-through.",
                ),
                "3": (
                    "3 Unknown / special: not used by the Tattoo level samples.",
                    "Only copy it from a retail mesh known to require class 3.",
                ),
                "4": (
                    "4 Sky / background: skydomes and background geometry.",
                    "Do not use it for ordinary meshes; depth and lighting differ.",
                ),
            }
            for line in descriptions.get(render_class, descriptions["AUTO"]):
                mesh_box.label(text=line, icon="INFO" if line == descriptions.get(render_class, descriptions["AUTO"])[0] else "NONE")

        custom = layout.box()
        custom.label(text="Custom Collision", icon="MOD_PHYSICS")
        custom.prop(scene, "alias_level_collision_shape", expand=True)
        custom.operator(
            SCENE_OT_alias_create_custom_static_collisions.bl_idname,
            text="Create Collision from Selected",
            icon="MESH_CUBE",
        )
        if scene.alias_level_collision_shape == "BOX":
            custom.label(text="Simple Box: automatic setup with 12 triangles.")
        else:
            custom.label(text="Exact Mesh: uses the selected mesh faces.")
        custom.label(text="Move or edit the created helper before exporting.")


        imported = layout.box()
        imported.label(text="Imported Collision", icon="OUTLINER_OB_MESH")
        imported.operator(
            SCENE_OT_alias_refresh_level_collisions.bl_idname,
            text="Repair / Refresh from Source",
            icon="FILE_REFRESH",
        )
        imported.label(text="Delete collision helpers to remove them on export.")
        imported.label(text="Level meshes are not reimported by this button.")


class MATERIAL_PT_alias_shader_parameters(bpy.types.Panel):
    bl_label = "Alias Material Parameters"
    bl_idname = "MATERIAL_PT_alias_shader_parameters_v043"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "material"

    @classmethod
    def poll(cls, context):
        material = context.material
        if material is None:
            return False
        if material.get("alias_level_material") or material.get("alias_wld_parameters") is not None:
            return True
        active = context.active_object
        return active is not None and active.type == "MESH" and _active_level_root(context) is not None

    def draw(self, context):
        material = context.material
        layout = self.layout
        layout.prop(material, "alias_rgb_specular")
        layout.prop(material, "alias_material_parameter_4")
        layout.prop(material, "alias_material_parameter_5")
        texture_box = layout.box()
        texture_box.label(text="Level Texture Export")
        texture_box.prop(material, "alias_level_custom_texture_name")
        texture_box.prop(material, "alias_level_custom_texture_format", expand=True)
        texture_box.label(text="Use the material Base Color image, like character materials.")
        texture_box.label(text="Alias Texture Slot 1-3 image nodes add extra texture slots.")
        if material.get("alias_level_material"):
            box = layout.box()
            box.label(text=f"Cell: {material.get('alias_level_entry', '')}")
            box.label(text=f"Mesh index: {material.get('alias_level_mesh_index', -1)}")
            box.label(text=f"Surface index: {material.get('alias_level_surface_index', -1)}")


def menu_func_import(self, context):
    self.layout.operator(IMPORT_SCENE_OT_alias_wld.bl_idname, text="Alias Character WLD v0.4.16 (.wld)")
    self.layout.operator(IMPORT_SCENE_OT_alias_level.bl_idname, text="Alias Level Scene WLD v0.4.16 (*_s.wld)")


def menu_func_export(self, context):
    self.layout.operator(EXPORT_SCENE_OT_alias_wld.bl_idname, text="Alias Character WLD v0.4.16 (.wld)")
    self.layout.operator(EXPORT_SCENE_OT_alias_level.bl_idname, text="Alias Level Scene WLD v0.4.16 (*_s.wld)")


classes = (
    IMPORT_SCENE_OT_alias_wld,
    EXPORT_SCENE_OT_alias_wld,
    IMPORT_SCENE_OT_alias_level,
    EXPORT_SCENE_OT_alias_level,
    SCENE_OT_alias_refresh_level_collisions,
    SCENE_OT_alias_create_custom_static_collisions,
    VIEW3D_PT_alias_level_tools,
    MATERIAL_PT_alias_shader_parameters,
)


def register():
    # Remove older Alias WLD add-ons before registering. Blender otherwise keeps
    # their File-menu callbacks alive and a user can unknowingly run an old CAT
    # parser even after installing a newer ZIP.
    for legacy_name in (
        "alias_wld_importer",
        "alias_wld_importer_v033",
        "alias_wld_importer_v034",
        "alias_wld_importer_v035",
        "alias_wld_tools_v035",
        "alias_wld_tools",
    ):
        legacy = sys.modules.get(legacy_name)
        if legacy is not None and legacy is not sys.modules.get(__name__):
            try:
                legacy.unregister()
            except Exception:
                pass
    for menu in (bpy.types.TOPBAR_MT_file_import, bpy.types.TOPBAR_MT_file_export):
        for callback in list(getattr(menu, "_draw_funcs", ())):
            module_name = str(getattr(callback, "__module__", ""))
            if module_name.startswith("alias_wld_") and module_name != __name__:
                try:
                    menu.remove(callback)
                except Exception:
                    pass
    for type_name in (
        "IMPORT_SCENE_OT_alias_wld",
        "EXPORT_SCENE_OT_alias_wld",
        "IMPORT_SCENE_OT_alias_level",
        "EXPORT_SCENE_OT_alias_level",
        "SCENE_OT_alias_refresh_level_collisions",
        "SCENE_OT_alias_create_custom_static_collisions",
        "SCENE_OT_alias_apply_custom_collision_settings",
        "SCENE_OT_alias_export_level_panel",
        "VIEW3D_PT_alias_level_tools",
        "MATERIAL_PT_alias_shader_parameters",
    ):
        old_type = getattr(bpy.types, type_name, None)
        if old_type is not None and old_type not in classes:
            try:
                bpy.utils.unregister_class(old_type)
            except Exception:
                pass
    bpy.types.Scene.alias_level_collision_shape = EnumProperty(
        name="Collision Shape",
        description="Simple Box is recommended; Exact Mesh uses every selected polygon",
        items=(
            ("BOX", "Simple Box", "Create a twelve-triangle bounding box"),
            ("MESH", "Exact Mesh", "Use the selected mesh topology exactly"),
        ),
        default="BOX",
    )
    bpy.types.Object.alias_level_render_class_override = EnumProperty(
        name="Render Class",
        description="Override the Alias level render pass for every surface on this mesh",
        items=(
            ("AUTO", "Automatic", "Imported meshes keep their retail class; custom meshes use Standard (0)"),
            ("0", "0 Standard", "Ordinary opaque or alpha-cutout level geometry; recommended for custom models"),
            ("1", "1 Unknown / Special", "Not present in the Tattoo samples; use only when matching a known retail mesh"),
            ("2", "2 Glass / Translucent", "Alpha-blended glass-style level geometry; may look bright or transparent"),
            ("3", "3 Unknown / Special", "Not present in the Tattoo samples; use only when matching a known retail mesh"),
            ("4", "4 Sky / Background", "Skydomes and background geometry with special depth/lighting behavior"),
        ),
        default="AUTO",
    )
    bpy.types.Material.alias_rgb_specular = FloatVectorProperty(
        name="RGB Specular",
        description="Alias material RGB specular floats",
        size=3,
        subtype="COLOR",
        min=0.0,
        soft_max=4.0,
        default=(0.45, 0.45, 0.45),
    )
    bpy.types.Material.alias_material_parameter_4 = FloatProperty(
        name="Material Float 4",
        description="Fourth Alias material float; preserved exactly on export",
        default=1.0,
    )
    bpy.types.Material.alias_material_parameter_5 = FloatProperty(
        name="Material Float 5",
        description="Fifth Alias material float; preserved exactly on export",
        default=0.0,
    )
    bpy.types.Material.alias_level_custom_texture_format = EnumProperty(
        name="CAT Format",
        description="Auto chooses DXT1 for opaque images and DXT3 when alpha is used",
        items=(
            ("AUTO", "Auto", "Choose DXT1 or DXT3 from material/image alpha"),
            ("DXT1", "DXT1", "Opaque four-color block compression"),
            ("DXT3", "DXT3", "Explicit alpha block compression"),
        ),
        default="AUTO",
    )
    bpy.types.Material.alias_level_custom_texture_name = StringProperty(
        name="Texture Name",
        description="Optional Alias .tex name; image or material name is used when empty",
        default="",
    )
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.TOPBAR_MT_file_import.append(menu_func_import)
    bpy.types.TOPBAR_MT_file_export.append(menu_func_export)


def unregister():
    try:
        bpy.types.TOPBAR_MT_file_export.remove(menu_func_export)
    except Exception:
        pass
    try:
        bpy.types.TOPBAR_MT_file_import.remove(menu_func_import)
    except Exception:
        pass
    for cls in reversed(classes):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
    for name in (
        "alias_level_collision_shape",
        "alias_level_collision_cell",
        "alias_level_collision_material",
        "alias_level_collision_thickness",
        "alias_level_export_directory",
        "alias_level_export_allow_source_overwrite",
    ):
        try:
            delattr(bpy.types.Scene, name)
        except Exception:
            pass
    try:
        delattr(bpy.types.Object, "alias_level_render_class_override")
    except Exception:
        pass
    for name in ("alias_rgb_specular", "alias_material_parameter_4", "alias_material_parameter_5", "alias_level_custom_texture_format", "alias_level_custom_texture_name"):
        try:
            delattr(bpy.types.Material, name)
        except Exception:
            pass
