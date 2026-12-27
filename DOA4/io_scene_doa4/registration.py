"""Adds the plugin's classes, properties and handlers to Blender, and removes them."""

import bpy
from bpy.props import (
    BoolProperty, CollectionProperty, EnumProperty, FloatProperty, FloatVectorProperty, PointerProperty)

from .exporting.operators import EXPORT_OT_tpr, EXPORT_OT_tpr_material_audit
from .faces.expressions import (
    DOA_OT_face_area, DOA_OT_face_build, DOA_OT_face_clear, DOA_OT_face_load, DOA_PG_face_shape)
from .faces.shape_helper import DOA_OT_shape_make, _SK_PARTS
from .importing.operators import IMPORT_OT_tpr
from .materials.animated import DOA_OT_anim_clear, DOA_OT_anim_load, DOA_PG_anim_frame, _doa_anim_frame
from .materials.game_values import DOA_TRANSPARENCY_ITEMS
from .materials.operators import DOA_OT_add_map, DOA_OT_show_shine
from .materials.shine import _shine_changed
from .motion.operators import DOA_OT_mot_import, DOA_OT_stage_motion, IMPORT_OT_doa_mot
from .physics.attach import DOA_OT_attach_foreign
from .physics.bust import DOA_OT_bust_bones, DOA_OT_weight_bust
from .physics.chain_operators import (
    DOA_OT_chain_from_original, DOA_OT_chain_gravity, DOA_OT_chain_preset, DOA_OT_mesh_chain,
    DOA_OT_orig_cloth_preset, DOA_OT_phys_chain, DOA_OT_select_chain)
from .physics.chain_settings import _gravity_ui, _orig_chains_ui_all
from .physics.cloth_operators import (
    DOA_OT_cloth_pin, DOA_OT_cloth_preset, DOA_OT_cloth_wind_add, DOA_OT_make_cloth)
from .physics.collision_operators import DOA_OT_coll_add_shape, DOA_OT_coll_show
from .physics.joint_weights import DOA_OT_blend_joints
from .physics.preview import (
    DOA_OT_phys_preview_reset, _PHYS_PREVIEW, _doa_phys_depsgraph, _doa_phys_frame, _doa_phys_timer,
    _phys_on, _phys_preview_toggle)
from .physics.taunt_effects import DOA_OT_taunt_effect
from .physics.props import DOA_OT_prop
from .stage.collision_make import DOA_OT_coll_make, DOA_OT_coll_toggle
from .ui.panel_material import DOA_PT_material
from .ui.panels_main import DOA_PT_collision, DOA_PT_export, DOA_PT_main, DOA_PT_motion, DOA_PT_weights
from .ui.panels_physics import DOA_PT_phys_coll, DOA_PT_phys_new, DOA_PT_phys_orig, DOA_PT_physics
from .ui.panels_shapes import DOA_PT_face, DOA_PT_shapes
from .ui.settings import DOA_PG_settings


CLASSES = (DOA_PG_settings, DOA_PG_anim_frame, IMPORT_OT_tpr, IMPORT_OT_doa_mot, DOA_OT_mot_import, DOA_OT_stage_motion, DOA_OT_show_shine, DOA_OT_add_map,
           EXPORT_OT_tpr, EXPORT_OT_tpr_material_audit,
           DOA_OT_coll_make, DOA_OT_coll_toggle, DOA_OT_coll_show, DOA_OT_coll_add_shape, DOA_OT_phys_chain, DOA_OT_mesh_chain, DOA_OT_chain_from_original, DOA_OT_attach_foreign, DOA_OT_make_cloth, DOA_OT_cloth_pin, DOA_OT_cloth_wind_add, DOA_OT_cloth_preset, DOA_PG_face_shape, DOA_OT_face_area, DOA_OT_face_load, DOA_OT_face_build, DOA_OT_face_clear, DOA_OT_blend_joints,
           DOA_OT_bust_bones, DOA_OT_weight_bust, DOA_OT_chain_gravity, DOA_OT_chain_preset, DOA_OT_orig_cloth_preset,
           DOA_OT_anim_load, DOA_OT_anim_clear, DOA_OT_prop, DOA_OT_taunt_effect,
           DOA_PT_main, DOA_PT_motion, DOA_PT_material, DOA_PT_collision, DOA_PT_weights, DOA_OT_select_chain, DOA_PT_physics, DOA_PT_phys_new, DOA_PT_phys_orig,
           DOA_PT_phys_coll, DOA_OT_shape_make, DOA_PT_shapes, DOA_PT_face,
           DOA_PT_export)


@bpy.app.handlers.persistent
def _doa_on_load(_dummy=None):
    """Chains made before v3.47.0: the gravity slider's range."""
    _PHYS_PREVIEW.clear()
    for arm in bpy.data.armatures:
        for b in arm.bones:
            if "DOA_NEWCHAIN_GRAVITY" in b:
                _gravity_ui(b)
    for o in bpy.data.objects:          # The file's chains get their sliders
        if o.type == 'ARMATURE' and o.library is None and o.data.library is None:
            try:
                _orig_chains_ui_all(o)
            except Exception as exc:
                print("DOA4: original chain settings of %s not read (%s)" % (o.name, exc))
    if any(_phys_on(sc) for sc in bpy.data.scenes) and             not bpy.app.timers.is_registered(_doa_phys_timer):
        bpy.app.timers.register(_doa_phys_timer, first_interval=0.5)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.utils.register_class(DOA_OT_phys_preview_reset)
    if _doa_on_load not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_doa_on_load)
    if _doa_anim_frame not in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.append(_doa_anim_frame)
    if _doa_phys_frame not in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.append(_doa_phys_frame)
    if _doa_phys_depsgraph not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(_doa_phys_depsgraph)
    bpy.types.Scene.doa_phys_preview = BoolProperty(
        name="Physics Preview", default=False, update=_phys_preview_toggle,
        description="Run the game's chain physics on the chains made in Blender while the animation plays "
                    "(the same step, settings, collision shapes and floor as in game)")
    bpy.types.Scene.doa_sk_part = EnumProperty(
        name="Part", items=[(p, n, "") for p, n, _pre in _SK_PARTS], default='eyes')
    bpy.types.Scene.doa_sk_strength = FloatProperty(
        name="Strength", default=1.0, min=0.1, max=2.0, description="How far the bones follow the game's shapes")
    bpy.types.Scene.doa_phys_preview_orig = BoolProperty(
        name="Preview Original Physics", default=False, update=_phys_preview_toggle,
        description="Run the file's own swing chains (imported) with the .cat's settings and collision shapes")
    bpy.types.Scene.doa_settings = PointerProperty(type=DOA_PG_settings)
    bpy.types.Object.doa_face_shapes = CollectionProperty(type=DOA_PG_face_shape)   # v3.55.0
    # Game shine (material block +0xA0 specular colour, +0xB0 power)
    # Game colour (material block +0x80 diffuse, +0x90 ambient)
    def _color_on(self, context):
        if self.doa_color_custom and self.get("DOA_DIFFUSE") is not None and not self.get("_doa_color_init"):
            try:
                self.doa_diffuse_color = [max(0.0, min(4.0, float(c))) for c in list(self["DOA_GAME_RECORD"][4:8] if "DOA_GAME_RECORD" in self else self["DOA_DIFFUSE"])[:4]]
                self.doa_ambient_color = [max(0.0, min(4.0, float(c))) for c in list(self["DOA_GAME_RECORD"][8:12] if "DOA_GAME_RECORD" in self else self["DOA_AMBIENT"])[:4]]
                self["_doa_color_init"] = True
            except Exception:
                pass
    bpy.types.Material.doa_color_custom = BoolProperty(
        name="Game colour", default=False, update=_color_on,
        description="Tint this material in game with your own colours. Off: the colours in the file stay")
    bpy.types.Material.doa_diffuse_color = FloatVectorProperty(
        name="Colour", subtype='COLOR', size=4, min=0.0, max=4.0, soft_max=1.0, default=(1.0, 1.0, 1.0, 1.0),
        description="The texture is multiplied by this colour. White = unchanged")
    bpy.types.Material.doa_ambient_color = FloatVectorProperty(
        name="Ambient", subtype='COLOR', size=4, min=0.0, max=4.0, soft_max=1.0, default=(0.5, 0.5, 0.5, 0.0),
        description="How bright the material is where no light reaches it")
    bpy.types.Material.doa_anim_frames = CollectionProperty(type=DOA_PG_anim_frame)
    bpy.types.Material.doa_anim_still = bpy.props.PointerProperty(type=bpy.types.Image)
    bpy.types.Material.doa_anim_fps = FloatProperty(
        name="Pictures a second", default=12.0, min=0.5, max=60.0, soft_max=30.0, precision=1,
        description="How fast the animation plays. The game can only make some speeds; the nearest one is shown below")
    bpy.types.Material.doa_anim_size = EnumProperty(
        name="Picture size", default='AUTO', items=(
            ('AUTO', "As loaded", "The pictures' own size, up to 256 pixels"),
            ('64', "64", "64 pixels on the longer side"), ('128', "128", "128 pixels on the longer side"),
            ('256', "256", "256 pixels on the longer side")),
        description="Size of each picture in game. All pictures go into one texture, so bigger ones take more memory")
    # Texture scroll (mesh layer +0x30 / +0x34 / +0x38, 82783400)
    bpy.types.Material.doa_scroll_custom = BoolProperty(
        name="Moving texture", default=False,
        description="The colour texture slides over the mesh all the time, for water or a conveyor belt")
    bpy.types.Material.doa_scroll_u = FloatProperty(
        name="U per second", default=0.0, soft_min=-2.0, soft_max=2.0,
        description="How many times the whole texture passes by in a second. Negative = the other way")
    bpy.types.Material.doa_scroll_v = FloatProperty(
        name="V per second", default=0.0, soft_min=-2.0, soft_max=2.0,
        description="How many times the whole texture passes by in a second. Negative = the other way")
    bpy.types.Material.doa_shine_custom = BoolProperty(
        name="Game shine", default=False,
        description="Give this material your own shine in game. Off: an original material keeps the game's "
                    "shine and a new one has none")
    bpy.types.Material.doa_shine_color = FloatVectorProperty(
        name="Shine colour", subtype='COLOR', size=3, min=-16.0, max=16.0, soft_min=-1.0, soft_max=5.0, step=1, precision=3,
        default=(0.3, 0.3, 0.3), update=_shine_changed,
        description="Specular colour as the game uses it. Below 0 the highlight darkens; a lower green than "
                    "red and blue turns it pink")
    bpy.types.Material.doa_shine_power = FloatProperty(
        name="Power", min=0.0, max=200.0, default=50.0, update=_shine_changed,
        description="Higher = a smaller, sharper highlight")
    bpy.types.Material.doa_transparency = EnumProperty(
        name="Transparency", default='AUTO', items=DOA_TRANSPARENCY_ITEMS,
        description="How see-through parts of this material are drawn in game")
    bpy.types.Material.doa_prefer_specular = BoolProperty(
        name="Specular instead of normal map", default=False,
        description="This material shines with its specular map in game, and has no normal map and no lightmap")
    bpy.types.Material.doa_one_sided = BoolProperty(
        name="One-sided in game", default=False,
        description="Do not draw the back of the faces in game")


def unregister():
    if hasattr(bpy.types.Object, "doa_face_shapes"):
        del bpy.types.Object.doa_face_shapes
    bpy.utils.unregister_class(DOA_OT_phys_preview_reset)
    if _doa_on_load in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_doa_on_load)
    if _doa_anim_frame in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.remove(_doa_anim_frame)
    if _doa_phys_frame in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.remove(_doa_phys_frame)
    if _doa_phys_depsgraph in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(_doa_phys_depsgraph)
    if bpy.app.timers.is_registered(_doa_phys_timer):
        bpy.app.timers.unregister(_doa_phys_timer)
    if hasattr(bpy.types.Scene, "doa_phys_preview"):
        del bpy.types.Scene.doa_phys_preview
    if hasattr(bpy.types.Scene, "doa_phys_preview_orig"):
        del bpy.types.Scene.doa_phys_preview_orig
        del bpy.types.Scene.doa_sk_part
        del bpy.types.Scene.doa_sk_strength
    del bpy.types.Scene.doa_settings
    for n in ("doa_anim_frames", "doa_anim_still", "doa_anim_fps", "doa_anim_size", "doa_scroll_custom", "doa_scroll_u", "doa_scroll_v",
              "doa_color_custom", "doa_diffuse_color", "doa_ambient_color",
              "doa_shine_custom", "doa_shine_color", "doa_shine_power", "doa_one_sided", "doa_transparency",
              "doa_prefer_specular"):
        if hasattr(bpy.types.Material, n):
            delattr(bpy.types.Material, n)
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
