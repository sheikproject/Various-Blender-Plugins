"""The plugin's settings in the scene."""

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty

from ..exporting.options import LOD_MODE_ITEMS
from ..exporting.scene import _model_collection_for
from ..stage.collision_kinds import _COLL_ITEMS
from ..stage.xex_patches import FREE_STAGE_SLOTS, STAGE_MENU_ENUM, STAGE_SLOT_ENUM, STAGE_SLOT_IDS


COLL_SHAPE_ITEMS_PG = [
    ("2", "Capsule", "A rounded tube: arms and legs"), ("4", "Ellipsoid", "A stretched ball: chest and hips"),
    ("3", "Sphere", "A ball: head and shoulders"), ("7", "Cone", "A tube thicker at one end"),
    ("1", "Rounded box", "A box with rounded edges"), ("0", "Box", "A plain box"),
    ("6", "Inside capsule", "Hair and cloth stay inside this tube"),
    ("5", "Keep-inside box", "Hair and cloth stay inside this box")]


class DOA_PG_settings(bpy.types.PropertyGroup):
    load_textures: BoolProperty(name="Load textures", default=True,
                                description="Also load the model's textures")
    make_smooth: BoolProperty(name="Smooth shading", default=True,
                              description="Show the meshes smooth, as in the game")
    create_skeleton: BoolProperty(name="Import skeleton", default=True,
                                  description="Also make the bones. Motions, weights and physics need them")
    xray_bones: BoolProperty(name="Bones in front", default=True,
                             description="Draw the bones over the meshes so you can always see them")
    mot_path: StringProperty(name="Motion file", subtype="FILE_PATH", default="",
                             description="A character's .mot file, for example ayane.mot")
    mot_slot: IntProperty(name="Motion", default=1, min=0, max=9999,
                          description="Number of the motion in the file")
    allow_grow: BoolProperty(name="Allow file growth", default=True,
                             description="Let the file get bigger when the model does. Off: the export stops "
                                         "when your changes do not fit in the original size")
    write_textures: BoolProperty(name="Write textures", default=True,
                                 description="Also write new and changed textures. Off: the textures in the file stay")
    lod_mode: EnumProperty(name="Low poly / shadow models", default='OFF', items=LOD_MODE_ITEMS)
    remove_unused: BoolProperty(name="Only used materials", default=True,
                                description="Leave out materials and textures that nothing uses any more, "
                                            "so the file stays small")
    stage_track: IntProperty(name="Motion", default=0, min=0, max=4095,
                             description="Number of the motion in the stage's sXX_dat.bin file")
    stage_skel: IntProperty(name="Skeleton", default=0, min=0, max=255,
                            description="Which skeleton of the stage plays the motion. 0 = the first one it fits")
    stage_slot: EnumProperty(
        name="Replaces stage", default='SAME',
        description="The stage of the game this one takes the place of. The unused stages do not replace anything",
        items=STAGE_SLOT_ENUM)
    stage_name: StringProperty(
        name="Stage name", default="",
        description="The new stage's name in the game's stage select. Its files are named after it too")
    stage_picture: StringProperty(
        name="Picture", default="", subtype='FILE_PATH',
        description="A picture for the stage select. The game shows it 160 x 96 pixels big. Empty: no picture of its own")
    stage_below: StringProperty(
        name="Stage below", default="",
        description="Name of the new stage the fighters land in when they fall off this one or its floor breaks. "
                    "Empty: there is none")
    stage_hidden: BoolProperty(
        name="Only reached by falling", default=False,
        description="Turn this on for a stage that is below another one. The stage select does not show it then")
    stage_patches: EnumProperty(
        name="Loaded by", default='DOA4MODS',
        items=[('DOA4MODS', "doa4mods plugin", "Writes the stage and a small settings file for the doa4mods plugin. "
                                               "The game's program is not changed. Works on every release of DOA4"),
               ('XEX', "Changed default.xex", "Writes what the stage needs into the game's default.xex. Only for "
                                              "Rev 1 of the game")])
    stage_split: FloatProperty(
        name="Cut big faces (m)", default=0.0, min=0.0, max=100.0, precision=1,
        description="Cuts faces longer than this into smaller ones on export. The game does not draw a face that "
                    "reaches behind the camera, so big ones near it leave holes. 4 is a good value, 0 = off. "
                    "The look does not change")
    stage_cull: EnumProperty(
        name="Draw faces", default='MATERIAL',
        description="Which side of new faces is drawn",
        items=[('MATERIAL', "As in the materials", "Each material's Backface culling decides"),
               ('NONE', "Both sides", "Every new face is drawn from both sides. Good for stages from other games, "
                                      "whose faces often point the wrong way"),
               ('FLIP', "Reversed", "New faces that show one side only show the other one")])
    stage_keep: StringProperty(
        name="Keep objects", default="",
        description="Numbers of the stage's own objects that stay even if you deleted their meshes, for example "
                    "190-195, 71. The game draws some by itself, such as effects and reflections. Empty = none")
    stage_menu: EnumProperty(
        name="Menu entry", default='NONE', items=STAGE_MENU_ENUM,
        description="For unused stages: the stage in the versus menu whose name and picture this one gets")
    coll_type: EnumProperty(name="Collision type", items=lambda self, context: _COLL_ITEMS)
    game_xex: StringProperty(name="Game xex", subtype='FILE_PATH', default="",
                             description="The game's default.xex to change. A copy is kept as default.xex.orig. "
                                         "Empty: the one in the stage's folder or above it")
    phys_coll_shape: EnumProperty(name="Shape", default='2', items=COLL_SHAPE_ITEMS_PG,
                                  description="Kind of shape to add")
    coll_break_state: IntProperty(name="Broken in state", default=2, min=2, max=255,
                                  description="The stage's state in which the wall is gone. 1 is the normal "
                                              "round. The stage's own code decides when it changes")


_STAGE_SLOT_ITEMS = []


def _stage_slot_items():
    if not _STAGE_SLOT_ITEMS:
        _STAGE_SLOT_ITEMS.append(('SAME', "Same as source", "Write the stage as the stage it was imported from"))
        for c in sorted(STAGE_SLOT_IDS, key=lambda c: STAGE_SLOT_IDS[c]):
            _STAGE_SLOT_ITEMS.append((c, "%s (0x%02X)" % (c, STAGE_SLOT_IDS[c]), "Replace stage %s" % c))
        for c in sorted((c for c in FREE_STAGE_SLOTS if c != 'NEW'), key=lambda c: FREE_STAGE_SLOTS[c][0]):
            _STAGE_SLOT_ITEMS.append((c, "%s (0x%02X, free)" % (c, FREE_STAGE_SLOTS[c][0]),
                                      "Unused stage id %s: draws %d objects; the xex gets its collision start"
                                      % (c, len(FREE_STAGE_SLOTS[c][2]))))
    return _STAGE_SLOT_ITEMS


def _slot_objs_text(c):
    o = FREE_STAGE_SLOTS[c][2]
    return ("%d-%d" % (o[0], o[-1])) if o == tuple(range(o[0], o[-1] + 1)) else "(%d listed)" % len(o)


def _model_collection_for_safe(context):
    try:
        return _model_collection_for(context)
    except Exception:
        return None
