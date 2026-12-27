"""Effects that a taunt turns on: Zack's blue fire (Dead or Alive 2) and the light on his alien
costume's antenna."""

import math
import struct

import bpy
import numpy as np
from bpy.props import EnumProperty, FloatVectorProperty
from mathutils import Matrix, Vector

from ..formats.bones import BONES_NAMES
from ..exporting.buffers import _decl_material_blocks
from ..formats.resources import _align, _decl_info, _find_model_bases, _read_resource_data_offsets
from ..formats.vertex import _blender_to_game_axes, _game_to_blender_axes
from .cat_edit import _cat_insert_swing
from .model_cat import _doa_body_armature

# .cat swing type 12 (0x5C): +0 joint, +1 how the picture stands (0 turned to the
# camera), +2 number of pictures, +3 the pictures start again, +4 pictures a frame,
# +8 frames between two of them, +0xC rise, +0x10 size, +0x14 growth, +0x18 strength,
# +0x1C fading, +0x20 speed, +0x24 drag, +0x28 two angles and the spread, +0x30 place
# on the joint (game axes), +0x40 list of the pictures' objects, +0x44 the space they
# stay out of {axis, x, y, radius, from, to}. The game reads the record, doa4mods draws
# it, 16 pictures at most at one time.
#
# The game's own antenna light (type 9, 82342668) only shines at the tenth link of the
# first chain. doa4mods 1.35 draws the same light on any joint for a record with 3 at +1;
# of the numbers it only uses the size (+0x10). The other ones are for older versions,
# which show a simpler trail of dots.
#
# The game itself turns such effects on and off for Zack only. doa4mods 1.35 does it for
# the other fighters by the same rules.
#
# A fighter has room for five records of the types 6 to 14 (8321FB80 + 0x3FB0, 0x50
# each, the next table is at + 0x4140). A sixth one would write over that table.
MAX_RECORDS = 5
FIRE_PICTURES = 4
_FADE = 1 / 22
RECORDS = {
    'FIRE': (0.3, 1.0, 0.005, 1.2, -0.05, 0.999, -0.1, 0.015, 0.001),
    'LIGHT': (0.0, 1.5, 0.0, 1.0, -_FADE, 0.999, -_FADE, 0.0, 1.0),
}
_HOW = {'FIRE': 0, 'LIGHT': 3}
EFFECT_NAMES = {'FIRE': "Taunt Fire", 'LIGHT': "Taunt Light"}
_SPREAD = {'FIRE': 8192, 'LIGHT': 0}
_HEAD_SPACE = (1.0, 0.0, 0.045, 0.09, 0.0, 0.21)
# place: (bone, position on it, way of the flames), game axes; the fire's on the head are Zack's own
_WAYS = lambda a, b: (math.cos(a) * math.sin(b), math.sin(a), math.cos(a) * math.cos(b))
_UP = (0, 1, 0)
_BOTH = {'HANDS': (("LeftHand", (0, 0, 0), _UP), ("RightHand", (0, 0, 0), _UP)),
         'FEET': (("LeftFoot", (0, 0, 0), _UP), ("RightFoot", (0, 0, 0), _UP))}
PLACES = {
    'FIRE': dict(_BOTH, HEAD=(("Head", (0.03, 0.098, 0.0996), _WAYS(0, 1.745)),
                              ("Head", (-0.03, 0.098, 0.0996), _WAYS(0, -1.745)))),
    'LIGHT': dict(_BOTH, HEAD=(("Head", (0, 0.35, 0), _UP),)),
}


def _flame_sheet():
    """The pictures of the flame side by side: light on black, it is added to what is behind."""
    n = 64
    im = bpy.data.images.new("Taunt Fire", n * FIRE_PICTURES, n, alpha=False)
    y, x = np.mgrid[0:n, 0:n] / (n - 1.0)               # y: 0 at the bottom, as Blender stores it
    sheet = np.ones((n, n * FIRE_PICTURES, 4), np.float32)
    for k in range(FIRE_PICTURES):
        t = 2 * math.pi * k / FIRE_PICTURES
        sway = 0.05 * np.sin(9 * y + t) * y + 0.03 * np.sin(17 * y - 2 * t) * y
        wide = 0.24 * np.sqrt(np.clip(y / 0.18, 0, 1)) * np.clip(1.05 - y, 0, 1) ** 0.8
        tongues = 0.75 + 0.25 * np.sin(26 * (x - 0.5) + 7 * y + t) * np.sin(11 * y - t)
        heat = np.exp(-((x - 0.5 - sway) / np.maximum(wide, 1e-3)) ** 2) * tongues
        heat *= np.clip(y / 0.08, 0, 1) * np.clip((0.97 - y) / 0.35, 0, 1)
        edge = np.minimum(np.minimum(x, 1 - x), np.minimum(y, 1 - y))
        heat *= np.clip(edge / 0.06, 0, 1)
        rgb = np.stack([heat ** 3 * 0.75, heat ** 1.7 * 0.8, heat ** 0.9], -1)
        sheet[:, k * n:(k + 1) * n, :3] = np.clip(rgb, 0, 1)
    im.pixels.foreach_set(sheet.ravel())
    im.update()
    im.pack()
    return im


def _light_sheet(colour):
    """A ball of light: white in the middle, its colour around it, thin rays, black at the edge."""
    n = 128
    im = bpy.data.images.new("Taunt Light", n, n, alpha=False)
    y, x = (np.mgrid[0:n, 0:n] + 0.5) / n * 2 - 1
    r = np.hypot(x, y)
    turn = np.arctan2(y, x)
    ball = np.clip((0.92 - r) / 0.55, 0, 1) ** 1.3
    rays = np.clip(np.cos(5 * turn + 0.7), 0, 1) ** 40 + 0.7 * np.clip(np.cos(7 * turn + 2), 0, 1) ** 60
    ball = np.clip(ball + 0.25 * rays * np.clip(0.95 - r, 0, 1), 0, 1)
    middle = np.clip((0.42 - r) / 0.32, 0, 1) ** 1.2
    sheet = np.ones((n, n, 4), np.float32)
    for k in range(3):
        sheet[..., k] = np.clip(ball * colour[k] * (1 - middle) + middle, 0, 1)
    im.pixels.foreach_set(sheet.ravel())
    im.update()
    im.pack()
    return im


def _effect_material(effect, colour):
    m = bpy.data.materials.new(EFFECT_NAMES[effect])
    m.use_nodes = True
    nt = m.node_tree
    b = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    n = nt.nodes.new('ShaderNodeTexImage')
    n.image = _flame_sheet() if effect == 'FIRE' else _light_sheet(colour)
    n.location = (-350, 250)
    nt.links.new(n.outputs["Color"], b.inputs["Base Color"])
    m.doa_transparency = 'ADDITIVE'
    m.use_backface_culling = False
    m["_doa_color_init"] = True
    m.doa_color_custom = True
    m.doa_diffuse_color = (1.0, 1.0, 1.0, 1.0)
    m.doa_ambient_color = (1.0, 1.0, 1.0, 1.0)
    return m


def effect_of(o):
    """'FIRE' or 'LIGHT' (files made before 4.2.0 only knew the fire)"""
    e = str(o.get("DOA_TAUNT_EFFECT", 'FIRE'))
    return e if e in RECORDS else 'FIRE'


def effect_objects(objects):
    """{effect: (the pictures in their order, the places)} of a model"""
    out = {}
    for e in RECORDS:
        pics = sorted((o for o in objects if o.type == 'MESH' and o.get("DOA_FIRE_PICTURE") and len(o.data.polygons)
                       and effect_of(o) == e), key=lambda o: (int(o["DOA_FIRE_PICTURE"]), o.name))
        places = sorted((o for o in objects if o.type == 'EMPTY' and o.get("DOA_FIRE_BONE") and effect_of(o) == e),
                        key=lambda o: o.name)
        out[e] = pics, places
    return out


def _effect_bone(arm, name):
    return next((b for b in arm.data.bones if b.name.endswith("-" + name) and "DOA_HIELAY_INDEX" in b
                 and not b.name.startswith(("lo-", "sh-"))), None)


def effect_defs(effect, places, objs, arm, report):
    out = []
    for o in places:
        name = str(o["DOA_FIRE_BONE"])
        bone = _effect_bone(arm, name) if arm is not None else None
        if bone is None or name not in BONES_NAMES:
            report['warnings'].append("taunt effects: %s is left out, this model has no %s" % (o.name, name))
            continue
        rest = o.matrix_world if o.parent is None else _rest_world(o, arm)
        rel = rest.to_translation() - arm.matrix_world @ bone.head_local
        way = _blender_to_game_axes(*(rest.to_3x3() @ Vector((0, 0, 1))).normalized())
        out.append(dict(name=o.name, effect=effect, objs=objs, bone=BONES_NAMES.index(name), pos=tuple(_blender_to_game_axes(*rel)), way=way,
                        size=max(rest.to_scale()), space=_HEAD_SPACE if (effect, name) == ('FIRE', "Head") else (0.0,) * 6))
    return out


def _rest_world(o, arm):
    """where the marker is while the skeleton stands in its rest pose"""
    if o.parent is arm and o.parent_type == 'BONE' and o.parent_bone in arm.data.bones:
        b = arm.data.bones[o.parent_bone]
        return (arm.matrix_world @ b.matrix_local @ Matrix.Translation((0, b.length, 0)) @ o.matrix_parent_inverse
                @ o.matrix_basis)
    return o.matrix_world


def _pictures_glow(raw, xprbase, objs):
    """The pictures as the game's own flames (Zack's): shader 4 (vertex colour x texture, no light of the stage),
    added as it is to what is behind, without depth: the flames would cut each other out. The normals of the
    copied layout become the colour, white."""
    mdl, pool = _find_model_bases(raw, xprbase)
    data = _read_resource_data_offsets(raw, xprbase)[0]
    for k in objs:
        di = _decl_info(raw, xprbase, mdl, k, 0)
        sub = di['subbase']
        at = next((o for o in range(sub + 0x30, sub + struct.unpack_from('>L', raw, sub)[0], 12)
                   if struct.unpack_from('>3L', raw, o)[1:] == (0x2A23B9, 0x30000)), None)
        if at is None:
            raise ValueError("the picture's vertices are not laid out as expected")
        off = struct.unpack_from('>L', raw, at)[0] & 0xFFFF
        struct.pack_into('>2L', raw, at + 4, 0x182886, 0xA0000)
        for v in range(int(di['vert_count'])):
            struct.pack_into('>L', raw, pool + data[int(di['vbuf_index'])] + v * int(di['vsize']) + off, 0xFFFFFFFF)
        for mb in _decl_material_blocks(raw, di['objbase'], 0):
            struct.pack_into('>L', raw, mb + 0x30, 4)
            struct.pack_into('>3L', raw, mb + 0x50, 1, 1, 1)
            struct.pack_into('>3L', raw, mb + 0x60, 0, 0, 0)


def _add_effects_to_cat(cat, defs, report):
    """A type 12 record for each flame and light, as many as the fighter has room for."""
    if not defs or bytes(cat[:4]) != b"CAT\0":
        return cat, 0
    d = bytearray(cat)
    u = lambda o: struct.unpack_from('>L', d, o)[0]
    T = u(8)
    room = MAX_RECORDS
    if T:
        while d[T] != 0xFF:
            room -= 6 <= d[T] <= 14
            T += 8
    else:
        T = u(0xC) or u(0x14) or _align(len(d), 0x100)
        d.extend(bytes(max(0, T - len(d))))
    fits = []
    for f in defs:
        if len(fits) >= room:
            report['warnings'].append("taunt effects: %s is left out. A fighter has room for %d flames and lights together"
                                      % (f['name'], MAX_RECORDS))
            continue
        fits.append(f)
    if not fits:
        return cat, 0
    rows = [(f, RECORDS[f['effect']]) for f in fits]
    d = bytearray(_cat_insert_swing(d, T, _align(8 * len(rows) + 8, 0x100)))
    base = u(8)
    if not base or base > T:
        base = T
        struct.pack_into('>L', d, 8, base)
    d[T + 8 * len(rows)] = 0xFF
    A = u(0xC) or u(0x14)
    if not A:
        d.extend(bytes(_align(len(d), 0x100) - len(d)))
        A = len(d)
    blob = bytearray(0x60 * len(rows))
    lists = {}
    for k, (f, nums) in enumerate(rows):
        if f['effect'] not in lists:
            lists[f['effect']] = len(blob)
            blob += struct.pack('>%dH' % len(f['objs']), *f['objs'])
            blob += bytes(-len(blob) % 4)
        a = math.asin(max(-1.0, min(1.0, f['way'][1])))
        b = math.atan2(f['way'][0], f['way'][2])
        nums = list(nums)
        nums[3] *= f['size']
        nums[4] *= f['size']
        struct.pack_into('>4B9f4h', blob, 0x60 * k, f['bone'], _HOW[f['effect']], len(f['objs']), 1, *nums,
                         round(a * 32768 / math.pi), max(-32768, min(32767, round(b * 32768 / math.pi))),
                         _SPREAD[f['effect']], 0)
        struct.pack_into('>4fL6f', blob, 0x60 * k + 0x30, *f['pos'], 0.0, A + lists[f['effect']] - base, *f['space'])
    d = bytearray(_cat_insert_swing(d, A, _align(len(blob), 0x100)))
    d[A:A + len(blob)] = blob
    for k in range(len(rows)):
        struct.pack_into('>bBBBL', d, T + 8 * k, 12, 0, 0, 0, A + 0x60 * k - base)
    report['warnings'].append("taunt effects: " + ", ".join(f['name'] for f in fits))
    return bytes(d), len(fits)


class DOA_OT_taunt_effect(bpy.types.Operator):
    bl_idname = "doa.taunt_effect"
    bl_label = "Add Taunt Effect"
    bl_options = {'REGISTER', 'UNDO'}

    effect: EnumProperty(name="Effect", options={'HIDDEN', 'SKIP_SAVE'}, items=[
        ('FIRE', "Fire", "Blue fire, like Zack's costume in Dead or Alive 2"),
        ('LIGHT', "Light", "A ball of light with a trail, like the one on the antenna of Zack's alien costume")])
    place: EnumProperty(name="Where", items=[
        ('HEAD', "On the Head (like Zack)", "The fire comes out of the front of the head, the light floats above it"),
        ('HANDS', "On the Hands", "One on each hand"),
        ('FEET', "On the Feet", "One on each foot"),
        ('BONE', "On the Selected Bone", "On the body bone that is selected in Pose Mode"),
        ('REMOVE', "Remove", "Take this effect off the model again")])
    colour: FloatVectorProperty(name="Light Color", subtype='COLOR_GAMMA', size=3, min=0.0, max=1.0,
                                default=(0.95, 0.0, 0.35), description="The color around the white middle of the light")

    @classmethod
    def description(cls, context, props):
        return {'FIRE': "The fighter burns with blue fire after a taunt, like Zack's costume in Dead or Alive 2",
                'LIGHT': "A light with a trail shines after a taunt, like the one on the antenna of Zack's alien costume"}[
                    props.effect] + (". The next taunt or a hit turns it off. The doa4mods plugin, version 1.35 or newer, "
                                     "draws it in the game")

    @classmethod
    def poll(cls, context):
        return _doa_body_armature(context) is not None

    def draw(self, context):
        self.layout.prop(self, "place")
        if self.effect == 'LIGHT':
            self.layout.prop(self, "colour")

    def execute(self, context):
        arm = _doa_body_armature(context)
        col = arm.users_collection[0]
        found = effect_objects(list(col.all_objects))
        pics, places = found[self.effect]
        what = self.effect.lower()
        if self.place == 'REMOVE':
            for o in pics + places:
                bpy.data.objects.remove(o)
            self.report({'INFO'}, "The taunt %s is gone" % what if pics or places else "This model has no taunt " + what)
            return {'FINISHED'}
        if self.place == 'BONE':
            bone = arm.data.bones.active
            name = bone.name.split("-", 1)[-1] if bone is not None else ""
            if name not in BONES_NAMES or _effect_bone(arm, name) != bone:
                self.report({'ERROR'}, "Select one of the body's bones in Pose Mode first")
                return {'CANCELLED'}
            todo = [(name, (0, 0, 0), _UP)]
        else:
            todo = PLACES[self.effect][self.place]
        if any(_effect_bone(arm, n) is None for n, *_x in todo):
            self.report({'ERROR'}, "This model does not have the bones for that")
            return {'CANCELLED'}
        have = {str(o["DOA_FIRE_BONE"]) for o in places}
        if all(n in have for n, *_x in todo):
            self.report({'ERROR'}, "There is already a taunt %s there" % what)
            return {'CANCELLED'}
        todo = [t for t in todo if t[0] not in have]
        used = sum(len(p) for _pics, p in found.values())
        if used + len(todo) > MAX_RECORDS:
            self.report({'ERROR'}, "A fighter has room for %d flames and lights together. This model already has %d"
                        % (MAX_RECORDS, used))
            return {'CANCELLED'}
        if not pics:
            self.add_pictures(arm, col)
        for name, pos, way in todo:
            o = bpy.data.objects.new("%s %s" % (EFFECT_NAMES[self.effect], name), None)
            if self.effect == 'FIRE':
                o.empty_display_type, o.empty_display_size = 'SINGLE_ARROW', 0.15
            else:
                o.empty_display_type, o.empty_display_size = 'SPHERE', 0.075
            o["DOA_FIRE_BONE"] = name
            o["DOA_TAUNT_EFFECT"] = self.effect
            at = arm.matrix_world @ _effect_bone(arm, name).head_local + Vector(_game_to_blender_axes(*pos))
            o.matrix_world = Matrix.Translation(at) @ Vector(
                _game_to_blender_axes(*way)).to_track_quat('Z', 'Y').to_matrix().to_4x4()
            col.objects.link(o)
        self.report({'INFO'}, "Fire added. Each arrow shows where a flame starts and which way it goes"
                    if self.effect == 'FIRE' else "Light added. The small sphere shows where it shines")
        return {'FINISHED'}

    def add_pictures(self, arm, col):
        """The pictures stand next to the model: four flames, or the one light"""
        fire = self.effect == 'FIRE'
        mat = _effect_material(self.effect, self.colour)
        n = FIRE_PICTURES if fire else 1
        x0, x1, z0, z1 = (-0.053, 0.053, -0.022, 0.109) if fire else (-0.075, 0.075, -0.075, 0.075)
        for k in range(n):
            me = bpy.data.meshes.new("%s picture %d" % (EFFECT_NAMES[self.effect], k + 1))
            me.from_pydata([(x0, 0, z0), (x1, 0, z0), (x1, 0, z1), (x0, 0, z1)], [], [(0, 1, 2, 3)])
            uv = me.uv_layers.new(name="UVMap").data
            for i, (x, y) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
                uv[i].uv = ((k + x) / n, y)
            me.materials.append(mat)
            o = bpy.data.objects.new(me.name, me)
            o["DOA_FIRE_PICTURE"] = k + 1
            o["DOA_TAUNT_EFFECT"] = self.effect
            o.location = arm.matrix_world.translation + Vector((0.8 + 0.12 * k, 0, 1.0 if fire else 1.25))
            col.objects.link(o)
