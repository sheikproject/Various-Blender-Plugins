"""New animated textures: all pictures go into one sheet that the game steps through."""

import math
import os
import struct

import bpy
import numpy as np
from bpy.props import CollectionProperty, StringProperty
from bpy_extras.io_utils import ImportHelper

from ..exporting.textures import _image_rgba
from .sources import _doa_role_node, _material_uv_layer, _pow2_size


# ---------------------------------------------------------------------------
# Animated textures: any material can play a list of pictures in game
# ---------------------------------------------------------------------------
# The game's own animated textures (RAY's screens, zac02's chest) are pieces
# with one mesh per picture, and the stage's or costume's own code picks the
# mesh to draw - so a new one cannot be made that way. What every material
# can do is scroll: 82783400 adds speed * (frame counter & mask) to the UVs.
#
# With all pictures in one image (the sheet) and the UVs shrunk to one cell,
# that scroll can step from picture to picture. The low bits of the mask left
# out hold each picture for 1, 2, 4 ... frames. The sheet has C columns and R
# rows (powers of two); one step moves 1/C to the right and 1/(C * R) down,
# so cell t sits at column t % C, t * height / C pixels down, wrapping round:
# each column starts a little lower than the one before it, and after the
# last cell the UVs are back at the first one.
#
# The export makes the sheet, changes the UVs, and puts everything back.
_ANIM_SCROLL = {}         # material name -> (u, v, mask) while an export runs
ANIM_MAX_SIDE = 1024      # pixels, _pow2_size's limit for a new texture


def _anim_frames(mat):
    """The pictures of an animated material, [] when it has none."""
    if mat is None or not getattr(mat, "doa_anim_frames", None):
        return []
    return [f.image for f in mat.doa_anim_frames if f.image is not None and tuple(f.image.size) != (0, 0)]


def _anim_cell_size(mat, frames):
    if mat.doa_anim_size != 'AUTO':
        k = int(mat.doa_anim_size)
        w, h = frames[0].size
        # the longer side gets the chosen size, the other keeps the proportions
        return (k, max(16, _pow2_size(k * h / w))) if w >= h else (max(16, _pow2_size(k * w / h)), k)
    return tuple(max(16, min(256, _pow2_size(x))) for x in frames[0].size)


def _anim_plan(n, fps, cell):
    """How `n` pictures at `fps` a second are played: {cells, hold, loops, fps,
    cols, rows, cell}. Cells and hold are powers of two, so the speed is the
    nearest one that can be made; a sheet with several loops in it gets nearer."""
    target = 60.0 * n / max(fps, 0.1)          # game frames one loop should take
    w, h = cell

    def layout(S):
        # as square as possible, within the size the export writes; each column
        # starts height / columns lower, which has to be whole 4-pixel blocks
        ok = [(max(w << k, h * (S >> k)), 1 << k, S >> k) for k in range(S.bit_length())
              if (h >> k) >= 4 and max(w << k, h * (S >> k)) <= ANIM_MAX_SIDE]
        return min(ok)[1:] if ok else None
    S0 = 2
    while S0 < n:
        S0 *= 2
    while layout(S0) is None and max(w, h) > 16:
        w, h = max(16, w // 2), max(16, h // 2)      # too many pictures for this size
    if layout(S0) is None:
        raise ValueError("An animated texture can have up to 1024 pictures")
    best, S = None, S0
    while layout(S) is not None:
        for hold in (1, 2, 4, 8, 16, 32, 64):
            for loops in range(1, S // n + 1):
                err = abs(math.log(S * hold / loops / target))
                if best is None or err < best[0] - 1e-9:
                    best = (err, S, hold, loops)
        if best[0] < 0.08:
            break
        S *= 2
    _err, S, hold, loops = best
    cols, rows = layout(S)
    return {'cells': S, 'hold': hold, 'loops': loops, 'fps': 60.0 * n * loops / (S * hold),
            'cols': cols, 'rows': rows, 'cell': (w, h)}


def _anim_cell_picture(plan, n, t):
    """Number of the picture in cell `t`."""
    return (t * plan['loops'] * n // plan['cells']) % n


def _anim_sheet(mat, frames, plan):
    """The image with every cell's picture, as a new Blender image."""
    w, h = plan['cell']
    W, H = plan['cols'] * w, plan['rows'] * h
    pics = [_image_rgba(im, w, h) for im in frames]
    out = np.zeros((H, W, 4), dtype=np.float32)
    for t in range(plan['cells']):
        x = (t % plan['cols']) * w
        ys = (np.arange(h) + t * h // plan['cols']) % H
        out[ys, x:x + w] = pics[_anim_cell_picture(plan, len(pics), t)]
    img = bpy.data.images.new("%s (animation)" % mat.name, W, H, alpha=True)
    img.pixels.foreach_set(out[::-1].ravel())
    img.update()
    return img


def _anim_scroll(plan):
    """(u, v per frame, mask) for the material's layer 0."""
    hold, c, r = plan['hold'], plan['cols'], plan['rows']
    return 1.0 / (c * hold), 1.0 / (c * r * hold), (plan['cells'] * hold - 1) & ~(hold - 1)


def _anim_uvs(uv, plan):
    """UVs of the first cell for the (n, 2) UVs `uv` of one face. A face that
    lies in another repeat of the texture is moved back first. Second result:
    False when the face goes past the picture's edge."""
    uv = uv - np.floor(uv.min(0) + 1e-3)
    fits = bool(uv.max() <= 1.02)
    uv = np.clip(uv, 0.0, 1.0)
    w, h = plan['cell']
    W, H = plan['cols'] * w, plan['rows'] * h
    # half a pixel in from the edges, so the next cell never shows
    return np.column_stack([(0.5 + uv[:, 0] * (w - 1)) / W,
                            1.0 - (0.5 + (1.0 - uv[:, 1]) * (h - 1)) / H]), fits


def _node_uv_name(node):
    """Name of the UV map linked to an image node, or None."""
    todo = [node] if node is not None else []
    for _ in range(4):
        links = [l.from_node for n in todo for i in n.inputs if i.name == "Vector" for l in i.links]
        hit = next((n.uv_map for n in links if n.type == 'UVMAP' and n.uv_map), None)
        if hit or not links:
            return hit
        todo = links
    return None


def _anim_uv_layer(mat, me, faces):
    """The UV map the animated picture is on."""
    name = _node_uv_name(_doa_role_node(mat, 'diffuse'))
    if name and name in me.uv_layers:
        uv = me.uv_layers[name].data
        if any(abs(c) > 1e-7 for pi in faces[:200] for li in me.polygons[pi].loop_indices for c in uv[li].uv):
            return me.uv_layers[name]
    return _material_uv_layer(mat, me, faces)


def _anim_shared_maps(mat):
    """Names of the material's other maps that lie on the animated picture's
    UV map: they are squeezed with it and only show a corner of themselves."""
    mine = _node_uv_name(_doa_role_node(mat, 'diffuse'))
    out = []
    for role, text in (('normal', "normal map"), ('specular', "specular map")):
        node = _doa_role_node(mat, role)
        if node is not None and node.image is not None and not node.mute and _node_uv_name(node) == mine:
            out.append(text)
    return out


def _anim_bake(model_col, notes):
    """Before an export: sheets, UVs and scroll of every animated material of
    the model. Returns what _anim_restore needs."""
    undo = {'images': [], 'uvs': [], 'nodes': []}
    _ANIM_SCROLL.clear()
    obs = [o for o in model_col.all_objects if o.type == 'MESH' and not o.get("DOA_ANIM_PREVIEW")]
    plans, seen = {}, set()
    try:
        for mat in {sl.material for o in obs for sl in o.material_slots if sl.material is not None}:
            frames = _anim_frames(mat)
            node = _doa_role_node(mat, 'diffuse') if len(frames) > 1 else None
            if node is None:
                continue
            plan = _anim_plan(len(frames), mat.doa_anim_fps, _anim_cell_size(mat, frames))
            sheet = _anim_sheet(mat, frames, plan)
            undo['images'].append(sheet)
            undo['nodes'].append((node, node.image))
            node.image = sheet
            plans[mat.name] = plan
            _ANIM_SCROLL[mat.name] = _anim_scroll(plan)
            notes.append("%s: animated texture, %d pictures at %.1f a second (%d x %d sheet)" % (
                (mat.name, len(frames), plan['fps']) + tuple(sheet.size)))
            shared = _anim_shared_maps(mat)
            if shared:
                notes.append("%s: the %s will look wrong because it uses the same UV map as the animated texture. "
                             "Remove it from this material" % (mat.name, " and the ".join(shared)))
        for o in obs:
            me = o.data
            if me.name in seen or not plans:
                continue
            seen.add(me.name)
            saved = {}
            for si, sl in enumerate(o.material_slots):
                plan = plans.get(sl.material.name) if sl.material is not None else None
                faces = [p.index for p in me.polygons if p.material_index == si] if plan else []
                layer = _anim_uv_layer(sl.material, me, faces) if faces else None
                if layer is None:
                    continue
                if layer.name not in saved:
                    a = np.empty(len(me.loops) * 2, dtype=np.float32)
                    layer.data.foreach_get("uv", a)
                    saved[layer.name] = [a, a.copy().reshape(-1, 2)]
                now, past = saved[layer.name][1], 0
                for pi in faces:
                    li = list(me.polygons[pi].loop_indices)
                    now[li], fits = _anim_uvs(now[li].astype(np.float64), plan)
                    past += not fits
                if past:
                    notes.append("%s: %d faces of %s repeat the texture. An animated texture cannot repeat: scale the "
                                 "UVs of those faces so the picture fits once" % (sl.material.name, past, o.name))
            for name, (old, now) in saved.items():
                me.uv_layers[name].data.foreach_set("uv", now.ravel())
                undo['uvs'].append((me, name, old))
            if saved:
                me.update()
    except Exception:
        _anim_restore(undo)
        raise
    return undo


def _anim_restore(undo):
    for me, name, old in undo['uvs']:
        me.uv_layers[name].data.foreach_set("uv", old)
        me.update()
    for node, image in undo['nodes']:
        node.image = image
    for im in undo['images']:
        bpy.data.images.remove(im)
    _ANIM_SCROLL.clear()


def _put_scroll(buf, block, values):
    """Write a texture scroll into layer 0 of the material block at `block`."""
    lo = struct.unpack_from('>L', buf, block + 0x1C)[0]
    if not lo or block + lo + 0x3C > len(buf):
        return
    struct.pack_into('>2fL', buf, block + lo + 0x30, *values)
    if values[2]:
        struct.pack_into('>2L', buf, block + lo + 0x10, 0, 0)     # repeat the texture (clamped would smear)


class DOA_PG_anim_frame(bpy.types.PropertyGroup):
    image: bpy.props.PointerProperty(type=bpy.types.Image)


class DOA_OT_anim_load(bpy.types.Operator, ImportHelper):
    bl_idname = "doa.anim_load"
    bl_label = "Load Pictures"
    bl_description = ("Pick all the pictures of the animation (select several files). They play in the order of "
                      "their file names")
    bl_options = {'REGISTER', 'UNDO'}
    filename_ext = ""
    filter_glob: StringProperty(default="*.png;*.tga;*.dds;*.bmp;*.jpg;*.jpeg;*.tif;*.tiff;*.webp", options={'HIDDEN'})
    files: CollectionProperty(type=bpy.types.OperatorFileListElement, options={'HIDDEN', 'SKIP_SAVE'})
    directory: StringProperty(subtype='DIR_PATH', options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return context.active_object is not None and context.active_object.active_material is not None

    def execute(self, context):
        import re
        mat = context.active_object.active_material
        names = [f.name for f in self.files if f.name]
        key = lambda n: [int(x) if x.isdigit() else x.lower() for x in re.split(r'(\d+)', n)]
        paths = [os.path.join(self.directory, n) for n in sorted(names, key=key)]
        images = []
        for p in paths:
            try:
                im = bpy.data.images.load(p, check_existing=True)
                if tuple(im.size) != (0, 0):
                    images.append(im)
            except RuntimeError as exc:
                self.report({'WARNING'}, str(exc))
        if len(images) < 2:
            self.report({'ERROR'}, "Select at least two pictures")
            return {'CANCELLED'}
        node = _doa_role_node(mat, 'diffuse')
        if node is None:
            bpy.ops.doa.add_map(role='diffuse')
            node = _doa_role_node(mat, 'diffuse')
        if node is None:
            self.report({'ERROR'}, "The material has no colour texture to animate")
            return {'CANCELLED'}
        if not len(mat.doa_anim_frames):
            mat.doa_anim_still = node.image
        mat.doa_anim_frames.clear()
        for im in images:
            mat.doa_anim_frames.add().image = im
        node.image = images[0]
        self.report({'INFO'}, "%d pictures" % len(images))
        return {'FINISHED'}


class DOA_OT_anim_clear(bpy.types.Operator):
    bl_idname = "doa.anim_clear"
    bl_label = "Remove Animation"
    bl_description = "Go back to the still texture the material had before"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        mat = context.active_object.active_material if context.active_object is not None else None
        if mat is None:
            return {'CANCELLED'}
        node = _doa_role_node(mat, 'diffuse')
        if node is not None and len(mat.doa_anim_frames):
            node.image = mat.doa_anim_still
        mat.doa_anim_frames.clear()
        mat.doa_anim_still = None
        return {'FINISHED'}


@bpy.app.handlers.persistent
def _doa_anim_frame(scene, _dg=None):
    """Blender's timeline shows the pictures at the speed the game will."""
    t = scene.frame_current * scene.render.fps_base / max(1, scene.render.fps)
    for mat in bpy.data.materials:
        frames = _anim_frames(mat)
        node = _doa_role_node(mat, 'diffuse') if len(frames) > 1 else None
        if node is None:
            continue
        plan = _anim_plan(len(frames), mat.doa_anim_fps, _anim_cell_size(mat, frames))
        cell = int(t * 60.0 / plan['hold'] + 1e-4) % plan['cells']
        im = frames[_anim_cell_picture(plan, len(frames), cell)]
        if node.image is not im:
            node.image = im
