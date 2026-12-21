"""
ui_material_passes.py — per-pass textures and animation in Material Settings
===========================================================================

Every imported material keeps an editable copy of its CzanModel pass graph
(Material.ddrwii_passes): one item per pass (the root pass and its child
passes such as eye/mouth overlays or reflections) with

  * frames      the texture slots the pass shows (slot N = TPL image N) and,
                for timed animation, how long each frame stays (ticks, 60/s);
  * anim type   0 timed / static, 1 eye set, 2 mouth set (event driven);
  * scroll      U/V texture scroll per tick;
  * UV keys     v3 keyed texture-matrix animation (time s, U, V, per-axis
                Linear / Step / End-of-track).

Exporters (ZMB, stage ZMB, "Save into .bin") write these values back with
zmb_material.finalize_passes; untouched passes stay byte-identical.  The
"Replace" and "New Texture" buttons encode images into the material's TPL
through the texture manager.
"""

from __future__ import annotations

import json
import os
import struct

import bpy
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty,
                       IntProperty, StringProperty)
from bpy.types import Operator, Panel, PropertyGroup, UIList

from . import zmb_material
from . import zmb_texnames
from . import zmb_tpl

ANIM_TYPES = (("0", "Timed / Static", "Frames advance with time (one frame = static)"),
              ("1", "Eye Set", "Frames chosen by the game's eye events (blink etc.)"),
              ("2", "Mouth Set", "Frames chosen by the game's mouth events"))
TICKS = 60.0


# ─────────────────────────────────────────────────────────────────────────────
# Property groups
# ─────────────────────────────────────────────────────────────────────────────

def _flag_get(attr):
    def get(self):
        raw = getattr(self, attr)
        return 1 if raw == 1 else (2 if raw == 0xFF else 0)
    return get


def _flag_set(attr):
    def set_(self, value):
        raw = getattr(self, attr)
        if value == 1:
            setattr(self, attr, 1)
        elif value == 2:
            setattr(self, attr, 0xFF)
        elif raw in (1, 0xFF):
            setattr(self, attr, 0)     # keep other "linear" codes (0, 2, 6) as stored
    return set_


_FLAG_ITEMS = (("LINEAR", "Linear", "Interpolate to the next key", 0),
               ("STEP", "Step", "Hold until the next key", 1),
               ("END", "End", "This axis' track ends before this key", 2))


class DDRWII_PassFrame(PropertyGroup):
    slot: IntProperty(name="Slot", min=0, max=0xFFFF,
                      description="Texture slot (= image index in the model's TPL)")
    duration: IntProperty(name="Ticks", min=1, default=10,
                          description="How long this frame is shown (60 ticks = 1 second)")


class DDRWII_PassUvKey(PropertyGroup):
    time: FloatProperty(name="Time", min=0.0, description="Seconds")
    u: FloatProperty(name="U", description="Texture offset U")
    v: FloatProperty(name="V", description="Texture offset V")
    raw_u: IntProperty(default=0)
    raw_v: IntProperty(default=0)
    tail: IntProperty(default=0)
    mode_u: EnumProperty(name="U", items=_FLAG_ITEMS, get=_flag_get("raw_u"), set=_flag_set("raw_u"))
    mode_v: EnumProperty(name="V", items=_FLAG_ITEMS, get=_flag_get("raw_v"), set=_flag_set("raw_v"))


KIND_ITEMS = (("0", "Mesh UVs", "Texture on the mesh UVs (child passes read UVMap2)", 0),
              ("4", "Reflection", "Sphere-mapped reflection from the normals (kind 4)", 4),
              ("2", "Sphere Map", "Sphere-mapped from the normals (kind 2)", 2),
              ("1", "Projected", "Projected coordinates 0.5*(1+p.xy) (kind 1)", 1),
              ("3", "Projected (3)", "Projected coordinates (kind 3)", 3))
BLEND_ITEMS = (("0", "Normal", "SRCALPHA/INVSRCALPHA, depth write, no alpha test", 0),
               ("1", "Additive", "SRCALPHA/ONE: adds light (reflections, glow)", 1),
               ("2", "Darken", "ZERO/INVSRCALPHA: darkens what is behind by alpha", 2),
               ("3", "Alpha Blend", "SRCALPHA/INVSRCALPHA with alpha test (overlays)", 3))
ADD_PRESETS = (("REFLECTION", "Reflection", "Additive sphere-map reflection (kind 4), "
                "like the games' shiny/metal parts"),
               ("OVERLAY", "Overlay (UVMap2)", "Alpha-blended texture over the base on the "
                "mesh's second UV set, e.g. animated eyes/mouth or decals"),
               ("ADDITIVE", "Glow (UVMap2)", "Additive texture on the second UV set, e.g. "
                "scrolling light effects"),
               ("SPHERE", "Sphere Map (kind 2)", "Additive sphere map, kind 2"),
               ("PROJECTED", "Projected", "Additive projected-coordinate texture (kind 1)"))


def _kind_get(self):
    return self.kind if self.kind in (0, 1, 2, 3, 4) else 0


def _kind_set(self, value):
    self.kind = int(value)


def _blend_get(self):
    b = self.blend_byte if self.blend_byte >= 0 else self.blend
    return (b & 0x7F) if (b & 0x7F) in (0, 1, 2, 3) else 0


def _blend_set(self, value):
    b = self.blend_byte if self.blend_byte >= 0 else self.blend
    self.blend_byte = (b & 0x80) | int(value)
    self.blend = int(value)


def _alpha_get(self):
    b = self.blend_byte if self.blend_byte >= 0 else 0
    return bool(b & 0x80)


def _alpha_set(self, value):
    b = self.blend_byte if self.blend_byte >= 0 else self.blend
    self.blend_byte = (b & 0x7F) | (0x80 if value else 0)


class DDRWII_PassItem(PropertyGroup):
    path: StringProperty()                 # "" = root, "0", "0.1" = child path, "new" = added
    offset: IntProperty()                  # pass offset in the source ZMB (node lookup)
    depth: IntProperty()
    kind: IntProperty()
    blend: IntProperty()
    blend_byte: IntProperty(default=-1)    # full +0x12 byte (-1 = not recorded)
    is_new: BoolProperty(default=False)    # added in Blender
    kind_ui: EnumProperty(name="Coordinates", items=KIND_ITEMS, get=_kind_get, set=_kind_set,
                          description="+0x13: where the texture coordinates come from")
    blend_ui: EnumProperty(name="Blend", items=BLEND_ITEMS, get=_blend_get, set=_blend_set,
                           description="+0x12: how this pass is drawn over the ones before")
    alpha_any_ui: BoolProperty(name="Alpha Test > 0", get=_alpha_get, set=_alpha_set,
                               description="Keep pixels with alpha above 0 (else above 160)")
    v3: BoolProperty()
    anim_type: EnumProperty(name="Animation", items=ANIM_TYPES, default="0")
    timed: BoolProperty(name="Timed Frames", default=False,
                        description="Store per-frame timing (needed for more than one frame "
                                    "in a timed animation)")
    frames: CollectionProperty(type=DDRWII_PassFrame)
    frame_index: IntProperty()
    scroll_u: FloatProperty(name="Scroll U", precision=5,
                            description="U offset added every tick (1/60 s)")
    scroll_v: FloatProperty(name="Scroll V", precision=5,
                            description="V offset added every tick (1/60 s)")
    uv_keys: CollectionProperty(type=DDRWII_PassUvKey)
    uv_index: IntProperty()


# ─────────────────────────────────────────────────────────────────────────────
# Import / export glue
# ─────────────────────────────────────────────────────────────────────────────

def _path_str(path):
    return ".".join(str(i) for i in path)


def _path_tuple(text):
    return tuple(int(x) for x in text.split(".")) if text else ()


def populate(mat, zmb_file, root_index):
    """Copy the root's pass graph into mat.ddrwii_passes (once per material)."""
    if mat is None or len(mat.ddrwii_passes):
        return
    info = getattr(zmb_file, "material_table", None)
    root = info.root(root_index) if info is not None else None
    if root is None:
        return
    v3 = info.stride >= 0x40

    def add(p, path):
        item = mat.ddrwii_passes.add()
        item.path = _path_str(path)
        item.offset = p.offset
        item.depth = len(path)
        item.kind = p.kind
        item.blend = p.blend_mode
        item.blend_byte = int(p.flags[2])
        item.v3 = v3
        item.anim_type = str(p.anim_type) if p.anim_type in (0, 1, 2) else "0"
        times = list(p.texture_anim_times)
        item.timed = bool(times)
        prev = 0
        for i, slot in enumerate(p.texture_indices):
            frame = item.frames.add()
            frame.slot = int(slot)
            if i < len(times):
                frame.duration = max(1, int(times[i]) - prev)
                prev = int(times[i])
        item.scroll_u = p.uv_scroll_u
        item.scroll_v = p.uv_scroll_v
        for key in p.uv_anim_keys:
            k = item.uv_keys.add()
            k.time, k.u, k.v = key.floats[0], key.floats[1], key.floats[2]
            k.raw_u, k.raw_v, k.tail = key.flag_u, key.flag_v, key.words[3] & 0xFFFF
        for i, child in enumerate(p.children):
            add(child, path + (i,))
    add(root, ())
    mat["ddrwii_passes_root"] = int(root_index)
    mat["ddrwii_passes_orig"] = _snapshot(mat)


def _snapshot(mat):
    return json.dumps({item.path: _values_key(values_of(item)) for item in mat.ddrwii_passes},
                      separators=(",", ":"))


def _values_key(v):
    return [v.anim_type, v.textures, v.times,
            struct.pack(">ff", v.scroll_u, v.scroll_v).hex(),
            [struct.pack(">fffBBH", *k).hex() for k in v.uv_keys]]


def values_of(item):
    textures = [int(f.slot) for f in item.frames]
    times = []
    # Eye/mouth sets carry frame timings too (e.g. the blink), so timing is
    # kept for every animation type.
    if item.timed and textures:
        total = 0
        for f in item.frames:
            total += max(1, int(f.duration))
            times.append(total)
    keys = [(float(k.time), float(k.u), float(k.v), int(k.raw_u) & 0xFF,
             int(k.raw_v) & 0xFF, int(k.tail) & 0xFFFF) for k in item.uv_keys] if item.v3 else []
    # The game walks keys in time order; keep the list sorted (stable).
    keys.sort(key=lambda k: k[0])
    return zmb_material.PassValues(int(item.anim_type), textures, times,
                                   float(item.scroll_u), float(item.scroll_v), keys)


def collect_overrides(materials, src_path):
    """{root index: {child path: PassValues}} for materials of this source."""
    out = {}
    norm = os.path.normcase(os.path.abspath(src_path)) if src_path else ""
    seen = set()
    for mat in materials:
        if mat is None or mat.name in seen or not len(mat.ddrwii_passes):
            continue
        seen.add(mat.name)
        msrc = mat.get("zmb_source_path", "")
        if norm and msrc and os.path.normcase(os.path.abspath(msrc)) != norm:
            continue
        if mat.get("ddrwii_new_root"):
            continue                       # written by rebuild_pass_graph
        root = int(mat.get("ddrwii_passes_root", mat.get("zmb_mat_idx", 0)))
        try:
            original = json.loads(mat.get("ddrwii_passes_orig", "{}"))
        except Exception:
            original = {}
        per = out.setdefault(root, {})
        for item in mat.ddrwii_passes:
            if item.is_new:
                continue                   # written by rebuild_pass_graph
            vals = values_of(item)
            # Only passes you changed override the source; another Blender
            # material built from the same game material cannot undo them.
            if original.get(item.path) == _values_key(vals):
                continue
            per[_path_tuple(item.path)] = vals
    return out


def apply_material_settings(source: bytes, objects, src_path) -> bytes:
    """Material edits only: root flags (shading, culling, blend, alpha test)
    and every pass's frames / timing / UV animation, written into the source
    ZMB without rebuilding geometry."""
    info = zmb_material._parse_for_edit(source)
    if info is None:
        raise RuntimeError("The source ZMB has no material table")
    data = bytearray(source)
    section = bytearray(data[info.offset:info.end])
    mats = [s.material for o in objects for s in getattr(o, "material_slots", []) if s.material]
    norm = os.path.normcase(os.path.abspath(src_path))
    done = set()
    for mat in mats:
        if mat.name in done or mat.get("zmb_mat_idx", None) is None:
            continue
        msrc = mat.get("zmb_source_path", "")
        if msrc and os.path.normcase(os.path.abspath(msrc)) != norm:
            continue
        done.add(mat.name)
        has_blend = "zmb_blend_mode" in mat
        zmb_material.patch_material_root_flags(
            section, info.offset, info, int(mat["zmb_mat_idx"]),
            shaded=bool(getattr(mat, "ddrwii_shading", True)),
            backface_culling=bool(getattr(mat, "ddrwii_backface_culling", False)),
            blend_mode=int(getattr(mat, "ddrwii_blend_mode", "0")) if has_blend else None,
            alpha_test_any=bool(getattr(mat, "ddrwii_alpha_test_any", False)) if has_blend else None)
    data[info.offset:info.end] = section
    from . import zmb_texnames
    zmb_material.patch_texture_names(data, zmb_texnames.slot_names_for(objects))
    return finalize(bytes(data), source, objects, src_path)


def model_objects(arm):
    return [c for c in arm.children if c.type == "MESH"] if arm is not None else []


def _src_matches(mat, src_path):
    msrc = mat.get("zmb_source_path", "")
    if not src_path or not msrc:
        return True
    return os.path.normcase(os.path.abspath(msrc)) == os.path.normcase(os.path.abspath(src_path))


def new_root_assignments(materials, src_path, root_count):
    """{material name: new root index} for ported materials made into game
    materials ("Make Game Material"); the same order in every exporter."""
    cands = {}
    for mat in materials:
        if (mat is not None and mat.get("ddrwii_new_root") and len(mat.ddrwii_passes)
                and _src_matches(mat, src_path)):
            cands[mat.name] = mat
    return {name: root_count + i for i, name in enumerate(sorted(cands))}


def material_root_index(mat, materials, src_path, root_count):
    """Root index a material exports with, or None to use the exporter's rule."""
    if mat is None:
        return None
    if mat.get("ddrwii_new_root"):
        return new_root_assignments(materials, src_path, root_count).get(mat.name)
    return None


def _child_items(mat):
    return [it for it in mat.ddrwii_passes if it.depth == 1]


def _material_image_name(mat):
    if mat is None or not mat.use_nodes:
        return ""
    for node in mat.node_tree.nodes:
        if node.type == "TEX_IMAGE" and node.image is not None and int(node.get("zmb_pass_offset", -1)) in (-1,):
            return zmb_texnames.image_texture_name(node.image)
    for node in mat.node_tree.nodes:
        if node.type == "TEX_IMAGE" and node.image is not None and node.get("zmb_pass_offset", None) is None:
            return zmb_texnames.image_texture_name(node.image)
    return ""


def _blend_of(item):
    return item.blend_byte if item.blend_byte >= 0 else None


def _root_flags(mat):
    shaded = bool(getattr(mat, "ddrwii_shading", True))
    no_cull = not bool(getattr(mat, "ddrwii_backface_culling", False))
    blend = None
    if "zmb_blend_mode" in mat:
        blend = int(getattr(mat, "ddrwii_blend_mode", "0")) | (
            0x80 if getattr(mat, "ddrwii_alpha_test_any", False) else 0)
    return (shaded, no_cull), blend


def structure_specs(materials, source: bytes, out: bytes, src_path):
    """RootSpec list for zmb_passgraph when a material adds/removes passes,
    changes a pass's coordinates/blend, or is a new game material; else None."""
    from . import zmb_passgraph as pg
    src_info = zmb_material._parse_for_edit(source)
    if src_info is None:
        return None
    count = src_info.root_count
    uniq = []
    for mat in materials:
        if mat is not None and mat not in uniq and len(mat.ddrwii_passes) and _src_matches(mat, src_path):
            uniq.append(mat)
    new_roots = new_root_assignments(uniq, src_path, count)
    changed = bool(new_roots)
    by_root = {}
    for mat in uniq:
        if mat.get("ddrwii_new_root"):
            continue
        r = int(mat.get("ddrwii_passes_root", mat.get("zmb_mat_idx", -1)))
        if not (0 <= r < count) or r in by_root:
            continue
        by_root[r] = mat
        src_root = src_info.root(r)
        kids = _child_items(mat)
        if [k.path for k in kids] != [str(i) for i in range(len(src_root.children))]:
            changed = True
        for item in mat.ddrwii_passes:
            if item.is_new:
                changed = True
                continue
            try:
                p = src_root
                for i in zmb_material_path(item.path):
                    p = p.children[i]
            except Exception:
                continue
            blend = _blend_of(item)
            if item.kind != p.kind or (blend is not None and blend != p.flags[2]):
                changed = True
    if not changed:
        return None

    try:
        original = {}
        for mat in uniq:
            original[mat.name] = json.loads(mat.get("ddrwii_passes_orig", "{}"))
    except Exception:
        original = {}

    def spec_for(mat, item, src_key, template_root=None, is_root=False):
        vals = values_of(item)
        if item.is_new or src_key is None:
            use = vals
        else:
            use = None if original.get(mat.name, {}).get(item.path) == _values_key(vals) else vals
        spec = pg.PassSpec(src=src_key, template_root=template_root, values=use)
        if not is_root:
            spec.kind = int(item.kind)
            blend = _blend_of(item)
            spec.blend = blend if blend is not None else (int(item.blend) & 0x7F)
        return spec

    def children_for(mat, r):
        specs = []
        for item in _child_items(mat):
            key = None if item.is_new or r is None else (r,) + zmb_material_path(item.path)
            specs.append(spec_for(mat, item, key))
        return specs

    roots = []
    for r in range(count):
        mat = by_root.get(r)
        if mat is None:
            roots.append(pg.RootSpec(pg.PassSpec(src=(r,))))
            continue
        flags, blend = _root_flags(mat)
        rspec = spec_for(mat, mat.ddrwii_passes[0], (r,), is_root=True)
        rspec.flags, rspec.blend = flags, blend
        roots.append(pg.RootSpec(rspec, children_for(mat, r)))
    names = None
    for name, index in sorted(new_roots.items(), key=lambda kv: kv[1]):
        mat = next(m for m in uniq if m.name == name)
        template = int(mat.get("ddrwii_template_root", 0))
        if not (0 <= template < count):
            template = 0
        rspec = spec_for(mat, mat.ddrwii_passes[0], None, template_root=template, is_root=True)
        flags, blend = _root_flags(mat)
        rspec.flags = flags
        rspec.blend = blend if blend is not None else 0
        rspec.kind = int(mat.ddrwii_passes[0].kind)
        if not rspec.values.textures:
            # Ported material without frames: its own image's slot.
            if names is None:
                try:
                    names = [zmb_texnames.strip_ext(n).lower()
                             for n in zmb_material.parse_texture_table(out).names]
                except Exception:
                    names = []
            want = zmb_texnames.strip_ext(_material_image_name(mat)).lower()
            if want and want in names:
                rspec.values.textures = [names.index(want)]
            else:
                print(f"[DDR Wii] {mat.name}: texture '{want}' is not in the model's "
                      f"texture table; base pass uses slot 0")
                rspec.values.textures = [0]
        roots.append(pg.RootSpec(rspec, children_for(mat, None)))
    return roots


def zmb_material_path(text):
    return _path_tuple(text)


def finalize(data: bytes, source: bytes, objects, src_path) -> bytes:
    from . import zmb_passgraph as pg
    mats = [s.material for o in objects for s in getattr(o, "material_slots", []) if s.material]
    roots = structure_specs(mats, source, data, src_path)
    if roots is None:
        src_info = zmb_material._parse_for_edit(source)
        out_info = zmb_material._parse_for_edit(data)
        if not (pg.has_external_structure(src_info)
                and not zmb_material.same_layout(data, source, out_info, src_info)):
            return zmb_material.finalize_passes(data, source, collect_overrides(mats, src_path))
        # The source keeps passes after its geometry (an earlier edit): the
        # exporter's copy of the material section points at stale offsets,
        # so the graph is written again from the source.
        roots = [pg.RootSpec(pg.PassSpec(src=(r,))) for r in range(src_info.root_count)]
        overrides = collect_overrides(mats, src_path)
        for r, per in overrides.items():
            if 0 <= r < len(roots):
                root_vals = per.get(())
                if root_vals is not None:
                    roots[r].root.values = root_vals
                src_root = src_info.root(r)
                kids = []
                for i in range(len(src_root.children)):
                    kids.append(pg.PassSpec(src=(r, i), values=per.get((i,))))
                roots[r].children = kids
    return pg.rebuild_pass_graph(data, source, roots)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _armature_for(obj):
    if obj is None:
        return None
    if obj.type == "ARMATURE":
        return obj
    if obj.parent is not None and obj.parent.type == "ARMATURE":
        return obj.parent
    return None


def slot_names(context):
    arm = _armature_for(context.active_object)
    if arm is None:
        return []
    names = [s.tex_name for s in getattr(arm, "ddrwii_tex_slots", [])]
    if not names:
        try:
            names = json.loads(arm.get("zmb_texture_names_json", "[]"))
        except Exception:
            names = []
    return names


def material_tpl(mat, context=None):
    if mat is not None and mat.use_nodes:
        for node in mat.node_tree.nodes:
            img = getattr(node, "image", None)
            if img is not None and img.get("zmb_tpl_path") and os.path.isfile(img["zmb_tpl_path"]):
                return img["zmb_tpl_path"]
    if context is not None:
        p = context.scene.ddrwii_tpl.tpl_path
        if p and os.path.isfile(p):
            return p
    return ""


def _active_pass(context):
    obj = context.active_object
    mat = obj.active_material if obj is not None else None
    if mat is None or not len(mat.ddrwii_passes):
        return mat, None
    idx = min(max(0, mat.ddrwii_pass_index), len(mat.ddrwii_passes) - 1)
    return mat, mat.ddrwii_passes[idx]


def image_for_slot(tpl_path, slot, name):
    for image in bpy.data.images:
        if (image.get("zmb_tpl_path") == tpl_path
                and int(image.get("zmb_tpl_index", -1)) == slot):
            return image
    if name and name in bpy.data.images:
        return bpy.data.images[name]
    tpl = zmb_tpl.parse(tpl_path) if tpl_path else None
    if tpl is None or slot >= len(tpl.images):
        return None
    rgba = zmb_tpl.decode_rgba(tpl, tpl.images[slot])
    if rgba is None:
        return None
    import numpy as np
    info = tpl.images[slot]
    image = bpy.data.images.new(name or f"tpl_slot{slot}", info.width, info.height, alpha=True)
    image.pixels.foreach_set((np.ascontiguousarray(rgba[::-1]).astype(np.float32) / 255.0).ravel())
    image.alpha_mode = "STRAIGHT"
    image["zmb_tpl_path"] = tpl_path
    image["zmb_tpl_index"] = int(slot)
    image.pack()
    return image


def refresh_preview(context, mat):
    """Push the edited pass data into the material's image / mapping nodes."""
    from . import zmb_reader
    if mat is None or not mat.use_nodes:
        return 0
    names = slot_names(context)
    tpl_path = material_tpl(mat, context)
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    try:
        fps = context.scene.render.fps / (context.scene.render.fps_base or 1.0)
    except Exception:
        fps = 60.0
    updated = 0
    for item in mat.ddrwii_passes:
        tex = next((n for n in nodes if n.type == "TEX_IMAGE"
                    and int(n.get("zmb_pass_offset", -1)) == item.offset), None)
        if tex is None or not len(item.frames):
            continue
        frame_names = []
        for f in item.frames:
            name = names[f.slot] if f.slot < len(names) and names[f.slot] else f"slot{f.slot}"
            img = image_for_slot(tpl_path, f.slot, name)
            frame_names.append(img.name if img is not None else name)
            if f is item.frames[0] and img is not None:
                tex.image = img
        tex["zmb_texture_index"] = int(item.frames[0].slot)
        if len(frame_names) > 1:
            vals = values_of(item)
            tex["zmb_texture_anim_names"] = json.dumps(frame_names, separators=(",", ":"))
            tex["zmb_texture_anim_times"] = json.dumps(vals.times, separators=(",", ":"))
            tex["zmb_texture_anim_type"] = int(item.anim_type)
            tex["zmb_texture_anim_start"] = 1
            kind = {"1": "eye set", "2": "mouth set"}.get(item.anim_type, "timed")
            tex.label = f"ZMB animated: {frame_names[0]} ({len(frame_names)} frames, {kind})"
        else:
            for key in ("zmb_texture_anim_names", "zmb_texture_anim_times", "zmb_texture_anim_type"):
                if key in tex:
                    del tex[key]
            tex.label = frame_names[0]
        # UV animation: (re)build the texture-matrix node's keyframes.
        if item.kind == 0:
            mapping = next((n for n in nodes if n.type == "MAPPING"
                            and int(n.get("zmb_uv_pass_offset", -1)) == item.offset), None)
            wants = bool(item.uv_keys) or item.scroll_u != 0.0 or item.scroll_v != 0.0
            if mapping is None and wants and tex.inputs["Vector"].is_linked:
                src = tex.inputs["Vector"].links[0].from_socket
                mapping = nodes.new("ShaderNodeMapping")
                mapping.label = "ZMB texture matrix"
                mapping.location = (tex.location.x - 260, tex.location.y - 40)
                mapping["zmb_uv_pass_offset"] = item.offset
                links.new(src, mapping.inputs["Vector"])
                links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
            if mapping is not None:
                _rebuild_uv_keys(mat, mapping, item, fps, zmb_reader)
        updated += 1
    zmb_reader.update_material_animations(context.scene)
    return updated


class _FakePass:
    def __init__(self, item):
        vals = values_of(item)
        self.uv_scroll_u, self.uv_scroll_v = vals.scroll_u, vals.scroll_v
        self.uv_anim_keys = []
        for t, u, v, fu, fv, tail in vals.uv_keys:
            raw = struct.pack(">fffBBH", t, u, v, fu, fv, tail)
            self.uv_anim_keys.append(zmb_material.UvAnimationKey(
                0, raw.hex(), list(struct.unpack(">4I", raw)), list(struct.unpack(">4f", raw))))


def _rebuild_uv_keys(mat, mapping, item, fps, zmb_reader):
    loc = mapping.inputs["Location"]
    path = loc.path_from_id("default_value")
    ad = mat.node_tree.animation_data
    if ad is not None and ad.action is not None:
        for fc in [fc for fc in ad.action.fcurves if fc.data_path == path]:
            ad.action.fcurves.remove(fc)
    loc.default_value[0] = loc.default_value[1] = 0.0
    zmb_reader._uv_animation(mat, mapping, _FakePass(item), fps)


# ─────────────────────────────────────────────────────────────────────────────
# Operators
# ─────────────────────────────────────────────────────────────────────────────

class _PassOp:
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _active_pass(context)[1] is not None


class DDRWII_OT_PassFrameAdd(_PassOp, Operator):
    """Add a frame (copies the selected one)"""
    bl_idname = "ddrwii.pass_frame_add"
    bl_label = "Add Frame"

    def execute(self, context):
        mat, item = _active_pass(context)
        src = item.frames[item.frame_index] if len(item.frames) else None
        f = item.frames.add()
        if src is not None:
            f.slot, f.duration = src.slot, src.duration
        item.frames.move(len(item.frames) - 1, min(len(item.frames) - 1, item.frame_index + 1))
        item.frame_index = min(len(item.frames) - 1, item.frame_index + 1)
        if len(item.frames) > 1 and (item.anim_type == "0" or item.timed):
            item.timed = True
        refresh_preview(context, mat)
        return {"FINISHED"}


class DDRWII_OT_PassFrameRemove(_PassOp, Operator):
    """Remove the selected frame"""
    bl_idname = "ddrwii.pass_frame_remove"
    bl_label = "Remove Frame"

    def execute(self, context):
        mat, item = _active_pass(context)
        if len(item.frames) <= 1:
            self.report({"WARNING"}, "A textured pass needs at least one frame")
            return {"CANCELLED"}
        item.frames.remove(item.frame_index)
        item.frame_index = max(0, item.frame_index - 1)
        if len(item.frames) == 1 and item.anim_type == "0":
            item.timed = False
        refresh_preview(context, mat)
        return {"FINISHED"}


class DDRWII_OT_PassFrameMove(_PassOp, Operator):
    """Move the selected frame"""
    bl_idname = "ddrwii.pass_frame_move"
    bl_label = "Move Frame"
    direction: IntProperty(default=-1)

    def execute(self, context):
        mat, item = _active_pass(context)
        new = item.frame_index + self.direction
        if 0 <= new < len(item.frames):
            item.frames.move(item.frame_index, new)
            item.frame_index = new
            refresh_preview(context, mat)
        return {"FINISHED"}


def _slot_items(self, context):
    names = slot_names(context)
    items = [(str(i), f"{i}: {n or '(unnamed)'}", "") for i, n in enumerate(names)]
    tpl = zmb_tpl.parse(material_tpl(context.active_object.active_material, context)) \
        if context.active_object and context.active_object.active_material else None
    if tpl is not None:
        for i in range(len(names), len(tpl.images)):
            items.append((str(i), f"{i}: (TPL image, no name)", ""))
    return items or [("0", "0", "")]


class DDRWII_OT_PassFramePick(_PassOp, Operator):
    """Choose the texture slot of the selected frame"""
    bl_idname = "ddrwii.pass_frame_pick"
    bl_label = "Pick Texture"
    bl_property = "slot"
    slot: EnumProperty(name="Texture", items=_slot_items)

    def invoke(self, context, event):
        context.window_manager.invoke_search_popup(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        mat, item = _active_pass(context)
        if not len(item.frames):
            item.frames.add()
        item.frames[item.frame_index].slot = int(self.slot)
        refresh_preview(context, mat)
        return {"FINISHED"}


class DDRWII_OT_PassSetDurations(_PassOp, Operator):
    """Give every frame of the pass the same duration"""
    bl_idname = "ddrwii.pass_set_durations"
    bl_label = "Set All Durations"
    ticks: IntProperty(name="Ticks per Frame", min=1, default=10)

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        mat, item = _active_pass(context)
        for f in item.frames:
            f.duration = self.ticks
        item.timed = True
        refresh_preview(context, mat)
        return {"FINISHED"}


class DDRWII_OT_PassUvKeyAdd(_PassOp, Operator):
    """Add a UV key (after the selected one)"""
    bl_idname = "ddrwii.pass_uvkey_add"
    bl_label = "Add UV Key"

    def execute(self, context):
        mat, item = _active_pass(context)
        src = item.uv_keys[item.uv_index] if len(item.uv_keys) else None
        k = item.uv_keys.add()
        if src is not None:
            k.time, k.u, k.v = src.time + 0.5, src.u, src.v
            k.raw_u = 0 if src.raw_u == 0xFF else src.raw_u
            k.raw_v = 0 if src.raw_v == 0xFF else src.raw_v
        pos = min(len(item.uv_keys) - 1, item.uv_index + 1)
        item.uv_keys.move(len(item.uv_keys) - 1, pos)
        item.uv_index = pos
        refresh_preview(context, mat)
        return {"FINISHED"}


class DDRWII_OT_PassUvKeyRemove(_PassOp, Operator):
    """Remove the selected UV key"""
    bl_idname = "ddrwii.pass_uvkey_remove"
    bl_label = "Remove UV Key"

    def execute(self, context):
        mat, item = _active_pass(context)
        if len(item.uv_keys):
            item.uv_keys.remove(item.uv_index)
            item.uv_index = max(0, item.uv_index - 1)
            refresh_preview(context, mat)
        return {"FINISHED"}


class DDRWII_OT_PassRefresh(_PassOp, Operator):
    """Show the edited frames and UV animation in the material preview"""
    bl_idname = "ddrwii.pass_refresh"
    bl_label = "Update Preview"

    def execute(self, context):
        mat, _item = _active_pass(context)
        n = refresh_preview(context, mat)
        self.report({"INFO"}, f"Updated {n} pass node(s)")
        return {"FINISHED"}


# ─────────────────────────────────────────────────────────────────────────────
# Adding / removing passes, ported materials
# ─────────────────────────────────────────────────────────────────────────────

_PSEUDO_SLOT = 60000      # preview stand-in for "the ported material's own image"


def _fake_keys(vals):
    keys = []
    for t, u, v, fu, fv, tail in vals.uv_keys:
        raw = struct.pack(">fffBBH", t, u, v, fu, fv, tail)
        keys.append(zmb_material.UvAnimationKey(
            0, raw.hex(), list(struct.unpack(">4I", raw)), list(struct.unpack(">4f", raw))))
    return keys


def _fake_pass(item, flags, children, textures=None):
    vals = values_of(item)
    tex = list(textures if textures is not None else vals.textures)
    keys = _fake_keys(vals)
    p = zmb_material.MaterialPass(
        offset=int(item.offset), stride=0x50 if item.v3 else 0x38, root_index=0,
        depth=int(item.depth), flags=tuple(flags), texture_pointer=0,
        texture_index=tex[0] if tex else None, child_count=len(children), child_pointer=0,
        texture_anim_count=len(vals.times), texture_anim_pointer=0,
        texture_anim_times=list(vals.times), uv_scroll_rate=vals.scroll_u,
        uv_anim_count=len(keys), uv_anim_pointer=0, uv_anim_keys=keys,
        children=list(children))
    p.anim_type = vals.anim_type
    p.texture_count = len(tex)
    p.texture_indices = tex
    p.uv_scroll_u, p.uv_scroll_v = vals.scroll_u, vals.scroll_v
    p.uv_matrix_enabled = bool(keys) or vals.scroll_u != 0.0 or vals.scroll_v != 0.0
    return p


class _PreviewModel:
    """Just enough of a ZmbFile for zmb_reader.build_material_nodes."""

    def __init__(self, names, source_path, tpl_path):
        self.texture_names = list(names)
        self.source_path = source_path or "model"
        self.texture_table = None
        self.import_options = {"tpl_path": tpl_path or "", "load_textures": bool(tpl_path)}
        tpl = zmb_tpl.parse(tpl_path) if tpl_path else None
        self._tpl_cache = tpl if tpl is not None else False


def _mesh_has_uv2(context, mat):
    objs = [context.active_object] if context.active_object is not None else []
    objs += [o for o in bpy.data.objects if o.type == "MESH"]
    for obj in objs:
        if obj.type == "MESH" and any(s.material == mat for s in obj.material_slots):
            return obj.data.uv_layers.get("UVMap2") is not None
    return False


def rebuild_preview(context, mat):
    """Rebuild the material's nodes from its pass list (the game look)."""
    from . import zmb_reader
    if mat is None or not len(mat.ddrwii_passes):
        return False
    names = list(slot_names(context))
    tpl_path = material_tpl(mat, context)
    own_image = _material_image_name(mat)
    root_item = mat.ddrwii_passes[0]
    root_tex = None
    if not len(root_item.frames):
        names = names + [""] * max(0, _PSEUDO_SLOT - len(names)) + [own_image or "texture"]
        root_tex = [_PSEUDO_SLOT] if own_image else []
    kids = []
    for item in _child_items(mat):
        blend = _blend_of(item)
        kids.append(_fake_pass(item, (1, 0, blend if blend is not None else item.blend,
                                      item.kind), []))
    (shaded, no_cull), blend = _root_flags(mat)
    if blend is None:
        blend = int(getattr(mat, "ddrwii_blend_mode", "0")) | (
            0x80 if getattr(mat, "ddrwii_alpha_test_any", False) else 0)
    root = _fake_pass(root_item, (1 if shaded else 0, 1 if no_cull else 0, blend,
                                  root_item.kind), kids, root_tex)
    arm = _armature_for(context.active_object)
    src = mat.get("zmb_source_path", "") or (arm.get("zmb_source_path", "") if arm else "")
    zmb_reader.build_material_nodes(mat, root, _PreviewModel(names, src, tpl_path),
                                    _mesh_has_uv2(context, mat))
    zmb_reader.update_material_animations(context.scene)
    return True


def _new_offset(mat):
    used = [int(it.offset) for it in mat.ddrwii_passes]
    return min([-1] + used) - 1


def _auto_preview(context, mat):
    # Imported materials always show the game look; ported ones only after
    # "Rebuild Preview" was used once (it replaces their node tree).
    if mat.get("zmb_mat_idx", None) is not None or mat.get("ddrwii_preview_built"):
        rebuild_preview(context, mat)


class DDRWII_OT_PassAdd(Operator):
    """Add a pass drawn over this material (reflection, overlay, glow...)"""
    bl_idname = "ddrwii.pass_add"
    bl_label = "Add Pass"
    bl_options = {"REGISTER", "UNDO"}

    preset: EnumProperty(name="Type", items=ADD_PRESETS, default="REFLECTION")

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        mat = obj.active_material if obj is not None else None
        return mat is not None and len(mat.ddrwii_passes) > 0

    def execute(self, context):
        from . import zmb_passgraph
        obj = context.active_object
        mat = obj.active_material
        kind, blend, anim = zmb_passgraph.PASS_PRESETS[self.preset]
        root = mat.ddrwii_passes[0]
        item = mat.ddrwii_passes.add()
        item.path = "new"
        item.is_new = True
        item.depth = 1
        item.offset = _new_offset(mat)
        item.kind = kind
        item.blend = blend & 0x7F
        item.blend_byte = blend
        item.v3 = root.v3
        item.anim_type = str(anim)
        slot = None
        if len(root.frames):
            slot = root.frames[0].slot
        else:
            names = [zmb_texnames.strip_ext(n).lower() for n in slot_names(context)]
            own = zmb_texnames.strip_ext(_material_image_name(mat)).lower()
            slot = names.index(own) if own in names else 0
        f = item.frames.add()
        f.slot = int(slot)
        mat.ddrwii_pass_index = len(mat.ddrwii_passes) - 1
        _auto_preview(context, mat)
        if kind == 0 and not _mesh_has_uv2(context, mat):
            self.report({"WARNING"}, "Child passes on mesh UVs read the second UV set: add a "
                                     "'UVMap2' layer to the mesh (character export writes it)")
        else:
            self.report({"INFO"}, "Pass added: pick its texture with Pick Slot / New / Replace")
        return {"FINISHED"}


class DDRWII_OT_PassRemove(Operator):
    """Remove the selected pass (the base pass cannot be removed)"""
    bl_idname = "ddrwii.pass_remove"
    bl_label = "Remove Pass"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        mat, item = _active_pass(context)
        return item is not None and item.depth >= 1

    def execute(self, context):
        mat, item = _active_pass(context)
        start = mat.ddrwii_pass_index
        depth = item.depth
        end = start + 1
        while end < len(mat.ddrwii_passes) and mat.ddrwii_passes[end].depth > depth:
            end += 1
        for i in range(end - 1, start - 1, -1):
            mat.ddrwii_passes.remove(i)
        mat.ddrwii_pass_index = max(0, start - 1)
        _auto_preview(context, mat)
        return {"FINISHED"}


class DDRWII_OT_PassMove(Operator):
    """Change the draw order of the selected child pass"""
    bl_idname = "ddrwii.pass_move"
    bl_label = "Move Pass"
    bl_options = {"REGISTER", "UNDO"}

    direction: IntProperty(default=-1)

    @classmethod
    def poll(cls, context):
        mat, item = _active_pass(context)
        return item is not None and item.depth == 1

    def execute(self, context):
        mat, item = _active_pass(context)
        kids = [i for i, it in enumerate(mat.ddrwii_passes) if it.depth == 1]
        pos = kids.index(mat.ddrwii_pass_index)
        other = pos + self.direction
        if not (0 <= other < len(kids)):
            return {"CANCELLED"}
        a, b = sorted((kids[pos], kids[other]))
        # Children here never have their own children in game files; move
        # the single records.
        mat.ddrwii_passes.move(b, a)
        mat.ddrwii_pass_index = kids[other]
        _auto_preview(context, mat)
        return {"FINISHED"}


class DDRWII_OT_PassRebuildPreview(Operator):
    """Rebuild this material's nodes from its passes (the in-game look).
    Replaces the material's node tree"""
    bl_idname = "ddrwii.pass_rebuild_preview"
    bl_label = "Rebuild Preview"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _active_pass(context)[1] is not None

    def execute(self, context):
        mat, _item = _active_pass(context)
        own = mat.get("zmb_mat_idx", None) is None
        if own:
            # Keep the ported image reachable for the exporters.
            name = _material_image_name(mat)
            if name:
                mat["ddrwii_own_image"] = name
            mat["ddrwii_preview_built"] = True
        rebuild_preview(context, mat)
        return {"FINISHED"}


def _template_items(self, context):
    items = []
    obj = context.active_object
    arm = _armature_for(obj)
    src = arm.get("zmb_source_path", "") if arm is not None else ""
    if src and os.path.isfile(src):
        try:
            info = zmb_material._parse_for_edit(open(src, "rb").read())
            names = slot_names(context)
            for i, root in enumerate(info.roots if info else []):
                tex = root.texture_indices[0] if root.texture_indices else None
                tname = names[tex] if tex is not None and tex < len(names) else "untextured"
                extra = " +reflection" if any(c.kind in (2, 4) for c in root.children) else (
                    " +child" if root.children else "")
                items.append((str(i), f"{i}: {tname}{extra}",
                              f"Copy game material {i} (blend {root.flags[2] & 0x7F})"))
        except Exception:
            pass
    if not items:
        items.append(("0", "0", "Game material 0"))
    _template_items.cache = items
    return items


class DDRWII_OT_MakeGameMaterial(Operator):
    """Give this Blender material its own game material (a new material record
    copied from an existing one) so it can have texture animation, UV
    animation and extra passes like reflections"""
    bl_idname = "ddrwii.make_game_material"
    bl_label = "Make Game Material"
    bl_options = {"REGISTER", "UNDO"}

    template: EnumProperty(name="Copy Settings From", items=_template_items,
                           description="Existing game material whose blend/shading the new "
                                       "one starts from (its textures are not copied)")

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        mat = obj.active_material if obj is not None else None
        return mat is not None and not len(mat.ddrwii_passes)

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        obj = context.active_object
        mat = obj.active_material
        arm = _armature_for(obj)
        src = arm.get("zmb_source_path", "") if arm is not None else ""
        t = int(self.template or 0)
        root = None
        v3 = True
        if src and os.path.isfile(src):
            info = zmb_material._parse_for_edit(open(src, "rb").read())
            if info is not None:
                root = info.root(t)
                v3 = info.stride >= 0x40
        item = mat.ddrwii_passes.add()
        item.path = ""
        item.is_new = True
        item.depth = 0
        item.offset = -1
        item.v3 = v3
        item.kind = 0
        item.blend_byte = int(root.flags[2]) if root is not None else 0
        item.blend = item.blend_byte & 0x7F
        names = [zmb_texnames.strip_ext(n).lower() for n in slot_names(context)]
        own = zmb_texnames.strip_ext(_material_image_name(mat)).lower()
        if own and own in names:
            item.frames.add().slot = names.index(own)
        mat["ddrwii_new_root"] = True
        mat["ddrwii_template_root"] = t
        mat["ddrwii_passes_orig"] = "{}"
        mat["zmb_blend_mode"] = item.blend
        try:
            mat.ddrwii_blend_mode = str(item.blend if item.blend in (0, 1, 2, 3) else 0)
            mat.ddrwii_alpha_test_any = bool(item.blend_byte & 0x80)
            if root is not None:
                mat.ddrwii_shading = root.shaded
                mat.ddrwii_backface_culling = not root.no_cull
        except Exception:
            pass
        if mat.use_nodes:
            for node in mat.node_tree.nodes:
                if node.type == "TEX_IMAGE" and node.image is not None:
                    node["zmb_pass_offset"] = -1
                    break
        mat.ddrwii_pass_index = 0
        if not len(item.frames):
            self.report({"INFO"}, f"'{own or 'no image'}' is not in the Texture Table yet: the "
                                  "exporter adds it and the base pass uses it")
        return {"FINISHED"}


class DDRWII_OT_ClearGameMaterial(Operator):
    """Turn this back into a plain Blender material (exported with the
    exporter's usual material rule)"""
    bl_idname = "ddrwii.clear_game_material"
    bl_label = "Remove Game Material"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        mat = obj.active_material if obj is not None else None
        return mat is not None and bool(mat.get("ddrwii_new_root"))

    def execute(self, context):
        mat = context.active_object.active_material
        mat.ddrwii_passes.clear()
        for key in ("ddrwii_new_root", "ddrwii_template_root", "ddrwii_passes_orig",
                    "ddrwii_preview_built"):
            if key in mat:
                del mat[key]
        return {"FINISHED"}


def _encode_base():
    from . import ui_bin_textures
    return ui_bin_textures


class DDRWII_OT_PassFrameReplace(Operator):
    """Encode an image into the selected frame's TPL slot (every pass using that
    slot changes). Uses the Format / Mipmaps / From Image settings below"""
    bl_idname = "ddrwii.pass_frame_replace"
    bl_label = "Replace Texture"
    bl_options = {"REGISTER", "UNDO"}

    filepath: StringProperty(subtype="FILE_PATH", options={"SKIP_SAVE"})
    filter_glob: StringProperty(default="*.png;*.tga;*.bmp;*.jpg;*.jpeg;*.tif;*.tiff;*.dds;*.exr",
                                options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        mat, item = _active_pass(context)
        return item is not None and len(item.frames) > 0

    def invoke(self, context, event):
        st = context.scene.ddrwii_tpl
        if st.source_image and st.source_image in bpy.data.images:
            return self.execute(context)
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        ubt = _encode_base()
        mat, item = _active_pass(context)
        tpl_path = material_tpl(mat, context)
        if not tpl_path:
            self.report({"ERROR"}, "No TPL for this material: open one in the TPL Textures panel")
            return {"CANCELLED"}
        slot = item.frames[item.frame_index].slot
        try:
            rgba = ubt._EncodeOperator._source_rgba(self, context)
            tpl = zmb_tpl.parse(tpl_path)
            if slot >= len(tpl.images):
                raise RuntimeError(f"Slot {slot} is not in the TPL ({len(tpl.images)} images); "
                                   "use New Texture")
            entries = zmb_tpl.entries_from(tpl)
            st = context.scene.ddrwii_tpl
            fmt = ubt._EncodeOperator._format(st, rgba, entries[slot].fmt)
            entries[slot] = zmb_tpl.make_entry(rgba, fmt, like=entries[slot],
                                               mipmaps=ubt._EncodeOperator._mips(st))
            ubt._write_tpl_and_update(context, tpl_path, entries, slot, rgba)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        refresh_preview(context, mat)
        self.report({"INFO"}, f"Replaced TPL image {slot}")
        return {"FINISHED"}


class DDRWII_OT_PassFrameNewTexture(Operator):
    """Add an image to the material's TPL as a new texture slot and use it for the
    selected frame (or append it as a new frame)"""
    bl_idname = "ddrwii.pass_frame_new_texture"
    bl_label = "New Texture"
    bl_options = {"REGISTER", "UNDO"}

    filepath: StringProperty(subtype="FILE_PATH", options={"SKIP_SAVE"})
    filter_glob: StringProperty(default="*.png;*.tga;*.bmp;*.jpg;*.jpeg;*.tif;*.tiff;*.dds;*.exr",
                                options={"HIDDEN"})
    as_new_frame: BoolProperty(name="Append as New Frame", default=False)
    slot_name: StringProperty(name="Texture Name", default="")

    @classmethod
    def poll(cls, context):
        return _active_pass(context)[1] is not None

    def invoke(self, context, event):
        st = context.scene.ddrwii_tpl
        if st.source_image and st.source_image in bpy.data.images:
            return context.window_manager.invoke_props_dialog(self)
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        ubt = _encode_base()
        mat, item = _active_pass(context)
        tpl_path = material_tpl(mat, context)
        if not tpl_path:
            self.report({"ERROR"}, "No TPL for this material: open one in the TPL Textures panel")
            return {"CANCELLED"}
        st = context.scene.ddrwii_tpl
        try:
            rgba = ubt._EncodeOperator._source_rgba(self, context)
            tpl = zmb_tpl.parse(tpl_path)
            entries = zmb_tpl.entries_from(tpl)
            fmt = ubt._EncodeOperator._format(st, rgba, -1)
            like = None
            if len(item.frames) and item.frames[item.frame_index].slot < len(entries):
                like = entries[item.frames[item.frame_index].slot]
                if st.encode_format == "KEEP":
                    fmt = like.fmt if like.fmt in zmb_tpl.ENCODABLE else 5
            entry = zmb_tpl.make_entry(rgba, fmt, like=like,
                                       mipmaps=ubt._EncodeOperator._mips(st) or False)
            entries.append(entry)
            slot = len(entries) - 1
            ubt._backup_once(tpl_path)
            with open(tpl_path, "wb") as fh:
                fh.write(zmb_tpl.build_tpl(entries))
            name = self.slot_name.strip() or (
                st.source_image or os.path.splitext(os.path.basename(self.filepath))[0])
            if not name.lower().endswith(".tga"):
                name += ".tga"
            arm = _armature_for(context.active_object)
            if arm is not None and hasattr(arm, "ddrwii_tex_slots"):
                if not len(arm.ddrwii_tex_slots):
                    for n in json.loads(arm.get("zmb_texture_names_json", "[]")):
                        arm.ddrwii_tex_slots.add().tex_name = n
                while len(arm.ddrwii_tex_slots) < slot:
                    arm.ddrwii_tex_slots.add().tex_name = ""
                if len(arm.ddrwii_tex_slots) == slot:
                    arm.ddrwii_tex_slots.add().tex_name = name
                else:
                    arm.ddrwii_tex_slots[slot].tex_name = name
            image = image_for_slot(tpl_path, slot, name)
            if image is not None:
                image.name = name
            if self.as_new_frame or not len(item.frames):
                f = item.frames.add()
                if len(item.frames) > 1:
                    f.duration = item.frames[item.frame_index].duration
                    item.frames.move(len(item.frames) - 1, item.frame_index + 1)
                    item.frame_index += 1
                    if item.anim_type == "0" or item.timed:
                        item.timed = True
                item.frames[item.frame_index].slot = slot
            else:
                item.frames[item.frame_index].slot = slot
            if st.tpl_path == tpl_path:
                ubt._refresh_list(context, tpl_path)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        refresh_preview(context, mat)
        self.report({"INFO"}, f"Added TPL image {slot} '{name}'")
        return {"FINISHED"}


class DDRWII_OT_SaveMaterialEdits(Operator):
    """Write only the material edits (flags, textures, frame timing, UV animation)
    of the selected model into a copy of its source ZMB; geometry is copied as is"""
    bl_idname = "ddrwii.save_material_edits"
    bl_label = "Save Material Edits..."
    bl_options = {"REGISTER"}

    filepath: StringProperty(subtype="FILE_PATH")
    filter_glob: StringProperty(default="*.zmb", options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        return _armature_for(context.active_object) is not None

    def invoke(self, context, event):
        arm = _armature_for(context.active_object)
        src = arm.get("zmb_source_path", "")
        self.filepath = os.path.splitext(src)[0] + "_edited.zmb" if src else "edited.zmb"
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        arm = _armature_for(context.active_object)
        src = arm.get("zmb_source_path", "")
        if not src or not os.path.isfile(src):
            self.report({"ERROR"}, "The model's source ZMB is missing")
            return {"CANCELLED"}
        try:
            with open(src, "rb") as fh:
                data = apply_material_settings(fh.read(), model_objects(arm), src)
            with open(bpy.path.abspath(self.filepath), "wb") as fh:
                fh.write(data)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Saved {self.filepath}")
        return {"FINISHED"}


class DDRWII_OT_PassShowTpl(Operator):
    """Open this material's TPL in the TPL Textures panel"""
    bl_idname = "ddrwii.pass_show_tpl"
    bl_label = "Open in TPL Textures"

    def execute(self, context):
        mat = context.active_object.active_material if context.active_object else None
        path = material_tpl(mat)
        if not path:
            self.report({"ERROR"}, "This material has no TPL-backed textures")
            return {"CANCELLED"}
        _encode_base()._refresh_list(context, path)
        _m, item = _active_pass(context)
        if item is not None and len(item.frames):
            st = context.scene.ddrwii_tpl
            st.active = min(item.frames[item.frame_index].slot, max(0, len(st.items) - 1))
        return {"FINISHED"}


# ─────────────────────────────────────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────────────────────────────────────

def pass_label(item):
    if item.depth == 0:
        base = "Base pass"
    elif item.is_new:
        base = "New pass"
    else:
        base = f"Child pass {item.path}"
    if item.depth >= 1:
        b = _blend_of(item)
        mode = (b if b is not None else item.blend) & 0x7F
        base += f" ({dict((int(k), n) for k, n, _d, _i in BLEND_ITEMS).get(mode, mode)})"
    extra = []
    if item.kind == 4 or item.kind == 2:
        extra.append("reflection")
    elif item.kind not in (0,):
        extra.append(f"projected ({item.kind})")
    if item.anim_type == "1":
        extra.append("eye set")
    elif item.anim_type == "2":
        extra.append("mouth set")
    elif len(item.frames) > 1:
        extra.append(f"{len(item.frames)} frames")
    if not len(item.frames):
        extra.append("material's image" if item.depth == 0 and item.is_new else "untextured")
    if item.uv_keys or item.scroll_u or item.scroll_v:
        extra.append("UV anim")
    return base + (" — " + ", ".join(extra) if extra else "")


class DDRWII_UL_Passes(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        layout.label(text=pass_label(item), icon="NODE_MATERIAL" if item.depth == 0 else "DOT")


class DDRWII_UL_PassFrames(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        names = slot_names(context)
        name = names[item.slot] if item.slot < len(names) else "(no name)"
        row = layout.row(align=True)
        row.label(text=f"{index}", icon="IMAGE_DATA")
        row.prop(item, "slot", text="")
        row.label(text=name)
        if data.timed:
            row.prop(item, "duration", text="")


class DDRWII_UL_PassUvKeys(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.prop(item, "time", text="t")
        row.prop(item, "u", text="U")
        row.prop(item, "v", text="V")


class DDRWII_PT_MatTextures(Panel):
    bl_label = "Textures & Animation"
    bl_idname = "DDRWII_PT_mat_textures"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "DDR Wii"
    bl_parent_id = "DDRWII_PT_mat_settings"

    def draw(self, context):
        layout = self.layout
        obj = context.active_object
        if obj is None or obj.type != "MESH":
            layout.label(text="Select a mesh; its active material is edited", icon="INFO")
            return
        layout.template_list("MATERIAL_UL_matslots", "", obj, "material_slots",
                             obj, "active_material_index", rows=2)
        mat = obj.active_material
        if mat is None:
            return
        if not len(mat.ddrwii_passes):
            # Blender-native / ported material: its images' names are the
            # texture names the exporters write.
            imgs = []
            if mat.use_nodes:
                for node in mat.node_tree.nodes:
                    if node.type == "TEX_IMAGE" and node.image and node.image not in imgs:
                        imgs.append(node.image)
            box = layout.box()
            box.label(text="Ported material: exported texture names", icon="TEXTURE")
            for img in imgs:
                row = box.row()
                row.prop(img, "name", text="", icon="ERROR" if len(
                    zmb_texnames.strip_ext(img.name)) + 4 > 31 else "IMAGE_DATA")
                row.label(text=zmb_texnames.image_texture_name(img))
            if not imgs:
                box.label(text="No image textures in this material")
            box = layout.box()
            box.label(text="Texture animation / reflections need a game material:", icon="INFO")
            box.operator(DDRWII_OT_MakeGameMaterial.bl_idname, icon="ADD")
            return
        if mat.get("ddrwii_new_root"):
            row = layout.row(align=True)
            row.label(text=f"New game material (settings from {mat.get('ddrwii_template_root', 0)})",
                      icon="MATERIAL")
            row.operator(DDRWII_OT_ClearGameMaterial.bl_idname, text="", icon="X")
        row = layout.row()
        row.template_list("DDRWII_UL_Passes", "", mat, "ddrwii_passes",
                          mat, "ddrwii_pass_index", rows=3)
        col = row.column(align=True)
        col.operator_menu_enum(DDRWII_OT_PassAdd.bl_idname, "preset", text="", icon="ADD")
        col.operator(DDRWII_OT_PassRemove.bl_idname, text="", icon="REMOVE")
        col.separator()
        col.operator(DDRWII_OT_PassMove.bl_idname, text="", icon="TRIA_UP").direction = -1
        col.operator(DDRWII_OT_PassMove.bl_idname, text="", icon="TRIA_DOWN").direction = 1
        _m, item = _active_pass(context)
        if item is None:
            return
        if item.depth >= 1:
            box = layout.box()
            box.label(text="Pass", icon="NODE_MATERIAL")
            box.prop(item, "kind_ui")
            row = box.row(align=True)
            row.prop(item, "blend_ui")
            if item.blend_ui != "0":
                row.prop(item, "alpha_any_ui", text="Alpha > 0")
            if item.kind == 0 and not _mesh_has_uv2(context, mat):
                box.label(text="Mesh UVs on a child pass read 'UVMap2': add that UV layer",
                          icon="ERROR")
            if item.depth > 1:
                box.label(text="The game does not load passes below a child", icon="ERROR")
            n_kids = len(_child_items(mat))
            if n_kids > 1:
                box.label(text=f"{n_kids} child passes: game files use at most one", icon="INFO")
        elif mat.get("ddrwii_new_root") and not len(item.frames):
            layout.label(text=f"Base texture: {_material_image_name(mat) or '(none)'} "
                              "(the material's image)", icon="IMAGE_DATA")

        box = layout.box()
        box.label(text="Textures", icon="TEXTURE")
        box.prop(item, "anim_type")
        row = box.row()
        row.template_list("DDRWII_UL_PassFrames", "", item, "frames", item, "frame_index", rows=3)
        col = row.column(align=True)
        col.operator(DDRWII_OT_PassFrameAdd.bl_idname, text="", icon="ADD")
        col.operator(DDRWII_OT_PassFrameRemove.bl_idname, text="", icon="REMOVE")
        col.separator()
        col.operator(DDRWII_OT_PassFrameMove.bl_idname, text="", icon="TRIA_UP").direction = -1
        col.operator(DDRWII_OT_PassFrameMove.bl_idname, text="", icon="TRIA_DOWN").direction = 1
        row = box.row(align=True)
        row.operator(DDRWII_OT_PassFramePick.bl_idname, text="Pick Slot", icon="VIEWZOOM")
        row.operator(DDRWII_OT_PassFrameReplace.bl_idname, text="Replace", icon="FILE_REFRESH")
        row.operator(DDRWII_OT_PassFrameNewTexture.bl_idname, text="New", icon="ADD")
        arm = _armature_for(obj)
        if len(item.frames) and arm is not None:
            slot = item.frames[min(item.frame_index, len(item.frames) - 1)].slot
            slots = getattr(arm, "ddrwii_tex_slots", [])
            if slot < len(slots):
                row = box.row(align=True)
                row.prop(slots[slot], "tex_name", text=f"Name (slot {slot})",
                         icon="ERROR" if len(slots[slot].tex_name) > 31 else "SORTALPHA")
            else:
                box.label(text=f"Slot {slot} has no name in the Texture Table", icon="INFO")
        row = box.row(align=True)
        row.prop(item, "timed")
        if item.timed:
            row.operator(DDRWII_OT_PassSetDurations.bl_idname, text="Set All", icon="TIME")
            total = sum(max(1, f.duration) for f in item.frames)
            box.label(text=f"{'Loop' if item.anim_type == '0' else 'Sequence'}: "
                           f"{total} ticks = {total / TICKS:.2f} s")
        elif item.anim_type == "0" and len(item.frames) > 1:
            box.label(text="Several frames without timing: only frame 0 is shown",
                      icon="ERROR")
        if item.anim_type != "0":
            box.label(text="The game starts this set on its own events (blink, talk)",
                      icon="INFO")
        tpl = zmb_tpl.parse(material_tpl(mat, context)) if material_tpl(mat, context) else None
        if tpl is not None:
            missing = [f.slot for f in item.frames if f.slot >= len(tpl.images)]
            if missing:
                box.label(text=f"Slots not in the TPL: {missing}", icon="ERROR")
        st = context.scene.ddrwii_tpl
        enc = box.column(align=True)
        enc.prop(st, "encode_format")
        enc.prop(st, "mipmaps")
        enc.prop_search(st, "source_image", bpy.data, "images", text="From Image")
        box.operator(DDRWII_OT_PassShowTpl.bl_idname, icon="IMAGE_DATA")

        box = layout.box()
        box.label(text="UV Animation", icon="UV")
        if item.kind != 0:
            box.label(text="This pass uses generated coordinates (no texture matrix)")
        else:
            row = box.row(align=True)
            row.prop(item, "scroll_u")
            row.prop(item, "scroll_v")
            box.label(text=f"= {item.scroll_u * TICKS:.4f} / {item.scroll_v * TICKS:.4f} per second")
            if item.v3:
                row = box.row()
                row.template_list("DDRWII_UL_PassUvKeys", "", item, "uv_keys", item, "uv_index",
                                  rows=3)
                col = row.column(align=True)
                col.operator(DDRWII_OT_PassUvKeyAdd.bl_idname, text="", icon="ADD")
                col.operator(DDRWII_OT_PassUvKeyRemove.bl_idname, text="", icon="REMOVE")
                if len(item.uv_keys):
                    k = item.uv_keys[min(item.uv_index, len(item.uv_keys) - 1)]
                    r = box.row(align=True)
                    r.prop(k, "mode_u", text="U")
                    r.prop(k, "mode_v", text="V")
                    box.label(text="Keys override the scroll rates when present", icon="INFO")
            else:
                box.label(text="Keyed UV animation needs a v3 material table (HP3+)")
        row = layout.row(align=True)
        row.operator(DDRWII_OT_PassRefresh.bl_idname, icon="FILE_REFRESH")
        row.operator(DDRWII_OT_PassRebuildPreview.bl_idname, icon="SHADING_TEXTURE")
        col = layout.column(align=True)
        col.label(text="Written by Export ZMB / Export Stage ZMB / Save into .bin,", icon="EXPORT")
        col.label(text="or without touching geometry:")
        col.operator(DDRWII_OT_SaveMaterialEdits.bl_idname, icon="FILE_TICK")


classes = (
    DDRWII_PassFrame,
    DDRWII_PassUvKey,
    DDRWII_PassItem,
    DDRWII_OT_PassFrameAdd,
    DDRWII_OT_PassFrameRemove,
    DDRWII_OT_PassFrameMove,
    DDRWII_OT_PassFramePick,
    DDRWII_OT_PassSetDurations,
    DDRWII_OT_PassUvKeyAdd,
    DDRWII_OT_PassUvKeyRemove,
    DDRWII_OT_PassRefresh,
    DDRWII_OT_PassAdd,
    DDRWII_OT_PassRemove,
    DDRWII_OT_PassMove,
    DDRWII_OT_PassRebuildPreview,
    DDRWII_OT_MakeGameMaterial,
    DDRWII_OT_ClearGameMaterial,
    DDRWII_OT_PassFrameReplace,
    DDRWII_OT_PassFrameNewTexture,
    DDRWII_OT_SaveMaterialEdits,
    DDRWII_OT_PassShowTpl,
    DDRWII_UL_Passes,
    DDRWII_UL_PassFrames,
    DDRWII_UL_PassUvKeys,
    DDRWII_PT_MatTextures,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Material.ddrwii_passes = CollectionProperty(type=DDRWII_PassItem)
    bpy.types.Material.ddrwii_pass_index = IntProperty()


def unregister():
    del bpy.types.Material.ddrwii_pass_index
    del bpy.types.Material.ddrwii_passes
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
