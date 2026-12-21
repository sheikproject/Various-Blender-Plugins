"""
ui_bin_textures.py — .bin import, TPL texture manager and "Save into .bin"
=========================================================================

Texture manager workflow (3D View > Sidebar > DDR Wii > TPL Textures):
  1. "Load from Selection" lists the TPL used by the selected model (or pick
     any .tpl file).  Each row is one TPL image = one ZMB texture slot.
  2. "Replace" encodes a Blender image (or a PNG/TGA/... on disk) into the
     selected slot, keeping its sampler state; "Add" appends a new image
     (and a matching texture-table slot on the model's armature).
  3. Edits are written to the .tpl straight away (a .bak copy is kept for
     files outside the import workspace).  For textures that came from a
     .bin, "Save into .bin" puts the TPL (and, optionally, the re-exported
     model) back into the original .bin; a .bak copy is kept there too.
"""

from __future__ import annotations

import os
import shutil
import tempfile

import bpy
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty,
                       IntProperty, StringProperty)
from bpy.types import Operator, Panel, PropertyGroup, UIList
from bpy_extras.io_utils import ImportHelper

from . import zmb_bin_import
from . import zmb_tpl
from . import zmb_wii

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None


FORMAT_ITEMS = (
    ("KEEP", "Keep Current", "Use the format of the image being replaced "
                             "(paletted C4/C8/C14X2 become RGB5A3)"),
    ("AUTO", "Auto", "CMPR for opaque / cut-out images, RGB5A3 for soft alpha"),
    ("14", "CMPR", "4 bpp compressed, 1-bit alpha (most game textures)"),
    ("5", "RGB5A3", "16 bpp, 3-bit alpha"),
    ("6", "RGBA8", "32 bpp, full quality"),
    ("4", "RGB565", "16 bpp, no alpha"),
    ("3", "IA8", "Greyscale + alpha, 16 bpp"),
    ("2", "IA4", "Greyscale + alpha, 8 bpp"),
    ("1", "I8", "Greyscale, 8 bpp"),
    ("0", "I4", "Greyscale, 4 bpp"),
)
WRAP_ITEMS = (("0", "Clamp", ""), ("1", "Repeat", ""), ("2", "Mirror", ""))
MIP_ITEMS = (("KEEP", "Keep", "Mipmaps only if the replaced image had them"),
             ("ON", "On", "Generate mipmaps"), ("OFF", "Off", "No mipmaps"))


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _rgba_from_blender_image(image):
    """Blender image -> (H, W, 4) uint8, top row first, in display (sRGB) values."""
    w, h = image.size
    if w == 0 or h == 0:
        raise RuntimeError(f"Image '{image.name}' has no pixels (is the file missing?)")
    px = np.empty(w * h * 4, np.float32)
    image.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)[::-1]
    if image.is_float and image.colorspace_settings.name not in ("sRGB", "Non-Color", "Raw"):
        rgb = np.clip(px[..., :3], 0.0, 1.0)
        px[..., :3] = np.where(rgb <= 0.0031308, rgb * 12.92,
                               1.055 * np.power(rgb, 1 / 2.4) - 0.055)
    return np.clip(px * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _push_pixels(image, rgba):
    h, w = rgba.shape[:2]
    if tuple(image.size) != (w, h):
        image.scale(w, h)
    image.pixels.foreach_set((rgba[::-1].astype(np.float32) / 255.0).ravel())
    image.update()
    try:
        image.pack()
    except Exception:
        pass


def _images_for_tpl(tpl_path):
    norm = os.path.normcase(os.path.abspath(tpl_path))
    out = {}
    for image in bpy.data.images:
        p = image.get("zmb_tpl_path")
        if p and os.path.normcase(os.path.abspath(p)) == norm:
            out.setdefault(int(image.get("zmb_tpl_index", -1)), []).append(image)
    return out


def _tpl_paths_of(objects):
    paths = []
    for obj in objects:
        for slot in getattr(obj, "material_slots", []):
            mat = slot.material
            if not mat or not mat.use_nodes:
                continue
            for node in mat.node_tree.nodes:
                img = getattr(node, "image", None)
                p = img.get("zmb_tpl_path") if img is not None else None
                if p and p not in paths:
                    paths.append(p)
    return paths


def _related_objects(context):
    objs = set(context.selected_objects)
    if context.active_object:
        objs.add(context.active_object)
    for obj in list(objs):
        if obj.type == "ARMATURE":
            objs.update(obj.children)
        if obj.parent is not None and obj.parent.type == "ARMATURE":
            objs.update(obj.parent.children)
        if obj.instance_type == "COLLECTION" and obj.instance_collection:
            objs.update(obj.instance_collection.all_objects)
    return [o for o in objs if o.type == "MESH"]


def _armature_for_tpl(tpl_path):
    for image_list in _images_for_tpl(tpl_path).values():
        for image in image_list:
            for mat in bpy.data.materials:
                if not mat.use_nodes or not any(getattr(n, "image", None) == image
                                                 for n in mat.node_tree.nodes):
                    continue
                for obj in bpy.data.objects:
                    if obj.type == "MESH" and any(s.material == mat for s in obj.material_slots):
                        if obj.parent is not None and obj.parent.type == "ARMATURE":
                            return obj.parent
    return None


def _backup_once(path):
    if zmb_wii.member_for_file(path) is not None:
        return  # workspace copy; the .bin gets its own .bak when saved
    bak = path + ".bak"
    if os.path.isfile(path) and not os.path.exists(bak):
        shutil.copyfile(path, bak)


def _tag_redraw(context):
    for area in context.screen.areas if context.screen else []:
        area.tag_redraw()


# ─────────────────────────────────────────────────────────────────────────────
# Property groups
# ─────────────────────────────────────────────────────────────────────────────

class DDRWII_TplItem(PropertyGroup):
    index: IntProperty()
    label: StringProperty()
    fmt: IntProperty()
    width: IntProperty()
    height: IntProperty()
    mips: IntProperty()
    wrap: StringProperty()


class DDRWII_TplSettings(PropertyGroup):
    tpl_path: StringProperty(name="TPL", subtype="FILE_PATH",
                             description="TPL file being managed")
    items: CollectionProperty(type=DDRWII_TplItem)
    active: IntProperty(name="Image", default=0)
    encode_format: EnumProperty(name="Format", items=FORMAT_ITEMS, default="KEEP")
    mipmaps: EnumProperty(name="Mipmaps", items=MIP_ITEMS, default="KEEP")
    source_image: StringProperty(name="Image",
                                 description="Blender image to encode (empty = pick a file)")


def _settings(context):
    return context.scene.ddrwii_tpl


def _refresh_list(context, tpl_path):
    st = _settings(context)
    st.tpl_path = tpl_path
    st.items.clear()
    tpl = zmb_tpl.parse(tpl_path)
    if tpl is None:
        raise RuntimeError(f"Not a TPL file: {tpl_path}")
    names = _images_for_tpl(tpl_path)
    arm = _armature_for_tpl(tpl_path)
    slot_names = [s.tex_name for s in getattr(arm, "ddrwii_tex_slots", [])] if arm else []
    for image in tpl.images:
        item = st.items.add()
        item.index = image.index
        if image.index < len(slot_names) and slot_names[image.index]:
            item.label = slot_names[image.index]
        elif image.index in names:
            item.label = names[image.index][0].name
        else:
            item.label = f"image {image.index}"
        item.fmt = image.fmt
        item.width, item.height = image.width, image.height
        item.mips = image.max_lod
        item.wrap = "/".join(("clamp", "repeat", "mirror")[min(w, 2)]
                             for w in (image.wrap_s, image.wrap_t))
    st.active = min(st.active, max(0, len(st.items) - 1))
    return tpl


# ─────────────────────────────────────────────────────────────────────────────
# Operators
# ─────────────────────────────────────────────────────────────────────────────

class DDRWII_OT_ImportBin(Operator, ImportHelper):
    """Import a stage or character .bin with every model, texture and placement"""
    bl_idname = "import_scene.ddrwii_bin"
    bl_label = "Import DDR Wii .bin"
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".bin"
    filter_glob: StringProperty(default="*.bin", options={"HIDDEN"})

    load_textures: BoolProperty(name="Load Textures", default=True)
    shading_style: EnumProperty(
        name="Shading",
        items=(("GAME", "Game (unlit)", "Texture x vertex color, as the game draws it"),
               ("LIT", "Lit preview", "Principled BSDF")),
        default="GAME")
    texture_bin: StringProperty(
        name="Costume .bin",
        description="Character only: texture .bin to use (empty = the first costume "
                    "next to the model, e.g. CHR6101.bin for CHR6100.bin)",
        subtype="FILE_PATH", default="")
    import_collision: BoolProperty(
        name="Import COL Model", default=True,
        description="Stage only: import the COL_ helper model (hidden)")
    import_locators: BoolProperty(
        name="Import Locators", default=True,
        description="Stage only: empties for OBJSET_/EFF_/LIGPOS_/LIGTAR_ nodes (hidden)")

    def execute(self, context):
        try:
            zmb_bin_import.load(context, self.filepath,
                                load_textures=self.load_textures,
                                shading_style=self.shading_style,
                                texture_bin=self.texture_bin,
                                import_collision=self.import_collision,
                                import_locators=self.import_locators,
                                report=self.report)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class DDRWII_OT_TplFromSelection(Operator):
    """List the TPL images used by the selected model"""
    bl_idname = "ddrwii.tpl_from_selection"
    bl_label = "Load from Selection"

    def execute(self, context):
        paths = _tpl_paths_of(_related_objects(context))
        if not paths:
            self.report({"ERROR"}, "The selection has no TPL-backed textures "
                                   "(import with Load Textures enabled)")
            return {"CANCELLED"}
        current = _settings(context).tpl_path
        if current in paths and len(paths) > 1:
            path = paths[(paths.index(current) + 1) % len(paths)]
        else:
            path = paths[0]
        try:
            _refresh_list(context, path)
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        if len(paths) > 1:
            self.report({"INFO"}, f"Selection uses {len(paths)} TPLs; click again to cycle")
        return {"FINISHED"}


class DDRWII_OT_TplOpen(Operator, ImportHelper):
    """Manage the images of a .tpl file"""
    bl_idname = "ddrwii.tpl_open"
    bl_label = "Open TPL"
    filename_ext = ".tpl"
    filter_glob: StringProperty(default="*.tpl", options={"HIDDEN"})

    def execute(self, context):
        try:
            _refresh_list(context, self.filepath)
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


def _write_tpl_and_update(context, tpl_path, entries, changed_index, rgba):
    _backup_once(tpl_path)
    data = zmb_tpl.build_tpl(entries)
    with open(tpl_path, "wb") as fh:
        fh.write(data)
    # Show the result as the game will decode it.
    tpl = zmb_tpl.parse(tpl_path)
    decoded = zmb_tpl.decode_rgba(tpl, tpl.images[changed_index])
    shown = decoded if decoded is not None else rgba
    for image in _images_for_tpl(tpl_path).get(changed_index, []):
        _push_pixels(image, shown)
        info = tpl.images[changed_index]
        for mat in bpy.data.materials:
            if mat.use_nodes:
                for node in mat.node_tree.nodes:
                    if getattr(node, "image", None) == image:
                        node.extension = info.blender_extension
                        node.interpolation = info.blender_interpolation
    _refresh_list(context, tpl_path)
    _tag_redraw(context)
    return tpl


class _EncodeOperator:
    filepath: StringProperty(subtype="FILE_PATH", options={"SKIP_SAVE"})
    filter_glob: StringProperty(default="*.png;*.tga;*.bmp;*.jpg;*.jpeg;*.tif;*.tiff;*.dds;*.exr",
                                options={"HIDDEN"})

    def invoke(self, context, event):
        st = _settings(context)
        if st.source_image and st.source_image in bpy.data.images:
            return self.execute(context)
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def _source_rgba(self, context):
        st = _settings(context)
        if st.source_image and st.source_image in bpy.data.images:
            return _rgba_from_blender_image(bpy.data.images[st.source_image])
        if not self.filepath:
            raise RuntimeError("Pick an image file or set a Blender image")
        image = bpy.data.images.load(self.filepath, check_existing=False)
        try:
            return _rgba_from_blender_image(image)
        finally:
            bpy.data.images.remove(image)

    @staticmethod
    def _format(st, rgba, like_fmt):
        if st.encode_format == "AUTO":
            return zmb_tpl.suggest_format(rgba)
        if st.encode_format == "KEEP":
            if like_fmt in zmb_tpl.ENCODABLE:
                return like_fmt
            return 5
        return int(st.encode_format)

    @staticmethod
    def _mips(st):
        return None if st.mipmaps == "KEEP" else st.mipmaps == "ON"


class DDRWII_OT_TplReplace(_EncodeOperator, Operator):
    """Encode an image into the selected TPL slot (keeps its wrap/filter settings)"""
    bl_idname = "ddrwii.tpl_replace"
    bl_label = "Replace Image"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        st = _settings(context)
        if np is None or not st.items:
            return {"CANCELLED"}
        index = st.items[st.active].index
        try:
            tpl = zmb_tpl.parse(st.tpl_path)
            entries = zmb_tpl.entries_from(tpl)
            rgba = self._source_rgba(context)
            like = entries[index]
            fmt = self._format(st, rgba, like.fmt)
            entries[index] = zmb_tpl.make_entry(rgba, fmt, like=like, mipmaps=self._mips(st))
            _write_tpl_and_update(context, st.tpl_path, entries, index, rgba)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Replaced image {index} ({zmb_tpl.FORMAT_NAMES[fmt]} "
                              f"{rgba.shape[1]}x{rgba.shape[0]})")
        return {"FINISHED"}


class DDRWII_OT_TplAdd(_EncodeOperator, Operator):
    """Append an image to the TPL and a matching texture slot to the model"""
    bl_idname = "ddrwii.tpl_add"
    bl_label = "Add Image"
    bl_options = {"REGISTER", "UNDO"}

    slot_name: StringProperty(name="Texture Name", default="",
                              description="Name for the new ZMB texture-table slot "
                                          "(default: the image file name)")

    def execute(self, context):
        st = _settings(context)
        if np is None or not st.tpl_path:
            return {"CANCELLED"}
        try:
            tpl = zmb_tpl.parse(st.tpl_path)
            entries = zmb_tpl.entries_from(tpl)
            rgba = self._source_rgba(context)
            fmt = self._format(st, rgba, -1)
            entry = zmb_tpl.make_entry(rgba, fmt, mipmaps=self._mips(st) or False)
            entries.append(entry)
            index = len(entries) - 1
            _backup_once(st.tpl_path)
            with open(st.tpl_path, "wb") as fh:
                fh.write(zmb_tpl.build_tpl(entries))
            name = self.slot_name.strip() or (
                st.source_image or os.path.splitext(os.path.basename(self.filepath))[0])
            image = bpy.data.images.new(name, rgba.shape[1], rgba.shape[0], alpha=True)
            image["zmb_tpl_path"] = st.tpl_path
            image["zmb_tpl_index"] = index
            decoded = zmb_tpl.decode_rgba(zmb_tpl.parse(st.tpl_path),
                                          zmb_tpl.parse(st.tpl_path).images[index])
            _push_pixels(image, decoded if decoded is not None else rgba)
            arm = _armature_for_tpl(st.tpl_path)
            if arm is not None and hasattr(arm, "ddrwii_tex_slots"):
                while len(arm.ddrwii_tex_slots) < index:
                    arm.ddrwii_tex_slots.add().tex_name = f"slot{len(arm.ddrwii_tex_slots)}"
                arm.ddrwii_tex_slots.add().tex_name = name
            _refresh_list(context, st.tpl_path)
            st.active = index
        except Exception as exc:
            import traceback
            traceback.print_exc()
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Added image {index} as '{name}'. Use it in a material "
                              "(Image Texture node) and export the model so the slot is written")
        return {"FINISHED"}


class DDRWII_OT_TplRemoveLast(Operator):
    """Remove the last TPL image (slot indices of the others stay the same)"""
    bl_idname = "ddrwii.tpl_remove_last"
    bl_label = "Remove Last Image"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        st = _settings(context)
        tpl = zmb_tpl.parse(st.tpl_path) if st.tpl_path else None
        if tpl is None or len(tpl.images) <= 1:
            return {"CANCELLED"}
        entries = zmb_tpl.entries_from(tpl)[:-1]
        _backup_once(st.tpl_path)
        with open(st.tpl_path, "wb") as fh:
            fh.write(zmb_tpl.build_tpl(entries))
        _refresh_list(context, st.tpl_path)
        self.report({"INFO"}, "Removed the last image. Remove its texture slot too "
                              "if the model referenced it")
        return {"FINISHED"}


class DDRWII_OT_TplSetSampler(Operator):
    """Change wrap mode / filtering of the selected TPL image"""
    bl_idname = "ddrwii.tpl_set_sampler"
    bl_label = "Set Wrap / Filter"
    bl_options = {"REGISTER", "UNDO"}

    wrap_s: EnumProperty(name="Wrap U", items=WRAP_ITEMS, default="1")
    wrap_t: EnumProperty(name="Wrap V", items=WRAP_ITEMS, default="1")
    linear: BoolProperty(name="Linear Filtering", default=True)

    def invoke(self, context, event):
        st = _settings(context)
        if not st.items:
            return {"CANCELLED"}
        tpl = zmb_tpl.parse(st.tpl_path)
        image = tpl.images[st.items[st.active].index]
        self.wrap_s, self.wrap_t = str(min(image.wrap_s, 2)), str(min(image.wrap_t, 2))
        self.linear = image.mag_filter != 0
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        st = _settings(context)
        index = st.items[st.active].index
        tpl = zmb_tpl.parse(st.tpl_path)
        entries = zmb_tpl.entries_from(tpl)
        e = entries[index]
        e.wrap_s, e.wrap_t = int(self.wrap_s), int(self.wrap_t)
        e.mag_filter = 1 if self.linear else 0
        if e.max_lod == 0:
            e.min_filter = e.mag_filter
        rgba = zmb_tpl.decode_rgba(tpl, tpl.images[index])
        _write_tpl_and_update(context, st.tpl_path, entries, index, rgba)
        return {"FINISHED"}


class DDRWII_OT_TplExportPng(Operator):
    """Save the selected TPL image as a PNG"""
    bl_idname = "ddrwii.tpl_export_png"
    bl_label = "Export PNG"

    filepath: StringProperty(subtype="FILE_PATH")
    filter_glob: StringProperty(default="*.png", options={"HIDDEN"})

    def invoke(self, context, event):
        st = _settings(context)
        if not st.items:
            return {"CANCELLED"}
        item = st.items[st.active]
        self.filepath = os.path.join(os.path.dirname(bpy.data.filepath) or os.path.expanduser("~"),
                                     bpy.path.clean_name(item.label) + ".png")
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        st = _settings(context)
        index = st.items[st.active].index
        tpl = zmb_tpl.parse(st.tpl_path)
        rgba = zmb_tpl.decode_rgba(tpl, tpl.images[index])
        if rgba is None:
            self.report({"ERROR"}, "This image format cannot be decoded")
            return {"CANCELLED"}
        image = bpy.data.images.new("ddrwii_png_tmp", rgba.shape[1], rgba.shape[0], alpha=True)
        try:
            image.pixels.foreach_set((rgba[::-1].astype(np.float32) / 255.0).ravel())
            image.filepath_raw = self.filepath
            image.file_format = "PNG"
            image.save()
        finally:
            bpy.data.images.remove(image)
        self.report({"INFO"}, f"Saved {self.filepath}")
        return {"FINISHED"}


def _armature_of(obj):
    if obj is None:
        return None
    if obj.type == "ARMATURE":
        return obj
    if obj.parent is not None and obj.parent.type == "ARMATURE":
        return obj.parent
    return None


class DDRWII_OT_SaveIntoBin(Operator):
    """Write edited TPLs, stage cameras/settings and (optionally) the re-exported
    active model back into the .bin they came from. The original is kept as .bin.bak"""
    bl_idname = "ddrwii.save_into_bin"
    bl_label = "Save into .bin"
    bl_options = {"REGISTER"}

    include_model: BoolProperty(
        name="Active Model", default=True,
        description="Store the active model in the .bin member it came from")
    model_mode: EnumProperty(
        name="Model",
        items=(("FULL", "Full Re-export", "Rebuild the model with the ZMB / stage exporter "
                                          "(geometry, UVs, weights and materials)"),
               ("MATERIALS", "Materials Only", "Keep the original geometry and write only "
                                               "material settings, textures, frame timing "
                                               "and UV animation")),
        default="FULL")
    include_textures: BoolProperty(
        name="Edited TPLs", default=True,
        description="Store every TPL from the import workspace that differs from the .bin")
    include_stage: BoolProperty(
        name="Stage Cameras / Settings", default=True,
        description="Store edited stage camera clips (CAM) and stage settings (_Prm)")

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        from . import zmb_writer, zmb_stage_writer
        changes = {}   # bin path -> {member: bytes}
        notes = []
        arm = _armature_of(context.active_object)
        if self.include_model and arm is not None:
            src = arm.get("zmb_source_path", "")
            mapping = zmb_wii.member_for_file(src) if src else None
            if mapping is None:
                notes.append("active model was not imported from a .bin")
            else:
                bin_path, member = mapping
                mesh = next((c for c in arm.children if c.type == "MESH"), None)
                fd, tmp = tempfile.mkstemp(suffix=".zmb")
                os.close(fd)
                try:
                    if self.model_mode == "MATERIALS":
                        from . import ui_material_passes as ump
                        with open(src, "rb") as fh:
                            data = ump.apply_material_settings(
                                fh.read(), ump.model_objects(arm), src)
                        changes.setdefault(bin_path, {})[member] = data
                    else:
                        if arm.get("zmb_is_stage"):
                            zmb_stage_writer.save(context, tmp, arm, explicit_src=src)
                        else:
                            zmb_writer.save(context, tmp, mesh or arm, explicit_src=src)
                        with open(tmp, "rb") as fh:
                            changes.setdefault(bin_path, {})[member] = fh.read()
                except Exception as exc:
                    import traceback
                    traceback.print_exc()
                    hint = ("" if self.model_mode == "MATERIALS" else
                            " (if you only changed materials, use Model: Materials Only)")
                    self.report({"ERROR"}, f"Model export failed: {exc}{hint}")
                    return {"CANCELLED"}
                finally:
                    os.remove(tmp)
        if self.include_textures:
            seen = set()
            for image in bpy.data.images:
                p = image.get("zmb_tpl_path")
                if not p or p in seen or not os.path.isfile(p):
                    continue
                seen.add(p)
                mapping = zmb_wii.member_for_file(p)
                if mapping is None:
                    continue
                bin_path, member = mapping
                with open(p, "rb") as fh:
                    data = fh.read()
                try:
                    current = zmb_wii.find(zmb_wii.parse_file(bin_path), member)
                except Exception:
                    current = None
                if current is not None and current.data != data:
                    changes.setdefault(bin_path, {})[member] = data
        if self.include_stage:
            from . import ui_stage_params
            try:
                for bin_path, members in ui_stage_params.stage_changes(context).items():
                    changes.setdefault(bin_path, {}).update(members)
            except Exception as exc:
                import traceback
                traceback.print_exc()
                self.report({"ERROR"}, f"Stage settings could not be built: {exc}")
                return {"CANCELLED"}
        if not changes:
            self.report({"WARNING"}, "Nothing to save" + (f" ({'; '.join(notes)})" if notes else ""))
            return {"CANCELLED"}
        for bin_path, members in changes.items():
            zmb_wii.write_members(bin_path, members, backup=True)
            self.report({"INFO"}, f"{os.path.basename(bin_path)}: wrote "
                                  + ", ".join(sorted(members)))
        return {"FINISHED"}


# ─────────────────────────────────────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────────────────────────────────────

class DDRWII_UL_TplImages(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.label(text=f"{item.index}: {item.label}", icon="IMAGE_DATA")
        sub = row.row()
        sub.alignment = "RIGHT"
        fmt = zmb_tpl.FORMAT_NAMES.get(item.fmt, str(item.fmt))
        mips = f" +{item.mips}mip" if item.mips else ""
        sub.label(text=f"{fmt} {item.width}x{item.height}{mips}")


class DDRWII_PT_BinPanel(Panel):
    bl_label = "Game .bin Files"
    bl_idname = "DDRWII_PT_bin"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "DDR Wii"

    def draw(self, context):
        col = self.layout.column(align=True)
        col.operator(DDRWII_OT_ImportBin.bl_idname, text="Import Stage / Character .bin",
                     icon="IMPORT")
        col.operator(DDRWII_OT_SaveIntoBin.bl_idname, text="Save into .bin", icon="FILE_TICK")


class DDRWII_PT_TplPanel(Panel):
    bl_label = "TPL Textures"
    bl_idname = "DDRWII_PT_tpl"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "DDR Wii"

    def draw(self, context):
        st = _settings(context)
        layout = self.layout
        row = layout.row(align=True)
        row.operator(DDRWII_OT_TplFromSelection.bl_idname, icon="RESTRICT_SELECT_OFF")
        row.operator(DDRWII_OT_TplOpen.bl_idname, text="", icon="FILE_FOLDER")
        if not st.tpl_path:
            layout.label(text="No TPL loaded", icon="INFO")
            return
        mapping = zmb_wii.member_for_file(st.tpl_path)
        box = layout.box()
        if mapping:
            box.label(text=os.path.basename(mapping[0]), icon="PACKAGE")
            box.label(text=mapping[1])
        else:
            box.label(text=os.path.basename(st.tpl_path), icon="FILE_IMAGE")
        layout.template_list("DDRWII_UL_TplImages", "", st, "items", st, "active", rows=5)
        if st.items:
            item = st.items[st.active]
            layout.label(text=f"Wrap {item.wrap}")
        col = layout.column(align=True)
        col.prop(st, "encode_format")
        col.prop(st, "mipmaps")
        col.prop_search(st, "source_image", bpy.data, "images", text="From Image")
        row = layout.row(align=True)
        row.operator(DDRWII_OT_TplReplace.bl_idname, text="Replace", icon="FILE_REFRESH")
        row.operator(DDRWII_OT_TplAdd.bl_idname, text="Add", icon="ADD")
        row.operator(DDRWII_OT_TplRemoveLast.bl_idname, text="", icon="REMOVE")
        row = layout.row(align=True)
        row.operator(DDRWII_OT_TplSetSampler.bl_idname, text="Wrap / Filter", icon="MOD_ARRAY")
        row.operator(DDRWII_OT_TplExportPng.bl_idname, text="PNG", icon="EXPORT")
        if mapping:
            layout.operator(DDRWII_OT_SaveIntoBin.bl_idname, text="Save into .bin",
                            icon="FILE_TICK")


classes = (
    DDRWII_TplItem,
    DDRWII_TplSettings,
    DDRWII_OT_ImportBin,
    DDRWII_OT_TplFromSelection,
    DDRWII_OT_TplOpen,
    DDRWII_OT_TplReplace,
    DDRWII_OT_TplAdd,
    DDRWII_OT_TplRemoveLast,
    DDRWII_OT_TplSetSampler,
    DDRWII_OT_TplExportPng,
    DDRWII_OT_SaveIntoBin,
    DDRWII_UL_TplImages,
    DDRWII_PT_BinPanel,
    DDRWII_PT_TplPanel,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.ddrwii_tpl = bpy.props.PointerProperty(type=DDRWII_TplSettings)


def unregister():
    del bpy.types.Scene.ddrwii_tpl
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
