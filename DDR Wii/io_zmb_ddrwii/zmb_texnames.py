"""
zmb_texnames.py — the texture name a Blender image is exported under
===================================================================

ZMB texture tables store one 32-byte name per slot (31 characters + NUL).
The name written for an image is its Blender name (extensions and a ".001"
style suffix removed, ".tga" added).  The image's file path is never used, so renaming an image (or a texture
slot) always reaches the exported model, including ported/Blender-native
meshes.  Names are written with a .tga extension like the games use.
"""

from __future__ import annotations

import json
import os

MAX_LEN = 31


def strip_ext(name: str) -> str:
    while os.path.splitext(name)[1]:
        name = os.path.splitext(name)[0]
    return name


def as_tga(name: str) -> str:
    return strip_ext(name) + ".tga" if name else ""


def image_texture_name(image) -> str:
    if image is None:
        return ""
    # Blender may add ".001" to a duplicate name; strip_ext() removes it.
    return as_tga(image.name)


def same(a: str, b: str) -> bool:
    return bool(a) and bool(b) and strip_ext(a).lower() == strip_ext(b).lower()


def rename_everywhere(arm, slot_index: int, old: str, new: str) -> int:
    """Propagate a texture-slot rename to the images and material nodes that
    show that slot (images decoded from the TPL slot, or named like it)."""
    import bpy
    if not new or same(old, new) and old == new:
        return 0
    meshes = [o for o in bpy.data.objects if o.type == "MESH"
              and (o.parent == arm or any(m.type == "ARMATURE" and m.object == arm
                                          for m in o.modifiers))]
    mats = {s.material for o in meshes for s in o.material_slots if s.material}
    tpl_paths = set()
    for mat in mats:
        if mat.use_nodes:
            for node in mat.node_tree.nodes:
                img = getattr(node, "image", None)
                if img is not None and img.get("zmb_tpl_path"):
                    tpl_paths.add(img["zmb_tpl_path"])
    changed = 0
    for image in bpy.data.images:
        by_slot = (image.get("zmb_tpl_path") in tpl_paths
                   and int(image.get("zmb_tpl_index", -1)) == slot_index)
        by_name = old and same(image.name, old)
        if by_slot or by_name:
            image.name = as_tga(new)
            changed += 1
    for mat in mats:
        if old and same(mat.get("zmb_texture", ""), old):
            mat["zmb_texture"] = as_tga(new)
        if not mat.use_nodes:
            continue
        for node in mat.node_tree.nodes:
            if node.type != "TEX_IMAGE":
                continue
            if old and same(node.get("zmb_texture_name", ""), old):
                node["zmb_texture_name"] = as_tga(new)
            if old and node.label and same(node.label, old):
                node.label = as_tga(new)
            try:
                seq = json.loads(node.get("zmb_texture_anim_names", "[]"))
            except Exception:
                seq = []
            if seq and old and any(same(n, old) for n in seq):
                seq = [as_tga(new) if same(n, old) else n for n in seq]
                node["zmb_texture_anim_names"] = json.dumps(seq, separators=(",", ":"))
                if node.label.startswith("ZMB animated:"):
                    node.label = node.label.replace(strip_ext(old), strip_ext(new), 1)
    try:
        names = json.loads(arm.get("zmb_texture_names_json", "[]"))
        if 0 <= slot_index < len(names):
            names[slot_index] = as_tga(new)
            arm["zmb_texture_names_json"] = json.dumps(names, separators=(",", ":"))
    except Exception:
        pass
    return changed


def slot_names_for(objects):
    """Texture-table names from the armature of the exported objects."""
    for obj in objects:
        arm = obj if obj.type == "ARMATURE" else obj.parent
        if arm is not None and arm.type == "ARMATURE" and len(getattr(arm, "ddrwii_tex_slots", [])):
            return [s.tex_name for s in arm.ddrwii_tex_slots]
    return None
