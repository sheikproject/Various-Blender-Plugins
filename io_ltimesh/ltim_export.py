"""Blender side of the from-scratch PC model exporter (see ltim_writer.py).

Any Blender model can be exported: imported game models, edited ones, or a
model ported from another game.  Mesh-group, material and texture names come
from Blender.  Every texture a material references is written to the
.texpack next to the .ltimesh:

  * DDS files and textures already in a nearby .texpack are copied as-is;
  * any other image Blender can read (PNG, TGA, JPG, packed or generated
    images) is compressed to DXT1 (opaque) or DXT5 (alpha) here;
  * the game rules found in Shrek.exe are applied on top (cut-out vs.
    reflection, specular maps, reflection strength, DXT size limits).
"""

from __future__ import annotations

import math
import os
import re
import struct
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import bpy
from mathutils import Matrix, Vector

from . import ltim_writer as lw
from . import working_export as we

_ROT_X90 = Matrix.Rotation(math.radians(90.0), 4, "X")


# ---------------------------------------------------------------------------
# naming
# ---------------------------------------------------------------------------

def _clean_name(value: str, fallback: str) -> str:
    text = str(value or "").strip()
    text = re.sub(r"\.\d{3}$", "", text)                 # Blender duplicate suffix
    text = we._ascii_tex_name(text) if text else ""
    text = re.sub(r"[^A-Za-z0-9_\-\.]", "_", text)
    return (text or fallback)[: lw.MAX_NAME]


def _mesh_group(obj, default: str) -> str:
    for key in ("ltimesh_mesh_group", "ltimesh_export_mesh", "ltimesh_mesh", "ltimesh_source_mesh"):
        value = str(obj.get(key, "") or "").strip()
        if value:
            return _clean_name(value, default)
    return default


def _material_info(material) -> Tuple[str, List[str], str]:
    if material is None:
        return "material", [""] * 8, ""
    name = _clean_name(material.get("ltimesh_material_name", "") or material.name, "material")
    textures = []
    for k in range(8):
        value = material.get(f"ltimesh_tex_{k}")
        textures.append(_clean_name(value, "") if value else "")
    if not any(textures):
        for k, (tex, _path) in enumerate(we._material_image_sources(material)[:8]):
            textures[k] = _clean_name(tex, "")
    shader = str(material.get("ltimesh_shader", "") or "").strip()
    return name, textures, shader


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------

def match_corner(cmap, key, normal, tolerance: float = 2.0e-3):
    """Index of an emitted corner with the same vertex/uv(/colour) and a normal
    within `tolerance`, else None.  A tolerance (not rounding) keeps re-imported
    meshes stable: Blender stores custom normals slightly lossy."""
    for n0, ci in cmap.get(key, ()):
        if (n0 - normal).length <= tolerance:
            return ci
    return None


def _game_matrix(obj) -> Matrix:
    """Mesh coordinates -> game space (Y-up).

    Parts parented to the game rig keep game-space mesh data (the rig owns the
    Y-up -> Z-up rotation), as the importer builds them.  Loose objects are in
    Blender world space and get that rotation undone.
    """
    if obj.parent is not None and obj.parent.type == "ARMATURE":
        return obj.matrix_parent_inverse @ obj.matrix_basis
    return _ROT_X90.inverted() @ obj.matrix_world


def _evaluated_mesh(obj):
    disabled = []
    for mod in obj.modifiers:
        if mod.type == "ARMATURE" and mod.show_viewport:
            mod.show_viewport = False
            disabled.append(mod)
    try:
        depsgraph = bpy.context.evaluated_depsgraph_get()
        mesh = bpy.data.meshes.new_from_object(obj.evaluated_get(depsgraph),
                                               preserve_all_data_layers=True, depsgraph=depsgraph)
    finally:
        for mod in disabled:
            mod.show_viewport = True
    return mesh


def _bone_names_fallback(template_path: str) -> Dict[str, int]:
    try:
        return we._song_bone_name_map(template_path)
    except Exception:
        return {}


def collect_parts(objects, default_mesh: str, template_path: str, warnings: List[str]) -> List[lw.MeshPart]:
    fallback = _bone_names_fallback(template_path)
    parts: Dict[Tuple[str, str], lw.MeshPart] = {}
    order: List[Tuple[str, str]] = []
    material_keys: Dict[str, Tuple] = {}
    renamed: Dict[Tuple, str] = {}
    for obj in objects:
        if obj.type != "MESH":
            continue
        group = _mesh_group(obj, default_mesh)
        group_bones = we._group_bone_map(obj, fallback) if obj.vertex_groups else {}
        if obj.vertex_groups and not group_bones:
            warnings.append(f"{obj.name}: no vertex group matches a game bone; exported rigid on bone 0")
        mesh = _evaluated_mesh(obj)
        try:
            matrix = _game_matrix(obj)
            nmat = matrix.to_3x3().inverted().transposed()
            mesh.calc_loop_triangles()
            try:
                loop_normals = [Vector(c.vector) for c in mesh.corner_normals]
            except AttributeError:
                mesh.calc_normals_split()
                loop_normals = [Vector(loop.normal) for loop in mesh.loops]
            uv_layer = mesh.uv_layers.active
            if uv_layer is None:
                warnings.append(f"{obj.name}: has no UV map; textures will not line up")
            skins = []
            unweighted = 0
            for v in mesh.vertices:
                infl = tuple((group_bones[g.group], g.weight) for g in v.groups
                             if g.group in group_bones and g.weight > 0.0)
                if not infl:
                    unweighted += 1
                    infl = ((0, 1.0),)
                skins.append(infl)
            if unweighted and group_bones:
                warnings.append(f"{obj.name}: {unweighted} vertices have no bone weights (bound to bone 0)")
            positions = [tuple(matrix @ v.co) for v in mesh.vertices]
            corner_index: Dict[Tuple[str, str], Dict[tuple, int]] = {}
            for tri in mesh.loop_triangles:
                slot = obj.material_slots[tri.material_index] if tri.material_index < len(obj.material_slots) else None
                mname, textures, shader = _material_info(slot.material if slot else None)
                mkey = (tuple(textures), shader)
                if material_keys.setdefault(mname, mkey) != mkey:
                    # Retail names are truncated, so two different game materials can
                    # share one; the name only has to be unique inside this file.
                    base, n = mname, 2
                    while True:
                        cand = f"{base[:lw.MAX_NAME - 1 - len(str(n))]}_{n}"
                        if material_keys.setdefault(cand, mkey) == mkey:
                            break
                        n += 1
                    if (base, mkey) not in renamed:
                        renamed[(base, mkey)] = cand
                        warnings.append(f"material '{base}' is used by two different materials; "
                                        f"the second is exported as '{cand}'")
                    mname = cand
                key = (group, mname)
                part = parts.get(key)
                if part is None:
                    part = lw.MeshPart(group, mname, textures, label=f"{group}/{mname}", shader=shader)
                    parts[key] = part
                    order.append(key)
                    corner_index[key] = {}
                cmap = corner_index.setdefault(key, {})
                ids = []
                for li in tri.loops:
                    vi = mesh.loops[li].vertex_index
                    n = nmat @ loop_normals[li]
                    if n.length_squared > 1e-12:
                        n.normalize()
                    uv = tuple(uv_layer.data[li].uv) if uv_layer else (0.0, 0.0)
                    ck = (obj.name, vi, round(uv[0], 6), round(uv[1], 6))
                    ci = match_corner(cmap, ck, n)
                    if ci is None:
                        ci = len(part.corners)
                        cmap.setdefault(ck, []).append((n.copy(), ci))
                        part.corners.append((positions[vi], tuple(n), uv, skins[vi]))
                    ids.append(ci)
                part.triangles.append(tuple(ids))
        finally:
            bpy.data.meshes.remove(mesh)
    out = [parts[k] for k in order]
    for p in out:
        if len(p.corners) > 0xFFFF:
            raise ValueError(f"{p.label}: {len(p.corners)} vertices; a part can have at most 65535, split the mesh")
    return out


# ---------------------------------------------------------------------------
# textures
# ---------------------------------------------------------------------------

def _blender_images(objects) -> Dict[str, "bpy.types.Image"]:
    images = {}
    for obj in objects:
        for slot in getattr(obj, "material_slots", []):
            mat = slot.material
            if not mat or not mat.use_nodes:
                continue
            for node in mat.node_tree.nodes:
                img = getattr(node, "image", None)
                if node.type != "TEX_IMAGE" or img is None:
                    continue
                for label in (str(node.label or "").strip(), we._tex_name_from_image(img),
                              str(node.get("superslam_gc_texture_name", "") or "")):
                    name = _clean_name(label, "")
                    if name and name not in images:
                        images[name] = img
    return images


def _dds_from_image(img, max_size: int) -> bytes:
    import numpy as np
    w, h = img.size
    if not w or not h:
        raise ValueError("image has no pixels (missing file?)")
    px = np.array(img.pixels[:], dtype=np.float64).reshape(h, w, 4)[::-1] * 255.0

    def pow2(n):
        """Nearest power of two (the game needs power-of-two DXT sizes)."""
        p = 2 ** int(round(math.log2(max(n, 4))))
        return max(4, min(p, max_size))
    W, H = pow2(w), pow2(h)
    if (W, H) != (w, h):
        fy, fx = max(1, h // H), max(1, w // W)
        if fy > 1 or fx > 1:
            hh, ww = (h // fy) * fy, (w // fx) * fx
            px = px[:hh, :ww].reshape(hh // fy, fy, ww // fx, fx, 4).mean(axis=(1, 3))
        sh, sw = px.shape[:2]
        ys = np.minimum(((np.arange(H) + 0.5) * sh / H).astype(np.int64), sh - 1)
        xs = np.minimum(((np.arange(W) + 0.5) * sw / W).astype(np.int64), sw - 1)
        px = px[ys][:, xs]
    alpha = bool((px[..., 3] < 250).any())
    fourcc = b"DXT5" if alpha else b"DXT1"
    # full mip chain like retail textures: without it small tiled textures
    # (pond, paving) shimmer into noise at a distance
    levels = []
    level = np.clip(px, 0, 255)
    while True:
        lh, lw_ = level.shape[:2]
        block = level
        if lh < 4 or lw_ < 4:                     # 2x2 / 1x1 levels still take one 4x4 block
            ys = np.arange(max(4, lh)) % lh
            xs = np.arange(max(4, lw_)) % lw_
            block = level[ys][:, xs]
        levels.append(we._dxt_encode(np, block, fourcc))
        if lh == 1 and lw_ == 1:
            break
        nh, nw = max(1, lh // 2), max(1, lw_ // 2)
        level = level[:nh * (lh // nh), :nw * (lw_ // nw)].reshape(nh, lh // nh, nw, lw_ // nw, 4).mean(axis=(1, 3))
    hdr = bytearray(128)
    hdr[0:4] = b"DDS "
    struct.pack_into("<IIIIIII", hdr, 4, 124, 0xA1007, H, W, len(levels[0]), 0, len(levels))
    struct.pack_into("<II", hdr, 76, 32, 4)
    hdr[84:88] = fourcc
    struct.pack_into("<I", hdr, 108, 0x401008)            # TEXTURE | COMPLEX | MIPMAP
    return bytes(hdr) + b"".join(levels)


# ---------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------

def export_model(template_path: str, destination: str, objects, default_mesh: str = "",
                 max_texture_size: int = 2048) -> Tuple[List[str], List[str]]:
    """Write <destination>.ltimesh and its .texpack.  Returns (report, warnings)."""
    del we._EXPORT_WARNINGS[:]
    warnings: List[str] = []
    template_raw = Path(template_path).read_bytes()
    template = lw.read_template(template_raw)
    default_mesh = _clean_name(default_mesh or template.mesh_name, "mesh")
    parts = collect_parts(objects, default_mesh, template_path, warnings)
    if not parts:
        raise ValueError("No mesh geometry selected")
    data, report = lw.build_ltim(template_raw, parts)
    data = bytearray(data)

    # material descriptors of the new file
    count, toc = lw._u32(data, 8), lw._u32(data, 12)
    descs = [lw._u32(data, toc + i * 12 + 4) for i in range(count) if data[toc + i * 12 + 3] == 1]
    cache, blank = we._texture_record_cache(data)
    needed = we._referenced_texture_names(data, descs)

    dst = os.path.abspath(destination)
    dst_texpack = os.path.splitext(dst)[0] + ".texpack"
    search = we._texpack_candidates([dst_texpack, os.path.splitext(os.path.abspath(template_path))[0] + ".texpack",
                                     os.path.join(os.path.dirname(os.path.abspath(template_path)), "object.texpack")],
                                    dst_texpack)
    image_sources = {}
    for obj in objects:
        for slot in getattr(obj, "material_slots", []):
            if slot.material:
                for name, path in we._material_image_sources(slot.material):
                    if name and path and os.path.splitext(path)[1].lower() == ".dds":
                        image_sources.setdefault(_clean_name(name, ""), path)
    pool, unpackable, old_entries = we._gather_texture_pool(dst_texpack, image_sources, search, needed)
    images = _blender_images(objects)
    encoded = 0
    for name in needed:
        img = images.get(name)
        if img is None:
            continue
        path = ""
        try:
            path = bpy.path.abspath(img.filepath) if img.filepath else ""
        except Exception:
            pass
        user_file = bool(path) and os.path.isfile(path) and not path.lower().endswith(".dds")
        if name in pool and not user_file and not img.packed_file:
            continue                      # game texture already available unchanged
        try:
            pool[name] = _dds_from_image(img, max_texture_size)
            unpackable.pop(name, None)
            encoded += 1
        except Exception as exc:
            warnings.append(f"texture '{name}': {exc}")
    if encoded:
        report.append(f"{encoded} Blender image(s) compressed to DXT")

    strengths = {}
    for obj in objects:
        for slot in getattr(obj, "material_slots", []):
            if slot.material:
                mname = _material_info(slot.material)[0]
                strengths[mname] = we._material_reflectivity(slot.material)
    desc_strength = {}
    for md in descs:
        mname = data[lw._u32(data, md) + 4:lw._u32(data, md) + 0x20].split(bytes(1))[0].decode("ascii", "replace")
        desc_strength[md] = strengths.get(mname, 0.18)
    we._apply_specular_maps(data, descs, pool, cache, desc_strength)
    we._apply_game_alpha_rules(data, descs, pool, cache, blank)
    refl = {}
    for md in descs:
        names = tuple(we._name(data, lw._u32(data, md + 0x18 + k * 8)) if lw._u32(data, md + 0x18 + k * 8) else ""
                      for k in range(8))
        refl[md] = (desc_strength[md], names, ())
    we._tone_reflections(data, refl, pool, cache)
    needed = we._referenced_texture_names(data, descs)
    lw.validate_ltim(bytes(data))

    if os.path.isfile(dst):
        backup = dst + ".bak"
        if not os.path.isfile(backup):
            with open(dst, "rb") as src_f, open(backup, "wb") as bak_f:
                bak_f.write(src_f.read())
            report.append(f"backup: {os.path.basename(backup)}")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "wb") as f:
        f.write(data)
    packed, missing = we._write_export_texpack(dst_texpack, needed, pool, unpackable, old_entries)
    report.append(f"{os.path.basename(dst_texpack)}: {len(packed)} texture(s)")
    warnings.extend(we._EXPORT_WARNINGS)
    return report, warnings
