"""PlayStation 2 PS2M/TIM2 import support for Shrek SuperSlam.

The PC LTIMESH implementation remains in the original add-on module.  This
module handles the PS2-specific little-endian PS2M model, VIF-expanded batch
streams and TIM2 textures without routing them through the PC readers.
"""

from __future__ import annotations

import math
import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import bpy
from bpy.props import BoolProperty, StringProperty
from bpy_extras.io_utils import ImportHelper
from mathutils import Matrix, Vector


_ROT = math.radians(90.0)
_GAME_TO_BLENDER_BONE_BASIS = Matrix((
    (0.0, 1.0, 0.0, 0.0),
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, -1.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
))


def _u16(data: bytes, off: int) -> int:
    return struct.unpack_from("<H", data, off)[0]


def _s16(data: bytes, off: int) -> int:
    return struct.unpack_from("<h", data, off)[0]


def _u32(data: bytes, off: int) -> int:
    return struct.unpack_from("<I", data, off)[0]


def _f32(data: bytes, off: int) -> float:
    return struct.unpack_from("<f", data, off)[0]


def _record_name(data: bytes, ptr: int) -> str:
    if ptr <= 0 or ptr + 4 >= len(data):
        return ""
    end = data.find(b"\0", ptr + 4, min(len(data), ptr + 0x90))
    if end < 0:
        end = min(len(data), ptr + 0x90)
    return data[ptr + 4:end].decode("ascii", "replace")


def _clean_upload_suffix(stem: str) -> str:
    return re.sub(r"\(\d+\)$", "", stem).strip()


def _find_texpack(source_path: str) -> str:
    source = Path(source_path)
    folder = source.parent
    stems = [source.stem, _clean_upload_suffix(source.stem)]
    if "object" not in {s.casefold() for s in stems if s}:
        stems.append("object")
    for stem in stems:
        if not stem:
            continue
        direct = folder / f"{stem}.texpack"
        if direct.is_file():
            return str(direct)
        rx = re.compile(r"^" + re.escape(stem) + r"(?:\(\d+\))?\.texpack$", re.I)
        matches = sorted((p for p in folder.iterdir() if p.is_file() and rx.match(p.name)),
                         key=lambda p: p.name.casefold())
        if matches:
            return str(matches[0])
    return ""


def _find_companion(source_path: str, logical_stem: str, extension: str) -> str:
    folder = Path(source_path).parent
    direct = folder / f"{logical_stem}{extension}"
    if direct.is_file():
        return str(direct)
    rx = re.compile(r"^" + re.escape(logical_stem) + r"(?:\(\d+\))?" + re.escape(extension) + r"$", re.I)
    matches = sorted((p for p in folder.iterdir() if p.is_file() and rx.match(p.name)),
                     key=lambda p: p.name.casefold())
    return str(matches[0]) if matches else ""


def _find_ps2_executable(source_path: str) -> str:
    folder = Path(source_path).parent
    patterns = (r"^SLES[_-].+", r"^SLUS[_-].+", r"^SCES[_-].+", r"^SCUS[_-].+", r"^SLA[JP][_-].+")
    for pattern in patterns:
        matches = sorted((p for p in folder.iterdir() if p.is_file() and re.match(pattern, p.name, re.I)),
                         key=lambda p: p.name.casefold())
        if matches:
            return str(matches[0])
    return ""


def _verify_ps2_executable(path: str) -> bool:
    if not path or not os.path.isfile(path):
        return False
    try:
        data = Path(path).read_bytes()
    except OSError:
        return False
    return data[:4] == b"\x7fELF" and b".ps2mesh" in data and b"TIM2" in data


@dataclass
class _Texture:
    name: str
    width: int
    height: int
    pixels: List[float]
    has_alpha: bool


@dataclass
class _MaterialDef:
    name: str
    shader: str
    textures: List[str]


@dataclass
class _Batch:
    positions: List[Tuple[float, float, float]]
    normals: List[Tuple[float, float, float]]
    uvs: List[Tuple[float, float]]
    weights: List[Tuple[Tuple[int, float], ...]]
    faces: List[Tuple[int, int, int]]


@dataclass
class _Section:
    mesh_name: str
    section_index: int
    material_name: str
    shader_name: str
    batches: List[_Batch]
    source_offset: int


@dataclass
class _MeshGroup:
    name: str
    bind_matrices: List[Tuple[float, ...]]
    sections: List[_Section]


# ---------------------------------------------------------------------------
# TIM2 / TexPack
# ---------------------------------------------------------------------------

def _parse_tim2_header(blob: bytes) -> Tuple[int, Dict[str, int]]:
    if len(blob) < 0x40 or blob[:4] != b"TIM2":
        raise ValueError("Not a TIM2 texture")
    base = 0x80 if blob[5] == 1 else 0x10
    if base + 0x30 > len(blob):
        raise ValueError("Truncated TIM2 picture header")
    values = struct.unpack_from("<IIIHHBBBBHHQQII", blob, base)
    keys = (
        "total_size", "clut_size", "image_size", "header_size", "clut_colors",
        "picture_format", "mipmap_count", "clut_type", "image_type", "width", "height",
        "gs_tex0", "gs_tex1", "gs_regs", "gs_texclut",
    )
    return base, dict(zip(keys, values))


def _decode_palette(blob: bytes, base: int, header: Dict[str, int]) -> List[Tuple[int, int, int, int]]:
    clut_off = base + header["header_size"] + header["image_size"]
    raw = blob[clut_off:clut_off + header["clut_size"]]
    count = int(header["clut_colors"])
    kind = int(header["clut_type"]) & 0x3F
    colors: List[Tuple[int, int, int, int]] = []
    if kind == 2:  # RGB24, tightly packed
        for i in range(count):
            j = i * 3
            if j + 3 > len(raw):
                break
            r, g, b = raw[j:j + 3]
            colors.append((r, g, b, 255))
    elif kind == 3:  # RGBA32, PS2 alpha range 0..128
        for i in range(count):
            j = i * 4
            if j + 4 > len(raw):
                break
            r, g, b, a = raw[j:j + 4]
            colors.append((r, g, b, min(255, a * 2)))
    elif kind == 1:  # RGB5A1
        for i in range(min(count, len(raw) // 2)):
            value = _u16(raw, i * 2)
            colors.append((
                (value & 0x1F) * 255 // 31,
                ((value >> 5) & 0x1F) * 255 // 31,
                ((value >> 10) & 0x1F) * 255 // 31,
                255 if value & 0x8000 else 0,
            ))
    else:
        raise ValueError(f"Unsupported TIM2 CLUT type {kind}")
    if not colors:
        raise ValueError("TIM2 palette is empty")
    return colors


def _decode_tim2(blob: bytes, name: str) -> _Texture:
    base, header = _parse_tim2_header(blob)
    width = int(header["width"])
    height = int(header["height"])
    if width <= 0 or height <= 0:
        raise ValueError(f"{name}: invalid TIM2 dimensions {width}x{height}")
    image_off = base + int(header["header_size"])
    raw = blob[image_off:image_off + int(header["image_size"])]
    palette = _decode_palette(blob, base, header)
    image_type = int(header["image_type"])
    rgba: List[Tuple[int, int, int, int]] = []
    pixel_count = width * height
    if image_type == 4:  # PSMT4
        required = (pixel_count + 1) // 2
        if len(raw) < required:
            raise ValueError(f"{name}: truncated PSMT4 image")
        for i in range(pixel_count):
            byte = raw[i // 2]
            index = (byte & 0x0F) if (i & 1) == 0 else (byte >> 4)
            rgba.append(palette[index] if index < len(palette) else (255, 0, 255, 255))
    elif image_type == 5:  # PSMT8
        if len(raw) < pixel_count:
            raise ValueError(f"{name}: truncated PSMT8 image")
        for index in raw[:pixel_count]:
            rgba.append(palette[index] if index < len(palette) else (255, 0, 255, 255))
    else:
        raise ValueError(f"{name}: unsupported TIM2 image type {image_type}")

    # Blender stores image rows bottom-up.  Reverse TIM2's top-down rows so the
    # model can use the native top-origin V conversion exactly once.
    floats: List[float] = []
    has_alpha = False
    for y in range(height - 1, -1, -1):
        row = rgba[y * width:(y + 1) * width]
        for r, g, b, a in row:
            floats.extend((r / 255.0, g / 255.0, b / 255.0, a / 255.0))
            has_alpha = has_alpha or a < 250
    return _Texture(name, width, height, floats, has_alpha)


def _read_texpack(path: str) -> Dict[str, _Texture]:
    data = Path(path).read_bytes()
    if len(data) < 0x10 or data[:4] not in (b"KPXT", b"TXPK"):
        raise ValueError("Not a PS2 TXPK TexPack")
    count = _u32(data, 8)
    if count > 100000 or 0x10 + count * 0x30 > len(data):
        raise ValueError("Corrupt PS2 TexPack directory")
    textures: Dict[str, _Texture] = {}
    for i in range(count):
        entry = 0x10 + i * 0x30
        name = data[entry + 4:entry + 0x20].split(b"\0", 1)[0].decode("ascii", "replace")
        offset, size = struct.unpack_from("<II", data, entry + 0x20)
        if not name or offset <= 0 or size <= 0 or offset + size > len(data):
            continue
        texture = _decode_tim2(data[offset:offset + size], name)
        textures[name.casefold()] = texture
    return textures


def _blender_image(texture: _Texture, texpack_path: str) -> bpy.types.Image:
    image_name = f"PS2::{texture.name}"
    image = bpy.data.images.get(image_name)
    if image is None or image.size[0] != texture.width or image.size[1] != texture.height:
        if image is not None:
            bpy.data.images.remove(image)
        image = bpy.data.images.new(image_name, width=texture.width, height=texture.height, alpha=True)
    image.pixels.foreach_set(texture.pixels)
    image.pack()
    image["superslam_ps2_texture_name"] = texture.name
    image["superslam_ps2_texpack"] = os.path.abspath(texpack_path)
    image["superslam_ps2_texture_format"] = "TIM2"
    image.update()
    return image


def _create_material(definition: _MaterialDef, textures: Dict[str, _Texture],
                     texpack_path: str, image_cache: Dict[str, bpy.types.Image]) -> bpy.types.Material:
    material_name = f"PS2::{definition.name}"
    material = bpy.data.materials.get(material_name) or bpy.data.materials.new(material_name)
    material.use_nodes = True
    material["superslam_ps2_material_name"] = definition.name
    material["superslam_ps2_shader"] = definition.shader
    material["superslam_ps2_textures"] = "\n".join(definition.textures)
    material["superslam_ps2_texpack"] = os.path.abspath(texpack_path) if texpack_path else ""
    # Keep the existing material inspector useful while routing rebuilds back to
    # this PS2 decoder rather than the PC TexPack reader.
    material["ltimesh_material_name"] = definition.name
    material["ltimesh_shader"] = definition.shader
    material["ltimesh_texpack_source"] = os.path.abspath(texpack_path) if texpack_path else ""
    for slot in range(8):
        material[f"ltimesh_tex_{slot}"] = definition.textures[slot] if slot < len(definition.textures) else ""

    nodes = material.node_tree.nodes
    links = material.node_tree.links
    nodes.clear()
    output = nodes.new("ShaderNodeOutputMaterial")
    shader = nodes.new("ShaderNodeBsdfPrincipled")
    shader.location = (340, 0)
    output.location = (650, 0)
    links.new(shader.outputs["BSDF"], output.inputs["Surface"])
    shader.inputs["Roughness"].default_value = 0.55

    image_nodes = []
    for slot, texture_name in enumerate(definition.textures[:8]):
        texture = textures.get(texture_name.casefold())
        if texture is None:
            continue
        image = image_cache.get(texture.name.casefold())
        if image is None:
            image = _blender_image(texture, texpack_path)
            image_cache[texture.name.casefold()] = image
        node = nodes.new("ShaderNodeTexImage")
        node.image = image
        node.name = f"PS2_Texture_{slot}"
        node.label = f"slot {slot}: {texture_name}"
        node.location = (-420, 160 - slot * 150)
        node["superslam_ps2_texture_slot"] = slot
        image_nodes.append(node)
    if image_nodes:
        links.new(image_nodes[0].outputs["Color"], shader.inputs["Base Color"])
    else:
        shader.inputs["Base Color"].default_value = (0.42, 0.55, 0.32, 1.0)
    # Character TIM2 alpha is used by the native Shrek shaders as a mask.  Do
    # not turn mostly-zero mask channels into missing torsos in Blender.
    shader.inputs["Alpha"].default_value = 1.0
    try:
        material.blend_method = "OPAQUE"
    except Exception:
        pass
    return material


def rebuild_material_preview(material: bpy.types.Material) -> bool:
    if not material or not material.get("superslam_ps2_material_name", ""):
        return False
    texpack_path = str(material.get("superslam_ps2_texpack", "") or "")
    try:
        textures = _read_texpack(texpack_path) if texpack_path and os.path.isfile(texpack_path) else {}
    except Exception:
        textures = {}
    definition = _MaterialDef(
        str(material.get("ltimesh_material_name", material.get("superslam_ps2_material_name", material.name)) or material.name),
        str(material.get("ltimesh_shader", material.get("superslam_ps2_shader", "")) or ""),
        [str(material.get(f"ltimesh_tex_{slot}", "") or "") for slot in range(8)],
    )
    _create_material(definition, textures, texpack_path, {})
    return True


# ---------------------------------------------------------------------------
# PS2M model parsing
# ---------------------------------------------------------------------------

def _face_normal_info(vertices: Sequence[Tuple[float, float, float]],
                      normals: Sequence[Tuple[float, float, float]],
                      triangle: Tuple[int, int, int]) -> Tuple[float, float]:
    a, b, c = (Vector(vertices[i]) for i in triangle)
    face = (b - a).cross(c - a)
    normal = Vector(normals[triangle[0]]) + Vector(normals[triangle[1]]) + Vector(normals[triangle[2]])
    return face.length_squared, face.dot(normal)


def _parse_ps2mesh(path: str) -> Tuple[List[_MeshGroup], Dict[str, _MaterialDef], int]:
    data = Path(path).read_bytes()
    if len(data) < 0x20 or data[:4] != b"PS2M":
        raise ValueError("Not a PS2M model")
    version, directory_count, directory_offset = struct.unpack_from("<III", data, 4)
    if directory_count > 100000 or directory_offset + directory_count * 12 > len(data):
        raise ValueError("Corrupt PS2M directory")

    entries = []
    for i in range(directory_count):
        type_size, offset, name_ptr = struct.unpack_from("<III", data, directory_offset + i * 12)
        entry_type = (type_size >> 24) & 0xFF
        size = type_size & 0xFFFFFF
        if offset > len(data):
            raise ValueError(f"PS2M directory entry {i} points outside the file")
        entries.append((entry_type, size, offset, name_ptr, _record_name(data, name_ptr)))

    materials: Dict[str, _MaterialDef] = {}
    material_by_ptr: Dict[int, str] = {}
    for entry_type, size, offset, name_ptr, name in entries:
        if entry_type != 1:
            continue
        shader = _record_name(data, _u32(data, offset + 4)) if offset + 8 <= len(data) else ""
        texture_names: List[str] = []
        for relative in range(0x18, size, 0x20):
            if offset + relative + 4 > len(data):
                break
            pointer = _u32(data, offset + relative)
            texture_name = _record_name(data, pointer) if pointer else ""
            if texture_name:
                texture_names.append(texture_name)
        definition = _MaterialDef(name or f"material_{offset:X}", shader, texture_names[:8])
        materials[definition.name.casefold()] = definition
        material_by_ptr[name_ptr] = definition.name

    groups: List[_MeshGroup] = []
    for entry_type, _size, mesh_offset, _name_ptr, mesh_name in entries:
        if entry_type != 2:
            continue
        if mesh_offset + 0x18 > len(data):
            raise ValueError(f"{mesh_name}: truncated mesh descriptor")
        section_count = _u32(data, mesh_offset + 0x08)
        section_table = _u32(data, mesh_offset + 0x0C)
        bone_count = _u32(data, mesh_offset + 0x10)
        bone_pointer = _u32(data, mesh_offset + 0x14)
        if section_count > 10000 or section_table + section_count * 8 > len(data):
            raise ValueError(f"{mesh_name}: corrupt section table")
        if bone_count > 10000 or bone_pointer + bone_count * 64 > len(data):
            raise ValueError(f"{mesh_name}: corrupt bind matrix table")
        matrices = [struct.unpack_from("<16f", data, bone_pointer + i * 64) for i in range(bone_count)]
        sections: List[_Section] = []
        for section_index in range(section_count):
            _unknown, section_pointer = struct.unpack_from("<II", data, section_table + section_index * 8)
            if section_pointer <= 0 or section_pointer + 0x40 > len(data):
                raise ValueError(f"{mesh_name}: invalid section {section_index}")
            local_bone_count = _u32(data, section_pointer + 0x08)
            palette_pointer = _u32(data, section_pointer + 0x0C)
            if local_bone_count > 256 or palette_pointer + local_bone_count > len(data):
                raise ValueError(f"{mesh_name}: corrupt local bone palette")
            palette = list(data[palette_pointer:palette_pointer + local_bone_count])
            material_pointer = _u32(data, section_pointer + 0x34)
            material_name = material_by_ptr.get(material_pointer, _record_name(data, material_pointer))
            render_pointer = _u32(data, section_pointer + 0x3C)
            if render_pointer <= 0 or render_pointer + 0x10 > len(data):
                raise ValueError(f"{mesh_name}/{material_name}: invalid render descriptor")
            shader_pointer, _section_back, batch_count, batch_table = struct.unpack_from("<4I", data, render_pointer)
            shader_name = _record_name(data, shader_pointer)
            if batch_count > 10000 or batch_table + batch_count * 24 > len(data):
                raise ValueError(f"{mesh_name}/{material_name}: corrupt VIF batch table")
            batches: List[_Batch] = []
            for batch_index in range(batch_count):
                count, weight_pointer, bone_index_pointer, uv_pointer, normal_pointer, position_pointer = struct.unpack_from(
                    "<6I", data, batch_table + batch_index * 24
                )
                if count > 1_000_000:
                    raise ValueError(f"{mesh_name}/{material_name}: implausible batch size {count}")
                spans = (
                    (weight_pointer, count * 8), (bone_index_pointer, count * 4),
                    (uv_pointer, count * 4), (normal_pointer, count * 3),
                    (position_pointer, count * 8),
                )
                if any(pointer <= 0 or pointer + size > len(data) for pointer, size in spans):
                    raise ValueError(f"{mesh_name}/{material_name}: batch {batch_index} stream outside file")
                positions: List[Tuple[float, float, float]] = []
                normals: List[Tuple[float, float, float]] = []
                uvs: List[Tuple[float, float]] = []
                weights: List[Tuple[Tuple[int, float], ...]] = []
                flags: List[int] = []
                for vertex_index in range(count):
                    raw_weights = struct.unpack_from("<4H", data, weight_pointer + vertex_index * 8)
                    raw_bones = struct.unpack_from("<4B", data, bone_index_pointer + vertex_index * 4)
                    raw_uv = struct.unpack_from("<2H", data, uv_pointer + vertex_index * 4)
                    raw_normal = struct.unpack_from("<3b", data, normal_pointer + vertex_index * 3)
                    raw_position = struct.unpack_from("<4h", data, position_pointer + vertex_index * 8)
                    positions.append(tuple(value / 4096.0 for value in raw_position[:3]))
                    normal = Vector(tuple(value / 127.0 for value in raw_normal))
                    if normal.length_squared > 1.0e-12:
                        normal.normalize()
                    normals.append(tuple(normal))
                    uvs.append((raw_uv[0] / 4096.0, 1.0 - raw_uv[1] / 4096.0))
                    influence_map: Dict[int, float] = {}
                    for raw_weight, raw_bone in zip(raw_weights, raw_bones):
                        if raw_weight == 0:
                            continue
                        local_index = raw_bone // 4
                        global_index = palette[local_index] if local_index < len(palette) else local_index
                        influence_map[global_index] = influence_map.get(global_index, 0.0) + raw_weight / 4096.0
                    total = sum(influence_map.values())
                    influences = tuple((bone, weight / total) for bone, weight in sorted(influence_map.items()) if total > 0.0)
                    weights.append(influences)
                    flags.append(raw_position[3] & 0xFFFF)
                faces: List[Tuple[int, int, int]] = []
                for vertex_index in range(2, count):
                    flag = flags[vertex_index]
                    if flag & 0x8000:  # ADC strip restart / non-draw vertex
                        continue
                    triangle = ((vertex_index - 2, vertex_index - 1, vertex_index)
                                if not (flag & 2)
                                else (vertex_index - 1, vertex_index - 2, vertex_index))
                    if len(set(triangle)) < 3:
                        continue
                    area_squared, normal_dot = _face_normal_info(positions, normals, triangle)
                    if area_squared <= 1.0e-20:
                        continue
                    if normal_dot < 0.0:
                        triangle = (triangle[0], triangle[2], triangle[1])
                    faces.append(triangle)
                batches.append(_Batch(positions, normals, uvs, weights, faces))
            sections.append(_Section(mesh_name, section_index, material_name, shader_name, batches, section_pointer))
        groups.append(_MeshGroup(mesh_name, matrices, sections))
    return groups, materials, version


# ---------------------------------------------------------------------------
# Skeleton and Blender objects
# ---------------------------------------------------------------------------

def _engine_hash(text: str) -> int:
    value = 0
    for char in text.encode("ascii", "ignore"):
        if 65 <= char <= 90:
            char += 32
        value = ((value << 5) | (value >> 27)) & 0xFFFFFFFF
        value ^= char
    return value


def _parse_song_skeleton(path: str) -> List[Tuple[str, int]]:
    data = Path(path).read_bytes()
    if len(data) < 0x80:
        return []
    data_size = _u32(data, 0x10)
    end = min(len(data), 0x40 + data_size)
    pattern = re.compile(rb"(?:tbone|bone)_[A-Za-z0-9_]+")
    runs: List[List[Tuple[str, int]]] = []
    for match in pattern.finditer(data, 0x40, end):
        record = match.start() - 4
        if record < 0x40 or ((record - 0x40) & 3):
            continue
        run: List[Tuple[str, int]] = []
        cursor = record
        while cursor + 0x30 <= end:
            name = data[cursor + 4:cursor + 0x20].split(b"\0", 1)[0].decode("ascii", "ignore")
            if not re.fullmatch(r"(?:tbone|bone)_[A-Za-z0-9_]+", name or ""):
                break
            if _u32(data, cursor) != _engine_hash(name):
                break
            parent = struct.unpack_from("<i", data, cursor + 0x2C)[0]
            if parent < -1 or parent > 10000:
                break
            run.append((name, parent))
            cursor += 0x30
        if len(run) >= 2:
            runs.append(run)
    return max(runs, key=len) if runs else []


def _render_skeleton_window(skeleton: Sequence[Tuple[str, int]], count: int) -> Tuple[int, List[Tuple[str, int]]]:
    if not skeleton or count <= 0:
        return 0, []
    if len(skeleton) == count + 1 and "trajectory" in skeleton[0][0].casefold():
        return 1, list(skeleton[1:])
    if len(skeleton) <= count:
        return 0, list(skeleton[:count])
    best_start = 0
    best_score = -10**9
    for start in range(len(skeleton) - count + 1):
        score = 0
        for name, parent in skeleton[start:start + count]:
            score += 2 if parent == -1 or start <= parent < start + count else -1
            if "trajectory" in name.casefold():
                score -= 5
        if start and "trajectory" in skeleton[start - 1][0].casefold():
            score += 20
        if score > best_score:
            best_score, best_start = score, start
    return best_start, list(skeleton[best_start:best_start + count])


def _bind_matrix(values: Sequence[float]) -> Matrix:
    if len(values) != 16:
        raise ValueError("PS2 bind matrix must contain 16 floats")
    return Matrix((values[0:4], values[4:8], values[8:12], values[12:16])).transposed()


def _bone_display_length(index: int, matrices: Sequence[Matrix], parents: Sequence[int],
                         children: Dict[int, List[int]]) -> float:
    head = matrices[index].translation
    axis = matrices[index].to_3x3() @ Vector((1.0, 0.0, 0.0))
    if axis.length_squared > 1.0e-12:
        axis.normalize()
    candidates = []
    for child in children.get(index, []):
        delta = matrices[child].translation - head
        if delta.length <= 1.0e-5:
            continue
        candidates.append((axis.dot(delta.normalized()), delta.length))
    if candidates:
        _alignment, distance = max(candidates, key=lambda item: (item[0], -item[1]))
        return max(0.018, min(0.65, distance))
    parent = parents[index] if index < len(parents) else -1
    if 0 <= parent < len(matrices):
        distance = (head - matrices[parent].translation).length
        if distance > 1.0e-5:
            return max(0.018, min(0.18, distance * 0.35))
    return 0.04


def _build_armature(collection: bpy.types.Collection, group: _MeshGroup, source_path: str,
                    texpack_path: str, executable_path: str, executable_verified: bool) -> Optional[bpy.types.Object]:
    if not group.bind_matrices:
        return None
    song_path = _find_companion(source_path, "song", ".bin")
    skeleton = _parse_song_skeleton(song_path) if song_path else []
    start, render = _render_skeleton_window(skeleton, len(group.bind_matrices))
    names = [item[0] for item in render]
    parents = [item[1] for item in render]
    count = len(group.bind_matrices)
    if len(names) < count:
        names.extend(f"ps2_bone_{i:02d}" for i in range(len(names), count))
        parents.extend([-1] * (count - len(parents)))
    mapped_parents = [parent - start if start <= parent < start + count else -1 for parent in parents[:count]]
    children: Dict[int, List[int]] = {}
    for child, parent in enumerate(mapped_parents):
        if parent >= 0:
            children.setdefault(parent, []).append(child)
    matrices = [_bind_matrix(values) for values in group.bind_matrices]

    armature_data = bpy.data.armatures.new(f"{Path(source_path).stem}_PS2_Armature")
    armature = bpy.data.objects.new(armature_data.name, armature_data)
    collection.objects.link(armature)
    armature.rotation_euler[0] = _ROT
    armature.show_in_front = True
    armature_data.display_type = "STICK"
    armature["superslam_ps2mesh_source"] = os.path.abspath(source_path)
    armature["superslam_ps2_texpack"] = os.path.abspath(texpack_path) if texpack_path else ""
    armature["superslam_ps2_song_bin"] = os.path.abspath(song_path) if song_path else ""
    armature["superslam_ps2_executable"] = os.path.abspath(executable_path) if executable_path else ""
    armature["superslam_ps2_executable_verified"] = bool(executable_verified)
    armature["superslam_ps2_render_start"] = start
    armature["superslam_ps2_loader_function"] = "0x002F9D20"
    armature["superslam_ps2_texture_function"] = "0x002E8AF8"

    bpy.context.view_layer.objects.active = armature
    armature.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    edit_bones = []
    for index, matrix in enumerate(matrices):
        bone = armature_data.edit_bones.new(names[index])
        bone.matrix = matrix @ _GAME_TO_BLENDER_BONE_BASIS
        bone.length = _bone_display_length(index, matrices, mapped_parents, children)
        bone.use_connect = False
        edit_bones.append(bone)
    for index, parent in enumerate(mapped_parents):
        if 0 <= parent < len(edit_bones):
            edit_bones[index].parent = edit_bones[parent]
            edit_bones[index].use_connect = False
    bpy.ops.object.mode_set(mode="OBJECT")
    armature_data.pose_position = "REST"
    for index, bone in enumerate(armature_data.bones):
        bone["superslam_ps2_matrix_index"] = index
        bone["superslam_ps2_bind_matrix"] = list(group.bind_matrices[index])
        bone["superslam_ps2_song_index"] = index + start
    return armature


def _build_section_object(section: _Section, collection: bpy.types.Collection,
                          material: bpy.types.Material, source_path: str, texpack_path: str,
                          armature: Optional[bpy.types.Object]) -> Optional[bpy.types.Object]:
    vertices: List[Tuple[float, float, float]] = []
    normals: List[Tuple[float, float, float]] = []
    uvs: List[Tuple[float, float]] = []
    weights: List[Tuple[Tuple[int, float], ...]] = []
    faces: List[Tuple[int, int, int]] = []
    for batch in section.batches:
        base = len(vertices)
        vertices.extend(batch.positions)
        normals.extend(batch.normals)
        uvs.extend(batch.uvs)
        weights.extend(batch.weights)
        faces.extend(tuple(base + index for index in triangle) for triangle in batch.faces)
    if not vertices or not faces:
        return None

    mesh = bpy.data.meshes.new(f"{section.mesh_name}_{section.section_index:02d}_PS2")
    mesh.from_pydata(vertices, [], faces)
    mesh.materials.append(material)
    uv_layer = mesh.uv_layers.new(name="UVMap")
    for polygon in mesh.polygons:
        polygon.use_smooth = True
        for loop_index in polygon.loop_indices:
            vertex_index = mesh.loops[loop_index].vertex_index
            uv_layer.data[loop_index].uv = uvs[vertex_index]
    try:
        if hasattr(mesh, "normals_split_custom_set_from_vertices"):
            mesh.normals_split_custom_set_from_vertices(normals)
    except Exception as exc:
        print(f"[superslam-ps2] custom normals skipped: {exc}")
    mesh.validate(clean_customdata=False)
    mesh.update()

    object_name = f"{section.mesh_name}_{section.material_name}_{section.section_index:02d}"
    obj = bpy.data.objects.new(object_name, mesh)
    collection.objects.link(obj)
    obj["superslam_ps2mesh_source"] = os.path.abspath(source_path)
    obj["superslam_ps2_texpack"] = os.path.abspath(texpack_path) if texpack_path else ""
    obj["superslam_ps2_mesh_group"] = section.mesh_name
    obj["superslam_ps2_section_index"] = section.section_index
    obj["superslam_ps2_section_offset"] = section.source_offset
    obj["superslam_ps2_material"] = section.material_name
    obj["superslam_ps2_shader"] = section.shader_name
    obj["superslam_ps2_vertex_count"] = len(vertices)
    obj["superslam_ps2_triangle_count"] = len(faces)

    if armature is not None and weights:
        bone_names = [bone.name for bone in armature.data.bones]
        groups: Dict[int, bpy.types.VertexGroup] = {}
        for vertex_index, influences in enumerate(weights):
            for bone_index, weight in influences:
                if bone_index < 0 or bone_index >= len(bone_names) or weight <= 0.0:
                    continue
                group = groups.get(bone_index)
                if group is None:
                    group = obj.vertex_groups.new(name=bone_names[bone_index])
                    groups[bone_index] = group
                group.add([vertex_index], float(weight), "REPLACE")
        modifier = obj.modifiers.new(name="PS2 Armature", type="ARMATURE")
        modifier.object = armature
        modifier.use_vertex_groups = True
        obj.parent = armature
        obj.matrix_parent_inverse.identity()
        obj["superslam_ps2_skinned"] = True
    else:
        obj.rotation_euler[0] = _ROT
    return obj


def import_ps2mesh(context: bpy.types.Context, path: str, auto_textures: bool = True,
                   build_skeleton: bool = True) -> Tuple[int, Optional[bpy.types.Object], str, int, bool]:
    groups, material_defs, version = _parse_ps2mesh(path)
    texpack_path = _find_texpack(path) if auto_textures else ""
    textures = _read_texpack(texpack_path) if texpack_path else {}
    executable_path = _find_ps2_executable(path)
    executable_verified = _verify_ps2_executable(executable_path)

    asset_name = _clean_upload_suffix(Path(path).stem) or Path(path).stem
    collection = bpy.data.collections.new(f"{asset_name}_PS2")
    context.collection.children.link(collection)
    collection["superslam_ps2mesh_source"] = os.path.abspath(path)
    collection["superslam_ps2_texpack"] = os.path.abspath(texpack_path) if texpack_path else ""
    collection["superslam_ps2mesh_version"] = version
    collection["superslam_ps2_executable"] = os.path.abspath(executable_path) if executable_path else ""
    collection["superslam_ps2_executable_verified"] = executable_verified

    rig_group = max(groups, key=lambda item: len(item.bind_matrices))
    armature = (_build_armature(collection, rig_group, path, texpack_path, executable_path, executable_verified)
                if build_skeleton else None)

    image_cache: Dict[str, bpy.types.Image] = {}
    blender_materials: Dict[str, bpy.types.Material] = {}
    for key, definition in material_defs.items():
        blender_materials[key] = _create_material(definition, textures, texpack_path, image_cache)

    created = []
    for group in groups:
        for section in group.sections:
            definition = material_defs.get(section.material_name.casefold())
            if definition is None:
                definition = _MaterialDef(section.material_name or "unknown", section.shader_name, [])
            material = blender_materials.get(definition.name.casefold())
            if material is None:
                material = _create_material(definition, textures, texpack_path, image_cache)
                blender_materials[definition.name.casefold()] = material
            obj = _build_section_object(section, collection, material, path, texpack_path, armature)
            if obj is not None:
                obj["superslam_ps2_executable"] = executable_path
                obj["superslam_ps2_executable_verified"] = executable_verified
                created.append(obj)

    for obj in context.selected_objects:
        obj.select_set(False)
    if armature is not None:
        armature.select_set(True)
        context.view_layer.objects.active = armature
    elif created:
        created[0].select_set(True)
        context.view_layer.objects.active = created[0]
    return len(created), armature, texpack_path, version, executable_verified


# ---------------------------------------------------------------------------
# Shared UI integration
# ---------------------------------------------------------------------------

def source_from_context(context: bpy.types.Context) -> str:
    obj = getattr(context, "object", None)
    visited = set()
    while obj is not None and id(obj) not in visited:
        visited.add(id(obj))
        value = str(obj.get("superslam_ps2mesh_source", "") or "")
        if value:
            return value
        obj = getattr(obj, "parent", None)
    active = getattr(context, "object", None)
    for collection in getattr(active, "users_collection", ()) if active else ():
        value = str(collection.get("superslam_ps2mesh_source", "") or "")
        if value:
            return value
    return ""


def texpack_from_context(context: bpy.types.Context) -> str:
    obj = getattr(context, "object", None)
    visited = set()
    while obj is not None and id(obj) not in visited:
        visited.add(id(obj))
        value = str(obj.get("superslam_ps2_texpack", "") or "")
        if value:
            return value
        obj = getattr(obj, "parent", None)
    active = getattr(context, "object", None)
    for collection in getattr(active, "users_collection", ()) if active else ():
        value = str(collection.get("superslam_ps2_texpack", "") or "")
        if value:
            return value
    return ""


def draw_texture_panel(layout, context: bpy.types.Context) -> bool:
    texpack = texpack_from_context(context)
    if not texpack:
        return False
    try:
        textures = _read_texpack(texpack)
    except Exception as exc:
        layout.label(text=f"PS2 TexPack unreadable: {exc}", icon="ERROR")
        return True
    layout.label(text=os.path.basename(texpack), icon="TEXTURE")
    layout.label(text=f"{len(textures)} PS2 TIM2 texture(s)")
    box = layout.box()
    for texture in textures.values():
        row = box.row(align=True)
        row.label(text=texture.name, icon="IMAGE_DATA")
        row.label(text=f"{texture.width}×{texture.height}")
    return True


class SUPERSLAM_OT_ImportPS2MESH(bpy.types.Operator, ImportHelper):
    """Import a PS2 .ps2mesh and automatically load its sibling TexPack."""

    bl_idname = "import_mesh.superslam_ps2mesh"
    bl_label = "Import PS2 PS2MESH"
    bl_options = {"UNDO"}
    filename_ext = ".ps2mesh"
    filter_glob: StringProperty(default="*.ps2mesh", options={"HIDDEN"})
    auto_textures: BoolProperty(
        name="Auto-load matching TexPack",
        default=True,
        description="Automatically decode the matching object.texpack/TIM2 textures beside the model",
    )
    build_skeleton: BoolProperty(
        name="Build PS2 skeleton",
        default=True,
        description="Build the 94-matrix PS2 bind skeleton and attach decoded VIF vertex weights",
    )

    def execute(self, context):
        try:
            count, armature, texpack, version, executable_verified = import_ps2mesh(
                context, self.filepath, self.auto_textures, self.build_skeleton
            )
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        message = f"Imported {count} PS2 submesh(es), PS2M v0x{version:X}"
        if armature is not None:
            message += f" + {len(armature.data.bones)}-bone skinned armature"
        if texpack:
            message += f"; textures from {os.path.basename(texpack)}"
        elif self.auto_textures:
            message += "; matching TexPack was not found"
        if executable_verified:
            message += "; PS2 executable verified"
        self.report({"INFO"}, message)
        return {"FINISHED"}


class SUPERSLAM_PT_PS2(bpy.types.Panel):
    bl_label = "PlayStation 2 Models"
    bl_idname = "SUPERSLAM_PT_ps2"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "SuperSlam"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        layout.operator(SUPERSLAM_OT_ImportPS2MESH.bl_idname, icon="IMPORT")
        source = source_from_context(context)
        box = layout.box()
        box.label(text="PS2M import uses the native PS2 VIF stream layout.", icon="INFO")
        if source:
            box.label(text=os.path.basename(source), icon="MESH_DATA")
            texpack = texpack_from_context(context)
            box.label(text=os.path.basename(texpack) if texpack else "No matching TexPack", icon="TEXTURE")
            obj = context.object
            executable = str(obj.get("superslam_ps2_executable", "") or "") if obj else ""
            verified = bool(obj.get("superslam_ps2_executable_verified", False)) if obj else False
            if executable:
                box.label(text=os.path.basename(executable), icon="CHECKMARK" if verified else "ERROR")
        layout.label(text="PS2 animation import is not enabled yet.", icon="INFO")


CLASSES = (
    SUPERSLAM_OT_ImportPS2MESH,
    SUPERSLAM_PT_PS2,
)
