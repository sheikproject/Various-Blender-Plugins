"""GameCube GCNM/GCNT import support for Shrek SuperSlam.

This module is intentionally isolated from the existing PC LTIMESH importer and
exporter.  It reads GameCube big-endian GCNM meshes and automatically resolves
the matching TXPK/GCNT texture pack beside the selected model.
"""

from __future__ import annotations

import math
import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import bpy
from bpy.props import BoolProperty, EnumProperty, StringProperty
from bpy_extras.io_utils import ExportHelper, ImportHelper
from mathutils import Matrix, Vector

from .gamecube_dol import (
    decode_type6_skin_weights,
    find_main_dol,
    verify_main_dol,
)


_GX_COMMANDS = {0x80, 0x90, 0x98, 0xA0, 0xB8}
_ROT = math.radians(90.0)
# GCNM and PC LTIM use the same row-vector global bind matrices and local +X
# bone axis.  Blender edit bones use local +Y as head->tail.  This exact basis
# is the same constant used by the proven PC importer, kept here independently
# so the two binary-format implementations remain isolated.
_GAME_TO_BLENDER_BONE_BASIS = Matrix((
    (0.0, 1.0, 0.0, 0.0),
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 0.0,-1.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
))


def _u16(data: bytes, off: int) -> int:
    return struct.unpack_from(">H", data, off)[0]


def _s16(data: bytes, off: int) -> int:
    return struct.unpack_from(">h", data, off)[0]


def _u32(data: bytes, off: int) -> int:
    return struct.unpack_from(">I", data, off)[0]


def _f32(data: bytes, off: int) -> float:
    return struct.unpack_from(">f", data, off)[0]


def _string_record(data: bytes, ptr: int) -> str:
    """Read the game's [hash:u32][ascii string] record."""
    if ptr <= 0 or ptr + 4 >= len(data):
        return ""
    return data[ptr + 4:ptr + 0x80].split(b"\0", 1)[0].decode("ascii", "replace")


def _clean_upload_suffix(stem: str) -> str:
    return re.sub(r"\(\d+\)$", "", stem).strip()


def _find_companion(source_path: str, logical_stem: str, extension: str) -> str:
    """Find exact and upload-suffixed companions without asking the user."""
    source = Path(source_path)
    folder = source.parent
    ext = extension.lower()
    candidates = [folder / f"{logical_stem}{ext}"]
    clean_source = _clean_upload_suffix(source.stem)
    if clean_source and clean_source.casefold() != logical_stem.casefold():
        candidates.append(folder / f"{clean_source}{ext}")
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    rx = re.compile(r"^" + re.escape(logical_stem) + r"(?:\(\d+\))?" + re.escape(ext) + r"$", re.I)
    matches = sorted((p for p in folder.iterdir() if p.is_file() and rx.match(p.name)), key=lambda p: p.name.casefold())
    return str(matches[0]) if matches else ""


def _find_texpack(source_path: str) -> str:
    source = Path(source_path)
    folder = source.parent
    stems = [source.stem, _clean_upload_suffix(source.stem)]
    # Character assets conventionally use object.gcmesh + object.texpack.
    if "object" not in {s.casefold() for s in stems if s}:
        stems.append("object")
    for stem in stems:
        if not stem:
            continue
        path = folder / f"{stem}.texpack"
        if path.is_file():
            return str(path)
    for stem in stems:
        if not stem:
            continue
        rx = re.compile(r"^" + re.escape(stem) + r"(?:\(\d+\))?\.texpack$", re.I)
        matches = sorted((p for p in folder.iterdir() if p.is_file() and rx.match(p.name)), key=lambda p: p.name.casefold())
        if matches:
            return str(matches[0])
    return ""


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
class _Primitive:
    command: int
    indices: List[Tuple[int, int, int]]


@dataclass
class _Submesh:
    mesh_name: str
    index: int
    material_name: str
    positions: List[Tuple[float, float, float]]
    normals: List[Tuple[float, float, float]]
    uvs: List[Tuple[float, float]]
    primitives: List[_Primitive]
    source_descriptor: int
    skin_weights: List[Tuple[Tuple[int, float], ...]]
    skin_source_records: int
    skin_published_records: int
    skin_maximum_influences: int


@dataclass
class _MeshGroup:
    name: str
    bone_count: int
    bind_matrices: List[Tuple[float, ...]]
    submeshes: List[_Submesh]


# ---------------------------------------------------------------------------
# GX texture decoding
# ---------------------------------------------------------------------------

def _rgb565(value: int) -> Tuple[int, int, int, int]:
    return (
        ((value >> 11) & 0x1F) * 255 // 31,
        ((value >> 5) & 0x3F) * 255 // 63,
        (value & 0x1F) * 255 // 31,
        255,
    )


def _rgb5a3(value: int) -> Tuple[int, int, int, int]:
    if value & 0x8000:
        return (
            ((value >> 10) & 0x1F) * 255 // 31,
            ((value >> 5) & 0x1F) * 255 // 31,
            (value & 0x1F) * 255 // 31,
            255,
        )
    return (
        ((value >> 8) & 0x0F) * 17,
        ((value >> 4) & 0x0F) * 17,
        (value & 0x0F) * 17,
        ((value >> 12) & 0x07) * 255 // 7,
    )


def _ia8_palette(value: int) -> Tuple[int, int, int, int]:
    intensity = value & 0xFF
    alpha = (value >> 8) & 0xFF
    return intensity, intensity, intensity, alpha


def _decode_palette(raw: bytes, palette_format: int, count: int) -> List[Tuple[int, int, int, int]]:
    out: List[Tuple[int, int, int, int]] = []
    for i in range(min(count, len(raw) // 2)):
        value = _u16(raw, i * 2)
        if palette_format == 0:
            out.append(_ia8_palette(value))
        elif palette_format == 1:
            out.append(_rgb565(value))
        elif palette_format == 2:
            out.append(_rgb5a3(value))
        else:
            raise ValueError(f"Unsupported GameCube palette format {palette_format}")
    return out


def _write_pixel(target: List[Tuple[int, int, int, int]], width: int, height: int,
                 x: int, y: int, rgba: Tuple[int, int, int, int]) -> None:
    if 0 <= x < width and 0 <= y < height:
        target[y * width + x] = rgba


def _decode_cmpr_block(block: bytes) -> List[Tuple[int, int, int, int]]:
    c0 = _u16(block, 0)
    c1 = _u16(block, 2)
    p0 = _rgb565(c0)
    p1 = _rgb565(c1)
    if c0 > c1:
        p2 = tuple((2 * p0[i] + p1[i]) // 3 for i in range(3)) + (255,)
        p3 = tuple((p0[i] + 2 * p1[i]) // 3 for i in range(3)) + (255,)
    else:
        p2 = tuple((p0[i] + p1[i]) // 2 for i in range(3)) + (255,)
        p3 = (0, 0, 0, 0)
    palette = (p0, p1, p2, p3)
    bits = int.from_bytes(block[4:8], "big")
    return [palette[(bits >> (30 - 2 * i)) & 3] for i in range(16)]


def _decode_gcnt(blob: bytes, name: str) -> _Texture:
    if len(blob) < 0x40 or blob[:4] != b"GCNT":
        raise ValueError(f"{name}: not a GCNT texture")
    data_size = _u32(blob, 0x0C)
    width = _u16(blob, 0x10)
    height = _u16(blob, 0x12)
    texture_format = blob[0x14]
    palette_format = blob[0x15]
    if not width or not height:
        raise ValueError(f"{name}: invalid dimensions {width}x{height}")
    payload = blob[0x40:0x40 + data_size]
    palette_raw = blob[0x40 + data_size:]
    pixels: List[Tuple[int, int, int, int]] = [(255, 0, 255, 255)] * (width * height)
    pos = 0

    if texture_format in (8, 9, 10):
        palette_count = 16 if texture_format == 8 else (256 if texture_format == 9 else 16384)
        palette = _decode_palette(palette_raw, palette_format, palette_count)
        if texture_format == 8:  # C4, 8x8 tiles
            for by in range(0, height, 8):
                for bx in range(0, width, 8):
                    block = payload[pos:pos + 32]; pos += 32
                    for y in range(8):
                        for x in range(8):
                            byte = block[y * 4 + x // 2] if y * 4 + x // 2 < len(block) else 0
                            index = byte >> 4 if not (x & 1) else byte & 0x0F
                            rgba = palette[index] if index < len(palette) else (255, 0, 255, 255)
                            _write_pixel(pixels, width, height, bx + x, by + y, rgba)
        elif texture_format == 9:  # C8, 8x4 tiles
            for by in range(0, height, 4):
                for bx in range(0, width, 8):
                    block = payload[pos:pos + 32]; pos += 32
                    for y in range(4):
                        for x in range(8):
                            index = block[y * 8 + x] if y * 8 + x < len(block) else 0
                            rgba = palette[index] if index < len(palette) else (255, 0, 255, 255)
                            _write_pixel(pixels, width, height, bx + x, by + y, rgba)
        else:  # C14X2, 4x4 tiles
            for by in range(0, height, 4):
                for bx in range(0, width, 4):
                    block = payload[pos:pos + 32]; pos += 32
                    for y in range(4):
                        for x in range(4):
                            q = (y * 4 + x) * 2
                            index = (_u16(block, q) & 0x3FFF) if q + 2 <= len(block) else 0
                            rgba = palette[index] if index < len(palette) else (255, 0, 255, 255)
                            _write_pixel(pixels, width, height, bx + x, by + y, rgba)
    elif texture_format == 0:  # I4, 8x8
        for by in range(0, height, 8):
            for bx in range(0, width, 8):
                block = payload[pos:pos + 32]; pos += 32
                for y in range(8):
                    for x in range(8):
                        byte = block[y * 4 + x // 2] if y * 4 + x // 2 < len(block) else 0
                        value = (byte >> 4 if not (x & 1) else byte & 0x0F) * 17
                        _write_pixel(pixels, width, height, bx + x, by + y, (value, value, value, 255))
    elif texture_format in (1, 2):  # I8 / IA4, 8x4
        for by in range(0, height, 4):
            for bx in range(0, width, 8):
                block = payload[pos:pos + 32]; pos += 32
                for y in range(4):
                    for x in range(8):
                        value = block[y * 8 + x] if y * 8 + x < len(block) else 0
                        if texture_format == 1:
                            rgba = (value, value, value, 255)
                        else:
                            alpha = ((value >> 4) & 0x0F) * 17
                            intensity = (value & 0x0F) * 17
                            rgba = (intensity, intensity, intensity, alpha)
                        _write_pixel(pixels, width, height, bx + x, by + y, rgba)
    elif texture_format in (3, 4, 5):  # IA8/RGB565/RGB5A3, 4x4
        for by in range(0, height, 4):
            for bx in range(0, width, 4):
                block = payload[pos:pos + 32]; pos += 32
                for y in range(4):
                    for x in range(4):
                        q = (y * 4 + x) * 2
                        value = _u16(block, q) if q + 2 <= len(block) else 0
                        if texture_format == 3:
                            intensity = (value >> 8) & 0xFF
                            rgba = (intensity, intensity, intensity, value & 0xFF)
                        elif texture_format == 4:
                            rgba = _rgb565(value)
                        else:
                            rgba = _rgb5a3(value)
                        _write_pixel(pixels, width, height, bx + x, by + y, rgba)
    elif texture_format == 6:  # RGBA8, 4x4 with AR/GB planes
        for by in range(0, height, 4):
            for bx in range(0, width, 4):
                block = payload[pos:pos + 64]; pos += 64
                for y in range(4):
                    for x in range(4):
                        q = (y * 4 + x) * 2
                        a = block[q] if q < len(block) else 255
                        r = block[q + 1] if q + 1 < len(block) else 0
                        g = block[32 + q] if 32 + q < len(block) else 0
                        b = block[33 + q] if 33 + q < len(block) else 0
                        _write_pixel(pixels, width, height, bx + x, by + y, (r, g, b, a))
    elif texture_format == 14:  # CMPR, 8x8 made of four DXT1-like blocks
        for by in range(0, height, 8):
            for bx in range(0, width, 8):
                tile = payload[pos:pos + 32]; pos += 32
                for sub in range(4):
                    decoded = _decode_cmpr_block(tile[sub * 8:sub * 8 + 8])
                    sx = (sub & 1) * 4
                    sy = (sub >> 1) * 4
                    for p, rgba in enumerate(decoded):
                        _write_pixel(pixels, width, height, bx + sx + (p & 3), by + sy + (p >> 2), rgba)
    else:
        raise ValueError(f"{name}: unsupported GX texture format {texture_format}")

    floats: List[float] = []
    has_alpha = False
    # Blender image buffers are bottom-up relative to GX texture rows.
    for y in range(height - 1, -1, -1):
        for x in range(width):
            r, g, b, a = pixels[y * width + x]
            floats.extend((r / 255.0, g / 255.0, b / 255.0, a / 255.0))
            has_alpha = has_alpha or a < 255
    return _Texture(name=name, width=width, height=height, pixels=floats, has_alpha=has_alpha)


def _read_texpack(path: str) -> Dict[str, _Texture]:
    raw = Path(path).read_bytes()
    if len(raw) < 0x10 or raw[:4] != b"TXPK":
        raise ValueError("Matching .texpack is not a GameCube TXPK archive")
    count = _u32(raw, 8)
    if count > 100000 or 0x10 + count * 0x30 > len(raw):
        raise ValueError("Corrupt GameCube texture-pack directory")
    out: Dict[str, _Texture] = {}
    for i in range(count):
        off = 0x10 + i * 0x30
        name = raw[off + 4:off + 0x20].split(b"\0", 1)[0].decode("ascii", "replace")
        data_off = _u32(raw, off + 0x20)
        size = _u32(raw, off + 0x24)
        if not name or data_off < 0 or size <= 0 or data_off + size > len(raw):
            continue
        try:
            texture = _decode_gcnt(raw[data_off:data_off + size], name)
        except Exception as exc:
            print(f"[superslam-gc] texture {name!r} skipped: {exc}")
            continue
        out[name.casefold()] = texture
    return out


def _blender_image(texture: _Texture, source: str) -> bpy.types.Image:
    key = f"GCNT::{os.path.abspath(source)}::{texture.name}"
    image = bpy.data.images.get(key)
    if image is None:
        image = bpy.data.images.new(key, width=texture.width, height=texture.height, alpha=True)
    elif image.size[:] != (texture.width, texture.height):
        image.scale(texture.width, texture.height)
    image.pixels.foreach_set(texture.pixels)
    image.update()
    image.pack()
    image["superslam_gc_texture_name"] = texture.name
    image["superslam_gc_texpack"] = os.path.abspath(source)
    return image


# ---------------------------------------------------------------------------
# GCNM parsing
# ---------------------------------------------------------------------------

def _material_defs(data: bytes, directory: Sequence[Tuple[int, int, int, int]]) -> Dict[str, _MaterialDef]:
    out: Dict[str, _MaterialDef] = {}
    for kind, size, off, _name_ptr in directory:
        if kind != 1 or size < 0x60 or off + 0x60 > len(data):
            continue
        values = struct.unpack_from(">24I", data, off)
        name = _string_record(data, values[0])
        shader = _string_record(data, values[1])
        texture_ptrs = [values[i] for i in (6, 8, 10, 12, 14, 16, 18, 20)]
        textures = [_string_record(data, ptr) for ptr in texture_ptrs]
        if name:
            out[name.casefold()] = _MaterialDef(name, shader, textures)
    return out


def _checked_pointer(data: bytes, pointer: int, size: int, label: str) -> int:
    if pointer <= 0 or size < 0 or pointer + size > len(data):
        raise ValueError(f"{label}: pointer 0x{pointer:08X} with size 0x{size:X} is outside the GCNM")
    return pointer


def _read_batch_primitives(data: bytes, start: int, size: int,
                           widths: Tuple[int, int, int], bases: Sequence[int],
                           position_count: int, uv_count: int,
                           label: str) -> List[_Primitive]:
    end = _checked_pointer(data, start, size, f"{label} display list") + size
    cursor = start
    primitives: List[_Primitive] = []
    while cursor < end:
        command = data[cursor]
        if command == 0:
            cursor += 1
            continue
        if command not in _GX_COMMANDS:
            raise ValueError(
                f"{label}: unsupported GX command 0x{command:02X} at 0x{cursor:X}"
            )
        if cursor + 3 > end:
            raise ValueError(f"{label}: truncated GX primitive header")
        count = _u16(data, cursor + 1)
        cursor += 3
        indices: List[Tuple[int, int, int]] = []
        for _ in range(count):
            values: List[int] = []
            for attribute, width in enumerate(widths):
                if cursor + width > end:
                    raise ValueError(f"{label}: GX vertex packet exceeds its published display-list size")
                value = data[cursor] if width == 1 else _u16(data, cursor)
                cursor += width
                values.append(value + int(bases[attribute]))
            position_index, normal_index, uv_index = values
            if position_index >= position_count or normal_index >= position_count:
                raise ValueError(
                    f"{label}: GX position/normal index {max(position_index, normal_index)} "
                    f"exceeds the {position_count}-vertex stream"
                )
            if uv_count and uv_index >= uv_count:
                raise ValueError(
                    f"{label}: GX UV index {uv_index} exceeds the {uv_count}-entry UV stream"
                )
            indices.append((position_index, normal_index, uv_index))
        primitives.append(_Primitive(command, indices))
    return primitives


def _parse_gcmesh(path: str) -> Tuple[List[_MeshGroup], Dict[str, _MaterialDef], int]:
    data = Path(path).read_bytes()
    if len(data) < 0x20 or data[:4] != b"GCNM":
        raise ValueError("Not a GameCube GCNM mesh")
    version = _u32(data, 4)
    count = _u32(data, 8)
    directory_offset = _u32(data, 0x0C)
    if count > 100000 or directory_offset + count * 12 > len(data):
        raise ValueError("Corrupt GCNM directory")

    directory: List[Tuple[int, int, int, int]] = []
    for i in range(count):
        off = directory_offset + i * 12
        packed = _u32(data, off)
        kind = packed >> 24
        size = packed & 0x00FFFFFF
        data_offset = _u32(data, off + 4)
        name_ptr = _u32(data, off + 8)
        if data_offset + size > len(data):
            raise ValueError(f"GCNM directory entry {i} exceeds the file")
        directory.append((kind, size, data_offset, name_ptr))

    materials = _material_defs(data, directory)
    meshes: List[_MeshGroup] = []
    for kind, size, mesh_off, name_ptr in directory:
        if kind != 2 or size < 0x18 or mesh_off + 0x18 > len(data):
            continue
        mesh_name_ptr, _flags, sub_count, sub_table, bone_count, matrix_ptr = struct.unpack_from(
            ">6I", data, mesh_off
        )
        mesh_name = _string_record(data, mesh_name_ptr) or _string_record(data, name_ptr)
        mesh_name = mesh_name or f"gcmesh_{len(meshes):02d}"

        bind_matrices: List[Tuple[float, ...]] = []
        if bone_count:
            _checked_pointer(data, matrix_ptr, bone_count * 0x40, f"{mesh_name} bind matrices")
            for bone_index in range(bone_count):
                bind_matrices.append(struct.unpack_from(">16f", data, matrix_ptr + bone_index * 0x40))

        _checked_pointer(data, sub_table, sub_count * 8, f"{mesh_name} submesh table")
        submeshes: List[_Submesh] = []
        for sub_index in range(sub_count):
            desc = _u32(data, sub_table + sub_index * 8 + 4)
            if not desc:
                continue
            _checked_pointer(data, desc, 0x3C, f"{mesh_name} submesh {sub_index} descriptor")
            render = _u32(data, desc + 0x24)
            controller = _u32(data, desc + 0x28)
            material_name = _string_record(data, _u32(data, desc + 0x34))
            label = f"{mesh_name}/{material_name or sub_index}"
            _checked_pointer(data, render, 0x38, f"{label} render record")
            _checked_pointer(data, controller, 8, f"{label} controller")

            vertex_info = _u32(data, controller + 4)
            _checked_pointer(data, vertex_info, 0x40, f"{label} vertex descriptor")
            position_ptr = _u32(data, vertex_info + 0x04)
            position_count = _u32(data, vertex_info + 0x1C)
            uv_count = _u16(data, vertex_info + 0x22)
            uv_ptr = _u32(data, vertex_info + 0x3C)
            if position_count > 10_000_000 or uv_count > 65535:
                raise ValueError(f"{label}: implausible stream counts")
            _checked_pointer(data, position_ptr, position_count * 12, f"{label} position/normal stream")
            if uv_count:
                _checked_pointer(data, uv_ptr, uv_count * 4, f"{label} UV stream")

            positions: List[Tuple[float, float, float]] = []
            normals: List[Tuple[float, float, float]] = []
            for vertex_index in range(position_count):
                values = struct.unpack_from(">6h", data, position_ptr + vertex_index * 12)
                positions.append((values[0] / 4096.0, values[1] / 4096.0, values[2] / 4096.0))
                normals.append((values[3] / 16384.0, values[4] / 16384.0, values[5] / 16384.0))

            uvs: List[Tuple[float, float]] = []
            for uv_index in range(uv_count):
                # GCNM stores GX texture coordinates as signed S16 fixed-point
                # values with 9 fractional bits.  Blender's UV origin is at the
                # bottom while GX texture coordinates address from the top, so
                # exactly one V inversion is required here.  Preserve slight
                # wrap/edge overshoot values instead of clamping them.
                u_raw, v_raw = struct.unpack_from(">hh", data, uv_ptr + uv_index * 4)
                uvs.append((u_raw / 512.0, 1.0 - (v_raw / 512.0)))

            batch_count = (int(_u32(data, render + 0x1C)) >> 16) + 1
            pointer_table = _u32(data, render + 0x2C)
            size_table = _u32(data, render + 0x30)
            format_table = _u32(data, render + 0x34)
            metadata_table = _u32(data, render + 0x28)
            _checked_pointer(data, pointer_table, batch_count * 4, f"{label} display pointer table")
            _checked_pointer(data, size_table, batch_count * 4, f"{label} display size table")
            _checked_pointer(data, format_table, batch_count * 8, f"{label} vertex-format table")
            if batch_count > 1:
                _checked_pointer(data, metadata_table, (batch_count - 1) * 8, f"{label} batch metadata table")

            bases = [0, 0, 0]
            primitives: List[_Primitive] = []
            for batch_index in range(batch_count):
                if batch_index > 0:
                    record_count = _u32(data, metadata_table + (batch_index - 1) * 8)
                    record_ptr = _u32(data, metadata_table + (batch_index - 1) * 8 + 4)
                    _checked_pointer(data, record_ptr, record_count * 4, f"{label} batch {batch_index} bases")
                    for record_index in range(record_count):
                        record = _u32(data, record_ptr + record_index * 4)
                        attribute = (record >> 24) & 0xFF
                        if attribute < 3:
                            bases[attribute] = record & 0x00FFFFFF

                index_code = _u32(data, format_table + batch_index * 8)
                uv_index_code = _u32(data, format_table + batch_index * 8 + 4)
                if index_code not in (0x1400, 0x1E00) or uv_index_code not in (2, 3):
                    raise ValueError(
                        f"{label}: unsupported GameCube vertex packet format "
                        f"0x{index_code:X}/{uv_index_code}"
                    )
                position_width = 2 if index_code == 0x1E00 else 1
                uv_width = 2 if uv_index_code == 3 else 1
                widths = (position_width, position_width, uv_width)
                display_start = _u32(data, pointer_table + batch_index * 4)
                display_size = _u32(data, size_table + batch_index * 4)
                primitives.extend(
                    _read_batch_primitives(
                        data, display_start, display_size, widths, bases,
                        position_count, uv_count, f"{label} batch {batch_index}"
                    )
                )

            skin_weights: List[Tuple[Tuple[int, float], ...]] = []
            skin_source_records = 0
            skin_published_records = position_count
            skin_maximum_influences = 0
            skin_type = _u16(data, vertex_info)
            if skin_type == 6:
                decoded_skin = decode_type6_skin_weights(data, vertex_info, bone_count)
                skin_weights = list(decoded_skin.weights)
                skin_source_records = decoded_skin.source_records
                skin_published_records = decoded_skin.published_records
                skin_maximum_influences = decoded_skin.maximum_influences
                maximum_position_index = max(
                    (corner[0] for primitive in primitives for corner in primitive.indices),
                    default=-1,
                )
                if maximum_position_index >= len(skin_weights):
                    raise ValueError(
                        f"{label}: GX display list uses position {maximum_position_index}, "
                        f"but the DOL type-6 skin program emits only {len(skin_weights)} vertices"
                    )

            submeshes.append(
                _Submesh(
                    mesh_name, sub_index, material_name, positions, normals,
                    uvs, primitives, desc, skin_weights, skin_source_records,
                    skin_published_records, skin_maximum_influences
                )
            )
        meshes.append(_MeshGroup(mesh_name, bone_count, bind_matrices, submeshes))

    if not meshes:
        raise ValueError("GCNM contains no mesh directory entries")
    return meshes, materials, version


def _triangles_for_primitive(primitive: _Primitive) -> Iterable[Tuple[Tuple[int, int, int], ...]]:
    vertices = primitive.indices
    command = primitive.command
    if command == 0x90:  # GX_TRIANGLES
        for i in range(0, len(vertices) - 2, 3):
            yield (vertices[i], vertices[i + 1], vertices[i + 2])
    elif command == 0x98:  # GX_TRIANGLESTRIP
        for i in range(2, len(vertices)):
            tri = (vertices[i - 2], vertices[i - 1], vertices[i]) if not (i & 1) else (vertices[i - 1], vertices[i - 2], vertices[i])
            if len({tri[0][0], tri[1][0], tri[2][0]}) == 3:
                yield tri
    elif command == 0xA0:  # GX_TRIANGLEFAN
        for i in range(2, len(vertices)):
            yield (vertices[0], vertices[i - 1], vertices[i])
    elif command == 0x80:  # GX_QUADS
        for i in range(0, len(vertices) - 3, 4):
            yield (vertices[i], vertices[i + 1], vertices[i + 2])
            yield (vertices[i], vertices[i + 2], vertices[i + 3])


def _gc_material_needs_alpha(definition: _MaterialDef) -> bool:
    """Return whether the GameCube material genuinely uses cutout transparency.

    ShrekSkin GCNT alpha is recolour/effect data, not mesh opacity.  Connecting
    it to Principled Alpha made roughly 79% of Shrek's shirt disappear.  Match
    the PC preview rule and only enable alpha for foliage-style materials.
    """
    shader = str(definition.shader or "").casefold()
    words = " ".join([definition.name, *(definition.textures or [])]).casefold()
    if "grass" in shader:
        return True
    return any(token in words for token in (
        "grass", "leaf", "leaves", "frond", "foliage", "bush", "plant", "fern"
    ))


def _create_material(definition: _MaterialDef, textures: Dict[str, _Texture],
                     texpack_path: str, image_cache: Dict[str, bpy.types.Image]) -> bpy.types.Material:
    name = f"GC::{definition.name}"
    material = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    material.use_nodes = True
    material["superslam_gc_material_name"] = definition.name
    material["superslam_gc_shader"] = definition.shader
    material["superslam_gc_textures"] = "\n".join(definition.textures)
    material["superslam_gc_texpack"] = os.path.abspath(texpack_path) if texpack_path else ""

    # Populate the existing material inspector without marking this as a PC
    # LTIM object.  All PC operators and source properties remain untouched.
    material["ltimesh_material_name"] = definition.name
    material["ltimesh_shader"] = definition.shader
    material["ltimesh_texpack_source"] = os.path.abspath(texpack_path) if texpack_path else ""
    for slot in range(8):
        texture_name = definition.textures[slot] if slot < len(definition.textures) else ""
        material[f"ltimesh_tex_{slot}"] = texture_name

    nodes = material.node_tree.nodes
    links = material.node_tree.links
    nodes.clear()
    output = nodes.new("ShaderNodeOutputMaterial")
    shader = nodes.new("ShaderNodeBsdfPrincipled")
    shader.location = (360, 0)
    output.location = (680, 0)
    links.new(shader.outputs["BSDF"], output.inputs["Surface"])

    image_nodes: Dict[int, bpy.types.Node] = {}
    texture_records: Dict[int, _Texture] = {}
    for slot, texture_name in enumerate((definition.textures or [])[:8]):
        if not texture_name:
            continue
        texture = textures.get(texture_name.casefold())
        if texture is None:
            continue
        image = image_cache.get(texture.name.casefold())
        if image is None:
            image = _blender_image(texture, texpack_path)
            image_cache[texture.name.casefold()] = image
        node = nodes.new("ShaderNodeTexImage")
        node.image = image
        node.name = f"GC_Texture_{slot}"
        node.label = f"slot {slot}: {texture_name}"
        node.location = (-420, 180 - slot * 150)
        node["superslam_gc_texture_slot"] = slot
        node["superslam_gc_texture_name"] = texture_name
        image_nodes[slot] = node
        texture_records[slot] = texture

    shader_name = str(definition.shader or "").casefold()
    active_diffuse_slot = 0
    if shader_name == "shrekskin":
        try:
            active_diffuse_slot = max(0, min(3, int(str(material.ltimesh_skin_texture_set))))
        except Exception:
            active_diffuse_slot = 0
    diffuse = image_nodes.get(active_diffuse_slot) or image_nodes.get(0)
    if diffuse is not None and active_diffuse_slot not in image_nodes:
        active_diffuse_slot = 0
    diffuse_texture = texture_records.get(active_diffuse_slot) or texture_records.get(0)
    material["superslam_gc_active_diffuse_slot"] = int(active_diffuse_slot)
    use_alpha = _gc_material_needs_alpha(definition)
    if diffuse is not None:
        if shader_name == "shrekskin" and diffuse_texture is not None and diffuse_texture.has_alpha:
            # DOL ShrekSkin uses GCNT alpha as a colour/recolour mask.  Keep
            # the surface opaque and blend the painted details over the white
            # cloth/base colour.  Using alpha as transparency deleted 79% of
            # shirtfront; ignoring it painted hidden palette RGB over the cloth.
            mix = nodes.new("ShaderNodeMixRGB")
            mix.name = "GC_ShrekSkinAlphaColourMask"
            mix.label = "ShrekSkin alpha colour mask (opaque)"
            mix.location = (80, 80)
            mix.blend_type = "MIX"
            mix.inputs[1].default_value = (1.0, 1.0, 1.0, 1.0)
            links.new(diffuse.outputs["Alpha"], mix.inputs[0])
            links.new(diffuse.outputs["Color"], mix.inputs[2])
            links.new(mix.outputs["Color"], shader.inputs["Base Color"])
        else:
            links.new(diffuse.outputs["Color"], shader.inputs["Base Color"])
    else:
        shader.inputs["Base Color"].default_value = (0.42, 0.55, 0.32, 1.0)

    material["superslam_gc_use_alpha"] = bool(use_alpha)
    if use_alpha and diffuse is not None:
        links.new(diffuse.outputs["Alpha"], shader.inputs["Alpha"])
        try:
            material.surface_render_method = "DITHERED"
        except Exception:
            try:
                material.blend_method = "CLIP"
            except Exception:
                pass
    else:
        try:
            shader.inputs["Alpha"].default_value = 1.0
        except Exception:
            pass
        try:
            material.blend_method = "OPAQUE"
        except Exception:
            pass

    shader.inputs["Roughness"].default_value = 0.55
    return material


def rebuild_material_preview(material: bpy.types.Material) -> bool:
    """Rebuild a GameCube material without routing its TXPK through the PC parser."""
    if not material or not material.get("superslam_gc_material_name", ""):
        return False
    texpack_path = str(material.get("superslam_gc_texpack", "") or "")
    try:
        textures = _read_texpack(texpack_path) if texpack_path and os.path.isfile(texpack_path) else {}
    except Exception:
        textures = {}
    definition = _MaterialDef(
        str(material.get("ltimesh_material_name", material.get("superslam_gc_material_name", material.name)) or material.name),
        str(material.get("ltimesh_shader", material.get("superslam_gc_shader", "")) or ""),
        [str(material.get(f"ltimesh_tex_{slot}", "") or "") for slot in range(8)],
    )
    image_cache: Dict[str, bpy.types.Image] = {}
    _create_material(definition, textures, texpack_path, image_cache)
    return True


def _gc_vector_to_blender(value: Sequence[float]) -> Vector:
    # GameCube assets are Y-up.  Convert them directly to Blender Z-up instead
    # of rotating an armature parent and hoping every child agrees with it.
    return Vector((float(value[0]), -float(value[2]), float(value[1])))


_GAME_TO_BLENDER = Matrix((
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, -1.0, 0.0),
    (0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
))


def _gc_bind_matrix_game_column(values: Sequence[float]) -> Matrix:
    """Convert one GCNM row-vector global bind matrix to Blender column form.

    The coordinate-system rotation is deliberately left on the armature object,
    exactly like the PC importer.  GCNM and LTIM publish byte-identical Shrek
    bind tables; applying another basis change inside every bone was the v3.03
    mismatch.
    """
    if len(values) != 16:
        raise ValueError("GameCube bind matrix must contain 16 floats")
    return Matrix((
        values[0:4], values[4:8], values[8:12], values[12:16],
    )).transposed()


def _submesh_corner_layout(submesh: _Submesh):
    """Blender vertex order for a GCNM submesh: one vertex per unique GX corner.

    Returns (corners, faces) where corners[i] = (position, normal, uv) stream
    indices of Blender vertex i and faces use Blender winding.  Import and
    export both use this so a vertex always maps back to the same records.
    """
    corner_map: Dict[Tuple[int, int, int], int] = {}
    corners: List[Tuple[int, int, int]] = []
    faces: List[Tuple[int, int, int]] = []

    def corner_index(corner: Tuple[int, int, int]) -> int:
        existing = corner_map.get(corner)
        if existing is not None:
            return existing
        corner_map[corner] = len(corners)
        corners.append(corner)
        return corner_map[corner]

    for primitive in submesh.primitives:
        for triangle in _triangles_for_primitive(primitive):
            face = tuple(corner_index(corner) for corner in triangle)
            if len(set(face)) == 3:
                faces.append((face[0], face[2], face[1]))
    return corners, faces


def _build_submesh_object(submesh: _Submesh, collection: bpy.types.Collection,
                          material: bpy.types.Material, source_path: str,
                          texpack_path: str,
                          armature: Optional[bpy.types.Object] = None) -> Optional[bpy.types.Object]:
    # A GX corner indexes position, normal and UV independently.  Blender needs
    # split vertices at those seams; using only the position index is what made
    # the v3.00 import connect unrelated corners into the spectacular wreckage
    # seen in the report screenshot.
    vertices: List[Tuple[float, float, float]] = []
    vertex_normals: List[Tuple[float, float, float]] = []
    vertex_uvs: List[Tuple[float, float]] = []
    vertex_source_positions: List[int] = []
    corners, faces = _submesh_corner_layout(submesh)

    for corner in corners:
        position_index, normal_index, uv_index = corner
        # Keep the exact game-space streams.  The armature (or standalone
        # object) owns the one Y-up -> Blender Z-up conversion, matching PC.
        position = Vector(submesh.positions[position_index])
        normal = Vector(submesh.normals[normal_index])
        if normal.length_squared > 1.0e-12:
            normal.normalize()
        # Imported GameCube normals are inverted for Blender (they shaded too
        # dark otherwise); the exporter flips them back for GC-imported parts.
        normal.negate()
        uv = submesh.uvs[uv_index] if 0 <= uv_index < len(submesh.uvs) else (0.0, 0.0)
        vertices.append(tuple(position))
        vertex_normals.append(tuple(normal))
        vertex_uvs.append(uv)
        vertex_source_positions.append(position_index)
    if not faces:
        print(f"[superslam-gc] {submesh.mesh_name}/{submesh.material_name}: no supported GX triangles")
        return None

    mesh_data = bpy.data.meshes.new(f"{submesh.mesh_name}_{submesh.index:02d}_GC")
    mesh_data.from_pydata(vertices, [], faces)
    mesh_data.materials.append(material)
    uv_layer = mesh_data.uv_layers.new(name="UVMap")
    for polygon in mesh_data.polygons:
        for loop_index in polygon.loop_indices:
            vertex_index = mesh_data.loops[loop_index].vertex_index
            uv_layer.data[loop_index].uv = vertex_uvs[vertex_index]
    # Faces must be smooth (and the mesh validated) BEFORE custom normals are
    # set: custom normals are stored relative to per-corner spaces, and
    # toggling smooth afterwards rebuilds those spaces and scrambles them.
    for polygon in mesh_data.polygons:
        polygon.use_smooth = True
    mesh_data.validate(clean_customdata=False)
    mesh_data.update()
    try:
        if hasattr(mesh_data, "use_auto_smooth"):
            mesh_data.use_auto_smooth = True       # Blender < 4.1 needs this for custom normals
        if hasattr(mesh_data, "normals_split_custom_set_from_vertices"):
            mesh_data.normals_split_custom_set_from_vertices(vertex_normals)
    except Exception as exc:
        print(f"[superslam-gc] custom normals skipped: {exc}")

    object_name = f"{submesh.mesh_name}_{submesh.material_name}_{submesh.index:02d}"
    obj = bpy.data.objects.new(object_name, mesh_data)
    collection.objects.link(obj)
    obj["superslam_gcmesh_source"] = os.path.abspath(source_path)
    obj["superslam_gcmesh_group"] = submesh.mesh_name
    obj["superslam_gc_submesh_index"] = submesh.index
    obj["superslam_gc_descriptor"] = submesh.source_descriptor
    obj["superslam_gc_material"] = submesh.material_name
    obj["superslam_gc_texpack"] = os.path.abspath(texpack_path) if texpack_path else ""
    obj["superslam_gc_corner_count"] = len(vertices)
    obj["superslam_gc_triangle_count"] = len(faces)
    obj["superslam_gc_skin_source_records"] = submesh.skin_source_records
    obj["superslam_gc_skin_published_records"] = submesh.skin_published_records
    obj["superslam_gc_skin_generated_vertices"] = len(submesh.skin_weights)
    obj["superslam_gc_skin_maximum_influences"] = submesh.skin_maximum_influences

    if armature is not None and submesh.skin_weights:
        bone_names = [bone.name for bone in armature.data.bones]
        groups: Dict[int, bpy.types.VertexGroup] = {}
        for vertex_index, source_position in enumerate(vertex_source_positions):
            if source_position >= len(submesh.skin_weights):
                raise ValueError(
                    f"{object_name}: position {source_position} has no DOL-decoded skin record"
                )
            for bone_index, weight in submesh.skin_weights[source_position]:
                if bone_index >= len(bone_names):
                    raise ValueError(
                        f"{object_name}: skin record references bone {bone_index}, "
                        f"but the armature contains {len(bone_names)} bones"
                    )
                group = groups.get(bone_index)
                if group is None:
                    group = obj.vertex_groups.new(name=bone_names[bone_index])
                    groups[bone_index] = group
                group.add([vertex_index], float(weight), "REPLACE")
        modifier = obj.modifiers.new(name="GameCube Armature", type="ARMATURE")
        modifier.object = armature
        modifier.use_vertex_groups = True
        obj.parent = armature
        obj.matrix_parent_inverse.identity()
        obj["superslam_gc_dol_type6_weights"] = True
    else:
        # Unskinned GCNM models still need the same single game-space rotation.
        obj.rotation_euler[0] = _ROT
    return obj


# ---------------------------------------------------------------------------
# GCNM export (custom, ported or imported models -> new GameCube geometry)
# ---------------------------------------------------------------------------
#
# The GameCube build loads loose files, so an export is a rebuilt .gcmesh and
# its TXPK .texpack next to it.  Every Blender part becomes new GX geometry
# with a generated DOL type-6 skin program (see gamecube_export.py); a retail
# .gcmesh of the same character slot is only used as the structural template
# (skeleton, shader records, GX render settings).

def _object_game_matrix(obj: bpy.types.Object) -> Matrix:
    """Matrix taking the object's mesh coordinates to game space (Y-up).

    Imported parts keep game-space mesh data under an armature parent that
    owns the Y-up -> Z-up rotation; a loose custom object only has the Blender
    world rotation to undo.
    """
    if obj.parent is not None:
        return obj.matrix_parent_inverse @ obj.matrix_basis
    return Matrix.Rotation(_ROT, 4, "X").inverted() @ obj.matrix_basis


def _evaluated_mesh_without_armature(obj: bpy.types.Object):
    """Mesh with modifiers applied except the armature deform (bind pose)."""
    disabled = []
    for mod in obj.modifiers:
        if mod.type == "ARMATURE" and mod.show_viewport:
            mod.show_viewport = False
            disabled.append(mod)
    try:
        depsgraph = bpy.context.evaluated_depsgraph_get()
        evaluated = obj.evaluated_get(depsgraph)
        mesh = bpy.data.meshes.new_from_object(evaluated, preserve_all_data_layers=True, depsgraph=depsgraph)
    finally:
        for mod in disabled:
            mod.show_viewport = True
    return mesh


def _material_export_info(material) -> Tuple[str, List[str]]:
    from . import working_export as we
    if material is None:
        return "material", [""] * 8
    name = str(material.get("ltimesh_material_name", "") or material.name or "material").strip()[:60]
    textures = []
    for k in range(8):
        value = material.get(f"ltimesh_tex_{k}")
        textures.append(we._ascii_tex_name(value) if value else "")
    if not any(textures):
        sources = we._material_image_sources(material)
        for k, (tex, _path) in enumerate(sources[:8]):
            textures[k] = we._ascii_tex_name(tex)
    return name, textures


def _bone_lookup(obj: bpy.types.Object) -> Dict[int, int]:
    from . import working_export as we
    armature = None
    for mod in obj.modifiers:
        if mod.type == "ARMATURE" and mod.object:
            armature = mod.object
            break
    if armature is None and obj.parent is not None and obj.parent.type == "ARMATURE":
        armature = obj.parent
    fallback = {}
    if armature is not None and not armature.get("ltimesh_bone_map"):
        fallback = {bone.name: index for index, bone in enumerate(armature.data.bones)}
    return we._group_bone_map(obj, fallback)


def _collect_gc_parts(objects, warnings: List[str]):
    from .gamecube_export import GCSubmeshInput
    parts: Dict[Tuple[str, str], GCSubmeshInput] = {}
    order: List[Tuple[str, str]] = []
    for obj in objects:
        if obj.type != "MESH":
            continue
        group_bones = _bone_lookup(obj)
        if obj.vertex_groups and not group_bones:
            warnings.append(f"{obj.name}: no vertex group matches a game bone; it is exported rigid on bone 0")
        from_gc = bool(obj.get("superslam_gcmesh_source", ""))
        mesh = _evaluated_mesh_without_armature(obj)
        try:
            matrix = _object_game_matrix(obj)
            normal_matrix = matrix.to_3x3().inverted().transposed()
            mesh.calc_loop_triangles()
            try:
                loop_normals = [Vector(c.vector) for c in mesh.corner_normals]
            except AttributeError:
                mesh.calc_normals_split()
                loop_normals = [Vector(loop.normal) for loop in mesh.loops]
            uv_layer = mesh.uv_layers.active
            unweighted = 0
            skins = []
            for vertex in mesh.vertices:
                infl = [(group_bones[g.group], g.weight) for g in vertex.groups
                        if g.group in group_bones and g.weight > 0.0]
                if not infl:
                    unweighted += 1
                    infl = [(0, 1.0)]
                skins.append(tuple(infl))
            if unweighted and group_bones:
                warnings.append(f"{obj.name}: {unweighted} vertices have no bone weights (bound to bone 0)")
            positions = [tuple(matrix @ v.co) for v in mesh.vertices]
            for tri in mesh.loop_triangles:
                material = obj.material_slots[tri.material_index].material if tri.material_index < len(obj.material_slots) else None
                mat_name, textures = _material_export_info(material)
                key = (mat_name, "|".join(textures))
                part = parts.get(key)
                if part is None:
                    part = GCSubmeshInput(label=f"{obj.name}/{mat_name}", material=mat_name, corners=[],
                                          triangles=[], textures=textures)
                    parts[key] = part
                    order.append(key)
                corners = []
                for loop_index in tri.loops:
                    vi = mesh.loops[loop_index].vertex_index
                    n = normal_matrix @ loop_normals[loop_index]
                    if n.length_squared > 1e-12:
                        n.normalize()
                    if from_gc:
                        n = -n      # undo the importer's flip so GC models round-trip
                    uv = tuple(uv_layer.data[loop_index].uv) if uv_layer else (0.0, 0.0)
                    part.corners.append((positions[vi], tuple(n), uv, skins[vi]))
                    corners.append(len(part.corners) - 1)
                # Blender faces are counter-clockwise; GX front faces are clockwise.
                part.triangles.append((corners[0], corners[2], corners[1]))
        finally:
            bpy.data.meshes.remove(mesh)
    return [parts[k] for k in order]


def _texture_sources(objects, search_files: Sequence[str]):
    """name -> callable returning top-down float RGBA (0..255) numpy array."""
    import numpy as np
    from . import working_export as we
    found = {}

    def add(name, loader):
        if name and name not in found:
            found[name] = loader

    for obj in objects:
        for slot in getattr(obj, "material_slots", []):
            material = slot.material
            if not material or not material.use_nodes:
                continue
            for node in material.node_tree.nodes:
                image = getattr(node, "image", None)
                if node.type != "TEX_IMAGE" or image is None:
                    continue
                labels = {str(node.label or "").strip(), we._tex_name_from_image(image),
                          str(node.get("superslam_gc_texture_name", "") or "")}

                def load(img=image):
                    w, h = img.size
                    if not w or not h:
                        return None
                    px = np.array(img.pixels[:], dtype=np.float64).reshape(h, w, 4)
                    return px[::-1] * 255.0
                for label in labels:
                    add(we._ascii_tex_name(label), load)
    for path in search_files:
        try:
            raw = Path(path).read_bytes()
        except OSError:
            continue
        if raw[:4] == b"KPXT":
            try:
                _endian, _header, entries = we._read_texpack(path)
            except Exception:
                continue
            for entry in entries:
                add(entry["name"], lambda blob=entry["data"]: we._dds_rgba(blob))
        elif raw[:4] == b"TXPK":
            count = _u32(raw, 8)
            for i in range(count):
                off = 0x10 + i * 0x30
                name = raw[off + 4:off + 0x20].split(b"\0", 1)[0].decode("ascii", "replace")
                d_off, size = _u32(raw, off + 0x20), _u32(raw, off + 0x24)

                def load(blob=raw[d_off:d_off + size], nm=name):
                    tex = _decode_gcnt(blob, nm)
                    px = np.array(tex.pixels, dtype=np.float64).reshape(tex.height, tex.width, 4)
                    return px[::-1] * 255.0
                add(name, load)
    return found


def _texpack_search_files(objects, folders: Sequence[str]) -> List[str]:
    dirs: List[str] = []

    def add_dir(path):
        if path:
            d = os.path.dirname(os.path.abspath(path)) if os.path.isfile(path) else os.path.abspath(path)
            if os.path.isdir(d) and d not in dirs:
                dirs.append(d)
    for folder in folders:
        add_dir(folder)
    for obj in objects:
        node = obj
        while node is not None:
            for key in ("ltimesh_source", "superslam_gcmesh_source"):
                add_dir(str(node.get(key, "") or ""))
            node = node.parent
    files = []
    for d in dirs:
        for name in sorted(os.listdir(d)):
            if name.lower().endswith(".texpack"):
                files.append(os.path.join(d, name))
    return files


def export_gcmesh(template_path: str, destination_path: str, objects, max_texture_size: int = 256) -> List[str]:
    """Build a GameCube .gcmesh + .texpack from any Blender model."""
    import numpy as np
    from . import gamecube_export as gx
    warnings: List[str] = []
    parts = _collect_gc_parts(objects, warnings)
    if not parts:
        raise ValueError("No mesh geometry to export")
    template_raw = Path(template_path).read_bytes()
    data, report = gx.build_gcmesh(template_raw, parts)

    destination = Path(destination_path)
    texpack_path = destination.with_suffix(".texpack")
    sources = _texture_sources(objects, _texpack_search_files(
        objects, [str(destination.parent), os.path.dirname(os.path.abspath(template_path))]))
    names: List[str] = []
    for part in parts:
        for tex in part.textures:
            if tex and tex not in names:
                names.append(tex)
    packed: List[Tuple[str, bytes]] = []
    for name in names:
        loader = sources.get(name)
        img = None
        if loader is not None:
            try:
                img = loader()
            except Exception as exc:
                warnings.append(f"texture '{name}' could not be decoded: {exc}")
        if img is None:
            warnings.append(f"texture '{name}' was not found in Blender or any nearby .texpack")
            continue
        packed.append((name, gx.gcnt_from_rgba(np, img, max_texture_size)))

    destination.parent.mkdir(parents=True, exist_ok=True)
    for path in (destination, texpack_path):
        backup = path.with_name(path.name + ".bak")
        if path.exists() and not backup.exists():
            backup.write_bytes(path.read_bytes())
            report.append(f"backup: {backup.name}")
    destination.write_bytes(data)
    texpack_path.write_bytes(gx.build_txpk(packed))
    report.append(f"{texpack_path.name}: {len(packed)} CMPR texture(s), max {max_texture_size}px")
    report.extend("WARNING: " + w for w in warnings)
    return report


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
        if record < 0x40 or (record - 0x40) % 4:
            continue
        run: List[Tuple[str, int]] = []
        cursor = record
        while cursor + 0x30 <= end:
            name = data[cursor + 4:cursor + 0x20].split(b"\0", 1)[0].decode("ascii", "ignore")
            if not re.fullmatch(r"(?:tbone|bone)_[A-Za-z0-9_]+", name or ""):
                break
            if _u32(data, cursor) != _engine_hash(name):
                break
            parent = struct.unpack_from(">i", data, cursor + 0x2C)[0]
            if parent < -1 or parent > 10000:
                break
            run.append((name, parent))
            cursor += 0x30
        if len(run) >= 2:
            runs.append(run)
    return max(runs, key=len) if runs else []


def _render_skeleton_window(skeleton: Sequence[Tuple[str, int]], count: int) -> Tuple[int, List[Tuple[str, int]]]:
    if not skeleton or not count:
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
            if parent == -1 or start <= parent < start + count:
                score += 2
            else:
                score -= 1
            if "trajectory" in name.casefold():
                score -= 5
        if start and "trajectory" in skeleton[start - 1][0].casefold():
            score += 20
        if score > best_score:
            best_score, best_start = score, start
    return best_start, list(skeleton[best_start:best_start + count])


def _bone_display_length(index: int, matrices: Sequence[Matrix],
                         parents: Sequence[int], children: Dict[int, List[int]]) -> float:
    head = matrices[index].translation
    axis = matrices[index].to_3x3() @ Vector((1.0, 0.0, 0.0))
    if axis.length_squared > 1.0e-12:
        axis.normalize()
    candidates: List[Tuple[float, float]] = []
    for child in children.get(index, []):
        delta = matrices[child].translation - head
        distance = delta.length
        if distance <= 1.0e-5:
            continue
        direction = delta.normalized()
        candidates.append((axis.dot(direction), distance))
    if candidates:
        # Prefer the actual continuation of the bone's local +X axis, not the
        # farthest facial/helper child.
        _alignment, distance = max(candidates, key=lambda item: (item[0], -item[1]))
        return max(0.018, min(0.65, distance))
    parent = parents[index] if index < len(parents) else -1
    if 0 <= parent < len(matrices):
        distance = (head - matrices[parent].translation).length
        if distance > 1.0e-5:
            return max(0.018, min(0.18, distance * 0.35))
    return 0.04


def _build_armature(collection: bpy.types.Collection, mesh_group: _MeshGroup,
                    source_path: str, texpack_path: str = "",
                    dol_path: str = "", dol_verified: bool = False) -> Optional[bpy.types.Object]:
    if not mesh_group.bind_matrices:
        return None
    song_path = _find_companion(source_path, "song", ".bin")
    skeleton = _parse_song_skeleton(song_path) if song_path else []
    start, render = _render_skeleton_window(skeleton, len(mesh_group.bind_matrices))
    names = [item[0] for item in render]
    parents = [item[1] for item in render]
    matrix_count = len(mesh_group.bind_matrices)
    if len(names) < matrix_count:
        names.extend(f"gc_bone_{i:02d}" for i in range(len(names), matrix_count))
        parents.extend([-1] * (matrix_count - len(parents)))

    mapped_parents: List[int] = []
    for parent in parents[:matrix_count]:
        mapped_parents.append(parent - start if start <= parent < start + matrix_count else -1)
    children: Dict[int, List[int]] = {}
    for child, parent in enumerate(mapped_parents):
        if parent >= 0:
            children.setdefault(parent, []).append(child)

    bind_matrices = [_gc_bind_matrix_game_column(values) for values in mesh_group.bind_matrices]

    arm_data = bpy.data.armatures.new(f"{Path(source_path).stem}_GC_Armature")
    arm_obj = bpy.data.objects.new(arm_data.name, arm_data)
    collection.objects.link(arm_obj)
    arm_obj.rotation_euler[0] = _ROT
    arm_obj.show_in_front = True
    arm_obj.data.display_type = "STICK"
    arm_obj["superslam_gcmesh_source"] = os.path.abspath(source_path)
    arm_obj["superslam_gc_texpack"] = os.path.abspath(texpack_path) if texpack_path else ""
    arm_obj["superslam_gc_song_bin"] = os.path.abspath(song_path) if song_path else ""
    arm_obj["superslam_gc_main_dol"] = os.path.abspath(dol_path) if dol_path else ""
    arm_obj["superslam_gc_dol_verified"] = bool(dol_verified)
    arm_obj["superslam_gc_render_start"] = start
    arm_obj["superslam_gc_reference_armature"] = False
    arm_obj["superslam_gc_skin_kernel"] = "0x80194B3C/type6"
    arm_obj["superslam_gc_armature_layout"] = "full_bind_matrix_v304"

    bpy.context.view_layer.objects.active = arm_obj
    arm_obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    edit_bones: List[bpy.types.EditBone] = []
    for index, matrix in enumerate(bind_matrices):
        bone = arm_data.edit_bones.new(names[index])
        # Preserve the exact global bind orientation.  Bone length only affects
        # viewport display and does not replace the matrix basis.
        bone.matrix = matrix @ _GAME_TO_BLENDER_BONE_BASIS
        bone.length = _bone_display_length(index, bind_matrices, mapped_parents, children)
        bone.use_connect = False
        edit_bones.append(bone)

    for index, parent in enumerate(mapped_parents):
        if 0 <= parent < len(edit_bones):
            edit_bones[index].parent = edit_bones[parent]
            edit_bones[index].use_connect = False
    bpy.ops.object.mode_set(mode="OBJECT")
    arm_data.pose_position = "REST"

    for index, bone in enumerate(arm_data.bones):
        bone["superslam_gc_matrix_index"] = index
        bone["superslam_gc_bind_matrix"] = list(mesh_group.bind_matrices[index])
        bone["superslam_gc_blender_bind_matrix"] = [
            value for row in bind_matrices[index] for value in row
        ]
        bone["superslam_gc_song_index"] = index + start
    return arm_obj


def import_gcmesh(context: bpy.types.Context, path: str, auto_textures: bool = True,
                  build_skeleton: bool = True) -> Tuple[int, Optional[bpy.types.Object], str, int]:
    meshes, material_defs, version = _parse_gcmesh(path)
    texpack_path = _find_texpack(path) if auto_textures else ""
    textures: Dict[str, _Texture] = {}
    if texpack_path:
        textures = _read_texpack(texpack_path)

    dol_path = find_main_dol(path)
    dol_check = verify_main_dol(dol_path)
    asset_name = _clean_upload_suffix(Path(path).stem) or Path(path).stem
    collection = bpy.data.collections.new(f"{asset_name}_GameCube")
    context.collection.children.link(collection)
    collection["superslam_gcmesh_source"] = os.path.abspath(path)
    collection["superslam_gc_texpack"] = os.path.abspath(texpack_path) if texpack_path else ""
    collection["superslam_gcmesh_version"] = version
    collection["superslam_gc_main_dol"] = dol_check.path
    collection["superslam_gc_dol_verified"] = dol_check.verified
    collection["superslam_gc_dol_functions"] = ",".join(
        f"0x{address:08X}" for address in dol_check.matched_functions
    )

    rig_group = max(meshes, key=lambda item: item.bone_count)
    armature = (
        _build_armature(
            collection, rig_group, path, texpack_path, dol_check.path, dol_check.verified
        )
        if build_skeleton else None
    )

    image_cache: Dict[str, bpy.types.Image] = {}
    blender_materials: Dict[str, bpy.types.Material] = {}
    for key, definition in material_defs.items():
        blender_materials[key] = _create_material(definition, textures, texpack_path, image_cache)
    created: List[bpy.types.Object] = []
    for group in meshes:
        for submesh in group.submeshes:
            definition = material_defs.get(submesh.material_name.casefold())
            if definition is None:
                definition = _MaterialDef(submesh.material_name or "unknown", "", [""] * 8)
            material = blender_materials.get(definition.name.casefold())
            if material is None:
                material = _create_material(definition, textures, texpack_path, image_cache)
                blender_materials[definition.name.casefold()] = material
            obj = _build_submesh_object(
                submesh, collection, material, path, texpack_path, armature
            )
            if obj:
                obj["superslam_gc_main_dol"] = dol_check.path
                obj["superslam_gc_dol_verified"] = dol_check.verified
                created.append(obj)

    for obj in context.selected_objects:
        obj.select_set(False)
    if armature:
        armature.select_set(True)
        context.view_layer.objects.active = armature
    elif created:
        created[0].select_set(True)
        context.view_layer.objects.active = created[0]
    return len(created), armature, texpack_path, version




def source_from_context(context: bpy.types.Context) -> str:
    obj = getattr(context, "object", None)
    visited = set()
    while obj is not None and id(obj) not in visited:
        visited.add(id(obj))
        value = str(obj.get("superslam_gcmesh_source", "") or "")
        if value:
            return value
        obj = getattr(obj, "parent", None)
    active = getattr(context, "object", None)
    for collection in getattr(active, "users_collection", ()) if active else ():
        value = str(collection.get("superslam_gcmesh_source", "") or "")
        if value:
            return value
    return ""


def texpack_from_context(context: bpy.types.Context) -> str:
    obj = getattr(context, "object", None)
    visited = set()
    while obj is not None and id(obj) not in visited:
        visited.add(id(obj))
        value = str(obj.get("superslam_gc_texpack", "") or "")
        if value:
            return value
        obj = getattr(obj, "parent", None)
    active = getattr(context, "object", None)
    for collection in getattr(active, "users_collection", ()) if active else ():
        value = str(collection.get("superslam_gc_texpack", "") or "")
        if value:
            return value
    return ""


def draw_texture_panel(layout, context: bpy.types.Context) -> bool:
    """Draw the GameCube texture list in the shared TexPack panel.

    Returns False outside a GameCube import so the existing PC panel code runs
    byte-for-byte as before.
    """
    texpack = texpack_from_context(context)
    if not texpack:
        return False
    try:
        textures = _read_texpack(texpack)
    except Exception as exc:
        layout.label(text=f"GameCube TexPack unreadable: {exc}", icon="ERROR")
        return True
    layout.label(text=os.path.basename(texpack), icon="TEXTURE")
    layout.label(text=f"{len(textures)} GameCube GCNT texture(s)")
    box = layout.box()
    for texture in textures.values():
        row = box.row(align=True)
        row.label(text=texture.name, icon="IMAGE_DATA")
        row.label(text=f"{texture.width}×{texture.height}")
    return True

class SUPERSLAM_OT_ImportGCMESH(bpy.types.Operator, ImportHelper):
    """Import a GameCube .gcmesh and automatically load its sibling TexPack."""

    bl_idname = "import_mesh.superslam_gcmesh"
    bl_label = "Import GameCube GCMESH"
    bl_options = {"UNDO"}
    filename_ext = ".gcmesh"
    filter_glob: StringProperty(default="*.gcmesh", options={"HIDDEN"})
    auto_textures: BoolProperty(
        name="Auto-load matching TexPack",
        default=True,
        description="Automatically decode the matching object.texpack/GCNT textures beside the model",
    )
    build_skeleton: BoolProperty(
        name="Build GameCube skeleton",
        default=True,
        description="Build the exact GCNM bind skeleton and attach DOL type-6 vertex weights",
    )

    def execute(self, context):
        try:
            count, armature, texpack, version = import_gcmesh(
                context, self.filepath, self.auto_textures, self.build_skeleton
            )
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        message = f"Imported {count} GameCube submesh(es), GCNM v{version}"
        if armature:
            message += f" + {len(armature.data.bones)}-bone skinned armature"
        if texpack:
            message += f"; textures from {os.path.basename(texpack)}"
        elif self.auto_textures:
            message += "; matching TexPack was not found"
        self.report({"INFO"}, message)
        return {"FINISHED"}


class SUPERSLAM_OT_ExportGCMESH(bpy.types.Operator, ExportHelper):
    """Export the selected model (custom, ported or imported) as a GameCube .gcmesh + .texpack"""
    bl_idname = "export_mesh.superslam_gcmesh"
    bl_label = "Export GameCube GCMESH"
    bl_options = {"UNDO"}
    filename_ext = ".gcmesh"
    filter_glob: StringProperty(default="*.gcmesh", options={"HIDDEN"})
    template_path: StringProperty(
        name="Retail template", subtype="FILE_PATH", default="",
        description="Retail .gcmesh of the character slot (skeleton/GX settings). "
                    "Defaults to the original file being replaced")
    max_texture_size: EnumProperty(
        name="Max texture size",
        items=(("128", "128", ""), ("256", "256", "Retail-like memory use"), ("512", "512", ""), ("1024", "1024", "")),
        default="256",
        description="GameCube textures are CMPR; retail characters are tiny, keep this small")

    def _objects(self, context):
        out = []
        for obj in context.selected_objects:
            if obj.type == "MESH" and obj not in out:
                out.append(obj)
            elif obj.type == "ARMATURE":
                for child in obj.children:
                    if child.type == "MESH" and child not in out and child.visible_get():
                        out.append(child)
        return out

    def invoke(self, context, event):
        for obj in self._objects(context):
            src = str(obj.get("superslam_gcmesh_source", "") or "")
            if src:
                self.filepath = src
                break
        return super().invoke(context, event)

    def _template(self):
        for candidate in (self.template_path, self.filepath + ".bak", self.filepath):
            if candidate and os.path.isfile(candidate):
                with open(candidate, "rb") as handle:
                    if handle.read(4) == b"GCNM":
                        return candidate
        return ""

    def execute(self, context):
        objects = self._objects(context)
        if not objects:
            self.report({"ERROR"}, "Select the model's meshes or its armature")
            return {"CANCELLED"}
        template = self._template()
        if not template:
            self.report({"ERROR"}, "Choose a retail .gcmesh of the character slot as the template")
            return {"CANCELLED"}
        for obj in objects:
            try:
                obj.update_from_editmode()
            except Exception:
                pass
        try:
            report = export_gcmesh(template, self.filepath, objects, int(self.max_texture_size))
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        for line in report:
            print("[superslam-gc]", line)
            if line.startswith("WARNING: "):
                self.report({"WARNING"}, line[9:])
        self.report({"INFO"}, f"Saved {os.path.basename(self.filepath)} + .texpack: {sum(1 for l in report if ' vertices (' in l)} part(s)")
        return {"FINISHED"}


class SUPERSLAM_PT_GameCube(bpy.types.Panel):
    bl_label = "GameCube Models"
    bl_idname = "SUPERSLAM_PT_gamecube"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "SuperSlam"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        layout.operator(SUPERSLAM_OT_ImportGCMESH.bl_idname, icon="IMPORT")
        layout.operator(SUPERSLAM_OT_ExportGCMESH.bl_idname, icon="EXPORT")
        obj = context.object
        source = ""
        if obj:
            source = str(obj.get("superslam_gcmesh_source", "") or "")
        box = layout.box()
        box.label(text="GameCube GCNM uses the DOL type-6 skin program.", icon="INFO")
        box.label(text="Export writes any model + CMPR .texpack as loose files.")
        if source:
            box.label(text=os.path.basename(source), icon="MESH_DATA")
            texpack = str(obj.get("superslam_gc_texpack", "") or "")
            box.label(text=os.path.basename(texpack) if texpack else "No matching TexPack", icon="TEXTURE")


CLASSES = (
    SUPERSLAM_OT_ImportGCMESH,
    SUPERSLAM_OT_ExportGCMESH,
    SUPERSLAM_PT_GameCube,
)
