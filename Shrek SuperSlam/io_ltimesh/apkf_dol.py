"""DOL-native APKF model relocation and parsing.

This module intentionally contains no Blender API code.  It executes the APKF
pointer-fixup routine from the matching GameCube DOL, then exposes the relocated
MESH/SKEL data as ordinary Python records.  The existing PC LTIMESH,
GameCube GCNM and PS2M readers are not shared with this format.
"""
from __future__ import annotations

import os
import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple


APKF_MAGIC = b"APKF"
APKF_VERSION = 0x0104
APKF_LOADER = 0x802816C8
DOL_R2 = 0x8076FAE0
DOL_R13 = 0x8076B6C0
FILE_BASE = 0x81800000
STACK_BASE = 0x81600000
DUMMY_BASE = 0x81700000
RETURN_SENTINEL = 0x81701000
DOL_MAP_BASE = 0x80000000
DOL_MAP_SIZE = 0x03000000


@dataclass(frozen=True)
class APKFMaterial:
    index: int
    record_offset: int
    name: str
    shader: str


@dataclass(frozen=True)
class APKFPrimitive:
    command: int
    corners: Tuple[Tuple[int, int, int], ...]


@dataclass(frozen=True)
class APKFSubmesh:
    mesh_name: str
    index: int
    record_offset: int
    material_index: int
    material_record_offset: int
    positions: Tuple[Tuple[float, float, float], ...]
    normals: Tuple[Tuple[float, float, float], ...]
    uvs: Tuple[Tuple[float, float], ...]
    primitives: Tuple[APKFPrimitive, ...]
    weights: Tuple[Tuple[Tuple[int, float], ...], ...]


@dataclass(frozen=True)
class APKFBone:
    index: int
    name: str
    parent: int
    inverse_bind_row: Tuple[float, ...]
    bind_row: Tuple[float, ...]


@dataclass(frozen=True)
class APKFModel:
    source_path: str
    dol_path: str
    mesh_name: str
    materials: Tuple[APKFMaterial, ...]
    submeshes: Tuple[APKFSubmesh, ...]
    bones: Tuple[APKFBone, ...]
    version: int
    loader_address: int


_U16 = struct.Struct(">H")
_S16 = struct.Struct(">h")
_U32 = struct.Struct(">I")
_S32 = struct.Struct(">i")
_F32 = struct.Struct(">f")


def _u16(data: bytes, offset: int) -> int:
    return _U16.unpack_from(data, offset)[0]


def _u32(data: bytes, offset: int) -> int:
    return _U32.unpack_from(data, offset)[0]


def _s32(data: bytes, offset: int) -> int:
    return _S32.unpack_from(data, offset)[0]


def _f32(data: bytes, offset: int) -> float:
    return _F32.unpack_from(data, offset)[0]


def _clean_upload_suffix(stem: str) -> str:
    return re.sub(r"\(\d+\)$", "", stem).strip()


def find_shrekmini_dol(source_path: str, maximum_parent_levels: int = 5) -> str:
    source = Path(source_path).resolve()
    folders = [source.parent]
    current = source.parent
    for _ in range(maximum_parent_levels):
        parent = current.parent
        if parent == current:
            break
        folders.append(parent)
        current = parent
    preferred = re.compile(r"^(?:shrekmini|main)(?:\(\d+\))?\.dol$", re.I)
    for folder in folders:
        try:
            entries = sorted((p for p in folder.iterdir() if p.is_file()), key=lambda p: p.name.casefold())
        except OSError:
            continue
        matches = [p for p in entries if preferred.match(p.name)]
        if matches:
            return str(matches[0])
        generic = [p for p in entries if p.suffix.casefold() == ".dol"]
        if len(generic) == 1:
            return str(generic[0])
    return ""


def _dol_sections(data: bytes) -> List[Tuple[int, int, int]]:
    if len(data) < 0x100:
        raise ValueError("The selected APKF companion is not a valid DOL")
    text_offsets = struct.unpack_from(">7I", data, 0)
    data_offsets = struct.unpack_from(">11I", data, 0x1C)
    text_addresses = struct.unpack_from(">7I", data, 0x48)
    data_addresses = struct.unpack_from(">11I", data, 0x64)
    text_sizes = struct.unpack_from(">7I", data, 0x90)
    data_sizes = struct.unpack_from(">11I", data, 0xAC)
    result: List[Tuple[int, int, int]] = []
    for offset, address, size in zip(text_offsets, text_addresses, text_sizes):
        if size and offset + size <= len(data):
            result.append((address, offset, size))
    for offset, address, size in zip(data_offsets, data_addresses, data_sizes):
        if size and offset + size <= len(data):
            result.append((address, offset, size))
    if not result:
        raise ValueError("The selected DOL has no mappable sections")
    return result


def _prepare_unicorn():
    """Load the add-on's private Unicorn runtime lazily.

    Keeping this lazy means the whole Blender add-on still registers even when a
    user never imports an APKF model or has a damaged runtime installation.
    """
    global _DLL_DIR_HANDLE
    package_dir = os.path.dirname(__file__)
    vendor = os.path.abspath(os.path.join(package_dir, "vendor"))
    if os.name == "nt":
        dll_dir = os.path.join(vendor, "unicorn", "lib")
        dll_path = os.path.join(dll_dir, "unicorn.dll")
        if not os.path.isfile(dll_path):
            raise ImportError(f"Bundled Unicorn DLL is missing: {dll_path}")
        try:
            if hasattr(os, "add_dll_directory"):
                _DLL_DIR_HANDLE = os.add_dll_directory(dll_dir)
        except OSError:
            _DLL_DIR_HANDLE = None
    if vendor not in sys.path:
        sys.path.insert(0, vendor)
    existing = sys.modules.get("unicorn")
    existing_file = os.path.abspath(getattr(existing, "__file__", "") or "") if existing else ""
    if existing and not os.path.normcase(existing_file).startswith(os.path.normcase(vendor + os.sep)):
        for module_name in tuple(sys.modules):
            if module_name == "unicorn" or module_name.startswith("unicorn."):
                sys.modules.pop(module_name, None)
    try:
        from unicorn import (
            Uc, UcError, UC_ARCH_PPC, UC_MODE_32, UC_MODE_BIG_ENDIAN, UC_HOOK_CODE,
        )
        from unicorn import ppc_const
    except Exception as exc:
        raise ImportError("The bundled Unicorn runtime cannot emulate PowerPC") from exc
    return Uc, UcError, UC_ARCH_PPC, UC_MODE_32, UC_MODE_BIG_ENDIAN, UC_HOOK_CODE, ppc_const


_DLL_DIR_HANDLE = None


def relocate_apkf_with_dol(apkf_path: str, dol_path: str) -> bytes:
    apkf = Path(apkf_path).read_bytes()
    dol = Path(dol_path).read_bytes()
    if len(apkf) < 0x20 or apkf[:4] != APKF_MAGIC:
        raise ValueError("The selected file is not an APKF archive")
    version = struct.unpack_from("<H", apkf, 4)[0]
    if version != APKF_VERSION:
        raise ValueError(f"Unsupported APKF version 0x{version:04X}; expected 0x{APKF_VERSION:04X}")

    (Uc, UcError, arch, mode32, modebe, hook_code, ppc) = _prepare_unicorn()
    uc = Uc(arch, mode32 | modebe)
    uc.mem_map(DOL_MAP_BASE, DOL_MAP_SIZE)
    for address, file_offset, size in _dol_sections(dol):
        uc.mem_write(address, dol[file_offset:file_offset + size])
    uc.mem_write(FILE_BASE, apkf)
    uc.mem_write(DUMMY_BASE, b"\0" * 0x1000)
    # The native loader optionally dispatches type-specific callbacks through a
    # global registry.  Relocation itself is generic, so install a deliberately
    # non-matching registry and let the MESH/SKEL parser below consume the fixed
    # pointers without executing unrelated game initialization.
    uc.mem_write(DOL_R13 - 0x41A8, struct.pack(">I", DUMMY_BASE))
    uc.mem_write(DOL_R13 - 0x41AC, struct.pack(">I", 0))
    uc.mem_write(DOL_R13 - 0x41A4, struct.pack(">I", 0))
    for index in range(8):
        uc.mem_write(DUMMY_BASE + index * 0x20, struct.pack(">8I", 0x11111111 + index, 0, 0, 0, 0, 0, 0, 0))
    uc.mem_write(RETURN_SENTINEL, b"\x60\x00\x00\x00")
    uc.reg_write(ppc.UC_PPC_REG_1, STACK_BASE + 0xF000)
    uc.reg_write(ppc.UC_PPC_REG_2, DOL_R2)
    uc.reg_write(ppc.UC_PPC_REG_13, DOL_R13)
    uc.reg_write(ppc.UC_PPC_REG_3, FILE_BASE)
    uc.reg_write(ppc.UC_PPC_REG_LR, RETURN_SENTINEL)
    returned = False

    def stop_at_return(engine, address, _size, _user):
        nonlocal returned
        if address == RETURN_SENTINEL:
            returned = True
            engine.emu_stop()

    uc.hook_add(hook_code, stop_at_return, begin=RETURN_SENTINEL, end=RETURN_SENTINEL)
    try:
        uc.emu_start(APKF_LOADER, RETURN_SENTINEL + 4, count=2_000_000)
    except UcError as exc:
        pc = uc.reg_read(ppc.UC_PPC_REG_PC)
        raise ValueError(f"The DOL APKF loader failed at 0x{pc:08X}: {exc}") from exc
    result = uc.reg_read(ppc.UC_PPC_REG_3)
    if not returned or result != FILE_BASE + 8:
        raise ValueError("The DOL rejected this APKF archive or uses a different loader profile")
    return bytes(uc.mem_read(FILE_BASE, len(apkf)))


def _pointer_offset(data: bytes, pointer: int) -> int:
    offset = int(pointer) - FILE_BASE
    if offset < 0 or offset >= len(data):
        raise ValueError(f"APKF pointer 0x{pointer:08X} is outside the relocated archive")
    return offset


def _string_from_pointer(data: bytes, pointer: int, limit: int = 256) -> str:
    if not pointer:
        return ""
    offset = _pointer_offset(data, pointer)
    if offset + 4 >= len(data):
        return ""
    return data[offset + 4:offset + 4 + limit].split(b"\0", 1)[0].decode("ascii", "replace")


def _matrix_inverse_row(values: Sequence[float]) -> Tuple[float, ...]:
    # Small Gauss-Jordan inverse to keep the non-Blender parser dependency-free.
    matrix = [[float(values[r * 4 + c]) for c in range(4)] for r in range(4)]
    aug = [row[:] + [1.0 if r == c else 0.0 for c in range(4)] for r, row in enumerate(matrix)]
    for col in range(4):
        pivot = max(range(col, 4), key=lambda row: abs(aug[row][col]))
        if abs(aug[pivot][col]) < 1.0e-12:
            raise ValueError("APKF skeleton contains a singular inverse-bind matrix")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        divisor = aug[col][col]
        aug[col] = [value / divisor for value in aug[col]]
        for row in range(4):
            if row == col:
                continue
            factor = aug[row][col]
            if factor:
                aug[row] = [a - factor * b for a, b in zip(aug[row], aug[col])]
    return tuple(aug[r][4 + c] for r in range(4) for c in range(4))


def _find_mesh_roots(data: bytes) -> List[int]:
    roots: List[int] = []
    for offset in range(8, max(8, len(data) - 0x20), 4):
        pointer = _u32(data, offset)
        try:
            name = _string_from_pointer(data, pointer)
        except Exception:
            continue
        if not name.casefold().startswith("skin_"):
            continue
        count = _u32(data, offset + 8)
        if not (0 < count <= 256):
            continue
        try:
            entries = _pointer_offset(data, _u32(data, offset + 0x0C))
            skeleton = _pointer_offset(data, _u32(data, offset + 0x10))
        except Exception:
            continue
        if entries + count * 8 > len(data) or skeleton + 0x10 > len(data):
            continue
        valid = True
        for index in range(count):
            try:
                record = _pointer_offset(data, _u32(data, entries + index * 8 + 4))
            except Exception:
                valid = False
                break
            if record + 0x108 > len(data):
                valid = False
                break
        if valid:
            roots.append(offset)
    return sorted(set(roots))


def _parse_primitives(data: bytes, offset: int, size: int, vertex_count: int) -> Tuple[Tuple[APKFPrimitive, ...], int]:
    end = offset + size
    if offset < 0 or size <= 0 or end > len(data):
        raise ValueError("APKF GX display list is outside the archive")
    cursor = offset
    output: List[APKFPrimitive] = []
    maximum_uv = -1
    valid_commands = {0x80, 0x90, 0x98, 0xA0}
    while cursor < end:
        command = data[cursor]
        cursor += 1
        if command == 0:
            continue
        if command not in valid_commands:
            raise ValueError(f"Unsupported APKF GX command 0x{command:02X} at 0x{cursor - 1:X}")
        if cursor + 2 > end:
            raise ValueError("Truncated APKF GX primitive count")
        count = _u16(data, cursor)
        cursor += 2
        byte_count = count * 6
        if cursor + byte_count > end:
            raise ValueError("Truncated APKF GX corner stream")
        corners: List[Tuple[int, int, int]] = []
        for _ in range(count):
            position = _u16(data, cursor)
            normal = _u16(data, cursor + 2)
            uv = _u16(data, cursor + 4)
            cursor += 6
            if position >= vertex_count or normal >= vertex_count:
                raise ValueError(
                    f"APKF display list indexes vertex {max(position, normal)}, but only {vertex_count} are published"
                )
            maximum_uv = max(maximum_uv, uv)
            corners.append((position, normal, uv))
        output.append(APKFPrimitive(command, tuple(corners)))
    return tuple(output), maximum_uv + 1


def _parse_skeleton(data: bytes, skeleton_offset: int) -> Tuple[APKFBone, ...]:
    count = _u32(data, skeleton_offset + 4)
    records = _pointer_offset(data, _u32(data, skeleton_offset + 8))
    if not (0 < count <= 1024) or records + count * 0x90 > len(data):
        raise ValueError("Corrupt APKF SKEL record table")
    bones: List[APKFBone] = []
    for index in range(count):
        offset = records + index * 0x90
        name = _string_from_pointer(data, _u32(data, offset + 0x80)) or f"bone_{index:03d}"
        parent = _s32(data, offset + 0x84)
        if parent >= index or parent < -1:
            raise ValueError(f"APKF bone {index} has invalid parent {parent}")
        inv = [0.0] * 16
        inv[15] = 1.0
        for row, base in enumerate((0x40, 0x50, 0x60)):
            for col in range(3):
                inv[row * 4 + col] = _f32(data, offset + base + col * 4)
        for col in range(3):
            inv[12 + col] = _f32(data, offset + 0x70 + col * 4)
        bind = _matrix_inverse_row(inv)
        bones.append(APKFBone(index, name, parent, tuple(inv), bind))
    return tuple(bones)


def _parse_weights(data: bytes, weight_offset: int, bone_offset: int,
                   vertex_count: int, bone_count: int) -> Tuple[Tuple[Tuple[int, float], ...], ...]:
    if weight_offset + vertex_count * 4 > len(data) or bone_offset + vertex_count * 5 > len(data):
        raise ValueError("APKF skin streams are truncated")
    rows: List[Tuple[Tuple[int, float], ...]] = []
    for vertex in range(vertex_count):
        raw_weights = data[weight_offset + vertex * 4:weight_offset + vertex * 4 + 4]
        record = data[bone_offset + vertex * 5:bone_offset + vertex * 5 + 5]
        influence_count = min(4, record[0])
        if influence_count == 0:
            influence_count = sum(1 for value in raw_weights if value)
        pairs = []
        for slot in range(influence_count):
            weight = raw_weights[slot]
            bone = record[1 + slot]
            if not weight:
                continue
            if bone >= bone_count:
                raise ValueError(f"APKF vertex {vertex} references missing bone {bone}")
            pairs.append((bone, weight))
        total = sum(weight for _bone, weight in pairs)
        if not pairs:
            pairs = [(0, 255)]
            total = 255
        rows.append(tuple((bone, weight / float(total)) for bone, weight in pairs))
    return tuple(rows)


def parse_apkf_model(apkf_path: str, dol_path: str = "") -> APKFModel:
    source = os.path.abspath(os.fspath(apkf_path))
    dol = os.path.abspath(os.fspath(dol_path or find_shrekmini_dol(source)))
    if not dol or not os.path.isfile(dol):
        raise ValueError("A matching shrekmini.dol is required beside the APKF model")
    data = relocate_apkf_with_dol(source, dol)
    roots = _find_mesh_roots(data)
    if not roots:
        raise ValueError("The relocated APKF contains no supported MESH v2 root")

    all_records: List[Tuple[str, int, int]] = []
    skeleton_offset = None
    mesh_name = ""
    for root in roots:
        name = _string_from_pointer(data, _u32(data, root))
        count = _u32(data, root + 8)
        entries = _pointer_offset(data, _u32(data, root + 0x0C))
        root_skeleton = _pointer_offset(data, _u32(data, root + 0x10))
        if skeleton_offset is None:
            skeleton_offset = root_skeleton
        mesh_name = mesh_name or name
        for index in range(count):
            record = _pointer_offset(data, _u32(data, entries + index * 8 + 4))
            all_records.append((name, index, record))
    assert skeleton_offset is not None
    bones = _parse_skeleton(data, skeleton_offset)

    material_offsets = sorted({
        _pointer_offset(data, _u32(data, record + 0x34))
        for _name, _index, record in all_records
    })
    material_map = {offset: index for index, offset in enumerate(material_offsets)}
    materials: List[APKFMaterial] = []
    for index, offset in enumerate(material_offsets):
        materials.append(APKFMaterial(
            index=index,
            record_offset=offset,
            name=_string_from_pointer(data, _u32(data, offset)) or f"material_{index:02d}",
            shader=_string_from_pointer(data, _u32(data, offset + 4)),
        ))

    submeshes: List[APKFSubmesh] = []
    for group_name, sub_index, record in all_records:
        vertex_count = _u32(data, record + 0x40) & 0xFFFF
        if not (0 < vertex_count <= 1_000_000):
            raise ValueError(f"{group_name}[{sub_index}] has invalid vertex count {vertex_count}")
        position_offset = _pointer_offset(data, _u32(data, record + 0x44))
        weight_offset = _pointer_offset(data, _u32(data, record + 0x48))
        bone_offset = _pointer_offset(data, _u32(data, record + 0x4C))
        uv_offset = _pointer_offset(data, _u32(data, record + 0x7C))
        display_offset = _pointer_offset(data, _u32(data, record + 0xD8))
        display_size = _u32(data, record + 0xDC)
        material_offset = _pointer_offset(data, _u32(data, record + 0x34))
        if position_offset + vertex_count * 24 > len(data):
            raise ValueError(f"{group_name}[{sub_index}] vertex stream is truncated")
        positions = []
        normals = []
        for vertex in range(vertex_count):
            base = position_offset + vertex * 24
            positions.append(tuple(_f32(data, base + component * 4) for component in range(3)))
            normals.append(tuple(_f32(data, base + 12 + component * 4) for component in range(3)))
        primitives, uv_count = _parse_primitives(data, display_offset, display_size, vertex_count)
        if uv_offset + uv_count * 4 > len(data):
            raise ValueError(f"{group_name}[{sub_index}] UV stream is truncated")
        uvs = tuple((_u16(data, uv_offset + index * 4) / 512.0,
                     _u16(data, uv_offset + index * 4 + 2) / 512.0)
                    for index in range(uv_count))
        weights = _parse_weights(data, weight_offset, bone_offset, vertex_count, len(bones))
        submeshes.append(APKFSubmesh(
            mesh_name=group_name,
            index=sub_index,
            record_offset=record,
            material_index=material_map[material_offset],
            material_record_offset=material_offset,
            positions=tuple(positions),
            normals=tuple(normals),
            uvs=uvs,
            primitives=primitives,
            weights=weights,
        ))
    return APKFModel(
        source_path=source,
        dol_path=dol,
        mesh_name=mesh_name or Path(source).stem,
        materials=tuple(materials),
        submeshes=tuple(submeshes),
        bones=bones,
        version=APKF_VERSION,
        loader_address=APKF_LOADER,
    )


def primitive_triangles(primitive: APKFPrimitive):
    corners = primitive.corners
    if primitive.command == 0x90:
        for index in range(0, len(corners) - 2, 3):
            yield corners[index], corners[index + 1], corners[index + 2]
    elif primitive.command == 0x98:
        for index in range(2, len(corners)):
            triangle = ((corners[index - 2], corners[index - 1], corners[index])
                        if not (index & 1)
                        else (corners[index - 1], corners[index - 2], corners[index]))
            if len({triangle[0][0], triangle[1][0], triangle[2][0]}) == 3:
                yield triangle
    elif primitive.command == 0xA0:
        for index in range(2, len(corners)):
            yield corners[0], corners[index - 1], corners[index]
    elif primitive.command == 0x80:
        for index in range(0, len(corners) - 3, 4):
            yield corners[index], corners[index + 1], corners[index + 2]
            yield corners[index], corners[index + 2], corners[index + 3]
