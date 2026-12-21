"""DOL-derived GameCube model helpers for Shrek SuperSlam.

This module contains no Blender API code.  The skin-command decoder mirrors the
integer control flow of the GameCube type-6 CPU skin kernel at 0x80194B3C in
main.dol.  Keeping it separate prevents the PC LTIMESH reader/writer from being
quietly "unified" with a completely different console format.
"""

from __future__ import annotations

import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


DOL_FUNCTION_PREFIXES: Dict[int, bytes] = {
    # GCNM fixup / pointer relocation
    0x8019BF00: bytes.fromhex("9421ffe07c0802a6bf41000890010024"),
    # CPU skin dispatcher
    0x801963C4: bytes.fromhex("9421ffc07c0802a6be61000c90010044"),
    # Type-6 Gekko skin kernel
    0x80194B3C: bytes.fromhex("9421ff387c0802a6f2010048f2210050"),
    # GX display-list submission
    0x8018803C: bytes.fromhex("9421ffa07c0802a67d800026bdc10018"),
}


@dataclass(frozen=True)
class SkinDecodeResult:
    weights: Tuple[Tuple[Tuple[int, float], ...], ...]
    integer_weights: Tuple[Tuple[Tuple[int, int], ...], ...]
    generated_vertices: int
    source_records: int
    published_records: int
    command_bytes: int
    weight_bytes: int
    maximum_influences: int


@dataclass(frozen=True)
class DOLVerification:
    path: str
    verified: bool
    matched_functions: Tuple[int, ...]
    missing_functions: Tuple[int, ...]
    reason: str = ""


def _u16(data: bytes, offset: int) -> int:
    if offset < 0 or offset + 2 > len(data):
        raise ValueError(f"GameCube skin stream read outside file at 0x{offset:X}")
    return struct.unpack_from(">H", data, offset)[0]


def _u32(data: bytes, offset: int) -> int:
    if offset < 0 or offset + 4 > len(data):
        raise ValueError(f"GameCube skin stream read outside file at 0x{offset:X}")
    return struct.unpack_from(">I", data, offset)[0]


def _read_byte_pair(data: bytes, offset: int) -> Tuple[int, int]:
    if offset < 0 or offset + 2 > len(data):
        raise ValueError(f"GameCube weight stream read outside file at 0x{offset:X}")
    return data[offset], data[offset + 1]


def decode_type6_skin_weights(data: bytes, vertex_descriptor: int, bone_count: int) -> SkinDecodeResult:
    """Decode the Gekko type-6 skin program used by character GCNM meshes.

    The command semantics are taken from the integer paths of main.dol's
    0x80194B3C kernel.  Commands 4/5 emit rigid vertices; 6/14 emit two-weight
    vertices.  Commands 7/8/9 patch previously emitted vertices with a third or
    fourth influence.  Their four-byte patch records live entirely in the
    weight stream: two weight bytes followed by a big-endian output index.
    """
    if vertex_descriptor <= 0 or vertex_descriptor + 0x40 > len(data):
        raise ValueError("Invalid GameCube vertex descriptor")
    skin_type = _u16(data, vertex_descriptor)
    if skin_type != 6:
        raise ValueError(f"Unsupported GameCube CPU skin type {skin_type}; expected DOL type 6")
    source_records = _u16(data, vertex_descriptor + 2)
    weight_pointer = _u32(data, vertex_descriptor + 8)
    command_pointer = _u32(data, vertex_descriptor + 0x0C)
    published_records = _u32(data, vertex_descriptor + 0x1C)
    if not (0 <= weight_pointer < len(data)) or not (0 <= command_pointer < len(data)):
        raise ValueError("GameCube skin command or weight pointer is outside the GCNM")

    primary = 0
    secondary = 0
    command_cursor = command_pointer
    weight_cursor = weight_pointer
    emitted: List[Dict[int, int]] = []

    def check_bone(index: int) -> None:
        if index < 0 or index >= bone_count:
            raise ValueError(
                f"GameCube skin command references bone {index}, but this mesh publishes {bone_count} matrices"
            )

    for _step in range(1_000_000):
        opcode = _u16(data, command_cursor)
        command_cursor += 2
        if opcode == 10:
            break
        if opcode == 1 or opcode == 0:
            packed = _u16(data, command_cursor)
            command_cursor += 2
            primary = (packed >> 8) & 0xFF
            secondary = packed & 0xFF
            check_bone(primary)
            check_bone(secondary)
            continue
        if opcode == 2:
            primary = _u16(data, command_cursor) & 0xFF
            command_cursor += 2
            check_bone(primary)
            continue
        if opcode == 3:
            secondary = _u16(data, command_cursor) & 0xFF
            command_cursor += 2
            check_bone(secondary)
            continue
        if opcode in (4, 5, 6, 14):
            count = _u16(data, command_cursor)
            command_cursor += 2
            if count > 1_000_000:
                raise ValueError(f"Implausible GameCube skin run length {count}")
            for _ in range(count):
                if opcode == 4:
                    item = {primary: 256}
                elif opcode == 5:
                    item = {secondary: 256}
                else:
                    first, second = _read_byte_pair(data, weight_cursor)
                    weight_cursor += 2
                    item: Dict[int, int] = {}
                    if first:
                        item[primary] = item.get(primary, 0) + first
                    if second:
                        item[secondary] = item.get(secondary, 0) + second
                emitted.append(item)
            continue
        if opcode in (7, 8, 9):
            count = _u16(data, command_cursor)
            command_cursor += 2
            if count > 1_000_000:
                raise ValueError(f"Implausible GameCube skin patch count {count}")
            for _ in range(count):
                first, second = _read_byte_pair(data, weight_cursor)
                reference = _u16(data, weight_cursor + 2)
                weight_cursor += 4
                if reference >= len(emitted):
                    raise ValueError(
                        f"GameCube skin patch references output {reference}, but only {len(emitted)} vertices exist"
                    )
                # The type-6 kernel uses the opposite matrix ordering for its
                # command-7 patch path.  Commands 8/9 keep the ordinary order.
                if opcode == 7:
                    first_bone, second_bone = secondary, primary
                else:
                    first_bone, second_bone = primary, secondary
                item = emitted[reference]
                if first:
                    item[first_bone] = item.get(first_bone, 0) + first
                if second:
                    item[second_bone] = item.get(second_bone, 0) + second
            continue
        if opcode in (11, 12, 15):
            # Source-cache / quantization controls.  They alter the kernel's
            # stream pointers but do not change logical bone weights.
            _u16(data, command_cursor)
            command_cursor += 2
            continue
        if opcode == 13:
            # Cache-bank rotation; no operand and no logical weight change.
            continue
        raise ValueError(
            f"Unsupported GameCube type-6 skin opcode {opcode} at 0x{command_cursor - 2:X}"
        )
    else:
        raise ValueError("GameCube skin command stream has no terminator")

    integer_rows: List[Tuple[Tuple[int, int], ...]] = []
    float_rows: List[Tuple[Tuple[int, float], ...]] = []
    maximum = 0
    for vertex_index, item in enumerate(emitted):
        compact = tuple(sorted((bone, weight) for bone, weight in item.items() if weight))
        total = sum(weight for _bone, weight in compact)
        if total != 256:
            raise ValueError(
                f"GameCube skin vertex {vertex_index} totals {total}/256 after DOL command decoding"
            )
        if len(compact) > 4:
            raise ValueError(
                f"GameCube skin vertex {vertex_index} has {len(compact)} influences; DOL type 6 allows four"
            )
        maximum = max(maximum, len(compact))
        integer_rows.append(compact)
        float_rows.append(tuple((bone, weight / 256.0) for bone, weight in compact))

    return SkinDecodeResult(
        weights=tuple(float_rows),
        integer_weights=tuple(integer_rows),
        generated_vertices=len(emitted),
        source_records=source_records,
        published_records=published_records,
        command_bytes=command_cursor - command_pointer,
        weight_bytes=weight_cursor - weight_pointer,
        maximum_influences=maximum,
    )


def _clean_upload_suffix(stem: str) -> str:
    return re.sub(r"\(\d+\)$", "", stem).strip()


def find_main_dol(source_path: str, maximum_parent_levels: int = 6) -> str:
    """Locate main.dol beside the asset or in a nearby extracted-game parent."""
    source = Path(source_path).resolve()
    folders = [source.parent]
    current = source.parent
    for _ in range(max(0, maximum_parent_levels)):
        parent = current.parent
        if parent == current:
            break
        folders.append(parent)
        current = parent
    pattern = re.compile(r"^main(?:\(\d+\))?\.dol$", re.I)
    for folder in folders:
        exact = folder / "main.dol"
        if exact.is_file():
            return str(exact)
        try:
            matches = sorted(
                (entry for entry in folder.iterdir() if entry.is_file() and pattern.match(entry.name)),
                key=lambda item: item.name.casefold(),
            )
        except OSError:
            matches = []
        if matches:
            return str(matches[0])
    return ""


def _dol_sections(data: bytes) -> List[Tuple[int, int, int]]:
    if len(data) < 0x100:
        return []
    text_offsets = struct.unpack_from(">7I", data, 0)
    data_offsets = struct.unpack_from(">11I", data, 0x1C)
    text_addresses = struct.unpack_from(">7I", data, 0x48)
    data_addresses = struct.unpack_from(">11I", data, 0x64)
    text_sizes = struct.unpack_from(">7I", data, 0x90)
    data_sizes = struct.unpack_from(">11I", data, 0xAC)
    sections: List[Tuple[int, int, int]] = []
    for offset, address, size in zip(text_offsets, text_addresses, text_sizes):
        if size and offset + size <= len(data):
            sections.append((address, address + size, offset))
    for offset, address, size in zip(data_offsets, data_addresses, data_sizes):
        if size and offset + size <= len(data):
            sections.append((address, address + size, offset))
    return sections


def _dol_read(data: bytes, sections: Sequence[Tuple[int, int, int]], address: int, size: int) -> bytes:
    for start, end, file_offset in sections:
        if start <= address and address + size <= end:
            local = file_offset + address - start
            return data[local:local + size]
    return b""


def verify_main_dol(path: str) -> DOLVerification:
    if not path:
        return DOLVerification("", False, (), tuple(DOL_FUNCTION_PREFIXES), "main.dol not found")
    try:
        data = Path(path).read_bytes()
    except OSError as exc:
        return DOLVerification(path, False, (), tuple(DOL_FUNCTION_PREFIXES), str(exc))
    sections = _dol_sections(data)
    if not sections:
        return DOLVerification(path, False, (), tuple(DOL_FUNCTION_PREFIXES), "invalid DOL section table")
    matched: List[int] = []
    missing: List[int] = []
    for address, prefix in DOL_FUNCTION_PREFIXES.items():
        if _dol_read(data, sections, address, len(prefix)) == prefix:
            matched.append(address)
        else:
            missing.append(address)
    reason = "" if not missing else "one or more Shrek SuperSlam model functions did not match"
    return DOLVerification(
        os.path.abspath(path), not missing, tuple(matched), tuple(missing), reason
    )
