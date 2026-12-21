from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
import hashlib
import math
import re
import struct
from typing import Iterable

CAT_ALIGNMENT = 0x800
CAT_ENTRY_SIZE = 0x34
CAT_NAME_SIZE = 0x20
NO_TEXTURE = 0xFFFFFFFF


class LevelFormatError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class AliasLevelPaths:
    scene_wld: Path
    virtual_cat: Path
    structure_cat: Path
    payload_cat: Path
    dynamic_wld: Path


def resolve_alias_level_paths(scene_wld: str | Path) -> AliasLevelPaths:
    """Resolve the files exactly as alias.exe does for a main-scene WLD.

    alias.exe constructs <base>_s.wld and the virtual <base>_s.cat path.
    Its CAT loader then inserts _s and _p before .cat, opening
    <base>_s_s.cat and <base>_s_p.cat. The dynamic file is <base>_d.wld.
    """
    scene = Path(scene_wld)
    lower = scene.name.lower()
    if not lower.endswith("_s.wld"):
        raise LevelFormatError("select the main level WLD ending in _s.wld")
    stem = scene.name[:-4]
    base = stem[:-2]
    return AliasLevelPaths(
        scene_wld=scene,
        virtual_cat=scene.with_suffix(".cat"),
        structure_cat=scene.with_name(stem + "_s.cat"),
        payload_cat=scene.with_name(stem + "_p.cat"),
        dynamic_wld=scene.with_name(base + "_d.wld"),
    )


def align(value: int, alignment: int = CAT_ALIGNMENT) -> int:
    if alignment <= 0:
        raise ValueError("alignment must be positive")
    return (value + alignment - 1) // alignment * alignment


@dataclass(slots=True)
class CatEntry:
    index: int
    name: str
    name_raw: bytes
    unknown: bytes
    payload: bytes
    original_offset: int


class CatArchive:
    def __init__(self, path: str | Path, data: bytes | None = None) -> None:
        self.path = Path(path)
        self.data = self.path.read_bytes() if data is None else bytes(data)
        self.prefix = b""
        self.entries: list[CatEntry] = []
        self._parse()

    def _parse(self) -> None:
        data = self.data
        if len(data) < 0x10:
            raise LevelFormatError("CAT file is smaller than its header")
        count = struct.unpack_from("<I", data, 0)[0]
        if count > 4096:
            raise LevelFormatError(f"implausible CAT entry count: {count}")
        table_end = 0x10 + count * CAT_ENTRY_SIZE
        if table_end > len(data):
            raise LevelFormatError("CAT entry table lies outside the file")
        self.prefix = data[:0x10]
        last_nonempty_end = 0
        for index in range(count):
            record = 0x10 + index * CAT_ENTRY_SIZE
            name_raw = data[record : record + CAT_NAME_SIZE]
            raw_name = name_raw.split(b"\0", 1)[0]
            try:
                name = raw_name.decode("ascii")
            except UnicodeDecodeError as exc:
                raise LevelFormatError(f"CAT entry {index} has a non-ASCII name") from exc
            offset, size = struct.unpack_from("<II", data, record + 0x20)
            unknown = data[record + 0x28 : record + 0x34]
            if offset > len(data) or size > len(data) - offset:
                raise LevelFormatError(f"CAT entry {index} ({name}) lies outside the file")
            # Original and previously rebuilt CAT files are not guaranteed to keep
            # every payload on a 0x800 boundary. The table offset is authoritative;
            # reject only out-of-bounds or overlapping ranges. Newly written CATs are
            # still aligned to 0x800 for compatibility with the retail archives.
            if size and offset < last_nonempty_end:
                raise LevelFormatError(f"CAT entry {index} ({name}) overlaps a previous payload")
            if size:
                last_nonempty_end = offset + size
            self.entries.append(CatEntry(index, name, name_raw, unknown, data[offset : offset + size], offset))

    def entry(self, name: str) -> CatEntry:
        lowered = name.lower()
        for entry in self.entries:
            if entry.name.lower() == lowered:
                return entry
        raise KeyError(name)

    def to_bytes(self) -> bytes:
        table_end = 0x10 + len(self.entries) * CAT_ENTRY_SIZE
        cursor = align(table_end)
        output = bytearray(cursor)
        output[:0x10] = self.prefix
        struct.pack_into("<I", output, 0, len(self.entries))
        for index, entry in enumerate(self.entries):
            record = 0x10 + index * CAT_ENTRY_SIZE
            output[record : record + CAT_NAME_SIZE] = entry.name_raw
            struct.pack_into("<II", output, record + 0x20, cursor, len(entry.payload))
            output[record + 0x28 : record + 0x34] = entry.unknown
            if entry.payload:
                end = cursor + len(entry.payload)
                if len(output) < end:
                    output.extend(b"\0" * (end - len(output)))
                output[cursor:end] = entry.payload
                cursor = align(end)
                if len(output) < cursor:
                    output.extend(b"\0" * (cursor - len(output)))
        return bytes(output)


@dataclass(slots=True)
class DdsInfo:
    width: int
    height: int
    label: str
    alias_format: int
    pixel_flags: int


def read_dds_info(data: bytes) -> DdsInfo:
    if len(data) < 128 or data[:4] != b"DDS ":
        raise LevelFormatError("texture payload is not a complete DDS file")
    if struct.unpack_from("<I", data, 4)[0] != 124 or struct.unpack_from("<I", data, 76)[0] != 32:
        raise LevelFormatError("unsupported DDS header")
    height = struct.unpack_from("<I", data, 12)[0]
    width = struct.unpack_from("<I", data, 16)[0]
    flags = struct.unpack_from("<I", data, 80)[0]
    fourcc = data[84:88]
    if not width or not height:
        raise LevelFormatError("DDS dimensions are zero")
    if fourcc in (b"DXT1", b"DXT3"):
        return DdsInfo(width, height, fourcc.decode("ascii"), struct.unpack("<I", fourcc)[0], flags)
    if fourcc == b"\0\0\0\0" and (flags & 0x41) == 0x41:
        bit_count, red, green, blue, alpha = struct.unpack_from("<5I", data, 88)
        if (bit_count, red, green, blue, alpha) == (
            32,
            0x00FF0000,
            0x0000FF00,
            0x000000FF,
            0xFF000000,
        ):
            return DdsInfo(width, height, "ARGB32", 0x15, flags)
    raise LevelFormatError(f"unsupported DDS pixel format: flags=0x{flags:X}, fourcc={fourcc!r}")


def normalize_dds(data: bytes) -> bytes:
    info = read_dds_info(data)
    corrected = bytearray(data)
    if info.label == "DXT3" and info.pixel_flags != 0x5:
        struct.pack_into("<I", corrected, 80, 0x5)
    return bytes(corrected)


@dataclass(slots=True)
class LevelTexture:
    index: int
    name: str
    object_offset: int
    flags: int = 0
    format: int = 0
    width: int = 0
    height: int = 0
    size: int = 0
    payload_offset: int = 0
    dds: bytes = b""
    kind: str = "DDS"
    frames: tuple[tuple[int, int], ...] = ()

    @property
    def format_label(self) -> str:
        if self.kind == "IFL":
            return "IFL"
        return read_dds_info(self.dds).label


D3D_DECL_TYPE_SIZES = {
    0: 4,   # FLOAT1
    1: 8,   # FLOAT2
    2: 12,  # FLOAT3
    3: 16,  # FLOAT4
    4: 4,   # D3DCOLOR
    5: 4,   # UBYTE4
    6: 4,   # SHORT2
    7: 8,   # SHORT4
    8: 4,   # UBYTE4N
    9: 4,   # SHORT2N
    10: 8,  # SHORT4N
    11: 4,  # USHORT2N
    12: 8,  # USHORT4N
    13: 4,  # UDEC3
    14: 4,  # DEC3N
    15: 4,  # FLOAT16_2
    16: 8,  # FLOAT16_4
}


@dataclass(slots=True)
class VertexElement:
    stream: int
    offset: int
    data_type: int
    method: int
    usage: int
    usage_index: int

    @property
    def size(self) -> int:
        if self.data_type not in D3D_DECL_TYPE_SIZES:
            raise LevelFormatError(f"unsupported D3D vertex declaration type {self.data_type}")
        return D3D_DECL_TYPE_SIZES[self.data_type]


@dataclass(slots=True)
class LevelSurface:
    index: int
    record_offset: int
    flags: int
    render_class: int
    primitive_type: int
    primitive_count: int
    index_count: int
    start_index: int
    parameters: tuple[float, float, float, float, float]
    texture_indices: tuple[int, int, int, int]

    @property
    def rgb_specular(self) -> tuple[float, float, float]:
        return self.parameters[:3]


@dataclass(slots=True)
class LevelTransform:
    index: int
    record_offset: int
    basis_row_major: tuple[float, ...]
    translation: tuple[float, float, float]


@dataclass(slots=True)
class LevelMesh:
    index: int
    name: str
    record_offset: int
    vertex_count: int
    index_count: int
    vertex_payload_offset: int
    vertex_stride: int
    vertex_elements: list[VertexElement]
    surfaces: list[LevelSurface]
    indices: list[int]
    transform: LevelTransform

    def element(self, usage: int, usage_index: int = 0) -> VertexElement | None:
        return next(
            (entry for entry in self.vertex_elements if entry.usage == usage and entry.usage_index == usage_index),
            None,
        )

    def triangles_with_materials(self) -> tuple[list[tuple[int, int, int]], list[int]]:
        triangles: list[tuple[int, int, int]] = []
        materials: list[int] = []
        for surface in self.surfaces:
            start = surface.start_index
            end = start + surface.index_count
            if start < 0 or end > len(self.indices):
                raise LevelFormatError(f"{self.name}: surface index range lies outside its index buffer")
            section = self.indices[start:end]
            surface_triangles = primitive_triangles(section, surface.primitive_type)
            triangles.extend(surface_triangles)
            materials.extend([surface.index] * len(surface_triangles))
        return triangles, materials


@dataclass(slots=True)
class RebuiltLevelSurface:
    flags: int
    render_class: int
    parameters: tuple[float, float, float, float, float]
    texture_indices: tuple[int, int, int, int]
    indices: list[int]
    primitive_type: int = 4


@dataclass(slots=True)
class LevelMeshReplacement:
    name: str
    vertex_records: list[bytes]
    surfaces: list[RebuiltLevelSurface]


@dataclass(slots=True)
class LevelMeshAddition:
    template: LevelMesh
    name: str
    vertex_records: list[bytes]
    surfaces: list[RebuiltLevelSurface]
    basis_row_major: tuple[float, ...]
    translation: tuple[float, float, float]


@dataclass(slots=True)
class StaticCollisionGroup:
    index: int
    record_offset: int
    grid_width: int
    grid_height: int
    grid_offset: int
    triangle_count: int
    triangle_offset: int
    quad_count: int
    quad_offset: int


@dataclass(slots=True)
class StaticCollisionPrimitive:
    index: int
    kind: str
    group_index: int
    record_offset: int
    relative_offset: int
    material_index: int
    vertices: tuple[tuple[float, float, float], ...]
    active: bool = True


@dataclass(slots=True)
class StaticCollisionAddition:
    group_index: int
    material_index: int
    vertices: tuple[tuple[float, float, float], ...]


@dataclass(slots=True)
class CollisionRecord:
    index: int
    name: str
    record_offset: int
    center: tuple[float, float, float]
    extents: tuple[float, float, float]
    shape_type: int
    enabled: bool = True


def primitive_triangles(indices: Iterable[int], primitive_type: int) -> list[tuple[int, int, int]]:
    values = [int(value) for value in indices]
    triangles: list[tuple[int, int, int]] = []
    if primitive_type == 4:  # D3DPT_TRIANGLELIST
        if len(values) % 3:
            raise LevelFormatError("triangle-list index count is not divisible by three")
        for offset in range(0, len(values), 3):
            triangle = tuple(values[offset : offset + 3])
            if len(set(triangle)) == 3:
                triangles.append(triangle)
        return triangles
    if primitive_type == 5:  # D3DPT_TRIANGLESTRIP
        for offset in range(len(values) - 2):
            a, b, c = values[offset : offset + 3]
            triangle = (b, a, c) if offset & 1 else (a, b, c)
            if len(set(triangle)) == 3:
                triangles.append(triangle)
        return triangles
    raise LevelFormatError(f"unsupported level primitive type {primitive_type}")


class SplitTextureDocument:
    """DLWC/DLWS metadata paired with one payload entry from the _p.cat archive.

    alias.exe resolves each texture from the matching _p.cat entry pointer,
    the texture-section payload base, and the texture-object relative offset.
    """

    def __init__(
        self,
        metadata: bytes,
        payload: bytes,
        *,
        root_offset: int = 0,
        kind: str = "DLWC",
        payload_entry_offset: int = 0,
    ) -> None:
        self.metadata = bytearray(metadata)
        self.payload = bytearray(payload)
        self.original_metadata = bytes(metadata)
        self.original_payload = bytes(payload)
        self.root_offset = root_offset
        self.kind = kind
        self.payload_entry_offset = int(payload_entry_offset)
        self.textures: list[LevelTexture] = []
        self.texture_section = 0
        self.texture_payload_base = 0
        self.texture_offset_origin = "entry-relative"
        self.texture_gap = b""
        self.downstream_base_field: int | None = None
        self.downstream_payload_base = 0
        self._parse()

    def _u32(self, offset: int) -> int:
        if offset < 0 or offset + 4 > len(self.metadata):
            raise LevelFormatError("metadata offset lies outside the entry")
        return struct.unpack_from("<I", self.metadata, offset)[0]

    def _resolve_texture_offsets(
        self, descriptors: list[tuple[int, str, int, int, int, int, int, int, int]]
    ) -> tuple[str, list[tuple[int, bytes]], int]:
        if not descriptors:
            return "entry-relative", [], self.texture_payload_base

        def validate(offsets: list[int]):
            if len(offsets) != len(descriptors):
                return None
            resolved: list[tuple[int, bytes]] = []
            previous_end = None
            texture_end = self.texture_payload_base
            for descriptor, payload_offset in zip(descriptors, offsets):
                _physical_index, _name, _object_offset, _flags, fmt, width, height, size, _stored = descriptor
                if payload_offset < 0 or payload_offset + size > len(self.payload):
                    return None
                dds = bytes(self.payload[payload_offset:payload_offset + size])
                try:
                    info = read_dds_info(dds)
                except LevelFormatError:
                    return None
                if info.width != width or info.height != height or fmt not in (0, info.alias_format):
                    return None
                # Original Alias resources pack physical DDS entries continuously;
                # IFL table entries consume metadata only and are skipped here.
                if previous_end is not None and payload_offset != previous_end:
                    return None
                previous_end = payload_offset + size
                texture_end = max(texture_end, previous_end)
                resolved.append((payload_offset, dds))
            if self.kind == "DLWC" and texture_end > self.downstream_payload_base:
                return None
            return resolved, texture_end

        stored = [int(item[8]) for item in descriptors]
        checked = validate(stored)
        if checked is not None:
            resolved, texture_end = checked
            return "entry-relative", resolved, texture_end

        # Recover only the known old-tool failure where DDS bytes remained in
        # exact descriptor order but the relative pointer fields were damaged.
        sequential: list[int] = []
        cursor = int(self.texture_payload_base)
        for item in descriptors:
            sequential.append(cursor)
            cursor += int(item[7])
        checked = validate(sequential)
        if checked is not None:
            resolved, texture_end = checked
            return "sequential-recovery", resolved, texture_end

        raw_end = max((item[8] + item[7] for item in descriptors), default=0)
        raise LevelFormatError(
            "texture offsets do not resolve to a valid DDS table in the paired _p.cat entry "
            f"(stored end 0x{raw_end:X}, geometry begins 0x{self.downstream_payload_base:X})"
        )

    def _parse(self) -> None:
        root = self.root_offset
        magic = bytes(self.metadata[root:root + 4])
        if self.kind == "DLWC" and magic != b"DLWC":
            raise LevelFormatError("cell metadata does not start with DLWC")
        if self.kind == "DLWS" and magic != b"DLWS":
            raise LevelFormatError("resource metadata does not start with DLWS")
        section_relative = self._u32(root + 4)
        if not section_relative:
            return
        self.texture_section = root + section_relative
        count = self._u32(self.texture_section)
        if count > 8192:
            raise LevelFormatError("implausible texture count")
        self.texture_payload_base = self._u32(self.texture_section + 4)
        table_end = self.texture_section + 8 + count * 0x30
        if table_end > len(self.metadata):
            raise LevelFormatError("texture table lies outside metadata")

        if self.kind == "DLWC":
            geometry_relative = self._u32(root + 8)
            if geometry_relative:
                geometry_section = root + geometry_relative
                self.downstream_base_field = geometry_section + 4
                self.downstream_payload_base = self._u32(self.downstream_base_field)
                if self.downstream_payload_base > len(self.payload):
                    raise LevelFormatError("cell geometry payload base lies outside the paired _p.cat entry")
        else:
            self.downstream_payload_base = len(self.payload)

        descriptors: list[tuple[int, str, int, int, int, int, int, int, int]] = []
        for index in range(count):
            record = self.texture_section + 8 + index * 0x30
            raw_name = bytes(self.metadata[record:record + 0x28]).split(b"\0", 1)[0]
            name = raw_name.decode("ascii", "replace")
            object_offset = self.texture_section + self._u32(record + 0x28)
            if object_offset + 8 > len(self.metadata):
                raise LevelFormatError(f"texture object {name} lies outside metadata")
            if name.lower().endswith(".ifl"):
                frame_count = self._u32(object_offset + 4)
                frame_relative = self._u32(object_offset + 0x14)
                if frame_count > 4096:
                    raise LevelFormatError(f"{name}: implausible IFL frame count")
                frame_base = object_offset + frame_relative
                if frame_base + frame_count * 8 > len(self.metadata):
                    raise LevelFormatError(f"{name}: IFL frame table lies outside metadata")
                frames = tuple(
                    (self._u32(frame_base + frame * 8), self._u32(frame_base + frame * 8 + 4))
                    for frame in range(frame_count)
                )
                self.textures.append(LevelTexture(index, name, object_offset, kind="IFL", frames=frames))
                continue
            if object_offset + 0x2C > len(self.metadata):
                raise LevelFormatError(f"texture object {name} is truncated")
            size = self._u32(object_offset + 0x18)
            stored = self.texture_payload_base + self._u32(object_offset + 0x24)
            descriptors.append((
                index, name, object_offset, self._u32(object_offset), self._u32(object_offset + 4),
                self._u32(object_offset + 8), self._u32(object_offset + 0x0C), size, stored,
            ))
            self.textures.append(LevelTexture(
                index, name, object_offset, self._u32(object_offset), self._u32(object_offset + 4),
                self._u32(object_offset + 8), self._u32(object_offset + 0x0C), size, stored, b"", "DDS", (),
            ))

        self.texture_offset_origin, resolved, texture_end = self._resolve_texture_offsets(descriptors)
        by_index = {texture.index: texture for texture in self.textures}
        for descriptor, (payload_offset, dds) in zip(descriptors, resolved):
            physical_index = descriptor[0]
            texture = by_index[physical_index]
            texture.payload_offset = payload_offset
            texture.dds = dds

        if self.kind == "DLWC" and descriptors:
            if texture_end > self.downstream_payload_base:
                raise LevelFormatError("cell textures overlap the geometry payload")
            self.texture_gap = self.payload[texture_end:self.downstream_payload_base]

    def replace_texture(self, texture_index: int, replacement: bytes) -> None:
        if texture_index < 0 or texture_index >= len(self.textures):
            raise IndexError(texture_index)
        texture = self.textures[texture_index]
        if texture.kind != "DDS":
            raise LevelFormatError(f"{texture.name}: replace one of the DDS frames referenced by this IFL")
        replacement = normalize_dds(replacement)
        if self.kind != "DLWC" and len(replacement) != texture.size:
            raise LevelFormatError("auxiliary/RTM textures currently require an identical byte size")
        texture.dds = replacement

    def _build_texture_payload(self) -> tuple[bytes, int]:
        dds_items = [item for item in self.textures if item.kind == "DDS"]
        if not dds_items:
            return bytes(self.payload), self.downstream_payload_base

        if self.kind != "DLWC":
            output = bytearray(self.payload)
            for item in dds_items:
                dds = normalize_dds(item.dds)
                if len(dds) != item.size:
                    raise LevelFormatError("auxiliary/RTM texture size changed unexpectedly")
                info = read_dds_info(dds)
                object_offset = item.object_offset
                struct.pack_into("<I", self.metadata, object_offset + 4, info.alias_format)
                struct.pack_into("<I", self.metadata, object_offset + 8, info.width)
                struct.pack_into("<I", self.metadata, object_offset + 0x0C, info.height)
                struct.pack_into("<I", self.metadata, object_offset + 0x18, len(dds))
                raw_relative = item.payload_offset - self.texture_payload_base
                if raw_relative < 0:
                    raise LevelFormatError("resolved texture offset became negative")
                struct.pack_into("<I", self.metadata, object_offset + 0x24, raw_relative)
                output[item.payload_offset:item.payload_offset + len(dds)] = dds
            return bytes(output), self.downstream_payload_base

        output = bytearray(self.payload[:self.texture_payload_base])
        for item in dds_items:
            dds = normalize_dds(item.dds)
            info = read_dds_info(dds)
            effective_offset = len(output)
            raw_relative = effective_offset - self.texture_payload_base
            object_offset = item.object_offset
            struct.pack_into("<I", self.metadata, object_offset + 4, info.alias_format)
            struct.pack_into("<I", self.metadata, object_offset + 8, info.width)
            struct.pack_into("<I", self.metadata, object_offset + 0x0C, info.height)
            struct.pack_into("<I", self.metadata, object_offset + 0x18, len(dds))
            struct.pack_into("<I", self.metadata, object_offset + 0x24, raw_relative)
            output.extend(dds)

        output.extend(self.texture_gap)
        new_geometry_base = len(output)
        if self.downstream_base_field is None:
            raise LevelFormatError("DLWC geometry payload base is missing")
        struct.pack_into("<I", self.metadata, self.downstream_base_field, new_geometry_base)
        output.extend(self.payload[self.downstream_payload_base:])
        return bytes(output), new_geometry_base

    def build(self) -> tuple[bytes, bytes]:
        payload, _ = self._build_texture_payload()
        return bytes(self.metadata), payload


class CellDocument(SplitTextureDocument):
    def __init__(self, metadata: bytes, payload: bytes, name: str, payload_entry_offset: int = 0) -> None:
        self.name = name
        self.geometry_section = 0
        self.geometry_payload_base = 0
        self.transform_section = 0
        self.meshes: list[LevelMesh] = []
        self.mesh_replacements: dict[int, LevelMeshReplacement] = {}
        self.mesh_deletions: set[int] = set()
        self.mesh_additions: list[LevelMeshAddition] = []
        self.cell_descriptor_section = 0
        self.cell_descriptor_offset = 0
        self.cell_shape_indices: list[int] = []
        self.static_collision_section = 0
        self.static_collision_material_count = 0
        self.static_collision_groups: list[StaticCollisionGroup] = []
        self.static_collision_primitives: list[StaticCollisionPrimitive] = []
        self.static_collision_additions: list[StaticCollisionAddition] = []
        super().__init__(
            metadata, payload, kind="DLWC", payload_entry_offset=payload_entry_offset
        )
        self._parse_geometry()
        self._parse_cell_descriptor()
        self._parse_static_collision()

    def append_dds_textures(self, additions: Iterable[tuple[str, bytes]]) -> "CellDocument":
        """Return a reparsed cell with new physical DDS textures appended.

        The texture table and texture objects live in the first DLWC metadata
        root section, while their DDS bytes precede the geometry stream in the
        paired _p.cat entry.  Adding a texture therefore requires rebuilding
        both sections and relocating the geometry payload base before any mesh
        edits are applied.
        """
        prepared: list[tuple[str, bytes, DdsInfo]] = []
        existing_names = {texture.name.lower() for texture in self.textures}
        for requested_name, requested_dds in additions:
            dds = normalize_dds(bytes(requested_dds))
            info = read_dds_info(dds)
            if info.label not in {"DXT1", "DXT3"}:
                raise LevelFormatError(
                    f"{requested_name}: new level textures must use DXT1 or DXT3"
                )
            name = str(requested_name).strip()
            if not name:
                raise LevelFormatError("new level texture name is empty")
            try:
                encoded_name = name.encode("ascii")
            except UnicodeEncodeError as exc:
                raise LevelFormatError(f"{name!r}: texture names must be ASCII") from exc
            if len(encoded_name) > 39:
                raise LevelFormatError(
                    f"{name}: texture name exceeds the 39-byte Alias table limit"
                )
            if name.lower() in existing_names:
                raise LevelFormatError(f"{name}: texture name already exists in {self.name}")
            existing_names.add(name.lower())
            prepared.append((name, dds, info))
        if not prepared:
            return self
        if not self.texture_section:
            raise LevelFormatError(f"{self.name}: cell has no texture root section to extend")

        section_end = self._root_section_end(self.texture_section)
        old_count = len(self.textures)
        if old_count != self._u32(self.texture_section):
            raise LevelFormatError(f"{self.name}: texture table count changed unexpectedly")

        # Preserve every existing texture object byte-for-byte.  IFL objects
        # may contain variable-size inline frame tables, so block boundaries are
        # derived from the next object pointer rather than guessed.
        sorted_offsets = sorted({texture.object_offset for texture in self.textures})
        block_end_by_offset = {
            offset: (sorted_offsets[index + 1] if index + 1 < len(sorted_offsets) else section_end)
            for index, offset in enumerate(sorted_offsets)
        }
        object_blocks: list[bytes] = []
        for texture in self.textures:
            end = block_end_by_offset.get(texture.object_offset)
            if end is None or end < texture.object_offset:
                raise LevelFormatError(f"{texture.name}: invalid texture object range")
            object_blocks.append(bytes(self.metadata[texture.object_offset:end]))

        new_count = old_count + len(prepared)
        table_bytes = 8 + new_count * 0x30
        object_area_relative = align(table_bytes, 0x20)
        texture_section = bytearray(object_area_relative)
        texture_section[:8] = self.metadata[self.texture_section:self.texture_section + 8]
        struct.pack_into("<I", texture_section, 0, new_count)

        object_cursor = object_area_relative
        new_object_offsets: list[int] = []
        for index, texture in enumerate(self.textures):
            old_record = self.texture_section + 8 + index * 0x30
            new_record = 8 + index * 0x30
            texture_section[new_record:new_record + 0x30] = self.metadata[old_record:old_record + 0x30]
            struct.pack_into("<I", texture_section, new_record + 0x28, object_cursor)
            block = object_blocks[index]
            texture_section.extend(block)
            object_cursor += len(block)

        for addition_index, (name, dds, info) in enumerate(prepared):
            table_index = old_count + addition_index
            record = 8 + table_index * 0x30
            encoded = name.encode("ascii")
            texture_section[record:record + 0x28] = encoded + b"\0" * (0x28 - len(encoded))
            struct.pack_into("<I", texture_section, record + 0x28, object_cursor)
            struct.pack_into("<I", texture_section, record + 0x2C, len(dds))
            new_object_offsets.append(self.texture_section + object_cursor)
            object_record = bytearray(0x2C)
            struct.pack_into(
                "<7I",
                object_record,
                0,
                0,
                info.alias_format,
                info.width,
                info.height,
                1,
                1,
                len(dds),
            )
            # +0x1C and +0x20 are preserved as zero for physical DDS objects;
            # +0x24 is filled after the payload stream is rebuilt.
            texture_section.extend(object_record)
            object_cursor += len(object_record)

        # Repack every physical DDS continuously, then append the original gap
        # and geometry stream.  This is the exact layout accepted by the retail
        # loader and already used by replacement-texture export.
        output_payload = bytearray(self.payload[:self.texture_payload_base])
        physical_items: list[tuple[int, bytes, DdsInfo]] = []
        for texture in self.textures:
            if texture.kind != "DDS":
                continue
            dds = normalize_dds(texture.dds)
            physical_items.append((texture.object_offset, dds, read_dds_info(dds)))
        physical_items.extend(
            (offset, dds, info)
            for offset, (_name, dds, info) in zip(new_object_offsets, prepared)
        )

        # Map old absolute object offsets to their rebuilt relative locations.
        rebuilt_object_relative: dict[int, int] = {}
        cursor = object_area_relative
        for texture, block in zip(self.textures, object_blocks):
            rebuilt_object_relative[texture.object_offset] = cursor
            cursor += len(block)
        for absolute_offset in new_object_offsets:
            rebuilt_object_relative[absolute_offset] = cursor
            cursor += 0x2C

        for absolute_object, dds, info in physical_items:
            relative_object = rebuilt_object_relative[absolute_object]
            effective_offset = len(output_payload)
            raw_relative = effective_offset - self.texture_payload_base
            struct.pack_into("<I", texture_section, relative_object + 4, info.alias_format)
            struct.pack_into("<I", texture_section, relative_object + 8, info.width)
            struct.pack_into("<I", texture_section, relative_object + 0x0C, info.height)
            struct.pack_into("<I", texture_section, relative_object + 0x18, len(dds))
            struct.pack_into("<I", texture_section, relative_object + 0x24, raw_relative)
            output_payload.extend(dds)

        output_payload.extend(self.texture_gap)
        new_geometry_base = len(output_payload)
        output_payload.extend(self.payload[self.downstream_payload_base:])

        geometry_end = self._root_section_end(self.geometry_section)
        geometry_section = bytearray(self.metadata[self.geometry_section:geometry_end])
        if len(geometry_section) < 8:
            raise LevelFormatError(f"{self.name}: geometry root section is truncated")
        struct.pack_into("<I", geometry_section, 4, new_geometry_base)
        rebuilt_metadata = self._replace_root_sections({
            self.texture_section: bytes(texture_section),
            self.geometry_section: bytes(geometry_section),
        })

        rebuilt = CellDocument(
            rebuilt_metadata,
            bytes(output_payload),
            self.name,
            self.payload_entry_offset,
        )
        for attribute in ("cat_index", "source_name"):
            if hasattr(self, attribute):
                setattr(rebuilt, attribute, getattr(self, attribute))
        # Keep the actual archive source as the change-detection baseline.
        rebuilt.original_metadata = self.original_metadata
        rebuilt.original_payload = self.original_payload
        return rebuilt

    def _parse_vertex_declaration(self, record_offset: int, stride: int) -> list[VertexElement]:
        elements: list[VertexElement] = []
        cursor = record_offset + 0xD8
        for _ in range(32):
            if cursor + 8 > len(self.metadata):
                raise LevelFormatError("vertex declaration lies outside mesh metadata")
            stream, offset, data_type, method, usage, usage_index = struct.unpack_from(
                "<HHBBBB", self.metadata, cursor
            )
            cursor += 8
            if data_type == 17:
                break
            element = VertexElement(stream, offset, data_type, method, usage, usage_index)
            if stream != 0:
                raise LevelFormatError(f"{self.name}: multi-stream level vertices are not supported")
            if offset + element.size > stride:
                raise LevelFormatError(f"{self.name}: vertex declaration exceeds stride {stride}")
            elements.append(element)
        else:
            raise LevelFormatError("unterminated D3D vertex declaration")
        position = next((element for element in elements if element.usage == 0 and element.usage_index == 0), None)
        if position is None or position.data_type != 2:
            raise LevelFormatError(f"{self.name}: level mesh does not use a FLOAT3 position")
        return elements

    def _parse_geometry(self) -> None:
        self.geometry_section = self._u32(8)
        self.transform_section = self._u32(0x0C)
        if not self.geometry_section or not self.transform_section:
            return
        if self.geometry_section + 8 > len(self.metadata) or self.transform_section + 8 > len(self.metadata):
            raise LevelFormatError("cell geometry or transform section lies outside metadata")
        mesh_count = self._u32(self.geometry_section)
        transform_count = self._u32(self.transform_section)
        if mesh_count != transform_count:
            raise LevelFormatError(
                f"{self.name}: mesh count {mesh_count} does not match transform count {transform_count}"
            )
        if mesh_count > 16384:
            raise LevelFormatError("implausible cell mesh count")
        self.geometry_payload_base = self._u32(self.geometry_section + 4)
        if self.geometry_payload_base != self.downstream_payload_base:
            raise LevelFormatError("cell geometry base disagrees with texture payload end")
        geometry_table_end = self.geometry_section + 8 + mesh_count * 4
        transform_table_end = self.transform_section + 8 + mesh_count * 4
        if geometry_table_end > len(self.metadata) or transform_table_end > len(self.metadata):
            raise LevelFormatError("cell mesh pointer table lies outside metadata")

        transforms: list[LevelTransform] = []
        for index in range(mesh_count):
            relative = self._u32(self.transform_section + 8 + index * 4)
            record = self.transform_section + relative
            if record + 0x50 > len(self.metadata):
                raise LevelFormatError(f"{self.name}: transform {index} lies outside metadata")
            values = struct.unpack_from("<12f", self.metadata, record)
            if not all(math.isfinite(value) for value in values):
                raise LevelFormatError(f"{self.name}: transform {index} contains non-finite matrix values")
            transforms.append(LevelTransform(index, record, tuple(values[:9]), tuple(values[9:12])))

        for index in range(mesh_count):
            relative = self._u32(self.geometry_section + 8 + index * 4)
            record = self.geometry_section + relative
            if record + 0x168 > len(self.metadata):
                raise LevelFormatError(f"{self.name}: mesh {index} lies outside metadata")
            raw_name = bytes(self.metadata[record : record + 0x20]).split(b"\0", 1)[0]
            name = raw_name.decode("ascii", "replace") or f"Mesh_{index:03d}"
            vertex_count = self._u32(record + 0x24)
            index_count = self._u32(record + 0x28)
            vertex_payload_offset = self._u32(record + 0x2C)
            surface_count = self._u32(record + 0x7C)
            surface_relative = self._u32(record + 0xC4)
            index_relative = self._u32(record + 0xCC)
            stride = self._u32(record + 0x160)
            if not stride or stride > 256:
                raise LevelFormatError(f"{self.name}/{name}: implausible vertex stride {stride}")
            vertex_start = self.geometry_payload_base + vertex_payload_offset
            vertex_size = vertex_count * stride
            if vertex_start > len(self.payload) or vertex_size > len(self.payload) - vertex_start:
                raise LevelFormatError(f"{self.name}/{name}: vertex stream lies outside paired payload")
            if surface_count > 4096:
                raise LevelFormatError(f"{self.name}/{name}: implausible material count")
            surface_start = record + surface_relative
            index_start = record + index_relative
            if surface_start + surface_count * 0x3C > len(self.metadata):
                raise LevelFormatError(f"{self.name}/{name}: material table lies outside metadata")
            if index_start + index_count * 2 > len(self.metadata):
                raise LevelFormatError(f"{self.name}/{name}: index buffer lies outside metadata")
            elements = self._parse_vertex_declaration(record, stride)
            surfaces: list[LevelSurface] = []
            for surface_index in range(surface_count):
                surface_record = surface_start + surface_index * 0x3C
                fields = struct.unpack_from("<6I5f4I", self.metadata, surface_record)
                surface = LevelSurface(
                    index=surface_index,
                    record_offset=surface_record,
                    flags=fields[0],
                    render_class=fields[1],
                    primitive_type=fields[2],
                    primitive_count=fields[3],
                    index_count=fields[4],
                    start_index=fields[5],
                    parameters=tuple(fields[6:11]),
                    texture_indices=tuple(fields[11:15]),
                )
                expected = surface.primitive_count * 3 if surface.primitive_type == 4 else surface.primitive_count + 2
                if expected != surface.index_count:
                    raise LevelFormatError(
                        f"{self.name}/{name}: surface {surface_index} primitive/index counts disagree"
                    )
                surfaces.append(surface)
            indices = list(struct.unpack_from(f"<{index_count}H", self.metadata, index_start)) if index_count else []
            if indices and max(indices) >= vertex_count:
                raise LevelFormatError(f"{self.name}/{name}: index references a missing vertex")
            mesh = LevelMesh(
                index=index,
                name=name,
                record_offset=record,
                vertex_count=vertex_count,
                index_count=index_count,
                vertex_payload_offset=vertex_payload_offset,
                vertex_stride=stride,
                vertex_elements=elements,
                surfaces=surfaces,
                indices=indices,
                transform=transforms[index],
            )
            mesh.triangles_with_materials()  # validate primitive ranges immediately
            self.meshes.append(mesh)

    def _root_section_end(self, section_start: int) -> int:
        starts = sorted(
            {
                self._u32(field)
                for field in self._root_pointer_fields()
                if 0x80 <= self._u32(field) < len(self.metadata)
            }
        )
        try:
            index = starts.index(section_start)
        except ValueError as exc:
            raise LevelFormatError(
                f"{self.name}: 0x{section_start:X} is not a root metadata section"
            ) from exc
        return starts[index + 1] if index + 1 < len(starts) else len(self.metadata)

    def _parse_cell_descriptor(self) -> None:
        """Parse the DLWC cell object used by alias.exe at 0x00506E81.

        The loader treats descriptor +0x34 as the number of transform references
        and reads their serialized indexes from the inline array at +0xB8.  Those
        indexes are relocated through the transform pointer table.  They therefore
        must be rebuilt whenever the scene's mesh/transform list is compacted.
        """
        section = self._u32(0x24) if len(self.metadata) >= 0x28 else 0
        if not section:
            return
        section_end = self._root_section_end(section)
        if section + 8 > section_end:
            raise LevelFormatError(f"{self.name}: cell descriptor wrapper is truncated")
        descriptor_relative = self._u32(section + 4)
        descriptor = section + descriptor_relative
        if descriptor < section or descriptor + 0xB8 > section_end:
            raise LevelFormatError(f"{self.name}: cell descriptor lies outside its root section")
        shape_count = self._u32(descriptor + 0x34)
        if shape_count > 0x10000:
            raise LevelFormatError(f"{self.name}: implausible cell shape count {shape_count}")
        shape_start = descriptor + 0xB8
        shape_end = shape_start + shape_count * 4
        if shape_end > section_end:
            raise LevelFormatError(f"{self.name}: cell shape-index array is truncated")
        indices = list(struct.unpack_from(f"<{shape_count}I", self.metadata, shape_start)) if shape_count else []
        invalid = [index for index in indices if index != 0xFFFFFFFF and index >= len(self.meshes)]
        if invalid:
            sample = ", ".join(str(value) for value in invalid[:8])
            raise LevelFormatError(
                f"{self.name}: cell descriptor references missing transform index(es): {sample}"
            )
        self.cell_descriptor_section = section
        self.cell_descriptor_offset = descriptor
        self.cell_shape_indices = indices

    def _parse_static_collision(self) -> None:
        """Parse the cell collision section loaded by alias.exe at 0x00535B70.

        DLWC root +0x40 points to a collision section.  Its groups contain
        0x68-byte triangle records and 0x84-byte quad records.  The first field
        is a material index, followed by three or four explicit XYZ vertices.
        Runtime queries reach those records through per-grid pointer lists, so
        a primitive is active only when at least one list references it.
        """
        section = self._u32(0x40) if len(self.metadata) >= 0x44 else 0
        if not section:
            return
        if section + 0x10 > len(self.metadata):
            raise LevelFormatError(f"{self.name}: static-collision header lies outside metadata")
        material_count = self._u32(section)
        material_relative = self._u32(section + 4)
        group_count = self._u32(section + 8)
        group_relative = self._u32(section + 0x0C)
        if material_count > 0x10000 or group_count > 0x1000:
            raise LevelFormatError(f"{self.name}: implausible static-collision counts")
        if material_count and (
            material_relative < 0x10
            or section + material_relative + material_count * 0x10 > len(self.metadata)
        ):
            raise LevelFormatError(f"{self.name}: collision-material table is truncated")
        if group_count and (
            not group_relative
            or section + group_relative + group_count * 0x54 > len(self.metadata)
        ):
            raise LevelFormatError(f"{self.name}: static-collision group table is truncated")

        self.static_collision_section = section
        self.static_collision_material_count = material_count
        primitive_index = 0
        for group_index in range(group_count):
            group_offset = section + group_relative + group_index * 0x54
            grid_width = self._u32(group_offset + 0x1C)
            grid_height = self._u32(group_offset + 0x20)
            triangle_count = self._u32(group_offset + 0x24)
            triangle_relative = self._u32(group_offset + 0x28)
            quad_count = self._u32(group_offset + 0x2C)
            quad_relative = self._u32(group_offset + 0x30)
            grid_relative = self._u32(group_offset + 0x4C)
            if grid_width > 0x1000 or grid_height > 0x1000 or grid_width * grid_height > 0x100000:
                raise LevelFormatError(f"{self.name}: implausible collision-grid dimensions")
            if grid_width * grid_height and (
                not grid_relative
                or section + grid_relative + grid_width * grid_height * 0x28 > len(self.metadata)
            ):
                raise LevelFormatError(f"{self.name}: static-collision grid is truncated")
            for count, relative, size, label in (
                (triangle_count, triangle_relative, 0x68, "TRI"),
                (quad_count, quad_relative, 0x84, "QUAD"),
            ):
                if count > 0x100000 or (count and (
                    not relative or section + relative + count * size > len(self.metadata)
                )):
                    raise LevelFormatError(f"{self.name}: static-collision {label.lower()} table is truncated")

            group = StaticCollisionGroup(
                index=group_index,
                record_offset=group_offset,
                grid_width=grid_width,
                grid_height=grid_height,
                grid_offset=section + grid_relative if grid_relative else 0,
                triangle_count=triangle_count,
                triangle_offset=section + triangle_relative if triangle_relative else 0,
                quad_count=quad_count,
                quad_offset=section + quad_relative if quad_relative else 0,
            )
            self.static_collision_groups.append(group)

            active_relatives: set[int] = set()
            for node_index in range(grid_width * grid_height):
                node = group.grid_offset + node_index * 0x28
                for pair_offset in (0x00, 0x08):
                    reference_count = self._u32(node + pair_offset)
                    reference_relative = self._u32(node + pair_offset + 4)
                    if reference_count > 0x100000:
                        raise LevelFormatError(f"{self.name}: implausible collision-grid reference count")
                    if not reference_count:
                        continue
                    reference_start = section + reference_relative
                    if not reference_relative or reference_start + reference_count * 4 > len(self.metadata):
                        raise LevelFormatError(f"{self.name}: collision-grid reference list is truncated")
                    active_relatives.update(
                        struct.unpack_from(f"<{reference_count}I", self.metadata, reference_start)
                    )

            for kind, count, table_offset, record_size, vertex_count in (
                ("TRI", triangle_count, group.triangle_offset, 0x68, 3),
                ("QUAD", quad_count, group.quad_offset, 0x84, 4),
            ):
                for local_index in range(count):
                    record_offset = table_offset + local_index * record_size
                    relative_offset = record_offset - section
                    material_index = self._u32(record_offset)
                    flat = struct.unpack_from(f"<{vertex_count * 3}f", self.metadata, record_offset + 4)
                    if not all(math.isfinite(value) for value in flat):
                        raise LevelFormatError(
                            f"{self.name}: static-collision {kind.lower()} {local_index} has non-finite vertices"
                        )
                    vertices = tuple(
                        tuple(float(value) for value in flat[start:start + 3])
                        for start in range(0, len(flat), 3)
                    )
                    self.static_collision_primitives.append(
                        StaticCollisionPrimitive(
                            index=primitive_index,
                            kind=kind,
                            group_index=group_index,
                            record_offset=record_offset,
                            relative_offset=relative_offset,
                            material_index=material_index,
                            vertices=vertices,
                            active=relative_offset in active_relatives,
                        )
                    )
                    primitive_index += 1

    def disable_static_collision(self, primitive: StaticCollisionPrimitive) -> int:
        """Remove a TRI/QUAD from every collision-grid list without resizing DLWC.

        The executable only reaches static primitives through these lists.  We
        compact each fixed backing array in place and reduce its serialized
        count, leaving all surrounding offsets and unknown acceleration data
        untouched.
        """
        if primitive not in self.static_collision_primitives:
            raise LevelFormatError("static-collision primitive does not belong to this cell")
        if not self.static_collision_section:
            raise LevelFormatError(f"{self.name}: static-collision section is missing")
        group = self.static_collision_groups[primitive.group_index]
        pair_offset = 0x00 if primitive.kind == "TRI" else 0x08
        removed = 0
        for node_index in range(group.grid_width * group.grid_height):
            node = group.grid_offset + node_index * 0x28
            count_field = node + pair_offset
            reference_count = self._u32(count_field)
            reference_relative = self._u32(count_field + 4)
            if not reference_count or not reference_relative:
                continue
            reference_start = self.static_collision_section + reference_relative
            values = list(struct.unpack_from(f"<{reference_count}I", self.metadata, reference_start))
            filtered = [value for value in values if value != primitive.relative_offset]
            delta = len(values) - len(filtered)
            if not delta:
                continue
            struct.pack_into("<I", self.metadata, count_field, len(filtered))
            if filtered:
                struct.pack_into(f"<{len(filtered)}I", self.metadata, reference_start, *filtered)
            trailing = reference_count - len(filtered)
            if trailing:
                struct.pack_into(f"<{trailing}I", self.metadata, reference_start + len(filtered) * 4, *([0] * trailing))
            removed += delta
        primitive.active = False
        return removed

    @staticmethod
    def _vector_length(value: tuple[float, float, float]) -> float:
        return math.sqrt(sum(component * component for component in value))

    @staticmethod
    def _vector_subtract(
        first: tuple[float, float, float],
        second: tuple[float, float, float],
    ) -> tuple[float, float, float]:
        return tuple(float(a) - float(b) for a, b in zip(first, second))

    @staticmethod
    def _vector_cross(
        first: tuple[float, float, float],
        second: tuple[float, float, float],
    ) -> tuple[float, float, float]:
        ax, ay, az = first
        bx, by, bz = second
        return (
            ay * bz - az * by,
            az * bx - ax * bz,
            ax * by - ay * bx,
        )

    @classmethod
    def _normalize_vector(
        cls,
        value: tuple[float, float, float],
        *,
        label: str,
    ) -> tuple[float, float, float]:
        length = cls._vector_length(value)
        if not math.isfinite(length) or length <= 1.0e-5:
            raise LevelFormatError(f"{label} is degenerate")
        return tuple(component / length for component in value)

    def _group_bounds(self, group: StaticCollisionGroup) -> tuple[float, float, float, float, float, float, float]:
        values = struct.unpack_from("<7f", self.metadata, group.record_offset)
        if not all(math.isfinite(value) for value in values):
            raise LevelFormatError(f"{self.name}: static-collision group {group.index} has non-finite bounds")
        return tuple(float(value) for value in values)

    def _group_for_static_triangle(
        self,
        vertices: tuple[tuple[float, float, float], ...],
        requested_group: int | None,
    ) -> int:
        """Choose the runtime collision group that owns a custom triangle.

        alias.exe does deserialize every serialized group, but the loaded cell
        object stores one selected group pointer at +0x84 (0x00506513 and
        0x00506EA0).  A newly appended group is therefore not automatically
        attached to the cell and will never be queried.  Custom geometry must
        be merged into an existing group.  When it lies outside that group's
        retail bounds, the writer expands the existing grid instead of creating
        an unreachable second group.
        """
        if not self.static_collision_groups:
            raise LevelFormatError(f"{self.name}: this cell has no static-collision groups")
        if requested_group is not None and requested_group >= 0:
            if requested_group >= len(self.static_collision_groups):
                raise LevelFormatError(
                    f"{self.name}: static-collision group {requested_group} does not exist"
                )
            return int(requested_group)

        xs = [vertex[0] for vertex in vertices]
        ys = [vertex[1] for vertex in vertices]
        zs = [vertex[2] for vertex in vertices]
        tolerance = 1.0e-3
        containing: list[int] = []
        nearest: list[tuple[float, int]] = []
        center = (
            (min(xs) + max(xs)) * 0.5,
            (min(ys) + max(ys)) * 0.5,
            (min(zs) + max(zs)) * 0.5,
        )
        for group_index, group in enumerate(self.static_collision_groups):
            min_x, min_y, min_z, max_x, max_y, max_z, _cell_size = self._group_bounds(group)
            if (
                min(xs) >= min_x - tolerance
                and max(xs) <= max_x + tolerance
                and min(ys) >= min_y - tolerance
                and max(ys) <= max_y + tolerance
                and min(zs) >= min_z - tolerance
                and max(zs) <= max_z + tolerance
            ):
                containing.append(group_index)
            dx = 0.0 if min_x <= center[0] <= max_x else min(abs(center[0] - min_x), abs(center[0] - max_x))
            dy = 0.0 if min_y <= center[1] <= max_y else min(abs(center[1] - min_y), abs(center[1] - max_y))
            dz = 0.0 if min_z <= center[2] <= max_z else min(abs(center[2] - min_z), abs(center[2] - max_z))
            nearest.append((dx * dx + dy * dy + dz * dz, group_index))

        if containing:
            containing.sort(
                key=lambda index: (
                    (self._group_bounds(self.static_collision_groups[index])[3]
                     - self._group_bounds(self.static_collision_groups[index])[0])
                    * (self._group_bounds(self.static_collision_groups[index])[5]
                       - self._group_bounds(self.static_collision_groups[index])[2]),
                    index,
                )
            )
            return containing[0]
        nearest.sort()
        return nearest[0][1]

    def add_static_collision(
        self,
        vertices: Iterable[Iterable[float]],
        *,
        material_index: int = 0,
        group_index: int | None = None,
    ) -> None:
        points = tuple(tuple(float(component) for component in vertex) for vertex in vertices)
        if len(points) != 3 or any(len(vertex) != 3 for vertex in points):
            raise LevelFormatError("custom static collision must contain exactly three XYZ vertices")
        if not all(math.isfinite(value) for vertex in points for value in vertex):
            raise LevelFormatError("custom static collision contains non-finite vertices")
        if not self.static_collision_section:
            raise LevelFormatError(f"{self.name}: this cell has no static-collision section")
        if material_index < 0 or material_index >= self.static_collision_material_count:
            raise LevelFormatError(
                f"{self.name}: collision material {material_index} is outside "
                f"0..{max(0, self.static_collision_material_count - 1)}"
            )

        first_edge = self._vector_subtract(points[1], points[0])
        second_edge = self._vector_subtract(points[2], points[0])
        self._normalize_vector(
            self._vector_cross(first_edge, second_edge),
            label="custom static collision face",
        )
        target_group = self._group_for_static_triangle(points, group_index)
        self.static_collision_additions.append(
            StaticCollisionAddition(target_group, int(material_index), points)
        )

    @classmethod
    def _build_static_triangle_record(cls, addition: StaticCollisionAddition) -> bytes:
        vertices = addition.vertices
        edge_ab = cls._vector_subtract(vertices[1], vertices[0])
        edge_ac = cls._vector_subtract(vertices[2], vertices[0])
        normal = cls._normalize_vector(
            cls._vector_cross(edge_ab, edge_ac),
            label="custom static collision face",
        )
        plane_distance = -sum(normal[index] * vertices[0][index] for index in range(3))

        reverse_edges: list[tuple[float, float, float]] = []
        edge_lengths: list[float] = []
        for index in range(3):
            current = vertices[index]
            following = vertices[(index + 1) % 3]
            reverse = cls._vector_subtract(current, following)
            length = cls._vector_length(reverse)
            if not math.isfinite(length) or length <= 1.0e-5:
                raise LevelFormatError("custom static collision contains a zero-length edge")
            reverse_edges.append(tuple(component / length for component in reverse))
            edge_lengths.append(length)

        values = [
            *(component for vertex in vertices for component in vertex),
            *normal,
            plane_distance,
            *(component for edge in reverse_edges for component in edge),
            *edge_lengths,
        ]
        if len(values) != 25:
            raise AssertionError("internal static triangle serializer produced the wrong field count")
        return struct.pack("<I25f", int(addition.material_index), *values)

    def _triangle_grid_nodes(
        self,
        group: StaticCollisionGroup,
        vertices: tuple[tuple[float, float, float], ...],
    ) -> set[int]:
        min_x, min_y, min_z, max_x, max_y, max_z, cell_size = self._group_bounds(group)
        if cell_size <= 0.0:
            raise LevelFormatError(f"{self.name}: collision-grid cell size must be positive")
        if group.grid_width <= 0 or group.grid_height <= 0:
            raise LevelFormatError(f"{self.name}: collision-grid dimensions must be positive")
        xs = [vertex[0] for vertex in vertices]
        ys = [vertex[1] for vertex in vertices]
        zs = [vertex[2] for vertex in vertices]
        tolerance = 1.0e-3
        if (
            min(xs) < min_x - tolerance
            or max(xs) > max_x + tolerance
            or min(ys) < min_y - tolerance
            or max(ys) > max_y + tolerance
            or min(zs) < min_z - tolerance
            or max(zs) > max_z + tolerance
        ):
            raise LevelFormatError(
                f"{self.name}: custom collision lies outside collision-grid bounds"
            )

        def grid_index(value: float, minimum: float, count: int) -> int:
            raw = math.floor((value - minimum) / cell_size)
            return max(0, min(count - 1, int(raw)))

        start_x = grid_index(min(xs), min_x, group.grid_width)
        end_x = grid_index(max(xs), min_x, group.grid_width)
        start_z = grid_index(min(zs), min_z, group.grid_height)
        end_z = grid_index(max(zs), min_z, group.grid_height)
        return {
            z * group.grid_width + x
            for z in range(start_z, end_z + 1)
            for x in range(start_x, end_x + 1)
        }

    def _build_static_collision_section(self) -> bytes | None:
        """Merge custom triangles into the existing runtime collision groups.

        The game attaches a cell descriptor to an existing group index.  Adding
        another group only makes valid-looking dead data.  This writer keeps the
        group count unchanged, copies each modified triangle table, remaps the
        retail grid references, and expands the selected grid in whole cells
        when custom geometry extends beyond the original bounds.
        """
        if not self.static_collision_additions:
            return None
        if not self.static_collision_section:
            raise LevelFormatError(f"{self.name}: custom collision requested without a collision section")

        section_start = self.static_collision_section
        section_end = self._root_section_end(section_start)
        output = bytearray(self.metadata[section_start:section_end])

        def append_aligned(data: bytes, alignment: int = 4) -> int:
            target = align(len(output), alignment)
            if target > len(output):
                output.extend(b"\0" * (target - len(output)))
            offset = len(output)
            output.extend(data)
            return offset

        additions_by_group: dict[int, list[StaticCollisionAddition]] = {}
        for addition in self.static_collision_additions:
            if addition.group_index < 0 or addition.group_index >= len(self.static_collision_groups):
                raise LevelFormatError(f"{self.name}: custom collision has an invalid target group")
            additions_by_group.setdefault(addition.group_index, []).append(addition)

        rebuilt_group_records: list[bytes] = []
        for group in self.static_collision_groups:
            additions = additions_by_group.get(group.index, [])
            original_record = bytearray(
                self.metadata[group.record_offset:group.record_offset + 0x54]
            )
            if not additions:
                rebuilt_group_records.append(bytes(original_record))
                continue

            old_min_x, old_min_y, old_min_z, old_max_x, old_max_y, old_max_z, cell_size = self._group_bounds(group)
            if not math.isfinite(cell_size) or cell_size <= 1.0e-4:
                raise LevelFormatError(f"{self.name}: collision group {group.index} has invalid cell size")
            if group.grid_width <= 0 or group.grid_height <= 0:
                raise LevelFormatError(f"{self.name}: collision group {group.index} has no usable grid")

            # Copy the retail triangles into a new contiguous table and append
            # the scene-authored triangles after them.  Grid pointers are then
            # remapped from the old table to this new table.
            old_triangle_bytes = bytes(
                self.metadata[group.triangle_offset:group.triangle_offset + group.triangle_count * 0x68]
            ) if group.triangle_count else b""
            added_triangle_bytes = b"".join(self._build_static_triangle_record(item) for item in additions)
            new_triangle_relative = append_aligned(old_triangle_bytes + added_triangle_bytes, 4)
            old_triangle_relative = group.triangle_offset - section_start if group.triangle_count else 0

            all_vertices = [vertex for addition in additions for vertex in addition.vertices]
            xs = [vertex[0] for vertex in all_vertices]
            ys = [vertex[1] for vertex in all_vertices]
            zs = [vertex[2] for vertex in all_vertices]
            margin = max(1.0, cell_size * 0.004)
            needed_min_x = min(xs) - margin
            needed_max_x = max(xs) + margin
            needed_min_z = min(zs) - margin
            needed_max_z = max(zs) + margin

            left_cells = max(0, int(math.ceil((old_min_x - needed_min_x) / cell_size)))
            front_cells = max(0, int(math.ceil((old_min_z - needed_min_z) / cell_size)))
            old_grid_max_x = old_min_x + group.grid_width * cell_size
            old_grid_max_z = old_min_z + group.grid_height * cell_size
            right_cells = max(0, int(math.ceil((needed_max_x - old_grid_max_x) / cell_size)))
            back_cells = max(0, int(math.ceil((needed_max_z - old_grid_max_z) / cell_size)))

            new_min_x = old_min_x - left_cells * cell_size
            new_min_z = old_min_z - front_cells * cell_size
            new_width = group.grid_width + left_cells + right_cells
            new_height = group.grid_height + front_cells + back_cells
            if new_width > 0x1000 or new_height > 0x1000 or new_width * new_height > 0x100000:
                raise LevelFormatError(f"{self.name}: expanded custom collision grid is too large")
            new_max_x = max(old_max_x, new_min_x + new_width * cell_size, needed_max_x)
            new_max_z = max(old_max_z, new_min_z + new_height * cell_size, needed_max_z)
            new_min_y = min(old_min_y, min(ys) - margin)
            new_max_y = max(old_max_y, max(ys) + margin)

            # Four independent reference classes are stored in each 0x28-byte
            # node. Preserve all retail classes; only class 0 receives custom
            # triangle pointers.
            node_lists: list[list[list[int]]] = [
                [[], [], [], []] for _ in range(new_width * new_height)
            ]
            for old_z in range(group.grid_height):
                for old_x in range(group.grid_width):
                    old_node = group.grid_offset + (old_z * group.grid_width + old_x) * 0x28
                    new_index = (old_z + front_cells) * new_width + (old_x + left_cells)
                    for pair_index, pair_offset in enumerate((0x00, 0x08, 0x10, 0x18)):
                        count = self._u32(old_node + pair_offset)
                        relative = self._u32(old_node + pair_offset + 4)
                        if not count:
                            continue
                        start = section_start + relative
                        if not relative or start + count * 4 > section_end:
                            raise LevelFormatError(f"{self.name}: collision-grid reference list is truncated")
                        refs = list(struct.unpack_from(f"<{count}I", self.metadata, start))
                        if pair_index == 0 and group.triangle_count:
                            remapped: list[int] = []
                            for reference in refs:
                                delta = reference - old_triangle_relative
                                if 0 <= delta < group.triangle_count * 0x68 and delta % 0x68 == 0:
                                    remapped.append(new_triangle_relative + delta)
                                else:
                                    remapped.append(reference)
                            refs = remapped
                        node_lists[new_index][pair_index].extend(refs)

            def grid_index(value: float, minimum: float, count: int) -> int:
                raw = math.floor((value - minimum) / cell_size)
                return max(0, min(count - 1, int(raw)))

            for addition_index, addition in enumerate(additions):
                relative = new_triangle_relative + (group.triangle_count + addition_index) * 0x68
                tri_x = [vertex[0] for vertex in addition.vertices]
                tri_z = [vertex[2] for vertex in addition.vertices]
                start_x = grid_index(min(tri_x), new_min_x, new_width)
                end_x = grid_index(max(tri_x), new_min_x, new_width)
                start_z = grid_index(min(tri_z), new_min_z, new_height)
                end_z = grid_index(max(tri_z), new_min_z, new_height)
                for z_index in range(start_z, end_z + 1):
                    for x_index in range(start_x, end_x + 1):
                        node_lists[z_index * new_width + x_index][0].append(relative)

            grid = bytearray(new_width * new_height * 0x28)
            for node_index, classes in enumerate(node_lists):
                for pair_index, references in enumerate(classes):
                    # Preserve ordering while removing duplicate references.
                    unique = list(dict.fromkeys(int(value) for value in references))
                    if not unique:
                        continue
                    reference_relative = append_aligned(
                        struct.pack(f"<{len(unique)}I", *unique), 4
                    )
                    struct.pack_into(
                        "<II", grid, node_index * 0x28 + pair_index * 8,
                        len(unique), reference_relative,
                    )
            new_grid_relative = append_aligned(bytes(grid), 4)

            struct.pack_into(
                "<7f", original_record, 0,
                float(new_min_x), float(new_min_y), float(new_min_z),
                float(new_max_x), float(new_max_y), float(new_max_z),
                float(cell_size),
            )
            struct.pack_into("<II", original_record, 0x1C, new_width, new_height)
            struct.pack_into(
                "<II", original_record, 0x24,
                group.triangle_count + len(additions), new_triangle_relative,
            )
            struct.pack_into("<I", original_record, 0x4C, new_grid_relative)
            rebuilt_group_records.append(bytes(original_record))

        group_table_relative = append_aligned(b"".join(rebuilt_group_records), 4)
        struct.pack_into(
            "<II", output, 0x08,
            len(self.static_collision_groups), group_table_relative,
        )
        return bytes(output)

    @staticmethod
    def _fixed_name(value: str, size: int = 0x20) -> bytes:
        encoded = str(value).encode("ascii", "replace")
        if len(encoded) >= size:
            encoded = encoded[: size - 1]
        return encoded + b"\0" * (size - len(encoded))

    def replace_mesh_geometry(
        self,
        mesh: LevelMesh,
        *,
        name: str,
        vertex_records: Iterable[bytes],
        surfaces: Iterable[RebuiltLevelSurface],
    ) -> None:
        if mesh.index < 0 or mesh.index >= len(self.meshes) or self.meshes[mesh.index] is not mesh:
            raise LevelFormatError("mesh replacement does not belong to this cell")
        records = [bytes(record) for record in vertex_records]
        if not records:
            raise LevelFormatError(f"{mesh.name}: replacement mesh has no vertices")
        if len(records) > 0xFFFF:
            raise LevelFormatError(f"{mesh.name}: replacement exceeds the 65,535-vertex index limit")
        if any(len(record) != mesh.vertex_stride for record in records):
            raise LevelFormatError(f"{mesh.name}: replacement vertex record does not match stride {mesh.vertex_stride}")
        rebuilt_surfaces = list(surfaces)
        if not rebuilt_surfaces:
            raise LevelFormatError(f"{mesh.name}: replacement mesh has no material surfaces")
        total_indices = 0
        for surface_index, surface in enumerate(rebuilt_surfaces):
            if len(surface.parameters) != 5 or len(surface.texture_indices) != 4:
                raise LevelFormatError(f"{mesh.name}: surface {surface_index} has invalid material metadata")
            if surface.primitive_type == 4:
                if len(surface.indices) < 3 or len(surface.indices) % 3:
                    raise LevelFormatError(f"{mesh.name}: triangle-list surface {surface_index} has invalid indices")
            elif surface.primitive_type == 5:
                if len(surface.indices) < 3:
                    raise LevelFormatError(f"{mesh.name}: triangle-strip surface {surface_index} has invalid indices")
            else:
                raise LevelFormatError(f"{mesh.name}: unsupported primitive type {surface.primitive_type}")
            if any(index < 0 or index >= len(records) for index in surface.indices):
                raise LevelFormatError(f"{mesh.name}: surface {surface_index} references a missing replacement vertex")
            total_indices += len(surface.indices)
        if total_indices > 0xFFFFFFFF:
            raise LevelFormatError(f"{mesh.name}: replacement index buffer is too large")
        self.mesh_replacements[mesh.index] = LevelMeshReplacement(str(name), records, rebuilt_surfaces)
        self.mesh_deletions.discard(mesh.index)

    def delete_mesh(self, mesh: LevelMesh) -> None:
        if mesh.index < 0 or mesh.index >= len(self.meshes) or self.meshes[mesh.index] is not mesh:
            raise LevelFormatError("mesh deletion does not belong to this cell")
        self.mesh_replacements.pop(mesh.index, None)
        self.mesh_deletions.add(mesh.index)

    def add_mesh_geometry(
        self,
        template_mesh: LevelMesh,
        *,
        name: str,
        vertex_records: Iterable[bytes],
        surfaces: Iterable[RebuiltLevelSurface],
        basis_row_major: Iterable[float],
        translation: Iterable[float],
    ) -> None:
        if (
            template_mesh.index < 0
            or template_mesh.index >= len(self.meshes)
            or self.meshes[template_mesh.index] is not template_mesh
        ):
            raise LevelFormatError("new mesh template does not belong to this cell")
        records = [bytes(record) for record in vertex_records]
        if not records:
            raise LevelFormatError(f"{name}: added mesh has no vertices")
        if len(records) > 0xFFFF:
            raise LevelFormatError(f"{name}: added mesh exceeds the 65,535-vertex index limit")
        if any(len(record) != template_mesh.vertex_stride for record in records):
            raise LevelFormatError(
                f"{name}: added mesh vertex record does not match template stride {template_mesh.vertex_stride}"
            )
        rebuilt_surfaces = list(surfaces)
        if not rebuilt_surfaces:
            raise LevelFormatError(f"{name}: added mesh has no material surfaces")
        for surface_index, surface in enumerate(rebuilt_surfaces):
            if len(surface.parameters) != 5 or len(surface.texture_indices) != 4:
                raise LevelFormatError(f"{name}: surface {surface_index} has invalid material metadata")
            if surface.primitive_type == 4:
                if len(surface.indices) < 3 or len(surface.indices) % 3:
                    raise LevelFormatError(f"{name}: triangle-list surface {surface_index} has invalid indices")
            elif surface.primitive_type == 5:
                if len(surface.indices) < 3:
                    raise LevelFormatError(f"{name}: triangle-strip surface {surface_index} has invalid indices")
            else:
                raise LevelFormatError(f"{name}: unsupported primitive type {surface.primitive_type}")
            if any(index < 0 or index >= len(records) for index in surface.indices):
                raise LevelFormatError(f"{name}: surface {surface_index} references a missing added vertex")
        basis = tuple(float(value) for value in basis_row_major)
        position = tuple(float(value) for value in translation)
        if len(basis) != 9 or len(position) != 3 or not all(math.isfinite(value) for value in basis + position):
            raise LevelFormatError(f"{name}: invalid added-mesh transform")
        self.mesh_additions.append(
            LevelMeshAddition(
                template=template_mesh,
                name=str(name),
                vertex_records=records,
                surfaces=rebuilt_surfaces,
                basis_row_major=basis,
                translation=position,
            )
        )

    def _original_geometry_stream_end(self) -> int:
        if not self.meshes:
            return self.geometry_payload_base
        relative_end = max(
            mesh.vertex_payload_offset + mesh.vertex_count * mesh.vertex_stride
            for mesh in self.meshes
        )
        return self.geometry_payload_base + align(relative_end, 0x20)

    def _mesh_surface_specs(
        self,
        mesh: LevelMesh,
        replacement: LevelMeshReplacement | LevelMeshAddition | None = None,
    ) -> list[RebuiltLevelSurface]:
        if replacement is None:
            replacement = self.mesh_replacements.get(mesh.index)
        if replacement is not None:
            return replacement.surfaces
        result: list[RebuiltLevelSurface] = []
        for surface in mesh.surfaces:
            start = surface.start_index
            end = start + surface.index_count
            indices = list(mesh.indices[start:end])
            result.append(
                RebuiltLevelSurface(
                    flags=int(surface.flags),
                    render_class=int(surface.render_class),
                    parameters=tuple(float(value) for value in surface.parameters),
                    texture_indices=tuple(int(value) for value in surface.texture_indices),
                    indices=indices,
                    primitive_type=int(surface.primitive_type),
                )
            )
        return result

    def _mesh_vertex_records(
        self,
        mesh: LevelMesh,
        replacement: LevelMeshReplacement | LevelMeshAddition | None = None,
    ) -> list[bytes]:
        if replacement is None:
            replacement = self.mesh_replacements.get(mesh.index)
        if replacement is not None:
            return replacement.vertex_records
        start = self.geometry_payload_base + mesh.vertex_payload_offset
        return [
            bytes(self.payload[start + index * mesh.vertex_stride : start + (index + 1) * mesh.vertex_stride])
            for index in range(mesh.vertex_count)
        ]

    def _build_mesh_block(
        self,
        mesh: LevelMesh,
        vertex_payload_offset: int,
        vertex_count: int,
        surfaces: list[RebuiltLevelSurface],
        replacement: LevelMeshReplacement | LevelMeshAddition | None = None,
    ) -> bytes:
        template = bytearray(self.metadata[mesh.record_offset : mesh.record_offset + 0x1A0])
        if len(template) != 0x1A0:
            raise LevelFormatError(f"{mesh.name}: mesh metadata header is truncated")
        if replacement is None:
            replacement = self.mesh_replacements.get(mesh.index)
        serialized_name = replacement.name if replacement is not None else mesh.name
        template[0:0x20] = self._fixed_name(serialized_name)
        index_count = sum(len(surface.indices) for surface in surfaces)
        surface_relative = 0x1A0
        index_relative = align(surface_relative + len(surfaces) * 0x3C, 0x20)
        struct.pack_into("<I", template, 0x24, vertex_count)
        struct.pack_into("<I", template, 0x28, index_count)
        struct.pack_into("<I", template, 0x2C, vertex_payload_offset)
        struct.pack_into("<I", template, 0x7C, len(surfaces))
        struct.pack_into("<I", template, 0xC4, surface_relative)
        struct.pack_into("<I", template, 0xC8, 0)
        struct.pack_into("<I", template, 0xCC, index_relative)
        struct.pack_into("<I", template, 0xD0, index_relative)

        block = bytearray(template)
        combined_indices: list[int] = []
        start_index = 0
        for surface in surfaces:
            count = len(surface.indices)
            if surface.primitive_type == 4:
                primitive_count = count // 3
            else:
                primitive_count = count - 2
            block.extend(
                struct.pack(
                    "<6I5f4I",
                    int(surface.flags),
                    int(surface.render_class),
                    int(surface.primitive_type),
                    int(primitive_count),
                    int(count),
                    int(start_index),
                    *(float(value) for value in surface.parameters),
                    *(int(value) for value in surface.texture_indices),
                )
            )
            combined_indices.extend(int(value) for value in surface.indices)
            start_index += count
        if len(block) < index_relative:
            block.extend(b"\0" * (index_relative - len(block)))
        if combined_indices:
            block.extend(struct.pack(f"<{len(combined_indices)}H", *combined_indices))
        target = align(len(block), 0x20)
        if target > len(block):
            block.extend(b"\0" * (target - len(block)))
        return bytes(block)

    def _root_pointer_fields(self) -> list[int]:
        fields: list[int] = []
        header_end = min(0x80, len(self.metadata))
        for field in range(4, header_end, 4):
            value = self._u32(field)
            if 0x80 <= value < len(self.metadata):
                fields.append(field)
        return fields

    def _replace_root_sections(self, replacements: dict[int, bytes]) -> bytes:
        pointer_fields = self._root_pointer_fields()
        starts = sorted({self._u32(field) for field in pointer_fields})
        missing = set(replacements) - set(starts)
        if missing:
            raise LevelFormatError(f"cell replacement section is not a root metadata section: {sorted(missing)}")
        prefix_end = starts[0]
        output = bytearray(self.metadata[:prefix_end])
        mapping: dict[int, int] = {}
        for index, old_start in enumerate(starts):
            old_end = starts[index + 1] if index + 1 < len(starts) else len(self.metadata)
            mapping[old_start] = len(output)
            replacement = replacements.get(old_start)
            output.extend(replacement if replacement is not None else self.metadata[old_start:old_end])
        for field in pointer_fields:
            old_value = self._u32(field)
            struct.pack_into("<I", output, field, mapping[old_value])
        return bytes(output)

    def _build_transform_section(
        self,
        items: list[tuple[LevelMesh, LevelMeshReplacement | LevelMeshAddition | None]],
    ) -> bytes:
        section = bytearray(struct.pack("<II", len(items), self._u32(self.transform_section + 4)))
        table_offset = len(section)
        section.extend(b"\0" * (len(items) * 4))
        for new_index, (mesh, replacement) in enumerate(items):
            struct.pack_into("<I", section, table_offset + new_index * 4, len(section))
            record = bytearray(self.metadata[mesh.transform.record_offset : mesh.transform.record_offset + 0x50])
            if len(record) != 0x50:
                raise LevelFormatError(f"{mesh.name}: transform record is truncated")
            if isinstance(replacement, LevelMeshAddition):
                struct.pack_into(
                    "<12f",
                    record,
                    0,
                    *(replacement.basis_row_major + replacement.translation),
                )
            # alias.exe 0x00506D8F uses this value as a direct index into the
            # geometry pointer table.  Rebuilding/compacting the table without
            # rewriting +0x40 is the exact stale-reference crash from v0.4.3.
            struct.pack_into("<I", record, 0x40, new_index)
            section.extend(record)
        return bytes(section)

    def _build_cell_descriptor_section(
        self,
        old_to_new: dict[int, int],
        added_transform_indices: list[int],
    ) -> bytes | None:
        if not self.cell_descriptor_section:
            if self.mesh_deletions or self.mesh_additions:
                raise LevelFormatError(
                    f"{self.name}: scene topology changed but the cell has no relocatable descriptor"
                )
            return None

        section_start = self.cell_descriptor_section
        section_end = self._root_section_end(section_start)
        section = bytearray(self.metadata[section_start:section_end])
        descriptor_relative = self.cell_descriptor_offset - section_start
        descriptor = bytearray(section[descriptor_relative:])
        if len(descriptor) < 0xB8:
            raise LevelFormatError(f"{self.name}: cell descriptor is truncated")

        old_count = struct.unpack_from("<I", descriptor, 0x34)[0]
        shape_offset = 0xB8  # hard-coded by alias.exe at 0x00506EAE
        old_shape_end = shape_offset + old_count * 4
        if old_shape_end > len(descriptor):
            raise LevelFormatError(f"{self.name}: cell shape-index array is truncated")
        old_indices = (
            list(struct.unpack_from(f"<{old_count}I", descriptor, shape_offset))
            if old_count
            else []
        )

        remapped: list[int] = []
        for old_index in old_indices:
            if old_index == 0xFFFFFFFF:
                remapped.append(old_index)
                continue
            new_index = old_to_new.get(old_index)
            if new_index is not None:
                remapped.append(new_index)
            elif old_index not in self.mesh_deletions:
                raise LevelFormatError(
                    f"{self.name}: cannot relocate cell transform index {old_index}"
                )
        remapped.extend(added_transform_indices)

        new_array = struct.pack(f"<{len(remapped)}I", *remapped) if remapped else b""
        delta = len(new_array) - old_count * 4
        rebuilt = bytearray(descriptor[:shape_offset])
        rebuilt.extend(new_array)
        rebuilt.extend(descriptor[old_shape_end:])
        struct.pack_into("<I", rebuilt, 0x34, len(remapped))
        struct.pack_into("<I", rebuilt, 0x78, shape_offset)

        # The two other arrays relocated by alias.exe are serialized after the
        # inline shape list in known retail cells.  Move their relative offsets
        # by the same amount while preserving their opaque contents byte-for-byte.
        for pointer_field in (0x80, 0x90):
            old_pointer = struct.unpack_from("<I", descriptor, pointer_field)[0]
            if old_pointer >= old_shape_end:
                struct.pack_into("<I", rebuilt, pointer_field, old_pointer + delta)
            elif shape_offset < old_pointer < old_shape_end:
                raise LevelFormatError(
                    f"{self.name}: descriptor pointer +0x{pointer_field:X} points inside the shape list"
                )

        output = bytearray(section[:descriptor_relative])
        output.extend(rebuilt)
        return bytes(output)

    def _build_replaced_geometry(self, texture_payload: bytes, new_geometry_base: int) -> tuple[bytes, bytes]:
        retained: list[tuple[LevelMesh, LevelMeshReplacement | LevelMeshAddition | None]] = [
            (mesh, self.mesh_replacements.get(mesh.index))
            for mesh in self.meshes
            if mesh.index not in self.mesh_deletions
        ]
        items = [*retained, *((addition.template, addition) for addition in self.mesh_additions)]
        old_to_new = {mesh.index: index for index, (mesh, _) in enumerate(retained)}
        added_transform_indices = list(range(len(retained), len(items)))

        vertex_payload = bytearray()
        mesh_blocks: list[bytes] = []
        for mesh, replacement in items:
            target = align(len(vertex_payload), 0x20)
            if target > len(vertex_payload):
                vertex_payload.extend(b"\0" * (target - len(vertex_payload)))
            vertex_offset = len(vertex_payload)
            records = self._mesh_vertex_records(mesh, replacement)
            for record in records:
                vertex_payload.extend(record)
            surfaces = self._mesh_surface_specs(mesh, replacement)
            mesh_blocks.append(
                self._build_mesh_block(
                    mesh,
                    vertex_offset,
                    len(records),
                    surfaces,
                    replacement,
                )
            )

        geometry = bytearray(struct.pack("<II", len(items), new_geometry_base))
        table_offset = len(geometry)
        geometry.extend(b"\0" * (len(items) * 4))
        target = align(len(geometry), 0x20)
        if target > len(geometry):
            geometry.extend(b"\0" * (target - len(geometry)))
        for index, block in enumerate(mesh_blocks):
            struct.pack_into("<I", geometry, table_offset + index * 4, len(geometry))
            geometry.extend(block)

        original_stream_end = self._original_geometry_stream_end()
        downstream = bytes(self.payload[original_stream_end:])
        # The mesh stream is a self-contained payload section. Preserve any
        # following opaque bytes after the rebuilt stream, but do not require
        # the new geometry to have the original byte size. Exact mesh, vertex,
        # and face counts are deliberately not enforced.
        payload = bytearray(texture_payload[:new_geometry_base])
        payload.extend(vertex_payload)
        payload.extend(downstream)
        transform = self._build_transform_section(items)
        replacements = {
            self.geometry_section: bytes(geometry),
            self.transform_section: transform,
        }
        descriptor = self._build_cell_descriptor_section(old_to_new, added_transform_indices)
        if descriptor is not None:
            replacements[self.cell_descriptor_section] = descriptor
        static_collision = self._build_static_collision_section()
        if static_collision is not None:
            replacements[self.static_collision_section] = static_collision
        metadata = self._replace_root_sections(replacements)
        return metadata, bytes(payload)

    def vertex_record_offset(self, mesh: LevelMesh, vertex_index: int) -> int:
        if vertex_index < 0 or vertex_index >= mesh.vertex_count:
            raise IndexError(vertex_index)
        return self.geometry_payload_base + mesh.vertex_payload_offset + vertex_index * mesh.vertex_stride

    def read_float_tuple(self, mesh: LevelMesh, vertex_index: int, element: VertexElement) -> tuple[float, ...]:
        offset = self.vertex_record_offset(mesh, vertex_index) + element.offset
        if element.data_type == 0:
            return struct.unpack_from("<f", self.payload, offset)
        if element.data_type == 1:
            return struct.unpack_from("<2f", self.payload, offset)
        if element.data_type == 2:
            return struct.unpack_from("<3f", self.payload, offset)
        if element.data_type == 3:
            return struct.unpack_from("<4f", self.payload, offset)
        raise LevelFormatError(f"{mesh.name}: declaration element is not a floating-point tuple")

    def write_float_tuple(
        self, mesh: LevelMesh, vertex_index: int, element: VertexElement, values: Iterable[float]
    ) -> None:
        offset = self.vertex_record_offset(mesh, vertex_index) + element.offset
        values = tuple(float(value) for value in values)
        expected = {0: 1, 1: 2, 2: 3, 3: 4}.get(element.data_type)
        if expected is None or len(values) != expected:
            raise LevelFormatError(f"{mesh.name}: incompatible floating-point vertex element write")
        struct.pack_into(f"<{expected}f", self.payload, offset, *values)

    def read_color(self, mesh: LevelMesh, vertex_index: int, element: VertexElement) -> tuple[float, float, float, float]:
        if element.data_type != 4:
            raise LevelFormatError(f"{mesh.name}: color element is not D3DCOLOR")
        offset = self.vertex_record_offset(mesh, vertex_index) + element.offset
        blue, green, red, alpha = struct.unpack_from("<4B", self.payload, offset)
        return red / 255.0, green / 255.0, blue / 255.0, alpha / 255.0

    def write_color(
        self, mesh: LevelMesh, vertex_index: int, element: VertexElement, color: Iterable[float]
    ) -> None:
        red, green, blue, alpha = (max(0.0, min(1.0, float(value))) for value in color)
        offset = self.vertex_record_offset(mesh, vertex_index) + element.offset
        struct.pack_into(
            "<4B",
            self.payload,
            offset,
            round(blue * 255.0),
            round(green * 255.0),
            round(red * 255.0),
            round(alpha * 255.0),
        )

    def write_transform(
        self,
        mesh: LevelMesh,
        basis_row_major: Iterable[float],
        translation: Iterable[float],
    ) -> None:
        basis = tuple(float(value) for value in basis_row_major)
        position = tuple(float(value) for value in translation)
        if len(basis) != 9 or len(position) != 3 or not all(math.isfinite(value) for value in basis + position):
            raise LevelFormatError(f"{mesh.name}: invalid transform")
        struct.pack_into("<12f", self.metadata, mesh.transform.record_offset, *(basis + position))
        mesh.transform.basis_row_major = basis
        mesh.transform.translation = position

    def write_surface_parameters(self, mesh: LevelMesh, surface_index: int, parameters: Iterable[float]) -> None:
        if surface_index < 0 or surface_index >= len(mesh.surfaces):
            raise IndexError(surface_index)
        values = tuple(float(value) for value in parameters)
        if len(values) != 5 or not all(math.isfinite(value) for value in values):
            raise LevelFormatError(f"{mesh.name}: material parameters must contain five finite floats")
        surface = mesh.surfaces[surface_index]
        struct.pack_into("<5f", self.metadata, surface.record_offset + 0x18, *values)
        surface.parameters = values

    def build(self) -> tuple[bytes, bytes]:
        # Texture rebuilding may move the geometry base. Any scene-topology
        # change rebuilds the compact geometry and transform tables together,
        # then relocates every decoded transform reference used by alias.exe.
        payload, new_geometry_base = self._build_texture_payload()
        if self.mesh_replacements or self.mesh_deletions or self.mesh_additions:
            return self._build_replaced_geometry(payload, new_geometry_base)
        if new_geometry_base != self.geometry_payload_base:
            self.geometry_payload_base = new_geometry_base
        static_collision = self._build_static_collision_section()
        if static_collision is not None:
            metadata = self._replace_root_sections({
                self.static_collision_section: static_collision,
            })
            return metadata, payload
        return bytes(self.metadata), payload


class AllTextureDocument(SplitTextureDocument):
    def __init__(self, wrapper: bytes, payload: bytes, name: str, payload_entry_offset: int = 0) -> None:
        if len(wrapper) < 0x60:
            raise LevelFormatError(f"{name}: ALL wrapper is too small")
        metadata_size = struct.unpack_from("<I", wrapper, 0x50)[0]
        declared_payload = struct.unpack_from("<I", wrapper, 0x54)[0]
        if 0x60 + metadata_size > len(wrapper):
            raise LevelFormatError(f"{name}: ALL metadata lies outside wrapper")
        if declared_payload != len(payload):
            raise LevelFormatError(f"{name}: ALL paired payload size does not match header")
        self.name = name
        self.wrapper = bytearray(wrapper)
        self.original_wrapper = bytes(wrapper)
        self.inner_size = metadata_size
        super().__init__(
            wrapper[0x60 : 0x60 + metadata_size],
            payload,
            kind="DLWS",
            payload_entry_offset=payload_entry_offset,
        )

    def build_wrapped(self) -> tuple[bytes, bytes]:
        metadata, payload = self.build()
        if len(metadata) != self.inner_size:
            raise LevelFormatError(f"{self.name}: embedded DLWS metadata size changed")
        self.wrapper[0x60 : 0x60 + self.inner_size] = metadata
        struct.pack_into("<I", self.wrapper, 0x54, len(payload))
        return bytes(self.wrapper), payload


class SequentialAllDocument:
    """Sequential resource table used by HACK.ALL and standalone ALL files."""

    def __init__(self, metadata: bytes, payload: bytes, name: str = "ALL") -> None:
        self.name = name
        self.metadata = bytearray(metadata)
        self.payload = bytes(payload)
        self.original_metadata = bytes(metadata)
        self.original_payload = bytes(payload)
        self.textures: list[LevelTexture] = []
        self.resources: list[dict] = []
        self.payload_tail = b""
        self._parse()

    def _parse(self) -> None:
        if len(self.metadata) < 0x10:
            raise LevelFormatError(f"{self.name}: ALL metadata is truncated")
        count = struct.unpack_from("<I", self.metadata, 0)[0]
        if count > 8192:
            raise LevelFormatError(f"{self.name}: implausible ALL resource count")
        table_end = 0x10 + count * 0x48
        descriptor_end = table_end + count * 0x2C
        if descriptor_end > len(self.metadata):
            raise LevelFormatError(f"{self.name}: ALL tables lie outside metadata")
        cursor = 0
        texture_index = 0
        for index in range(count):
            record = 0x10 + index * 0x48
            name = bytes(self.metadata[record:record + 0x40]).split(b"\0", 1)[0].decode("ascii", "replace")
            size = struct.unpack_from("<I", self.metadata, record + 0x44)[0]
            if cursor + size > len(self.payload):
                raise LevelFormatError(f"{name}: ALL payload lies outside the entry")
            data = self.payload[cursor:cursor + size]
            descriptor = table_end + index * 0x2C
            resource = {
                "index": index, "name": name, "record": record, "descriptor": descriptor,
                "data": data, "texture_index": None,
            }
            if data[:4] == b"DDS ":
                info = read_dds_info(data)
                self.textures.append(LevelTexture(
                    texture_index, name, descriptor, format=info.alias_format, width=info.width,
                    height=info.height, size=size, payload_offset=cursor, dds=data, kind="DDS",
                ))
                resource["texture_index"] = texture_index
                texture_index += 1
            self.resources.append(resource)
            cursor += size
        self.payload_tail = self.payload[cursor:]

    def replace_texture(self, texture_index: int, replacement: bytes) -> None:
        if texture_index < 0 or texture_index >= len(self.textures):
            raise IndexError(texture_index)
        self.textures[texture_index].dds = normalize_dds(replacement)

    def build_split(self) -> tuple[bytes, bytes]:
        output = bytearray()
        texture_by_index = {item.index: item for item in self.textures}
        for resource in self.resources:
            texture_index = resource["texture_index"]
            if texture_index is None:
                data = resource["data"]
            else:
                texture = texture_by_index[texture_index]
                data = normalize_dds(texture.dds)
                info = read_dds_info(data)
                descriptor = resource["descriptor"]
                struct.pack_into("<I", self.metadata, descriptor + 0x14, info.alias_format)
                struct.pack_into("<I", self.metadata, descriptor + 0x18, info.width)
                struct.pack_into("<I", self.metadata, descriptor + 0x1C, info.height)
                struct.pack_into("<I", self.metadata, descriptor + 0x28, len(data))
            struct.pack_into("<I", self.metadata, resource["record"] + 0x44, len(data))
            output.extend(data)
        output.extend(self.payload_tail)
        return bytes(self.metadata), bytes(output)


class LevelCatPair:
    def __init__(self, metadata_path: str | Path, payload_path: str | Path) -> None:
        self.metadata_path = Path(metadata_path)
        self.payload_path = Path(payload_path)
        self.metadata_archive = CatArchive(self.metadata_path)
        self.payload_archive = CatArchive(self.payload_path)
        self.cells: dict[str, CellDocument] = {}
        self.all_resources: dict[str, object] = {}
        self._parse()

    @staticmethod
    def _key(index: int, name: str) -> str:
        return f"{index:03d} {name}"

    def _parse(self) -> None:
        if len(self.metadata_archive.entries) != len(self.payload_archive.entries):
            raise LevelFormatError("_s.cat and _p.cat have different physical entry counts")
        for metadata_entry, payload_entry in zip(self.metadata_archive.entries, self.payload_archive.entries):
            if metadata_entry.name.lower() != payload_entry.name.lower():
                raise LevelFormatError(
                    f"CAT entry {metadata_entry.index} name differs between archives: "
                    f"{metadata_entry.name!r} / {payload_entry.name!r}"
                )
            key = self._key(metadata_entry.index, metadata_entry.name)
            data = metadata_entry.payload
            payload = payload_entry.payload
            if data.startswith(b"DLWC"):
                document = CellDocument(data, payload, key, payload_entry.original_offset)
                document.cat_index = metadata_entry.index
                document.source_name = metadata_entry.name
                self.cells[key] = document
            elif data.startswith(b"DLWS"):
                document = SplitTextureDocument(data, payload, kind="DLWS", payload_entry_offset=payload_entry.original_offset)
                document.name = key
                document.cat_index = metadata_entry.index
                document.source_name = metadata_entry.name
                self.all_resources[key] = document
            elif len(data) >= 0x64 and data[0x60:0x64] == b"DLWS":
                document = AllTextureDocument(data, payload, key, payload_entry.original_offset)
                document.cat_index = metadata_entry.index
                document.source_name = metadata_entry.name
                self.all_resources[key] = document
            else:
                document = SequentialAllDocument(data, payload, key)
                document.cat_index = metadata_entry.index
                document.source_name = metadata_entry.name
                self.all_resources[key] = document

    def documents(self) -> list[object]:
        return [*self.cells.values(), *self.all_resources.values()]

    def _has_changes(self) -> bool:
        for document in self.documents():
            if isinstance(document, AllTextureDocument):
                if (bytes(document.wrapper) != document.original_wrapper or
                    bytes(document.metadata) != document.original_metadata or
                    bytes(document.payload) != document.original_payload):
                    return True
                for texture in document.textures:
                    if texture.kind == "DDS" and document.original_payload[
                        texture.payload_offset:texture.payload_offset + texture.size
                    ] != texture.dds:
                        return True
            elif isinstance(document, SequentialAllDocument):
                if (bytes(document.metadata) != document.original_metadata or
                    bytes(document.payload) != document.original_payload or
                    any(texture.dds != next((r["data"] for r in document.resources
                                             if r["texture_index"] == texture.index), texture.dds)
                        for texture in document.textures)):
                    return True
            else:
                if (bytes(document.metadata) != document.original_metadata or
                    bytes(document.payload) != document.original_payload or
                    bool(getattr(document, "mesh_replacements", {})) or
                    bool(getattr(document, "mesh_deletions", set())) or
                    bool(getattr(document, "mesh_additions", [])) or
                    bool(getattr(document, "static_collision_additions", []))):
                    return True
                for texture in document.textures:
                    if texture.kind == "DDS" and document.original_payload[
                        texture.payload_offset:texture.payload_offset + texture.size
                    ] != texture.dds:
                        return True
        return False

    def build_archives(self) -> tuple[bytes, bytes]:
        if not self._has_changes():
            return self.metadata_path.read_bytes(), self.payload_path.read_bytes()
        metadata = CatArchive(self.metadata_path, self.metadata_path.read_bytes())
        payload = CatArchive(self.payload_path, self.payload_path.read_bytes())
        for document in self.cells.values():
            built_metadata, built_payload = document.build()
            index = int(document.cat_index)
            metadata.entries[index].payload = built_metadata
            payload.entries[index].payload = built_payload
        for document in self.all_resources.values():
            index = int(document.cat_index)
            if isinstance(document, AllTextureDocument):
                built_metadata, built_payload = document.build_wrapped()
            elif isinstance(document, SequentialAllDocument):
                built_metadata, built_payload = document.build_split()
            else:
                built_metadata, built_payload = document.build()
            metadata.entries[index].payload = built_metadata
            payload.entries[index].payload = built_payload
        metadata_bytes = metadata.to_bytes()
        payload_bytes = payload.to_bytes()
        CatArchive(self.metadata_path, metadata_bytes)
        CatArchive(self.payload_path, payload_bytes)
        return metadata_bytes, payload_bytes

    def exact_roundtrip(self) -> bool:
        metadata, payload = self.build_archives()
        return metadata == self.metadata_path.read_bytes() and payload == self.payload_path.read_bytes()


class MasterSceneDocument:
    COLLISION_NAME = re.compile(br"(?:Collide_|Col_|ECol_|FCol_)[A-Za-z0-9_]+\0")
    COLLISION_RECORD_SIZE = 0xD8
    COLLISION_NAME_OFFSET = 0x58
    COLLISION_ENABLE_OFFSET = 0x00
    COLLISION_CENTER_OFFSET = 0x08
    COLLISION_EXTENTS_OFFSET = 0x14
    COLLISION_SHAPE_OFFSET = 0x20

    def __init__(self, path: str | Path, data: bytes | None = None) -> None:
        self.path = Path(path)
        self.data = bytearray(self.path.read_bytes() if data is None else data)
        if self.data[:4] != b"DLWM":
            raise LevelFormatError("level WLD does not begin with DLWM")
        self.collisions: list[CollisionRecord] = []
        self._parse_collisions()

    def _parse_collisions(self) -> None:
        """Parse the engine's 0xD8-byte DLWM collision records.

        The name is stored at record +0x58.  v0.4.3-v0.4.6 incorrectly
        treated the name itself as the record start and then read the AABB at
        name +0x80, which is exactly the *next* record.  That shifted every
        collision by one, omitted the last record in each cell list and made
        deletion clear an unrelated field.
        """
        seen_offsets: set[int] = set()
        records: list[CollisionRecord] = []
        for match in self.COLLISION_NAME.finditer(self.data):
            name_offset = match.start()
            record_offset = name_offset - self.COLLISION_NAME_OFFSET
            if record_offset < 0 or record_offset in seen_offsets:
                continue
            if record_offset + self.COLLISION_RECORD_SIZE > len(self.data):
                continue

            # The fixed-name field must begin exactly at +0x58.  This rejects
            # incidental copies of collision names in lookup/index tables.
            name_bytes = bytes(
                self.data[
                    record_offset + self.COLLISION_NAME_OFFSET :
                    record_offset + self.COLLISION_NAME_OFFSET + 0x20
                ]
            ).split(b"\0", 1)[0]
            try:
                name = name_bytes.decode("ascii")
            except UnicodeDecodeError:
                continue
            if not name or name_offset != record_offset + self.COLLISION_NAME_OFFSET:
                continue

            enabled_marker = struct.unpack_from(
                "<I", self.data, record_offset + self.COLLISION_ENABLE_OFFSET
            )[0]
            if enabled_marker not in (0, 1):
                continue
            center = struct.unpack_from(
                "<3f", self.data, record_offset + self.COLLISION_CENTER_OFFSET
            )
            extents = struct.unpack_from(
                "<3f", self.data, record_offset + self.COLLISION_EXTENTS_OFFSET
            )
            if not all(math.isfinite(value) for value in center + extents):
                continue
            # Real Alias collision boxes have meaningful positive half-extents.
            # Requiring a small non-subnormal minimum rejects the integer tables
            # that v0.4.6 accidentally interpreted as float boxes.
            if any(value <= 1.0e-6 or value > 100000.0 for value in extents):
                continue
            shape_type = struct.unpack_from(
                "<I", self.data, record_offset + self.COLLISION_SHAPE_OFFSET
            )[0]
            if shape_type > 0x10000:
                continue
            records.append(
                CollisionRecord(
                    index=0,
                    name=name,
                    record_offset=record_offset,
                    center=tuple(center),
                    extents=tuple(extents),
                    shape_type=shape_type,
                    enabled=bool(enabled_marker),
                )
            )
            seen_offsets.add(record_offset)

        records.sort(key=lambda item: item.record_offset)
        for index, collision in enumerate(records):
            collision.index = index
        self.collisions = records

    def legacy_shifted_collision_targets(self) -> list[int]:
        """Return the real record offsets represented by v0.4.6 helpers.

        v0.4.6 used a collision name offset as if it were the record start.
        Its AABB read at name +0x80 therefore came from the following 0xD8
        record.  Reproducing that index list lets v0.4.7 migrate an existing
        .blend in place, preserving deleted or edited collision helpers.
        """
        valid = {collision.record_offset: collision for collision in self.collisions}
        targets: list[int] = []
        seen_name_offsets: set[int] = set()
        for match in self.COLLISION_NAME.finditer(self.data):
            name_offset = match.start()
            if name_offset in seen_name_offsets or name_offset + 0xC0 > len(self.data):
                continue
            target_offset = name_offset + 0x80
            target = valid.get(target_offset)
            if target is None or not target.enabled:
                continue
            # Match the old parser's finite/positive AABB gate so its sequential
            # alias_collision_index values line up exactly with this list.
            center = struct.unpack_from("<3f", self.data, name_offset + 0x88)
            extents = struct.unpack_from("<3f", self.data, name_offset + 0x94)
            if not all(math.isfinite(value) for value in center + extents):
                continue
            if any(value <= 0.0 or value > 100000.0 for value in extents):
                continue
            targets.append(target_offset)
            seen_name_offsets.add(name_offset)
        return targets

    def disable_collision(self, collision: CollisionRecord) -> None:
        # alias.exe consumes the enable marker at the beginning of each 0xD8
        # collision record.  Clearing record +0x00 disables that exact box
        # without compacting the DLWM scene or disturbing neighbouring records.
        struct.pack_into(
            "<I", self.data, collision.record_offset + self.COLLISION_ENABLE_OFFSET, 0
        )
        collision.enabled = False

    def write_collision(
        self,
        collision: CollisionRecord,
        center: Iterable[float],
        extents: Iterable[float],
    ) -> None:
        center_values = tuple(float(value) for value in center)
        extent_values = tuple(float(value) for value in extents)
        if len(center_values) != 3 or len(extent_values) != 3:
            raise LevelFormatError("collision center and extents must each contain three values")
        if not all(math.isfinite(value) for value in center_values + extent_values):
            raise LevelFormatError(f"{collision.name}: collision contains non-finite values")
        if any(value <= 0.0 for value in extent_values):
            raise LevelFormatError(f"{collision.name}: collision extents must remain positive")
        struct.pack_into(
            "<3f", self.data, collision.record_offset + self.COLLISION_CENTER_OFFSET, *center_values
        )
        struct.pack_into(
            "<3f", self.data, collision.record_offset + self.COLLISION_EXTENTS_OFFSET, *extent_values
        )
        collision.center = center_values
        collision.extents = extent_values

    def to_bytes(self) -> bytes:
        return bytes(self.data)


def topology_signature(triangles: Iterable[tuple[int, int, int]]) -> Counter[tuple[int, int, int]]:
    return Counter(tuple(sorted(int(value) for value in triangle)) for triangle in triangles)


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
