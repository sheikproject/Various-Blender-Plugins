"""Binary parsers for the Xbox Dance Dance Revolution Ultramix DDM/ANI formats.

The series contains several incompatible DDM serializations despite sharing the
same extension:

* Ultramix 1/2 fixed-layout ``srdd`` skinned models.
* Ultramix 3 simple multi-material ``srdd`` models.
* Ultramix 4 versioned/rich ``srdd`` models with four bone influences.
* DDR Universe 1-3 rich ``srdd`` models with four bone influences and
  per-draw 30-entry matrix palettes.
* Simple ``mrdd`` static models (versions 0x112 and 0x152).
* Ultramix 4 / Universe rich ``mrdd`` static models (0x112, 0x152 and
  flat 0x1C2).

ANI track serialization is shared by Ultramix and Universe. Detection is structural
and validates the complete file; filenames are never used to choose a parser.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import struct
from typing import Callable




def default_ani_sample_rate(family: str, layout: str) -> float:
    """Return the native ANI sampling rate for a parsed model family.

    UM1-UM3 break animations contain roughly twice as many samples as the
    equivalent UM4/Universe clips. The later rich DDM generation is sampled at
    15 Hz; early Ultramix animations are sampled at 30 Hz. ANI files do not
    carry an explicit rate, so the imported model family is the reliable
    discriminator.
    """
    family_key = (family or "").casefold()
    layout_key = (layout or "").casefold()
    if layout_key in {"um4_rich_srdd", "universe_rich_srdd"}:
        return 15.0
    if "ultramix 4" in family_key or "universe" in family_key:
        return 15.0
    return 30.0

class FormatError(ValueError):
    """Raised when a file does not match a supported DDM/ANI structure."""


class Reader:
    def __init__(self, data: bytes, source: str = "<memory>") -> None:
        self.data = data
        self.source = source
        self.pos = 0

    def remaining(self) -> int:
        return len(self.data) - self.pos

    def seek(self, pos: int) -> None:
        if pos < 0 or pos > len(self.data):
            raise FormatError(f"{self.source}: invalid seek 0x{pos:X}")
        self.pos = pos

    def read(self, size: int) -> bytes:
        if size < 0 or self.pos + size > len(self.data):
            raise FormatError(
                f"{self.source}: truncated at 0x{self.pos:X}; "
                f"wanted {size} bytes, {self.remaining()} remain"
            )
        value = self.data[self.pos:self.pos + size]
        self.pos += size
        return value

    def unpack(self, fmt: str):
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))

    def u32(self) -> int:
        return self.unpack("<I")[0]

    def i32(self) -> int:
        return self.unpack("<i")[0]

    def f32(self) -> float:
        return self.unpack("<f")[0]


@dataclass(slots=True)
class DDMSubmesh:
    header: bytes
    material_block: bytes
    material_name: str
    shader_name: str
    first_index: int
    triangle_count: int
    # Rich UM4 / Universe draw ranges use a local matrix palette. Vertex bone
    # slots index this table, not the file-wide bone array. Earlier importers
    # ignored it and consequently assigned shoes to hips, fingers to hair, and
    # other delightful anatomical innovations.
    bone_palette: tuple[int, ...] = ()


@dataclass(slots=True)
class DDMBone:
    name: str
    inverse_bind_row_major: tuple[float, ...]
    shader_slot: int


@dataclass(slots=True)
class DDMVertex:
    position: tuple[float, float, float]
    normal: tuple[float, float, float]
    uv: tuple[float, float]
    color: int | None = None
    bone_slots: tuple[float, ...] = ()
    bone_weights: tuple[float, ...] = ()

    # Compatibility properties for scripts written against plug-in v1.x.
    @property
    def bone_slot_1(self) -> float | None:
        return self.bone_slots[0] if self.bone_slots else None

    @property
    def bone_slot_2(self) -> float | None:
        return self.bone_slots[1] if len(self.bone_slots) > 1 else None

    @property
    def weight_1(self) -> float | None:
        return self.bone_weights[0] if self.bone_weights else None


@dataclass(slots=True)
class DDMModel:
    magic: str
    version: int | None
    submeshes: list[DDMSubmesh]
    bones: list[DDMBone]
    indices: list[int]
    vertices: list[DDMVertex]
    source_size: int
    layout: str
    family: str
    coordinate_space: str
    vertex_format: str
    model_matrix_row_major: tuple[float, ...] | None = None
    early_scale_value: float | None = None

    @property
    def skinned(self) -> bool:
        return self.magic == "srdd"


@dataclass(slots=True)
class ANITrack:
    name: str
    quaternions: list[tuple[float, float, float, float]]
    translations: list[tuple[float, float, float]]


@dataclass(slots=True)
class ANIAnimation:
    tracks: list[ANITrack]
    frame_count: int
    source_size: int


def _cstring(blob: bytes) -> str:
    return blob.split(b"\0", 1)[0].decode("ascii", errors="replace")


def _plausible_count(value: int, maximum: int, label: str, source: str) -> int:
    if value < 0 or value > maximum:
        raise FormatError(f"{source}: implausible {label} {value}")
    return value


def _read_bones(r: Reader, count: int) -> list[DDMBone]:
    bones: list[DDMBone] = []
    for _ in range(count):
        matrix = tuple(r.unpack("<16f"))
        if not all(math.isfinite(v) for v in matrix):
            raise FormatError(f"{r.source}: non-finite inverse-bind matrix")
        name = _cstring(r.read(0x40))
        shader_slot = r.i32()
        bones.append(DDMBone(name, matrix, shader_slot))
    return bones


def _read_indices(r: Reader, count: int, pad_odd: bool = False) -> list[int]:
    indices = list(r.unpack(f"<{count}H")) if count else []
    if pad_odd and (count & 1):
        r.read(2)
    return indices


def _validate_model(model: DDMModel, source: str) -> DDMModel:
    vertex_count = len(model.vertices)
    index_count = len(model.indices)
    for i, idx in enumerate(model.indices):
        if idx >= vertex_count:
            raise FormatError(
                f"{source}: index {i} references vertex {idx}, "
                f"but only {vertex_count} vertices exist"
            )
    for i, sub in enumerate(model.submeshes):
        if sub.first_index < 0 or sub.triangle_count < 0:
            raise FormatError(f"{source}: negative range in submesh {i}")
        end = sub.first_index + sub.triangle_count * 3
        if end > index_count:
            raise FormatError(
                f"{source}: submesh {i} index range [{sub.first_index}, {end}) "
                f"exceeds index count {index_count}"
            )
    for i, vertex in enumerate(model.vertices):
        values = (*vertex.position, *vertex.normal, *vertex.uv, *vertex.bone_slots, *vertex.bone_weights)
        if not all(math.isfinite(v) for v in values):
            raise FormatError(f"{source}: vertex {i} contains a non-finite value")
        if vertex.bone_slots and len(vertex.bone_slots) != len(vertex.bone_weights):
            raise FormatError(f"{source}: vertex {i} has mismatched bone slots and weights")
    return model


def _early_srdd_dimensions(data: bytes) -> tuple[int, int, int] | None:
    """Return dimensions only if data exactly matches the UM1/UM2 layout."""
    if len(data) < 0x150 or data[:4] != b"srdd":
        return None
    try:
        matrix = struct.unpack_from("<16f", data, 4)
        scale_value = struct.unpack_from("<f", data, 0x44)[0]
        bone_count = struct.unpack_from("<I", data, 0x148)[0]
    except struct.error:
        return None
    if not all(math.isfinite(v) for v in matrix) or not math.isfinite(scale_value):
        return None
    if not (1 <= bone_count <= 4096):
        return None
    pos = 0x14C + bone_count * 0x84
    if pos + 4 > len(data):
        return None
    index_count = struct.unpack_from("<I", data, pos)[0]
    if not (1 <= index_count <= 100_000_000):
        return None
    pos += 4 + index_count * 2
    if pos + 4 > len(data):
        return None
    vertex_count = struct.unpack_from("<I", data, pos)[0]
    if not (1 <= vertex_count <= 100_000_000):
        return None
    pos += 4 + vertex_count * 44
    if pos != len(data):
        return None
    return bone_count, index_count, vertex_count


def _parse_early_srdd(data: bytes, source: str) -> DDMModel:
    dims = _early_srdd_dimensions(data)
    if dims is None:
        raise FormatError(f"{source}: not a fixed-layout UM1/UM2 srdd")
    bone_count, index_count, vertex_count = dims
    r = Reader(data, source)
    r.read(4)
    model_matrix = tuple(r.unpack("<16f"))
    scale_value = r.f32()
    material_block = r.read(0x100)
    material_name = _cstring(material_block)
    if r.u32() != bone_count:
        raise FormatError(f"{source}: inconsistent early bone count")
    bones = _read_bones(r, bone_count)
    if r.u32() != index_count:
        raise FormatError(f"{source}: inconsistent early index count")
    indices = _read_indices(r, index_count)
    if r.u32() != vertex_count:
        raise FormatError(f"{source}: inconsistent early vertex count")
    vertices: list[DDMVertex] = []
    for _ in range(vertex_count):
        v = r.unpack("<3f3f2f3f")
        weight = float(v[10])
        vertices.append(DDMVertex(
            position=tuple(v[0:3]), normal=tuple(v[3:6]), uv=tuple(v[6:8]),
            bone_slots=(v[8], v[9]), bone_weights=(weight, 1.0 - weight),
        ))
    if r.remaining():
        raise FormatError(f"{source}: {r.remaining()} trailing bytes")
    if index_count % 3:
        raise FormatError(f"{source}: index count {index_count} is not divisible by three")
    model = DDMModel(
        magic="srdd", version=None,
        submeshes=[DDMSubmesh(b"early_srdd", material_block, material_name, "", 0, index_count // 3)],
        bones=bones, indices=indices, vertices=vertices, source_size=len(data),
        layout="um1_um2_fixed_srdd", family="DDR Ultramix 1/2",
        coordinate_space="z_up", vertex_format="skinned_2x44",
        model_matrix_row_major=model_matrix, early_scale_value=scale_value,
    )
    return _validate_model(model, source)


def _parse_simple_ddm(data: bytes, source: str) -> DDMModel:
    """Parse the simple UM1-UM3 mrdd and UM3 srdd layouts."""
    r = Reader(data, source)
    magic_b = r.read(4)
    if magic_b not in (b"mrdd", b"srdd"):
        raise FormatError(f"{source}: unsupported DDM magic {magic_b!r}")
    magic = magic_b.decode("ascii")
    version: int | None = None
    if magic_b == b"mrdd":
        version = r.u32()
        if version not in (0x112, 0x152):
            raise FormatError(f"{source}: not a simple static DDM version")
    submesh_count = _plausible_count(r.u32(), 100_000, "submesh count", source)
    submeshes: list[DDMSubmesh] = []
    for _ in range(submesh_count):
        header = r.read(0x44)
        material_block = r.read(0x100)
        first_index = r.u32()
        triangle_count = r.u32()
        submeshes.append(DDMSubmesh(
            header, material_block, _cstring(material_block), "", first_index, triangle_count
        ))
    bones: list[DDMBone] = []
    if magic_b == b"srdd":
        bone_count = _plausible_count(r.u32(), 10_000, "bone count", source)
        bones = _read_bones(r, bone_count)
    index_count = _plausible_count(r.u32(), 100_000_000, "index count", source)
    indices = _read_indices(r, index_count)
    vertex_count = _plausible_count(r.u32(), 100_000_000, "vertex count", source)
    vertices: list[DDMVertex] = []
    if magic_b == b"srdd":
        for _ in range(vertex_count):
            v = r.unpack("<3f3f2f3f")
            w = float(v[10])
            vertices.append(DDMVertex(
                tuple(v[0:3]), tuple(v[3:6]), tuple(v[6:8]),
                bone_slots=(v[8], v[9]), bone_weights=(w, 1.0 - w),
            ))
        vertex_format = "skinned_2x44"
        layout = "um3_simple_srdd"
        family = "DDR Ultramix 3"
    elif version == 0x112:
        for _ in range(vertex_count):
            v = r.unpack("<3f3f2f")
            vertices.append(DDMVertex(tuple(v[0:3]), tuple(v[3:6]), tuple(v[6:8])))
        vertex_format = "static_0x112_32"
        layout = "um1_um3_simple_mrdd"
        family = "DDR Ultramix 1-3"
    else:
        for _ in range(vertex_count):
            v = r.unpack("<3f3fI2f")
            vertices.append(DDMVertex(tuple(v[0:3]), tuple(v[3:6]), tuple(v[7:9]), color=v[6]))
        vertex_format = "static_0x152_36"
        layout = "um1_um3_simple_mrdd"
        family = "DDR Ultramix 1-3"
    if r.remaining():
        raise FormatError(f"{source}: simple layout leaves {r.remaining()} trailing bytes")
    model = DDMModel(
        magic, version, submeshes, bones, indices, vertices, len(data),
        layout, family, "z_up", vertex_format,
    )
    return _validate_model(model, source)



def _decode_rich_palette(header: bytes, source: str) -> tuple[int, ...]:
    """Decode a rich DDM draw-range matrix palette.

    The 0x40-byte range header is:
        uint32 palette_count
        uint16 global_bone_indices[30]

    Unused entries are 0xFFFF. Vertices store local palette indices as floats.
    """
    if len(header) != 0x40:
        raise FormatError(f"{source}: rich range header is not 0x40 bytes")
    count = struct.unpack_from("<I", header, 0)[0]
    if count > 30:
        raise FormatError(f"{source}: rich bone palette count {count} exceeds 30")
    entries = struct.unpack_from("<30H", header, 4)
    palette = tuple(int(value) for value in entries[:count])
    if any(value == 0xFFFF for value in palette):
        raise FormatError(f"{source}: 0xFFFF appears inside active bone palette")
    trailing = entries[count:]
    if any(value not in (0, 0xFFFF) for value in trailing):
        raise FormatError(f"{source}: non-padding values after rich bone palette")
    return palette


def _resolved_palette_vertices(
    vertices: list[DDMVertex],
    indices: list[int],
    submeshes: list[DDMSubmesh],
    bones: list[DDMBone],
    source: str,
) -> list[DDMVertex]:
    """Resolve local rich-format palette slots to file-wide bone indices."""
    resolved: list[tuple[tuple[float, ...], tuple[float, ...]] | None] = [None] * len(vertices)

    for submesh_index, submesh in enumerate(submeshes):
        palette = submesh.bone_palette
        if not palette:
            raise FormatError(f"{source}: rich skinned submesh {submesh_index} has no bone palette")
        if any(global_index >= len(bones) for global_index in palette):
            bad = max(global_index for global_index in palette if global_index >= len(bones))
            raise FormatError(
                f"{source}: submesh {submesh_index} palette references bone {bad}, "
                f"but only {len(bones)} bones exist"
            )
        begin = submesh.first_index
        end = begin + submesh.triangle_count * 3
        for vertex_index in indices[begin:end]:
            vertex = vertices[vertex_index]
            global_slots: list[float] = []
            global_weights: list[float] = []
            for raw_slot, raw_weight in zip(vertex.bone_slots, vertex.bone_weights):
                weight = float(raw_weight)
                if weight <= 1.0e-8:
                    continue
                local_slot = int(round(float(raw_slot)))
                if abs(float(raw_slot) - local_slot) > 1.0e-4:
                    raise FormatError(
                        f"{source}: vertex {vertex_index} has non-integral local bone slot {raw_slot}"
                    )
                if local_slot < 0 or local_slot >= len(palette):
                    raise FormatError(
                        f"{source}: vertex {vertex_index} uses local bone slot {local_slot}, "
                        f"outside submesh {submesh_index} palette size {len(palette)}"
                    )
                global_slots.append(float(palette[local_slot]))
                global_weights.append(weight)

            while len(global_slots) < len(vertex.bone_slots):
                global_slots.append(-1.0)
                global_weights.append(0.0)
            candidate = (tuple(global_slots), tuple(global_weights))
            previous = resolved[vertex_index]
            if previous is not None:
                old_slots, old_weights = previous
                if old_slots != candidate[0] or any(
                    abs(a - b) > 1.0e-6 for a, b in zip(old_weights, candidate[1])
                ):
                    raise FormatError(
                        f"{source}: vertex {vertex_index} is shared by draw ranges "
                        "with conflicting bone palettes"
                    )
            else:
                resolved[vertex_index] = candidate

    output: list[DDMVertex] = []
    for index, vertex in enumerate(vertices):
        mapping = resolved[index]
        if mapping is None:
            output.append(vertex)
            continue
        slots, weights = mapping
        output.append(DDMVertex(
            position=vertex.position,
            normal=vertex.normal,
            uv=vertex.uv,
            color=vertex.color,
            bone_slots=slots,
            bone_weights=weights,
        ))
    return output


def _rich_skinned_family(bones: list[DDMBone]) -> tuple[str, str]:
    """Identify the rich skinned generation from structural bone signatures."""
    normalized = {
        "".join(ch for ch in bone.name.casefold() if ch.isalnum())
        for bone in bones
    }
    universe_markers = {
        "leftforearmroll", "rightforearmroll",
        "leftlegroll", "rightlegroll",
        "lfinger1a", "rfinger1a",
        "mfronthairknota",
    }
    if len(bones) >= 80 or len(normalized & universe_markers) >= 3:
        return "universe_rich_srdd", "DDR Universe 1-3"
    return "um4_rich_srdd", "DDR Ultramix 4"


def _parse_um4_rich_srdd(data: bytes, source: str) -> DDMModel:
    r = Reader(data, source)
    if r.read(4) != b"srdd":
        raise FormatError(f"{source}: not srdd")
    version = r.u32()
    if version not in (0x112, 0x152, 0x1C2):
        raise FormatError(f"{source}: unsupported rich srdd version 0x{version:X}")
    group_count = _plausible_count(r.u32(), 100_000, "material group count", source)
    submeshes: list[DDMSubmesh] = []
    for _ in range(group_count):
        shader_blob = r.read(0x40)
        shader_name = _cstring(shader_blob)
        unknown = r.read(0x4C)
        material_block = r.read(0x100)
        material_name = _cstring(material_block)
        range_count = _plausible_count(r.u32(), 100_000, "material range count", source)
        for _range in range(range_count):
            range_header = r.read(0x40)
            palette = _decode_rich_palette(range_header, source)
            first_index = r.u32()
            triangle_count = r.u32()
            submeshes.append(DDMSubmesh(
                shader_blob + unknown + range_header,
                material_block, material_name, shader_name, first_index, triangle_count,
                palette,
            ))
    bone_count = _plausible_count(r.u32(), 10_000, "bone count", source)
    bones = _read_bones(r, bone_count)
    index_count = _plausible_count(r.u32(), 100_000_000, "index count", source)
    indices = _read_indices(r, index_count, pad_odd=True)
    vertex_count = _plausible_count(r.u32(), 100_000_000, "vertex count", source)
    vertices: list[DDMVertex] = []
    for _ in range(vertex_count):
        v = r.unpack("<16f")
        vertices.append(DDMVertex(
            position=tuple(v[0:3]), normal=tuple(v[3:6]), uv=tuple(v[6:8]),
            bone_slots=tuple(v[8:12]), bone_weights=tuple(v[12:16]),
        ))
    if r.remaining():
        raise FormatError(f"{source}: rich srdd leaves {r.remaining()} trailing bytes")
    vertices = _resolved_palette_vertices(vertices, indices, submeshes, bones, source)
    layout, family = _rich_skinned_family(bones)
    model = DDMModel(
        "srdd", version, submeshes, bones, indices, vertices, len(data),
        layout, family, "y_up", "skinned_4x64_palette",
    )
    return _validate_model(model, source)


def _parse_um4_rich_mrdd(data: bytes, source: str) -> DDMModel:
    r = Reader(data, source)
    if r.read(4) != b"mrdd":
        raise FormatError(f"{source}: not mrdd")
    version = r.u32()
    if version not in (0x112, 0x152, 0x1C2):
        raise FormatError(f"{source}: unsupported rich static version 0x{version:X}")
    submesh_count = _plausible_count(r.u32(), 100_000, "submesh count", source)
    submeshes: list[DDMSubmesh] = []
    for _ in range(submesh_count):
        shader_blob = r.read(0x40)
        shader_name = _cstring(shader_blob)
        unknown = r.read(0x4C)
        material_block = r.read(0x100)
        first_index = r.u32()
        triangle_count = r.u32()
        submeshes.append(DDMSubmesh(
            shader_blob + unknown, material_block, _cstring(material_block), shader_name,
            first_index, triangle_count,
        ))
    index_count = _plausible_count(r.u32(), 100_000_000, "index count", source)
    indices = _read_indices(r, index_count, pad_odd=True)
    vertex_count = _plausible_count(r.u32(), 100_000_000, "vertex count", source)
    vertices: list[DDMVertex] = []
    if version == 0x112:
        for _ in range(vertex_count):
            v = r.unpack("<3f3f2f")
            vertices.append(DDMVertex(tuple(v[0:3]), tuple(v[3:6]), tuple(v[6:8])))
        vertex_format = "static_0x112_32"
    elif version == 0x152:
        for _ in range(vertex_count):
            v = r.unpack("<3f3fI2f")
            vertices.append(DDMVertex(tuple(v[0:3]), tuple(v[3:6]), tuple(v[7:9]), color=v[6]))
        vertex_format = "static_0x152_36"
    else:
        # The UM4 loader flattens this UI/static format: x=old.x, y=-old.z,
        # z=0, with UV in the final two floats. Keep that result in game Y-up
        # coordinates so the common coordinate conversion produces Blender XY.
        for _ in range(vertex_count):
            v = r.unpack("<8f")
            vertices.append(DDMVertex(
                position=(v[0], 0.0, -v[2]), normal=(0.0, 1.0, 0.0), uv=(v[6], v[7])
            ))
        vertex_format = "static_flat_0x1c2_32"
    if r.remaining():
        raise FormatError(f"{source}: UM4 mrdd leaves {r.remaining()} trailing bytes")
    model = DDMModel(
        "mrdd", version, submeshes, [], indices, vertices, len(data),
        "hmx_rich_mrdd", "DDR Ultramix 4 / Universe", "y_up", vertex_format,
    )
    return _validate_model(model, source)


def _try_parsers(data: bytes, source: str, parsers: list[Callable[[bytes, str], DDMModel]]) -> DDMModel:
    errors: list[str] = []
    for parser in parsers:
        try:
            return parser(data, source)
        except (FormatError, struct.error, UnicodeError) as exc:
            errors.append(f"{parser.__name__}: {exc}")
    detail = "\n  ".join(errors)
    raise FormatError(f"{source}: no supported DDM layout matched:\n  {detail}")


def parse_ddm_bytes(data: bytes, source: str = "<memory>") -> DDMModel:
    if len(data) < 12:
        raise FormatError(f"{source}: file is too small for DDM")
    magic = data[:4]
    if magic == b"srdd":
        if _early_srdd_dimensions(data) is not None:
            return _parse_early_srdd(data, source)
        second = struct.unpack_from("<I", data, 4)[0]
        if second in (0x112, 0x152, 0x1C2):
            return _try_parsers(data, source, [_parse_um4_rich_srdd, _parse_simple_ddm])
        return _try_parsers(data, source, [_parse_simple_ddm, _parse_um4_rich_srdd])
    if magic == b"mrdd":
        # Both simple and rich static layouts begin with the same version.
        # Exact end-of-file validation disambiguates them safely.
        return _try_parsers(data, source, [_parse_simple_ddm, _parse_um4_rich_mrdd])
    raise FormatError(f"{source}: unsupported DDM magic {magic!r}")


def parse_ddm(path: str | Path) -> DDMModel:
    p = Path(path)
    return parse_ddm_bytes(p.read_bytes(), str(p))


def parse_ani_bytes(data: bytes, source: str = "<memory>") -> ANIAnimation:
    r = Reader(data, source)
    magic = r.read(4)
    if magic != b"mina":
        raise FormatError(f"{source}: unsupported ANI magic {magic!r}")
    track_count = _plausible_count(r.u32(), 100_000, "ANI track count", source)
    frame_count = _plausible_count(r.u32(), 10_000_000, "ANI frame count", source)
    expected = 12 + track_count * (0x40 + frame_count * 28)
    if expected != len(data):
        raise FormatError(
            f"{source}: ANI dimensions require 0x{expected:X} bytes, "
            f"but file size is 0x{len(data):X}"
        )
    tracks: list[ANITrack] = []
    for _ in range(track_count):
        name = _cstring(r.read(0x40))
        quaternions: list[tuple[float, float, float, float]] = []
        translations: list[tuple[float, float, float]] = []
        for _frame in range(frame_count):
            q = tuple(r.unpack("<4f"))
            t = tuple(r.unpack("<3f"))
            if not all(math.isfinite(v) for v in (*q, *t)):
                raise FormatError(f"{source}: non-finite ANI transform in track {name!r}")
            quaternions.append(q)
            translations.append(t)
        tracks.append(ANITrack(name, quaternions, translations))
    return ANIAnimation(tracks, frame_count, len(data))


def parse_ani(path: str | Path) -> ANIAnimation:
    p = Path(path)
    return parse_ani_bytes(p.read_bytes(), str(p))
