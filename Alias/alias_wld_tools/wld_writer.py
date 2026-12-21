from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
import struct
import tempfile
from typing import Sequence

from .wld_parser import NO_TEXTURE, Vertex, WldError, WldFile

ALIGNMENT = 0x20
ROOT_POINTER_FIELDS = (
    0x04, 0x08, 0x0C, 0x10, 0x14, 0x18, 0x1C, 0x20,
    0x24, 0x28, 0x2C, 0x34, 0x3C, 0x40, 0x44, 0x48,
    0x4C, 0x50, 0x54, 0x58, 0x5C, 0x60, 0x64, 0x68,
)


def _parse_wld_bytes(data: bytes, source_name: str) -> WldFile:
    suffix = Path(source_name).suffix or ".wld"
    handle = tempfile.NamedTemporaryFile(prefix="alias_wld_writer_", suffix=suffix, delete=False)
    path = Path(handle.name)
    try:
        handle.write(data)
        handle.close()
        return WldFile(path)
    finally:
        try:
            handle.close()
        except Exception:
            pass
        try:
            path.unlink()
        except OSError:
            pass


@dataclass(slots=True)
class TexturePayload:
    name: str
    data: bytes
    width: int
    height: int
    fourcc: int
    flags: int = 0
    dds_alpha_flag_fixed: bool = False


@dataclass(slots=True)
class MaterialSurface:
    flags: int
    render_class: int
    parameters: tuple[float, float, float, float, float]
    texture_indices: tuple[int, int, int, int]
    # Raw indices for either D3DPT_TRIANGLELIST (4) or D3DPT_TRIANGLESTRIP (5).
    # The historical field name is retained for compatibility with the Blender exporter.
    strip_indices: list[int]
    primitive_type: int = 5
    # WLD mesh-group material bucket. This is independent from render_class.
    # Treating transparency as the bucket was wrong and breaks body materials.
    bucket: int = 0
    # Stable ordering inside the bucket, normally the original surface index.
    order: int = 0


@dataclass(slots=True)
class ExportMeshGroup:
    bone_palette: list[int]
    surfaces: list[MaterialSurface]
    # Original group record to use as the unknown-field template.
    template_group_index: int = -1


@dataclass(slots=True)
class ExportModel:
    name: str
    vertices: list[Vertex]
    groups: list[ExportMeshGroup]
    # Structural identity is the physical model-table slot, not the serialized
    # model name. Replacement mods may keep their own names and duplicate names
    # are valid when one source model is assigned to several physical slots.
    template_slot_index: int = -1
    # Unselected models keep their original serialized metadata block. Only
    # the vertex payload offset and compacted texture indices are patched.
    preserve_template_block: bool = False


def align_up(value: int, alignment: int = ALIGNMENT) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


def append_aligned(buffer: bytearray, alignment: int = ALIGNMENT) -> None:
    target = align_up(len(buffer), alignment)
    if target > len(buffer):
        buffer.extend(b"\0" * (target - len(buffer)))


def fixed_ascii(value: str, size: int) -> bytes:
    encoded = value.encode("ascii", "replace")
    if len(encoded) >= size:
        encoded = encoded[: size - 1]
    return encoded + b"\0" * (size - len(encoded))


def pack_vertex(vertex: Vertex) -> bytes:
    return struct.pack(
        "<3f4B4B3f2f",
        *vertex.position,
        *vertex.blend_indices,
        *vertex.blend_weights,
        *vertex.normal,
        *vertex.uv,
    )


def triangles_to_degenerate_strip(triangles: Sequence[tuple[int, int, int]]) -> list[int]:
    if not triangles:
        return []
    first = triangles[0]
    if len(set(first)) != 3:
        raise WldError("A degenerate triangle cannot be exported")
    result = [int(first[0]), int(first[1]), int(first[2])]
    for triangle in triangles[1:]:
        a, b, c = (int(value) for value in triangle)
        if len({a, b, c}) != 3:
            continue
        if len(result) & 1:
            first_new, second_new = b, a
        else:
            first_new, second_new = a, b
        result.extend((result[-1], first_new, first_new, second_new, c))
    return result


def validate_dds(data: bytes, label: str) -> TexturePayload:
    if len(data) < 128 or data[:4] != b"DDS ":
        raise WldError(f"{label}: texture is not a DDS file")
    header_size = struct.unpack_from("<I", data, 4)[0]
    if header_size != 124:
        raise WldError(f"{label}: unsupported DDS header size {header_size}")
    height = struct.unpack_from("<I", data, 12)[0]
    width = struct.unpack_from("<I", data, 16)[0]
    fourcc = struct.unpack_from("<I", data, 84)[0]
    supported = {int.from_bytes(f"DXT{i}".encode("ascii"), "little") for i in range(1, 6)}
    if fourcc not in supported:
        tag = fourcc.to_bytes(4, "little", signed=False).decode("ascii", "replace")
        raise WldError(f"{label}: unsupported DDS format {tag}; use DXT1-DXT5")

    corrected = bytearray(data)
    tag = fourcc.to_bytes(4, "little", signed=False)
    alpha_fixed = False
    if tag in (b"DXT2", b"DXT3", b"DXT4", b"DXT5"):
        pixel_flags = struct.unpack_from("<I", corrected, 80)[0]
        if not (pixel_flags & 0x1):
            struct.pack_into("<I", corrected, 80, pixel_flags | 0x1)
            alpha_fixed = True
    return TexturePayload(
        label, bytes(corrected), width, height, fourcc, dds_alpha_flag_fixed=alpha_fixed
    )


def _template_model_for_slot(wld: WldFile, slot_index: int):
    if slot_index < 0 or slot_index >= len(wld.models):
        raise WldError(f"The embedded WLD has no physical model slot {slot_index}")
    model = wld.models[slot_index]
    if int(model.index) != int(slot_index):
        raise WldError("The embedded WLD model table is not in physical slot order")
    return model


def _template_model_layout(wld: WldFile, slot_index: int) -> tuple[int, int, int, int]:
    model = _template_model_for_slot(wld, slot_index)
    section = wld.meta.u32(0x10)
    if not section:
        raise WldError("The embedded WLD has no model section")
    obj = section + wld.meta.u32(section + 8 + model.index * 4)
    group = obj + wld.meta.u32(obj + 0x38)
    bind = obj + wld.meta.u32(obj + 0x3C)
    return model.index, obj, group, bind


def _build_payload(
    template: WldFile,
    textures: Sequence[TexturePayload],
    models: Sequence[ExportModel],
) -> tuple[bytes, list[int], list[int], bool]:
    """Build a compact payload when all non-zero bytes are known texture/vertex data.

    Unknown bulk data is preserved at its original offsets and new resources are appended.
    This lets the writer handle model WLD variants without pretending every payload byte has
    already confessed its purpose.
    """
    known_ranges: list[tuple[int, int]] = []
    for texture in template.textures:
        known_ranges.append((texture.payload_offset, texture.payload_offset + texture.size))
    model_section = template.meta.u32(0x10)
    if model_section:
        payload_base = template.meta.u32(model_section + 4)
        for model in template.models:
            obj = model_section + template.meta.u32(model_section + 8 + model.index * 4)
            start = payload_base + template.meta.u32(obj + 0x40)
            known_ranges.append((start, start + len(model.vertices) * 40))

    covered = bytearray(len(template.payload))
    for start, end in known_ranges:
        start = max(0, min(start, len(covered)))
        end = max(start, min(end, len(covered)))
        covered[start:end] = b"\1" * (end - start)
    has_unknown_payload = any(value and not covered[index] for index, value in enumerate(template.payload))

    payload = bytearray(template.payload if has_unknown_payload else b"")
    append_aligned(payload)

    texture_offsets: list[int] = []
    for texture in textures:
        append_aligned(payload)
        texture_offsets.append(len(payload))
        payload.extend(texture.data)

    vertex_offsets: list[int] = []
    for model in models:
        if len(model.vertices) > 0xFFFF:
            raise WldError(f"{model.name}: more than 65,535 exported vertices")
        append_aligned(payload)
        vertex_offsets.append(len(payload))
        for vertex in model.vertices:
            payload.extend(pack_vertex(vertex))
    append_aligned(payload)
    return bytes(payload), texture_offsets, vertex_offsets, has_unknown_payload


def _build_texture_section(
    textures: Sequence[TexturePayload],
    texture_offsets: Sequence[int],
) -> bytes:
    section = bytearray(struct.pack("<II", len(textures), 0))
    record_table = len(section)
    section.extend(b"\0" * (len(textures) * 0x30))
    append_aligned(section)

    object_offsets: list[int] = []
    for texture in textures:
        object_offsets.append(len(section))
        section.extend(
            struct.pack(
                "<11I",
                texture.flags,
                texture.fourcc,
                texture.width,
                texture.height,
                1,
                1,
                len(texture.data),
                0,
                0,
                0,
                0,
            )
        )

    for index, (texture, obj_offset, payload_offset) in enumerate(
        zip(textures, object_offsets, texture_offsets)
    ):
        record = record_table + index * 0x30
        section[record : record + 0x28] = fixed_ascii(texture.name, 0x28)
        struct.pack_into("<I", section, record + 0x28, obj_offset)
        struct.pack_into("<I", section, record + 0x2C, len(texture.data))
        struct.pack_into("<I", section, obj_offset + 0x24, payload_offset)
    append_aligned(section)
    return bytes(section)


def _build_material_record(surface: MaterialSurface, start_index: int) -> bytes:
    index_count = len(surface.strip_indices)
    primitive_type = int(surface.primitive_type)
    if primitive_type == 4:
        if index_count < 3 or index_count % 3:
            raise WldError("A triangle-list material must contain a multiple of three indices")
        primitive_count = index_count // 3
    elif primitive_type == 5:
        if index_count < 3:
            raise WldError("A triangle-strip material produced fewer than three indices")
        primitive_count = index_count - 2
    else:
        raise WldError(
            f"Unsupported primitive type {primitive_type}; expected triangle list (4) or triangle strip (5)"
        )
    record = bytearray(0x3C)
    struct.pack_into("<I", record, 0x00, surface.flags)
    struct.pack_into("<I", record, 0x04, surface.render_class)
    struct.pack_into("<I", record, 0x08, primitive_type)
    struct.pack_into("<I", record, 0x0C, primitive_count)
    struct.pack_into("<I", record, 0x10, index_count)
    struct.pack_into("<I", record, 0x14, start_index)
    struct.pack_into("<5f", record, 0x18, *surface.parameters)
    struct.pack_into("<4I", record, 0x2C, *surface.texture_indices)
    return bytes(record)


def _patched_group_record(
    template_record: bytes,
    palette: Sequence[int],
    bucket_counts: Sequence[int],
) -> bytes:
    record = bytearray(template_record)
    if len(record) != 0x118:
        raise WldError("The embedded mesh-group record is truncated")
    if len(palette) > 32:
        raise WldError("A mesh-group palette exceeds 32 bones")
    if not bucket_counts or len(bucket_counts) > 18:
        raise WldError("A mesh group must contain between 1 and 18 material buckets")
    struct.pack_into("<I", record, 0x00, len(palette))
    for palette_index in range(32):
        value = int(palette[palette_index]) if palette_index < len(palette) else 0
        struct.pack_into("<I", record, 0x04 + palette_index * 4, value)
    struct.pack_into("<I", record, 0x84, len(bucket_counts))
    for bucket in range(18):
        value = int(bucket_counts[bucket]) if bucket < len(bucket_counts) else 0
        struct.pack_into("<I", record, 0xD0 + bucket * 4, value)
    # +0x8C is a second bucket-related field in two-bucket records. Preserve
    # the original value whenever the template has the same bucket topology.
    # When a new second bucket is introduced, the game expects 2 here.
    old_bucket_count = struct.unpack_from("<I", template_record, 0x84)[0]
    if len(bucket_counts) > 1 and old_bucket_count <= 1:
        struct.pack_into("<I", record, 0x8C, len(bucket_counts))
    elif len(bucket_counts) == 1 and old_bucket_count > 1:
        struct.pack_into("<I", record, 0x8C, 0)
    return bytes(record)


def _template_model_block(template: WldFile, slot_index: int) -> bytes:
    """Return one complete serialized model block from a physical template slot."""
    section = template.meta.u32(0x10)
    if not section:
        raise WldError("The embedded WLD has no model section")
    model = _template_model_for_slot(template, slot_index)

    objects = [
        section + template.meta.u32(section + 8 + entry.index * 4)
        for entry in template.models
    ]
    obj = objects[model.index]
    following_objects = [value for value in objects if value > obj]
    root_after = [
        template.meta.u32(field)
        for field in ROOT_POINTER_FIELDS
        if field + 4 <= len(template.metadata) and template.meta.u32(field) > section
    ]
    section_end = min(root_after) if root_after else len(template.metadata)
    end = min(following_objects) if following_objects else section_end
    if end <= obj or end > len(template.metadata):
        raise WldError(f"physical slot {slot_index}: invalid serialized model block range")
    return bytes(template.metadata[obj:end])


def _patch_preserved_model_block(
    template: WldFile,
    template_model,
    model: ExportModel,
    vertex_offset: int,
) -> bytes:
    block = bytearray(_template_model_block(template, model.template_slot_index))
    if len(block) < 0xD8:
        raise WldError(f"{model.name}: embedded model block is truncated")
    if len(model.vertices) != len(template_model.vertices):
        raise WldError(f"{model.name}: preserved model unexpectedly changed vertex count")

    # Keep the requested serialized name while preserving the physical slot.
    block[0:0x20] = fixed_ascii(model.name, 0x20)
    # Payload offsets are relative to the model section's payload base.
    struct.pack_into("<I", block, 0x40, vertex_offset)

    material_rel = struct.unpack_from("<I", block, 0x34)[0]
    exported_surfaces = [surface for group in model.groups for surface in group.surfaces]
    if len(exported_surfaces) != len(template_model.surfaces):
        raise WldError(f"{model.name}: preserved material count changed unexpectedly")
    for surface_index, surface in enumerate(exported_surfaces):
        record = material_rel + surface_index * 0x3C
        if record < 0 or record + 0x3C > len(block):
            raise WldError(f"{model.name}: preserved material record is outside its model block")
        struct.pack_into("<4I", block, record + 0x2C, *surface.texture_indices)
    return bytes(block)


def _build_model_section(
    template: WldFile,
    models: Sequence[ExportModel],
    vertex_offsets: Sequence[int],
) -> bytes:
    section = bytearray(struct.pack("<II", len(models), 0))
    offset_table = len(section)
    section.extend(b"\0" * (len(models) * 4))
    append_aligned(section)

    model_offsets: list[int] = []
    for physical_index, (model, vertex_offset) in enumerate(zip(models, vertex_offsets)):
        slot_index = int(model.template_slot_index)
        if slot_index < 0:
            slot_index = physical_index
        if slot_index != physical_index:
            raise WldError("Export models are not in physical template-slot order")
        template_model = _template_model_for_slot(template, slot_index)
        if not model.groups:
            raise WldError(f"{model.name}: no mesh groups/faces were found")

        if model.preserve_template_block:
            append_aligned(section)
            model_offsets.append(len(section))
            block = bytearray(
                _patch_preserved_model_block(template, template_model, model, vertex_offset)
            )
            append_aligned(block)
            section.extend(block)
            continue

        _, old_obj, old_group, old_bind = _template_model_layout(template, slot_index)
        object_bytes = bytearray(template.metadata[old_obj : old_obj + 0xD8])
        old_group_count = max(1, len(template_model.groups))
        old_group_bytes = [
            bytes(template.metadata[old_group + i * 0x118 : old_group + (i + 1) * 0x118])
            for i in range(old_group_count)
        ]
        bind_size = template_model.bone_reference_count * 12
        bind_bytes = bytes(template.metadata[old_bind : old_bind + bind_size])
        if len(object_bytes) != 0xD8 or len(bind_bytes) != bind_size:
            raise WldError(f"{model.name}: embedded model data is truncated")

        material_bytes = bytearray()
        combined_indices: list[int] = []
        group_bytes = bytearray()
        start_index = 0
        for group_index, group in enumerate(model.groups):
            if any(
                bone < 0 or bone >= template_model.bone_reference_count
                for bone in group.bone_palette
            ):
                raise WldError(f"{model.name}: a mesh group references a missing bone")
            if not group.surfaces:
                raise WldError(f"{model.name}: an exported mesh group has no surfaces")

            max_bucket = max(int(surface.bucket) for surface in group.surfaces)
            if max_bucket < 0 or max_bucket >= 18:
                raise WldError(f"{model.name}: a material uses an invalid WLD bucket")
            bucket_counts = [0] * (max_bucket + 1)
            ordered_surfaces = sorted(
                group.surfaces,
                key=lambda surface: (int(surface.bucket), int(surface.order)),
            )
            for surface in ordered_surfaces:
                if any(index < 0 or index >= len(model.vertices) for index in surface.strip_indices):
                    raise WldError(f"{model.name}: a material surface contains an invalid vertex index")
                bucket_counts[int(surface.bucket)] += 1
                material_bytes.extend(_build_material_record(surface, start_index))
                combined_indices.extend(surface.strip_indices)
                start_index += len(surface.strip_indices)

            template_index = int(group.template_group_index)
            if template_index < 0 or template_index >= len(old_group_bytes):
                template_index = min(group_index, len(old_group_bytes) - 1)
            template_record = old_group_bytes[template_index]
            group_bytes.extend(
                _patched_group_record(template_record, group.bone_palette, bucket_counts)
            )

        material_rel = align_up(0xD8)
        group_rel = align_up(material_rel + len(material_bytes))
        bind_rel = align_up(group_rel + len(group_bytes))
        index_rel = align_up(bind_rel + len(bind_bytes))
        if len(combined_indices) > 0xFFFFFFFF:
            raise WldError(f"{model.name}: index buffer is too large")
        index_bytes = struct.pack(f"<{len(combined_indices)}H", *combined_indices)

        object_bytes[0:0x20] = fixed_ascii(model.name, 0x20)
        struct.pack_into("<I", object_bytes, 0x24, len(model.vertices))
        struct.pack_into("<I", object_bytes, 0x28, len(combined_indices))
        struct.pack_into("<I", object_bytes, 0x2C, len(model.groups))
        struct.pack_into("<I", object_bytes, 0x30, template_model.bone_reference_count)
        struct.pack_into("<I", object_bytes, 0x34, material_rel)
        struct.pack_into("<I", object_bytes, 0x38, group_rel)
        struct.pack_into("<I", object_bytes, 0x3C, bind_rel)
        struct.pack_into("<I", object_bytes, 0x40, vertex_offset)
        struct.pack_into("<I", object_bytes, 0x44, index_rel)
        struct.pack_into("<I", object_bytes, 0xD4, 40)

        append_aligned(section)
        model_offsets.append(len(section))
        block = bytearray(object_bytes)
        if len(block) < material_rel:
            block.extend(b"\0" * (material_rel - len(block)))
        block.extend(material_bytes)
        if len(block) < group_rel:
            block.extend(b"\0" * (group_rel - len(block)))
        block.extend(group_bytes)
        if len(block) < bind_rel:
            block.extend(b"\0" * (bind_rel - len(block)))
        block.extend(bind_bytes)
        if len(block) < index_rel:
            block.extend(b"\0" * (index_rel - len(block)))
        block.extend(index_bytes)
        append_aligned(block)
        section.extend(block)

    for index, offset in enumerate(model_offsets):
        struct.pack_into("<I", section, offset_table + index * 4, offset)
    append_aligned(section)
    return bytes(section)


def _root_section_starts(template: WldFile) -> list[int]:
    starts = {
        template.meta.u32(field)
        for field in ROOT_POINTER_FIELDS
        if field + 4 <= len(template.metadata) and template.meta.u32(field)
    }
    result = sorted(value for value in starts if 0 < value < len(template.metadata))
    if not result:
        raise WldError("The embedded WLD has no root sections")
    return result


def _rebuild_metadata(
    template: WldFile,
    texture_section: bytes,
    model_section: bytes,
    include_texture_section: bool,
) -> bytes:
    starts = _root_section_starts(template)
    old_texture_start = template.meta.u32(0x04)
    old_model_start = template.meta.u32(0x10)
    if not old_model_start:
        raise WldError("The embedded WLD has no model section")

    prefix_end = starts[0]
    metadata = bytearray(template.metadata[:prefix_end])
    start_map: dict[int, int] = {}
    new_texture_start = 0
    inserted_texture = False

    for index, old_start in enumerate(starts):
        old_end = starts[index + 1] if index + 1 < len(starts) else len(template.metadata)

        if include_texture_section and not old_texture_start and old_start == old_model_start:
            append_aligned(metadata)
            new_texture_start = len(metadata)
            metadata.extend(texture_section)
            inserted_texture = True

        append_aligned(metadata)
        new_start = len(metadata)
        start_map[old_start] = new_start
        if old_start == old_texture_start:
            new_texture_start = new_start
            metadata.extend(texture_section)
        elif old_start == old_model_start:
            metadata.extend(model_section)
        else:
            metadata.extend(template.metadata[old_start:old_end])

    if include_texture_section and not old_texture_start and not inserted_texture:
        append_aligned(metadata)
        new_texture_start = len(metadata)
        metadata.extend(texture_section)

    for field in ROOT_POINTER_FIELDS:
        if field + 4 > len(metadata):
            continue
        old_value = template.meta.u32(field)
        if field == 0x04:
            new_value = new_texture_start if include_texture_section else 0
        elif old_value in start_map:
            new_value = start_map[old_value]
        else:
            new_value = old_value
        struct.pack_into("<I", metadata, field, new_value)

    append_aligned(metadata)
    return bytes(metadata)


def build_model_wld(
    template_data: bytes,
    source_name: str,
    output_path: str | Path,
    textures: Sequence[TexturePayload],
    models: Sequence[ExportModel],
) -> dict[str, int | bool]:
    template = _parse_wld_bytes(template_data, source_name or "embedded.wld")
    if not bytes(template_data).startswith(b"XPR0"):
        raise WldError("Model export currently requires an XPR0-wrapped WLD")
    if not template.models:
        raise WldError("The embedded WLD contains no models")
    if not models:
        raise WldError("No correctly named model meshes were found")

    if len(models) != len(template.models):
        raise WldError("The exported model table must preserve the physical template slot count")
    model_names = [model.name for model in models]
    for physical_index, model in enumerate(models):
        slot_index = int(model.template_slot_index)
        if slot_index < 0:
            slot_index = physical_index
        if slot_index != physical_index:
            raise WldError("The exported model table must preserve physical slot order")
        if not str(model.name).strip():
            raise WldError(f"Physical model slot {physical_index} has an empty model name")

    payload, texture_offsets, vertex_offsets, preserved_unknown_payload = _build_payload(
        template, textures, models
    )
    texture_section = _build_texture_section(textures, texture_offsets)
    model_section = _build_model_section(template, models, vertex_offsets)
    metadata = _rebuild_metadata(
        template,
        texture_section,
        model_section,
        include_texture_section=bool(textures) or bool(template.meta.u32(0x04)),
    )

    payload_file_offset = 12 + len(metadata)
    total_size = payload_file_offset + len(payload)
    file_data = bytearray(b"XPR0")
    file_data.extend(struct.pack("<II", total_size, payload_file_offset))
    file_data.extend(metadata)
    file_data.extend(payload)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(file_data)

    try:
        parsed = WldFile(output)
        if len(parsed.models) != len(template.models):
            raise WldError("physical model slot count mismatch")
        if [model.name for model in parsed.models] != model_names:
            raise WldError("serialized replacement model names/order mismatch")
        if len(parsed.textures) != len(textures):
            raise WldError("texture count mismatch")
        for expected, actual in zip(models, parsed.models):
            if len(expected.vertices) != len(actual.vertices):
                raise WldError(f"{expected.name}: vertex count mismatch")
            expected_surfaces = sum(len(group.surfaces) for group in expected.groups)
            if expected_surfaces != len(actual.surfaces):
                raise WldError(f"{expected.name}: material/surface count mismatch")
            if len(expected.groups) != len(actual.groups):
                raise WldError(f"{expected.name}: mesh-group count mismatch")
    except Exception as error:
        output.unlink(missing_ok=True)
        if isinstance(error, WldError):
            raise WldError(f"Export validation failed: {error}") from error
        raise WldError(f"Export validation failed: {error}") from error

    return {
        "models": len(parsed.models),
        "replaced_models": sum(not model.preserve_template_block for model in models),
        "materials": sum(len(model.surfaces) for model in parsed.models),
        "textures": len(parsed.textures),
        "vertices": sum(len(model.vertices) for model in parsed.models),
        "file_size": len(file_data),
        "preserved_unknown_payload": preserved_unknown_payload,
    }
