from __future__ import annotations

from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path
import math
import struct
from typing import Iterable, Optional

NO_TEXTURE = 0xFFFFFFFF
MAGIC_DLWS = b"DLWS"


class WldError(RuntimeError):
    pass


@dataclass(slots=True)
class Texture:
    index: int
    name: str
    flags: int
    format: int
    width: int
    height: int
    size: int
    payload_offset: int
    dds: bytes

    @property
    def fourcc(self) -> str:
        if len(self.dds) >= 88 and self.dds[:4] == b"DDS ":
            return self.dds[84:88].decode("ascii", "replace")
        return ""

    @property
    def has_alpha(self) -> bool:
        lower = self.name.lower()
        return self.fourcc in {"DXT2", "DXT3", "DXT4", "DXT5"} or any(
            token in lower for token in ("_tr", "alpha", "hairstrands", "fringe")
        )


@dataclass(slots=True)
class Vertex:
    position: tuple[float, float, float]
    blend_indices: tuple[int, int, int, int]
    blend_weights: tuple[int, int, int, int]
    normal: tuple[float, float, float]
    uv: tuple[float, float]


@dataclass(slots=True)
class Surface:
    index: int
    mesh_group: int
    bucket: int
    flags: int
    render_class: int
    primitive_type: int
    primitive_count: int
    index_count: int
    start_index: int
    parameters: tuple[float, float, float, float, float]
    texture_indices: tuple[int, int, int, int]


@dataclass(slots=True)
class MeshGroup:
    index: int
    bone_palette: list[int]
    surface_indices: list[int] = field(default_factory=list)


@dataclass(slots=True)
class Model:
    index: int
    name: str
    flags: int
    bone_reference_count: int
    bind_positions: list[tuple[float, float, float]]
    vertices: list[Vertex]
    indices: list[int]
    groups: list[MeshGroup]
    surfaces: list[Surface]


@dataclass(slots=True)
class RigNode:
    index: int
    name: str
    node_id: int
    bind_rotation_row_major: tuple[float, ...]
    bind_position: tuple[float, float, float]
    parent: int
    previous_sibling: int
    last_child: int
    paired_node: int


@dataclass(slots=True)
class AnimationClip:
    index: int
    name: str
    object_offset: int
    timeline_frames: int
    bone_count: int
    keyframe_stride: int
    keyframe_count: int
    playback_flags: int
    root_delta: tuple[float, float, float]

    @property
    def stores_every_frame(self) -> bool:
        return bool(self.playback_flags & 0x80)


@dataclass(slots=True)
class RigProfile:
    index: int
    name: str
    nodes: list[RigNode]
    clip_indices: list[int]


@dataclass(slots=True)
class SpecialBoneGroup:
    name: str
    first_bone: int
    parent_bone: int
    bone_count: int


@dataclass(slots=True)
class PoseKey:
    root_translation: tuple[float, float, float]
    rotations_wxyz: list[tuple[float, float, float, float]]


class Reader:
    def __init__(self, data: bytes, label: str = "WLD") -> None:
        self.data = data
        self.label = label

    def require(self, offset: int, size: int, what: str) -> None:
        if offset < 0 or size < 0 or offset + size > len(self.data):
            raise WldError(f"{what} lies outside {self.label}")

    def u8(self, offset: int) -> int:
        self.require(offset, 1, "byte")
        return self.data[offset]

    def u16(self, offset: int) -> int:
        self.require(offset, 2, "uint16")
        return struct.unpack_from("<H", self.data, offset)[0]

    def u32(self, offset: int) -> int:
        self.require(offset, 4, "uint32")
        return struct.unpack_from("<I", self.data, offset)[0]

    def s32(self, offset: int) -> int:
        self.require(offset, 4, "int32")
        return struct.unpack_from("<i", self.data, offset)[0]

    def f32(self, offset: int) -> float:
        self.require(offset, 4, "float")
        return struct.unpack_from("<f", self.data, offset)[0]

    def fixed_string(self, offset: int, size: int) -> str:
        self.require(offset, size, "string")
        raw = self.data[offset : offset + size].split(b"\0", 1)[0]
        return raw.decode("ascii", "replace")


class WldFile:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        file_data = self.path.read_bytes()
        self.metadata, self.payload = self._split_container(file_data)
        self.meta = Reader(self.metadata, "WLD metadata")
        self.pay = Reader(self.payload, "WLD payload")
        if self.metadata[:4] != MAGIC_DLWS:
            raise WldError("file does not contain a direct DLWS WLD root")

        self.textures: list[Texture] = []
        self.models: list[Model] = []
        self.rig_profiles: list[RigProfile] = []
        self.animation_clips: list[AnimationClip] = []
        self.special_bone_groups: list[SpecialBoneGroup] = []
        self._parse()

    @staticmethod
    def _split_container(data: bytes) -> tuple[bytes, bytes]:
        if data[:4] != b"XPR0":
            return data, b""
        if len(data) < 12:
            raise WldError("truncated XPR0 header")
        total_size, payload_file_offset = struct.unpack_from("<II", data, 4)
        if total_size not in (0, len(data)):
            raise WldError("XPR0 size does not match file size")
        if payload_file_offset < 12 or payload_file_offset > len(data):
            raise WldError("invalid XPR0 payload offset")
        return data[12:payload_file_offset], data[payload_file_offset:]

    def _parse(self) -> None:
        if self.meta.u32(0x04):
            self._parse_textures(self.meta.u32(0x04))
        if self.meta.u32(0x10):
            self._parse_models(self.meta.u32(0x10))
        if self.meta.u32(0x5C):
            self._parse_animation_clips(self.meta.u32(0x5C))
        if self.meta.u32(0x14):
            self._parse_rigs(self.meta.u32(0x14))
        if self.meta.u32(0x68):
            self._parse_special_objects(self.meta.u32(0x68))

    def _parse_textures(self, section: int) -> None:
        count = self.meta.u32(section)
        payload_base = self.meta.u32(section + 4)
        self.meta.require(section + 8, count * 0x30, "texture table")
        for index in range(count):
            record = section + 8 + index * 0x30
            name = self.meta.fixed_string(record, 0x28)
            obj = section + self.meta.u32(record + 0x28)
            self.meta.require(obj, 0x2C, "texture object")
            size = self.meta.u32(obj + 0x18)
            payload_offset = payload_base + self.meta.u32(obj + 0x24)
            self.pay.require(payload_offset, size, f"texture {name}")
            dds = self.payload[payload_offset : payload_offset + size]
            self.textures.append(
                Texture(
                    index=index,
                    name=name,
                    flags=self.meta.u32(obj),
                    format=self.meta.u32(obj + 4),
                    width=self.meta.u32(obj + 8),
                    height=self.meta.u32(obj + 0x0C),
                    size=size,
                    payload_offset=payload_offset,
                    dds=dds,
                )
            )

    def _parse_models(self, section: int) -> None:
        count = self.meta.u32(section)
        payload_base = self.meta.u32(section + 4)
        self.meta.require(section + 8, count * 4, "model offsets")
        for model_index in range(count):
            obj = section + self.meta.u32(section + 8 + model_index * 4)
            self.meta.require(obj, 0xD8, "model object")
            name = self.meta.fixed_string(obj, 0x20)
            vertex_count = self.meta.u32(obj + 0x24)
            index_count = self.meta.u32(obj + 0x28)
            group_count = self.meta.u32(obj + 0x2C)
            bone_count = self.meta.u32(obj + 0x30)
            material_rel = self.meta.u32(obj + 0x34)
            group_rel = self.meta.u32(obj + 0x38)
            bind_rel = self.meta.u32(obj + 0x3C)
            vertex_payload = payload_base + self.meta.u32(obj + 0x40)
            index_rel = self.meta.u32(obj + 0x44)
            stride = self.meta.u32(obj + 0xD4)
            if stride != 40:
                raise WldError(f"{name}: unsupported vertex stride {stride}; expected 40")

            bind_positions = []
            bind_base = obj + bind_rel
            self.meta.require(bind_base, bone_count * 12, "bind positions")
            for bone in range(bone_count):
                bind_positions.append(struct.unpack_from("<3f", self.metadata, bind_base + bone * 12))

            groups: list[MeshGroup] = []
            total_surfaces = 0
            group_base = obj + group_rel
            self.meta.require(group_base, group_count * 0x118, "mesh groups")
            bucket_counts_by_group: list[list[int]] = []
            for group_index in range(group_count):
                record = group_base + group_index * 0x118
                palette_count = self.meta.u32(record)
                if palette_count > 32:
                    raise WldError(f"{name}: bone palette exceeds 32 entries")
                palette = [self.meta.u32(record + 4 + i * 4) for i in range(palette_count)]
                bucket_count = self.meta.u32(record + 0x84)
                if bucket_count > 18:
                    raise WldError(f"{name}: surface bucket count exceeds 18")
                bucket_counts = [self.meta.u32(record + 0xD0 + i * 4) for i in range(bucket_count)]
                total_surfaces += sum(bucket_counts)
                groups.append(MeshGroup(group_index, palette))
                bucket_counts_by_group.append(bucket_counts)

            surfaces: list[Surface] = []
            surface_index = 0
            material_base = obj + material_rel
            self.meta.require(material_base, total_surfaces * 0x3C, "surface records")
            for group, bucket_counts in zip(groups, bucket_counts_by_group):
                for bucket, bucket_items in enumerate(bucket_counts):
                    for _ in range(bucket_items):
                        record = material_base + surface_index * 0x3C
                        texture_indices = struct.unpack_from("<4I", self.metadata, record + 0x2C)
                        surface = Surface(
                            index=surface_index,
                            mesh_group=group.index,
                            bucket=bucket,
                            flags=self.meta.u32(record),
                            render_class=self.meta.u32(record + 4),
                            primitive_type=self.meta.u32(record + 8),
                            primitive_count=self.meta.u32(record + 0x0C),
                            index_count=self.meta.u32(record + 0x10),
                            start_index=self.meta.u32(record + 0x14),
                            parameters=struct.unpack_from("<5f", self.metadata, record + 0x18),
                            texture_indices=texture_indices,
                        )
                        if surface.primitive_type not in (4, 5):
                            raise WldError(
                                f"{name}: unsupported primitive type {surface.primitive_type}; "
                                "expected triangle list (4) or triangle strip (5)"
                            )
                        expected_index_count = (
                            surface.primitive_count * 3
                            if surface.primitive_type == 4
                            else surface.primitive_count + 2
                        )
                        if surface.index_count != expected_index_count:
                            primitive_name = (
                                "triangle list" if surface.primitive_type == 4 else "triangle strip"
                            )
                            raise WldError(
                                f"{name}: {primitive_name} surface {surface.index} has "
                                f"{surface.index_count} indices for {surface.primitive_count} primitives"
                            )
                        group.surface_indices.append(surface_index)
                        surfaces.append(surface)
                        surface_index += 1

            self.pay.require(vertex_payload, vertex_count * stride, f"vertices for {name}")
            vertices: list[Vertex] = []
            for vertex_index in range(vertex_count):
                offset = vertex_payload + vertex_index * stride
                vertices.append(
                    Vertex(
                        position=struct.unpack_from("<3f", self.payload, offset),
                        blend_indices=tuple(self.payload[offset + 0x0C : offset + 0x10]),
                        blend_weights=tuple(self.payload[offset + 0x10 : offset + 0x14]),
                        normal=struct.unpack_from("<3f", self.payload, offset + 0x14),
                        uv=struct.unpack_from("<2f", self.payload, offset + 0x20),
                    )
                )

            index_base = obj + index_rel
            self.meta.require(index_base, index_count * 2, f"indices for {name}")
            indices = list(struct.unpack_from(f"<{index_count}H", self.metadata, index_base))
            self.models.append(
                Model(
                    index=model_index,
                    name=name,
                    flags=self.meta.u32(obj + 0x20),
                    bone_reference_count=bone_count,
                    bind_positions=bind_positions,
                    vertices=vertices,
                    indices=indices,
                    groups=groups,
                    surfaces=surfaces,
                )
            )

    def _parse_animation_clips(self, section: int) -> None:
        count = self.meta.u32(section)
        self.meta.require(section + 8, count * 4, "animation offsets")
        objects = [section + self.meta.u32(section + 8 + i * 4) for i in range(count)]
        for index, obj in enumerate(objects):
            self.meta.require(obj, 0x60, "animation clip")
            frames = self.meta.u32(obj + 0x38)
            bones = self.meta.u32(obj + 0x3C)
            stride = self.meta.u32(obj + 0x40)
            flags = self.meta.u32(obj + 0x54)
            key_count = frames if flags & 0x80 else (frames + 1) // 2
            if stride != 12 + bones * 4:
                raise WldError("animation keyframe stride is inconsistent")
            self.meta.require(obj + 0x60, key_count * stride, "animation keyframes")
            self.animation_clips.append(
                AnimationClip(
                    index=index,
                    name=self.meta.fixed_string(obj, 0x38),
                    object_offset=obj,
                    timeline_frames=frames,
                    bone_count=bones,
                    keyframe_stride=stride,
                    keyframe_count=key_count,
                    playback_flags=flags,
                    root_delta=struct.unpack_from("<3f", self.metadata, obj + 0x48),
                )
            )

    def _parse_rigs(self, section: int) -> None:
        count = self.meta.u32(section)
        self.meta.require(section + 8, count * 4, "rig offsets")
        objects = [section + self.meta.u32(section + 8 + i * 4) for i in range(count)]
        for profile_index, obj in enumerate(objects):
            self.meta.require(obj, 0x23E8, "rig profile")
            node_count = self.meta.u32(obj + 0x40)
            if node_count > 32:
                raise WldError("rig contains more than 32 nodes")
            nodes = []
            for node_index in range(node_count):
                record = obj + 0x44 + node_index * 0x88
                matrix = struct.unpack_from("<12f", self.metadata, record + 0x44)
                nodes.append(
                    RigNode(
                        index=node_index,
                        name=self.meta.fixed_string(record, 0x40),
                        node_id=self.meta.u32(record + 0x40),
                        bind_rotation_row_major=matrix[:9],
                        bind_position=matrix[9:12],
                        parent=self.meta.s32(record + 0x78),
                        previous_sibling=self.meta.s32(record + 0x7C),
                        last_child=self.meta.s32(record + 0x80),
                        paired_node=self.meta.s32(record + 0x84),
                    )
                )
            remap_count = self.meta.u32(obj + 0x2344)
            remap_rel = self.meta.u32(obj + 0x2348)
            clip_indices = []
            if remap_count and remap_rel:
                self.meta.require(obj + remap_rel, remap_count * 4, "animation remap")
                clip_indices = [self.meta.u32(obj + remap_rel + i * 4) for i in range(remap_count)]
            self.rig_profiles.append(
                RigProfile(
                    index=profile_index,
                    name=self.meta.fixed_string(obj, 0x40),
                    nodes=nodes,
                    clip_indices=clip_indices,
                )
            )

    def _parse_special_objects(self, section: int) -> None:
        count = self.meta.u32(section)
        self.meta.require(section + 8, count * 4, "special collection offsets")
        seen: set[tuple[str, int, int, int]] = set()
        for collection_index in range(count):
            collection = section + self.meta.u32(section + 8 + collection_index * 4)
            self.meta.require(collection, 8, "special collection")
            object_count = self.meta.u32(collection + 4)
            self.meta.require(collection + 8, object_count * 4, "special object offsets")
            for object_index in range(object_count):
                obj = collection + self.meta.u32(collection + 8 + object_index * 4)
                self.meta.require(obj, 0x30, "special object")
                name = self.meta.fixed_string(obj + 4, 0x20)
                first = self.meta.u32(obj + 0x24)
                parent = self.meta.u32(obj + 0x28)
                bone_count = self.meta.u32(obj + 0x2C)
                key = (name, first, parent, bone_count)
                if bone_count and key not in seen:
                    seen.add(key)
                    self.special_bone_groups.append(SpecialBoneGroup(name, first, parent, bone_count))

    def animation_key(self, clip: AnimationClip, key_index: int) -> PoseKey:
        if key_index < 0 or key_index >= clip.keyframe_count:
            raise IndexError("animation key outside clip")
        offset = clip.object_offset + 0x60 + key_index * clip.keyframe_stride
        root = struct.unpack_from("<3f", self.metadata, offset)
        rotations = [
            decode_packed_quaternion(self.meta.u32(offset + 12 + bone * 4))
            for bone in range(clip.bone_count)
        ]
        return PoseKey(root, rotations)

    def sample_animation(self, clip: AnimationClip, timeline_frame: float, loop: bool = False) -> PoseKey:
        frames = float(clip.timeline_frames)
        keys = float(clip.keyframe_count)
        local = float(timeline_frame)
        cycles = 0.0
        if loop:
            cycles = math.floor(local / frames)
            local -= cycles * frames
            if local < 0:
                local += frames
                cycles -= 1.0
        else:
            local = min(max(local, 0.0), frames)
        key_pos = local * keys / frames
        if not loop:
            key_pos = min(key_pos, keys - 1.0)
        key0 = min(int(math.floor(key_pos)), clip.keyframe_count - 1)
        amount = key_pos - math.floor(key_pos)
        key1 = key0 + 1
        crosses = False
        if key1 >= clip.keyframe_count:
            if loop:
                key1 = 0
                crosses = True
            else:
                key1 = key0
                amount = 0.0
        first = self.animation_key(clip, key0)
        second = self.animation_key(clip, key1)
        root = []
        for component in range(3):
            cycle_offset = cycles * clip.root_delta[component]
            a = first.root_translation[component] + cycle_offset
            b = second.root_translation[component] + cycle_offset
            if crosses:
                b += clip.root_delta[component]
            root.append(a + (b - a) * amount)
        rotations = [
            quaternion_slerp_shortest(a, b, amount)
            for a, b in zip(first.rotations_wxyz, second.rotations_wxyz)
        ]
        return PoseKey(tuple(root), rotations)

    def find_profile(self, requested: str = "AUTO") -> Optional[RigProfile]:
        if not self.rig_profiles:
            return None
        requested = requested.lower()
        if requested != "auto":
            for profile in self.rig_profiles:
                if profile.name.lower() == requested:
                    return profile
        for preferred in ("sydanim", "female", "anna", "hair"):
            for profile in self.rig_profiles:
                if profile.name.lower() == preferred:
                    return profile
        return self.rig_profiles[0]

    def filtered_clips(self, profile: Optional[RigProfile], pattern: str) -> list[AnimationClip]:
        indices: Iterable[int]
        if profile and profile.clip_indices:
            indices = profile.clip_indices
        else:
            indices = range(len(self.animation_clips))
        pattern = pattern.strip() or "*"
        return [
            self.animation_clips[index]
            for index in indices
            if index < len(self.animation_clips) and fnmatchcase(self.animation_clips[index].name, pattern)
        ]


def decode_packed_quaternion(packed: int) -> tuple[float, float, float, float]:
    center = 511.5
    scale = 0.0013824179768562317
    raw = (packed & 0x3FF, (packed >> 10) & 0x3FF, (packed >> 20) & 0x3FF)
    omitted = (packed >> 30) & 3
    result = [0.0, 0.0, 0.0, 0.0]
    source = 0
    magnitude = 0.0
    for component in range(4):
        if component == omitted:
            continue
        value = (raw[source] - center) * scale
        result[component] = value
        magnitude += value * value
        source += 1
    result[omitted] = math.sqrt(max(0.0, 1.0 - magnitude))
    return tuple(result)


def quaternion_slerp_shortest(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
    amount: float,
) -> tuple[float, float, float, float]:
    dot = sum(a * b for a, b in zip(first, second))
    if dot < 0.0:
        second = tuple(-value for value in second)
        dot = -dot
    dot = min(max(dot, -1.0), 1.0)
    if 1.0 - dot <= 1.0e-5:
        mixed = tuple(a * (1.0 - amount) + b * amount for a, b in zip(first, second))
    else:
        angle = math.acos(dot)
        sin_angle = math.sin(angle)
        wa = math.sin((1.0 - amount) * angle) / sin_angle
        wb = math.sin(amount * angle) / sin_angle
        mixed = tuple(a * wa + b * wb for a, b in zip(first, second))
    length = math.sqrt(sum(value * value for value in mixed))
    if length <= 1.0e-12:
        return 1.0, 0.0, 0.0, 0.0
    return tuple(value / length for value in mixed)


def strip_triangles(indices: list[int]) -> Iterable[tuple[int, int, int]]:
    for item in range(len(indices) - 2):
        a, b, c = indices[item], indices[item + 1], indices[item + 2]
        if a == b or b == c or a == c:
            continue
        if item & 1:
            a, b = b, a
        yield a, b, c


def primitive_triangles(
    indices: list[int], primitive_type: int
) -> Iterable[tuple[int, int, int]]:
    if primitive_type == 4:
        if len(indices) % 3:
            raise WldError("Triangle-list index count is not divisible by three")
        for item in range(0, len(indices), 3):
            a, b, c = indices[item], indices[item + 1], indices[item + 2]
            if a == b or b == c or a == c:
                continue
            yield a, b, c
        return
    if primitive_type == 5:
        yield from strip_triangles(indices)
        return
    raise WldError(
        f"Unsupported primitive type {primitive_type}; expected triangle list (4) or triangle strip (5)"
    )


def safe_name(value: str) -> str:
    cleaned = "".join(character if character.isalnum() or character in "._-" else "_" for character in value)
    return cleaned or "unnamed"
