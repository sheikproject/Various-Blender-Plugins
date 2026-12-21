"""
zab_reader.py - DDR Wii/CZAN .ZAB animation importer for Blender.

This implementation follows the recovered CzanModel animation path:

* ZAB files are big-endian and begin with ``b"ZAB "``.
* +0x0C is the channel/object count.
* +0x10 is the inclusive last animation tick.
* +0x20 supplies the channel-table offset.
* Channel records are 0x40 bytes and preserve case-sensitive metadata names.
* Each channel owns 0x10-byte key-group records.  Their +0x04 key stride is
  read directly instead of inferred from the type; known transform types are
  0=translation, 1=quaternion and 2=scale.

The game does not multiply a ZAB quaternion by the ZMB bind quaternion.  When a
rotation or scale channel exists it constructs a fresh local rotation/scale
matrix, preserves the bind translation, and then optionally replaces that
translation.  The importer therefore bakes the same local matrices at every
integer tick, composes the source hierarchy, and converts the resulting world
space deformation into the actual Blender armature rest space.
"""

from __future__ import annotations

import json
import math
import os
import re
import struct
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import bpy
import mathutils

from . import zmb_format


HEADER_SIZE = 0x30
CHANNEL_ENTRY_SIZE = 0x40
KEY_GROUP_SIZE = 0x10
MAX_CHANNELS = 4096
MAX_KEY_GROUPS = 64
MAX_KEYS = 100000
MAX_BAKED_FRAMES = 20000
MAX_PLAYLIST_FRAMES = 200000
_NUMBERED_STEM_RE = re.compile(r"^(.*?)(\d+)$")


# ---------------------------------------------------------------------------
# Checked big-endian reads
# ---------------------------------------------------------------------------


def _range_ok(data: bytes, offset: int, size: int) -> bool:
    return offset >= 0 and size >= 0 and offset + size <= len(data)


def _ru32(data: bytes, offset: int) -> int:
    if not _range_ok(data, offset, 4):
        raise ValueError(f"ZAB read outside file at 0x{offset:X}")
    return struct.unpack_from(">I", data, offset)[0]


def _rf32(data: bytes, offset: int) -> float:
    if not _range_ok(data, offset, 4):
        raise ValueError(f"ZAB read outside file at 0x{offset:X}")
    return struct.unpack_from(">f", data, offset)[0]


def _read_name(data: bytes, offset: int, max_len: int = 32) -> str:
    if not _range_ok(data, offset, max_len):
        return ""
    raw = data[offset : offset + max_len].split(b"\0", 1)[0]
    for encoding in ("shift_jis", "utf-8", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace")


# ---------------------------------------------------------------------------
# ZAB parsing and sampling
# ---------------------------------------------------------------------------


def _rs32(data: bytes, offset: int) -> int:
    if not _range_ok(data, offset, 4):
        raise ValueError(f"ZAB read outside file at 0x{offset:X}")
    return struct.unpack_from(">i", data, offset)[0]


def _parse_keys(
    data: bytes,
    key_type: int,
    key_stride: int,
    key_offset: int,
    key_count: int,
    channel_name: str,
):
    """Read keys using the stride declared in the key-group metadata.

    No stride is inferred from the channel type.  Type only determines how many
    leading float components are meaningful to the transform evaluator.
    """
    required_components = {0: 3, 1: 4, 2: 3}.get(key_type)
    if key_count < 0 or key_count > MAX_KEYS:
        raise ValueError(
            f"ZAB channel {channel_name!r} type {key_type} has invalid key count {key_count}"
        )
    if key_count == 0:
        return []
    if key_stride < 4 or key_stride > 0x100 or key_stride % 4 != 0:
        raise ValueError(
            f"ZAB channel {channel_name!r} type {key_type} declares invalid "
            f"key stride 0x{key_stride:X}"
        )

    payload_components = (key_stride - 4) // 4
    if required_components is not None and payload_components < required_components:
        raise ValueError(
            f"ZAB channel {channel_name!r} type {key_type} declares stride "
            f"0x{key_stride:X}, too small for {required_components} values"
        )

    total_size = key_stride * key_count
    if not _range_ok(data, key_offset, total_size):
        raise ValueError(
            f"ZAB channel {channel_name!r} type {key_type} key table "
            f"0x{key_offset:X}+0x{total_size:X} is outside the file"
        )

    keys = []
    previous_tick = None
    for key_index in range(key_count):
        offset = key_offset + key_index * key_stride
        tick = _ru32(data, offset)
        if previous_tick is not None and tick < previous_tick:
            raise ValueError(
                f"ZAB channel {channel_name!r} type {key_type} key ticks are not ordered "
                f"({previous_tick} then {tick})"
            )
        previous_tick = tick
        values = tuple(
            _rf32(data, offset + 4 + component * 4)
            for component in range(payload_components)
        )
        keys.append((tick, values))
    return keys


def parse(data: bytes, source_name: str = "<memory>"):
    """Parse one ZAB using only offsets, counts, strides and ticks it declares.

    Fixed sizes are limited to the format's header, channel record and key-group
    record.  All table locations and key strides come from the file metadata.
    Names remain case-sensitive: ``head`` and ``Head`` are separate channels.
    """
    if len(data) < HEADER_SIZE or data[:4] != b"ZAB ":
        raise ValueError(f"Not a CZAN ZAB file (magic={data[:8]!r})")

    magic = bytes(data[:8])
    header_scale = _rf32(data, 0x08)
    channel_count = _ru32(data, 0x0C)
    last_tick = _ru32(data, 0x10)
    metadata_14 = _ru32(data, 0x14)
    metadata_18 = _ru32(data, 0x18)
    metadata_1c = _rs32(data, 0x1C)
    channel_table = _ru32(data, 0x20)
    metadata_24 = _ru32(data, 0x24)
    metadata_28 = _ru32(data, 0x28)
    metadata_2c = _ru32(data, 0x2C)

    if channel_count <= 0 or channel_count > MAX_CHANNELS:
        raise ValueError(f"Implausible ZAB channel count: {channel_count}")
    frame_count = last_tick + 1
    if frame_count > MAX_BAKED_FRAMES:
        raise ValueError(
            f"ZAB last tick {last_tick} requires {frame_count} frames, exceeding "
            f"the safe per-file bake limit of {MAX_BAKED_FRAMES}"
        )
    if not _range_ok(data, channel_table, channel_count * CHANNEL_ENTRY_SIZE):
        raise ValueError(
            f"ZAB channel table 0x{channel_table:X} with {channel_count} records "
            f"is outside the file"
        )

    channels = []
    seen_names = set()
    for channel_index in range(channel_count):
        channel_offset = channel_table + channel_index * CHANNEL_ENTRY_SIZE
        name = _read_name(data, channel_offset, 0x30)
        object_index = _rs32(data, channel_offset + 0x30)
        group_count = _ru32(data, channel_offset + 0x34)
        channel_flags = _ru32(data, channel_offset + 0x38)
        group_table = _ru32(data, channel_offset + 0x3C)

        if not name:
            raise ValueError(f"ZAB channel {channel_index} has an empty metadata name")
        if name in seen_names:
            raise ValueError(
                f"ZAB contains duplicate exact channel name {name!r}; refusing to guess "
                f"which record should win"
            )
        seen_names.add(name)
        if group_count > MAX_KEY_GROUPS:
            raise ValueError(
                f"ZAB channel {name!r} declares implausible group count {group_count}"
            )
        if group_count and not _range_ok(data, group_table, group_count * KEY_GROUP_SIZE):
            raise ValueError(
                f"ZAB channel {name!r} group table 0x{group_table:X} is outside the file"
            )

        groups = {}
        group_records = []
        for group_index in range(group_count):
            group_offset = group_table + group_index * KEY_GROUP_SIZE
            key_type = _ru32(data, group_offset)
            key_stride = _ru32(data, group_offset + 0x04)
            key_count = _ru32(data, group_offset + 0x08)
            key_table = _ru32(data, group_offset + 0x0C)
            keys = _parse_keys(
                data,
                key_type,
                key_stride,
                key_table,
                key_count,
                name,
            )
            if keys and keys[-1][0] > last_tick:
                raise ValueError(
                    f"ZAB channel {name!r} type {key_type} ends at tick {keys[-1][0]}, "
                    f"past header last tick {last_tick}"
                )
            if key_type in groups:
                raise ValueError(
                    f"ZAB channel {name!r} has duplicate transform group type {key_type}; "
                    f"refusing to merge metadata records"
                )
            groups[key_type] = keys
            group_records.append({
                "type": key_type,
                "stride": key_stride,
                "key_count": key_count,
                "key_table": key_table,
                "keys": keys,
            })

        channels.append({
            "index": channel_index,
            "name": name,
            "object_index": object_index,
            "flags": channel_flags,
            "group_count": group_count,
            "group_table": group_table,
            "groups": groups,
            "group_records": group_records,
        })

    return {
        "source_name": source_name,
        "magic": magic,
        "header_scale": header_scale,
        "channel_count": channel_count,
        "last_tick": last_tick,
        "frame_count": frame_count,
        # Compatibility alias for callers written before the inclusive endpoint fix.
        "duration_ticks": frame_count,
        "channel_table": channel_table,
        "header_metadata": {
            "u14": metadata_14,
            "u18": metadata_18,
            "s1c": metadata_1c,
            "u24": metadata_24,
            "u28": metadata_28,
            "u2c": metadata_2c,
        },
        "channels": channels,
    }


def discover_numbered_playlist(filepath: str) -> List[str]:
    """Return the contiguous numbered ZAB run containing *filepath*.

    ``name1.zab``, ``name2.zab`` and so on become one playlist.  A numbering gap
    splits runs, preventing an unrelated ``name99.zab`` from being pulled in.
    """
    selected = Path(filepath).resolve()
    match = _NUMBERED_STEM_RE.match(selected.stem)
    if match is None:
        return [str(selected)]

    prefix = match.group(1)
    selected_number = int(match.group(2))
    candidates = {}
    for candidate in selected.parent.iterdir():
        if not candidate.is_file() or candidate.suffix.lower() != ".zab":
            continue
        candidate_match = _NUMBERED_STEM_RE.match(candidate.stem)
        if candidate_match is None or candidate_match.group(1) != prefix:
            continue
        number = int(candidate_match.group(2))
        # Duplicate numeric spellings such as x1/x01 are ambiguous.  Retain the
        # explicitly selected path, otherwise reject the playlist later.
        if number in candidates and candidate.resolve() != selected:
            candidates[number] = None
        else:
            candidates[number] = candidate.resolve()

    if selected_number not in candidates or candidates[selected_number] is None:
        return [str(selected)]

    low = selected_number
    while candidates.get(low - 1) is not None:
        low -= 1
    high = selected_number
    while candidates.get(high + 1) is not None:
        high += 1

    paths = [candidates[number] for number in range(low, high + 1)]
    if any(path is None for path in paths):
        return [str(selected)]
    return [str(path) for path in paths]

def _lerp(a: float, b: float, amount: float) -> float:
    return a + (b - a) * amount


def _find_key_pair(keys, tick: float):
    """Return the metadata-declared key pair surrounding *tick*.

    The function never invents a key outside the declared range. Before the
    first key it returns the first key, and after the last it returns the last.
    """
    if not keys:
        return None
    if len(keys) == 1 or tick <= float(keys[0][0]):
        return keys[0], keys[0], 0.0
    if tick >= float(keys[-1][0]):
        return keys[-1], keys[-1], 0.0

    for index in range(len(keys) - 1):
        current = keys[index]
        following = keys[index + 1]
        if tick <= float(following[0]):
            span = float(following[0] - current[0])
            amount = 0.0 if span <= 0.0 else max(
                0.0, min(1.0, (tick - float(current[0])) / span)
            )
            return current, following, amount
    return keys[-1], keys[-1], 0.0


def _sample_keys(keys, tick: float):
    pair = _find_key_pair(keys, tick)
    if pair is None:
        return None
    key0, key1, amount = pair
    return tuple(
        _lerp(float(a), float(b), amount)
        for a, b in zip(key0[1], key1[1])
    )


def _normalize_quaternion_xyzw(values: Sequence[float]) -> Tuple[float, float, float, float]:
    x, y, z, w = (float(value) for value in values[:4])
    length_squared = x * x + y * y + z * z + w * w
    if length_squared <= 1.0e-12:
        return 0.0, 0.0, 0.0, 1.0
    inverse_length = 1.0 / math.sqrt(length_squared)
    return (
        x * inverse_length,
        y * inverse_length,
        z * inverse_length,
        w * inverse_length,
    )


def _sample_quaternion_keys(keys, tick: float):
    """Shortest-arc quaternion interpolation for metadata type 1 keys.

    A quaternion and its negation encode the same rotation. Several supplied ZAB
    files deliberately switch signs between adjacent metadata keys. Raw component
    interpolation crosses through a near-zero quaternion on the in-between tick,
    producing the single-frame exploded pose seen in Blender. The game-side
    quaternion interpolation helper follows the equivalent shortest rotation, so
    the second endpoint is sign-corrected before spherical interpolation.
    """
    pair = _find_key_pair(keys, tick)
    if pair is None:
        return None
    key0, key1, amount = pair
    q0 = _normalize_quaternion_xyzw(key0[1])
    q1 = _normalize_quaternion_xyzw(key1[1])
    if key0 is key1 or amount <= 0.0:
        return q0

    dot = sum(a * b for a, b in zip(q0, q1))
    if dot < 0.0:
        q1 = tuple(-value for value in q1)
        dot = -dot
    dot = max(-1.0, min(1.0, dot))

    # Very close endpoints are better handled by normalized linear interpolation.
    if dot > 0.9995:
        blended = tuple(_lerp(a, b, amount) for a, b in zip(q0, q1))
        return _normalize_quaternion_xyzw(blended)

    theta = math.acos(dot)
    sin_theta = math.sin(theta)
    if abs(sin_theta) <= 1.0e-12:
        return q0
    weight0 = math.sin((1.0 - amount) * theta) / sin_theta
    weight1 = math.sin(amount * theta) / sin_theta
    return _normalize_quaternion_xyzw(
        tuple(weight0 * a + weight1 * b for a, b in zip(q0, q1))
    )


def _identity_row44() -> List[float]:
    return [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]


def _copy_row44(matrix: Sequence[float]) -> List[float]:
    out = list(matrix[:16])
    if len(out) < 16:
        out.extend(_identity_row44()[len(out):])
    return out


def _mul_row44(a: Sequence[float], b: Sequence[float]) -> List[float]:
    out = [0.0] * 16
    for row in range(4):
        for column in range(4):
            out[row * 4 + column] = sum(
                float(a[row * 4 + k]) * float(b[k * 4 + column])
                for k in range(4)
            )
    return out


def _quat_to_game_row44(values: Sequence[float]) -> List[float]:
    """Return the transposed row-vector form of CzanModel_QuatToMatrix34."""
    x, y, z, w = (float(value) for value in values)
    length_squared = x * x + y * y + z * z + w * w
    if length_squared <= 0.000001:
        x = y = z = 0.0
        w = 1.0
    else:
        inverse_length = 1.0 / math.sqrt(length_squared)
        x *= inverse_length
        y *= inverse_length
        z *= inverse_length
        w *= inverse_length

    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    matrix = _identity_row44()
    matrix[0] = 1.0 - 2.0 * (yy + zz)
    matrix[1] = 2.0 * (xy + wz)
    matrix[2] = 2.0 * (xz - wy)

    matrix[4] = 2.0 * (xy - wz)
    matrix[5] = 1.0 - 2.0 * (xx + zz)
    matrix[6] = 2.0 * (yz + wx)

    matrix[8] = 2.0 * (xz + wy)
    matrix[9] = 2.0 * (yz - wx)
    matrix[10] = 1.0 - 2.0 * (xx + yy)
    return matrix


def _apply_channel_to_local_matrix(bind_local: Sequence[float], groups: Dict[int, list], tick: float) -> List[float]:
    translation = _sample_keys(groups.get(0), tick)
    rotation = _sample_quaternion_keys(groups.get(1), tick)
    scale = _sample_keys(groups.get(2), tick)

    local = _copy_row44(bind_local)

    if rotation is not None or scale is not None:
        animated = _identity_row44() if rotation is None else _quat_to_game_row44(rotation)
        sx, sy, sz = (1.0, 1.0, 1.0) if scale is None else scale

        # CzanModel scales the columns of its column-vector matrix.  In the
        # transposed row-vector representation those columns are rows.
        for component in range(3):
            animated[component] *= sx
            animated[4 + component] *= sy
            animated[8 + component] *= sz

        # Preserve bind translation unless type 0 supplies an absolute value.
        animated[12] = local[12]
        animated[13] = local[13]
        animated[14] = local[14]
        local = animated

    if translation is not None:
        local[12], local[13], local[14] = translation

    return local


# ---------------------------------------------------------------------------
# ZMB source hierarchy and coordinate conversion
# ---------------------------------------------------------------------------


def _source_nodes(zmb_file):
    nodes = list(zmb_file.bones) + list(zmb_file.mesh_nodes)
    return [node for node in nodes if getattr(node, "node_idx", -1) >= 0]


def _resolve_segment_channels(zab, nodes):
    """Resolve channels from their declared object index or exact metadata name."""
    by_index = {node.node_idx: node for node in nodes}
    by_name = {}
    for node in nodes:
        by_name.setdefault(node.name, []).append(node)

    resolved = {}
    unresolved = set()
    for channel in zab["channels"]:
        node = None
        object_index = channel.get("object_index", -1)
        if object_index >= 0:
            node = by_index.get(object_index)
            if node is None:
                unresolved.add(channel["name"])
                continue
        else:
            matches = by_name.get(channel["name"], [])
            if len(matches) == 1:
                node = matches[0]
            elif len(matches) == 0:
                unresolved.add(channel["name"])
                continue
            else:
                raise RuntimeError(
                    f"ZMB has {len(matches)} exact nodes named {channel['name']!r}, "
                    "while the ZAB object index is -1; metadata cannot select one."
                )

        if node.node_idx in resolved:
            raise RuntimeError(
                f"Two ZAB channels resolve to ZMB node index {node.node_idx}; "
                "refusing to merge absolute metadata."
            )
        resolved[node.node_idx] = channel

    return resolved, unresolved


def _build_bind_world_rows(nodes) -> Dict[int, List[float]]:
    by_index = {node.node_idx: node for node in nodes}
    world = {}
    visiting = set()

    def calculate(node_index: int):
        if node_index in world:
            return world[node_index]
        node = by_index[node_index]
        if node_index in visiting:
            return _copy_row44(node.local_matrix)
        visiting.add(node_index)
        parent_index = getattr(node, "parent_node_idx", -1)
        if parent_index in by_index and parent_index != node_index:
            parent_world = calculate(parent_index)
        else:
            parent_world = _identity_row44()
        result = _mul_row44(node.local_matrix, parent_world)
        visiting.discard(node_index)
        world[node_index] = result
        return result

    for index in by_index:
        calculate(index)
    return world


def _build_animated_world_rows(nodes, channels_by_node: Dict[int, dict], tick: float):
    by_index = {node.node_idx: node for node in nodes}
    local = {}
    for node in nodes:
        channel = channels_by_node.get(node.node_idx)
        groups = channel["groups"] if channel is not None else None
        if groups:
            local[node.node_idx] = _apply_channel_to_local_matrix(node.local_matrix, groups, tick)
        else:
            local[node.node_idx] = _copy_row44(node.local_matrix)

    world = {}
    visiting = set()

    def calculate(node_index: int):
        if node_index in world:
            return world[node_index]
        node = by_index[node_index]
        if node_index in visiting:
            return local[node_index]
        visiting.add(node_index)
        parent_index = getattr(node, "parent_node_idx", -1)
        if parent_index in by_index and parent_index != node_index:
            parent_world = calculate(parent_index)
        else:
            parent_world = _identity_row44()
        result = _mul_row44(local[node_index], parent_world)
        visiting.discard(node_index)
        world[node_index] = result
        return result

    for index in by_index:
        calculate(index)
    return world


def _row_source_to_blender(matrix: Sequence[float]) -> mathutils.Matrix:
    # ZMB uses row vectors.  Transpose to a conventional column-vector matrix,
    # then change axes (X,Y,Z)_ZMB -> (X,-Z,Y)_Blender.
    source_column = mathutils.Matrix((
        (matrix[0], matrix[4], matrix[8], matrix[12]),
        (matrix[1], matrix[5], matrix[9], matrix[13]),
        (matrix[2], matrix[6], matrix[10], matrix[14]),
        (matrix[3], matrix[7], matrix[11], matrix[15]),
    ))
    axis = mathutils.Matrix((
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, -1.0, 0.0),
        (0.0, 1.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    ))
    return axis @ source_column @ axis.inverted()


def _load_armature_source(arm_obj):
    source_path = arm_obj.get("zmb_source_path")
    if not source_path:
        return None
    source_path = bpy.path.abspath(str(source_path))
    if not os.path.isfile(source_path):
        return None
    with open(source_path, "rb") as source_file:
        zmb_file = zmb_format.parse(source_file.read())
    return zmb_file


def _bone_depth(bone) -> int:
    depth = 0
    parent = bone.parent
    while parent is not None:
        depth += 1
        parent = parent.parent
    return depth


def _clean_component(value: float, epsilon: float = 1.0e-8) -> float:
    value = float(value)
    return 0.0 if abs(value) < epsilon else value


def _basis_from_target_pose(bone, target_pose: mathutils.Matrix, target_by_name: Dict[str, mathutils.Matrix]):
    rest = bone.matrix_local
    if bone.parent is None:
        return rest.inverted_safe() @ target_pose

    parent_rest = bone.parent.matrix_local
    parent_pose = target_by_name.get(bone.parent.name, parent_rest)
    return rest.inverted_safe() @ parent_rest @ parent_pose.inverted_safe() @ target_pose


def _new_fcurve(action, data_path: str, index: int, group_name: str):
    existing = action.fcurves.find(data_path, index=index)
    if existing is not None:
        action.fcurves.remove(existing)
    return action.fcurves.new(data_path=data_path, index=index, action_group=group_name)


def _write_fcurve(action, data_path: str, index: int, group_name: str, frames, values):
    curve = _new_fcurve(action, data_path, index, group_name)
    curve.keyframe_points.add(len(frames))
    for key_index, (frame, value) in enumerate(zip(frames, values)):
        point = curve.keyframe_points[key_index]
        point.co = (float(frame), _clean_component(value))
        point.interpolation = "LINEAR"
    curve.update()


def _segment_metadata(segment):
    zab = segment["zab"]
    return {
        "file": os.path.basename(segment["filepath"]),
        "path": segment["filepath"],
        "magic": zab["magic"].decode("latin-1", errors="replace"),
        "header_scale": zab["header_scale"],
        "channel_count": zab["channel_count"],
        "last_tick": zab["last_tick"],
        "frame_count": zab["frame_count"],
        "channel_table": zab["channel_table"],
        "start_frame_offset": segment["start_frame_offset"],
        "header_metadata": zab["header_metadata"],
    }


def _bake_armature_action(context, arm_obj, segments, zmb_file, action_name: str):
    nodes = _source_nodes(zmb_file)
    if not nodes:
        total_channels = sum(len(segment["zab"]["channels"]) for segment in segments)
        return 0, total_channels, None

    # Exact names from the resource metadata are authoritative.  In particular,
    # these games can contain both "head" and "Head" in the same file.  A declared
    # nonnegative object index may disambiguate duplicate ZMB names.
    nodes_by_index = {node.node_idx: node for node in nodes}

    segment_channels = []
    all_channel_names = set()
    unresolved_channel_names = set()
    resolved_node_indices = set()
    for segment in segments:
        channels_by_node, unresolved = _resolve_segment_channels(segment["zab"], nodes)
        segment_channels.append(channels_by_node)
        unresolved_channel_names.update(unresolved)
        resolved_node_indices.update(channels_by_node)
        all_channel_names.update(
            channel["name"] for channel in segment["zab"]["channels"]
        )

    if not resolved_node_indices:
        return 0, len(all_channel_names), None

    arm_bones_by_name = {bone.name: bone for bone in arm_obj.data.bones}
    arm_bones_by_source_name = {
        str(bone.get("zmb_source_name")): bone
        for bone in arm_obj.data.bones
        if bone.get("zmb_source_name", None) is not None
    }
    arm_bones_by_node_index = {
        int(bone.get("zmb_node_index")): bone
        for bone in arm_obj.data.bones
        if bone.get("zmb_node_index", None) is not None
    }
    matched_bones = []
    matched_channel_names = set()
    matched_source_nodes = {}
    for node_index in resolved_node_indices:
        node = nodes_by_index.get(node_index)
        bone = (arm_bones_by_node_index.get(node_index) or
                (arm_bones_by_source_name.get(node.name) if node is not None else None) or
                (arm_bones_by_name.get(node.name) if node is not None else None))
        if node is None or bone is None:
            if node is not None:
                unresolved_channel_names.add(node.name)
            continue
        if bone.name in matched_source_nodes and matched_source_nodes[bone.name].node_idx != node_index:
            raise RuntimeError(
                f"Multiple metadata-selected ZMB nodes map to Blender bone {bone.name!r}."
            )
        matched_source_nodes[bone.name] = node
        matched_bones.append(bone)
        matched_channel_names.add(node.name)
    if not matched_bones:
        return 0, len(all_channel_names), None
    matched_bones.sort(key=_bone_depth)

    bind_world_rows = _build_bind_world_rows(nodes)
    bind_world_bl = {
        node_index: _row_source_to_blender(row)
        for node_index, row in bind_world_rows.items()
    }

    action = bpy.data.actions.new(name=f"{action_name}_{arm_obj.name}")
    if arm_obj.animation_data is None:
        arm_obj.animation_data_create()
    arm_obj.animation_data.action = action

    action["zab_metadata_authority"] = "strict"
    action["zab_numbered_playlist"] = len(segments) > 1
    action["zab_segment_count"] = len(segments)
    action["zab_total_frames"] = sum(segment["zab"]["frame_count"] for segment in segments)
    action["zab_segments_json"] = json.dumps(
        [_segment_metadata(segment) for segment in segments],
        ensure_ascii=False,
        separators=(",", ":"),
    )

    for pose_bone in arm_obj.pose.bones:
        pose_bone.rotation_mode = "QUATERNION"

    frame_base = float(context.scene.frame_start)
    frames = []
    for segment in segments:
        start = segment["start_frame_offset"]
        frames.extend(
            frame_base + start + tick
            for tick in range(segment["zab"]["frame_count"])
        )

    values = {
        bone.name: {
            "location": [[], [], []],
            "rotation": [[], [], [], []],
            "scale": [[], [], []],
        }
        for bone in matched_bones
    }
    previous_quaternions = {}

    for segment, channels_by_node in zip(segments, segment_channels):
        for tick in range(segment["zab"]["frame_count"]):
            animated_world_rows = _build_animated_world_rows(
                nodes, channels_by_node, float(tick)
            )
            target_by_name = {}

            for bone in matched_bones:
                source_node = matched_source_nodes[bone.name]
                bind_world = bind_world_bl[source_node.node_idx]
                animated_world = _row_source_to_blender(
                    animated_world_rows[source_node.node_idx]
                )

                deformation = animated_world @ bind_world.inverted_safe()
                target_pose = deformation @ bone.matrix_local
                target_by_name[bone.name] = target_pose

                basis = _basis_from_target_pose(bone, target_pose, target_by_name)
                location, rotation, scale = basis.decompose()
                rotation.normalize()
                previous = previous_quaternions.get(bone.name)
                if previous is not None:
                    rotation.make_compatible(previous)
                previous_quaternions[bone.name] = rotation.copy()

                for component in range(3):
                    values[bone.name]["location"][component].append(location[component])
                    values[bone.name]["scale"][component].append(scale[component])
                for component in range(4):
                    values[bone.name]["rotation"][component].append(rotation[component])

    for bone in matched_bones:
        bone_name = bone.name
        escaped_name = bone_name.replace("\\", "\\\\").replace('"', '\\"')
        prefix = f'pose.bones["{escaped_name}"]'

        for component in range(3):
            _write_fcurve(
                action,
                f"{prefix}.location",
                component,
                bone_name,
                frames,
                values[bone_name]["location"][component],
            )
        for component in range(4):
            _write_fcurve(
                action,
                f"{prefix}.rotation_quaternion",
                component,
                bone_name,
                frames,
                values[bone_name]["rotation"][component],
            )
        for component in range(3):
            _write_fcurve(
                action,
                f"{prefix}.scale",
                component,
                bone_name,
                frames,
                values[bone_name]["scale"][component],
            )

    action.use_fake_user = True
    skipped_names = all_channel_names.difference(matched_channel_names)
    skipped_names.update(unresolved_channel_names)
    return len(matched_channel_names), len(skipped_names), action


# ---------------------------------------------------------------------------
# Public Blender entry point
# ---------------------------------------------------------------------------


def load_zab(
    context,
    filepath: str,
    fps: float = 60.0,
    load_numbered_playlist: bool = False,
):
    paths = (
        discover_numbered_playlist(filepath)
        if load_numbered_playlist
        else [str(Path(filepath).resolve())]
    )

    segments = []
    frame_offset = 0
    for path in paths:
        with open(path, "rb") as animation_file:
            zab = parse(animation_file.read(), source_name=os.path.basename(path))
        segments.append({
            "filepath": path,
            "zab": zab,
            "start_frame_offset": frame_offset,
        })
        frame_offset += zab["frame_count"]

    if frame_offset > MAX_PLAYLIST_FRAMES:
        raise RuntimeError(
            f"ZAB playlist contains {frame_offset} frames, exceeding the safe "
            f"combined bake limit of {MAX_PLAYLIST_FRAMES}."
        )

    armatures = [obj for obj in context.scene.objects if obj.type == "ARMATURE"]
    if not armatures:
        raise RuntimeError("No armature found in scene. Import the matching ZMB model first.")

    if len(paths) > 1:
        first_stem = Path(paths[0]).stem
        match = _NUMBERED_STEM_RE.match(first_stem)
        action_name = (match.group(1).rstrip("_- ") if match else first_stem) + "_playlist"
    else:
        action_name = Path(filepath).stem

    imported_total = 0
    skipped_total = 0
    built_actions = 0
    source_errors = []

    for arm_obj in armatures:
        try:
            zmb_file = _load_armature_source(arm_obj)
        except Exception as exc:
            source_errors.append(f"{arm_obj.name}: {exc}")
            continue
        if zmb_file is None:
            continue

        imported, skipped, action = _bake_armature_action(
            context, arm_obj, segments, zmb_file, action_name
        )
        imported_total += imported
        skipped_total += skipped
        if action is not None:
            built_actions += 1

    if built_actions == 0:
        detail = ""
        if source_errors:
            detail = " Source errors: " + "; ".join(source_errors)
        raise RuntimeError(
            "No exact ZAB channel names matched an imported ZMB armature. Names "
            "are intentionally case-sensitive because the resource can contain "
            "both 'head' and 'Head'. The armature must retain zmb_source_path and "
            "the source ZMB must still exist."
            + detail
        )

    if fps > 0.0:
        context.scene.render.fps = max(1, int(round(fps)))
        context.scene.render.fps_base = 1.0

    last_frame = int(context.scene.frame_start + frame_offset - 1)
    return imported_total, skipped_total, last_frame, len(paths)

