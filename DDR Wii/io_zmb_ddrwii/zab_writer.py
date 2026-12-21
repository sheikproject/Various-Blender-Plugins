"""CZAN ZAB animation exporter for Blender.

The writer mirrors the recovered CzanModel animation format rather than treating
ZAB as an arbitrary collection of Blender F-curves:

* big-endian ``ZAB GC\0\0`` header;
* inclusive last tick at +0x10;
* 0x40-byte exact-name channel records;
* 0x10-byte group records using metadata-declared strides;
* type 0 absolute translation XYZ, type 1 absolute quaternion XYZW, and
  type 2 absolute scale XYZ;
* source ZMB node hierarchy and bind matrices are authoritative.

Every non-constant track is sampled at the requested CZAN tick rate. Constant
tracks are reduced to their two metadata endpoints, matching retail files while
retaining exact interpolation behavior.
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

from . import zab_reader
from . import zmb_format


HEADER_SIZE = 0x30
CHANNEL_SIZE = 0x40
GROUP_SIZE = 0x10
DEFAULT_MAGIC = b"ZAB GC\x00\x00"
DEFAULT_CHANNEL_FLAGS = 0x111
MAX_TICKS = 200000
_POSE_PATH_RE = re.compile(r'^pose\.bones\["((?:[^"\\]|\\.)*)"\]')


def _pack_name(name: str) -> bytes:
    for encoding in ("shift_jis", "utf-8", "latin-1"):
        try:
            raw = name.encode(encoding)
            break
        except UnicodeEncodeError:
            continue
    else:
        raise RuntimeError(f"ZAB channel name {name!r} cannot be encoded")
    if len(raw) >= 0x30:
        raise RuntimeError(
            f"ZAB channel name {name!r} is {len(raw)} bytes; the metadata field "
            "allows at most 47 bytes plus NUL"
        )
    return raw + b"\0" * (0x30 - len(raw))


def _align4(blob: bytearray) -> None:
    while len(blob) & 3:
        blob.append(0)


def _row_list(matrix: mathutils.Matrix) -> List[float]:
    return [float(matrix[row][column]) for row in range(4) for column in range(4)]


def _row_matrix(values: Sequence[float]) -> mathutils.Matrix:
    vals = list(values[:16])
    if len(vals) < 16:
        vals.extend((1.0 if index in (0, 5, 10, 15) else 0.0) for index in range(len(vals), 16))
    return mathutils.Matrix((vals[0:4], vals[4:8], vals[8:12], vals[12:16]))


def _blender_to_source_row(matrix: mathutils.Matrix) -> List[float]:
    """Inverse of zab_reader._row_source_to_blender."""
    axis = mathutils.Matrix((
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, -1.0, 0.0),
        (0.0, 1.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    ))
    source_column = axis.inverted_safe() @ matrix @ axis
    return _row_list(source_column.transposed())


def _source_nodes(zmb_file):
    return sorted(
        [node for node in list(zmb_file.bones) + list(zmb_file.mesh_nodes)
         if getattr(node, "node_idx", -1) >= 0],
        key=lambda node: node.node_idx,
    )


def _build_bind_world(nodes) -> Dict[int, List[float]]:
    by_index = {node.node_idx: node for node in nodes}
    world: Dict[int, List[float]] = {}
    visiting = set()

    def calculate(index: int) -> List[float]:
        if index in world:
            return world[index]
        node = by_index[index]
        local = _row_matrix(node.local_matrix)
        if index in visiting:
            return _row_list(local)
        visiting.add(index)
        parent_index = int(getattr(node, "parent_node_idx", -1))
        if parent_index in by_index and parent_index != index:
            result = local @ _row_matrix(calculate(parent_index))
        else:
            result = local
        visiting.discard(index)
        world[index] = _row_list(result)
        return world[index]

    for node in nodes:
        calculate(node.node_idx)
    return world


def _find_armature(context) -> bpy.types.Object:
    candidates = []
    if context.active_object is not None:
        candidates.append(context.active_object)
    candidates.extend(obj for obj in context.selected_objects if obj not in candidates)
    for obj in candidates:
        if obj.type == "ARMATURE":
            return obj
        if obj.parent is not None and obj.parent.type == "ARMATURE":
            return obj.parent
    raise RuntimeError("Select the ZMB armature or one of its child meshes")


def _source_zmb_path(arm_obj, explicit_path: Optional[str]) -> str:
    path = explicit_path or str(arm_obj.get("zmb_source_path", ""))
    if not path:
        for child in arm_obj.children:
            candidate = str(child.get("zmb_source_path", ""))
            if candidate:
                path = candidate
                break
    path = bpy.path.abspath(path) if path else ""
    if not path or not os.path.isfile(path):
        raise RuntimeError(
            "A matching source ZMB is required so channel names, node indices, "
            "hierarchy and bind matrices remain authoritative"
        )
    return str(Path(path).resolve())


def _action_template_path(action, explicit_path: Optional[str]) -> Optional[str]:
    if explicit_path:
        path = bpy.path.abspath(explicit_path)
        return str(Path(path).resolve()) if os.path.isfile(path) else None
    raw = action.get("zab_segments_json", "")
    if not raw:
        return None
    try:
        segments = json.loads(str(raw))
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    if not segments:
        return None
    path = segments[0].get("path", "")
    path = bpy.path.abspath(str(path)) if path else ""
    return str(Path(path).resolve()) if path and os.path.isfile(path) else None


def _parse_template(path: Optional[str]):
    if not path:
        return None
    with open(path, "rb") as source:
        return zab_reader.parse(source.read(), source_name=os.path.basename(path))


def _decode_fcurve_bone_name(data_path: str) -> Optional[str]:
    match = _POSE_PATH_RE.match(data_path)
    if match is None:
        return None
    value = match.group(1)
    return value.replace(r'\"', '"').replace(r"\\", "\\")


def _directly_animated_bones(action) -> set:
    names = set()
    for curve in action.fcurves:
        name = _decode_fcurve_bone_name(curve.data_path)
        if name:
            names.add(name)
    return names


def _map_nodes_to_bones(arm_obj, nodes):
    by_index = {
        int(bone.get("zmb_node_index")): bone
        for bone in arm_obj.data.bones
        if bone.get("zmb_node_index", None) is not None
    }
    by_source_name = {}
    for bone in arm_obj.data.bones:
        source_name = bone.get("zmb_source_name", None)
        if source_name is not None:
            by_source_name.setdefault(str(source_name), []).append(bone)
    by_name = {}
    for bone in arm_obj.data.bones:
        by_name.setdefault(bone.name, []).append(bone)

    mapping = {}
    used_bones = set()
    for node in nodes:
        bone = by_index.get(node.node_idx)
        if bone is None:
            source_matches = by_source_name.get(node.name, [])
            if len(source_matches) == 1:
                bone = source_matches[0]
        if bone is None:
            name_matches = by_name.get(node.name, [])
            if len(name_matches) == 1:
                bone = name_matches[0]
        if bone is None or bone.name in used_bones:
            continue
        mapping[node.node_idx] = bone
        used_bones.add(bone.name)
    return mapping


def _ordered_export_nodes(nodes, mapping, template, only_animated: bool, action):
    nodes_by_name = {node.name: node for node in nodes if node.node_idx in mapping}
    ordered = []
    seen = set()
    if template is not None:
        for channel in template["channels"]:
            node = nodes_by_name.get(channel["name"])
            if node is not None and node.node_idx not in seen:
                ordered.append(node)
                seen.add(node.node_idx)
    for node in nodes:
        if node.node_idx in mapping and node.node_idx not in seen:
            ordered.append(node)
            seen.add(node.node_idx)

    if not only_animated:
        return ordered

    animated_names = _directly_animated_bones(action)
    selected = {node.node_idx for node in ordered if mapping[node.node_idx].name in animated_names}
    # Keep ancestors, because a local child channel is only meaningful relative to
    # the animated parent chain used when the action is evaluated.
    by_index = {node.node_idx: node for node in nodes}
    pending = list(selected)
    while pending:
        index = pending.pop()
        parent = int(getattr(by_index[index], "parent_node_idx", -1))
        if parent in mapping and parent not in selected:
            selected.add(parent)
            pending.append(parent)
    return [node for node in ordered if node.node_idx in selected]


def _frame_set(scene, value: float) -> None:
    base = math.floor(float(value))
    scene.frame_set(int(base), subframe=float(value) - base)


def _decompose_source_local(row_values: Sequence[float]):
    source_column = _row_matrix(row_values).transposed()
    location, quaternion, scale = source_column.decompose()
    quaternion.normalize()
    return (
        (float(location.x), float(location.y), float(location.z)),
        (float(quaternion.x), float(quaternion.y), float(quaternion.z), float(quaternion.w)),
        (float(scale.x), float(scale.y), float(scale.z)),
    )


def _compatible_xyzw(value, previous):
    current = tuple(float(component) for component in value)
    if previous is not None and sum(a * b for a, b in zip(current, previous)) < 0.0:
        current = tuple(-component for component in current)
    length_sq = sum(component * component for component in current)
    if length_sq <= 1.0e-20:
        return (0.0, 0.0, 0.0, 1.0)
    inverse = 1.0 / math.sqrt(length_sq)
    return tuple(component * inverse for component in current)


def _is_constant(values: Sequence[Sequence[float]], tolerance: float) -> bool:
    if len(values) < 2:
        return True
    first = values[0]
    for value in values[1:]:
        if any(abs(float(a) - float(b)) > tolerance for a, b in zip(first, value)):
            return False
    return True


def _keys_from_samples(values, last_tick: int, reduce_constant: bool, tolerance: float):
    if not values:
        return []
    if last_tick <= 0:
        return [(0, tuple(values[0]))]
    if reduce_constant and _is_constant(values, tolerance):
        return [(0, tuple(values[0])), (last_tick, tuple(values[-1]))]
    return [(tick, tuple(value)) for tick, value in enumerate(values)]


def _template_channel_map(template):
    if template is None:
        return {}
    return {channel["name"]: channel for channel in template["channels"]}


def _sample_action(
    context,
    arm_obj,
    action,
    nodes,
    mapping,
    export_nodes,
    frame_start: float,
    frame_end: float,
    last_tick: int,
    reduce_constant: bool,
    tolerance: float,
):
    scene = context.scene
    bind_world_rows = _build_bind_world(nodes)
    bind_world_bl = {
        index: zab_reader._row_source_to_blender(row)
        for index, row in bind_world_rows.items()
    }
    by_index = {node.node_idx: node for node in nodes}

    samples = {
        node.node_idx: {"translation": [], "rotation": [], "scale": []}
        for node in export_nodes
    }
    previous_quaternions = {node.node_idx: None for node in export_nodes}

    old_frame = float(scene.frame_current) + float(getattr(scene, "frame_subframe", 0.0))
    old_action = arm_obj.animation_data.action if arm_obj.animation_data else None
    if arm_obj.animation_data is None:
        arm_obj.animation_data_create()
    arm_obj.animation_data.action = action

    try:
        for tick in range(last_tick + 1):
            if last_tick > 0:
                frame = frame_start + (frame_end - frame_start) * (float(tick) / float(last_tick))
            else:
                frame = frame_start
            _frame_set(scene, frame)
            context.view_layer.update()

            animated_world_rows = dict(bind_world_rows)
            for node in export_nodes:
                bone = mapping[node.node_idx]
                pose_bone = arm_obj.pose.bones.get(bone.name)
                if pose_bone is None:
                    continue
                deformation = pose_bone.matrix.copy() @ bone.matrix_local.inverted_safe()
                animated_world_bl = deformation @ bind_world_bl[node.node_idx]
                animated_world_rows[node.node_idx] = _blender_to_source_row(animated_world_bl)

            for node in export_nodes:
                world = _row_matrix(animated_world_rows[node.node_idx])
                parent_index = int(getattr(node, "parent_node_idx", -1))
                if parent_index in animated_world_rows and parent_index != node.node_idx:
                    local = world @ _row_matrix(animated_world_rows[parent_index]).inverted_safe()
                else:
                    local = world
                translation, quaternion, scale = _decompose_source_local(_row_list(local))
                quaternion = _compatible_xyzw(quaternion, previous_quaternions[node.node_idx])
                previous_quaternions[node.node_idx] = quaternion
                samples[node.node_idx]["translation"].append(translation)
                samples[node.node_idx]["rotation"].append(quaternion)
                samples[node.node_idx]["scale"].append(scale)
    finally:
        arm_obj.animation_data.action = old_action
        _frame_set(scene, old_frame)
        context.view_layer.update()

    channels = []
    for node in export_nodes:
        source = samples[node.node_idx]
        channels.append({
            "name": node.name,
            "node_index": node.node_idx,
            "translation": _keys_from_samples(
                source["translation"], last_tick, reduce_constant, tolerance),
            "rotation": _keys_from_samples(
                source["rotation"], last_tick, reduce_constant, tolerance),
            "scale": _keys_from_samples(
                source["scale"], last_tick, reduce_constant, tolerance),
        })
    return channels


def build_zab_bytes(
    channels,
    last_tick: int,
    template=None,
    write_object_indices: bool = False,
) -> bytes:
    """Build one self-contained ZAB from already sampled absolute tracks."""
    if last_tick < 0 or last_tick > MAX_TICKS:
        raise RuntimeError(f"Invalid ZAB inclusive last tick {last_tick}")
    if not channels:
        raise RuntimeError("No ZMB nodes were selected for ZAB export")

    template_by_name = _template_channel_map(template)
    magic = template["magic"] if template is not None else DEFAULT_MAGIC
    if len(magic) != 8 or not magic.startswith(b"ZAB "):
        magic = DEFAULT_MAGIC
    scale = float(template["header_scale"]) if template is not None else 1.0
    metadata = template["header_metadata"] if template is not None else {
        "u14": 0, "u18": 0, "s1c": -1, "u24": 0, "u28": 0, "u2c": 0,
    }

    channel_table = HEADER_SIZE
    group_table_start = channel_table + len(channels) * CHANNEL_SIZE
    blob = bytearray(group_table_start + len(channels) * 3 * GROUP_SIZE)

    struct.pack_into(">8sfIIIIiIIII", blob, 0,
                     magic, scale, len(channels), int(last_tick),
                     int(metadata.get("u14", 0)), int(metadata.get("u18", 0)),
                     int(metadata.get("s1c", -1)), channel_table,
                     int(metadata.get("u24", 0)), int(metadata.get("u28", 0)),
                     int(metadata.get("u2c", 0)))

    group_specs = ((0, 0x10, "translation"), (1, 0x14, "rotation"), (2, 0x10, "scale"))
    key_patches = []
    for channel_index, channel in enumerate(channels):
        channel_offset = channel_table + channel_index * CHANNEL_SIZE
        group_offset = group_table_start + channel_index * 3 * GROUP_SIZE
        blob[channel_offset:channel_offset + 0x30] = _pack_name(channel["name"])
        template_channel = template_by_name.get(channel["name"])
        object_index = (
            int(template_channel.get("object_index", -1))
            if template_channel is not None
            else (int(channel["node_index"]) if write_object_indices else -1)
        )
        flags = int(template_channel.get("flags", DEFAULT_CHANNEL_FLAGS)) if template_channel else DEFAULT_CHANNEL_FLAGS
        struct.pack_into(">iIII", blob, channel_offset + 0x30,
                         object_index, 3, flags, group_offset)

        for group_index, (key_type, stride, field) in enumerate(group_specs):
            keys = list(channel[field])
            if not keys:
                raise RuntimeError(f"Channel {channel['name']!r} has no {field} keys")
            record_offset = group_offset + group_index * GROUP_SIZE
            struct.pack_into(">IIII", blob, record_offset,
                             key_type, stride, len(keys), 0)
            key_patches.append((record_offset + 0x0C, key_type, stride, keys))

    for pointer_offset, key_type, stride, keys in key_patches:
        _align4(blob)
        key_offset = len(blob)
        struct.pack_into(">I", blob, pointer_offset, key_offset)
        component_count = 4 if key_type == 1 else 3
        for tick, values in keys:
            if tick < 0 or tick > last_tick:
                raise RuntimeError(f"Key tick {tick} lies outside 0..{last_tick}")
            if len(values) < component_count:
                raise RuntimeError("ZAB key has fewer components than its metadata stride")
            blob.extend(struct.pack(">I", int(tick)))
            blob.extend(struct.pack(">" + "f" * component_count,
                                    *(float(value) for value in values[:component_count])))
            expected = stride - 4 - component_count * 4
            if expected > 0:
                blob.extend(b"\0" * expected)

    return bytes(blob)


def save(
    context,
    filepath: str,
    arm_obj=None,
    source_zmb: Optional[str] = None,
    template_zab: Optional[str] = None,
    tick_rate: int = 60,
    use_scene_range: bool = False,
    only_animated_bones: bool = False,
    reduce_constant_tracks: bool = True,
    constant_tolerance: float = 1.0e-6,
    write_object_indices: bool = False,
):
    arm_obj = arm_obj or _find_armature(context)
    action = arm_obj.animation_data.action if arm_obj.animation_data else None
    if action is None:
        raise RuntimeError("The selected armature has no active Blender Action")

    zmb_path = _source_zmb_path(arm_obj, source_zmb)
    with open(zmb_path, "rb") as source:
        zmb_file = zmb_format.parse(
            source.read(), force_stage=bool(arm_obj.get("zmb_is_stage", False)))
    zmb_file.source_path = zmb_path
    nodes = _source_nodes(zmb_file)
    mapping = _map_nodes_to_bones(arm_obj, nodes)
    if not mapping:
        raise RuntimeError("No exact ZMB node metadata matched bones in the selected armature")

    template_path = _action_template_path(action, template_zab)
    template = _parse_template(template_path)
    export_nodes = _ordered_export_nodes(
        nodes, mapping, template, only_animated_bones, action)
    if not export_nodes:
        raise RuntimeError("No animated ZMB bones remained after channel filtering")

    if use_scene_range:
        frame_start = float(context.scene.frame_start)
        frame_end = float(context.scene.frame_end)
    else:
        frame_start = float(action.frame_range[0])
        frame_end = float(action.frame_range[1])
    if frame_end < frame_start:
        frame_start, frame_end = frame_end, frame_start

    scene_fps = float(context.scene.render.fps) / max(
        1.0e-12, float(context.scene.render.fps_base))
    if tick_rate <= 0 or scene_fps <= 0.0:
        raise RuntimeError("Animation FPS and ZAB tick rate must be positive")
    last_tick = int(round((frame_end - frame_start) * float(tick_rate) / scene_fps))
    last_tick = max(0, last_tick)
    if last_tick > MAX_TICKS:
        raise RuntimeError(
            f"The selected range requires {last_tick + 1} ZAB samples, exceeding "
            f"the safe limit of {MAX_TICKS + 1}"
        )

    channels = _sample_action(
        context, arm_obj, action, nodes, mapping, export_nodes,
        frame_start, frame_end, last_tick,
        reduce_constant_tracks, float(constant_tolerance))
    data = build_zab_bytes(
        channels, last_tick, template=template,
        write_object_indices=write_object_indices)

    output = Path(filepath)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(data)
    return {
        "path": str(output),
        "channels": len(channels),
        "last_tick": last_tick,
        "frame_count": last_tick + 1,
        "bytes": len(data),
        "template": template_path or "",
        "source_zmb": zmb_path,
    }
