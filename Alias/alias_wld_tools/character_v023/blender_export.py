from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
import hashlib
import json
import math
import re

import bpy
from mathutils import Matrix, Vector

from .template_store import choose_template_for_scene, export_scope_objects
from .wld_parser import NO_TEXTURE, Model, Vertex, WldError, WldFile, safe_name
from .wld_weight_transfer import WldSurfaceWeightTransfer
from .wld_writer import (
    ExportMeshGroup,
    ExportModel,
    MaterialSurface,
    TexturePayload,
    build_model_wld,
    triangles_to_degenerate_strip,
    validate_dds,
)

GAME_SCALE = 0.01


@dataclass
class ExportDiagnostics:
    reduced_weight_vertices: set[tuple[str, int, int]] = field(default_factory=set)
    normalized_weight_vertices: set[tuple[str, int, int]] = field(default_factory=set)
    eye_swapped_models: set[str] = field(default_factory=set)
    alpha_dds_fixed: set[str] = field(default_factory=set)
    alpha_materials: set[str] = field(default_factory=set)

    def messages(self) -> list[str]:
        messages: list[str] = []
        if self.reduced_weight_vertices:
            messages.append(
                f"Reduced {len(self.reduced_weight_vertices)} vertex weight record(s) to the "
                "two influences used by the Alias vertex shader."
            )
        if self.normalized_weight_vertices:
            messages.append(
                f"Normalized {len(self.normalized_weight_vertices)} vertex weight record(s) so "
                "the first two byte weights total 255."
            )
        if self.eye_swapped_models:
            names = ", ".join(sorted(self.eye_swapped_models))
            messages.append(f"Corrected mirrored eye-bone assignments for: {names}.")
        if self.alpha_dds_fixed:
            names = ", ".join(sorted(self.alpha_dds_fixed))
            messages.append(f"Added the required DDS alpha-pixel flag to: {names}.")
        if self.alpha_materials:
            names = ", ".join(sorted(self.alpha_materials))
            messages.append(f"Placed transparent material(s) in the WLD alpha bucket: {names}.")
        return messages


def _game_position_from_blender(value: Vector) -> tuple[float, float, float]:
    """Convert Blender mesh coordinates back to Alias game space.

    The importer/game basis uses the opposite Blender X direction. The old
    exporter omitted that X sign, which reflected exported character models
    left-to-right.  The transformation remains a proper rotation because Y/Z
    are also exchanged/sign-adjusted, so triangle winding does not need a
    second flip.
    """
    x = -value.x
    return x / GAME_SCALE, value.z / GAME_SCALE, -value.y / GAME_SCALE


def _game_normal_from_blender(value: Vector) -> tuple[float, float, float]:
    normal = value.normalized() if value.length > 1.0e-12 else Vector((0.0, 0.0, 1.0))
    x = -normal.x
    return x, normal.z, -normal.y


def _armature_object(obj):
    if obj.parent is not None and obj.parent.type == "ARMATURE":
        return obj.parent
    for modifier in obj.modifiers:
        if modifier.type == "ARMATURE" and modifier.object is not None:
            return modifier.object
    return None


def _object_to_rig_matrix(obj) -> Matrix:
    armature = _armature_object(obj)
    if armature is not None:
        return armature.matrix_world.inverted_safe() @ obj.matrix_world
    return obj.matrix_world.copy()


def _weight_bytes(
    weight_pairs: list[tuple[int, float]],
    diagnostics: ExportDiagnostics | None = None,
    vertex_key: tuple[str, int, int] | None = None,
) -> list[tuple[int, int]]:
    """Quantize the only two skin influences read by the Alias vertex shader."""
    combined: dict[int, float] = defaultdict(float)
    for bone, weight in weight_pairs:
        if weight > 0.0 and math.isfinite(weight):
            combined[int(bone)] += float(weight)

    ordered_all = sorted(combined.items(), key=lambda item: (-item[1], item[0]))
    if not ordered_all:
        return []
    if diagnostics is not None and vertex_key is not None and len(ordered_all) > 2:
        diagnostics.reduced_weight_vertices.add(vertex_key)

    ordered = ordered_all[:2]
    total = sum(weight for _, weight in ordered)
    if total <= 1.0e-12:
        return []
    original_total = sum(weight for _, weight in ordered_all)
    if (
        diagnostics is not None
        and vertex_key is not None
        and (len(ordered_all) > 2 or abs(original_total - 1.0) > 1.0e-4)
    ):
        diagnostics.normalized_weight_vertices.add(vertex_key)

    if len(ordered) == 1:
        return [(ordered[0][0], 255)]

    first = int(round(ordered[0][1] * 255.0 / total))
    first = max(1, min(254, first))
    return [(ordered[0][0], first), (ordered[1][0], 255 - first)]


def _bone_index_from_numeric_name(name: str) -> int | None:
    match = re.fullmatch(r"Bone_(\d+)", str(name), flags=re.IGNORECASE)
    return int(match.group(1)) if match else None


def _bone_map_for_object(obj, model: Model, bone_names: list[str], bone_fallbacks: dict[int, int]) -> dict[str, int]:
    """Map Blender vertex-group names to WLD bone references using WLD-derived names only.

    No armature collection order, .blend metadata, proximity transfer, or foreign
    Bone_XX semantics are used. Names come from the source WLD rig/FemAnim WLD
    and the source WLD special-bone table embedded at import time.
    """
    bone_limit = int(model.bone_reference_count)
    mapping: dict[str, int] = {}

    def resolve_index(index: int) -> int | None:
        seen: set[int] = set()
        current = int(index)
        while current >= bone_limit and current in bone_fallbacks and current not in seen:
            seen.add(current)
            current = int(bone_fallbacks[current])
        return current if 0 <= current < bone_limit else None

    for index, name in enumerate(bone_names):
        resolved = resolve_index(index)
        if resolved is None:
            continue
        mapping[str(name)] = resolved
        mapping[str(name).casefold()] = resolved

    # Numeric names are accepted only as literal WLD indices. This supports
    # files imported without a sibling FemAnim.wld while avoiding any use of
    # Blender bone ordering.
    for index in range(max(len(bone_names), bone_limit)):
        resolved = resolve_index(index)
        if resolved is None:
            continue
        for numeric in (f"Bone_{index}", f"Bone_{index:02d}"):
            mapping[numeric] = resolved
            mapping[numeric.casefold()] = resolved

    return mapping


def _vertex_bone_weights(
    obj,
    mesh_vertex,
    bone_by_name: dict[str, int],
    diagnostics: ExportDiagnostics,
) -> list[tuple[int, int]]:
    pairs: list[tuple[int, float]] = []
    for membership in mesh_vertex.groups:
        if membership.group >= len(obj.vertex_groups):
            continue
        name = obj.vertex_groups[membership.group].name
        bone = bone_by_name.get(name)
        if bone is None:
            bone = bone_by_name.get(str(name).casefold())
        if bone is not None:
            pairs.append((bone, float(membership.weight)))
    return _weight_bytes(
        pairs,
        diagnostics,
        (str(obj.name), int(mesh_vertex.index), -1),
    )


def _loop_normal(mesh, loop_index: int, fallback_vertex: int) -> Vector:
    try:
        normal = Vector(mesh.loops[loop_index].normal)
        if normal.length > 1.0e-12:
            return normal
    except Exception:
        pass
    normal = Vector(mesh.vertices[fallback_vertex].normal)
    return normal if normal.length > 1.0e-12 else Vector((0.0, 0.0, 1.0))


def _uv_for_loop(mesh, loop_index: int) -> tuple[float, float]:
    if not mesh.uv_layers or mesh.uv_layers.active is None:
        raise WldError("A model mesh has no active UV map")
    uv = mesh.uv_layers.active.data[loop_index].uv
    return float(uv.x), 1.0 - float(uv.y)


def _quantized_key(group_index, source_vertex, position, normal, uv, weights) -> tuple:
    return (
        group_index,
        source_vertex,
        *(round(value, 7) for value in position),
        *(round(value, 7) for value in normal),
        *(round(value, 7) for value in uv),
        weights,
    )


def _image_bytes(image) -> bytes:
    packed = getattr(image, "packed_file", None)
    if packed is not None:
        data = getattr(packed, "data", None)
        if data is not None:
            try:
                return bytes(data)
            except Exception:
                pass
    filepath = getattr(image, "filepath_raw", "") or getattr(image, "filepath", "")
    if not filepath:
        raise WldError(f"Image {image.name!r} has no DDS file or packed data")
    path = Path(bpy.path.abspath(filepath))
    if not path.exists():
        raise WldError(f"DDS image file was not found: {path}")
    return path.read_bytes()


def _texture_name(image, node) -> str:
    stored = image.get("alias_wld_texture_name") if hasattr(image, "get") else None
    if stored:
        name = str(stored)
    elif getattr(node, "label", "") and str(node.label).lower().endswith(".tex"):
        name = str(node.label)
    else:
        image_name = str(image.name)
        if ":" in image_name:
            image_name = image_name.split(":", 1)[1]
        if image_name.lower().endswith(".tex"):
            name = image_name
        else:
            filepath = getattr(image, "filepath_raw", "") or getattr(image, "filepath", "")
            stem = Path(filepath).stem if filepath else Path(image_name).stem
            name = f"{safe_name(stem)}.tex"
    encoded = name.encode("ascii", "replace")
    if len(encoded) > 39:
        name = encoded[:39].decode("ascii", "ignore")
    return name


def _principled_node(material):
    if material is None or not material.use_nodes or material.node_tree is None:
        return None
    return next((node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED"), None)


def _linked_image_node(socket):
    if socket is None or not socket.is_linked:
        return None
    visited = set()
    stack = [link.from_node for link in socket.links]
    while stack:
        node = stack.pop(0)
        pointer = node.as_pointer() if hasattr(node, "as_pointer") else id(node)
        if pointer in visited:
            continue
        visited.add(pointer)
        if node.type == "TEX_IMAGE" and getattr(node, "image", None) is not None:
            return node
        for input_socket in node.inputs:
            for link in input_socket.links:
                stack.append(link.from_node)
    return None


def _material_image_nodes(material):
    if material is None or not material.use_nodes or material.node_tree is None:
        return None, None
    nodes = [
        node
        for node in material.node_tree.nodes
        if node.type == "TEX_IMAGE" and getattr(node, "image", None) is not None
    ]
    if not nodes:
        return None, None

    base = next((node for node in nodes if node.name == "Base Texture"), None)
    reflection = next((node for node in nodes if node.name == "Reflection Texture"), None)
    principled = _principled_node(material)
    if base is None and principled is not None:
        base = _linked_image_node(principled.inputs.get("Base Color"))
    if reflection is None:
        reflection = next(
            (
                node
                for node in nodes
                if any(
                    token in (str(node.name) + " " + str(node.label)).lower()
                    for token in ("reflect", "environment", " env")
                )
            ),
            None,
        )
    if base is None:
        base = next((node for node in nodes if node is not reflection), nodes[0])
    if reflection is base:
        reflection = None
    return base, reflection


def _material_is_transparent(
    material,
    base_texture: TexturePayload | None,
    honor_stored_render_class: bool = False,
) -> bool:
    if material is None:
        return False
    stored = material.get("alias_wld_render_class") if hasattr(material, "get") else None
    if honor_stored_render_class and stored is not None:
        return int(stored) == 2
    lower = material.name.lower()
    if any(token in lower for token in ("_tr", "alpha", "transparent", "strand", "fringe")):
        return True
    if base_texture is not None:
        tag = base_texture.fourcc.to_bytes(4, "little", signed=False)
        if tag in (b"DXT2", b"DXT3", b"DXT4", b"DXT5"):
            return True
        if any(token in base_texture.name.lower() for token in ("_tr", "alpha", "strand", "fringe")):
            return True
    # A linked Principled alpha socket is not enough by itself. Several source
    # importers connect the alpha output for every DDS, including fully opaque
    # DXT1 eye textures. Treat only an explicitly transparent material or an
    # alpha-capable/name-marked DDS as transparent.
    blend_method = getattr(material, "blend_method", None)
    if blend_method and blend_method != "OPAQUE":
        return True
    surface_method = getattr(material, "surface_render_method", None)
    if surface_method and str(surface_method).upper() not in {"DITHERED", "OPAQUE"}:
        return True
    return False


class TextureRegistry:
    def __init__(self, diagnostics: ExportDiagnostics) -> None:
        self.diagnostics = diagnostics
        self.textures: list[TexturePayload] = []
        self._by_key: dict[tuple, int] = {}
        self._used_names: set[str] = set()

    def _register_payload(self, payload: TexturePayload) -> int:
        name = payload.name
        data = payload.data
        key = (name.lower(), hashlib.sha1(data).digest())
        existing = self._by_key.get(key)
        if existing is not None:
            return existing

        base = name
        suffix = 2
        while name.lower() in self._used_names:
            stem = Path(base).stem
            name = f"{stem}_{suffix}.tex"
            suffix += 1
        self._used_names.add(name.lower())
        payload = replace(payload, name=name)
        index = len(self.textures)
        self.textures.append(payload)
        self._by_key[key] = index
        return index

    def register(self, node) -> int:
        if node is None or getattr(node, "image", None) is None:
            return NO_TEXTURE
        image = node.image
        data = _image_bytes(image)
        name = _texture_name(image, node)
        payload = validate_dds(data, name)
        if payload.dds_alpha_flag_fixed:
            self.diagnostics.alpha_dds_fixed.add(name)
        return self._register_payload(payload)

    def register_template_texture(self, texture) -> int:
        payload = validate_dds(texture.dds, texture.name)
        if payload.dds_alpha_flag_fixed:
            self.diagnostics.alpha_dds_fixed.add(texture.name)
        return self._register_payload(replace(payload, flags=texture.flags))


def _material_settings(
    material,
    registry: TextureRegistry,
    template: WldFile,
    template_surface=None,
):
    base_node, reflection_node = _material_image_nodes(material)
    base_index = registry.register(base_node)
    reflection_index = registry.register(reflection_node)
    base_texture = registry.textures[base_index] if base_index != NO_TEXTURE else None
    transparent = _material_is_transparent(
        material, base_texture, template_surface is not None
    )

    # Only an imported Alias material may inherit an original surface record.
    # A foreign/new material in slot N is not surface N from the template.
    # The old slot-based inheritance turned an eye material in slot 11 into the
    # cocktail reflection shader (flags 0x29), so the game rendered white eyes.
    if template_surface is not None:
        flags = int(template_surface.flags)
        parameters = tuple(float(value) for value in template_surface.parameters)
        render_class = int(template_surface.render_class)
    else:
        flags = 0x29 if reflection_index != NO_TEXTURE else 0x25
        parameters = (0.25, 0.25, 0.25, 1.0, 0.0) if reflection_index != NO_TEXTURE else (0.0, 0.0, 0.0, 1.0, 0.0)
        render_class = 2 if transparent else 0
    if template_surface is not None and material is not None and hasattr(material, "get"):
        stored_flags = material.get("alias_wld_flags")
        stored_render_class = material.get("alias_wld_render_class")
        stored_parameters = material.get("alias_wld_parameters")
        if stored_flags is not None:
            flags = int(stored_flags)
        if stored_render_class is not None:
            render_class = int(stored_render_class)
        if stored_parameters is not None and len(stored_parameters) >= 5:
            parameters = (
                float(material.alias_rgb_specular[0]),
                float(material.alias_rgb_specular[1]),
                float(material.alias_rgb_specular[2]),
                float(material.alias_material_parameter_4),
                float(material.alias_material_parameter_5),
            )
    elif transparent:
        render_class = 2

    # Preserve any unknown original texture slots, but replace the two slots
    # represented by Blender nodes. Alias stores the environment/reflection
    # texture in slot 3, not slot 1.
    texture_indices = [NO_TEXTURE, NO_TEXTURE, NO_TEXTURE, NO_TEXTURE]
    if template_surface is not None:
        for slot, index in enumerate(template_surface.texture_indices):
            if index == NO_TEXTURE:
                continue
            if index < 0 or index >= len(template.textures):
                raise WldError("An original material references an invalid texture")
            texture_indices[slot] = registry.register_template_texture(template.textures[index])
    texture_indices[0] = base_index
    texture_indices[3] = reflection_index

    return flags, render_class, parameters, tuple(texture_indices), transparent


def _validate_modifiers(obj) -> None:
    unsupported = [
        modifier.name
        for modifier in obj.modifiers
        if modifier.type != "ARMATURE" and modifier.show_viewport
    ]
    if unsupported:
        raise WldError(
            f"{obj.name}: apply or disable geometry modifiers before export: {', '.join(unsupported)}"
        )


@dataclass
class _MaterialSlotSettings:
    flags: int
    render_class: int
    parameters: tuple[float, float, float, float, float]
    texture_indices: tuple[int, int, int, int]
    transparent: bool
    bucket: int
    order: int
    preferred_group: int


@dataclass
class _TriangleInput:
    material_slot: int
    loops: tuple[int, int, int]
    bones: frozenset[int]
    preferred_group: int = -1
    # -1 means use the Blender vertex groups directly.  Non-negative values
    # select weights transferred from that original WLD mesh group.
    weight_group: int = -1


@dataclass
class _GroupBuild:
    seed_palette: list[int]
    used_bones: set[int]
    triangles: list[_TriangleInput]
    material_slots: set[int]
    template_group_index: int = -1


def _assign_groups(triangles: list[_TriangleInput], original_palettes: list[list[int]]) -> list[_GroupBuild]:
    groups = [
        _GroupBuild(list(palette), set(), [], set(), index)
        for index, palette in enumerate(original_palettes)
    ]
    if not groups:
        groups.append(_GroupBuild([], set(), [], set(), -1))

    for triangle in triangles:
        # Imported material slots remember their original mesh group. Keep that
        # mapping whenever possible; moving faces between groups can change the
        # bone palette used by the game's vertex shader even when the names and
        # weights appear equivalent in Blender.
        preferred = int(triangle.preferred_group)
        if 0 <= preferred < len(groups):
            candidate = groups[preferred]
            if len(candidate.used_bones | set(triangle.bones)) <= 32:
                group_index = preferred
            else:
                group_index = -1
        else:
            group_index = -1

        if group_index < 0:
            candidates = []
            for index, group in enumerate(groups):
                union = group.used_bones | set(triangle.bones)
                if len(union) > 32:
                    continue
                seed = set(group.seed_palette)
                score = len(group.used_bones & set(triangle.bones)) * 10
                if triangle.bones.issubset(seed):
                    score += 1000
                else:
                    score += len(seed & set(triangle.bones))
                if triangle.material_slot in group.material_slots:
                    score += 100
                if group.triangles:
                    score += 1
                candidates.append((score, -index, index))
            if candidates:
                group_index = max(candidates)[2]
            else:
                group_index = len(groups)
                groups.append(_GroupBuild([], set(), [], set(), -1))

        group = groups[group_index]
        group.used_bones.update(triangle.bones)
        group.triangles.append(triangle)
        group.material_slots.add(triangle.material_slot)

    return [group for group in groups if group.triangles]


def _surface_slot_metadata(
    obj,
    template_model: Model,
    slot_index: int,
    render_class: int,
    transparent: bool,
    inherit_template_surface: bool,
) -> tuple[int, int, int]:
    """Return preferred group, bucket and stable order for one Blender slot.

    v0.4.4 imports store these arrays explicitly. Older scenes are repaired by
    the fact that the original importer created material slots in WLD surface
    order, so slot N maps to original surface N until the user removes/reorders
    slots.
    """
    def read_array(name):
        try:
            json_value = obj.get(name + "_json")
            if json_value:
                return list(json.loads(str(json_value)))
            value = obj.get(name)
            return list(value) if value is not None else []
        except Exception:
            return []

    groups = read_array("alias_wld_surface_groups")
    buckets = read_array("alias_wld_surface_buckets")
    orders = read_array("alias_wld_surface_orders")
    if slot_index < len(groups) and slot_index < len(buckets):
        group = int(groups[slot_index])
        bucket = int(buckets[slot_index])
        order = int(orders[slot_index]) if slot_index < len(orders) else slot_index
        return group, bucket, order

    if inherit_template_surface and 0 <= slot_index < len(template_model.surfaces):
        surface = template_model.surfaces[slot_index]
        return int(surface.mesh_group), int(surface.bucket), int(surface.index)

    # New material slots have no original surface identity. Confirmed alpha
    # materials must be emitted in bucket 1; the writer can introduce that
    # second bucket even when the template did not already use it.
    bucket = 1 if transparent else 0
    return -1, bucket, 0x10000 + slot_index


def _model_eye_mean_x(model: Model, bone: int) -> float | None:
    weighted_x = 0.0
    total_weight = 0.0
    for group in model.groups:
        referenced: set[int] = set()
        for surface_index in group.surface_indices:
            if surface_index < 0 or surface_index >= len(model.surfaces):
                continue
            surface = model.surfaces[surface_index]
            start = int(surface.start_index)
            end = start + int(surface.index_count)
            referenced.update(model.indices[start:end])
        for vertex_index in referenced:
            if vertex_index < 0 or vertex_index >= len(model.vertices):
                continue
            vertex = model.vertices[vertex_index]
            for blend_index, blend_weight in zip(vertex.blend_indices, vertex.blend_weights):
                if blend_weight <= 0 or blend_index % 3:
                    continue
                slot = blend_index // 3
                if slot >= len(group.bone_palette) or int(group.bone_palette[slot]) != bone:
                    continue
                weighted_x += float(vertex.position[0]) * float(blend_weight)
                total_weight += float(blend_weight)
    return weighted_x / total_weight if total_weight > 0.0 else None


def _weights_eye_mean_x(
    game_positions: dict[int, tuple[float, float, float]],
    records,
    bone: int,
) -> float | None:
    weighted_x = 0.0
    total_weight = 0.0
    for key, weights in records:
        source_index = int(key[0] if isinstance(key, tuple) else key)
        position = game_positions.get(source_index)
        if position is None:
            continue
        for candidate, byte_weight in weights:
            if int(candidate) == bone and byte_weight > 0:
                weighted_x += float(position[0]) * float(byte_weight)
                total_weight += float(byte_weight)
    return weighted_x / total_weight if total_weight > 0.0 else None


def _should_swap_eye_bones(
    template_model: Model,
    game_positions: dict[int, tuple[float, float, float]],
    direct_weights: dict[int, tuple[tuple[int, int], ...]],
    transferred_weights: dict[tuple[int, int], tuple[tuple[int, int], ...]],
) -> bool:
    if int(template_model.bone_reference_count) <= 30:
        return False
    expected_29 = _model_eye_mean_x(template_model, 29)
    expected_30 = _model_eye_mean_x(template_model, 30)
    records = list(direct_weights.items()) or list(transferred_weights.items())
    actual_29 = _weights_eye_mean_x(game_positions, records, 29)
    actual_30 = _weights_eye_mean_x(game_positions, records, 30)
    if None in (expected_29, expected_30, actual_29, actual_30):
        return False
    expected_delta = float(expected_29) - float(expected_30)
    actual_delta = float(actual_29) - float(actual_30)
    return abs(expected_delta) > 1.0e-6 and abs(actual_delta) > 1.0e-6 and expected_delta * actual_delta < 0.0


def _swap_eye_weights(weights: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
    return tuple((30 if bone == 29 else 29 if bone == 30 else bone, weight) for bone, weight in weights)


def _object_template_slot(obj, template: WldFile) -> int:
    try:
        value = obj.get("alias_wld_model_index")
        if value is not None:
            index = int(value)
            if 0 <= index < len(template.models):
                return index
    except Exception:
        pass
    try:
        serialized = str(obj.get("alias_wld_serialized_name") or obj.name)
    except Exception:
        serialized = str(obj.name)
    matches = [model.index for model in template.models if model.name == serialized]
    if len(matches) == 1:
        return int(matches[0])
    raise WldError(
        f"{obj.name}: no unambiguous physical WLD model slot is attached to this object"
    )


def _serialized_model_name(obj, template_model: Model) -> str:
    try:
        imported_name = str(obj.get("alias_wld_import_object_name") or "")
        original_name = str(obj.get("alias_wld_serialized_name") or template_model.name)
    except Exception:
        imported_name = ""
        original_name = template_model.name
    # Blender suffixes duplicate object names on import. Keep the serialized WLD
    # name until the user deliberately renames the object.
    if imported_name and str(obj.name) == imported_name:
        return original_name
    name = str(obj.name).strip()
    if not name:
        raise WldError(f"Physical model slot {template_model.index} has an empty model name")
    return name


def _build_model(
    obj,
    template: WldFile,
    registry: TextureRegistry,
    bone_names: list[str],
    bone_fallbacks: dict[int, int],
    template_id: str,
    diagnostics: ExportDiagnostics,
) -> ExportModel:
    template_slot = _object_template_slot(obj, template)
    template_model = template.models[template_slot]
    serialized_name = _serialized_model_name(obj, template_model)
    _validate_modifiers(obj)

    try:
        imported_from_this_wld = str(obj.get("alias_wld_template_id") or "") == str(template_id)
    except Exception:
        imported_from_this_wld = False

    mesh = obj.data
    if not mesh.vertices:
        raise WldError(f"{obj.name}: mesh has no vertices")
    mesh.calc_loop_triangles()
    if not mesh.loop_triangles:
        raise WldError(f"{obj.name}: mesh has no faces")

    used_slots = sorted({int(poly.material_index) for poly in mesh.polygons if poly.loop_total >= 3})
    slot_settings: dict[int, _MaterialSlotSettings] = {}
    for slot_index in used_slots:
        if slot_index < 0 or slot_index >= len(obj.material_slots):
            raise WldError(f"{obj.name}: polygon uses missing material slot {slot_index}")
        template_surface = (
            template_model.surfaces[slot_index]
            if imported_from_this_wld and 0 <= slot_index < len(template_model.surfaces)
            else None
        )
        flags, render_class, parameters, texture_indices, transparent = _material_settings(
            obj.material_slots[slot_index].material,
            registry,
            template,
            template_surface,
        )
        preferred_group, bucket, order = _surface_slot_metadata(
            obj, template_model, slot_index, render_class, transparent, imported_from_this_wld
        )
        if transparent and not imported_from_this_wld and bucket == 1:
            material = obj.material_slots[slot_index].material
            diagnostics.alpha_materials.add(material.name if material is not None else f"{obj.name}:slot {slot_index}")
        slot_settings[slot_index] = _MaterialSlotSettings(
            flags=flags,
            render_class=render_class,
            parameters=parameters,
            texture_indices=texture_indices,
            transparent=transparent,
            bucket=bucket,
            order=order,
            preferred_group=preferred_group,
        )

    weighted = template_model.bone_reference_count > 0
    object_matrix = _object_to_rig_matrix(obj)

    # Models created by the unchanged Alias importer retain their explicit WLD
    # groups and may be exported with their Blender weights.  A renamed foreign
    # replacement has a different bind rig even when its groups happen to be
    # called Bone_XX.  For those models, transfer weights from the original WLD
    # surface and preserve the original mesh-group palettes.
    transfer = None
    bone_by_name: dict[str, int] = {}
    direct_weights: dict[int, tuple[tuple[int, int], ...]] = {}
    transferred_weights: dict[tuple[int, int], tuple[tuple[int, int], ...]] = {}

    if weighted and imported_from_this_wld:
        bone_by_name = _bone_map_for_object(obj, template_model, bone_names, bone_fallbacks)
        if not bone_by_name:
            raise WldError(f"{obj.name}: its WLD model is skinned but no matching armature was found")
        for source_vertex in mesh.vertices:
            weights = tuple(_vertex_bone_weights(obj, source_vertex, bone_by_name, diagnostics))
            if not weights:
                raise WldError(
                    f"{obj.name}: vertex {source_vertex.index} has no weights using the bones from "
                    f"{template.path.name}"
                )
            direct_weights[source_vertex.index] = weights
    elif weighted:
        transfer = WldSurfaceWeightTransfer(template_model)

    game_positions: dict[int, tuple[float, float, float]] = {}
    for source_vertex in mesh.vertices:
        game_positions[source_vertex.index] = _game_position_from_blender(object_matrix @ source_vertex.co)

    triangle_inputs: list[_TriangleInput] = []
    for triangle in mesh.loop_triangles:
        polygon = mesh.polygons[triangle.polygon_index]
        source_indices = tuple(int(mesh.loops[loop_index].vertex_index) for loop_index in triangle.loops)

        if transfer is not None:
            centroid = tuple(
                sum(game_positions[index][axis] for index in source_indices) / 3.0
                for axis in range(3)
            )
            preferred_group = transfer.nearest_group(centroid)
            bones: set[int] = set()
            for source_index in source_indices:
                key = (source_index, preferred_group)
                weights = transferred_weights.get(key)
                if weights is None:
                    weights = tuple(
                        _weight_bytes(
                            transfer.weights(preferred_group, game_positions[source_index]),
                            diagnostics,
                            (str(obj.name), int(source_index), int(preferred_group)),
                        )
                    )
                    if not weights:
                        raise WldError(
                            f"{obj.name}: original WLD surface produced no weights for vertex {source_index}"
                        )
                    transferred_weights[key] = weights
                bones.update(bone for bone, _ in weights)
            weight_group = preferred_group
        else:
            preferred_group = slot_settings[int(polygon.material_index)].preferred_group
            bones = set()
            for source_index in source_indices:
                bones.update(bone for bone, _ in direct_weights.get(source_index, ()))
            weight_group = -1

        if len(bones) > 32:
            raise WldError(f"{obj.name}: a triangle needs more than 32 bones")
        material_slot = int(polygon.material_index)
        triangle_inputs.append(
            _TriangleInput(
                material_slot,
                tuple(int(i) for i in triangle.loops),
                frozenset(bones),
                preferred_group,
                weight_group,
            )
        )

    swap_eye_bones = _should_swap_eye_bones(
        template_model, game_positions, direct_weights, transferred_weights
    )
    if swap_eye_bones:
        diagnostics.eye_swapped_models.add(str(obj.name))

    original_palettes = [list(group.bone_palette) for group in template_model.groups]
    builds = _assign_groups(triangle_inputs, original_palettes)
    normal_matrix = object_matrix.to_3x3().inverted_safe().transposed()

    exported_vertices: list[Vertex] = []
    vertex_map: dict[tuple, int] = {}
    exported_groups: list[ExportMeshGroup] = []

    for output_group_index, build in enumerate(builds):
        seed_set = set(build.seed_palette)
        if build.used_bones.issubset(seed_set):
            # Preserve the exact imported palette and its slot ordering. The
            # game uploads matrices by palette slot; needless compaction made
            # untouched models more fragile for no practical benefit.
            palette = list(build.seed_palette)
        else:
            palette = [bone for bone in build.seed_palette if bone in build.used_bones]
            palette.extend(bone for bone in sorted(build.used_bones) if bone not in palette)
        if len(palette) > 32:
            raise WldError(f"{obj.name}: an exported mesh group exceeds the 32-bone palette limit")
        palette_slot = {bone: index for index, bone in enumerate(palette)}
        triangles_by_slot: dict[int, list[tuple[int, int, int]]] = {
            slot: [] for slot in sorted(build.material_slots)
        }

        for triangle in build.triangles:
            target: list[int] = []
            for loop_index in triangle.loops:
                loop = mesh.loops[loop_index]
                source_index = int(loop.vertex_index)
                source_vertex = mesh.vertices[source_index]
                position = _game_position_from_blender(object_matrix @ source_vertex.co)
                normal = _game_normal_from_blender(
                    normal_matrix @ _loop_normal(mesh, loop_index, source_index)
                )
                uv = _uv_for_loop(mesh, loop_index)
                if triangle.weight_group >= 0:
                    weights = transferred_weights[(source_index, triangle.weight_group)]
                else:
                    weights = direct_weights[source_index]
                if swap_eye_bones:
                    weights = _swap_eye_weights(weights)
                key = _quantized_key(output_group_index, source_index, position, normal, uv, weights)
                target_index = vertex_map.get(key)
                if target_index is None:
                    blend_indices = [0, 0, 0, 0]
                    blend_weights = [0, 0, 0, 0]
                    for influence, (bone, byte_weight) in enumerate(weights[:2]):
                        if bone not in palette_slot:
                            raise WldError(f"{obj.name}: internal bone-palette assignment failed")
                        blend_indices[influence] = palette_slot[bone] * 3
                        blend_weights[influence] = byte_weight
                    target_index = len(exported_vertices)
                    exported_vertices.append(
                        Vertex(
                            position=position,
                            blend_indices=tuple(blend_indices),
                            blend_weights=tuple(blend_weights),
                            normal=normal,
                            uv=uv,
                        )
                    )
                    vertex_map[key] = target_index
                target.append(target_index)
            if len(set(target)) == 3:
                triangles_by_slot[triangle.material_slot].append(tuple(target))

        surfaces: list[MaterialSurface] = []
        for slot_index in sorted(triangles_by_slot):
            triangles = triangles_by_slot[slot_index]
            if not triangles:
                continue
            settings = slot_settings[slot_index]
            surfaces.append(
                MaterialSurface(
                    flags=settings.flags,
                    render_class=settings.render_class,
                    parameters=settings.parameters,
                    texture_indices=settings.texture_indices,
                    strip_indices=triangles_to_degenerate_strip(triangles),
                    bucket=settings.bucket,
                    order=settings.order,
                )
            )
        if surfaces:
            exported_groups.append(
                ExportMeshGroup(
                    palette,
                    surfaces,
                    template_group_index=build.template_group_index,
                )
            )

    if not exported_groups:
        raise WldError(f"{obj.name}: no usable faces were produced")
    if len(exported_vertices) > 0xFFFF:
        raise WldError(f"{obj.name}: export produced more than 65,535 split vertices")
    return ExportModel(
        name=serialized_name,
        vertices=exported_vertices,
        groups=exported_groups,
    )


def _preserved_template_model(model: Model, template: WldFile, registry: TextureRegistry) -> ExportModel:
    """Keep an unselected model in its original slot and serialized form.

    Only texture indices are remapped because the output texture table is
    compacted to resources used by the complete final WLD.
    """
    texture_map: dict[int, int] = {}

    def remap_texture(index: int) -> int:
        if index == NO_TEXTURE:
            return NO_TEXTURE
        if index < 0 or index >= len(template.textures):
            raise WldError(f"{model.name}: original material references invalid texture {index}")
        if index not in texture_map:
            texture_map[index] = registry.register_template_texture(template.textures[index])
        return texture_map[index]

    groups: list[ExportMeshGroup] = []
    for group in model.groups:
        surfaces: list[MaterialSurface] = []
        for surface_index in group.surface_indices:
            surface = model.surfaces[surface_index]
            start = int(surface.start_index)
            end = start + int(surface.index_count)
            if start < 0 or end > len(model.indices):
                raise WldError(f"{model.name}: original material index range is invalid")
            surfaces.append(
                MaterialSurface(
                    flags=surface.flags,
                    render_class=surface.render_class,
                    parameters=surface.parameters,
                    texture_indices=tuple(remap_texture(index) for index in surface.texture_indices),
                    strip_indices=list(model.indices[start:end]),
                    bucket=int(surface.bucket),
                    order=int(surface.index),
                )
            )
        groups.append(
            ExportMeshGroup(
                list(group.bone_palette),
                surfaces,
                template_group_index=int(group.index),
            )
        )

    return ExportModel(
        name=model.name,
        vertices=list(model.vertices),
        groups=groups,
        preserve_template_block=True,
    )


def _validate_written_constraints(output_filepath: str, replaced_slots: set[int]) -> None:
    written = WldFile(Path(output_filepath))
    for model in written.models:
        if int(model.index) not in replaced_slots or model.bone_reference_count <= 0:
            continue
        for vertex_index, vertex in enumerate(model.vertices):
            if vertex.blend_weights[2] or vertex.blend_weights[3]:
                raise WldError(
                    f"{model.name}: exported vertex {vertex_index} still has a third/fourth weight"
                )
            if int(vertex.blend_weights[0]) + int(vertex.blend_weights[1]) != 255:
                raise WldError(
                    f"{model.name}: exported vertex {vertex_index} weights do not total 255"
                )
        for group in model.groups:
            referenced: set[int] = set()
            for surface_index in group.surface_indices:
                surface = model.surfaces[surface_index]
                start = int(surface.start_index)
                end = start + int(surface.index_count)
                referenced.update(model.indices[start:end])
            for vertex_index in referenced:
                vertex = model.vertices[vertex_index]
                for blend_index, blend_weight in zip(vertex.blend_indices, vertex.blend_weights):
                    if not blend_weight:
                        continue
                    if blend_index % 3 or blend_index // 3 >= len(group.bone_palette):
                        raise WldError(
                            f"{model.name}: vertex {vertex_index} has an invalid palette-slot blend index"
                        )
    for texture in written.textures:
        if texture.fourcc in {"DXT2", "DXT3", "DXT4", "DXT5"}:
            if len(texture.dds) < 84 or not (int.from_bytes(texture.dds[80:84], "little") & 0x1):
                raise WldError(f"{texture.name}: exported alpha DDS is missing DDPF_ALPHAPIXELS")


def export_named_model_wld(context, output_filepath: str, object_names=None, individual_model: bool = False):
    if object_names:
        scope_objects = [
            obj for name in object_names
            if (obj := bpy.data.objects.get(name)) is not None and obj.type == "MESH"
        ]
    else:
        scope_objects = export_scope_objects(context)

    stored, template, objects = choose_template_for_scene(context, scope_objects)

    selected_by_slot: dict[int, object] = {}
    for obj in objects:
        slot = _object_template_slot(obj, template)
        if slot in selected_by_slot:
            raise WldError(f"More than one selected mesh targets physical WLD slot {slot}")
        selected_by_slot[slot] = obj

    if not selected_by_slot:
        raise WldError("No character mesh was selected for export")

    diagnostics = ExportDiagnostics()
    registry = TextureRegistry(diagnostics)

    if individual_model:
        if len(selected_by_slot) != 1:
            raise WldError("Individual Model export requires exactly one character mesh")
        physical_slot, selected = next(iter(selected_by_slot.items()))
        # IMPORTANT: do not preserve the other physical slots here.  The
        # standalone FemSkin/WLD output is built from exactly this one model.
        model = _build_model(
            selected,
            template,
            registry,
            stored.bone_names,
            stored.bone_fallbacks,
            stored.template_id,
            diagnostics,
        )
        # A standalone WLD contains one physical model, so that model is slot 0
        # in the newly written file even when it came from a different slot in
        # the source FemSkin template. The writer validates standalone model
        # ordering against slot 0; keeping the selected geometry in a sole
        # model entry is what makes this a true individual-model export.
        try:
            model = replace(model, name=template.models[0].name)
        except Exception:
            model.name = template.models[0].name
        models = [model]
        replaced_slots = {0}
    else:
        models: list[ExportModel] = []
        for physical_slot, template_model in enumerate(template.models):
            selected = selected_by_slot.get(physical_slot)
            if selected is not None:
                models.append(
                    _build_model(
                        selected,
                        template,
                        registry,
                        stored.bone_names,
                        stored.bone_fallbacks,
                        stored.template_id,
                        diagnostics,
                    )
                )
            else:
                models.append(_preserved_template_model(template_model, template, registry))
        replaced_slots = set(selected_by_slot)

    result = build_model_wld(
        stored.data,
        stored.source_name,
        output_filepath,
        registry.textures,
        models,
    )
    _validate_written_constraints(output_filepath, replaced_slots if not individual_model else {0})
    result["source_name"] = stored.source_name
    result["warnings"] = diagnostics.messages()
    result["exported_model_slots"] = [int(physical_slot)] if individual_model else sorted(int(slot) for slot in selected_by_slot)
    result["individual_model_export"] = bool(individual_model)
    return result
