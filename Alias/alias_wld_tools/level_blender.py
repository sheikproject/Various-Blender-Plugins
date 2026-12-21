from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import contextmanager
from array import array
from pathlib import Path
import hashlib
import json
import math
import re
import struct
import tempfile
import time

import bpy
from mathutils import Matrix, Vector

from .dds_codec import DdsEncodeError, encode_dds, has_transparency
from .level_format import (
    NO_TEXTURE,
    CellDocument,
    LevelCatPair,
    LevelFormatError,
    LevelMesh,
    LevelSurface,
    RebuiltLevelSurface,
    normalize_dds,
    read_dds_info,
    MasterSceneDocument,
    file_sha256,
    topology_signature,
    resolve_alias_level_paths,
)

GAME_SCALE = 0.01


def _u32_to_blender_int(value: int) -> int:
    """Map an unsigned 32-bit WLD value to Blender's signed IDProperty int."""
    value = int(value) & 0xFFFFFFFF
    return value if value <= 0x7FFFFFFF else value - 0x100000000


def _blender_int_to_u32(value: int) -> int:
    """Restore an unsigned 32-bit WLD value from a Blender IDProperty int."""
    return int(value) & 0xFFFFFFFF


def _safe_name(value: str) -> str:
    cleaned = "".join(character if character.isalnum() or character in "._-" else "_" for character in value)
    return cleaned[:120] or "unnamed"


def coordinate_matrix() -> Matrix:
    # Alias uses a left-handed level coordinate system.  Blender is right-handed,
    # so the X axis must be mirrored in addition to the Y/Z axis rotation.
    return Matrix(((-1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)))


def game_position_to_blender(value, scale: float = GAME_SCALE) -> tuple[float, float, float]:
    x, y, z = value
    return -x * scale, -z * scale, y * scale


def blender_position_to_game(value, scale: float = GAME_SCALE) -> tuple[float, float, float]:
    x, y, z = value
    return -x / scale, z / scale, -y / scale


def _mirror_triangle_winding(triangle) -> tuple[int, int, int]:
    a, b, c = (int(value) for value in triangle)
    return a, c, b


def game_transform_to_blender(basis_row_major, translation, scale: float = GAME_SCALE) -> Matrix:
    source_row = Matrix((basis_row_major[0:3], basis_row_major[3:6], basis_row_major[6:9]))
    source_column = source_row.transposed()
    conversion = coordinate_matrix()
    basis = conversion @ source_column @ conversion.transposed()
    result = basis.to_4x4()
    result.translation = Vector(game_position_to_blender(translation, scale))
    return result


def blender_transform_to_game(matrix: Matrix, scale: float = GAME_SCALE) -> tuple[tuple[float, ...], tuple[float, float, float]]:
    conversion = coordinate_matrix()
    source_column = conversion.transposed() @ matrix.to_3x3() @ conversion
    source_row = source_column.transposed()
    basis = tuple(float(source_row[row][column]) for row in range(3) for column in range(3))
    translation = blender_position_to_game(matrix.translation, scale)
    return basis, translation


def _set_socket(node, name: str, value) -> None:
    socket = node.inputs.get(name)
    if socket is not None:
        socket.default_value = value


def _enable_alpha(material) -> None:
    if hasattr(material, "surface_render_method"):
        for value in ("DITHERED", "BLENDED"):
            try:
                material.surface_render_method = value
                break
            except Exception:
                continue
    elif hasattr(material, "blend_method"):
        material.blend_method = "BLEND"


def _image_from_dds(entry_name: str, texture, temp_root: Path, pack_textures: bool):
    digest = hashlib.sha256(texture.dds).hexdigest()
    filename = f"{_safe_name(Path(entry_name).stem)}_{texture.index:03d}_{_safe_name(Path(texture.name).stem)}_{digest[:8]}.dds"
    path = temp_root / filename
    if not path.exists() or path.read_bytes() != texture.dds:
        path.write_bytes(texture.dds)
    image_name = f"{entry_name} :: {texture.name}"
    existing = bpy.data.images.get(image_name)
    if existing is not None:
        image = existing
    else:
        try:
            image = bpy.data.images.load(str(path), check_existing=False)
            image.name = image_name
        except Exception:
            image = bpy.data.images.new(image_name, width=1, height=1, alpha=True)
            image.filepath_raw = str(path)
    image["alias_level_texture"] = True
    image["alias_level_entry"] = entry_name
    image["alias_level_texture_index"] = int(texture.index)
    image["alias_level_source_sha256"] = digest
    image["alias_level_source_path"] = str(path)
    image["alias_level_format"] = texture.format_label
    if pack_textures:
        try:
            image.pack()
        except Exception:
            pass
    return image


def load_level_images(pair: LevelCatPair, pack_textures: bool) -> dict[tuple[str, int], object]:
    temp_root = Path(tempfile.gettempdir()) / "alias_level_blender_textures"
    temp_root.mkdir(parents=True, exist_ok=True)
    result: dict[tuple[str, int], object] = {}
    for entry_name, document in [*pair.cells.items(), *pair.all_resources.items()]:
        for texture in document.textures:
            if getattr(texture, "kind", "DDS") != "DDS":
                continue
            result[(entry_name, texture.index)] = _image_from_dds(entry_name, texture, temp_root, pack_textures)
    return result


def _material_name(cell: CellDocument, mesh: LevelMesh, surface: LevelSurface) -> str:
    base_index = surface.texture_indices[0]
    if 0 <= base_index < len(cell.textures):
        stem = Path(cell.textures[base_index].name).stem
    else:
        stem = f"Surface_{surface.index:02d}"
    return f"{mesh.name} :: {stem}"


def create_level_material(
    cell: CellDocument,
    mesh: LevelMesh,
    surface: LevelSurface,
    images: dict[tuple[str, int], object],
):
    material = bpy.data.materials.new(_material_name(cell, mesh, surface))
    material.use_nodes = True
    material["alias_level_material"] = True
    material["alias_level_entry"] = cell.name
    material["alias_level_mesh_index"] = int(mesh.index)
    material["alias_level_surface_index"] = int(surface.index)
    material["alias_level_flags"] = _u32_to_blender_int(surface.flags)
    material["alias_level_render_class"] = _u32_to_blender_int(surface.render_class)
    material["alias_level_texture_indices"] = [_u32_to_blender_int(value) for value in surface.texture_indices]
    material.alias_rgb_specular = tuple(float(value) for value in surface.parameters[:3])
    material.alias_material_parameter_4 = float(surface.parameters[3])
    material.alias_material_parameter_5 = float(surface.parameters[4])

    nodes = material.node_tree.nodes
    links = material.node_tree.links
    nodes.clear()
    output = nodes.new("ShaderNodeOutputMaterial")
    output.location = (700, 0)
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (400, 0)
    links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])
    _set_socket(bsdf, "Roughness", 0.55)

    specular = tuple(max(0.0, float(value)) for value in surface.rgb_specular)
    try:
        material.specular_color = specular
    except Exception:
        pass
    if hasattr(material, "specular_intensity"):
        material.specular_intensity = max(0.0, min(1.0, sum(specular) / 3.0))

    texture_nodes = []
    for slot, texture_index in enumerate(surface.texture_indices):
        if texture_index == NO_TEXTURE or not (0 <= texture_index < len(cell.textures)):
            continue
        image = images.get((cell.name, texture_index))
        node = nodes.new("ShaderNodeTexImage")
        node.name = f"Alias Texture Slot {slot}"
        node.label = f"Slot {slot}: {cell.textures[texture_index].name}"
        node.location = (-520, 160 - slot * 210)
        node.image = image
        node["alias_level_entry"] = cell.name
        node["alias_level_texture_index"] = int(texture_index)
        node["alias_level_texture_slot"] = int(slot)
        texture_nodes.append((slot, node))

    base_node = next((node for slot, node in texture_nodes if slot == 0), None)
    reflection_node = next((node for slot, node in texture_nodes if slot == 3), None)
    if base_node is not None and reflection_node is not None:
        mix = nodes.new("ShaderNodeMixRGB")
        mix.blend_type = "ADD"
        mix.use_clamp = True
        mix.location = (130, 80)
        mix.inputs[0].default_value = max(0.0, min(1.0, sum(specular) / 3.0))
        links.new(base_node.outputs["Color"], mix.inputs[1])
        links.new(reflection_node.outputs["Color"], mix.inputs[2])
        links.new(mix.outputs["Color"], bsdf.inputs["Base Color"])
        _set_socket(bsdf, "Roughness", 0.32)
        _set_socket(bsdf, "Metallic", 0.08)
    elif base_node is not None:
        links.new(base_node.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        _set_socket(bsdf, "Base Color", (0.7, 0.7, 0.7, 1.0))

    if base_node is not None:
        texture = cell.textures[surface.texture_indices[0]]
        if texture.format_label == "DXT3" or surface.render_class == 2:
            links.new(base_node.outputs["Alpha"], bsdf.inputs["Alpha"])
            _enable_alpha(material)
    material.diffuse_color = (0.7, 0.7, 0.7, 1.0)
    material.use_backface_culling = False
    return material


def _create_level_mesh_data(cell: CellDocument, mesh: LevelMesh, materials) -> object:
    position_element = mesh.element(usage=0, usage_index=0)
    if position_element is None:
        raise LevelFormatError(f"{mesh.name}: position declaration is missing")
    coordinates = [
        game_position_to_blender(cell.read_float_tuple(mesh, index, position_element))
        for index in range(mesh.vertex_count)
    ]
    source_faces, face_materials = mesh.triangles_with_materials()
    # Mirroring X changes handedness, so swap the last two indices to keep
    # front faces and normals pointing the same way in Blender.
    faces = [_mirror_triangle_winding(face) for face in source_faces]

    data = bpy.data.meshes.new(mesh.name)
    data.vertices.add(mesh.vertex_count)
    data.vertices.foreach_set("co", [component for coordinate in coordinates for component in coordinate])
    data.loops.add(len(faces) * 3)
    flat_vertices = [vertex for face in faces for vertex in face]
    data.loops.foreach_set("vertex_index", flat_vertices)
    data.polygons.add(len(faces))
    data.polygons.foreach_set("loop_start", list(range(0, len(flat_vertices), 3)))
    data.polygons.foreach_set("loop_total", [3] * len(faces))
    data.polygons.foreach_set("material_index", face_materials)
    data.polygons.foreach_set("use_smooth", [False] * len(faces))

    for material in materials:
        data.materials.append(material)

    texcoord_elements = sorted(
        (entry for entry in mesh.vertex_elements if entry.usage == 5 and entry.data_type == 1),
        key=lambda entry: entry.usage_index,
    )
    for element in texcoord_elements:
        layer = data.uv_layers.new(name=f"UV{element.usage_index}")
        source_uvs = [cell.read_float_tuple(mesh, index, element) for index in range(mesh.vertex_count)]
        flat_uvs: list[float] = []
        for vertex_index in flat_vertices:
            u, v = source_uvs[vertex_index]
            flat_uvs.extend((u, 1.0 - v))
        layer.data.foreach_set("uv", flat_uvs)

    color_element = next(
        (entry for entry in mesh.vertex_elements if entry.usage == 10 and entry.data_type == 4),
        None,
    )
    if color_element is not None and hasattr(data, "color_attributes"):
        attribute = data.color_attributes.new(name="AliasColor", type="FLOAT_COLOR", domain="POINT")
        colors = [cell.read_color(mesh, index, color_element) for index in range(mesh.vertex_count)]
        try:
            attribute.data.foreach_set("color", [component for color in colors for component in color])
        except Exception:
            for index, color in enumerate(colors):
                attribute.data[index].color = color

    data.update(calc_edges=False)
    return data


def _new_collection(parent, name: str):
    collection = bpy.data.collections.new(name)
    parent.children.link(collection)
    return collection


def _collision_cube_mesh():
    existing = bpy.data.meshes.get("Alias Collision Unit Box")
    if existing is not None:
        return existing
    vertices = [
        (-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
        (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1),
    ]
    faces = [
        (0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1),
        (1, 5, 6, 2), (2, 6, 7, 3), (4, 0, 3, 7),
    ]
    mesh = bpy.data.meshes.new("Alias Collision Unit Box")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    return mesh


def _flatten_matrix(matrix: Matrix) -> list[float]:
    return [float(matrix[row][column]) for row in range(4) for column in range(4)]


def _matrix_from_flat(values) -> Matrix | None:
    try:
        numbers = [float(value) for value in values]
    except (TypeError, ValueError):
        return None
    if len(numbers) != 16 or not all(math.isfinite(value) for value in numbers):
        return None
    return Matrix(tuple(tuple(numbers[row * 4 + column] for column in range(4)) for row in range(4)))


def _matrices_close(first: Matrix, second: Matrix, *, absolute_tolerance: float = 2.0e-6) -> bool:
    for row in range(4):
        for column in range(4):
            a = float(first[row][column])
            b = float(second[row][column])
            if not math.isclose(a, b, rel_tol=2.0e-6, abs_tol=absolute_tolerance):
                return False
    return True


def _expected_collision_matrix(collision) -> Matrix:
    ex, ey, ez = collision.extents
    result = Matrix.Diagonal((ex * GAME_SCALE, ez * GAME_SCALE, ey * GAME_SCALE, 1.0))
    result.translation = Vector(game_position_to_blender(collision.center))
    return result


def _collision_local_bounds_are_unit_box(obj, *, tolerance: float = 2.0e-6) -> bool:
    if obj.type != "MESH" or obj.data is None or len(obj.data.vertices) == 0:
        return False
    coordinates = [vertex.co for vertex in obj.data.vertices]
    minimum = tuple(min(float(vertex[axis]) for vertex in coordinates) for axis in range(3))
    maximum = tuple(max(float(vertex[axis]) for vertex in coordinates) for axis in range(3))
    return all(
        math.isclose(minimum[axis], -1.0, rel_tol=0.0, abs_tol=tolerance)
        and math.isclose(maximum[axis], 1.0, rel_tol=0.0, abs_tol=tolerance)
        for axis in range(3)
    )


def _collision_values_match_source(obj, source_collision) -> bool:
    try:
        minimum, maximum = _world_bounds(obj)
    except LevelFormatError:
        return False
    center_blender = (minimum + maximum) * 0.5
    extents_blender = (maximum - minimum) * 0.5
    center_game = blender_position_to_game(center_blender)
    extents_game = (
        abs(extents_blender.x / GAME_SCALE),
        abs(extents_blender.z / GAME_SCALE),
        abs(extents_blender.y / GAME_SCALE),
    )
    return all(
        math.isclose(float(current), float(original), rel_tol=5.0e-7, abs_tol=5.0e-4)
        for current, original in zip(center_game + extents_game, source_collision.center + source_collision.extents)
    )


def _collision_is_untouched(obj, source_collision) -> bool:
    # v0.4.3 always rebuilt every collision from Blender, even when the object
    # was still the imported unit box. A valid original record can lose a very
    # small axis while passing through Blender's 0.01 scene scale, so an
    # unchanged base collision could round that axis to zero and then fail the
    # exporter's own positivity check. Preserve the original binary record when
    # the imported transform is intact or when the current world-space AABB
    # still resolves to the source center/extents within Blender float accuracy.
    if _collision_local_bounds_are_unit_box(obj):
        stored = _matrix_from_flat(obj.get("alias_collision_original_matrix", ()))
        reference = stored if stored is not None else _expected_collision_matrix(source_collision)
        if _matrices_close(obj.matrix_world, reference):
            return True
    return _collision_values_match_source(obj, source_collision)


def _create_static_collision_object(cell, primitive, collision_collection):
    mesh_name = f"Alias Static Collision {primitive.kind} {primitive.index:03d}"
    mesh_data = bpy.data.meshes.new(mesh_name)
    vertices = [game_position_to_blender(vertex) for vertex in primitive.vertices]
    if primitive.kind == "TRI":
        faces = [_mirror_triangle_winding((0, 1, 2))]
    else:
        # Mirroring X changes winding.  Reverse a four-vertex polygon while
        # retaining its first vertex for stable visual orientation.
        faces = [(0, 3, 2, 1)]
    mesh_data.from_pydata(vertices, [], faces)
    mesh_data.update()
    cell_stem = Path(str(getattr(cell, "source_name", cell.name))).stem
    obj = bpy.data.objects.new(
        f"StaticCol_{cell_stem}_{primitive.kind}_{primitive.index:03d}",
        mesh_data,
    )
    obj.display_type = "WIRE"
    obj.show_in_front = True
    obj.hide_render = True
    obj["alias_static_collision"] = True
    obj["alias_level_entry"] = str(cell.name)
    obj["alias_static_collision_index"] = int(primitive.index)
    obj["alias_static_collision_record_offset"] = int(primitive.record_offset)
    obj["alias_static_collision_kind"] = str(primitive.kind)
    obj["alias_static_collision_group"] = int(primitive.group_index)
    obj["alias_static_collision_material"] = _u32_to_blender_int(primitive.material_index)
    obj["alias_static_collision_original_vertices"] = [
        float(value) for vertex in primitive.vertices for value in vertex
    ]
    collision_collection.objects.link(obj)
    return obj


def _static_collision_is_untouched(obj, primitive, *, tolerance: float = 5.0e-4) -> bool:
    if obj.type != "MESH" or obj.data is None:
        return False
    expected_count = 3 if primitive.kind == "TRI" else 4
    if len(obj.data.vertices) != expected_count or len(obj.data.polygons) != 1:
        return False
    current = [
        blender_position_to_game(obj.matrix_world @ vertex.co)
        for vertex in obj.data.vertices
    ]
    return all(
        math.isclose(float(actual), float(expected), rel_tol=5.0e-7, abs_tol=tolerance)
        for actual_vertex, expected_vertex in zip(current, primitive.vertices)
        for actual, expected in zip(actual_vertex, expected_vertex)
    )


def _static_collection_for_entry(root, entry_name: str):
    cell_collection = next(
        (
            collection
            for collection in root.children
            if str(collection.get("alias_level_cell", "")) == entry_name
        ),
        None,
    )
    if cell_collection is None:
        raise LevelFormatError(f"missing Blender collection for level cell {entry_name}")
    collision_collection = next(
        (
            collection
            for collection in cell_collection.children
            if collection.get("alias_level_static_collision_collection")
            or collection.name == "Static Collision"
        ),
        None,
    )
    if collision_collection is None:
        collision_collection = _new_collection(cell_collection, "Static Collision")
    collision_collection["alias_level_static_collision_collection"] = True
    collision_collection["alias_level_cell"] = entry_name
    return collision_collection


def _object_game_bounds(obj) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    if obj.type != "MESH" or obj.data is None or len(obj.data.vertices) == 0:
        raise LevelFormatError(f"{obj.name}: collision mesh is empty")
    points = [
        blender_position_to_game(obj.matrix_world @ vertex.co)
        for vertex in obj.data.vertices
    ]
    minimum = tuple(min(point[axis] for point in points) for axis in range(3))
    maximum = tuple(max(point[axis] for point in points) for axis in range(3))
    return minimum, maximum


def _cell_static_bounds(cell: CellDocument) -> list[tuple[float, float, float, float, float, float]]:
    bounds = []
    for group in cell.static_collision_groups:
        values = cell._group_bounds(group)
        bounds.append(tuple(float(value) for value in values[:6]))
    return bounds


def _bounds_contain(
    bounds: tuple[float, float, float, float, float, float],
    minimum: tuple[float, float, float],
    maximum: tuple[float, float, float],
    *,
    tolerance: float = 1.0e-3,
) -> bool:
    return all(
        minimum[axis] >= bounds[axis] - tolerance
        and maximum[axis] <= bounds[axis + 3] + tolerance
        for axis in range(3)
    )


def _bounds_distance_squared(
    bounds: tuple[float, float, float, float, float, float],
    minimum: tuple[float, float, float],
    maximum: tuple[float, float, float],
) -> float:
    distance = 0.0
    for axis in range(3):
        if maximum[axis] < bounds[axis]:
            delta = bounds[axis] - maximum[axis]
        elif minimum[axis] > bounds[axis + 3]:
            delta = minimum[axis] - bounds[axis + 3]
        else:
            delta = 0.0
        distance += delta * delta
    return distance


def _resolve_custom_collision_entry(
    pair: LevelCatPair,
    obj,
    requested_entry: str = "AUTO",
) -> str:
    requested_entry = str(requested_entry or "AUTO")
    usable = {
        name: cell
        for name, cell in pair.cells.items()
        if cell.static_collision_section and cell.static_collision_material_count > 0
    }
    if not usable:
        raise LevelFormatError("this level has no CAT static-collision cells")
    if requested_entry != "AUTO":
        if requested_entry not in usable:
            raise LevelFormatError(
                f"{obj.name}: selected collision cell {requested_entry!r} is unavailable"
            )
        return requested_entry

    minimum, maximum = _object_game_bounds(obj)
    containing: list[tuple[float, str]] = []
    nearest: list[tuple[float, str]] = []
    for entry_name, cell in usable.items():
        cell_bounds = _cell_static_bounds(cell)
        if not cell_bounds:
            continue
        for bounds in cell_bounds:
            if _bounds_contain(bounds, minimum, maximum):
                volume = max(0.0, bounds[3] - bounds[0]) * max(0.0, bounds[4] - bounds[1]) * max(0.0, bounds[5] - bounds[2])
                containing.append((volume, entry_name))
            nearest.append((_bounds_distance_squared(bounds, minimum, maximum), entry_name))
    if containing:
        containing.sort(key=lambda item: (item[0], item[1]))
        return containing[0][1]
    if nearest:
        nearest.sort(key=lambda item: (item[0], item[1]))
        return nearest[0][1]
    return next(iter(usable))


def _relink_custom_collision(root, obj, entry_name: str) -> None:
    target = _static_collection_for_entry(root, entry_name)
    # Blender 4.2 no longer accepts an Object instance for membership tests on
    # bpy_prop_collection.  It expects an object name (or tuple of names).
    # Using get() also avoids a false duplicate link when the object is already
    # present in the target collection.
    if target.objects.get(obj.name) is None:
        target.objects.link(obj)
    for collection in list(obj.users_collection):
        if collection is target:
            continue
        if collection.get("alias_level_static_collision_collection") or collection.name == "Static Collision":
            try:
                collection.objects.unlink(obj)
            except Exception:
                pass


def _simple_box_mesh_from_object(source, minimum_thickness: float = 0.02, mesh_data=None):
    """Create a low-cost box mesh around a source object's local geometry.

    The helper uses the real vertex bounds instead of ``Object.bound_box`` so
    unapplied edits and stale dependency-graph bounds cannot silently produce a
    zero-sized collision.  The source object's world matrix is copied to the
    helper, preserving rotation, scale and placement.
    """
    mesh_data = mesh_data if mesh_data is not None else source.data
    coordinates = [vertex.co for vertex in mesh_data.vertices]
    if not coordinates:
        raise LevelFormatError(f"{source.name}: cannot create collision from an empty mesh")
    minimum = Vector((
        min(value.x for value in coordinates),
        min(value.y for value in coordinates),
        min(value.z for value in coordinates),
    ))
    maximum = Vector((
        max(value.x for value in coordinates),
        max(value.y for value in coordinates),
        max(value.z for value in coordinates),
    ))
    # A render wall or door is often a single plane. Give a flat axis a tiny
    # amount of volume automatically so the simple collision remains usable
    # instead of forcing the user to extrude a pointless invisible box.
    minimum = list(minimum)
    maximum = list(maximum)
    minimum_thickness = max(1.0e-5, float(minimum_thickness))
    for axis in range(3):
        if abs(float(maximum[axis]) - float(minimum[axis])) < minimum_thickness:
            center = (float(maximum[axis]) + float(minimum[axis])) * 0.5
            minimum[axis] = center - minimum_thickness * 0.5
            maximum[axis] = center + minimum_thickness * 0.5
    vertices = [
        (minimum[0], minimum[1], minimum[2]),
        (maximum[0], minimum[1], minimum[2]),
        (maximum[0], maximum[1], minimum[2]),
        (minimum[0], maximum[1], minimum[2]),
        (minimum[0], minimum[1], maximum[2]),
        (maximum[0], minimum[1], maximum[2]),
        (maximum[0], maximum[1], maximum[2]),
        (minimum[0], maximum[1], maximum[2]),
    ]
    # Outward-facing quads. Blender triangulates these on export, yielding only
    # 12 collision triangles regardless of the render mesh's complexity.
    faces = [
        (0, 3, 2, 1),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (3, 7, 6, 2),
        (0, 4, 7, 3),
        (1, 2, 6, 5),
    ]
    mesh_data = bpy.data.meshes.new(f"{source.data.name} Simple Collision")
    mesh_data.from_pydata(vertices, [], faces)
    mesh_data.update()
    return mesh_data


def create_custom_static_collisions(
    context,
    *,
    material_index: int = 0,
    shape: str = "BOX",
    target_entry: str = "AUTO",
    minimum_thickness: float = 0.02,
) -> dict:
    """Create editable CAT collision from selected meshes.

    Automatic cell selection uses the collision's actual world position instead
    of blindly inheriting a collection name. The exporter merges scene-authored
    triangles into the cell's existing runtime collision group and expands that
    group's grid when the helper extends beyond the retail collision bounds.
    """
    shape = str(shape).upper()
    if shape not in {"BOX", "MESH"}:
        raise LevelFormatError(f"unsupported custom collision shape: {shape}")

    root = _find_level_root(context)
    structure_text = root.get("alias_level_structure_cat_path") or root.get("alias_level_metadata_path")
    payload_text = root.get("alias_level_payload_cat_path") or root.get("alias_level_payload_path")
    if not structure_text or not payload_text:
        raise LevelFormatError("the imported level does not contain its original CAT paths")
    structure_source = Path(str(structure_text))
    payload_source = Path(str(payload_text))
    if not structure_source.exists() or not payload_source.exists():
        raise LevelFormatError("the original level CAT pair recorded by the import no longer exists")
    pair = LevelCatPair(structure_source, payload_source)

    selected = [
        obj for obj in context.selected_objects
        if obj.type == "MESH"
        and obj.data is not None
        and _mesh_has_usable_triangles(obj.data)
        and not obj.get("alias_collision")
        and not obj.get("alias_static_collision")
    ]
    if not selected:
        raise LevelFormatError("select at least one non-empty mesh")

    created: list[object] = []
    triangle_count = 0
    resolved_entries: set[str] = set()
    requested = str(target_entry or "AUTO")
    valid_entries = set(pair.cells)
    for source in selected:
        source_entry = _cell_entry_from_object(source, valid_entries) if requested == "AUTO" else None
        entry = source_entry or _resolve_custom_collision_entry(pair, source, requested)
        cell = pair.cells[entry]
        if material_index < 0 or material_index >= cell.static_collision_material_count:
            raise LevelFormatError(
                f"{source.name}: collision material {material_index} is outside "
                f"0..{max(0, cell.static_collision_material_count - 1)} for {entry}"
            )
        collision_collection = _static_collection_for_entry(root, entry)
        with _evaluated_mesh_data(context, source) as evaluated_source_mesh:
            if shape == "BOX":
                mesh_data = _simple_box_mesh_from_object(
                    source, minimum_thickness, mesh_data=evaluated_source_mesh
                )
                object_name = f"SimpleCol_{source.name}"
            else:
                mesh_data = evaluated_source_mesh.copy()
                mesh_data.name = f"{source.data.name} Exact Collision"
                object_name = f"MeshCol_{source.name}"
        obj = bpy.data.objects.new(object_name, mesh_data)
        obj.matrix_world = source.matrix_world.copy()
        obj.display_type = "WIRE"
        obj.show_in_front = True
        obj.hide_render = True
        obj["alias_static_collision"] = True
        obj["alias_static_collision_custom"] = True
        obj["alias_level_entry"] = entry
        obj["alias_static_collision_cell_mode"] = "SOURCE" if source_entry else ("AUTO" if requested == "AUTO" else "EXPLICIT")
        obj["alias_static_collision_group"] = -1
        obj["alias_static_collision_material"] = _u32_to_blender_int(material_index)
        obj["alias_static_collision_source_object"] = str(source.name)
        obj["alias_static_collision_shape"] = shape
        obj["alias_static_collision_minimum_thickness"] = float(minimum_thickness)
        collision_collection.objects.link(obj)
        obj.data.calc_loop_triangles()
        triangle_count += len(obj.data.loop_triangles)
        created.append(obj)
        resolved_entries.add(entry)

    for obj in context.selected_objects:
        obj.select_set(False)
    for obj in created:
        obj.select_set(True)
    context.view_layer.objects.active = created[0]
    root["alias_level_static_collision_version"] = 4
    return {
        "objects": len(created),
        "triangles": triangle_count,
        "shape": shape,
        "entries": sorted(resolved_entries),
        "names": [obj.name for obj in created],
    }


def configure_custom_static_collisions(
    context,
    *,
    material_index: int = 0,
    target_entry: str = "AUTO",
) -> dict:
    """Apply panel cell/material settings to selected custom collision helpers."""
    root = _find_level_root(context)
    structure_text = root.get("alias_level_structure_cat_path") or root.get("alias_level_metadata_path")
    payload_text = root.get("alias_level_payload_cat_path") or root.get("alias_level_payload_path")
    if not structure_text or not payload_text:
        raise LevelFormatError("the imported level does not contain its original CAT paths")
    pair = LevelCatPair(Path(str(structure_text)), Path(str(payload_text)))
    selected = [
        obj for obj in context.selected_objects
        if obj.get("alias_static_collision_custom")
        and obj.type == "MESH"
        and obj.data is not None
    ]
    if not selected:
        raise LevelFormatError("select at least one custom collision helper")

    requested = str(target_entry or "AUTO")
    entries: set[str] = set()
    for obj in selected:
        entry = _resolve_custom_collision_entry(pair, obj, requested)
        cell = pair.cells[entry]
        if material_index < 0 or material_index >= cell.static_collision_material_count:
            raise LevelFormatError(
                f"{obj.name}: collision material {material_index} is outside "
                f"0..{max(0, cell.static_collision_material_count - 1)} for {entry}"
            )
        obj["alias_level_entry"] = entry
        obj["alias_static_collision_cell_mode"] = "AUTO" if requested == "AUTO" else "EXPLICIT"
        obj["alias_static_collision_group"] = -1
        obj["alias_static_collision_material"] = _u32_to_blender_int(material_index)
        _relink_custom_collision(root, obj, entry)
        entries.add(entry)
    root["alias_level_static_collision_version"] = 4
    return {"objects": len(selected), "entries": sorted(entries), "material": int(material_index)}


def _create_collision_object(collision, collision_collection, cube_template):
    collision_mesh = cube_template.copy()
    collision_mesh.name = f"Alias Collision Box {collision.index:03d}"
    obj = bpy.data.objects.new(collision.name, collision_mesh)
    obj.location = game_position_to_blender(collision.center)
    ex, ey, ez = collision.extents
    obj.scale = (ex * GAME_SCALE, ez * GAME_SCALE, ey * GAME_SCALE)
    obj.display_type = "WIRE"
    obj.show_in_front = True
    obj.hide_render = True
    obj["alias_collision"] = True
    obj["alias_collision_index"] = int(collision.index)
    obj["alias_collision_record_offset"] = int(collision.record_offset)
    obj["alias_collision_shape_type"] = int(collision.shape_type)
    obj["alias_collision_source_name"] = str(collision.name)
    obj["alias_collision_original_center"] = [float(value) for value in collision.center]
    obj["alias_collision_original_extents"] = [float(value) for value in collision.extents]
    collision_collection.objects.link(obj)
    obj["alias_collision_original_matrix"] = _flatten_matrix(obj.matrix_world)
    return obj


def refresh_alias_level_collisions(context) -> dict:
    """Repair or rebuild only collision helpers from the original source WLD.

    For v0.4.6-or-older scenes, migrate helpers in place to the correct physical
    record offsets.  Existing transforms and Edit Mode changes are retained,
    deleted helpers remain deleted, and the two records omitted by the shifted
    parser are added.  Level meshes and materials are never reimported.
    """
    root = _find_level_root(context)
    scene_source_text = root.get("alias_level_scene_path") or root.get("alias_level_master_path")
    if not scene_source_text:
        raise LevelFormatError("the imported level does not contain its source WLD path")
    scene_source = Path(str(scene_source_text))
    if not scene_source.exists():
        raise LevelFormatError("the original level WLD recorded by the import no longer exists")

    expected_hash = str(root.get("alias_level_scene_sha256", ""))
    if expected_hash and file_sha256(scene_source) != expected_hash:
        raise LevelFormatError(
            "the recorded source WLD has changed since this level was imported. "
            "Restore the original game WLD before repairing collisions."
        )

    scene_document = MasterSceneDocument(scene_source)

    structure_text = root.get("alias_level_structure_cat_path") or root.get("alias_level_metadata_path")
    payload_text = root.get("alias_level_payload_cat_path") or root.get("alias_level_payload_path")
    if not structure_text or not payload_text:
        raise LevelFormatError("the imported level does not contain its original CAT paths")
    structure_source = Path(str(structure_text))
    payload_source = Path(str(payload_text))
    if not structure_source.exists() or not payload_source.exists():
        raise LevelFormatError("the original level CAT pair recorded by the import no longer exists")
    expected_structure = str(root.get("alias_level_structure_cat_sha256", ""))
    expected_payload = str(root.get("alias_level_payload_cat_sha256", ""))
    if expected_structure and file_sha256(structure_source) != expected_structure:
        raise LevelFormatError("the recorded source _s.cat has changed; restore the original before repairing collisions")
    if expected_payload and file_sha256(payload_source) != expected_payload:
        raise LevelFormatError("the recorded source _p.cat has changed; restore the original before repairing collisions")
    pair = LevelCatPair(structure_source, payload_source)

    collision_collection = next(
        (
            collection
            for collection in root.children
            if collection.get("alias_level_collision_collection") or collection.name == "Collision"
        ),
        None,
    )
    if collision_collection is None:
        collision_collection = _new_collection(root, "Collision")
    collision_collection["alias_level_collision_collection"] = True

    objects = [obj for obj in collision_collection.objects if obj.get("alias_collision")]
    legacy_objects = [obj for obj in objects if obj.get("alias_collision_record_offset") is None]
    current_objects = [obj for obj in objects if obj.get("alias_collision_record_offset") is not None]
    if legacy_objects and current_objects:
        raise LevelFormatError(
            "the Collision collection contains a mixture of legacy and repaired helpers. "
            "Remove the repaired duplicates or use a clean copy of the .blend."
        )

    cube_template = _collision_cube_mesh()
    by_offset = {collision.record_offset: collision for collision in scene_document.collisions}
    migrated = 0
    added = 0
    removed = 0
    preserved_deletions = 0

    if legacy_objects:
        # Recreate the exact sequential index list produced by the v0.4.6 bug.
        # An absent legacy index means the user deleted that visible helper, so
        # its *actual* following record must remain absent after migration.
        legacy_targets = scene_document.legacy_shifted_collision_targets()
        represented_offsets = set(legacy_targets)
        mapped_offsets: set[int] = set()

        for obj in list(legacy_objects):
            try:
                legacy_index = int(obj.get("alias_collision_index"))
            except Exception:
                legacy_index = -1
            if not (0 <= legacy_index < len(legacy_targets)):
                bpy.data.objects.remove(obj, do_unlink=True)
                removed += 1
                continue
            target_offset = legacy_targets[legacy_index]
            collision = by_offset.get(target_offset)
            if collision is None or target_offset in mapped_offsets:
                bpy.data.objects.remove(obj, do_unlink=True)
                removed += 1
                continue

            # Keep the current object, mesh data and matrix.  Only correct the
            # metadata that tells the exporter which executable record it owns.
            obj.name = collision.name
            if getattr(obj, "data", None) is not None:
                obj.data.name = f"Alias Collision Box {collision.index:03d}"
            obj.display_type = "WIRE"
            obj.show_in_front = True
            obj.hide_render = True
            obj["alias_collision"] = True
            obj["alias_collision_index"] = int(collision.index)
            obj["alias_collision_record_offset"] = int(collision.record_offset)
            obj["alias_collision_shape_type"] = int(collision.shape_type)
            obj["alias_collision_source_name"] = str(collision.name)
            obj["alias_collision_original_center"] = [float(value) for value in collision.center]
            obj["alias_collision_original_extents"] = [float(value) for value in collision.extents]
            obj["alias_collision_original_matrix"] = _flatten_matrix(
                _expected_collision_matrix(collision)
            )
            mapped_offsets.add(target_offset)
            migrated += 1

        # The shifted parser never exposed the first record in each collision
        # list.  Add only those genuinely missing source records.  Do not add a
        # represented record whose old helper is absent, because that absence
        # is the user's intended collision deletion.
        for collision in scene_document.collisions:
            if not collision.enabled or collision.record_offset in mapped_offsets:
                continue
            if collision.record_offset in represented_offsets:
                preserved_deletions += 1
                continue
            _create_collision_object(collision, collision_collection, cube_template)
            added += 1
    else:
        # A scene already using correct record offsets receives a literal source
        # refresh.  This path also handles a level imported without collisions.
        for obj in list(current_objects):
            bpy.data.objects.remove(obj, do_unlink=True)
            removed += 1
        for collision in scene_document.collisions:
            if not collision.enabled:
                continue
            _create_collision_object(collision, collision_collection, cube_template)
            added += 1

    # v0.4.6 never imported the cell collision section at DLWC root +0x40.
    # Rebuild only those wire helpers from the original CAT pair.  This exposes
    # the wall, floor and door TRI/QUAD primitives without touching render meshes.
    static_removed = 0
    custom_static_preserved = 0
    for obj in list(getattr(root, "all_objects", context.scene.objects)):
        if not obj.get("alias_static_collision"):
            continue
        if obj.get("alias_static_collision_custom"):
            custom_static_preserved += 1
            continue
        bpy.data.objects.remove(obj, do_unlink=True)
        static_removed += 1

    static_added = 0
    for entry_name, cell in pair.cells.items():
        cell_collection = next(
            (
                collection
                for collection in root.children
                if str(collection.get("alias_level_cell", "")) == entry_name
            ),
            None,
        )
        if cell_collection is None:
            raise LevelFormatError(f"missing Blender collection for level cell {entry_name}")
        static_collection = next(
            (
                collection
                for collection in cell_collection.children
                if collection.get("alias_level_static_collision_collection")
                or collection.name == "Static Collision"
            ),
            None,
        )
        if static_collection is None:
            static_collection = _new_collection(cell_collection, "Static Collision")
        static_collection["alias_level_static_collision_collection"] = True
        static_collection["alias_level_cell"] = entry_name
        for primitive in cell.static_collision_primitives:
            if not primitive.active:
                continue
            _create_static_collision_object(cell, primitive, static_collection)
            static_added += 1

    root["alias_level_collision_layout_version"] = 2
    root["alias_level_static_collision_version"] = 2
    return {
        "removed": removed,
        "migrated": migrated,
        "added": added,
        "preserved_deletions": preserved_deletions,
        "collisions": migrated + added,
        "static_removed": static_removed,
        "static_collisions": static_added,
        "custom_static_preserved": custom_static_preserved,
        "source": scene_source,
    }


def import_alias_level(
    context,
    scene_wld_path: str | Path,
    *,
    pack_textures: bool = False,
    import_collisions: bool = True,
) -> dict:
    started = time.perf_counter()
    paths = resolve_alias_level_paths(scene_wld_path)
    missing = [path for path in (paths.scene_wld, paths.structure_cat, paths.payload_cat) if not path.exists()]
    if missing:
        raise LevelFormatError("missing level file(s): " + ", ".join(str(path) for path in missing))

    pair = LevelCatPair(paths.structure_cat, paths.payload_cat)
    images = load_level_images(pair, pack_textures)

    scene_root = context.scene.collection
    root = _new_collection(scene_root, f"Alias Level - {paths.scene_wld.stem}")
    root["alias_level_root"] = True
    root["alias_level_scene_path"] = str(paths.scene_wld.resolve())
    root["alias_level_virtual_cat_path"] = str(paths.virtual_cat.resolve())
    root["alias_level_structure_cat_path"] = str(paths.structure_cat.resolve())
    root["alias_level_payload_cat_path"] = str(paths.payload_cat.resolve())
    root["alias_level_dynamic_path"] = str(paths.dynamic_wld.resolve()) if paths.dynamic_wld.exists() else ""
    # Compatibility keys for scenes imported by the previous level add-on.
    root["alias_level_metadata_path"] = str(paths.structure_cat.resolve())
    root["alias_level_payload_path"] = str(paths.payload_cat.resolve())
    root["alias_level_scene_sha256"] = file_sha256(paths.scene_wld)
    root["alias_level_structure_cat_sha256"] = file_sha256(paths.structure_cat)
    root["alias_level_payload_cat_sha256"] = file_sha256(paths.payload_cat)
    root["alias_level_scale"] = GAME_SCALE
    root["alias_level_coordinate_version"] = 2
    root["alias_level_collision_layout_version"] = 2 if import_collisions else 0
    root["alias_level_static_collision_version"] = 2 if import_collisions else 0
    context.scene["alias_level_active_root"] = root.name

    imported_meshes = 0
    imported_materials = 0
    static_collision_count = 0
    for entry_name, cell in pair.cells.items():
        display_name = getattr(cell, "source_name", entry_name)
        cell_collection = _new_collection(root, f"{int(getattr(cell, 'cat_index', 0)):03d} {Path(display_name).stem}")
        cell_collection["alias_level_cell"] = entry_name
        cell_collection["alias_level_source_name"] = display_name
        for source_mesh in cell.meshes:
            materials = [create_level_material(cell, source_mesh, surface, images) for surface in source_mesh.surfaces]
            mesh_data = _create_level_mesh_data(cell, source_mesh, materials)
            obj = bpy.data.objects.new(source_mesh.name, mesh_data)
            obj.matrix_world = game_transform_to_blender(
                source_mesh.transform.basis_row_major,
                source_mesh.transform.translation,
            )
            obj["alias_level_object"] = True
            obj["alias_level_original_mesh_name"] = source_mesh.name
            obj["alias_level_import_object_name"] = obj.name
            obj["alias_level_entry"] = entry_name
            obj["alias_level_mesh_index"] = int(source_mesh.index)
            obj["alias_level_vertex_count"] = int(source_mesh.vertex_count)
            obj["alias_level_index_count"] = int(source_mesh.index_count)
            obj["alias_level_vertex_stride"] = int(source_mesh.vertex_stride)
            cell_collection.objects.link(obj)
            imported_meshes += 1
            imported_materials += len(materials)

        if import_collisions and cell.static_collision_primitives:
            static_collection = _new_collection(cell_collection, "Static Collision")
            static_collection["alias_level_static_collision_collection"] = True
            static_collection["alias_level_cell"] = entry_name
            for primitive in cell.static_collision_primitives:
                if not primitive.active:
                    continue
                _create_static_collision_object(cell, primitive, static_collection)
                static_collision_count += 1

    collision_count = 0
    scene_document = MasterSceneDocument(paths.scene_wld)
    if import_collisions:
        collision_collection = _new_collection(root, "Collision")
        collision_collection["alias_level_collision_collection"] = True
        cube_template = _collision_cube_mesh()
        for collision in scene_document.collisions:
            if not collision.enabled:
                continue
            # Each collision gets independent mesh data.  v0.4.8 also stores
            # the physical DLWM record offset, so duplicate names and deleted
            # records cannot shift the export mapping.
            _create_collision_object(collision, collision_collection, cube_template)
            collision_count += 1

    return {
        "root_collection": root,
        "scene_wld": paths.scene_wld,
        "structure_cat": paths.structure_cat,
        "payload_cat": paths.payload_cat,
        "dynamic_wld": paths.dynamic_wld if paths.dynamic_wld.exists() else None,
        "cells": len(pair.cells),
        "meshes": imported_meshes,
        "materials": imported_materials,
        "textures": sum(len(document.textures) for document in pair.documents()),
        "all_textures": sum(len(document.textures) for document in pair.all_resources.values()),
        "collisions": collision_count,
        "static_collisions": static_collision_count,
        "seconds": time.perf_counter() - started,
    }


def _find_level_root(context):
    preferred = context.scene.get("alias_level_active_root")
    if preferred:
        collection = bpy.data.collections.get(str(preferred))
        if collection is not None and collection.get("alias_level_root"):
            return collection
    active = context.active_object
    if active is not None:
        for collection in active.users_collection:
            if collection.get("alias_level_root"):
                return collection
    roots = [collection for collection in bpy.data.collections if collection.get("alias_level_root")]
    if len(roots) == 1:
        return roots[0]
    raise LevelFormatError("select an object from the Alias level you want to export")


def _cell_entry_from_object(obj, valid_entries: set[str]) -> str | None:
    """Resolve a scene mesh to a CAT cell without requiring it to be a duplicate.

    Priority is explicit imported metadata, then the cell collection containing
    the object, then the Alias materials assigned to it.  This lets users create
    a mesh from scratch and merely place it in a cell collection or assign a
    material from that cell.  World location is never used as a restriction.
    """
    collection_candidates = {
        str(collection.get("alias_level_cell", ""))
        for collection in getattr(obj, "users_collection", ())
        if str(collection.get("alias_level_cell", "")) in valid_entries
    }
    if len(collection_candidates) == 1:
        # Moving an object to another imported cell collection intentionally
        # changes its target cell, even if it still carries old import metadata.
        return next(iter(collection_candidates))
    if len(collection_candidates) > 1:
        raise LevelFormatError(
            f"{obj.name}: the object is linked to more than one Alias cell collection: "
            + ", ".join(sorted(collection_candidates))
        )

    explicit = str(obj.get("alias_level_entry", ""))
    if explicit in valid_entries:
        return explicit

    material_candidates: set[str] = set()
    mesh_data = getattr(obj, "data", None) if getattr(obj, "type", None) == "MESH" else None
    if mesh_data is not None:
        for material in mesh_data.materials:
            if material is None:
                continue
            entry = str(material.get("alias_level_entry", ""))
            if entry in valid_entries:
                material_candidates.add(entry)
    if len(material_candidates) == 1:
        return next(iter(material_candidates))
    if len(material_candidates) > 1:
        raise LevelFormatError(
            f"{obj.name}: the object's materials reference more than one Alias level cell: "
            + ", ".join(sorted(material_candidates))
        )
    return None


def _scene_meshes_by_cell(context, pair: LevelCatPair) -> tuple[dict[str, list[object]], list[str]]:
    """Collect the actual Blender scene as the complete visible mesh set.

    Existing imported objects carry their original source indexes only so the
    exporter can map edited objects back to their source declarations. Missing
    objects are removed, retained objects are compacted, and new objects follow.
    """
    valid_entries = set(pair.cells)
    result: dict[str, list[object]] = {entry: [] for entry in pair.cells}
    unassigned: list[str] = []

    for obj in context.scene.objects:
        if obj.get("alias_collision") or obj.get("alias_static_collision"):
            continue
        entry = _cell_entry_from_object(obj, valid_entries)
        is_alias_candidate = bool(
            obj.get("alias_level_object")
            or obj.get("alias_level_entry")
            or any(str(collection.get("alias_level_cell", "")) in valid_entries for collection in getattr(obj, "users_collection", ()))
            or (
                getattr(obj, "type", None) == "MESH"
                and getattr(obj, "data", None) is not None
                and any(material is not None and str(material.get("alias_level_entry", "")) in valid_entries for material in obj.data.materials)
            )
        )
        if not is_alias_candidate:
            continue
        if entry is None:
            unassigned.append(str(obj.name))
            continue
        if obj.type != "MESH" or not _mesh_has_usable_triangles(obj.data):
            # A non-mesh or empty object is not serialized.  This is equivalent
            # to deleting that mesh from the exported level.
            continue
        result[entry].append(obj)

    # Keep imported scene order where possible.  New objects follow in Blender
    # object order.  This affects only physical serialization order, never
    # whether an object is exported.
    for entry, objects in result.items():
        objects.sort(
            key=lambda obj: (
                0 if obj.get("alias_level_mesh_index") is not None else 1,
                int(obj.get("alias_level_mesh_index", 0)),
                str(obj.name),
            )
        )
    return result, unassigned


def _uv_layer_for_alias_slot(mesh_data, usage_index: int):
    """Resolve Alias UV slot names without requiring imported-level naming.

    Character and ordinary Blender meshes commonly use ``UVMap`` instead of
    ``UV0``.  v0.4.13 silently wrote (0, 1) for every vertex in that case,
    reducing the whole texture to one sampled pixel.  Explicit UV0..UV3 names
    still win; slot 0 otherwise uses the active render layer, then the first
    available layer.
    """
    if mesh_data is None or not hasattr(mesh_data, "uv_layers"):
        return None
    exact = mesh_data.uv_layers.get(f"UV{int(usage_index)}")
    if exact is not None:
        return exact
    layers = mesh_data.uv_layers
    if int(usage_index) == 0:
        active_render = next((layer for layer in layers if getattr(layer, "active_render", False)), None)
        return active_render or getattr(layers, "active", None) or (layers[0] if len(layers) else None)
    return layers[int(usage_index)] if int(usage_index) < len(layers) else None


@contextmanager
def _evaluated_mesh_data(context, obj):
    """Yield the dependency-graph mesh in object-local coordinates.

    Static level geometry cannot carry Blender armatures or modifiers.  Custom
    character meshes therefore have to be baked at export.  Reading obj.data,
    as older builds did, exports the undeformed cage and produces the familiar
    exploded-looking model once the render triangles no longer match the pose.
    """
    evaluated = None
    mesh_data = None
    try:
        depsgraph = context.evaluated_depsgraph_get()
        evaluated = obj.evaluated_get(depsgraph)
        try:
            mesh_data = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)
        except TypeError:
            mesh_data = evaluated.to_mesh()
        yield mesh_data if mesh_data is not None else obj.data
    finally:
        if evaluated is not None and mesh_data is not None:
            try:
                evaluated.to_mesh_clear()
            except Exception:
                pass


def _template_requirements(mesh_data) -> tuple[set[int], bool]:
    uv_indices: set[int] = set()
    for layer_index, layer in enumerate(mesh_data.uv_layers):
        name = str(layer.name)
        if name.startswith("UV") and name[2:].isdigit():
            uv_indices.add(int(name[2:]))
        elif layer_index == 0:
            uv_indices.add(0)
    has_color = bool(
        hasattr(mesh_data, "color_attributes")
        and mesh_data.color_attributes.get("AliasColor") is not None
    )
    return uv_indices, has_color


def _template_for_scene_object(cell: CellDocument, obj, mesh_data=None) -> LevelMesh:
    """Choose only the binary vertex declaration, never original geometry.

    Imported objects retain their declaration index.  A mesh created from
    scratch is matched to the smallest compatible declaration in the target
    cell based on its UV layers and AliasColor attribute.
    """
    requested = obj.get("alias_level_mesh_index")
    imported_entry = str(obj.get("alias_level_entry", ""))
    if requested is not None and imported_entry == cell.name:
        index = int(requested)
        if 0 <= index < len(cell.meshes):
            return cell.meshes[index]

    mesh_data = mesh_data if mesh_data is not None else obj.data
    for material in mesh_data.materials:
        if material is None:
            continue
        requested = material.get("alias_level_mesh_index")
        material_entry = str(material.get("alias_level_entry", ""))
        if requested is not None and material_entry == cell.name:
            index = int(requested)
            if 0 <= index < len(cell.meshes):
                return cell.meshes[index]

    required_uvs, requires_color = _template_requirements(mesh_data)
    ranked: list[tuple[tuple[int, int, int], LevelMesh]] = []
    for mesh in cell.meshes:
        supported_uvs = {
            int(element.usage_index)
            for element in mesh.vertex_elements
            if element.usage == 5 and element.data_type == 1
        }
        supports_color = any(
            element.usage == 10 and element.data_type == 4
            for element in mesh.vertex_elements
        )
        unsupported = [
            element
            for element in mesh.vertex_elements
            if not (
                (element.usage == 0 and element.usage_index == 0 and element.data_type == 2)
                or (element.usage == 5 and element.data_type == 1)
                or (element.usage == 10 and element.data_type == 4)
            )
        ]
        if unsupported or not required_uvs.issubset(supported_uvs) or (requires_color and not supports_color):
            continue
        extra_attributes = len(supported_uvs - required_uvs) + int(supports_color and not requires_color)
        ranked.append(((extra_attributes, int(mesh.vertex_stride), int(mesh.index)), mesh))

    if not ranked:
        raise LevelFormatError(
            f"{obj.name}: no verified vertex declaration in {cell.name} supports "
            f"UV layers {sorted(required_uvs)} and AliasColor={requires_color}"
        )
    ranked.sort(key=lambda item: item[0])
    return ranked[0][1]

def _mesh_has_usable_triangles(mesh_data) -> bool:
    if mesh_data is None or len(mesh_data.vertices) == 0 or len(mesh_data.polygons) == 0:
        return False
    mesh_data.calc_loop_triangles()
    return any(len(set(int(value) for value in triangle.vertices)) == 3 for triangle in mesh_data.loop_triangles)

def _collision_map(context, root) -> dict[int, object]:
    result: dict[int, object] = {}
    legacy = []
    # Collection.all_objects includes nested cell/collision collections while
    # keeping this export isolated from any second imported level in the scene.
    objects = getattr(root, "all_objects", context.scene.objects)
    for obj in objects:
        if not obj.get("alias_collision"):
            continue
        record_offset = obj.get("alias_collision_record_offset")
        if record_offset is None:
            legacy.append(obj.name)
            continue
        key = int(record_offset)
        if key in result:
            raise LevelFormatError(
                f"duplicate collision record mapping at 0x{key:X}: "
                f"{result[key].name} and {obj.name}"
            )
        result[key] = obj
    if legacy:
        raise LevelFormatError(
            "this .blend contains v0.4.6-or-older shifted collision objects. "
            "Open the 3D View sidebar, choose Alias Level, then click "
            "Refresh Collisions from Source. Mesh edits are preserved."
        )
    return result


def _static_collision_map(context, root) -> tuple[dict[tuple[str, int], object], list[object]]:
    """Split imported CAT primitives from scene-authored collision meshes.

    Imported helpers are keyed by their stable per-cell primitive index, not by
    their absolute metadata offset.  Appending a custom texture rebuilds the
    DLWC texture section and moves every later metadata section, including the
    static-collision table.  v0.4.12 still used the old absolute offsets after
    that relocation, mistook every imported collision in the textured cell for
    a deletion, and removed all of its collision-grid references.
    """
    result: dict[tuple[str, int], object] = {}
    custom: list[object] = []
    objects = getattr(root, "all_objects", context.scene.objects)
    for obj in objects:
        if not obj.get("alias_static_collision"):
            continue
        if obj.get("alias_static_collision_custom"):
            custom.append(obj)
            continue
        entry = str(obj.get("alias_level_entry", ""))
        primitive_index = obj.get("alias_static_collision_index")
        if not entry or primitive_index is None:
            raise LevelFormatError(
                "the .blend contains incomplete imported static-collision helpers. "
                "Use Alias > Repair / Refresh from Source once, then export again."
            )
        key = (entry, int(primitive_index))
        if key in result:
            raise LevelFormatError(
                f"duplicate static-collision primitive mapping for {entry}, index {key[1]}"
            )
        result[key] = obj
    return result, custom


def _mesh_triangles(mesh_data) -> list[tuple[int, int, int]]:
    mesh_data.calc_loop_triangles()
    return [tuple(int(value) for value in triangle.vertices) for triangle in mesh_data.loop_triangles]


def _per_vertex_uv(mesh_data, layer_name: str, vertex_count: int) -> list[tuple[float, float] | None]:
    layer = mesh_data.uv_layers.get(layer_name)
    if layer is None:
        return [None] * vertex_count
    result: list[tuple[float, float] | None] = [None] * vertex_count
    for loop in mesh_data.loops:
        uv = tuple(float(value) for value in layer.data[loop.index].uv)
        previous = result[loop.vertex_index]
        if previous is None:
            result[loop.vertex_index] = uv
        elif abs(previous[0] - uv[0]) > 1.0e-5 or abs(previous[1] - uv[1]) > 1.0e-5:
            raise LevelFormatError(
                f"{mesh_data.name}/{layer_name}: one source vertex has split Blender UVs; "
                "this legacy per-vertex path cannot represent split UVs"
            )
    return result


def _point_colors(mesh_data, vertex_count: int):
    if not hasattr(mesh_data, "color_attributes"):
        return None
    attribute = mesh_data.color_attributes.get("AliasColor")
    if attribute is None or attribute.domain != "POINT" or len(attribute.data) != vertex_count:
        return None
    return [tuple(float(value) for value in item.color) for item in attribute.data]


_TEXTURE_SLOT_PATTERN = re.compile(r"(?:alias\s+)?texture\s+slot\s*([0-3])", re.IGNORECASE)


def _material_texture_nodes(material) -> dict[int, object]:
    """Find the four Alias texture slots represented by Blender image nodes.

    Imported materials already tag each image node.  For ordinary custom
    materials the node feeding Principled Base Color becomes slot 0, and a
    single unconnected image node is also accepted as slot 0.  Advanced users
    can name nodes "Alias Texture Slot 0" through "Alias Texture Slot 3".
    """
    result: dict[int, object] = {}
    if material is None or not getattr(material, "use_nodes", False) or material.node_tree is None:
        return result
    image_nodes = [
        node for node in material.node_tree.nodes
        if getattr(node, "type", "") == "TEX_IMAGE" and getattr(node, "image", None) is not None
    ]
    for node in image_nodes:
        slot = node.get("alias_level_texture_slot")
        if slot is None:
            match = _TEXTURE_SLOT_PATTERN.search(f"{getattr(node, 'name', '')} {getattr(node, 'label', '')}")
            slot = int(match.group(1)) if match else None
        if slot is not None and 0 <= int(slot) < 4 and int(slot) not in result:
            result[int(slot)] = node

    if 0 not in result:
        for link in material.node_tree.links:
            if (
                getattr(link.from_node, "type", "") == "TEX_IMAGE"
                and getattr(link.from_node, "image", None) is not None
                and getattr(link.to_node, "type", "") == "BSDF_PRINCIPLED"
                and getattr(link.to_socket, "name", "") == "Base Color"
            ):
                result[0] = link.from_node
                break
    if 0 not in result:
        # Character materials route the base image through a reflection MixRGB,
        # so it is not linked directly to Principled Base Color.  Use the node
        # name created by the character importer, but deliberately do not map
        # its Reflection Texture node: character and level reflection surface
        # records use different flag/slot conventions.
        base_named = next(
            (
                node for node in image_nodes
                if "base texture" in f"{getattr(node, 'name', '')} {getattr(node, 'label', '')}".lower()
            ),
            None,
        )
        if base_named is not None:
            result[0] = base_named
    if 0 not in result and len(image_nodes) == 1:
        result[0] = image_nodes[0]
    return result


def _linear_channel_to_srgb(value: float) -> float:
    value = max(0.0, min(1.0, float(value)))
    if value <= 0.0031308:
        return value * 12.92
    return 1.055 * (value ** (1.0 / 2.4)) - 0.055


def _blender_image_rgba8(image) -> tuple[list[tuple[int, int, int, int]], int, int]:
    if getattr(image, "source", "FILE") in {"MOVIE", "SEQUENCE", "TILED"}:
        raise LevelFormatError(f"{image.name}: movie, sequence and UDIM images are not supported as level textures")
    width, height = (int(value) for value in image.size[:2])
    if width <= 0 or height <= 0:
        raise LevelFormatError(f"{image.name}: image has no loaded pixels")
    if width > 2048 or height > 2048:
        raise LevelFormatError(f"{image.name}: custom level textures are limited to 2048 x 2048")
    if width & (width - 1) or height & (height - 1):
        raise LevelFormatError(f"{image.name}: custom level texture dimensions must be powers of two")
    raw = array("f", [0.0]) * (width * height * 4)
    try:
        image.pixels.foreach_get(raw)
    except Exception:
        raw = array("f", image.pixels[:])
    if len(raw) != width * height * 4:
        raise LevelFormatError(f"{image.name}: Blender returned an incomplete pixel buffer")

    colorspace = getattr(image, "colorspace_settings", None)
    is_data = bool(getattr(colorspace, "is_data", False)) if colorspace is not None else False
    colorspace_name = str(getattr(colorspace, "name", "")).lower() if colorspace is not None else ""
    convert_to_srgb = not is_data and "srgb" in colorspace_name

    pixels: list[tuple[int, int, int, int]] = []
    # Blender exposes image rows bottom-to-top; DDS block rows are top-to-bottom.
    for target_y in range(height):
        source_y = height - 1 - target_y
        row = source_y * width * 4
        for x in range(width):
            offset = row + x * 4
            red, green, blue, alpha = (float(raw[offset + channel]) for channel in range(4))
            if convert_to_srgb:
                red = _linear_channel_to_srgb(red)
                green = _linear_channel_to_srgb(green)
                blue = _linear_channel_to_srgb(blue)
            pixels.append((
                round(max(0.0, min(1.0, red)) * 255.0),
                round(max(0.0, min(1.0, green)) * 255.0),
                round(max(0.0, min(1.0, blue)) * 255.0),
                round(max(0.0, min(1.0, alpha)) * 255.0),
            ))
    return pixels, width, height


def _material_requests_alpha(material) -> bool:
    for attribute in ("surface_render_method", "blend_method"):
        value = str(getattr(material, attribute, "OPAQUE")).upper()
        if value not in {"", "OPAQUE"}:
            return True
    return False


def _custom_texture_dds(material, image) -> tuple[bytes, str]:
    requested = str(getattr(material, "alias_level_custom_texture_format", "AUTO") or "AUTO").upper()
    path_text = getattr(image, "filepath", "") or getattr(image, "filepath_raw", "")
    path = Path(bpy.path.abspath(path_text)) if path_text else None
    if path is not None and path.exists() and path.suffix.lower() == ".dds":
        try:
            direct = normalize_dds(path.read_bytes())
            direct_info = read_dds_info(direct)
            direct_mips = struct.unpack_from("<I", direct, 28)[0] if len(direct) >= 32 else 0
            if (
                direct_info.label in {"DXT1", "DXT3"}
                and requested in {"AUTO", direct_info.label}
                and direct_mips == 3
            ):
                return direct, direct_info.label
        except (OSError, LevelFormatError):
            pass

    pixels, width, height = _blender_image_rgba8(image)
    if requested == "AUTO":
        requested = "DXT3" if _material_requests_alpha(material) or has_transparency(pixels) else "DXT1"
    try:
        encoded = encode_dds(pixels, width, height, requested, mip_count=3)
    except DdsEncodeError as error:
        raise LevelFormatError(f"{image.name}: {error}") from error
    return encoded.dds, encoded.format_label


def _unique_texture_name(cell: CellDocument, material, image, slot: int, pending: set[str]) -> str:
    custom = str(getattr(material, "alias_level_custom_texture_name", "") or "").strip()
    if custom and slot:
        custom = f"{Path(custom).stem}_slot{slot}"
    source = custom or Path(str(getattr(image, "name", "CustomTexture"))).stem
    stem = _safe_name(source).encode("ascii", "ignore").decode("ascii") or "CustomTexture"
    stem = stem[:35]
    candidate = f"{stem}.tex"
    existing = {texture.name.lower() for texture in cell.textures} | {name.lower() for name in pending}
    suffix = 2
    while candidate.lower() in existing:
        tail = f"_{suffix}"
        candidate = f"{stem[:35-len(tail)]}{tail}.tex"
        suffix += 1
    pending.add(candidate)
    return candidate


def _material_base_indices(material, entry_name: str, cell: CellDocument) -> list[int]:
    values = [NO_TEXTURE] * 4
    if material is None:
        return values
    if str(material.get("alias_level_entry", "")) == entry_name:
        raw = material.get("alias_level_texture_indices")
        if raw is not None and len(raw) == 4:
            values = [_blender_int_to_u32(value) for value in raw]
            values = [value if value == NO_TEXTURE or 0 <= value < len(cell.textures) else NO_TEXTURE for value in values]
    return values


def _store_material_cell_indices(material, entry_name: str, values: list[int]) -> None:
    mapping = {}
    try:
        raw = material.get("alias_level_custom_texture_map")
        if raw:
            decoded = json.loads(str(raw))
            if isinstance(decoded, dict):
                mapping = decoded
    except Exception:
        mapping = {}
    mapping[entry_name] = [int(value) & 0xFFFFFFFF for value in values]
    material["alias_level_custom_texture_map"] = json.dumps(mapping, sort_keys=True, separators=(",", ":"))


def _is_native_level_material(material, cell: CellDocument) -> bool:
    """Return True only for a material imported from this exact level cell.

    Character WLD flags/render classes are not interchangeable with DLWC level
    surface flags.  In particular, character render class 2 is commonly used
    for character alpha handling, while the level renderer uses class 2 for
    glass-style blending.  Copying it made opaque custom characters glow and
    become translucent.
    """
    if material is None:
        return False
    return bool(
        material.get("alias_level_material")
        and str(material.get("alias_level_entry", "")) == str(cell.name)
    )


def _prepare_custom_level_textures(pair: LevelCatPair, scene_meshes: dict[str, list[object]]) -> int:
    """Append new Blender material images to their target cell before mesh export."""
    added_total = 0
    for entry_name, original_cell in list(pair.cells.items()):
        cell = original_cell
        existing_by_hash = {
            hashlib.sha256(normalize_dds(texture.dds)).hexdigest(): texture.index
            for texture in cell.textures
            if texture.kind == "DDS"
        }
        pending_names: set[str] = set()
        pending: list[tuple[str, bytes, str]] = []
        pending_by_hash: dict[str, int] = {}
        assignments: list[tuple[object, object, int, str, str | None]] = []
        material_values: dict[int, tuple[object, list[int]]] = {}

        for obj in scene_meshes.get(entry_name, ()):
            if obj.type != "MESH" or obj.data is None:
                continue
            for material in obj.data.materials:
                if material is None:
                    continue
                key = material.as_pointer() if hasattr(material, "as_pointer") else id(material)
                values = material_values.setdefault(key, (material, _material_base_indices(material, entry_name, cell)))[1]
                for slot, node in _material_texture_nodes(material).items():
                    image = node.image
                    tagged_entry = str(node.get("alias_level_entry", ""))
                    tagged_index = node.get("alias_level_texture_index")
                    if (
                        tagged_entry == entry_name
                        and tagged_index is not None
                        and 0 <= int(tagged_index) < len(cell.textures)
                    ):
                        values[slot] = int(tagged_index)
                        continue
                    dds, format_label = _custom_texture_dds(material, image)
                    digest = hashlib.sha256(dds).hexdigest()
                    if digest in existing_by_hash:
                        index_token = f"existing:{existing_by_hash[digest]}"
                        requested_name = None
                    else:
                        pending_index = pending_by_hash.get(digest)
                        if pending_index is None:
                            requested_name = _unique_texture_name(cell, material, image, slot, pending_names)
                            pending_index = len(pending)
                            pending_by_hash[digest] = pending_index
                            pending.append((requested_name, dds, format_label))
                        else:
                            requested_name = pending[pending_index][0]
                        index_token = f"pending:{pending_index}"
                    assignments.append((material, node, slot, index_token, format_label))

        if pending:
            old_count = len(cell.textures)
            cell = cell.append_dds_textures((name, dds) for name, dds, _format in pending)
            pair.cells[entry_name] = cell
            added_total += len(pending)
            pending_indices = {index: old_count + index for index in range(len(pending))}
        else:
            pending_indices = {}

        for material, node, slot, token, format_label in assignments:
            key = material.as_pointer() if hasattr(material, "as_pointer") else id(material)
            values = material_values[key][1]
            kind, number = token.split(":", 1)
            texture_index = int(number) if kind == "existing" else pending_indices[int(number)]
            values[slot] = texture_index
            node["alias_level_entry"] = entry_name
            node["alias_level_texture_index"] = texture_index
            node["alias_level_texture_slot"] = slot
            if _is_native_level_material(material, cell):
                if int(material.get("alias_level_render_class", 0)) == 2:
                    _enable_alpha(material)
            else:
                # New/character-derived meshes need a level-native ordinary
                # surface.  Do not preserve v0.4.14's stale glass class or copy
                # character WLD flags into the level renderer.  DXT3 textures
                # remain supported with class 0, as used by retail decals, hair,
                # chains, stains and light textures.
                material["alias_level_render_class"] = 0
                material["alias_level_flags"] = 6

        for material, values in material_values.values():
            _store_material_cell_indices(material, entry_name, values)
    return added_total


def _read_external_dds(image) -> bytes | None:
    if image is None:
        return None
    path_text = getattr(image, "filepath", "") or getattr(image, "filepath_raw", "")
    if not path_text:
        return None
    path = Path(bpy.path.abspath(path_text))
    if not path.exists() or path.suffix.lower() != ".dds":
        return None
    return path.read_bytes()


def _apply_texture_replacements(pair: LevelCatPair, context) -> int:
    documents = {**pair.cells, **pair.all_resources}
    candidates: dict[tuple[str, int], list[object]] = defaultdict(list)
    for image in bpy.data.images:
        if image.get("alias_level_texture"):
            key = (str(image.get("alias_level_entry")), int(image.get("alias_level_texture_index")))
            candidates[key].append(image)
    for obj in context.scene.objects:
        if obj.type != "MESH":
            continue
        for material in obj.data.materials:
            if material is None or not material.use_nodes:
                continue
            for node in material.node_tree.nodes:
                if node.type != "TEX_IMAGE" or node.get("alias_level_texture_index") is None:
                    continue
                key = (str(node.get("alias_level_entry")), int(node.get("alias_level_texture_index")))
                candidates[key].append(node.image)

    replaced = 0
    for key, images in candidates.items():
        entry_name, texture_index = key
        document = documents.get(entry_name)
        if document is None or not (0 <= texture_index < len(document.textures)):
            continue
        original = document.textures[texture_index].dds
        original_hash = hashlib.sha256(original).hexdigest()
        replacements: dict[str, bytes] = {}
        for image in images:
            data = _read_external_dds(image)
            if data is None:
                continue
            digest = hashlib.sha256(data).hexdigest()
            if digest != original_hash:
                replacements[digest] = data
        if len(replacements) > 1:
            raise LevelFormatError(f"conflicting replacement DDS files were assigned to {entry_name} texture {texture_index}")
        if replacements:
            document.replace_texture(texture_index, next(iter(replacements.values())))
            replaced += 1
    return replaced


def _mesh_triangles_with_materials(mesh_data) -> tuple[list[tuple[int, int, int]], list[int]]:
    mesh_data.calc_loop_triangles()
    triangles: list[tuple[int, int, int]] = []
    materials: list[int] = []
    for triangle in mesh_data.loop_triangles:
        triangles.append(_mirror_triangle_winding(triangle.vertices))
        materials.append(int(mesh_data.polygons[triangle.polygon_index].material_index))
    return triangles, materials


def _same_face_layout(
    source_triangles: list[tuple[int, int, int]],
    source_materials: list[int],
    edited_triangles: list[tuple[int, int, int]],
    edited_materials: list[int],
) -> bool:
    from collections import Counter

    source = Counter((tuple(sorted(triangle)), int(material)) for triangle, material in zip(source_triangles, source_materials))
    edited = Counter((tuple(sorted(triangle)), int(material)) for triangle, material in zip(edited_triangles, edited_materials))
    return source == edited


def _material_for_export(obj, mesh_data, material_index: int):
    """Return the original Blender material slot used by the object.

    Dependency-graph meshes can expose evaluated material proxies. Their node
    trees render correctly in Blender, but custom ID properties written during
    CAT texture preparation are not guaranteed to survive on that proxy. The
    source object's material slot is authoritative; the evaluated mesh supplies
    only geometry and polygon material indexes.
    """
    index = int(material_index)
    original_mesh = getattr(obj, "data", None)
    if original_mesh is not None and hasattr(original_mesh, "materials") and 0 <= index < len(original_mesh.materials):
        original = original_mesh.materials[index]
        if original is not None:
            return original
    if mesh_data is not None and hasattr(mesh_data, "materials") and 0 <= index < len(mesh_data.materials):
        return mesh_data.materials[index]
    return None


def _object_render_class_override(obj) -> int | None:
    value = str(getattr(obj, "alias_level_render_class_override", "AUTO") or "AUTO").upper()
    if value == "AUTO":
        return None
    try:
        number = int(value, 10)
    except ValueError as exc:
        raise LevelFormatError(f"{obj.name}: invalid render class override {value!r}") from exc
    if not 0 <= number <= 4:
        raise LevelFormatError(f"{obj.name}: render class override must be between 0 and 4")
    return number


def _material_texture_indices(cell: CellDocument, material, fallback: LevelSurface | None) -> tuple[int, int, int, int]:
    values = None
    if material is not None:
        try:
            raw_map = material.get("alias_level_custom_texture_map")
            if raw_map:
                decoded = json.loads(str(raw_map))
                mapped = decoded.get(cell.name)
                if mapped is not None:
                    values = list(mapped)
        except Exception:
            values = None
        if values is None:
            try:
                raw = material.get("alias_level_texture_indices")
                if raw is not None:
                    values = list(raw)
            except Exception:
                values = None

        # Texture preparation tags the actual image nodes with their final CAT
        # indexes. Reading those tags directly repairs evaluated-material proxy
        # cases and older .blend files whose material JSON map was not retained.
        tagged = [NO_TEXTURE] * 4 if values is None else list(values)
        if len(tagged) != 4:
            tagged = [NO_TEXTURE] * 4
        for slot, node in _material_texture_nodes(material).items():
            try:
                entry = str(node.get("alias_level_entry", ""))
                index = node.get("alias_level_texture_index")
            except Exception:
                continue
            if entry == cell.name and index is not None and 0 <= int(index) < len(cell.textures):
                tagged[int(slot)] = int(index)
        if any(int(value) != NO_TEXTURE for value in tagged):
            values = tagged

    if values is None and fallback is not None:
        values = fallback.texture_indices
    if values is None:
        values = (NO_TEXTURE, NO_TEXTURE, NO_TEXTURE, NO_TEXTURE)
    values = tuple(_blender_int_to_u32(value) for value in values)
    if len(values) != 4:
        raise LevelFormatError("Alias level materials must contain exactly four texture slots")
    return values


def _rebuilt_surface_for_material(
    cell: CellDocument,
    source_mesh: LevelMesh,
    material_index: int,
    material,
    indices: list[int],
    *,
    allow_source_fallback: bool = True,
    render_class_override: int | None = None,
) -> RebuiltLevelSurface:
    fallback = (
        source_mesh.surfaces[material_index]
        if allow_source_fallback and 0 <= material_index < len(source_mesh.surfaces)
        else None
    )
    if material is not None and _is_native_level_material(material, cell):
        stored_flags = material.get("alias_level_flags")
        stored_render_class = material.get("alias_level_render_class")
    else:
        # A custom addition borrows only a verified vertex declaration from
        # source_mesh.  It must never borrow that template mesh's glass/sky
        # shader, nor character-WLD flags that have different runtime meaning.
        stored_flags = None
        stored_render_class = None
    flags = _blender_int_to_u32(
        stored_flags if stored_flags is not None
        else (fallback.flags if fallback is not None else 6)
    )
    render_class = _blender_int_to_u32(
        render_class_override
        if render_class_override is not None
        else (
            stored_render_class if stored_render_class is not None
            else (fallback.render_class if fallback is not None else 0)
        )
    )
    texture_indices = _material_texture_indices(cell, material, fallback)
    for texture_index in texture_indices:
        if texture_index != NO_TEXTURE and not (0 <= texture_index < len(cell.textures)):
            raise LevelFormatError(
                f"{source_mesh.name}: material {material_index} references missing cell texture {texture_index}"
            )
    if material is not None and hasattr(material, "alias_rgb_specular"):
        specular = tuple(float(value) for value in material.alias_rgb_specular)
        parameter_4 = float(material.alias_material_parameter_4)
        parameter_5 = float(material.alias_material_parameter_5)
    elif fallback is not None:
        specular = tuple(float(value) for value in fallback.parameters[:3])
        parameter_4 = float(fallback.parameters[3])
        parameter_5 = float(fallback.parameters[4])
    else:
        specular = (0.0, 0.0, 0.0)
        parameter_4 = 1.0
        parameter_5 = 0.0
    parameters = (specular[0], specular[1], specular[2], parameter_4, parameter_5)
    if not all(math.isfinite(value) for value in parameters):
        raise LevelFormatError(f"{source_mesh.name}: material {material_index} has non-finite parameters")
    return RebuiltLevelSurface(
        flags=flags,
        render_class=render_class,
        parameters=parameters,
        texture_indices=texture_indices,
        indices=indices,
        primitive_type=4,
    )


def _material_topology_signature(mesh_data) -> Counter[tuple[tuple[int, int, int], int]]:
    mesh_data.calc_loop_triangles()
    return Counter(
        (
            tuple(sorted(int(value) for value in triangle.vertices)),
            int(mesh_data.polygons[triangle.polygon_index].material_index),
        )
        for triangle in mesh_data.loop_triangles
        if len(set(int(value) for value in triangle.vertices)) == 3
    )


def _source_material_topology_signature(source_mesh: LevelMesh) -> Counter[tuple[tuple[int, int, int], int]]:
    triangles, materials = source_mesh.triangles_with_materials()
    return Counter(
        (tuple(sorted(int(value) for value in triangle)), int(material))
        for triangle, material in zip(triangles, materials)
    )


def _can_patch_cell_object_in_place(source_mesh: LevelMesh, obj, mesh_data=None) -> bool:
    mesh_data = mesh_data if mesh_data is not None else obj.data
    if len(mesh_data.vertices) != source_mesh.vertex_count:
        return False
    return _material_topology_signature(mesh_data) == _source_material_topology_signature(source_mesh)


def _write_material_in_place(cell: CellDocument, source_mesh: LevelMesh, material_index: int, material, obj) -> None:
    surface = source_mesh.surfaces[material_index]
    rebuilt = _rebuilt_surface_for_material(
        cell, source_mesh, material_index, material, [],
        render_class_override=_object_render_class_override(obj),
    )
    struct.pack_into("<II", cell.metadata, surface.record_offset, int(rebuilt.flags), int(rebuilt.render_class))
    struct.pack_into("<5f", cell.metadata, surface.record_offset + 0x18, *(float(value) for value in rebuilt.parameters))
    struct.pack_into("<4I", cell.metadata, surface.record_offset + 0x2C, *(int(value) for value in rebuilt.texture_indices))
    surface.flags = int(rebuilt.flags)
    surface.render_class = int(rebuilt.render_class)
    surface.parameters = tuple(float(value) for value in rebuilt.parameters)
    surface.texture_indices = tuple(int(value) for value in rebuilt.texture_indices)


def _patch_cell_object_in_place(cell: CellDocument, source_mesh: LevelMesh, obj, mesh_data=None) -> tuple[int, int, int, int]:
    mesh_data = mesh_data if mesh_data is not None else obj.data
    if not _can_patch_cell_object_in_place(source_mesh, obj, mesh_data):
        raise LevelFormatError(f"{obj.name}: topology no longer matches source mesh {source_mesh.index}")

    uv_layers: dict[int, list[tuple[float, float] | None]] = {}
    for element in source_mesh.vertex_elements:
        if element.usage == 5 and element.data_type == 1:
            layer = _uv_layer_for_alias_slot(mesh_data, element.usage_index)
            if layer is not None:
                uv_layers[element.usage_index] = _per_vertex_uv(
                    mesh_data, layer.name, source_mesh.vertex_count
                )
    point_colors = _point_colors(mesh_data, source_mesh.vertex_count)

    uv_writes = 0
    color_writes = 0
    for vertex_index, vertex in enumerate(mesh_data.vertices):
        for element in source_mesh.vertex_elements:
            if element.usage == 0 and element.usage_index == 0 and element.data_type == 2:
                cell.write_float_tuple(
                    source_mesh, vertex_index, element, blender_position_to_game(vertex.co)
                )
            elif element.usage == 5 and element.data_type == 1:
                values = uv_layers.get(element.usage_index)
                if values is not None and values[vertex_index] is not None:
                    u, v = values[vertex_index]
                    cell.write_float_tuple(source_mesh, vertex_index, element, (u, 1.0 - v))
                    uv_writes += 1
            elif element.usage == 10 and element.data_type == 4 and point_colors is not None:
                cell.write_color(source_mesh, vertex_index, element, point_colors[vertex_index])
                color_writes += 1

    for material_index, _surface in enumerate(source_mesh.surfaces):
        material = _material_for_export(obj, mesh_data, material_index)
        _write_material_in_place(cell, source_mesh, material_index, material, obj)

    basis, translation = blender_transform_to_game(obj.matrix_world)
    cell.write_transform(source_mesh, basis, translation)
    return uv_writes, color_writes, len(source_mesh.surfaces), 1


def _loop_color(mesh_data, loop_index: int, vertex_index: int) -> tuple[float, float, float, float]:
    if not hasattr(mesh_data, "color_attributes"):
        return (1.0, 1.0, 1.0, 1.0)
    attribute = mesh_data.color_attributes.get("AliasColor")
    if attribute is None:
        return (1.0, 1.0, 1.0, 1.0)
    if attribute.domain == "POINT" and vertex_index < len(attribute.data):
        return tuple(float(value) for value in attribute.data[vertex_index].color)
    if attribute.domain == "CORNER" and loop_index < len(attribute.data):
        return tuple(float(value) for value in attribute.data[loop_index].color)
    return (1.0, 1.0, 1.0, 1.0)


def _pack_replacement_vertex(mesh_data, source_mesh: LevelMesh, loop_index: int) -> bytes:
    loop = mesh_data.loops[loop_index]
    vertex = mesh_data.vertices[loop.vertex_index]
    record = bytearray(source_mesh.vertex_stride)
    for element in source_mesh.vertex_elements:
        offset = int(element.offset)
        if element.usage == 0 and element.usage_index == 0 and element.data_type == 2:
            struct.pack_into("<3f", record, offset, *blender_position_to_game(vertex.co))
        elif element.usage == 5 and element.data_type == 1:
            layer = _uv_layer_for_alias_slot(mesh_data, element.usage_index)
            if layer is None:
                uv = (0.0, 0.0)
            else:
                uv = tuple(float(value) for value in layer.data[loop_index].uv)
            struct.pack_into("<2f", record, offset, uv[0], 1.0 - uv[1])
        elif element.usage == 10 and element.data_type == 4:
            red, green, blue, alpha = (
                max(0.0, min(1.0, value))
                for value in _loop_color(mesh_data, loop_index, int(loop.vertex_index))
            )
            struct.pack_into(
                "<4B",
                record,
                offset,
                round(blue * 255.0),
                round(green * 255.0),
                round(red * 255.0),
                round(alpha * 255.0),
            )
        else:
            raise LevelFormatError(
                f"{source_mesh.name}: full replacement does not yet encode declaration "
                f"usage {element.usage}:{element.usage_index}, type {element.data_type}"
            )
    return bytes(record)


def _serialized_mesh_name(obj, source_mesh: LevelMesh) -> str:
    # The Blender scene is authoritative. Do not restore the imported name.
    return str(obj.name)


def _rebuild_cell_object(
    cell: CellDocument,
    source_mesh: LevelMesh,
    obj,
    *,
    as_addition: bool = False,
    mesh_data=None,
) -> tuple[int, int, int, int]:
    mesh_data = mesh_data if mesh_data is not None else obj.data
    mesh_data.calc_loop_triangles()
    if not mesh_data.loop_triangles:
        raise LevelFormatError(f"{obj.name}: replacement mesh has no triangles")

    vertex_records: list[bytes] = []
    vertex_map: dict[bytes, int] = {}
    indices_by_material: dict[int, list[int]] = defaultdict(list)
    for triangle in mesh_data.loop_triangles:
        polygon = mesh_data.polygons[triangle.polygon_index]
        material_index = int(polygon.material_index)
        target_triangle: list[int] = []
        for loop_index in triangle.loops:
            record = _pack_replacement_vertex(mesh_data, source_mesh, int(loop_index))
            target_index = vertex_map.get(record)
            if target_index is None:
                target_index = len(vertex_records)
                if target_index >= 0xFFFF:
                    raise LevelFormatError(f"{obj.name}: replacement exceeds 65,535 split vertices")
                vertex_map[record] = target_index
                vertex_records.append(record)
            target_triangle.append(target_index)
        if len(set(target_triangle)) == 3:
            # Convert Blender's right-handed face winding back to Alias'
            # left-handed level winding after the X-axis mirror.
            indices_by_material[material_index].extend(
                _mirror_triangle_winding(target_triangle)
            )

    if not vertex_records or not any(indices_by_material.values()):
        raise LevelFormatError(f"{obj.name}: replacement produced no usable geometry")

    surfaces: list[RebuiltLevelSurface] = []
    for material_index in sorted(indices_by_material):
        indices = indices_by_material[material_index]
        if not indices:
            continue
        material = _material_for_export(obj, mesh_data, material_index)
        surfaces.append(
            _rebuilt_surface_for_material(
                cell,
                source_mesh,
                material_index,
                material,
                indices,
                allow_source_fallback=not as_addition,
                render_class_override=_object_render_class_override(obj),
            )
        )

    basis, translation = blender_transform_to_game(obj.matrix_world)
    if as_addition:
        cell.add_mesh_geometry(
            source_mesh,
            name=_serialized_mesh_name(obj, source_mesh),
            vertex_records=vertex_records,
            surfaces=surfaces,
            basis_row_major=basis,
            translation=translation,
        )
    else:
        cell.replace_mesh_geometry(
            source_mesh,
            name=_serialized_mesh_name(obj, source_mesh),
            vertex_records=vertex_records,
            surfaces=surfaces,
        )
        cell.write_transform(source_mesh, basis, translation)
    uv_elements = sum(1 for element in source_mesh.vertex_elements if element.usage == 5 and element.data_type == 1)
    color_elements = sum(1 for element in source_mesh.vertex_elements if element.usage == 10 and element.data_type == 4)
    return len(vertex_records) * uv_elements, len(vertex_records) * color_elements, len(surfaces), 1


def _export_cell_object(cell: CellDocument, source_mesh: LevelMesh, obj, mesh_data=None) -> tuple[int, int, int, int, str]:
    if obj.type != "MESH":
        raise LevelFormatError(f"{obj.name}: imported level object is no longer a mesh")
    mesh_data = mesh_data if mesh_data is not None else obj.data
    if not _mesh_has_usable_triangles(mesh_data):
        raise LevelFormatError(f"{obj.name}: mesh is empty")

    # Keep original triangle strips and opaque mesh fields when Blender still
    # represents the same topology. The final table is compacted afterward.
    if _can_patch_cell_object_in_place(source_mesh, obj, mesh_data):
        try:
            uv, colors, materials, count = _patch_cell_object_in_place(cell, source_mesh, obj, mesh_data)
            return uv, colors, materials, count, "patched"
        except LevelFormatError as exc:
            if "split Blender UVs" not in str(exc):
                raise
    uv, colors, materials, count = _rebuild_cell_object(cell, source_mesh, obj, mesh_data=mesh_data)
    return uv, colors, materials, count, "rebuilt"

def _world_bounds(obj) -> tuple[Vector, Vector]:
    if obj.type != "MESH" or obj.data is None or len(obj.data.vertices) == 0:
        raise LevelFormatError(f"{obj.name}: collision mesh is empty")
    # Use actual vertex coordinates instead of Object.bound_box. The latter can
    # be stale after Edit Mode changes and can produce zero extents from an
    # otherwise valid collision object.
    points = [obj.matrix_world @ vertex.co for vertex in obj.data.vertices]
    minimum = Vector(tuple(min(point[axis] for point in points) for axis in range(3)))
    maximum = Vector(tuple(max(point[axis] for point in points) for axis in range(3)))
    return minimum, maximum


def export_alias_level(
    context,
    scene_destination: str | Path,
    *,
    allow_source_overwrite: bool = False,
) -> dict:
    started = time.perf_counter()
    root = _find_level_root(context)
    if int(root.get("alias_level_coordinate_version", 0)) < 2:
        raise LevelFormatError(
            "this level was imported by an older mirrored-orientation build; reimport the *_s.wld with Alias WLD Tools v0.4.0 or newer before exporting"
        )
    scene_source_text = root.get("alias_level_scene_path") or root.get("alias_level_master_path")
    structure_source_text = root.get("alias_level_structure_cat_path") or root.get("alias_level_metadata_path")
    payload_source_text = root.get("alias_level_payload_cat_path") or root.get("alias_level_payload_path")
    if not scene_source_text or not structure_source_text or not payload_source_text:
        raise LevelFormatError("the imported level does not contain its source WLD/CAT paths")
    scene_source = Path(str(scene_source_text))
    structure_source = Path(str(structure_source_text))
    payload_source = Path(str(payload_source_text))
    if not scene_source.exists() or not structure_source.exists() or not payload_source.exists():
        raise LevelFormatError("the original level WLD or CAT files recorded by the import no longer exist")

    pair = LevelCatPair(structure_source, payload_source)
    scene_meshes, unassigned = _scene_meshes_by_cell(context, pair)
    if unassigned:
        raise LevelFormatError(
            "these Alias level objects are present but are not assigned to exactly one cell: "
            + ", ".join(unassigned[:20])
            + (" ..." if len(unassigned) > 20 else "")
            + ". Link each object to an imported cell collection or assign a material from that cell."
        )

    custom_textures = _prepare_custom_level_textures(pair, scene_meshes)
    original_meshes = sum(len(cell.meshes) for cell in pair.cells.values())
    exported_meshes = 0
    deleted_meshes = 0
    added_meshes = 0
    patched_meshes = 0
    rebuilt_meshes = 0
    uv_writes = 0
    color_writes = 0
    material_writes = 0

    for entry_name, cell in pair.cells.items():
        claimed_slots: set[int] = set()
        for obj in scene_meshes.get(entry_name, ()):
            requested = obj.get("alias_level_mesh_index")
            imported_entry = str(obj.get("alias_level_entry", ""))
            existing_slot = None
            if requested is not None and imported_entry == entry_name:
                candidate = int(requested)
                if 0 <= candidate < len(cell.meshes) and candidate not in claimed_slots:
                    existing_slot = candidate

            with _evaluated_mesh_data(context, obj) as mesh_data:
                if existing_slot is not None:
                    source_mesh = cell.meshes[existing_slot]
                    claimed_slots.add(existing_slot)
                    uv_count, color_count, material_count, count, mode = _export_cell_object(
                        cell, source_mesh, obj, mesh_data=mesh_data
                    )
                    patched_meshes += int(mode == "patched")
                    rebuilt_meshes += int(mode == "rebuilt")
                else:
                    template = _template_for_scene_object(cell, obj, mesh_data=mesh_data)
                    uv_count, color_count, material_count, count = _rebuild_cell_object(
                        cell, template, obj, as_addition=True, mesh_data=mesh_data
                    )
                    added_meshes += count
                    rebuilt_meshes += count

            exported_meshes += count
            uv_writes += uv_count
            color_writes += color_count
            material_writes += material_count

        for source_mesh in cell.meshes:
            if source_mesh.index not in claimed_slots:
                cell.delete_mesh(source_mesh)
                deleted_meshes += 1

    if int(root.get("alias_level_static_collision_version", 0)) < 1 and any(
        cell.static_collision_primitives for cell in pair.cells.values()
    ):
        raise LevelFormatError(
            "this .blend predates static wall/door collision import. Open the 3D View "
            "sidebar, choose Alias, then click Repair / Refresh Collisions from Source."
        )

    static_objects, custom_static_objects = _static_collision_map(context, root)
    deleted_static_collisions = 0
    removed_static_references = 0
    preserved_static_collisions = 0
    safety_preserved_static_collisions = 0
    for entry_name, cell in pair.cells.items():
        active_primitives = [primitive for primitive in cell.static_collision_primitives if primitive.active]
        represented_count = sum((entry_name, primitive.index) in static_objects for primitive in active_primitives)
        preserve_missing_cell = bool(active_primitives and represented_count == 0)
        for primitive in active_primitives:
            obj = static_objects.get((entry_name, primitive.index))
            if preserve_missing_cell and obj is None:
                # A missing or unlinked whole helper collection is not a request
                # to erase every retail wall, floor and door in that cell.
                safety_preserved_static_collisions += 1
                continue
            if (
                obj is None
                or obj.type != "MESH"
                or obj.data is None
                or len(obj.data.vertices) == 0
                or len(obj.data.polygons) == 0
            ):
                removed_static_references += cell.disable_static_collision(primitive)
                deleted_static_collisions += 1
                continue
            if not _static_collision_is_untouched(obj, primitive):
                raise LevelFormatError(
                    f"{obj.name}: static wall/door collision geometry was edited. "
                    "v0.4.16 preserves or deletes imported TRI/QUAD helpers, but does not move or "
                    "reshape them; use a custom collision copy for edited or newly created geometry."
                )
            preserved_static_collisions += 1

    added_static_collision_objects = 0
    added_static_collision_triangles = 0
    valid_entries = set(pair.cells)
    for obj in custom_static_objects:
        if obj.type != "MESH" or obj.data is None:
            raise LevelFormatError(f"{obj.name}: custom collision mesh is empty")
        cell_mode = str(obj.get("alias_static_collision_cell_mode", "AUTO")).upper()
        stored_entry = str(obj.get("alias_level_entry", ""))
        entry_name = None
        source_name = str(obj.get("alias_static_collision_source_object", ""))
        source_obj = bpy.data.objects.get(source_name) if source_name else None
        if source_obj is not None:
            entry_name = _cell_entry_from_object(source_obj, valid_entries)
            if entry_name is not None:
                cell_mode = "SOURCE"
        if entry_name is None and cell_mode in {"SOURCE", "EXPLICIT"} and stored_entry in valid_entries:
            entry_name = stored_entry
        if entry_name is None:
            # Preserve the helper's linked cell before using spatial proximity.
            # Position-only assignment split the uploaded custom level between
            # Back Room and Waiting Area even though every visual mesh belonged
            # to the Waiting Area runtime cell.
            entry_name = _cell_entry_from_object(obj, valid_entries)
        if entry_name is None:
            entry_name = _resolve_custom_collision_entry(pair, obj, "AUTO")
        obj["alias_static_collision_cell_mode"] = cell_mode
        cell = pair.cells[entry_name]
        material_index = _blender_int_to_u32(obj.get("alias_static_collision_material", 0))
        if material_index >= cell.static_collision_material_count:
            raise LevelFormatError(
                f"{obj.name}: collision material {material_index} is outside "
                f"0..{max(0, cell.static_collision_material_count - 1)} for {entry_name}"
            )
        obj["alias_level_entry"] = entry_name
        object_triangles = 0
        with _evaluated_mesh_data(context, obj) as collision_mesh:
            if not _mesh_has_usable_triangles(collision_mesh):
                raise LevelFormatError(f"{obj.name}: custom collision mesh is empty")
            collision_mesh.calc_loop_triangles()
            target_group = None
            for triangle_index, triangle in enumerate(collision_mesh.loop_triangles):
                indices = _mirror_triangle_winding(tuple(int(value) for value in triangle.vertices))
                vertices = tuple(
                    blender_position_to_game(obj.matrix_world @ collision_mesh.vertices[index].co)
                    for index in indices
                )
                try:
                    cell.add_static_collision(
                        vertices,
                        material_index=material_index,
                        group_index=target_group,
                    )
                    if target_group is None:
                        target_group = cell.static_collision_additions[-1].group_index
                except LevelFormatError as error:
                    raise LevelFormatError(
                        f"{obj.name}, triangle {triangle_index}: {error}"
                    ) from error
                object_triangles += 1
        if not object_triangles:
            raise LevelFormatError(f"{obj.name}: custom collision mesh has no usable triangles")
        obj["alias_static_collision_group"] = int(target_group if target_group is not None else 0)
        added_static_collision_objects += 1
        added_static_collision_triangles += object_triangles

    texture_replacements = _apply_texture_replacements(pair, context)
    structure_bytes, payload_bytes = pair.build_archives()

    destinations = resolve_alias_level_paths(scene_destination)
    if not allow_source_overwrite:
        originals = {scene_source.resolve(), structure_source.resolve(), payload_source.resolve()}
        generated = {destinations.scene_wld.resolve(), destinations.structure_cat.resolve(), destinations.payload_cat.resolve()}
        if originals & generated:
            raise LevelFormatError("refusing to overwrite the original level WLD/CAT files; choose a generated folder")
    destinations.scene_wld.parent.mkdir(parents=True, exist_ok=True)
    destinations.structure_cat.write_bytes(structure_bytes)
    destinations.payload_cat.write_bytes(payload_bytes)
    LevelCatPair(destinations.structure_cat, destinations.payload_cat)

    scene_document = MasterSceneDocument(scene_source)
    if int(root.get("alias_level_collision_layout_version", 0)) < 2 and scene_document.collisions:
        raise LevelFormatError(
            "this .blend does not contain the corrected object collision boxes. Open the "
            "3D View sidebar, choose Alias, then click Repair / Refresh Collisions from Source."
        )
    collision_writes = 0
    preserved_collisions = 0
    deleted_collisions = 0
    safety_preserved_collisions = 0
    collisions = _collision_map(context, root)
    enabled_source_collisions = [collision for collision in scene_document.collisions if collision.enabled]

    def missing_collision_helper(source_collision) -> bool:
        helper = collisions.get(source_collision.record_offset)
        return bool(
            helper is None
            or helper.type != "MESH"
            or helper.data is None
            or len(helper.data.vertices) == 0
            or len(helper.data.polygons) == 0
        )

    missing_source_collisions = [
        collision for collision in enabled_source_collisions
        if missing_collision_helper(collision)
    ]
    # One or two absent helpers can be an intentional door/prop collision
    # deletion. A large missing block means an older add-on lost or unlinked a
    # helper collection. Treating that as user intent erased fifteen Tattoo
    # object-box records in the supplied export. Preserve the source bytes and
    # let Repair / Refresh recreate the helpers visibly.
    suspicious_collision_loss = len(missing_source_collisions) >= max(8, math.ceil(len(enabled_source_collisions) * 0.20))

    for source_collision in scene_document.collisions:
        if not source_collision.enabled:
            continue
        obj = collisions.get(source_collision.record_offset)
        if missing_collision_helper(source_collision):
            if suspicious_collision_loss:
                safety_preserved_collisions += 1
                continue
            scene_document.disable_collision(source_collision)
            deleted_collisions += 1
            continue
        if _collision_is_untouched(obj, source_collision):
            # Do not deserialize and rewrite base records merely to prove that
            # floating-point roundoff exists. The original bytes are already
            # the engine's accepted source of truth.
            preserved_collisions += 1
            continue
        minimum, maximum = _world_bounds(obj)
        center_blender = (minimum + maximum) * 0.5
        extents_blender = (maximum - minimum) * 0.5
        center_game = blender_position_to_game(center_blender)
        extents_game = (
            abs(extents_blender.x / GAME_SCALE),
            abs(extents_blender.z / GAME_SCALE),
            abs(extents_blender.y / GAME_SCALE),
        )
        scene_document.write_collision(source_collision, center_game, extents_game)
        collision_writes += 1
    destinations.scene_wld.write_bytes(scene_document.to_bytes())
    MasterSceneDocument(destinations.scene_wld)

    return {
        "scene_wld": destinations.scene_wld,
        "virtual_cat": destinations.virtual_cat,
        "structure_cat": destinations.structure_cat,
        "payload_cat": destinations.payload_cat,
        "meshes": exported_meshes,
        "rebuilt_meshes": rebuilt_meshes,
        "patched_meshes": patched_meshes,
        "deleted_meshes": deleted_meshes,
        "added_meshes": added_meshes,
        "serialized_meshes": exported_meshes,
        "uv_vertices": uv_writes,
        "color_vertices": color_writes,
        "materials": material_writes,
        "textures": texture_replacements + custom_textures,
        "replaced_textures": texture_replacements,
        "added_textures": custom_textures,
        "collisions": collision_writes,
        "preserved_collisions": preserved_collisions,
        "safety_preserved_collisions": safety_preserved_collisions,
        "deleted_collisions": deleted_collisions,
        "preserved_static_collisions": preserved_static_collisions,
        "safety_preserved_static_collisions": safety_preserved_static_collisions,
        "deleted_static_collisions": deleted_static_collisions,
        "removed_static_references": removed_static_references,
        "added_static_collision_objects": added_static_collision_objects,
        "added_static_collision_triangles": added_static_collision_triangles,
        "seconds": time.perf_counter() - started,
    }

