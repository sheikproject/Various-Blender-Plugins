from __future__ import annotations

bl_info = {
    "name": "DDR Ultramix + Universe DDM/ANI v3.1",
    "author": "OpenAI",
    "version": (3, 1, 0),
    "blender": (4, 2, 0),
    "location": "File > Import",
    "description": "Import Harmonix DDR Ultramix 1-4 and DDR Universe 1-3 DDM/ANI models with resolved matrix palettes, editable hierarchies, XYZ Euler animation, and generation-aware 15/30 Hz timing",
    "category": "Import-Export",
}

from pathlib import Path

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    StringProperty,
)
from bpy_extras.io_utils import ImportHelper
from mathutils import Matrix, Quaternion, Vector

from .ddrum_formats import FormatError, default_ani_sample_rate, parse_ani, parse_ddm
from .rig_hierarchy import infer_parent_indices, tail_target_index


# UM1-UM3 DDM geometry is Z-up and Direct3D left-handed. UM4 and
# DDR Universe DDM geometry are Y-up. Both conversions have negative determinant, so triangle winding must be
# reversed after applying them.
Z_UP_DDM_TO_BLENDER_3 = Matrix((
    (1.0, 0.0, 0.0),
    (0.0, -1.0, 0.0),
    (0.0, 0.0, 1.0),
))
Y_UP_DDM_TO_BLENDER_3 = Matrix((
    (1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0),
    (0.0, 1.0, 0.0),
))

# ANI global transforms are Y-up across Ultramix and Universe. UM1-UM3 DDM bind poses,
# however, are stored in a different Z-up model space. The game therefore uses
# the DDM inverse-bind matrix to cross from DDM model space into ANI bone space.
# Keeping these two bases separate is essential; conjugating an early DDM bind
# matrix with the DDM conversion on both sides twists every animated limb.
ANI_TO_BLENDER_3 = Matrix((
    (1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0),
    (0.0, 1.0, 0.0),
))


def _matrix4(conversion3: Matrix) -> Matrix:
    return conversion3.to_4x4()


def model_conversion(model) -> Matrix:
    if model.coordinate_space == "y_up":
        return Y_UP_DDM_TO_BLENDER_3
    return Z_UP_DDM_TO_BLENDER_3


def convert_vector(value, conversion: Matrix, normalize: bool = False) -> Vector:
    result = conversion @ Vector(value)
    if normalize and result.length_squared > 1e-12:
        result.normalize()
    return result


def matrix_from_file_row_major(values) -> Matrix:
    # DDM matrices use row vectors, with translation in the final row.
    rows = [values[i:i + 4] for i in range(0, 16, 4)]
    return Matrix(rows).transposed()


def bind_matrix_for_bone(bone, ddm_to_blender3: Matrix) -> Matrix:
    """Return the Blender rest matrix for a DDM bone.

    DDM inverse-bind matrices map DDM model-space vertices into ANI bone-local
    space.  Their inverse therefore maps ANI-local coordinates into DDM model
    space.  The left and right basis conversions are deliberately different:

        blender_rest = DDM_to_Blender @ bind @ ANI_to_Blender^-1

    UM4 and Universe use the same Y-up basis for DDM and ANI, but UM1-UM3 do not.
    The old symmetric conversion only worked for UM4 and mangled every earlier
    animation despite the binary data itself being parsed correctly.
    """
    inv_bind_game = matrix_from_file_row_major(bone.inverse_bind_row_major)
    bind_game = inv_bind_game.inverted_safe()
    ddm4 = _matrix4(ddm_to_blender3)
    ani4 = _matrix4(ANI_TO_BLENDER_3)
    return ddm4 @ bind_game @ ani4.inverted_safe()


def _normalized_source_name(value: str) -> str:
    return value.strip().casefold()


def _candidate_model_paths(operator) -> list[Path]:
    if getattr(operator, "files", None):
        paths = [Path(operator.directory) / item.name for item in operator.files]
        if paths:
            return paths
    return [Path(operator.filepath)]


def image_for_material(model_path: Path, material_name: str, recursive: bool):
    if not material_name:
        return None
    extensions = (".dds", ".tga", ".png", ".bmp", ".jpg", ".jpeg")
    raw = Path(material_name.replace("\\", "/")).name
    stem = Path(raw).stem
    direct_names = [raw] if Path(raw).suffix else []
    direct_names.extend(f"{stem}{ext}" for ext in extensions)

    for name in direct_names:
        candidate = model_path.parent / name
        if candidate.is_file():
            try:
                return bpy.data.images.load(str(candidate), check_existing=True)
            except RuntimeError:
                pass

    # Match Windows-style case-insensitive asset names even when Blender runs
    # on a case-sensitive host.
    try:
        for candidate in model_path.parent.iterdir():
            if candidate.is_file() and candidate.stem.casefold() == stem.casefold() and candidate.suffix.casefold() in extensions:
                try:
                    return bpy.data.images.load(str(candidate), check_existing=True)
                except RuntimeError:
                    continue
    except OSError:
        pass

    if recursive:
        try:
            for candidate in model_path.parent.rglob("*"):
                if candidate.is_file() and candidate.stem.casefold() == stem.casefold() and candidate.suffix.casefold() in extensions:
                    try:
                        return bpy.data.images.load(str(candidate), check_existing=True)
                    except RuntimeError:
                        continue
        except OSError:
            pass
    return None


def create_material(model_path: Path, material_name: str, shader_name: str, recursive: bool):
    display = material_name or shader_name or "DDRU_Material"
    material = bpy.data.materials.new(name=display)
    material.use_nodes = True
    material["ddrum_material_name"] = material_name
    material["ddrum_shader_name"] = shader_name
    # Backward-compatible property used by v1.x scenes/scripts.
    material["ddru3_material_name"] = material_name

    nodes = material.node_tree.nodes
    links = material.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    image = image_for_material(model_path, material_name, recursive)
    if image is not None and bsdf is not None:
        tex = nodes.new("ShaderNodeTexImage")
        tex.image = image
        tex.label = material_name
        if tex.outputs.get("Color") and bsdf.inputs.get("Base Color"):
            links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        if tex.outputs.get("Alpha") and bsdf.inputs.get("Alpha"):
            links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
            if hasattr(material, "surface_render_method"):
                material.surface_render_method = 'DITHERED'
            elif hasattr(material, "blend_method"):
                material.blend_method = 'BLEND'
    return material


def nearest_bone_length(location: Vector, locations: list[Vector], scale: float) -> float:
    distances = [
        (other - location).length
        for other in locations
        if (other - location).length > max(1e-5, scale * 1e-5)
    ]
    if not distances:
        return max(0.25 * scale, 0.01)
    return max(min(min(distances) * 0.35, 2.0 * scale), 0.15 * scale)


def _scaled_rest_matrix(matrix: Matrix, scale: float) -> Matrix:
    result = matrix.copy()
    result.translation = matrix.to_translation() * scale
    return result


def _matrix_to_property(matrix: Matrix) -> list[float]:
    return [float(matrix[row][column]) for row in range(4) for column in range(4)]


def _matrix_from_property(value, fallback: Matrix | None = None) -> Matrix:
    try:
        values = [float(item) for item in value]
        if len(values) == 16:
            return Matrix((
                values[0:4], values[4:8], values[8:12], values[12:16],
            ))
    except (TypeError, ValueError):
        pass
    return fallback.copy() if fallback is not None else Matrix.Identity(4)


def _orthogonal_roll_axis(direction: Vector, preferred: Vector) -> Vector:
    # align_roll needs a vector not parallel to the bone direction. Remove the
    # parallel component while preserving the bind matrix's original roll as
    # closely as Blender's edit-bone representation allows.
    axis = preferred - direction * preferred.dot(direction)
    if axis.length_squared < 1e-12:
        alternate = Vector((0.0, 0.0, 1.0))
        if abs(direction.dot(alternate)) > 0.95:
            alternate = Vector((1.0, 0.0, 0.0))
        axis = alternate - direction * alternate.dot(direction)
    if axis.length_squared > 1e-12:
        axis.normalize()
    return axis


def create_armature(context, model, name: str, scale: float, build_hierarchy: bool = True):
    conversion = model_conversion(model)
    arm_data = bpy.data.armatures.new(f"{name}_Armature")
    arm_obj = bpy.data.objects.new(f"{name}_Armature", arm_data)
    context.collection.objects.link(arm_obj)
    arm_obj.show_in_front = True
    arm_data.display_type = 'OCTAHEDRAL'

    arm_obj["ddrum_global_bones"] = True
    arm_obj["ddrum_layout"] = model.layout
    arm_obj["ddrum_family"] = model.family
    arm_obj["ddrum_coordinate_space"] = model.coordinate_space
    arm_obj["ddrum_import_scale"] = scale
    arm_obj["ddrum_importer_version"] = "3.1.0"
    arm_obj["ddrum_bind_space"] = "ddm_global__ani_global_hierarchy_v3_palette"
    arm_obj["ddrum_rotation_channels"] = "XYZ_EULER"
    arm_obj["ddrum_hierarchy_reconstructed"] = bool(build_hierarchy)
    # Backward compatibility with v1.x animation imports.
    arm_obj["ddru3_global_bones"] = True
    arm_obj["ddru3_layout"] = model.layout

    canonical_matrices = [
        _scaled_rest_matrix(bind_matrix_for_bone(bone, conversion), scale)
        for bone in model.bones
    ]
    locations = [matrix.to_translation() for matrix in canonical_matrices]
    source_names = [bone.name or f"Bone_{index:03d}" for index, bone in enumerate(model.bones)]
    if build_hierarchy:
        parent_indices = infer_parent_indices(source_names, [tuple(location) for location in locations])
    else:
        parent_indices = [None] * len(model.bones)

    bpy.ops.object.select_all(action='DESELECT')
    context.view_layer.objects.active = arm_obj
    arm_obj.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')

    actual_names: list[str] = []
    for index, (source_bone, canonical, location) in enumerate(zip(model.bones, canonical_matrices, locations)):
        requested_name = source_bone.name or f"Bone_{index:03d}"
        edit = arm_data.edit_bones.new(requested_name)
        actual_names.append(edit.name)

        target_index = tail_target_index(
            index, source_names, [tuple(item) for item in locations], parent_indices,
            epsilon=max(1e-7, scale * 1e-6),
        ) if build_hierarchy else None
        if target_index is not None:
            direction = locations[target_index] - location
            length = direction.length
        else:
            parent_index = parent_indices[index]
            if parent_index is not None:
                direction = location - locations[parent_index]
                parent_distance = direction.length
                if parent_distance > max(1e-7, scale * 1e-6):
                    length = max(parent_distance * 0.28, 0.12 * scale)
                else:
                    direction = canonical.to_3x3().normalized() @ Vector((0.0, 1.0, 0.0))
                    length = nearest_bone_length(location, locations, scale)
            else:
                direction = canonical.to_3x3().normalized() @ Vector((0.0, 1.0, 0.0))
                length = nearest_bone_length(location, locations, scale)

        if direction.length_squared < 1e-12:
            direction = canonical.to_3x3().normalized() @ Vector((0.0, 1.0, 0.0))
        if direction.length_squared < 1e-12:
            direction = Vector((0.0, 1.0, 0.0))
        direction.normalize()
        length = max(float(length), max(0.01, 0.08 * scale))
        edit.head = location
        edit.tail = location + direction * length

        # Point the visible bone at its child while retaining the original bind
        # roll.  Reorienting an EditBone changes its local basis; the correction
        # is stored below and applied to every ANI global matrix, so deformation
        # remains byte-for-byte equivalent to the game's palette equation.
        preferred_roll = canonical.to_3x3().normalized() @ Vector((0.0, 0.0, 1.0))
        roll_axis = _orthogonal_roll_axis(direction, preferred_roll)
        try:
            if roll_axis.length_squared > 1e-12:
                edit.align_roll(roll_axis)
        except (ValueError, RuntimeError):
            pass

    if build_hierarchy:
        for child_index, parent_index in enumerate(parent_indices):
            if parent_index is None:
                continue
            child = arm_data.edit_bones.get(actual_names[child_index])
            parent = arm_data.edit_bones.get(actual_names[parent_index])
            if child is not None and parent is not None and child is not parent:
                child.parent = parent
                # ANI stores global translation for every track. Keep location
                # channels available instead of locking heads to parent tails.
                child.use_connect = False

    bpy.ops.object.mode_set(mode='OBJECT')
    for index, (source_bone, actual_name, canonical) in enumerate(zip(model.bones, actual_names, canonical_matrices)):
        data_bone = arm_data.bones.get(actual_name)
        if data_bone is None:
            continue
        actual_rest = data_bone.matrix_local.copy()
        correction = canonical.inverted_safe() @ actual_rest
        data_bone["ddrum_source_name"] = source_bone.name
        data_bone["ddrum_shader_slot"] = source_bone.shader_slot
        data_bone["ddrum_inverse_bind"] = list(source_bone.inverse_bind_row_major)
        data_bone["ddrum_canonical_rest"] = _matrix_to_property(canonical)
        data_bone["ddrum_display_basis_correction"] = _matrix_to_property(correction)
        parent_index = parent_indices[index]
        data_bone["ddrum_inferred_parent"] = actual_names[parent_index] if parent_index is not None else ""
        data_bone["ddru3_shader_slot"] = source_bone.shader_slot
        data_bone["ddru3_inverse_bind"] = list(source_bone.inverse_bind_row_major)

        pose_bone = arm_obj.pose.bones.get(actual_name)
        if pose_bone is not None:
            pose_bone.rotation_mode = 'XYZ'
            pose_bone.location = (0.0, 0.0, 0.0)
            pose_bone.rotation_euler = (0.0, 0.0, 0.0)
            pose_bone.scale = (1.0, 1.0, 1.0)

    arm_obj.select_set(False)
    return arm_obj, actual_names


def _assign_vertex_weights(obj, model, armature, actual_bone_names: list[str]) -> int:
    slot_to_bone = {int(bone.shader_slot): index for index, bone in enumerate(model.bones)}
    rich_palette_resolved = model.vertex_format.endswith("_palette")
    groups = [obj.vertex_groups.new(name=name) for name in actual_bone_names]
    unweighted = 0
    for vertex_index, vertex in enumerate(model.vertices):
        merged: dict[int, float] = {}
        for raw_slot, raw_weight in zip(vertex.bone_slots, vertex.bone_weights):
            weight = max(0.0, float(raw_weight))
            if weight <= 1e-8:
                continue
            rounded = int(round(float(raw_slot)))
            if rich_palette_resolved:
                # Rich DDM parsing has already converted the draw-local palette
                # slot to a file-wide bone-array index.
                bone_index = rounded if 0 <= rounded < len(model.bones) else None
            else:
                # Early DDM files store the shader matrix slot directly.
                bone_index = slot_to_bone.get(rounded)
                if bone_index is None and 0 <= rounded < len(model.bones):
                    bone_index = rounded
            if bone_index is None:
                continue
            merged[bone_index] = merged.get(bone_index, 0.0) + weight
        total = sum(merged.values())
        if total <= 1e-8:
            unweighted += 1
            continue
        for bone_index, weight in merged.items():
            groups[bone_index].add([vertex_index], weight / total, 'REPLACE')

    modifier = obj.modifiers.new(name="DDR HMX Armature", type='ARMATURE')
    modifier.object = armature
    obj.parent = armature
    obj["ddrum_unweighted_vertices"] = unweighted
    return unweighted


def build_mesh(context, path: Path, model, scale: float, load_textures: bool, recursive_textures: bool, flip_v: bool, build_hierarchy: bool = True):
    name = path.stem
    conversion = model_conversion(model)
    positions = [tuple(convert_vector(v.position, conversion) * scale) for v in model.vertices]
    normals = [tuple(convert_vector(v.normal, conversion, normalize=True)) for v in model.vertices]

    faces: list[tuple[int, int, int]] = []
    face_submeshes: list[int] = []
    for submesh_index, sub in enumerate(model.submeshes):
        start = sub.first_index
        for tri in range(sub.triangle_count):
            base = start + tri * 3
            i0, i1, i2 = model.indices[base:base + 3]
            faces.append((i0, i2, i1))
            face_submeshes.append(submesh_index)

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(positions, [], faces)
    mesh.update(calc_edges=True)
    obj = bpy.data.objects.new(name, mesh)
    context.collection.objects.link(obj)
    obj["ddrum_magic"] = model.magic
    obj["ddrum_layout"] = model.layout
    obj["ddrum_family"] = model.family
    obj["ddrum_coordinate_space"] = model.coordinate_space
    obj["ddrum_vertex_format"] = model.vertex_format
    obj["ddrum_matrix_palettes_resolved"] = bool(
        model.skinned and any(sub.bone_palette for sub in model.submeshes)
    )
    obj["ddrum_import_scale"] = scale
    obj["ddrum_importer_version"] = "3.1.0"
    obj["ddru3_magic"] = model.magic
    if model.version is not None:
        obj["ddrum_version"] = model.version
        obj["ddru3_version"] = model.version

    material_key_to_index: dict[tuple[str, str], int] = {}
    submesh_material_indices: list[int] = []
    for sub in model.submeshes:
        key = (sub.material_name.casefold(), sub.shader_name.casefold())
        material_index = material_key_to_index.get(key)
        if material_index is None:
            if load_textures:
                material = create_material(path, sub.material_name, sub.shader_name, recursive_textures)
            else:
                material = bpy.data.materials.new(sub.material_name or sub.shader_name or "DDRU_Material")
            mesh.materials.append(material)
            material_index = len(mesh.materials) - 1
            material_key_to_index[key] = material_index
        submesh_material_indices.append(material_index)

    for polygon, submesh_index in zip(mesh.polygons, face_submeshes):
        polygon.material_index = submesh_material_indices[submesh_index]
        polygon.use_smooth = True

    uv_layer = mesh.uv_layers.new(name="UVMap")
    for loop in mesh.loops:
        u, v = model.vertices[loop.vertex_index].uv
        uv_layer.data[loop.index].uv = (u, 1.0 - v if flip_v else v)

    if any(v.color is not None for v in model.vertices):
        color_attr = mesh.color_attributes.new(name="DDRU_Color", type='BYTE_COLOR', domain='POINT')
        for index, vertex in enumerate(model.vertices):
            packed = vertex.color if vertex.color is not None else 0xFFFFFFFF
            a = ((packed >> 24) & 0xFF) / 255.0
            r = ((packed >> 16) & 0xFF) / 255.0
            g = ((packed >> 8) & 0xFF) / 255.0
            b = (packed & 0xFF) / 255.0
            color_attr.data[index].color = (r, g, b, a)

    try:
        mesh.normals_split_custom_set_from_vertices(normals)
    except (AttributeError, RuntimeError, ValueError):
        pass

    armature = None
    if model.skinned:
        armature, actual_names = create_armature(context, model, name, scale, build_hierarchy)
        _assign_vertex_weights(obj, model, armature, actual_names)

    bpy.ops.object.select_all(action='DESELECT')
    if armature is not None:
        armature.select_set(True)
    obj.select_set(True)
    context.view_layer.objects.active = obj
    return obj, armature


def selected_armature(context):
    obj = context.active_object
    if obj is None:
        return None
    if obj.type == 'ARMATURE':
        return obj
    if obj.type == 'MESH':
        for modifier in obj.modifiers:
            if modifier.type == 'ARMATURE' and modifier.object is not None:
                return modifier.object
        if obj.parent is not None and obj.parent.type == 'ARMATURE':
            return obj.parent
    return None


def ani_quaternion_to_blender(values, order: str) -> Quaternion:
    if order == 'XYZW':
        x, y, z, w = values
    else:
        w, x, y, z = values
    source = Quaternion((w, x, y, z))
    if source.magnitude < 1e-12:
        source = Quaternion((1.0, 0.0, 0.0, 0.0))
    else:
        source.normalize()
    rotation = source.to_matrix()
    converted = ANI_TO_BLENDER_3 @ rotation @ ANI_TO_BLENDER_3.inverted_safe()
    return converted.to_quaternion()


def _pose_bones_by_source_name(armature) -> tuple[dict[str, object], dict[str, object]]:
    exact: dict[str, object] = {}
    folded_candidates: dict[str, list[object]] = {}
    for pose_bone in armature.pose.bones:
        source_name = str(pose_bone.bone.get("ddrum_source_name", pose_bone.name))
        if source_name and source_name not in exact:
            exact[source_name] = pose_bone
        folded_candidates.setdefault(_normalized_source_name(source_name), []).append(pose_bone)
    folded = {key: values[0] for key, values in folded_candidates.items() if key and len(values) == 1}
    return exact, folded


def _topological_pose_bones(armature) -> list[object]:
    result: list[object] = []
    visited: set[str] = set()

    def visit(pose_bone):
        if pose_bone.name in visited:
            return
        if pose_bone.parent is not None:
            visit(pose_bone.parent)
        visited.add(pose_bone.name)
        result.append(pose_bone)

    for pose_bone in armature.pose.bones:
        visit(pose_bone)
    return result


def import_animation(context, path: Path, armature, source_fps: float, start_frame: int,
                     omit_loop_frame: bool, quaternion_order: str, scale: float,
                     timeline_mode: str):
    animation = parse_ani(path)
    scene = context.scene
    source_fps = max(1.0, float(source_fps))
    if timeline_mode == 'SOURCE':
        rounded_fps = max(1, round(source_fps))
        scene.render.fps = rounded_fps
        scene.render.fps_base = rounded_fps / source_fps
        scene_rate = source_fps
    elif timeline_mode == 'FPS30':
        scene.render.fps = 30
        scene.render.fps_base = 1.0
        scene_rate = 30.0
    else:
        scene_rate = float(scene.render.fps) / max(float(scene.render.fps_base), 1.0e-8)
    # Keep the real duration. UM4/Universe use 15 Hz samples, so a 30 FPS
    # timeline places keys two frames apart rather than playing them twice fast.
    frame_step = scene_rate / source_fps
    action = bpy.data.actions.new(name=path.stem)
    armature.animation_data_create()
    armature.animation_data.action = action

    exact_bones, folded_bones = _pose_bones_by_source_name(armature)
    track_for_bone: dict[str, object] = {}
    for track in animation.tracks:
        pose_bone = exact_bones.get(track.name)
        if pose_bone is None:
            pose_bone = folded_bones.get(_normalized_source_name(track.name))
        if pose_bone is not None and pose_bone.name not in track_for_bone:
            track_for_bone[pose_bone.name] = track

    ordered_bones = _topological_pose_bones(armature)
    rest_matrices = {pose_bone.name: pose_bone.bone.matrix_local.copy() for pose_bone in ordered_bones}
    corrections = {
        pose_bone.name: _matrix_from_property(
            pose_bone.bone.get("ddrum_display_basis_correction", ()), Matrix.Identity(4)
        )
        for pose_bone in ordered_bones
    }
    previous_eulers: dict[str, object] = {}
    frame_count = animation.frame_count - 1 if omit_loop_frame and animation.frame_count > 1 else animation.frame_count

    for pose_bone in ordered_bones:
        pose_bone.rotation_mode = 'XYZ'
        pose_bone.location = (0.0, 0.0, 0.0)
        pose_bone.rotation_euler = (0.0, 0.0, 0.0)
        pose_bone.scale = (1.0, 1.0, 1.0)

    for frame_index in range(frame_count):
        desired_global: dict[str, Matrix] = {}
        for pose_bone in ordered_bones:
            track = track_for_bone.get(pose_bone.name)
            if track is not None:
                translation = convert_vector(track.translations[frame_index], ANI_TO_BLENDER_3) * scale
                rotation = ani_quaternion_to_blender(track.quaternions[frame_index], quaternion_order)
                canonical_global = Matrix.Translation(translation) @ rotation.to_matrix().to_4x4()
                desired = canonical_global @ corrections[pose_bone.name]
            elif pose_bone.parent is not None:
                parent_name = pose_bone.parent.name
                local_rest = rest_matrices[parent_name].inverted_safe() @ rest_matrices[pose_bone.name]
                desired = desired_global[parent_name] @ local_rest
            else:
                desired = rest_matrices[pose_bone.name].copy()
            desired_global[pose_bone.name] = desired

        for pose_bone in ordered_bones:
            if pose_bone.name not in track_for_bone:
                continue
            rest = rest_matrices[pose_bone.name]
            desired = desired_global[pose_bone.name]
            if pose_bone.parent is None:
                basis = rest.inverted_safe() @ desired
            else:
                parent_name = pose_bone.parent.name
                parent_rest = rest_matrices[parent_name]
                local_rest = parent_rest.inverted_safe() @ rest
                local_pose = desired_global[parent_name].inverted_safe() @ desired
                basis = local_rest.inverted_safe() @ local_pose

            basis_location = basis.to_translation()
            basis_rotation = basis.to_3x3().normalized().to_quaternion()
            previous_euler = previous_eulers.get(pose_bone.name)
            if previous_euler is None:
                basis_euler = basis_rotation.to_euler('XYZ')
            else:
                basis_euler = basis_rotation.to_euler('XYZ', previous_euler)
            previous_eulers[pose_bone.name] = basis_euler.copy()

            pose_bone.location = basis_location
            pose_bone.rotation_euler = basis_euler
            pose_bone.scale = (1.0, 1.0, 1.0)
            frame = float(start_frame) + frame_index * frame_step
            group_name = pose_bone.name
            pose_bone.keyframe_insert(data_path="location", frame=frame, group=group_name)
            pose_bone.keyframe_insert(data_path="rotation_euler", frame=frame, group=group_name)

    for fcurve in action.fcurves:
        for point in fcurve.keyframe_points:
            point.interpolation = 'LINEAR'

    if frame_count:
        scene.frame_start = min(scene.frame_start, start_frame)
        final_frame = float(start_frame) + (frame_count - 1) * frame_step
        scene.frame_end = max(scene.frame_end, int(final_frame + 0.999999))
    imported = len(track_for_bone)
    action["ddrum_source"] = str(path)
    action["ddrum_source_frames"] = animation.frame_count
    action["ddrum_matched_tracks"] = imported
    action["ddrum_quaternion_order"] = quaternion_order
    action["ddrum_import_scale"] = scale
    action["ddrum_transform_space"] = "hmx_ani_global_to_hierarchical_xyz_v3_1"
    action["ddrum_source_fps"] = source_fps
    action["ddrum_frame_step"] = frame_step
    action["ddrum_timeline_mode"] = timeline_mode
    action["ddrum_duration_seconds"] = max(0.0, (frame_count - 1) / source_fps)
    action["ddrum_importer_version"] = "3.1.0"
    action["ddru3_source"] = str(path)
    action["ddru3_source_frames"] = animation.frame_count
    action["ddru3_matched_tracks"] = imported
    return animation, imported


class DDRHMX_OT_import_ddm(bpy.types.Operator, ImportHelper):
    bl_idname = "import_scene.ddr_hmx_series_v31_ddm"
    bl_label = "Import DDR Ultramix / Universe Model"
    bl_options = {'UNDO', 'PRESET'}

    filename_ext = ".ddm"
    filter_glob: StringProperty(default="*.ddm", options={'HIDDEN'})
    files: CollectionProperty(type=bpy.types.OperatorFileListElement, options={'HIDDEN', 'SKIP_SAVE'})
    directory: StringProperty(subtype='DIR_PATH', options={'HIDDEN', 'SKIP_SAVE'})
    scale: FloatProperty(name="Scale", default=0.1, min=0.000001, soft_max=10.0)
    load_textures: BoolProperty(name="Load Textures", default=True)
    recursive_textures: BoolProperty(
        name="Search Textures Recursively",
        description="Search subfolders when a texture is not next to the DDM",
        default=False,
    )
    flip_v: BoolProperty(
        name="Flip Texture V",
        description="Convert Direct3D texture coordinates to Blender image coordinates",
        default=True,
    )
    build_hierarchy: BoolProperty(
        name="Build Editable Bone Hierarchy",
        description="Parent and lengthen global DDM bones while preserving exact game skinning through a stored basis correction",
        default=True,
    )

    def execute(self, context):
        paths = _candidate_model_paths(self)
        imported_models = []
        try:
            for path in paths:
                model = parse_ddm(path)
                build_mesh(context, path, model, self.scale, self.load_textures, self.recursive_textures, self.flip_v, self.build_hierarchy)
                imported_models.append(model)
        except (FormatError, OSError, RuntimeError, ValueError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        if len(imported_models) == 1:
            model = imported_models[0]
            self.report(
                {'INFO'},
                f"Imported {model.family} {model.layout}: {len(model.vertices)} vertices, "
                f"{len(model.indices) // 3} triangles, {len(model.bones)} bones, "
                f"{sum(1 for sub in model.submeshes if sub.bone_palette)} matrix palettes",
            )
        else:
            self.report({'INFO'}, f"Imported {len(imported_models)} DDM models")
        return {'FINISHED'}


class DDRHMX_OT_import_ani(bpy.types.Operator, ImportHelper):
    bl_idname = "import_anim.ddr_hmx_series_v31_ani"
    bl_label = "Import DDR Ultramix / Universe Animation"
    bl_options = {'UNDO', 'PRESET'}

    filename_ext = ".ani"
    filter_glob: StringProperty(default="*.ani", options={'HIDDEN'})
    files: CollectionProperty(type=bpy.types.OperatorFileListElement, options={'HIDDEN', 'SKIP_SAVE'})
    directory: StringProperty(subtype='DIR_PATH', options={'HIDDEN', 'SKIP_SAVE'})
    sample_rate_mode: EnumProperty(
        name="ANI Sample Rate",
        description="ANI files do not store timing. Auto uses 30 Hz for UM1-UM3 and 15 Hz for UM4/Universe",
        items=(
            ('AUTO', "Auto from Model", "UM1-UM3: 30 Hz; UM4 and Universe 1-3: 15 Hz"),
            ('FPS15', "15 Hz", "Force 15 samples per second"),
            ('FPS30', "30 Hz", "Force 30 samples per second"),
            ('CUSTOM', "Custom", "Use the manual sample-rate value"),
        ),
        default='AUTO',
    )
    fps: FloatProperty(
        name="Custom Sample Rate",
        description="Used only when ANI Sample Rate is Custom",
        default=30.0,
        min=1.0,
        max=240.0,
    )
    timeline_mode: EnumProperty(
        name="Timeline FPS",
        description="Choose Blender's timeline rate while preserving the animation's real duration",
        items=(
            ('FPS30', "30 FPS Timeline", "Use a 30 FPS scene; 15 Hz ANI samples are keyed every two frames"),
            ('SOURCE', "Match ANI Sample Rate", "Set the scene to 15 or 30 FPS and key every frame"),
            ('KEEP', "Keep Current Scene FPS", "Keep the current scene FPS and space keys proportionally"),
        ),
        default='FPS30',
    )
    start_frame: IntProperty(name="Start Frame", default=1, min=-100000)
    omit_loop_frame: BoolProperty(
        name="Omit Repeated Final Frame",
        description="The game treats the final frame as the repeated loop frame",
        default=True,
    )
    quaternion_order: EnumProperty(
        name="Quaternion Order",
        items=(
            ('XYZW', "X Y Z W", "Order used by retail Ultramix and Universe ANI files"),
            ('WXYZ', "W X Y Z", "Diagnostic alternate order"),
        ),
        default='XYZW',
    )
    use_model_scale: BoolProperty(
        name="Use Imported Model Scale",
        description="Use the scale stored on the selected DDM armature",
        default=True,
    )
    scale: FloatProperty(
        name="Manual Scale",
        description="Used only when Use Imported Model Scale is disabled",
        default=0.1,
        min=0.000001,
        soft_max=10.0,
    )

    def draw(self, _context):
        layout = self.layout
        layout.prop(self, "sample_rate_mode")
        if self.sample_rate_mode == 'CUSTOM':
            layout.prop(self, "fps")
        layout.prop(self, "timeline_mode")
        layout.prop(self, "start_frame")
        layout.prop(self, "omit_loop_frame")
        layout.prop(self, "quaternion_order")
        layout.prop(self, "use_model_scale")
        if not self.use_model_scale:
            layout.prop(self, "scale")

    @classmethod
    def poll(cls, context):
        return selected_armature(context) is not None

    def execute(self, context):
        armature = selected_armature(context)
        if armature is None:
            self.report({'ERROR'}, "Select an imported DDR Ultramix / Universe armature or its mesh")
            return {'CANCELLED'}
        if armature.get("ddrum_bind_space") != "ddm_global__ani_global_hierarchy_v3_palette":
            self.report({'ERROR'}, "This armature was created by an older importer. Reimport the DDM with HMX Series v3.0 or v3.1 before importing ANI.")
            return {'CANCELLED'}
        for pose_bone in armature.pose.bones:
            pose_bone.rotation_mode = 'XYZ'
        effective_scale = float(armature.get("ddrum_import_scale", armature.get("ddru3_import_scale", self.scale))) if self.use_model_scale else self.scale
        if self.sample_rate_mode == 'FPS15':
            effective_fps = 15.0
        elif self.sample_rate_mode == 'FPS30':
            effective_fps = 30.0
        elif self.sample_rate_mode == 'CUSTOM':
            effective_fps = max(1.0, float(self.fps))
        else:
            family = str(armature.get("ddrum_family", ""))
            layout_name = str(armature.get("ddrum_layout", ""))
            effective_fps = default_ani_sample_rate(family, layout_name)
        paths = _candidate_model_paths(self)
        total_matched = 0
        total_tracks = 0
        last_frames = 0
        try:
            for path in paths:
                animation, matched = import_animation(
                    context, path, armature, effective_fps, self.start_frame,
                    self.omit_loop_frame, self.quaternion_order, effective_scale,
                    self.timeline_mode,
                )
                total_matched += matched
                total_tracks += len(animation.tracks)
                last_frames = animation.frame_count
        except (FormatError, OSError, RuntimeError, ValueError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        if len(paths) == 1:
            self.report({'INFO'}, f"Imported {last_frames} samples at {effective_fps:g} Hz on a {context.scene.render.fps / max(context.scene.render.fps_base, 1.0e-8):g} FPS timeline; matched {total_matched}/{total_tracks} tracks")
        else:
            self.report({'INFO'}, f"Created {len(paths)} actions; matched {total_matched}/{total_tracks} tracks")
        return {'FINISHED'}


def menu_model(self, _context):
    self.layout.operator(DDRHMX_OT_import_ddm.bl_idname, text="DDR HMX Series v3.1 Model: Ultramix + Universe (.ddm)")


def menu_animation(self, _context):
    self.layout.operator(DDRHMX_OT_import_ani.bl_idname, text="DDR HMX Series v3.1 Animation: Auto 15/30 Hz (.ani)")


CLASSES = (DDRHMX_OT_import_ddm, DDRHMX_OT_import_ani)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.TOPBAR_MT_file_import.append(menu_model)
    bpy.types.TOPBAR_MT_file_import.append(menu_animation)


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(menu_animation)
    bpy.types.TOPBAR_MT_file_import.remove(menu_model)
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
