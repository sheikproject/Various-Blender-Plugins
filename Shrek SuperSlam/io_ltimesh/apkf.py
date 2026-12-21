"""Blender import support for Treyarch APKF MESH/SKEL models.

This is a separate asset family.  It does not rename, wrap or modify any PC
LTIMESH operator, and it does not pretend object.mesh.apk is a GCNM file merely
because both titles run on GameCube.
"""
from __future__ import annotations

import math
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import bpy
from bpy.props import BoolProperty, StringProperty
from bpy_extras.io_utils import ImportHelper
from mathutils import Matrix, Vector

from . import gamecube as _gc_texture
from .apkf_dol import APKFMaterial, APKFModel, APKFSubmesh, parse_apkf_model, primitive_triangles


_ROT = math.radians(90.0)
_GAME_TO_BLENDER_BONE_BASIS = Matrix((
    (0.0, 1.0, 0.0, 0.0),
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, -1.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
))


def _clean_upload_suffix(stem: str) -> str:
    return re.sub(r"\(\d+\)$", "", stem).strip()


def _find_texpack(source_path: str) -> str:
    source = Path(source_path)
    folder = source.parent
    clean = _clean_upload_suffix(source.stem)
    logical = clean[:-5] if clean.casefold().endswith(".mesh") else clean
    candidates = [
        folder / f"{logical}.texpack.apk",
        folder / "object.texpack.apk",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    names = [logical, "object"]
    for name in names:
        pattern = re.compile(r"^" + re.escape(name) + r"\.texpack(?:\(\d+\))?\.apk$", re.I)
        matches = sorted((p for p in folder.iterdir() if p.is_file() and pattern.match(p.name)), key=lambda p: p.name.casefold())
        if matches:
            return str(matches[0])
    return ""


def _texture_names(raw: bytes, count: int, first_gcnt: int) -> List[str]:
    names: List[Tuple[int, str]] = []
    for match in re.finditer(rb"[A-Za-z0-9_./|:-]{3,63}\x00", raw[:first_gcnt]):
        text = match.group()[:-1].decode("ascii", "ignore")
        folded = text.casefold()
        if folded in {"apkf", "image", "data", "gcnt", "mat", "mesh", "skel"}:
            continue
        if "treyarchgct" in folded or folded.startswith("players_") or folded == "shrekskin":
            continue
        if any(token in folded for token in ("_clr", "_color", "_diff", "_body", "_head", "texture")):
            names.append((match.start(), text))
    ordered = []
    for _offset, name in sorted(names):
        if name.casefold() not in {item.casefold() for item in ordered}:
            ordered.append(name)
    if len(ordered) < count:
        # APKF texture packs put their string table before the image blocks.  If
        # a title uses names without the usual suffixes, use remaining compact
        # identifiers rather than forcing a manual texture-import workflow.
        for match in re.finditer(rb"[A-Za-z][A-Za-z0-9_]{2,47}\x00", raw[:first_gcnt]):
            name = match.group()[:-1].decode("ascii", "ignore")
            if name.casefold() in {item.casefold() for item in ordered}:
                continue
            if name.casefold() in {"image", "data", "shrekskin"}:
                continue
            ordered.append(name)
            if len(ordered) >= count:
                break
    return (ordered + [f"texture_{index:02d}" for index in range(count)])[:count]


def _read_texpack(path: str) -> List[_gc_texture._Texture]:
    raw = Path(path).read_bytes()
    if len(raw) < 0x20 or raw[:4] != b"APKF":
        raise ValueError("Matching texture pack is not an APKF archive")
    offsets = [match.start() for match in re.finditer(b"GCNT", raw)]
    if not offsets:
        raise ValueError("APKF texture pack contains no GCNT images")
    names = _texture_names(raw, len(offsets), offsets[0])
    textures: List[_gc_texture._Texture] = []
    for index, offset in enumerate(offsets):
        end = offsets[index + 1] if index + 1 < len(offsets) else len(raw)
        textures.append(_gc_texture._decode_gcnt(raw[offset:end], names[index]))
    return textures


def _image(texture: _gc_texture._Texture, source: str) -> bpy.types.Image:
    image = _gc_texture._blender_image(texture, source)
    image["superslam_apkf_texture_name"] = texture.name
    image["superslam_apkf_texpack"] = os.path.abspath(source)
    return image


def _material_texture(material: APKFMaterial, textures: List[_gc_texture._Texture]) -> Optional[_gc_texture._Texture]:
    if not textures:
        return None
    return textures[min(max(0, material.index), len(textures) - 1)]


def _create_material(material_def: APKFMaterial, textures: List[_gc_texture._Texture],
                     texpack_path: str, image_cache: Dict[str, bpy.types.Image]) -> bpy.types.Material:
    texture = _material_texture(material_def, textures)
    display_name = texture.name if texture else f"material_{material_def.index:02d}"
    name = f"APKF::{display_name}"
    material = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    material.use_nodes = True
    material["superslam_apkf_material_name"] = display_name
    material["superslam_apkf_material_path"] = material_def.name
    material["superslam_apkf_shader"] = material_def.shader
    material["superslam_apkf_texpack"] = os.path.abspath(texpack_path) if texpack_path else ""
    material["ltimesh_material_name"] = display_name
    material["ltimesh_shader"] = material_def.shader
    material["ltimesh_texpack_source"] = os.path.abspath(texpack_path) if texpack_path else ""
    material["ltimesh_tex_0"] = texture.name if texture else ""
    for slot in range(1, 8):
        material[f"ltimesh_tex_{slot}"] = ""

    nodes = material.node_tree.nodes
    links = material.node_tree.links
    nodes.clear()
    output = nodes.new("ShaderNodeOutputMaterial")
    shader = nodes.new("ShaderNodeBsdfPrincipled")
    shader.location = (360, 0)
    output.location = (650, 0)
    links.new(shader.outputs["BSDF"], output.inputs["Surface"])
    shader.inputs["Roughness"].default_value = 0.55
    if texture is not None:
        key = texture.name.casefold()
        image = image_cache.get(key)
        if image is None:
            image = _image(texture, texpack_path)
            image_cache[key] = image
        node = nodes.new("ShaderNodeTexImage")
        node.image = image
        node.name = "APKF_Texture_0"
        node.label = texture.name
        node.location = (-420, 120)
        if str(material_def.shader).casefold() == "shrekskin" and texture.has_alpha:
            mix = nodes.new("ShaderNodeMixRGB")
            mix.blend_type = "MIX"
            mix.label = "ShrekSkin colour mask (opaque)"
            mix.location = (80, 70)
            mix.inputs[1].default_value = (1.0, 1.0, 1.0, 1.0)
            links.new(node.outputs["Alpha"], mix.inputs[0])
            links.new(node.outputs["Color"], mix.inputs[2])
            links.new(mix.outputs["Color"], shader.inputs["Base Color"])
        else:
            links.new(node.outputs["Color"], shader.inputs["Base Color"])
    else:
        shader.inputs["Base Color"].default_value = (0.55, 0.42, 0.32, 1.0)
    try:
        material.blend_method = "OPAQUE"
    except Exception:
        pass
    return material


def rebuild_material_preview(material: bpy.types.Material) -> bool:
    if not material or not material.get("superslam_apkf_material_name", ""):
        return False
    texpack = str(material.get("superslam_apkf_texpack", "") or "")
    try:
        textures = _read_texpack(texpack) if texpack and os.path.isfile(texpack) else []
    except Exception:
        textures = []
    name = str(material.get("superslam_apkf_material_path", material.name) or material.name)
    shader = str(material.get("ltimesh_shader", material.get("superslam_apkf_shader", "")) or "")
    texture_name = str(material.get("ltimesh_tex_0", "") or "")
    if texture_name and textures:
        textures.sort(key=lambda item: 0 if item.name.casefold() == texture_name.casefold() else 1)
    definition = APKFMaterial(0, 0, name, shader)
    _create_material(definition, textures, texpack, {})
    return True


def _row_bind_to_blender(values: Tuple[float, ...]) -> Matrix:
    return Matrix((values[0:4], values[4:8], values[8:12], values[12:16])).transposed()


def _bone_length(index: int, matrices: List[Matrix], parents: List[int]) -> float:
    head = matrices[index].translation
    children = [child for child, parent in enumerate(parents) if parent == index]
    if children:
        distances = [(matrices[child].translation - head).length for child in children]
        positive = [value for value in distances if value > 1.0e-5]
        if positive:
            return max(0.008, min(0.18, min(positive)))
    if parents[index] >= 0:
        distance = (head - matrices[parents[index]].translation).length
        if distance > 1.0e-5:
            return max(0.008, min(0.12, distance * 0.45))
    return 0.025


def _build_armature(collection: bpy.types.Collection, model: APKFModel,
                    texpack_path: str) -> bpy.types.Object:
    data = bpy.data.armatures.new(f"{model.mesh_name}_APKF_Armature")
    obj = bpy.data.objects.new(data.name, data)
    collection.objects.link(obj)
    obj.rotation_euler[0] = _ROT
    obj.show_in_front = True
    data.display_type = "STICK"
    obj["superslam_apkf_source"] = model.source_path
    obj["superslam_apkf_texpack"] = os.path.abspath(texpack_path) if texpack_path else ""
    obj["superslam_apkf_dol"] = model.dol_path
    obj["superslam_apkf_loader"] = f"0x{model.loader_address:08X}"

    matrices = [_row_bind_to_blender(bone.bind_row) for bone in model.bones]
    parents = [bone.parent for bone in model.bones]
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    edit_bones = []
    for bone, matrix in zip(model.bones, matrices):
        edit = data.edit_bones.new(bone.name)
        edit.matrix = matrix @ _GAME_TO_BLENDER_BONE_BASIS
        edit.length = _bone_length(bone.index, matrices, parents)
        edit.use_connect = False
        edit_bones.append(edit)
    for bone in model.bones:
        if 0 <= bone.parent < len(edit_bones):
            edit_bones[bone.index].parent = edit_bones[bone.parent]
            edit_bones[bone.index].use_connect = False
    bpy.ops.object.mode_set(mode="OBJECT")
    data.pose_position = "REST"
    for bone in model.bones:
        blender_bone = data.bones[bone.index]
        blender_bone["superslam_apkf_matrix_index"] = bone.index
        blender_bone["superslam_apkf_parent_index"] = bone.parent
        blender_bone["superslam_apkf_inverse_bind"] = list(bone.inverse_bind_row)
        blender_bone["superslam_apkf_bind"] = list(bone.bind_row)
    return obj


def _build_mesh(submesh: APKFSubmesh, collection: bpy.types.Collection,
                material: bpy.types.Material, armature: bpy.types.Object,
                model: APKFModel, texpack_path: str) -> bpy.types.Object:
    corner_map: Dict[Tuple[int, int, int], int] = {}
    vertices: List[Tuple[float, float, float]] = []
    normals: List[Tuple[float, float, float]] = []
    uvs: List[Tuple[float, float]] = []
    source_positions: List[int] = []
    faces: List[Tuple[int, int, int]] = []

    def corner_index(corner: Tuple[int, int, int]) -> int:
        found = corner_map.get(corner)
        if found is not None:
            return found
        p_index, n_index, uv_index = corner
        position = submesh.positions[p_index]
        normal = Vector(submesh.normals[n_index])
        if normal.length_squared > 1.0e-12:
            normal.normalize()
        uv = submesh.uvs[uv_index] if uv_index < len(submesh.uvs) else (0.0, 0.0)
        result = len(vertices)
        corner_map[corner] = result
        vertices.append(tuple(position))
        normals.append(tuple(normal))
        # APKF strip winding is reversed below; its stored normals already point
        # outward for that Blender winding, so do not negate them a second time.
        # GCNT rows are already converted to Blender's image orientation.
        # APKF/GX UV V therefore needs the same single flip as GCNM.
        uvs.append((float(uv[0]), 1.0 - float(uv[1])))
        source_positions.append(p_index)
        return result

    for primitive in submesh.primitives:
        for triangle in primitive_triangles(primitive):
            indices = tuple(corner_index(corner) for corner in triangle)
            if len(set(indices)) == 3:
                faces.append((indices[0], indices[2], indices[1]))
    if not faces:
        raise ValueError(f"{submesh.mesh_name}[{submesh.index}] contains no supported GX triangles")

    mesh = bpy.data.meshes.new(f"{submesh.mesh_name}_{submesh.index:02d}_APKF")
    mesh.from_pydata(vertices, [], faces)
    mesh.materials.append(material)
    uv_layer = mesh.uv_layers.new(name="UVMap")
    for polygon in mesh.polygons:
        polygon.use_smooth = True
        for loop_index in polygon.loop_indices:
            vertex_index = mesh.loops[loop_index].vertex_index
            uv_layer.data[loop_index].uv = uvs[vertex_index]
    try:
        if hasattr(mesh, "normals_split_custom_set_from_vertices"):
            mesh.normals_split_custom_set_from_vertices(normals)
    except Exception as exc:
        print(f"[superslam-apkf] custom normals skipped: {exc}")
    mesh.validate(clean_customdata=False)
    mesh.update()

    obj = bpy.data.objects.new(f"{submesh.mesh_name}_{material.name}_{submesh.index:02d}", mesh)
    collection.objects.link(obj)
    obj["superslam_apkf_source"] = model.source_path
    obj["superslam_apkf_texpack"] = os.path.abspath(texpack_path) if texpack_path else ""
    obj["superslam_apkf_dol"] = model.dol_path
    obj["superslam_apkf_submesh_index"] = submesh.index
    obj["superslam_apkf_record_offset"] = submesh.record_offset
    obj["superslam_apkf_triangle_count"] = len(faces)
    obj["superslam_apkf_source_vertex_count"] = len(submesh.positions)

    bone_names = [bone.name for bone in model.bones]
    groups: Dict[int, bpy.types.VertexGroup] = {}
    for blender_vertex, source_vertex in enumerate(source_positions):
        for bone_index, weight in submesh.weights[source_vertex]:
            group = groups.get(bone_index)
            if group is None:
                group = obj.vertex_groups.new(name=bone_names[bone_index])
                groups[bone_index] = group
            group.add([blender_vertex], float(weight), "REPLACE")
    modifier = obj.modifiers.new(name="APKF Armature", type="ARMATURE")
    modifier.object = armature
    modifier.use_vertex_groups = True
    obj.parent = armature
    obj.matrix_parent_inverse.identity()
    return obj


def import_apkf(context: bpy.types.Context, path: str, auto_textures: bool = True,
                build_skeleton: bool = True):
    model = parse_apkf_model(path)
    texpack_path = _find_texpack(path) if auto_textures else ""
    textures = _read_texpack(texpack_path) if texpack_path else []
    asset_name = _clean_upload_suffix(Path(path).stem).replace(".mesh", "") or "APKF"
    collection = bpy.data.collections.new(f"{asset_name}_APKF")
    context.collection.children.link(collection)
    collection["superslam_apkf_source"] = model.source_path
    collection["superslam_apkf_texpack"] = os.path.abspath(texpack_path) if texpack_path else ""
    collection["superslam_apkf_dol"] = model.dol_path
    collection["superslam_apkf_version"] = model.version

    armature = _build_armature(collection, model, texpack_path) if build_skeleton else None
    if armature is None:
        raise ValueError("APKF character models require their published SKEL armature")
    image_cache: Dict[str, bpy.types.Image] = {}
    blender_materials: Dict[int, bpy.types.Material] = {
        definition.index: _create_material(definition, textures, texpack_path, image_cache)
        for definition in model.materials
    }
    created = []
    for submesh in model.submeshes:
        material = blender_materials[submesh.material_index]
        created.append(_build_mesh(submesh, collection, material, armature, model, texpack_path))

    for obj in context.selected_objects:
        obj.select_set(False)
    armature.select_set(True)
    context.view_layer.objects.active = armature
    triangle_count = sum(int(obj.get("superslam_apkf_triangle_count", 0)) for obj in created)
    return len(created), armature, texpack_path, model.dol_path, len(textures), triangle_count


def _property_from_context(context: bpy.types.Context, key: str) -> str:
    obj = getattr(context, "object", None)
    visited = set()
    while obj is not None and id(obj) not in visited:
        visited.add(id(obj))
        value = str(obj.get(key, "") or "")
        if value:
            return value
        obj = getattr(obj, "parent", None)
    active = getattr(context, "object", None)
    for collection in getattr(active, "users_collection", ()) if active else ():
        value = str(collection.get(key, "") or "")
        if value:
            return value
    return ""


def source_from_context(context: bpy.types.Context) -> str:
    return _property_from_context(context, "superslam_apkf_source")


def texpack_from_context(context: bpy.types.Context) -> str:
    return _property_from_context(context, "superslam_apkf_texpack")


def draw_texture_panel(layout, context: bpy.types.Context) -> bool:
    texpack = texpack_from_context(context)
    if not texpack:
        return False
    try:
        textures = _read_texpack(texpack)
    except Exception as exc:
        layout.label(text=f"APKF TexPack unreadable: {exc}", icon="ERROR")
        return True
    layout.label(text=os.path.basename(texpack), icon="TEXTURE")
    layout.label(text=f"{len(textures)} APKF GCNT texture(s)")
    box = layout.box()
    for texture in textures:
        row = box.row(align=True)
        row.label(text=texture.name, icon="IMAGE_DATA")
        row.label(text=f"{texture.width}×{texture.height}")
    return True


class SUPERSLAM_OT_ImportAPKF(bpy.types.Operator, ImportHelper):
    """Import object.mesh.apk through the matching DOL's native APKF loader."""

    bl_idname = "import_mesh.superslam_apkf"
    bl_label = "Import APKF Model"
    bl_options = {"UNDO"}
    filename_ext = ".apk"
    filter_glob: StringProperty(default="*.apk", options={"HIDDEN"})
    auto_textures: BoolProperty(
        name="Auto-load matching TexPack",
        default=True,
        description="Automatically decode object.texpack.apk and its GCNT textures",
    )
    build_skeleton: BoolProperty(
        name="Build APKF skeleton",
        default=True,
        description="Build the native SKEL v2 armature and four-weight skin groups",
    )

    def execute(self, context):
        try:
            count, armature, texpack, dol, texture_count, triangle_count = import_apkf(
                context, self.filepath, self.auto_textures, self.build_skeleton
            )
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        message = (
            f"Imported {count} APKF submesh(es), {triangle_count} triangles, "
            f"{len(armature.data.bones)} bones"
        )
        if texpack:
            message += f"; {texture_count} texture(s) from {os.path.basename(texpack)}"
        message += f"; relocated by {os.path.basename(dol)}"
        self.report({"INFO"}, message)
        return {"FINISHED"}


class SUPERSLAM_PT_APKF(bpy.types.Panel):
    bl_label = "APKF Models"
    bl_idname = "SUPERSLAM_PT_apkf"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "SuperSlam"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        layout.operator(SUPERSLAM_OT_ImportAPKF.bl_idname, icon="IMPORT")
        box = layout.box()
        box.label(text="Separate APKF MESH/SKEL v2 importer", icon="INFO")
        box.label(text="Uses the matching DOL's native 0x802816C8 fixup.")
        source = source_from_context(context)
        if source:
            box.label(text=os.path.basename(source), icon="MESH_DATA")
            texpack = texpack_from_context(context)
            box.label(text=os.path.basename(texpack) if texpack else "No matching APKF TexPack", icon="TEXTURE")
            dol = _property_from_context(context, "superslam_apkf_dol")
            if dol:
                box.label(text=os.path.basename(dol), icon="CHECKMARK")
        layout.label(text="APKF Havok animation import is not enabled yet.", icon="INFO")


CLASSES = (
    SUPERSLAM_OT_ImportAPKF,
    SUPERSLAM_PT_APKF,
)
