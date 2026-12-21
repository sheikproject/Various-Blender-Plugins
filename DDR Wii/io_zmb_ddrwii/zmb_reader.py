import os
"""
zmb_reader.py  –  Build Blender scene objects from a parsed ZMB file.

Coordinate convention
---------------------
ZMB / GC / Wii uses Y-up.  Blender uses Z-up.
We bake (X, Y, Z)_zmb → (X, −Z, Y)_blender into vertex positions and
bone world-positions so neither the mesh object nor the armature needs
any object-level rotation applied.
"""

import math
import json
import bpy
import mathutils

from . import zmb_format as zmb
from . import zmb_material
from . import zmb_tpl


# ─────────────────────────────────────────────────────────────────────────────
# Public entry point
# ─────────────────────────────────────────────────────────────────────────────

def load(context, filepath: str, *,
         import_skeleton: bool = True,
         import_all_submeshes: bool = True,
         force_stage: bool = False,
         load_textures: bool = True,
         tpl_path: str = "",
         shading_style: str = "GAME"):

    with open(filepath, "rb") as fh:
        raw = fh.read()

    zmb_file = zmb.parse(raw, force_stage=force_stage)
    _source_path = os.path.abspath(filepath)
    zmb_file.source_path = _source_path   # make it available to armature builders
    zmb_file.import_options = {
        "load_textures": bool(load_textures),
        "tpl_path": bpy.path.abspath(tpl_path) if tpl_path else "",
        "shading_style": shading_style,
    }

    # ── Create a dedicated collection for this ZMB file ───────────────────────
    model_name = os.path.splitext(os.path.basename(filepath))[0]
    collection = bpy.data.collections.new(model_name)
    bpy.context.scene.collection.children.link(collection)

    arm_obj        = None
    bone_names     = []
    bone_world_pos = {}   # bone_name → (wx, wy, wz) in ZMB Y-up space

    if import_skeleton:
        if zmb_file.is_stage and (zmb_file.bones or zmb_file.mesh_nodes):
            # Stage resources may contain non-drawing helper nodes as well as
            # mesh nodes.  Both participate in the ZAB hierarchy.
            arm_obj, bone_names, bone_world_pos = _build_stage_armature(
                context, zmb_file, collection)
        elif zmb_file.bones:
            arm_obj, bone_names, bone_world_pos = _build_armature(
                context, zmb_file, collection)
        elif zmb_file.mesh_nodes:
            # Bone-less CHARACTER files (e.g. a head-only ZMB).
            arm_obj, bone_names, bone_world_pos = _build_single_bone_armature(
                context, zmb_file, collection)
    # Store source path on armature regardless of which builder was used
    if arm_obj is not None:
        arm_obj["zmb_source_path"] = _source_path
        arm_obj["zmb_is_stage"] = bool(zmb_file.is_stage)
        if zmb_file.texture_table is not None:
            arm_obj["zmb_texture_encoding"] = zmb_file.texture_table.encoding
            arm_obj["zmb_texture_count"] = zmb_file.texture_table.count
            arm_obj["zmb_texture_runtime_count"] = zmb_file.texture_table.runtime_count
            arm_obj["zmb_dynamic_texture_count"] = zmb_file.texture_table.dynamic_count
            arm_obj["zmb_texture_names_json"] = json.dumps(
                zmb_file.texture_table.names, separators=(",", ":"))
            slots = getattr(arm_obj, "ddrwii_tex_slots", None)
            if slots is not None:
                slots.clear()
                for texture_name in zmb_file.texture_table.names:
                    item = slots.add()
                    item.tex_name = texture_name
        if zmb_file.material_table is not None:
            arm_obj["zmb_material_version"] = zmb_file.material_table.version
            arm_obj["zmb_material_stride"] = zmb_file.material_table.stride

    node_world_mats = _compute_node_world_mats(zmb_file)

    for mesh_node in zmb_file.mesh_nodes:
        submeshes = mesh_node.submeshes
        if not import_all_submeshes:
            submeshes = submeshes[:1]
        mesh_world_matrix = node_world_mats.get(mesh_node.node_idx, _IDENT)
        for si, submesh in enumerate(submeshes):
            name = f"{mesh_node.name}_mat{submesh.material_index}_sm{si}"
            _build_mesh_object(context, name, submesh, zmb_file,
                               arm_obj, bone_names, bone_world_pos, collection,
                               zmb_source_path=_source_path,
                               mesh_world_matrix=mesh_world_matrix,
                               attachment_bone=(mesh_node.name if zmb_file.is_stage else None),
                               mesh_node=mesh_node,
                               submesh_index=si)


# ─────────────────────────────────────────────────────────────────────────────
# Coordinate helpers
# ─────────────────────────────────────────────────────────────────────────────

def _to_bl(x, y, z):
    """ZMB Y-up → Blender Z-up: (X, Y, Z) → (X, −Z, Y)."""
    return (x, -z, y)


# ─────────────────────────────────────────────────────────────────────────────
# Matrix helpers  (ZMB / GX row-vector convention)
# ─────────────────────────────────────────────────────────────────────────────

def _row_mul(A, B):
    """
    Row-vector matrix product for flat 16-float row-major matrices.
    Chain: world = local @ parent_world
    """
    C = [0.0] * 16
    for i in range(4):
        for j in range(4):
            for k in range(4):
                C[i*4+j] += A[i*4+k] * B[k*4+j]
    return C


_IDENT = [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]


def _compute_node_world_mats(zmb_file):
    """Return raw node-index -> world matrix for bones and mesh nodes."""
    by_node = {}
    parent_by_node = {}
    for b in zmb_file.bones:
        if b.node_idx >= 0:
            by_node[b.node_idx] = b.local_matrix
            parent_by_node[b.node_idx] = b.parent_node_idx
    for mn in zmb_file.mesh_nodes:
        if mn.node_idx >= 0:
            by_node[mn.node_idx] = mn.local_matrix
            parent_by_node[mn.node_idx] = mn.parent_node_idx

    world = {}

    def calc(node_idx):
        if node_idx in world:
            return world[node_idx]
        local = by_node.get(node_idx, _IDENT)
        parent = parent_by_node.get(node_idx, -1)
        parent_world = calc(parent) if parent in by_node and parent != node_idx else _IDENT
        world[node_idx] = _row_mul(local, parent_world)
        return world[node_idx]

    for node_idx in list(by_node):
        calc(node_idx)
    return world


def _row_to_blender_matrix(matrix):
    """Convert a ZMB row-vector 4x4 matrix into Blender column-vector space."""
    source_column = mathutils.Matrix((
        (matrix[0], matrix[4], matrix[8],  matrix[12]),
        (matrix[1], matrix[5], matrix[9],  matrix[13]),
        (matrix[2], matrix[6], matrix[10], matrix[14]),
        (matrix[3], matrix[7], matrix[11], matrix[15]),
    ))
    axis = mathutils.Matrix((
        (1.0, 0.0,  0.0, 0.0),
        (0.0, 0.0, -1.0, 0.0),
        (0.0, 1.0,  0.0, 0.0),
        (0.0, 0.0,  0.0, 1.0),
    ))
    return axis @ source_column @ axis.inverted_safe()


def _apply_zmb_matrix_point(v, m):
    x, y, z = v
    return (
        x * m[0] + y * m[4] + z * m[8]  + m[12],
        x * m[1] + y * m[5] + z * m[9]  + m[13],
        x * m[2] + y * m[6] + z * m[10] + m[14],
    )


def _apply_zmb_matrix_vector(v, m):
    x, y, z = v
    return (
        x * m[0] + y * m[4] + z * m[8],
        x * m[1] + y * m[5] + z * m[9],
        x * m[2] + y * m[6] + z * m[10],
    )


# ─────────────────────────────────────────────────────────────────────────────
# Armature builder
# ─────────────────────────────────────────────────────────────────────────────

_BONE_LEN = 0.05


def _mat_to_quat(wm):
    """Extract unit quaternion (w,x,y,z) from ZMB row-vector 4×4 world matrix."""
    import math as _math
    tr = wm[0] + wm[5] + wm[10]
    if tr > 0:
        s = 0.5 / _math.sqrt(tr + 1.0)
        w = 0.25 / s
        x = (wm[9]  - wm[6])  * s
        y = (wm[2]  - wm[8])  * s
        z = (wm[4]  - wm[1])  * s
    elif wm[0] > wm[5] and wm[0] > wm[10]:
        s = 2.0 * _math.sqrt(1.0 + wm[0] - wm[5] - wm[10])
        w = (wm[9]  - wm[6])  / s; x = 0.25 * s
        y = (wm[1]  + wm[4])  / s; z = (wm[2]  + wm[8])  / s
    elif wm[5] > wm[10]:
        s = 2.0 * _math.sqrt(1.0 + wm[5] - wm[0] - wm[10])
        w = (wm[2]  - wm[8])  / s; x = (wm[1]  + wm[4])  / s
        y = 0.25 * s;              z = (wm[6]  + wm[9])  / s
    else:
        s = 2.0 * _math.sqrt(1.0 + wm[10] - wm[0] - wm[5])
        w = (wm[4]  - wm[1])  / s; x = (wm[2]  + wm[8])  / s
        y = (wm[6]  + wm[9])  / s; z = 0.25 * s
    return (w, x, y, z)


def _build_single_bone_armature(context, zmb_file, collection):
    """Create a one-bone armature for bone-less mesh files (e.g. EMI_HEAD.zmb).
    The bone is named after the first mesh node (e.g. 'emi_head') so it matches
    the body skeleton's corresponding bone for easy parenting.
    """
    all_verts = []
    for mn in zmb_file.mesh_nodes:
        for sm in mn.submeshes:
            all_verts.extend(_to_bl(*v) for v in sm.vertices)

    if all_verts:
        cx = sum(v[0] for v in all_verts) / len(all_verts)
        cy = sum(v[1] for v in all_verts) / len(all_verts)
        cz = sum(v[2] for v in all_verts) / len(all_verts)
    else:
        cx = cy = cz = 0.0

    # Name the bone after the mesh node (e.g. 'emi_head' from EMI_HEAD.zmb)
    bone_name = zmb_file.mesh_nodes[0].name if zmb_file.mesh_nodes else "Head"
    arm_name  = f"ZMB_{bone_name}_Armature"

    arm_data = bpy.data.armatures.new(arm_name)
    arm_obj  = bpy.data.objects.new(arm_name, arm_data)
    collection.objects.link(arm_obj)

    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    eb = arm_data.edit_bones.new(bone_name)
    center = mathutils.Vector((cx, cy, cz))
    eb.head = center
    eb.tail = center + mathutils.Vector((0.0, 0.0, _BONE_LEN * 4))

    bpy.ops.object.mode_set(mode="OBJECT")
    bone_names     = [bone_name]
    bone_world_pos = {bone_name: (cx, cz, cy)}
    return arm_obj, bone_names, bone_world_pos


def _build_stage_armature(context, zmb_file, collection):
    """Create one rigid-animation bone for every declared stage node.

    CzanModel stores helper nodes and drawing nodes in the same 0xA0-byte array.
    ZAB channels are allowed to target either kind, so dropping non-mesh helpers
    breaks the hierarchy even when the visible geometry appears to import.
    """
    arm_data = bpy.data.armatures.new("ZMB_Stage_Armature")
    arm_obj = bpy.data.objects.new("ZMB_Stage_Armature", arm_data)
    collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    nodes = sorted(
        [n for n in (list(zmb_file.bones) + list(zmb_file.mesh_nodes))
         if getattr(n, "node_idx", -1) >= 0],
        key=lambda n: n.node_idx,
    )
    world_rows = _compute_node_world_mats(zmb_file)
    created = {}
    node_name_by_index = {}
    bone_world_pos = {}

    for node in nodes:
        # Blender requires unique bone names.  Preserve the exact source name in
        # metadata if Blender has to append a suffix.
        eb = arm_data.edit_bones.new(node.name)
        world_bl = _row_to_blender_matrix(world_rows.get(node.node_idx, _IDENT))
        head = world_bl.translation
        direction = world_bl.to_3x3() @ mathutils.Vector((0.0, 1.0, 0.0))
        if direction.length_squared < 1.0e-12:
            direction = mathutils.Vector((0.0, 0.0, 1.0))
        direction.normalize()
        eb.head = head
        eb.tail = head + direction * _BONE_LEN
        roll_axis = world_bl.to_3x3() @ mathutils.Vector((0.0, 0.0, 1.0))
        if roll_axis.length_squared > 1.0e-12:
            try:
                eb.align_roll(roll_axis.normalized())
            except Exception:
                pass
        created[node.node_idx] = eb
        node_name_by_index[node.node_idx] = eb.name
        bone_world_pos[eb.name] = (
            world_rows.get(node.node_idx, _IDENT)[12],
            world_rows.get(node.node_idx, _IDENT)[13],
            world_rows.get(node.node_idx, _IDENT)[14],
        )

    for node in nodes:
        eb = created.get(node.node_idx)
        parent = created.get(getattr(node, "parent_node_idx", -1))
        if eb is not None and parent is not None and parent != eb:
            eb.parent = parent
            eb.use_connect = False

    bpy.ops.object.mode_set(mode="OBJECT")

    node_meta = {}
    for node in nodes:
        bone_name = node_name_by_index.get(node.node_idx)
        if not bone_name or bone_name not in arm_data.bones:
            continue
        bone = arm_data.bones[bone_name]
        bone["zmb_source_name"] = node.name
        bone["zmb_node_index"] = int(node.node_idx)
        bone["zmb_parent_node_index"] = int(getattr(node, "parent_node_idx", -1))
        bone["zmb_local_matrix_json"] = json.dumps(list(node.local_matrix), separators=(",", ":"))
        bone["zmb_world_matrix_json"] = json.dumps(
            list(world_rows.get(node.node_idx, _IDENT)), separators=(",", ":"))
        node_meta[str(node.node_idx)] = {
            "name": node.name,
            "blender_bone": bone_name,
            "parent": int(getattr(node, "parent_node_idx", -1)),
            "local": list(node.local_matrix),
            "world": list(world_rows.get(node.node_idx, _IDENT)),
            "is_mesh": hasattr(node, "submeshes"),
        }
    arm_obj["zmb_stage_nodes_json"] = json.dumps(node_meta, separators=(",", ":"))
    arm_obj["zmb_is_stage"] = True
    return arm_obj, list(node_name_by_index.values()), bone_world_pos


def _build_armature(context, zmb_file, collection):
    arm_data = bpy.data.armatures.new("ZMB_Armature")
    arm_obj  = bpy.data.objects.new("ZMB_Armature", arm_data)
    collection.objects.link(arm_obj)

    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    eb_list = arm_data.edit_bones

    bones      = zmb_file.bones
    n          = len(bones)
    bone_names = [b.name for b in bones]

    # Compute world matrices by chaining local matrices.
    # ZMB row-vector: world_mat = local_mat @ parent_world_mat
    world_mats = [None] * n
    for i, bone in enumerate(bones):
        p  = bone.parent_idx
        pm = world_mats[p] if (0 <= p < n and world_mats[p] is not None) else _IDENT
        world_mats[i] = _row_mul(bone.local_matrix, pm)

    # Simple bone creation: head at world position, tail pointing up.
    bone_world_pos = {}
    created = {}

    for i, bone in enumerate(bones):
        eb = eb_list.new(bone.name)
        wm = world_mats[i]
        wx, wy, wz = wm[12], wm[13], wm[14]
        bone_world_pos[bone.name] = (wx, wy, wz)

        head = mathutils.Vector(_to_bl(wx, wy, wz))
        eb.head = head
        eb.tail = head + mathutils.Vector((0.0, 0.0, _BONE_LEN))
        created[i] = eb

    # Set parent-child relationships
    for i, bone in enumerate(bones):
        p = bone.parent_idx
        if 0 <= p < n and p in created:
            created[i].parent    = created[p]
            created[i].use_connect = False

    bpy.ops.object.mode_set(mode="OBJECT")

    # Store per-bone rest quaternions (from ZMB world matrices) on the armature
    # and on each pose bone. The ZAB importer uses these to correct animation.
    import json as _json
    rest_quats = {}
    for i, bone in enumerate(bones):
        # Use LOCAL matrix (not world) for rest quaternion.
        # ZAB stores rotations relative to parent, so we correct with the
        # bone's own local_matrix rotation, not the accumulated world rotation.
        q  = _mat_to_quat(bone.local_matrix)
        rest_quats[bone.name] = list(q)
    arm_obj["zmb_rest_quats"] = _json.dumps(rest_quats)

    # Also store on each pose bone for direct per-bone access
    for bname, q in rest_quats.items():
        if bname in arm_obj.pose.bones:
            arm_obj.pose.bones[bname]["zmb_rest_quat"] = q

    # Store source path on the armature so the exporter can find it
    # even when all mesh children are Blender-native (no zmb_source_path).
    if hasattr(zmb_file, "source_path") and zmb_file.source_path:
        arm_obj["zmb_source_path"] = zmb_file.source_path

    return arm_obj, bone_names, bone_world_pos


# ─────────────────────────────────────────────────────────────────────────────
# Mesh builder
# ─────────────────────────────────────────────────────────────────────────────

def _build_mesh_object(context, name, submesh, zmb_file,
                       arm_obj, bone_names, bone_world_pos, collection,
                       zmb_source_path="", mesh_world_matrix=None,
                       attachment_bone=None, mesh_node=None,
                       submesh_index=0):

    (verts_zmb, loop_verts, face_data, loop_uvs, loop_nrms,
     loop_colors, face_flags) = zmb.build_indexed_mesh(submesh)
    if not face_data:
        return None

    if mesh_world_matrix is None:
        mesh_world_matrix = _IDENT
    verts_bl = [_to_bl(*_apply_zmb_matrix_point(v, mesh_world_matrix))
                for v in verts_zmb]
    faces_vi = [[loop_verts[fs + j] for j in range(fc)]
                for fs, fc in face_data]

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts_bl, [], faces_vi)
    mesh.update()

    if len(mesh.polygons):
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))

    # Preserve the executable-provided split normals.  The source normals are
    # local to the node, while imported stage vertices are baked to world space.
    if loop_nrms and len(loop_nrms) == len(mesh.loops):
        transformed_normals = []
        for normal in loop_nrms:
            nx, ny, nz = _apply_zmb_matrix_vector(normal, mesh_world_matrix)
            vec = mathutils.Vector(_to_bl(nx, ny, nz))
            if vec.length_squared <= 1.0e-20:
                vec = mathutils.Vector((0.0, 0.0, 1.0))
            else:
                vec.normalize()
            transformed_normals.append(tuple(vec))
        try:
            mesh.normals_split_custom_set(transformed_normals)
        except Exception:
            # Blender API revisions occasionally move custom-normal plumbing;
            # geometry remains valid even when a build cannot accept the data.
            pass

    # Batch stream p3 is the RGBA8 vertex color for stages and characters.
    # GX multiplies these raw bytes with the sRGB texture, so they are stored
    # as sRGB bytes.  Submeshes without a pool get the GX default (white).
    if len(loop_colors) != len(mesh.loops):
        loop_colors = [(1.0, 1.0, 1.0, 1.0)] * len(mesh.loops)
    flat_colors = [channel for color in loop_colors for channel in color]
    try:
        color_attr = mesh.color_attributes.new(
            name="ZMBColor", type='BYTE_COLOR', domain='CORNER')
        try:
            color_attr.data.foreach_set("color_srgb", flat_colors)
        except Exception:
            for index, color in enumerate(loop_colors):
                color_attr.data[index].color_srgb = color
    except Exception:
        try:
            color_attr = mesh.color_attributes.new(
                name="ZMBColor", type='FLOAT_COLOR', domain='CORNER')
            linear = []
            for r, g, b, a in loop_colors:
                linear += [_srgb_to_linear(r), _srgb_to_linear(g), _srgb_to_linear(b), a]
            color_attr.data.foreach_set("color", linear)
        except Exception:
            pass

    # The high 16 bits of every stage batch entry are consumed by the game and
    # vary across HP2-HP5/Winx.  Keep them per face for lossless export.
    if face_flags and len(face_flags) == len(mesh.polygons):
        try:
            flag_attr = mesh.attributes.new(
                name="zmb_batch_flags", type='INT', domain='FACE')
            for index, value in enumerate(face_flags):
                flag_attr.data[index].value = int(value)
        except Exception:
            mesh["zmb_face_flags_json"] = json.dumps(
                [int(v) for v in face_flags], separators=(",", ":"))

    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    if zmb_source_path:
        obj["zmb_source_path"] = zmb_source_path
        obj["zmb_uv_flipped"] = True

    if mesh_node is not None:
        obj["zmb_stage_node_name"] = mesh_node.name
        obj["zmb_stage_node_index"] = int(mesh_node.node_idx)
        obj["zmb_stage_parent_node_index"] = int(mesh_node.parent_node_idx)
        obj["zmb_stage_submesh_index"] = int(submesh_index)
        obj["zmb_stage_material_index"] = int(submesh.material_index)
        obj["zmb_stage_node_local_matrix_json"] = json.dumps(
            list(mesh_node.local_matrix), separators=(",", ":"))
        obj["zmb_stage_node_world_matrix_json"] = json.dumps(
            list(mesh_world_matrix), separators=(",", ":"))
        obj["zmb_stage_aabb_min_json"] = json.dumps(
            list(mesh_node.aabb_min), separators=(",", ":"))
        obj["zmb_stage_aabb_max_json"] = json.dumps(
            list(mesh_node.aabb_max), separators=(",", ":"))

    # Exact UV values, including values outside 0..1 used for tiling, are kept.
    if loop_uvs:
        uv_layer = mesh.uv_layers.new(name="UVMap")
        for li, (u, v) in enumerate(loop_uvs):
            uv_layer.data[li].uv = (float(u), 1.0 - float(v))
    loop_uvs2 = zmb.build_uv2_loops(submesh)
    has_uv2 = bool(loop_uvs2) and len(loop_uvs2) == len(mesh.loops)
    if has_uv2:
        # Second UV set (batch p5): used by child passes such as eye frames.
        uv2_layer = mesh.uv_layers.new(name="UVMap2")
        for li, (u, v) in enumerate(loop_uvs2):
            uv2_layer.data[li].uv = (float(u), 1.0 - float(v))
        # UVMap (p4) stays the render layer: it maps the base pass (the skin
        # around the eyes/mouth) into the head texture.  UVMap2 (p5) maps the
        # eye/mouth frames; make it the active layer so the UV editor shows
        # those UVs over the eye/mouth image.  Exporters pick layers by name.
        try:
            mesh.uv_layers["UVMap"].active_render = True
        except Exception:
            pass
        mesh.uv_layers.active = mesh.uv_layers["UVMap2"]

    mat = _get_or_create_material(submesh.material_index, zmb_file, name, has_uv2=has_uv2)
    try:
        from . import ui_material_passes
        ui_material_passes.populate(mat, zmb_file, submesh.material_index)
    except Exception as exc:
        print(f"[ZMB Import] pass editor data skipped: {exc}")
    if mesh_node is not None and "monitor" in mesh_node.name.lower():
        mat["zmb_video_monitor"] = True
        try:
            mat.ddrwii_video_monitor = True
        except Exception:
            pass
        obj["zmb_video_monitor"] = True
    mesh.materials.append(mat)

    if submesh.weight_table_off:
        _build_vertex_groups(obj, submesh, zmb_file.raw)
    else:
        root_bone = None
        if attachment_bone and arm_obj is not None:
            # Stage bones may have had a suffix added by Blender. Resolve the
            # exact source name stored on the data bone.
            for bone in arm_obj.data.bones:
                if bone.name == attachment_bone or bone.get("zmb_source_name", "") == attachment_bone:
                    root_bone = bone.name
                    break
        if root_bone is None and attachment_bone and attachment_bone in bone_names:
            root_bone = attachment_bone
        if root_bone is None and bone_names:
            root_bone = next(
                (b.name for b in zmb_file.bones if b.parent_idx == -1),
                bone_names[0]
            )
        if root_bone is None:
            root_bone = "Head"
        vg = obj.vertex_groups.new(name=root_bone)
        vg.add(list(range(len(verts_zmb))), 1.0, 'REPLACE')

    if arm_obj is not None:
        obj.parent = arm_obj
        obj.matrix_parent_inverse = arm_obj.matrix_world.inverted()
        mod = obj.modifiers.new("Armature", "ARMATURE")
        mod.object = arm_obj

    return obj


# ─────────────────────────────────────────────────────────────────────────────
# Vertex groups / bone weights
# ─────────────────────────────────────────────────────────────────────────────

def _build_vertex_groups(obj, submesh, zmb_raw):
    """
    Assign vertex groups using the per-vertex weight table stored at
    submesh descriptor +0x28.

    Table layout (read by zmb_format.parse_weight_table):
        weight_table[vertex_index] = [(bone_name, weight), ...]

    This gives the exact skin weights from the original file —
    up to 3 bone influences per vertex with correct blend ratios.
    """
    wt = zmb.parse_weight_table(zmb_raw, submesh.weight_table_off,
                                 submesh.vertex_count)
    if not wt:
        return

    vg_cache = {}

    def vg(bname):
        if bname not in vg_cache:
            vg_cache[bname] = obj.vertex_groups.new(name=bname)
        return vg_cache[bname]

    for vi, influences in enumerate(wt):
        if not influences:
            continue
        total = sum(w for _, w in influences)
        if total <= 0:
            continue
        for bname, w in influences:
            vg(bname).add([vi], w / total, 'REPLACE')


# ─────────────────────────────────────────────────────────────────────────────
# Material helper
# ─────────────────────────────────────────────────────────────────────────────

def _find_loaded_image(texture_name, user_only=False):
    """Find a Blender image by exact filename/stem without changing case metadata.

    user_only skips images this add-on decoded from a TPL, so an image the
    user loaded by hand always wins over the automatic one.
    """
    if not texture_name:
        return None
    target = os.path.basename(texture_name).lower()
    target_stem = os.path.splitext(target)[0]
    for image in bpy.data.images:
        if user_only and image.get("zmb_tpl_path"):
            continue
        names = [image.name]
        try:
            if image.filepath:
                names.append(os.path.basename(bpy.path.abspath(image.filepath)))
        except Exception:
            pass
        for name in names:
            low = name.lower()
            if low == target or os.path.splitext(low)[0] == target_stem:
                return image
    return None


def _principled_input(node, *names):
    for name in names:
        sock = node.inputs.get(name)
        if sock is not None:
            return sock
    return None


def _srgb_to_linear(c):
    c = max(0.0, min(1.0, float(c)))
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _rgba_linear(rgba, scale=1.0):
    r, g, b, a = rgba
    return (_srgb_to_linear(min(255, r * scale) / 255.0),
            _srgb_to_linear(min(255, g * scale) / 255.0),
            _srgb_to_linear(min(255, b * scale) / 255.0),
            a / 255.0)


# ─────────────────────────────────────────────────────────────────────────────
# Texture slots → images (user-loaded images first, then the sibling TPL)
# ─────────────────────────────────────────────────────────────────────────────

def _slot_name(zmb_file, index):
    names = zmb_file.texture_names
    if index is not None and 0 <= index < len(names) and names[index]:
        return names[index]
    stem = os.path.splitext(os.path.basename(getattr(zmb_file, "source_path", "") or "model"))[0]
    return f"{stem}_slot{index}"


def _tpl_for(zmb_file):
    cache = getattr(zmb_file, "_tpl_cache", None)
    if cache is not None:
        return cache or None
    tpl = None
    options = getattr(zmb_file, "import_options", {}) or {}
    if options.get("load_textures", True):
        table = getattr(zmb_file, "texture_table", None)
        slots = getattr(table, "runtime_count", 0) if table is not None else 0
        try:
            path = zmb_tpl.find_for_zmb(getattr(zmb_file, "source_path", ""), slots,
                                        options.get("tpl_path", ""))
            tpl = zmb_tpl.parse(path) if path else None
        except Exception as exc:
            print(f"[ZMB Import] TPL lookup failed: {exc}")
            tpl = None
    zmb_file._tpl_cache = tpl if tpl is not None else False
    if tpl is not None:
        print(f"[ZMB Import] textures from {tpl.path} ({len(tpl.images)} images)")
    return tpl


def _image_for_slot(zmb_file, index):
    """Return (bpy image or None, TplImage or None) for a texture slot."""
    if index is None or index < 0:
        return None, None
    name = _slot_name(zmb_file, index)
    tpl = _tpl_for(zmb_file)
    info = tpl.images[index] if tpl is not None and index < len(tpl.images) else None
    image = _find_loaded_image(name, user_only=True)
    if image is not None:
        return image, info
    if info is None:
        return _find_loaded_image(name), None
    for existing in bpy.data.images:
        if (existing.get("zmb_tpl_path") == tpl.path
                and int(existing.get("zmb_tpl_index", -1)) == index):
            return existing, info
    rgba = zmb_tpl.decode_rgba(tpl, info)
    if rgba is None:
        return _find_loaded_image(name), info
    try:
        import numpy as np
        image = bpy.data.images.new(name, width=info.width, height=info.height, alpha=True)
        pixels = (np.ascontiguousarray(rgba[::-1]).astype(np.float32) / 255.0).ravel()
        image.pixels.foreach_set(pixels)
        image.alpha_mode = 'STRAIGHT'
        image["zmb_tpl_path"] = tpl.path
        image["zmb_tpl_index"] = int(index)
        image["zmb_gx_format"] = int(info.fmt)
        image["zmb_gx_wrap"] = [int(info.wrap_s), int(info.wrap_t)]
        image.pack()
        return image, info
    except Exception as exc:
        print(f"[ZMB Import] could not create image for slot {index}: {exc}")
        return _find_loaded_image(name), info


# ─────────────────────────────────────────────────────────────────────────────
# Texture coordinates
# ─────────────────────────────────────────────────────────────────────────────

def _math(nodes, op, a=None, b=None, location=(0, 0), links=None, value_b=None):
    node = nodes.new("ShaderNodeMath")
    node.operation = op
    node.location = location
    if links is not None:
        if a is not None:
            links.new(a, node.inputs[0])
        if b is not None:
            links.new(b, node.inputs[1])
    if value_b is not None:
        node.inputs[1].default_value = value_b
    return node


def _sphere_map_vector(nodes, links, x, y, label):
    """GX sphere map (pass kinds 2 and 4).

    CzanModel computes, per vertex on the CPU, r = reflect(view, normal) and
    u = rx/m + 0.5, v = ry/m + 0.5 with m = 2*sqrt(rx^2 + ry^2 + (rz+1)^2)
    in view space.  Rebuilt here with camera-space reflection vectors.
    """
    texcoord = nodes.new("ShaderNodeTexCoord")
    texcoord.location = (x - 900, y)
    xf = nodes.new("ShaderNodeVectorTransform")
    xf.location = (x - 720, y)
    xf.vector_type = 'VECTOR'
    xf.convert_from = 'WORLD'
    xf.convert_to = 'CAMERA'
    links.new(texcoord.outputs["Reflection"], xf.inputs[0])
    sep = nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (x - 540, y)
    links.new(xf.outputs[0], sep.inputs[0])
    zp1 = _math(nodes, 'ADD', sep.outputs[2], None, (x - 380, y - 120), links, 1.0)
    xx = _math(nodes, 'MULTIPLY', sep.outputs[0], sep.outputs[0], (x - 380, y + 120), links)
    yy = _math(nodes, 'MULTIPLY', sep.outputs[1], sep.outputs[1], (x - 380, y), links)
    zz = _math(nodes, 'MULTIPLY', zp1.outputs[0], zp1.outputs[0], (x - 240, y - 120), links)
    s1 = _math(nodes, 'ADD', xx.outputs[0], yy.outputs[0], (x - 240, y + 60), links)
    s2 = _math(nodes, 'ADD', s1.outputs[0], zz.outputs[0], (x - 100, y), links)
    m = _math(nodes, 'SQRT', s2.outputs[0], None, (x + 40, y), links)
    m2 = _math(nodes, 'MULTIPLY', m.outputs[0], None, (x + 40, y - 80), links, 2.0)
    u = _math(nodes, 'DIVIDE', sep.outputs[0], m2.outputs[0], (x + 180, y + 60), links)
    v = _math(nodes, 'DIVIDE', sep.outputs[1], m2.outputs[0], (x + 180, y - 60), links)
    u5 = _math(nodes, 'ADD', u.outputs[0], None, (x + 320, y + 60), links, 0.5)
    v5 = _math(nodes, 'ADD', v.outputs[0], None, (x + 320, y - 60), links, 0.5)
    comb = nodes.new("ShaderNodeCombineXYZ")
    comb.location = (x + 460, y)
    comb.label = label
    links.new(u5.outputs[0], comb.inputs[0])
    links.new(v5.outputs[0], comb.inputs[1])
    return comb.outputs[0]


def _projection_vector(nodes, links, x, y, label):
    """Pass kinds 1, 3 and 5+: CPU-generated projected coordinates.

    The executable writes u = 0.5*(1+p.x), v = 0.5*(1+p.y) for a projected
    position.  Screen-space Window coordinates are the closest Blender input.
    """
    texcoord = nodes.new("ShaderNodeTexCoord")
    texcoord.location = (x - 300, y)
    texcoord.label = label
    return texcoord.outputs["Window"]


def _uv_animation(mat, mapping, material_pass, fps):
    """Keyframe a Mapping node with the pass's texture-matrix animation.

    GX texture matrix: m03 = -U, m13 = +V.  With Blender's flipped V this is
    Mapping.Location = (-U, -V).  Keyed v3 tracks win over the scroll rates,
    exactly like the executable's update order.
    """
    keys = list(material_pass.uv_anim_keys)
    location = mapping.inputs["Location"]
    tracks = [zmb_material.uv_track(keys, 0), zmb_material.uv_track(keys, 1)] if keys else [[], []]
    keyed = any(len(t) > 1 for t in tracks)
    rates = (material_pass.uv_scroll_u, material_pass.uv_scroll_v)
    if not keyed and not any(abs(r) > 1.0e-12 for r in rates) and not keys:
        return False
    if keys and not keyed:
        location.default_value[0] = -tracks[0][0][1] if tracks[0] else 0.0
        location.default_value[1] = -tracks[1][0][1] if tracks[1] else 0.0
        return True
    fcurves_by_index = {}
    for axis in (0, 1):
        if keyed:
            track = tracks[axis]
            if not track:
                continue
            for t, value, _step in track:
                location.default_value[axis] = -value
                location.keyframe_insert("default_value", index=axis, frame=1.0 + t * fps)
        else:
            rate = rates[axis]
            if abs(rate) <= 1.0e-12:
                continue
            location.default_value[axis] = 0.0
            location.keyframe_insert("default_value", index=axis, frame=1.0)
            # +0x20/+0x24 are per 1/60 s ticks.
            location.default_value[axis] = -rate * 60.0
            location.keyframe_insert("default_value", index=axis, frame=1.0 + fps)
        fcurves_by_index[axis] = None
    anim = mat.node_tree.animation_data
    if anim is None or anim.action is None:
        return True
    path = location.path_from_id("default_value")
    for fcurve in anim.action.fcurves:
        if fcurve.data_path != path or fcurve.array_index not in fcurves_by_index:
            continue
        axis = fcurve.array_index
        if keyed:
            track = tracks[axis]
            for point, (_t, _v, step) in zip(fcurve.keyframe_points, track):
                point.interpolation = 'CONSTANT' if step else 'LINEAR'
            if len(track) > 1:
                fcurve.modifiers.new('CYCLES')
        else:
            for point in fcurve.keyframe_points:
                point.interpolation = 'LINEAR'
            fcurve.extrapolation = 'LINEAR'
    return True


# ─────────────────────────────────────────────────────────────────────────────
# Passes
# ─────────────────────────────────────────────────────────────────────────────

_ANIM_TYPE_LABEL = {1: "eye set", 2: "mouth set"}


def _pass_texture(mat, nodes, links, zmb_file, material_pass, x, y, fps, uv_map="UVMap"):
    """Create the image node (with coordinates) for one pass; None if untextured."""
    frames = material_pass.texture_frame_indices(0x10000)
    if not material_pass.textured or not frames:
        return None
    tex = nodes.new("ShaderNodeTexImage")
    tex.name = f"ZMB_PASS_{material_pass.offset:08X}"
    tex.location = (x, y)
    image, info = _image_for_slot(zmb_file, frames[0])
    tex.image = image
    name = _slot_name(zmb_file, frames[0])
    table = getattr(zmb_file, "texture_table", None)
    runtime_count = getattr(table, "runtime_count", len(zmb_file.texture_names))
    # Slots past the named list are either runtime movie slots (HP4) or TPL
    # images the ZMB never names (some HP2 stages).  Both keep their numeric
    # slot so exporters patch the index instead of inventing a name.
    is_dynamic = frames[0] >= len(zmb_file.texture_names)
    tex.label = name if not is_dynamic else f"<dynamic texture slot {frames[0]}>"
    if info is not None:
        tex.extension = info.blender_extension
        tex.interpolation = info.blender_interpolation
    else:
        tex.extension = 'REPEAT'
    tex["zmb_pass_offset"] = material_pass.offset
    tex["zmb_texture_index"] = int(frames[0])
    tex["zmb_texture_name"] = name
    if is_dynamic:
        tex["zmb_dynamic_texture_slot"] = int(frames[0])
    if len(frames) > 1:
        # Build the frame image list now so the preview handler only swaps.
        frame_names = []
        for index in frames:
            img, _ = _image_for_slot(zmb_file, index)
            frame_names.append(img.name if img is not None else _slot_name(zmb_file, index))
        tex["zmb_texture_anim_names"] = json.dumps(frame_names, separators=(",", ":"))
        tex["zmb_texture_anim_times"] = json.dumps(list(material_pass.texture_anim_times),
                                                    separators=(",", ":"))
        tex["zmb_texture_anim_pass_offset"] = material_pass.offset
        tex["zmb_texture_anim_start"] = 1
        tex["zmb_texture_anim_type"] = int(material_pass.anim_type)
        kind = _ANIM_TYPE_LABEL.get(material_pass.anim_type, "timed")
        # Exporters recognise the "ZMB animated:" prefix.
        tex.label = f"ZMB animated: {frame_names[0]} ({len(frame_names)} frames, {kind})"

    kind = material_pass.kind
    if kind == 0:
        uv = nodes.new("ShaderNodeUVMap")
        uv.uv_map = uv_map
        uv.location = (x - 520, y - 40)
        vector = uv.outputs["UV"]
        if material_pass.uv_matrix_enabled:
            mapping = nodes.new("ShaderNodeMapping")
            mapping.name = f"ZMB_UV_PASS_{material_pass.offset:08X}"
            mapping.label = "ZMB texture matrix"
            mapping.location = (x - 300, y - 40)
            mapping["zmb_uv_pass_offset"] = material_pass.offset
            mapping["zmb_uv_scroll_rate"] = float(material_pass.uv_scroll_u)
            mapping["zmb_uv_scroll_u"] = float(material_pass.uv_scroll_u)
            mapping["zmb_uv_scroll_v"] = float(material_pass.uv_scroll_v)
            mapping["zmb_uv_anim_keys"] = json.dumps(
                [key.to_dict() for key in material_pass.uv_anim_keys], separators=(",", ":"))
            links.new(vector, mapping.inputs["Vector"])
            _uv_animation(mat, mapping, material_pass, fps)
            vector = mapping.outputs["Vector"]
        links.new(vector, tex.inputs["Vector"])
    elif kind in (2, 4):
        links.new(_sphere_map_vector(nodes, links, x - 200, y - 300,
                                     f"ZMB sphere map (kind {kind})"), tex.inputs["Vector"])
    else:
        links.new(_projection_vector(nodes, links, x, y - 40,
                                     f"ZMB projected coords (kind {kind})"), tex.inputs["Vector"])
    return tex


def _alpha_tested(nodes, links, alpha_socket, threshold, x, y):
    """GXSetAlphaCompare(GREATER, threshold): keep alpha only above it."""
    if threshold < 0.0 or alpha_socket is None:
        return alpha_socket
    test = _math(nodes, 'GREATER_THAN', alpha_socket, None, (x, y), links, threshold)
    keep = _math(nodes, 'MULTIPLY', alpha_socket, test.outputs[0], (x + 160, y), links)
    return keep.outputs[0]


def _pass_color(mat, nodes, links, zmb_file, material_pass, vcol, x, y, fps, uv_map="UVMap"):
    """Color/alpha of one pass as CzanModel's TEV computes it.

    Textured: TEXC * vertex color, TEXA * vertex alpha.
    Untextured: the default white texture, i.e. the vertex color alone.
    """
    tex = _pass_texture(mat, nodes, links, zmb_file, material_pass, x, y, fps, uv_map)
    if tex is None:
        return vcol.outputs["Color"], vcol.outputs["Alpha"], None
    mul = nodes.new("ShaderNodeMixRGB")
    mul.blend_type = 'MULTIPLY'
    mul.inputs[0].default_value = 1.0
    mul.location = (x + 320, y)
    links.new(tex.outputs["Color"], mul.inputs[1])
    links.new(vcol.outputs["Color"], mul.inputs[2])
    amul = _math(nodes, 'MULTIPLY', tex.outputs["Alpha"], vcol.outputs["Alpha"],
                 (x + 320, y - 180), links)
    return mul.outputs["Color"], amul.outputs[0], tex


def _flatten_passes(root):
    out = []
    def walk(p):
        out.append(p)
        for child in p.children:
            walk(child)
    if root is not None:
        walk(root)
    return out


def _is_video_monitor_pass(material_pass, zmb_file):
    if material_pass is None or material_pass.texture_index is None:
        return False
    index = int(material_pass.texture_index)
    table = getattr(zmb_file, "texture_table", None)
    runtime_count = getattr(table, "runtime_count", len(zmb_file.texture_names))
    if len(zmb_file.texture_names) <= index < runtime_count:
        # HP4 uses a runtime-only final texture slot for the stage movie surface.
        return True
    if 0 <= index < len(zmb_file.texture_names):
        stem = os.path.splitext(os.path.basename(zmb_file.texture_names[index]))[0].lower()
        return stem == "monitor" or stem.startswith("monitor_") or stem in {"screen", "movie", "video"}
    return False


_BLEND_LABEL = {0: "Normal (depth write)", 1: "Additive", 2: "Darken by alpha", 3: "Alpha blend"}


def _set_render_method(mat, blend_mode):
    blended = blend_mode in (1, 2, 3)
    try:
        mat.surface_render_method = 'BLENDED' if blended else 'DITHERED'
    except Exception:
        try:
            mat.blend_method = 'BLEND' if blended else 'HASHED'
        except Exception:
            pass
    try:
        mat.use_transparency_overlap = blend_mode != 1
    except Exception:
        pass
    try:
        # Additive/darken passes never cast shadows in the game.
        mat.shadow_method = 'NONE' if blend_mode in (1, 2) else 'HASHED'
    except Exception:
        pass


def _get_or_create_material(mat_idx, zmb_file, mesh_name="", has_uv2=False):
    """Build a Blender material from the CzanModel pass graph.

    Everything comes from the ZMB records and the executable's rules, shared
    by the HP2, HP3, HP4, HP5 and Winx main.dol files:
      * every pass draws TEXC*vertex color (the load code forces textured
        passes' ambient/material registers to white, so lighting saturates);
      * +0x12 selects the GX blend mode and alpha test;
      * children are extra passes over the same geometry (eye/mouth frames,
        additive sphere-map reflections, darkening overlays);
      * +0x13 selects mesh UVs, sphere mapping or projected coordinates;
      * v3 records drive the texture matrix (scroll rates and UV keys).
    """
    prefix = mesh_name.split("_mat")[0] if "_mat" in mesh_name else mesh_name[:12]
    source_tag = os.path.splitext(os.path.basename(getattr(zmb_file, "source_path", "model")))[0]
    mat_name = f"ZMB_{source_tag}_{prefix}_{mat_idx}" + ("_uv2" if has_uv2 else "")
    if mat_name in bpy.data.materials:
        return bpy.data.materials[mat_name]

    mat = bpy.data.materials.new(mat_name)
    mat.use_nodes = True

    table = getattr(zmb_file, "material_table", None)
    root = table.root(mat_idx) if table is not None else None
    mat["zmb_mat_idx"] = int(mat_idx)
    mat["zmb_source_path"] = getattr(zmb_file, "source_path", "")

    if root is None:
        # External/absent material metadata (e.g. HP2 OBJSET blocks): keep a
        # neutral vertex-colored material and the numeric slot id.
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        nodes.clear()
        out = nodes.new("ShaderNodeOutputMaterial")
        out.location = (1500, 0)
        vcol = nodes.new("ShaderNodeVertexColor")
        vcol.layer_name = "ZMBColor"
        vcol.location = (-1300, 500)
        vcol.label = "ZMB vertex color (p3 stream)"
        emit = nodes.new("ShaderNodeEmission")
        emit.location = (900, 0)
        links.new(vcol.outputs["Color"], emit.inputs["Color"])
        links.new(emit.outputs[0], out.inputs["Surface"])
        mat["zmb_material_metadata_valid"] = False
        return mat

    mat["zmb_material_metadata_valid"] = True
    mat["zmb_material_version"] = float(table.version)
    mat["zmb_material_stride"] = int(table.stride)
    mat["zmb_material_root_offset"] = int(root.offset)
    runtime_texture_count = getattr(getattr(zmb_file, "texture_table", None), "runtime_count",
                                    len(zmb_file.texture_names))
    mat["zmb_material_json"] = zmb_material.material_json(root, runtime_texture_count)
    mat["zmb_ambient_color"] = list(root.ambient_color)
    mat["zmb_material_color"] = list(root.material_color)
    mat["zmb_blend_mode"] = int(root.blend_mode)
    mat["zmb_texgen_kind"] = int(root.kind)
    mat.ddrwii_shading = root.shaded
    mat.ddrwii_backface_culling = not root.no_cull
    try:
        mat.ddrwii_blend_mode = str(root.blend_mode if root.blend_mode in (0, 1, 2, 3) else 0)
        mat.ddrwii_alpha_test_any = root.alpha_test_any
    except Exception:
        pass
    video_passes = [p for p in _flatten_passes(root) if _is_video_monitor_pass(p, zmb_file)]
    is_video_monitor = bool(video_passes) or "monitor" in (mesh_name or "").lower()
    mat["zmb_video_monitor"] = is_video_monitor
    mat["zmb_video_texture_slot"] = int(video_passes[0].texture_index) if video_passes else -1
    try:
        mat.ddrwii_video_monitor = is_video_monitor
    except Exception:
        pass
    build_material_nodes(mat, root, zmb_file, has_uv2)
    return mat


def build_material_nodes(mat, root, zmb_file, has_uv2=False):
    """(Re)build mat's node tree from a CzanModel root pass and its children.

    Used by the importer and by the Material Settings preview after passes
    are added, removed or changed (root/zmb_file may be stand-ins there)."""
    options = getattr(zmb_file, "import_options", {}) or {}
    lit_preview = options.get("shading_style", "GAME") == "LIT"
    try:
        scene = bpy.context.scene
        fps = scene.render.fps / (scene.render.fps_base or 1.0)
    except Exception:
        fps = 60.0
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (1500, 0)
    vcol = nodes.new("ShaderNodeVertexColor")
    vcol.layer_name = "ZMBColor"
    vcol.location = (-1300, 500)
    vcol.label = "ZMB vertex color (p3 stream)"

    # Root pass.
    color, alpha, base_tex = _pass_color(mat, nodes, links, zmb_file, root, vcol, -900, 200, fps)
    if base_tex is not None and base_tex.get("zmb_texture_name"):
        mat["zmb_texture"] = base_tex["zmb_texture_name"]
    if not root.textured:
        # Untextured passes keep their colors; the load code rescales them so
        # 0x95 becomes full intensity (x 255/149).
        tint = nodes.new("ShaderNodeMixRGB")
        tint.blend_type = 'MULTIPLY'
        tint.inputs[0].default_value = 1.0
        tint.location = (-500, 500)
        tint.inputs[2].default_value = _rgba_linear(root.material_color, 255.0 / 149.0)
        links.new(color, tint.inputs[1])
        color = tint.outputs["Color"]
    alpha = _alpha_tested(nodes, links, alpha, root.alpha_threshold, -300, -100)
    if root.uv_anim_keys or abs(root.uv_scroll_u) > 1e-12 or abs(root.uv_scroll_v) > 1e-12:
        mat["zmb_uv_animation"] = json.dumps({
            "rate_u": root.uv_scroll_u, "rate_v": root.uv_scroll_v,
            "count": root.uv_anim_count, "pointer": root.uv_anim_pointer,
            "keys": [k.to_dict() for k in root.uv_anim_keys],
        }, separators=(",", ":"))

    # Child passes, drawn over the root with their own blend state.
    y = -500
    for ci, child in enumerate(root.children):
        # Child passes read batch stream p5 when the submesh has one.
        c_color, c_alpha, c_tex = _pass_color(mat, nodes, links, zmb_file, child, vcol, -900, y, fps,
                                              "UVMap2" if has_uv2 else "UVMap")
        c_alpha = _alpha_tested(nodes, links, c_alpha, child.alpha_threshold, -300, y - 200)
        mode = child.blend_mode
        x = 100 + ci * 200
        if mode == 1:
            scaled = nodes.new("ShaderNodeMixRGB")
            scaled.blend_type = 'MULTIPLY'
            scaled.location = (x - 100, y)
            scaled.inputs[0].default_value = 1.0
            links.new(c_color, scaled.inputs[1])
            alpha_rgb = nodes.new("ShaderNodeCombineColor")
            alpha_rgb.location = (x - 250, y - 150)
            for i in range(3):
                links.new(c_alpha, alpha_rgb.inputs[i])
            links.new(alpha_rgb.outputs[0], scaled.inputs[2])
            add = nodes.new("ShaderNodeMixRGB")
            add.blend_type = 'ADD'
            add.inputs[0].default_value = 1.0
            add.location = (x, y + 200)
            links.new(color, add.inputs[1])
            links.new(scaled.outputs[0], add.inputs[2])
            color = add.outputs["Color"]
        elif mode == 2:
            # ZERO/INVSRCALPHA over the root: color * (1 - alpha).
            dark = nodes.new("ShaderNodeMixRGB")
            dark.blend_type = 'MULTIPLY'
            dark.location = (x, y + 200)
            dark.inputs[2].default_value = (0.0, 0.0, 0.0, 1.0)
            links.new(c_alpha, dark.inputs[0])
            links.new(color, dark.inputs[1])
            color = dark.outputs["Color"]
        else:
            mix = nodes.new("ShaderNodeMixRGB")
            mix.blend_type = 'MIX'
            mix.location = (x, y + 200)
            links.new(c_alpha, mix.inputs[0])
            links.new(color, mix.inputs[1])
            links.new(c_color, mix.inputs[2])
            color = mix.outputs["Color"]
        if child.kind in (2, 4) and c_tex is not None:
            mat["zmb_reflection_pass_offset"] = int(child.offset)
            mat["zmb_reflection_texture"] = c_tex.label
        y -= 700

    # Final surface.
    mode = root.blend_mode
    if lit_preview and mode in (0, 3):
        surface = nodes.new("ShaderNodeBsdfPrincipled")
        surface.location = (900, 200)
        links.new(color, _principled_input(surface, "Base Color"))
        rough = _principled_input(surface, "Roughness")
        if rough is not None:
            rough.default_value = 0.6
        spec = _principled_input(surface, "Specular IOR Level", "Specular")
        if spec is not None:
            spec.default_value = 0.0
        surface_out = surface.outputs[0]
    else:
        surface = nodes.new("ShaderNodeEmission")
        surface.location = (900, 200)
        surface.label = "Unlit (CzanModel TEV output)"
        links.new(color, surface.inputs["Color"])
        surface_out = surface.outputs[0]

    transparent = nodes.new("ShaderNodeBsdfTransparent")
    transparent.location = (900, -100)
    if mode == 1:
        # Additive: dst + src*alpha.
        surface.inputs["Strength"].default_value = 1.0
        link_strength = alpha is not None
        if link_strength:
            links.new(alpha, surface.inputs["Strength"])
        add = nodes.new("ShaderNodeAddShader")
        add.location = (1200, 0)
        links.new(transparent.outputs[0], add.inputs[0])
        links.new(surface_out, add.inputs[1])
        final = add.outputs[0]
    elif mode == 2:
        # ZERO/INVSRCALPHA: dst * (1 - alpha).
        inv = _math(nodes, 'SUBTRACT', None, alpha, (700, -250), links)
        inv.inputs[0].default_value = 1.0
        rgb = nodes.new("ShaderNodeCombineColor")
        rgb.location = (900, -250)
        for i in range(3):
            links.new(inv.outputs[0], rgb.inputs[i])
        links.new(rgb.outputs[0], transparent.inputs["Color"])
        final = transparent.outputs[0]
    else:
        mix = nodes.new("ShaderNodeMixShader")
        mix.location = (1200, 0)
        if alpha is not None:
            links.new(alpha, mix.inputs[0])
        links.new(transparent.outputs[0], mix.inputs[1])
        links.new(surface_out, mix.inputs[2])
        final = mix.outputs[0]
    links.new(final, out.inputs["Surface"])
    _set_render_method(mat, mode)
    mat.use_backface_culling = bool(mat.ddrwii_backface_culling)
    try:
        mat.use_backface_culling_shadow = bool(mat.ddrwii_backface_culling)
    except Exception:
        pass
    return mat


def update_material_animations(scene):
    """Preview CzanModel texture-frame lists.

    Timing tables are cumulative end ticks at 60 ticks per second (the
    executable divides them by 60.0).  Eye/mouth sets (+0x15 = 1/2) are
    driven by game events, so they stay on their first frame.
    """
    frame = int(getattr(scene, "frame_current", 1))
    try:
        fps = scene.render.fps / (scene.render.fps_base or 1.0)
    except Exception:
        fps = 60.0
    for mat in bpy.data.materials:
        if not mat.use_nodes or not mat.node_tree:
            continue
        preview = bool(getattr(mat, "ddrwii_preview_material_animation", True))
        for node in mat.node_tree.nodes:
            if node.type != 'TEX_IMAGE' or "zmb_texture_anim_names" not in node:
                continue
            try:
                names = json.loads(node["zmb_texture_anim_names"])
                times = json.loads(node.get("zmb_texture_anim_times", "[]"))
                if not names:
                    continue
                idx = 0
                if preview and int(node.get("zmb_texture_anim_type", 0)) == 0:
                    seconds = max(0.0, (frame - int(node.get("zmb_texture_anim_start", 1))) / fps)
                    tick = int(seconds * 60.0)
                    if times and all(isinstance(v, int) and v > 0 for v in times):
                        period = max(1, int(times[-1]))
                        tick %= period
                        idx = len(times) - 1
                        for i, end_tick in enumerate(times):
                            if tick < int(end_tick):
                                idx = i
                                break
                        idx = min(idx, len(names) - 1)
                    else:
                        idx = tick % len(names)
                image = bpy.data.images.get(names[idx]) or _find_loaded_image(names[idx])
                if image is not None and node.image != image:
                    node.image = image
            except Exception:
                continue


def register_handlers():
    handlers = bpy.app.handlers.frame_change_post
    if update_material_animations not in handlers:
        handlers.append(update_material_animations)


def unregister_handlers():
    handlers = bpy.app.handlers.frame_change_post
    while update_material_animations in handlers:
        handlers.remove(update_material_animations)

