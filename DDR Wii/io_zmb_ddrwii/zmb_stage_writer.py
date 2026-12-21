"""Stage-only ZMB exporter for HP2/HP3/HP4/HP5/Winx CzanModel files.

Stage geometry is intentionally kept separate from the character exporter.
The executable-side stage submitters use four explicit streams:
    p1 = position, p2 = normal, p3 = RGBA8 color, p4 = UV.

The exporter preserves source node hierarchy/material graphs and rebuilds only
geometry streams and descriptor pointers.  THP movie paths are runtime data and
are therefore exposed in Blender metadata but never fabricated inside a ZMB.
"""
from __future__ import annotations

import json
import math
import os
import re
import struct
from typing import Dict, Iterable, List, Optional, Tuple

import bpy

from . import zmb_format as zmb
from . import zmb_material


_IDENT = [
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
]


def _r16(data, off):
    return struct.unpack_from(">H", data, off)[0]


def _r32(data, off):
    return struct.unpack_from(">I", data, off)[0]


def _w32(v):
    return struct.pack(">I", int(v))


def _wf(v):
    return struct.pack(">f", float(v))


def _node_base_name(name):
    n = re.sub(r"\.\d+$", "", name or "")
    n = re.sub(r"_mat\d+_sm\d+$", "", n)
    n = re.sub(r"_mat\d+$", "", n)
    n = re.sub(r"_sm\d+$", "", n)
    return n


def _node_sm_idx(name):
    m = re.search(r"_sm(\d+)(?:\.\d+)?$", name or "")
    return int(m.group(1)) if m else None


def _to_zmb(x, y, z):
    return (float(x), float(z), -float(y))


def _strip_ext(name):
    n = name or ""
    while os.path.splitext(n)[1]:
        n = os.path.splitext(n)[0]
    return n


def _mat_tex(mat):
    """Return a named/static ZMB texture, never a runtime-only movie slot."""
    if not mat:
        return ""
    if mat.use_nodes:
        for nd in mat.node_tree.nodes:
            if nd.type != "TEX_IMAGE":
                continue
            if nd.get("zmb_dynamic_texture_slot", None) is not None:
                continue
            if nd.image:
                from . import zmb_texnames
                nm = zmb_texnames.image_texture_name(nd.image)
                return _strip_ext(nm) + ".tga"
            if nd.label and nd.label.strip() and not nd.label.startswith("<dynamic texture slot"):
                return _strip_ext(nd.label.strip()) + ".tga"
    value = mat.get("zmb_texture", "")
    return _strip_ext(value) + ".tga" if value else ""


def _visible_meshes_for_export(context, obj):
    def vis(o):
        try:
            return o.visible_get()
        except Exception:
            return not o.hide_viewport

    if obj and obj.type == "ARMATURE":
        meshes = [o for o in obj.children if o.type == "MESH" and vis(o)]
        if meshes:
            return meshes
    if obj and obj.type == "MESH":
        selected = [o for o in context.selected_objects if o.type == "MESH" and vis(o)]
        if len(selected) > 1 and obj in selected:
            return selected
        if obj.parent and obj.parent.type == "ARMATURE":
            return [o for o in obj.parent.children if o.type == "MESH" and vis(o)]
        return [obj]
    return [o for o in context.selected_objects if o.type == "MESH" and vis(o)]


def _find_source(meshes, explicit_src=None):
    if explicit_src and os.path.isfile(explicit_src):
        return os.path.abspath(explicit_src)
    for o in meshes:
        p = o.get("zmb_source_path", "")
        if p and os.path.isfile(p):
            return os.path.abspath(p)
        if o.parent and o.parent.type == "ARMATURE":
            p = o.parent.get("zmb_source_path", "")
            if p and os.path.isfile(p):
                return os.path.abspath(p)
    raise RuntimeError("Stage export needs Source Stage ZMB set to the original .zmb.")


def _row_mul(a, b):
    out = [0.0] * 16
    for i in range(4):
        for j in range(4):
            out[i * 4 + j] = sum(a[i * 4 + k] * b[k * 4 + j] for k in range(4))
    return out


def _source_world_rows(zf):
    local = {}
    parent = {}
    for node in list(zf.bones) + list(zf.mesh_nodes):
        if node.node_idx >= 0:
            local[node.node_idx] = list(node.local_matrix)
            parent[node.node_idx] = int(node.parent_node_idx)
    world = {}
    active = set()

    def calc(index):
        if index in world:
            return world[index]
        if index in active:
            return local.get(index, _IDENT)
        active.add(index)
        p = parent.get(index, -1)
        pw = calc(p) if p in local and p != index else _IDENT
        world[index] = _row_mul(local.get(index, _IDENT), pw)
        active.discard(index)
        return world[index]

    for index in local:
        calc(index)
    return world


def _row_to_blender_matrix(matrix):
    import mathutils
    source_column = mathutils.Matrix((
        (matrix[0], matrix[4], matrix[8], matrix[12]),
        (matrix[1], matrix[5], matrix[9], matrix[13]),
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


def _read_face_flags(mesh, polygon_index, fallback):
    attr = mesh.attributes.get("zmb_batch_flags") if hasattr(mesh, "attributes") else None
    if attr and attr.domain == 'FACE' and polygon_index < len(attr.data):
        try:
            return int(attr.data[polygon_index].value) & 0xFFFF
        except Exception:
            pass
    return int(fallback) & 0xFFFF


def _read_corner_color(mesh, loop_index, polygon_index, vertex_index):
    attrs = getattr(mesh, "color_attributes", None)
    attr = attrs.get("ZMBColor") if attrs else None
    if attr is None and attrs is not None:
        attr = attrs.active_color
    if attr is None:
        return (255, 255, 255, 255)
    try:
        if attr.domain == 'CORNER':
            value = attr.data[loop_index]
        elif attr.domain == 'POINT':
            value = attr.data[vertex_index]
        elif attr.domain == 'FACE':
            value = attr.data[polygon_index]
        else:
            return (255, 255, 255, 255)
        color = value.color
        return tuple(max(0, min(255, int(round(float(c) * 255.0)))) for c in color[:4])
    except Exception:
        return (255, 255, 255, 255)


def _pool_index(pool, lookup, value, precision=None):
    if precision is None:
        key = tuple(value)
    else:
        key = tuple(round(float(v), precision) for v in value)
    index = lookup.get(key)
    if index is None:
        index = len(pool)
        lookup[key] = index
        pool.append(tuple(value))
    return index


def _blender_obj_to_stage_sm(obj, node_world_bl, material_slot_index=None,
                              default_flags=1, source_submesh=None):
    """Convert Blender world geometry back into one source node's local space."""
    import mathutils

    mesh = obj.data.copy()
    try:
        mesh.calc_loop_triangles()
        try:
            mesh.calc_normals_split()
        except AttributeError:
            pass

        # Preserve the source descriptor's declared stream set. HP2 OBJSET
        # stage blocks can contain position+normal only, with UV/color counts and
        # pointers explicitly zero.  Adding synthetic streams changes the runtime
        # vertex declaration and is not a faithful export.
        has_normal = (source_submesh is None or
                      (source_submesh.normal_count > 0 and source_submesh.normal_array_off > 0))
        has_uv = (source_submesh is None or
                  (source_submesh.uv_count > 0 and source_submesh.uv_array_off > 0))
        has_color = (source_submesh is None or
                     (source_submesh.color_count > 0 and source_submesh.color_array_off > 0))
        uv_layer = ((mesh.uv_layers.get("UVMap")
                     or next((l for l in mesh.uv_layers if l.active_render), None)
                     or mesh.uv_layers.active) if has_uv else None)
        use_corner = hasattr(mesh, "corner_normals")
        object_world = obj.matrix_world
        object_normal = object_world.inverted_safe().transposed().to_3x3()
        node_inv = node_world_bl.inverted_safe()
        node_normal_to_local = node_world_bl.to_3x3().transposed()

        v_pool, v_lookup = [], {}
        n_pool, n_lookup = [], {}
        uv_pool, uv_lookup = [], {}
        color_pool, color_lookup = [], {}
        batches = []
        fallback_flags = int(default_flags) & 0xFFFF
        try:
            flags_json = json.loads(obj.get("zmb_face_flags_json", "[]"))
        except Exception:
            flags_json = []

        for tri in mesh.loop_triangles:
            poly = mesh.polygons[tri.polygon_index]
            if material_slot_index is not None and poly.material_index != material_slot_index:
                continue
            tv, tn, tc, tu = [], [], [], []
            for li in tri.loops:
                loop = mesh.loops[li]
                vi = loop.vertex_index

                world_co = object_world @ mesh.vertices[vi].co
                local_bl = node_inv @ world_co
                local_zmb = _to_zmb(*local_bl)
                tv.append(_pool_index(v_pool, v_lookup, local_zmb, 7))

                if has_normal:
                    normal = mesh.corner_normals[li].vector if use_corner else loop.normal
                    world_n = object_normal @ mathutils.Vector(normal)
                    if world_n.length_squared <= 1.0e-20:
                        world_n = mathutils.Vector((0.0, 0.0, 1.0))
                    else:
                        world_n.normalize()
                    local_n = node_normal_to_local @ world_n
                    if local_n.length_squared <= 1.0e-20:
                        local_n = mathutils.Vector((0.0, 0.0, 1.0))
                    else:
                        local_n.normalize()
                    tn.append(_pool_index(n_pool, n_lookup, _to_zmb(*local_n), 7))

                if has_uv:
                    if uv_layer is not None:
                        uv = uv_layer.data[li].uv
                        u = float(uv[0])
                        # Importer stores 1-t; convert every mesh back the same way.
                        v = 1.0 - float(uv[1])
                    else:
                        u, v = 0.0, 0.0
                    tu.append(_pool_index(uv_pool, uv_lookup, (u, v), 7))

                if has_color:
                    rgba = _read_corner_color(mesh, li, tri.polygon_index, vi)
                    tc.append(_pool_index(color_pool, color_lookup, rgba))

            flags = _read_face_flags(mesh, tri.polygon_index,
                                     flags_json[tri.polygon_index]
                                     if tri.polygon_index < len(flags_json)
                                     else fallback_flags)
            batches.append({"v": tv, "n": tn, "c": tc, "u": tu, "flags": flags})

        if not batches:
            return None
        return {
            "vc": len(v_pool), "nc": len(n_pool), "uc": len(uv_pool),
            "cc": len(color_pool),
            "has_n": has_normal,
            "has_u": has_uv,
            "has_c": has_color,
            "vertices": v_pool,
            "raw_vtx": b"".join(_wf(c) for value in v_pool for c in value),
            "raw_nrm": b"".join(_wf(c) for value in n_pool for c in value),
            "raw_uv": b"".join(_wf(c) for value in uv_pool for c in value),
            "raw_color": b"".join(bytes(value) for value in color_pool),
            "batches": batches,
        }
    finally:
        bpy.data.meshes.remove(mesh)


def _orig_sm_to_stage_sm(sm):
    """Keep untouched source strips/flags and optional streams exactly representable."""
    has_normal = sm.normal_count > 0 and sm.normal_array_off > 0 and bool(sm.normals)
    has_uv = sm.uv_count > 0 and sm.uv_array_off > 0 and bool(sm.uvs)
    has_color = sm.color_count > 0 and sm.color_array_off > 0 and bool(sm.colors)
    batches = []
    for batch in sm.batches:
        count = len(batch.vtx_indices)
        if count <= 0:
            continue
        batches.append({
            "v": list(batch.vtx_indices),
            "n": list(batch.nrm_indices[:count]) if has_normal else [],
            "c": list(batch.color_indices[:count]) if has_color else [],
            "u": list(batch.uv_indices[:count]) if has_uv else [],
            "flags": int(batch.bone_flags) & 0xFFFF,
        })
    colors = []
    if has_color:
        for color in sm.colors:
            colors.append(tuple(max(0, min(255, int(round(float(c) * 255.0)))) for c in color))
    return {
        "vc": len(sm.vertices), "nc": len(sm.normals) if has_normal else 0,
        "uc": len(sm.uvs) if has_uv else 0, "cc": len(colors) if has_color else 0,
        "has_n": has_normal, "has_u": has_uv, "has_c": has_color,
        "vertices": list(sm.vertices),
        "raw_vtx": b"".join(_wf(c) for value in sm.vertices for c in value),
        "raw_nrm": (b"".join(_wf(c) for value in sm.normals for c in value)
                    if has_normal else b""),
        "raw_uv": (b"".join(_wf(c) for value in sm.uvs for c in value)
                   if has_uv else b""),
        "raw_color": (b"".join(bytes(value) for value in colors)
                      if has_color else b""),
        "batches": batches,
    }


def _validate_stage_data(data, label):
    stream_specs = (
        ("position", "v", "vc", True),
        ("normal", "n", "nc", bool(data.get("has_n", True))),
        ("color", "c", "cc", bool(data.get("has_c", True))),
        ("UV", "u", "uc", bool(data.get("has_u", True))),
    )
    for batch_index, batch in enumerate(data["batches"]):
        count = len(batch["v"])
        if count > 0xFFFF:
            raise RuntimeError(f"{label}: batch {batch_index} exceeds 65535 indices")
        for stream_name, key, count_key, present in stream_specs:
            stream = batch[key]
            pool_count = int(data[count_key])
            if not present:
                if stream:
                    raise RuntimeError(f"{label}: absent {stream_name} stream has indices")
                continue
            if pool_count <= 0:
                raise RuntimeError(f"{label}: {stream_name} stream has no declared pool")
            if len(stream) != count:
                raise RuntimeError(f"{label}: {stream_name} stream length differs from position stream")
            if stream and (min(stream) < 0 or max(stream) >= pool_count):
                raise RuntimeError(f"{label}: {stream_name} index lies outside its declared pool")
    for vertex in data["vertices"]:
        if not all(math.isfinite(float(c)) for c in vertex):
            raise RuntimeError(f"{label}: non-finite stage vertex")


def _patch_aabb(prefix, node_offset, vertices):
    if not vertices or node_offset + 0x8C > len(prefix):
        return
    minimum = [min(v[axis] for v in vertices) for axis in range(3)]
    maximum = [max(v[axis] for v in vertices) for axis in range(3)]
    for axis in range(3):
        struct.pack_into(">f", prefix, node_offset + 0x70 + axis * 4, minimum[axis])
        struct.pack_into(">f", prefix, node_offset + 0x80 + axis * 4, maximum[axis])


def _patch_materials_in_place(raw, meshes, zf):
    """Patch editable material flags/texture slots without flattening pass graphs."""
    mat_info = zf.material_table
    tex_info = zf.texture_table
    if mat_info is None or tex_info is None:
        return bytearray(raw)
    section = bytearray(raw[mat_info.offset:mat_info.end])
    roots = {}
    for obj in meshes:
        for slot in obj.material_slots:
            mat = slot.material
            if mat is not None and mat.get("zmb_mat_idx", None) is not None:
                roots.setdefault(int(mat.get("zmb_mat_idx")), mat)

    from . import zmb_texnames
    slot_names = zmb_texnames.slot_names_for(meshes) or list(tex_info.names)

    def texture_index(name):
        wanted = (_strip_ext(name) + ".tga").lower() if name else ""
        for names in (slot_names, tex_info.names):
            for i, candidate in enumerate(names):
                if candidate and (_strip_ext(candidate) + ".tga").lower() == wanted:
                    return i
        return None

    for root_index, mat in roots.items():
        if not (0 <= root_index < mat_info.root_count):
            continue
        zmb_material.patch_material_root_flags(
            section, mat_info.offset, mat_info, root_index,
            shaded=bool(getattr(mat, "ddrwii_shading", True)),
            backface_culling=bool(getattr(mat, "ddrwii_backface_culling", False)),
            blend_mode=(int(getattr(mat, "ddrwii_blend_mode", "0"))
                        if mat is not None and "zmb_blend_mode" in mat else None),
            alpha_test_any=(bool(getattr(mat, "ddrwii_alpha_test_any", False))
                            if mat is not None and "zmb_blend_mode" in mat else None),
        )
        root = mat_info.root(root_index)
        root_patched = False
        if mat.use_nodes:
            for node in mat.node_tree.nodes:
                if node.type != 'TEX_IMAGE' or node.get("zmb_pass_offset", None) is None:
                    continue
                pass_offset = int(node.get("zmb_pass_offset"))
                dynamic_slot = node.get("zmb_dynamic_texture_slot", None)
                if dynamic_slot is not None:
                    index = int(dynamic_slot)
                else:
                    name = ""
                    try:
                        sequence = json.loads(node.get("zmb_texture_anim_names", "[]"))
                        if sequence:
                            name = sequence[0]
                    except Exception:
                        pass
                    if not name:
                        if node.image:
                            from . import zmb_texnames
                            name = zmb_texnames.image_texture_name(node.image)
                        elif node.label:
                            name = node.label
                    index = texture_index(name)
                if index is not None and 0 <= index < tex_info.runtime_count:
                    zmb_material.patch_texture_index(section, mat_info, pass_offset, index)
                    if root is not None and pass_offset == root.offset:
                        root_patched = True
        if root is not None and not root_patched:
            index = texture_index(_mat_tex(mat))
            if index is not None:
                zmb_material.patch_texture_index(section, mat_info, root.offset, index)

    out = bytearray(raw)
    out[mat_info.offset:mat_info.end] = section
    # Renamed textures (Texture Table slots): the stage exporter keeps the
    # table size, so names are rewritten in their 32-byte entries.
    zmb_material.patch_texture_names(out, slot_names)
    return out


def _build_geometry(prefix, raw, descriptor_base, descriptor_end, entries):
    """Append rebuilt 20-byte stage batches and all four declared pools."""
    descriptor_region = bytearray(raw[descriptor_base:descriptor_end])

    batch_base = descriptor_base + len(descriptor_region)
    batch_region = bytearray()
    index_records = []
    for entry in entries:
        data = entry["data"]
        _validate_stage_data(data, entry["label"])
        entry["batch_off"] = batch_base + len(batch_region)
        for batch in data["batches"]:
            count = len(batch["v"])
            index_records.append((len(batch_region), batch, data))
            batch_region += struct.pack(">IIIII", ((int(batch["flags"]) & 0xFFFF) << 16) | count,
                                        0, 0, 0, 0)

    index_base = batch_base + len(batch_region)
    index_region = bytearray()
    for batch_rel, batch, data in index_records:
        pointers = []
        for key, present in (
            ("v", True),
            ("n", bool(data.get("has_n", True))),
            ("c", bool(data.get("has_c", True))),
            ("u", bool(data.get("has_u", True))),
        ):
            if not present:
                pointers.append(0)
                continue
            pointers.append(index_base + len(index_region))
            index_region += b"".join(_w32(index & 0xFFFF) for index in batch[key])
        struct.pack_into(">IIII", batch_region, batch_rel + 4, *pointers)

    vertex_base = index_base + len(index_region)
    normal_base = vertex_base + sum(len(entry["data"]["raw_vtx"]) for entry in entries)
    uv_base = normal_base + sum(len(entry["data"]["raw_nrm"]) for entry in entries)
    color_base = uv_base + sum(len(entry["data"]["raw_uv"]) for entry in entries)
    vertex_region = bytearray()
    normal_region = bytearray()
    uv_region = bytearray()
    color_region = bytearray()

    for entry in entries:
        data = entry["data"]
        entry["vertex_off"] = vertex_base + len(vertex_region)
        entry["normal_off"] = (normal_base + len(normal_region)
                               if data.get("has_n", True) and data["raw_nrm"] else 0)
        entry["uv_off"] = (uv_base + len(uv_region)
                           if data.get("has_u", True) and data["raw_uv"] else 0)
        entry["color_off"] = (color_base + len(color_region)
                              if data.get("has_c", True) and data["raw_color"] else 0)
        vertex_region += data["raw_vtx"]
        normal_region += data["raw_nrm"]
        uv_region += data["raw_uv"]
        color_region += data["raw_color"]

    for entry in entries:
        desc_abs = entry["descriptor_off"]
        rel = desc_abs - descriptor_base
        desc = bytearray(raw[desc_abs:desc_abs + 0x40])
        if len(desc) < 0x40:
            desc.extend(b"\0" * (0x40 - len(desc)))
        if (_r32(desc, 0x04) >> 16) & 1:
            raise RuntimeError(
                f"{entry['label']}: 32-byte stage batch records are declared but not yet "
                "validated for rebuilding")
        data = entry["data"]
        struct.pack_into(">I", desc, 0x00, int(entry["material_index"]))
        struct.pack_into(">I", desc, 0x08, len(data["batches"]))
        struct.pack_into(">I", desc, 0x0C, data["vc"])
        struct.pack_into(">I", desc, 0x14, data["nc"])
        struct.pack_into(">I", desc, 0x18, data["uc"])
        struct.pack_into(">I", desc, 0x1C, data["cc"])
        struct.pack_into(">I", desc, 0x20, entry["batch_off"] if data["batches"] else 0)
        struct.pack_into(">I", desc, 0x24, entry["vertex_off"])
        # +0x28 is not a stage stream; preserve the source metadata word.
        struct.pack_into(">I", desc, 0x2C, entry["normal_off"] if data.get("has_n", True) else 0)
        struct.pack_into(">I", desc, 0x30, entry["uv_off"] if data.get("has_u", True) else 0)
        struct.pack_into(">I", desc, 0x34, entry["color_off"] if data.get("has_c", True) else 0)
        descriptor_region[rel:rel + 0x40] = desc

    return (bytes(prefix) + bytes(descriptor_region) + bytes(batch_region) +
            bytes(index_region) + bytes(vertex_region) + bytes(normal_region) +
            bytes(uv_region) + bytes(color_region))


def _object_key(obj):
    if obj.get("zmb_stage_node_index", None) is not None:
        return (int(obj.get("zmb_stage_node_index")),
                int(obj.get("zmb_stage_submesh_index", 0)))
    return (_node_base_name(obj.name), _node_sm_idx(obj.name) or 0)


def _save_ported_stage(context, filepath, meshes, src_path, raw, zf):
    """Put arbitrary visible meshes into one valid identity stage node."""
    if not zf.mesh_nodes:
        raise RuntimeError("Source ZMB has no usable stage-node template")
    mat_info = zf.material_table
    tex_info = zf.texture_table
    root_materials = {}
    entries = []

    from . import ui_material_passes as _ump
    _all_mats = [s.material for o in meshes for s in o.material_slots if s.material]
    _new_roots = _ump.new_root_assignments(
        _all_mats, src_path, mat_info.root_count if mat_info is not None else 0)

    def material_index(mat):
        if mat is not None and mat.name in _new_roots:
            return _new_roots[mat.name]
        index = int(mat.get("zmb_mat_idx", 0)) if mat is not None else 0
        if mat_info is None or not (0 <= index < mat_info.root_count):
            index = 0
        if mat is not None:
            root_materials[index] = mat
        return index

    identity_bl = _row_to_blender_matrix(_IDENT)
    template_streams = (zf.mesh_nodes[0].submeshes[0]
                        if zf.mesh_nodes and zf.mesh_nodes[0].submeshes else None)
    for obj in meshes:
        if obj.material_slots:
            for slot_index, slot in enumerate(obj.material_slots):
                data = _blender_obj_to_stage_sm(
                    obj, identity_bl, slot_index, 1, source_submesh=template_streams)
                if data:
                    entries.append({
                        "material_index": material_index(slot.material),
                        "data": data,
                        "label": f"{obj.name} material {slot_index}",
                    })
        else:
            data = _blender_obj_to_stage_sm(
                obj, identity_bl, None, 1, source_submesh=template_streams)
            if data:
                entries.append({"material_index": 0, "data": data, "label": obj.name})
    if not entries:
        raise RuntimeError("No visible stage geometry to export")
    if len(entries) > 0xFFFF:
        raise RuntimeError("Ported stage exceeds the node's u16 submesh-count field")

    # Keep the source table sizes and pass graph. Editable flags and existing
    # texture-slot choices are patched in place; runtime-only monitor slots remain
    # at the same index, and THP paths are intentionally not embedded.
    patched_raw = _patch_materials_in_place(raw, meshes, zf)
    node_off = _r32(raw, 0x20)
    node_header = bytearray(raw[node_off:node_off + zmb.NODE_HDR_SIZE])
    if struct.unpack_from(">f", node_header, 4)[0] < 2.0:
        # Geometry is rebuilt with the packed 0x0C stride.
        struct.pack_into(">f", node_header, 4, 2.0)
    struct.pack_into(">I", node_header, 0, 2)
    template_node = zf.mesh_nodes[0]
    template_off = node_off + zmb.NODE_HDR_SIZE + template_node.node_idx * zmb.BONE_NODE_STRIDE
    node = bytearray(raw[template_off:template_off + zmb.BONE_NODE_STRIDE])
    if len(node) < zmb.BONE_NODE_STRIDE:
        node = bytearray(zmb.BONE_NODE_STRIDE)
    node[0:32] = b"DRAW_ported\0".ljust(32, b"\0")
    for i, value in enumerate(_IDENT):
        struct.pack_into(">f", node, 0x30 + i * 4, value)
    struct.pack_into(">I", node, 0x94, 0)
    # Keep byte +0x98 and write the actual u16 field at +0x9A.
    struct.pack_into(">H", node, 0x9A, len(entries))
    descriptor_base = node_off + zmb.NODE_HDR_SIZE + zmb.BONE_NODE_STRIDE
    struct.pack_into(">I", node, 0x9C, descriptor_base)

    prefix = bytearray(patched_raw[:node_off]) + node_header + node
    all_vertices = [v for entry in entries for v in entry["data"]["vertices"]]
    _patch_aabb(prefix, node_off + zmb.NODE_HDR_SIZE, all_vertices)
    for index, entry in enumerate(entries):
        entry["descriptor_off"] = descriptor_base + index * 0x40
    descriptor_end = descriptor_base + len(entries) * 0x40
    fake_raw = bytearray(raw)
    if len(fake_raw) < descriptor_end:
        fake_raw.extend(b"\0" * (descriptor_end - len(fake_raw)))
    for entry in entries:
        fake_raw[entry["descriptor_off"]:entry["descriptor_off"] + 0x40] = b"\0" * 0x40
    out = _build_geometry(prefix, fake_raw, descriptor_base, descriptor_end, entries)
    from . import ui_material_passes
    out = ui_material_passes.finalize(bytes(out), raw, meshes, src_path)
    with open(filepath, "wb") as fh:
        fh.write(out)
    print(f"[ZMB Stage Export] wrote ported stage {filepath}: {len(entries)} submeshes")


def save(context, filepath, obj, explicit_src=None):
    meshes = _visible_meshes_for_export(context, obj)
    if not meshes:
        raise RuntimeError("No visible stage meshes found")
    src_path = _find_source(meshes, explicit_src)
    raw = open(src_path, "rb").read()
    # Stage mode is explicit here. This matters for HP5 prop/stage resources whose
    # node names do not contain DRAW/STG even though their streams use stage layout.
    zf = zmb.parse(raw, force_stage=True)
    if not zf.mesh_nodes:
        raise RuntimeError("Source ZMB contains no stage mesh nodes")

    node_off = _r32(raw, 0x20)
    first_node = node_off + zmb.NODE_HDR_SIZE
    world_rows = _source_world_rows(zf)
    world_bl = {index: _row_to_blender_matrix(matrix)
                for index, matrix in world_rows.items()}

    source_nodes = {node.node_idx: node for node in zf.mesh_nodes}
    source_by_name = {node.name: node for node in zf.mesh_nodes}
    object_by_key = {}
    for mesh in meshes:
        key = _object_key(mesh)
        object_by_key[key] = mesh

    def match_object(node, submesh_index):
        return (object_by_key.get((node.node_idx, submesh_index)) or
                object_by_key.get((node.name, submesh_index)))

    has_match = any(match_object(node, si) is not None
                    for node in zf.mesh_nodes for si in range(len(node.submeshes)))
    if not has_match:
        return _save_ported_stage(context, filepath, meshes, src_path, raw, zf)

    descriptor_base = min(
        _r32(raw, first_node + node.node_idx * zmb.BONE_NODE_STRIDE + 0x9C)
        for node in zf.mesh_nodes)
    descriptor_end = max(
        _r32(raw, first_node + node.node_idx * zmb.BONE_NODE_STRIDE + 0x9C) +
        _r16(raw, first_node + node.node_idx * zmb.BONE_NODE_STRIDE + 0x9A) * 0x40
        for node in zf.mesh_nodes)
    if not (0 < descriptor_base <= descriptor_end <= len(raw)):
        raise RuntimeError("Invalid source stage descriptor range")

    patched_raw = _patch_materials_in_place(raw, meshes, zf)
    prefix = bytearray(patched_raw[:descriptor_base])
    # Rebuilt pools use the packed 0x0C stride; promote a version-1.0 node
    # table so the game does not expect 0x10-byte records.
    if node_off + 8 <= len(prefix) and struct.unpack_from(">f", prefix, node_off + 4)[0] < 2.0:
        struct.pack_into(">f", prefix, node_off + 4, 2.0)
    entries = []
    vertices_by_node: Dict[int, List[Tuple[float, float, float]]] = {}
    from . import ui_material_passes as _ump
    _new_roots = _ump.new_root_assignments(
        [s.material for o in meshes for s in o.material_slots if s.material], src_path,
        zf.material_table.root_count if zf.material_table is not None else 0)

    for node in sorted(zf.mesh_nodes, key=lambda item: item.node_idx):
        node_entry_off = first_node + node.node_idx * zmb.BONE_NODE_STRIDE
        submesh_count = _r16(raw, node_entry_off + 0x9A)
        submesh_ptr = _r32(raw, node_entry_off + 0x9C)
        if submesh_count != len(node.submeshes):
            raise RuntimeError(f"{node.name}: parser/source submesh count mismatch")
        for si, source_submesh in enumerate(node.submeshes):
            matched = match_object(node, si)
            if matched is not None:
                default_flags = (source_submesh.batches[0].bone_flags
                                 if source_submesh.batches else 1)
                data = _blender_obj_to_stage_sm(
                    matched, world_bl.get(node.node_idx, _row_to_blender_matrix(_IDENT)),
                    None, default_flags, source_submesh=source_submesh)
                if data is None:
                    # A deliberately emptied Blender object removes its geometry but
                    # leaves a structurally valid empty source descriptor impossible;
                    # retain source rather than write dangling zero pools.
                    data = _orig_sm_to_stage_sm(source_submesh)
            else:
                data = _orig_sm_to_stage_sm(source_submesh)
            export_material_index = int(source_submesh.material_index)
            if matched is not None and matched.material_slots:
                current_mat = matched.material_slots[0].material
                if current_mat is not None and current_mat.name in _new_roots:
                    export_material_index = _new_roots[current_mat.name]
                elif current_mat is not None and current_mat.get("zmb_mat_idx", None) is not None:
                    candidate = int(current_mat.get("zmb_mat_idx"))
                    if zf.material_table is not None and 0 <= candidate < zf.material_table.root_count:
                        export_material_index = candidate
            entries.append({
                "descriptor_off": submesh_ptr + si * 0x40,
                "material_index": export_material_index,
                "data": data,
                "label": f"{node.name} sm{si}",
                "node_index": node.node_idx,
            })
            vertices_by_node.setdefault(node.node_idx, []).extend(data["vertices"])

    for node_index, vertices in vertices_by_node.items():
        _patch_aabb(prefix, first_node + node_index * zmb.BONE_NODE_STRIDE, vertices)

    out = _build_geometry(prefix, patched_raw, descriptor_base, descriptor_end, entries)
    from . import ui_material_passes
    out = ui_material_passes.finalize(bytes(out), raw, meshes, src_path)
    with open(filepath, "wb") as fh:
        fh.write(out)
    monitor_count = sum(1 for obj in meshes for slot in obj.material_slots
                        if slot.material and bool(slot.material.get("zmb_video_monitor", False)))
    print(f"[ZMB Stage Export] wrote {filepath} from {src_path}: "
          f"{len(zf.mesh_nodes)} nodes, {len(entries)} submeshes, "
          f"{monitor_count} monitor material(s) preserved")
