"""Stage editor export: an imported (and edited) stage -> track.ltimesh, track.texpack, track.bin.

Scene layout written by the stage importer: one root empty (Y-up -> Z-up), one
empty per track.bin record ("LM_<index>_<name>", local position/quaternion,
record parent) and each mesh group's geometry parented to its record's empty
in the group's local coordinates.

Rules:
  * existing objects: name/position/rotation come from their empty; renaming
    the empty renames the record AND its mesh group (the game draws a placed
    mesh by the record's name);
  * new objects: any mesh in the stage's collections (or under its root) that
    is not from the game becomes a new record + its own mesh group; records
    hold no scale, so scale is baked into the vertices;
  * deleted objects: their mesh is not exported, their record stays as a
    mesh-less marker so every record index (used by the havok table and
    others) stays valid;
  * physics-linked and mesh-only groups are exported unchanged.
"""

from __future__ import annotations

import math
import os
import re
import struct
from typing import Dict, List, Optional, Tuple

import bpy
from mathutils import Matrix, Quaternion, Vector
from mathutils.kdtree import KDTree

from . import bin_track as bt
from . import ltim_export as le
from . import ltim_writer as lw
from . import working_export as we

_LM_RE = re.compile(r"^LM_\d+_(.+)$")


def _record_name(obj, original: str) -> str:
    name = re.sub(r"\.\d{3}$", "", obj.name)
    m = _LM_RE.match(name)
    if m:
        name = m.group(1)
    return name if name and len(name) < 0x3C else original


def stage_root(context):
    obj = context.object
    while obj is not None:
        if obj.get("ltimesh_level_bin") and obj.get("ltimesh_level_record_count") is not None:
            return obj
        obj = obj.parent
    for o in context.selected_objects:
        node = o
        while node is not None:
            if node.get("ltimesh_level_bin") and node.get("ltimesh_level_record_count") is not None:
                return node
            node = node.parent
    for o in context.scene.objects:
        if o.get("ltimesh_level_bin") and o.get("ltimesh_level_record_count") is not None:
            return o
    return None


def _stage_collections(root) -> List["bpy.types.Collection"]:
    """The importer's <stem>_LevelScene collection and everything below it."""
    own = set(root.users_collection)
    for col in bpy.data.collections:
        if any(child in own for child in col.children):
            out, stack = [], [col]
            while stack:
                c = stack.pop()
                out.append(c)
                stack.extend(c.children)
            return out
    return list(own)


def _descendants(obj):
    out, stack = [], list(obj.children)
    while stack:
        o = stack.pop()
        out.append(o)
        stack.extend(o.children)
    return out


def _is_dynamic_body(objects, body: str) -> bool:
    """Render meshes of dynamic bodies are moved by Havok (physics record);
    those of fixed collision bodies are exported as ordinary placed meshes."""
    import importlib
    pkg = importlib.import_module(__package__)
    for o in objects:
        if o.type == "EMPTY" and str(o.get("havok_body_name", "") or "").lower() == body.lower():
            return pkg._havok_body_role(o) == "DYNAMIC_PHYSICS"
    return False


def _local_matrix(obj) -> Matrix:
    return obj.matrix_parent_inverse @ obj.matrix_basis


# ---------------------------------------------------------------------------
# original vertex colours (stages imported before colours were imported)
# ---------------------------------------------------------------------------

def _original_colors(src_ltimesh: str) -> Dict[str, Tuple[KDTree, List[int]]]:
    d = open(src_ltimesh, "rb").read()
    u = lambda o: struct.unpack_from("<I", d, o)[0]
    out = {}
    for i in range(u(8)):
        row = u(12) + i * 12
        if d[row + 3] != 2:
            continue
        md = u(row + 4)
        nr = u(md)
        name = d[nr + 4:nr + 64].split(bytes(1), 1)[0].decode("latin-1").lower()
        pts, cols = [], []
        for j in range(u(md + 8)):
            sh = u(u(md + 12) + j * 8 + 4)
            st, vc = u(sh + 0x50), u(sh + 0x4C)
            off = {24: 12, 36: 24}.get(st)
            if off is None:
                continue
            vp = u(u(sh + 0x34))
            for v in range(vc):
                pts.append(struct.unpack_from("<3f", d, vp + v * st))
                cols.append(u(vp + v * st + off))
        if pts:
            kd = KDTree(len(pts))
            for k, p in enumerate(pts):
                kd.insert(p, k)
            kd.balance()
            out[name] = (kd, cols)
    return out


def _argb(rgba, game_scale: bool = False) -> int:
    """Blender colour -> D3DCOLOR.  The stage pixel shaders draw
    texture * colour * 2 (ShrekSimple/Grass/ScrollUV/StaticLit: mul_x2), so a
    normal Blender colour (1.0 = unlit texture) is stored at half: 0x80.
    `ltimesh_color` attributes made by the importer already hold game values."""
    scale = 127.5 if game_scale else 255.0
    r, g, b = (max(0, min(255, int(round(c * scale)))) for c in rgba[:3])
    a = max(0, min(255, int(round(rgba[3] * 255.0))))
    return (a << 24) | (r << 16) | (g << 8) | b


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------

def _stage_parts(obj, group: str, matrix: Matrix, original_colors, warnings, parts: Dict, order: List):
    mesh = le._evaluated_mesh(obj)
    try:
        nmat = matrix.to_3x3().inverted().transposed()
        mesh.calc_loop_triangles()
        try:
            loop_normals = [Vector(c.vector) for c in mesh.corner_normals]
        except AttributeError:
            mesh.calc_normals_split()
            loop_normals = [Vector(loop.normal) for loop in mesh.loops]
        uv_layer = mesh.uv_layers.active
        color_attr = mesh.color_attributes.get("ltimesh_color") or mesh.color_attributes.active_color
        game_scale = color_attr is not None and color_attr.name != "ltimesh_color"
        fallback = original_colors.get(group.lower()) or original_colors.get(
            str(obj.get("ltimesh_mesh", "") or "").lower())
        positions = [tuple(matrix @ v.co) for v in mesh.vertices]
        cmap: Dict[tuple, int] = {}
        for tri in mesh.loop_triangles:
            slot = obj.material_slots[tri.material_index] if tri.material_index < len(obj.material_slots) else None
            mname, textures, shader = le._material_info(slot.material if slot else None)
            shader = shader or "shreksimple"
            if shader == "shrek_layered":
                warnings.append(f"{obj.name}: shrek_layered is exported as shrek_specular (extra layers dropped)")
                shader = "shrek_specular"
            stride = lw.SHADER_STRIDE.get(shader, 24)
            if stride == 64:
                shader, stride = "shreksimple", 24
            key = (group, mname)
            part = parts.get(key)
            if part is None:
                part = lw.MeshPart(group, mname, textures, label=f"{group}/{mname}", shader=shader, stride=stride)
                parts[key] = part
                order.append(key)
            ids = []
            for li in tri.loops:
                vi = mesh.loops[li].vertex_index
                n = nmat @ loop_normals[li]
                if n.length_squared > 1e-12:
                    n.normalize()
                uv = tuple(uv_layer.data[li].uv) if uv_layer else (0.0, 0.0)
                if color_attr is not None:
                    data = color_attr.data[li if color_attr.domain == "CORNER" else vi]
                    color = _argb(getattr(data, "color_srgb", data.color), game_scale)
                elif fallback is not None:
                    _co, k, _dist = fallback[0].find(positions[vi])
                    color = fallback[1][k]
                else:
                    color = 0xFF808080          # no colours: texture at its normal brightness
                ck = (key, vi, round(uv[0], 6), round(uv[1], 6), color)
                ci = le.match_corner(cmap, ck, n)
                if ci is None:
                    ci = len(part.corners)
                    cmap.setdefault(ck, []).append((n.copy(), ci))
                    part.corners.append((positions[vi], tuple(n), uv, ()))
                    part.colors.append(color)
                ids.append(ci)
            part.triangles.append(tuple(ids))
    finally:
        bpy.data.meshes.remove(mesh)


# ---------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------

def export_stage(root, out_dir: str, max_texture_size: int = 2048) -> Tuple[List[str], List[str]]:
    report: List[str] = []
    warnings: List[str] = []
    src_ltimesh = os.path.abspath(str(root.get("ltimesh_source", "")))
    src_bin = os.path.abspath(str(root.get("ltimesh_level_bin", "")))
    if not os.path.isfile(src_ltimesh) or not os.path.isfile(src_bin):
        raise ValueError("The stage's source track.ltimesh / track.bin is missing")
    track = bt.read(src_bin)
    original_names = [r.name for r in track.records]
    root_inv = root.matrix_world.inverted()

    collections = set(_stage_collections(root))
    havok_src = os.path.join(os.path.dirname(src_ltimesh), "havok.xml")
    havok_src = havok_src if os.path.isfile(havok_src) else ""
    objects = []
    extra = [o for o in bpy.context.scene.objects
             if (havok_src and os.path.abspath(str(o.get("havok_xml_source", "") or "")) == os.path.abspath(havok_src))
             or o.get("ltimesh_havok_body")]
    for o in list(_descendants(root)) + [o for c in collections for o in c.objects] + extra:
        if o not in objects:
            objects.append(o)

    # 1) existing record nodes
    seen = set()
    node_of: Dict[int, "bpy.types.Object"] = {}
    for o in objects:
        if o.type != "EMPTY" or "ltimesh_level_index" not in o or o is root:
            continue
        idx = int(o["ltimesh_level_index"])
        if not (0 <= idx < len(track.records)) or idx in seen:
            continue
        seen.add(idx)
        node_of[idx] = o
        r = track.records[idx]
        r.name = _record_name(o, original_names[idx])
        if r.flags & bt.FLAG_PHYSICS:
            continue          # placed by its Havok body; the importer re-parents these empties
        m = _local_matrix(o)
        loc, rot, scale = m.decompose()
        if max(abs(s - 1.0) for s in scale) > 1e-4:
            warnings.append(f"{o.name}: scaling a placed object is not stored by the game; apply scale to the mesh")
        q = (rot.x, rot.y, rot.z, rot.w)
        if sum(a * b for a, b in zip(q, r.quaternion)) < 0.0:
            q = tuple(-c for c in q)                  # same rotation; keep the file's sign
        if max(abs(a - b) for a, b in zip(q, r.quaternion)) < 1e-6:
            q = r.quaternion                          # unchanged: keep exact bits
        if max(abs(a - b) for a, b in zip(tuple(loc), r.position)) >= 1e-6:
            r.position = tuple(loc)
        r.quaternion = q
        parent = o.parent
        if parent is not None and parent is not root and "ltimesh_level_index" in parent:
            r.parent = int(parent["ltimesh_level_index"])
            r.flags |= bt.FLAG_PARENT
        elif parent is root or parent is None:
            r.parent = -1
            r.flags &= ~bt.FLAG_PARENT
    attached = {str(o["ltimesh_havok_body"]).lower() for o in objects
                if o.get("ltimesh_havok_body") and _is_dynamic_body(objects, str(o["ltimesh_havok_body"]))}
    for h in track.havok_rows():                      # physics records made by an earlier export
        if h["body"].lower() in attached and 0 <= h["record"] < len(track.records):
            seen.add(h["record"])

    # 2) mesh objects -> mesh groups (+ new records)
    original_colors = _original_colors(src_ltimesh)
    linked_bodies = set()
    parts: Dict[Tuple[str, str], lw.MeshPart] = {}
    order: List[Tuple[str, str]] = []
    new_records = 0
    reused_records = 0
    for o in objects:
        if o.type != "MESH":
            continue
        if o.get("havok_xml_source") or o.get("havok_body_name") or o.get("havok_shape_name"):
            continue                                      # collision shapes (havok.xml), not render geometry
        if "ltimesh_level_index" in o and 0 <= int(o["ltimesh_level_index"]) < len(track.records):
            idx = int(o["ltimesh_level_index"])
            if idx not in seen and idx in range(len(original_names)) and o.parent is not None \
                    and "ltimesh_level_index" in o.parent:
                continue                                  # its record node was deleted
            group = track.records[idx].name
            matrix = _local_matrix(o) if (o.parent is not None and "ltimesh_level_index" in o.parent) \
                else Matrix.Identity(4)
        elif o.get("ltimesh_mesh"):
            group = str(o["ltimesh_mesh"])                # mesh-only group, unchanged
            matrix = Matrix.Identity(4)
        elif o.get("ltimesh_havok_body") and _is_dynamic_body(objects, str(o["ltimesh_havok_body"])):
            # render mesh of a new physics body: vertices in body space, record
            # linked through a new havok row (the game moves it with the body)
            body = str(o["ltimesh_havok_body"])
            prior = next((h for h in track.havok_rows() if h["body"].lower() == body.lower()), None)
            name = re.sub(r"[^A-Za-z0-9_\-]", "_", _record_name(o, ""))[: lw.MAX_NAME] or f"Physics_{new_records:03d}"
            while track.index_of(name) is not None:
                name = f"{name[: lw.MAX_NAME - 4]}_{new_records:03d}"
            if o.parent is not None and o.parent.get("havok_body_name") == body:
                matrix = _local_matrix(o)
            else:
                matrix = root_inv @ o.matrix_world
            if prior is not None and 0 <= prior["record"] < len(track.records):
                group = track.records[prior["record"]].name   # exported before: reuse its record
                seen.add(prior["record"])
            else:
                k = track.add(name, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), flags=bt.FLAG_PHYSICS)
                track.records[k].link = track.add_havok_row(body, k)
                group = name
                new_records += 1
            linked_bodies.add(body.lower())
        else:
            name = _record_name(o, "")
            name = re.sub(r"[^A-Za-z0-9_\-]", "_", name)[: lw.MAX_NAME] or f"Custom_{new_records:03d}"
            world = root_inv @ o.matrix_world
            loc, rot, scale = world.decompose()
            matrix = Matrix.Diagonal((*scale, 1.0))
            quat = (rot.x, rot.y, rot.z, rot.w)
            # candidate names: "lamp", then the full Blender name "lamp_001", then "lamp_001_2"...
            full = re.sub(r"[^A-Za-z0-9_\-]", "_", o.name)[: lw.MAX_NAME]
            candidates = [full, name] + [f"{full[: lw.MAX_NAME - 4]}_{k}" for k in range(2, 1000)]
            group = None
            for cand in dict.fromkeys(c for c in candidates if c):
                k = track.index_of(cand)
                if k is None:
                    seen.add(track.add(cand, tuple(loc), quat))
                    group = cand
                    new_records += 1
                    break
                if k not in seen and not (track.records[k].flags & bt.FLAG_PHYSICS):
                    # same object exported before (or a deleted object of that name): reuse its record
                    r = track.records[k]
                    r.position, r.quaternion, r.parent = tuple(loc), quat, -1
                    r.flags &= ~bt.FLAG_PARENT
                    seen.add(k)
                    group = r.name
                    reused_records += 1
                    break
            if group is None:
                raise ValueError(f"{o.name}: no free track.bin name; rename the object")
        _stage_parts(o, group, matrix, original_colors, warnings, parts, order)
    if new_records:
        report.append(f"{new_records} new object(s) added to track.bin")
    if reused_records:
        report.append(f"{reused_records} object(s) reused their record from an earlier export")
    deleted = [track.records[i].name for i in range(len(original_names)) if i not in seen]
    if deleted:
        warnings.append(f"{len(deleted)} object(s) removed from the scene stay as mesh-less markers "
                        f"(e.g. {', '.join(deleted[:4])})")
    # new collision bodies without a render mesh still get a row, like retail floors/walls
    existing_rows = {h["body"].lower() for h in track.havok_rows()}
    for o in objects:
        body = str(o.get("havok_body_name", "") or "")
        if o.type == "EMPTY" and o.get("havok_is_custom") and body and body.lower() not in existing_rows                 and body.lower() not in linked_bodies:
            track.add_havok_row(body, -1)
            existing_rows.add(body.lower())
            report.append(f"havok row added for collision body {body}")
    part_list = [parts[k] for k in order]
    if not part_list:
        raise ValueError("The stage has no geometry to export")

    # 3) unique material names (retail names are truncated and can collide)
    seen_mat: Dict[str, Tuple] = {}
    renamed: Dict[Tuple, str] = {}
    for p in part_list:
        key = (tuple(p.textures), p.shader)
        if seen_mat.setdefault(p.material, key) != key:
            k2 = (p.material, key)
            if k2 not in renamed:
                n = 2
                while True:
                    cand = f"{p.material[: lw.MAX_NAME - 1 - len(str(n))]}_{n}"
                    if seen_mat.setdefault(cand, key) == key:
                        break
                    n += 1
                renamed[k2] = cand
            p.material = renamed[k2]
    for p in part_list:
        if len(p.mesh) > lw.MAX_NAME:
            raise ValueError(f"object name {p.mesh!r} is longer than {lw.MAX_NAME} characters")

    template_raw = open(src_ltimesh, "rb").read()
    data, rep = lw.build_ltim(template_raw, part_list)
    report.append(f"track.ltimesh: {len(set(p.mesh for p in part_list))} mesh group(s), {len(part_list)} part(s)")
    bin_data = bt.write(track)

    # 4) textures (each shader's real slots only)
    needed: List[str] = []
    for p in part_list:
        for tex in p.textures[: lw.shader_slots(p.shader)]:
            if tex and tex not in needed:
                needed.append(tex)
    out_dir = os.path.abspath(out_dir)
    dst_ltimesh = os.path.join(out_dir, "track.ltimesh")
    dst_bin = os.path.join(out_dir, "track.bin")
    dst_texpack = os.path.join(out_dir, "track.texpack")
    search = we._texpack_candidates([dst_texpack, os.path.splitext(src_ltimesh)[0] + ".texpack"], dst_texpack)
    del we._EXPORT_WARNINGS[:]
    pool, unpackable, old_entries = we._gather_texture_pool(dst_texpack, {}, search, needed)
    images = le._blender_images([o for o in objects if o.type == "MESH"])
    encoded = 0
    for name in needed:
        img = images.get(name)
        if img is None:
            continue
        path = ""
        try:
            path = bpy.path.abspath(img.filepath) if img.filepath else ""
        except Exception:
            pass
        user_file = bool(path) and os.path.isfile(path) and not path.lower().endswith(".dds")
        if name in pool and not user_file and not img.packed_file:
            continue
        try:
            pool[name] = le._dds_from_image(img, max_texture_size)
            unpackable.pop(name, None)
            encoded += 1
        except Exception as exc:
            warnings.append(f"texture '{name}': {exc}")
    if encoded:
        report.append(f"{encoded} Blender image(s) compressed to DXT")

    os.makedirs(out_dir, exist_ok=True)
    for path, blob in ((dst_ltimesh, data), (dst_bin, bin_data)):
        if os.path.isfile(path) and not os.path.isfile(path + ".bak"):
            with open(path, "rb") as f, open(path + ".bak", "wb") as b:
                b.write(f.read())
            report.append(f"backup: {os.path.basename(path)}.bak")
        with open(path, "wb") as f:
            f.write(blob)
    packed, _missing = we._write_export_texpack(dst_texpack, needed, pool, unpackable, old_entries)
    report.append(f"track.texpack: {len(packed)} texture(s)")

    # 5) collision: havok.xml (edited/new triangle collision gets generated MOPP code)
    if havok_src and (root.get("havok_xml_source") or any(o.get("havok_body_name") for o in objects)):
        import importlib
        pkg = importlib.import_module(__package__)
        dst_havok = os.path.join(out_dir, "havok.xml")
        if os.path.isfile(dst_havok) and not os.path.isfile(dst_havok + ".bak"):
            with open(dst_havok, "rb") as f, open(dst_havok + ".bak", "wb") as b:
                b.write(f.read())
            report.append("backup: havok.xml.bak")
        source_text = open(havok_src, "rb").read()
        tmp_src = havok_src
        if os.path.abspath(dst_havok) == os.path.abspath(havok_src):
            tmp_src = havok_src + ".export_src"
            with open(tmp_src, "wb") as f:
                f.write(source_text)
            for o in objects:
                if os.path.abspath(str(o.get("havok_xml_source", "") or "")) == os.path.abspath(havok_src):
                    o["havok_xml_source"] = tmp_src
        try:
            bodies, shapes = pkg._export_havok_xml(tmp_src, dst_havok, bpy.context, allow_empty=True)
            report.append(f"havok.xml: {bodies} bodies, {shapes} edited/new shape(s)")
            removed = list(pkg._LAST_HAVOK_REMOVED)
            if removed:
                report.append(f"havok.xml: {len(removed)} constraint(s)/spring(s) of deleted bodies removed")
            parked = list(pkg._LAST_HAVOK_PARKED)
            if parked:
                report.append(f"havok.xml: {len(parked)} deleted body(ies) disabled (1 cm sphere below the level): "
                              f"{', '.join(parked[:6])}{' ...' if len(parked) > 6 else ''}")
        finally:
            if tmp_src != havok_src:
                for o in objects:
                    if str(o.get("havok_xml_source", "") or "") == tmp_src:
                        o["havok_xml_source"] = havok_src
                os.remove(tmp_src)
    warnings.extend(we._EXPORT_WARNINGS)
    return report, warnings
