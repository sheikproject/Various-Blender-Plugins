"""
zmb_bin_import.py — import whole stage / character .bin resources
=================================================================

Stage  (stage/STGnnn.bin):
    STGnnn_MDL.bin   named ZMB/TPL/ZAB members
        DRAW_*  BG_*      drawn as they are (already in stage space)
        COL_*             helper nodes: OBJSET_<key>_NN, EFF_*, LIGPOS_*,
                          LIGTAR_*, COL_pos_*, plus an OVERRAY_ mesh
        OBJA_N_/OBJA_Z_/OBJB_N_/OBJB_Z_ (+ Winx OBJA_S_/OBJB_S_)
                          one model drawn at every OBJSET_ node whose name
                          starts with the model key (prefix, extension and a
                          trailing _NC/_BC/_MOV removed) — the rule used by
                          the stage loader in every game executable.
    STGnnn_CAM.bin   camera paths, STGnnn_EFF/_Prm.bin parameter blocks.

Character (CHRxx0.bin / CHRxx00.bin + CHRxx1.bin / CHRxx01.bin ...):
    the model bin holds the body and head ZMBs, each costume bin holds the
    TPLs in the same order (ZMB i uses TPL i).

Members are extracted to a workspace folder (see zmb_wii.extract) so the
normal ZMB importer/exporters and the texture manager can work on them, and
"Save into .bin" can put edited members back.
"""

from __future__ import annotations

import os
import re

import bpy
import mathutils

from . import zmb_format as zmb
from . import zmb_reader
from . import zmb_tpl
from . import zmb_wii


def _link_child_collection(parent, child):
    for owner in list(bpy.data.collections) + [bpy.context.scene.collection]:
        if child.name in owner.children and owner != parent:
            owner.children.unlink(child)
    if child.name not in parent.children:
        parent.children.link(child)


def _layer_collection(layer_coll, coll):
    if layer_coll.collection == coll:
        return layer_coll
    for child in layer_coll.children:
        found = _layer_collection(child, coll)
        if found is not None:
            return found
    return None


def _set_visibility(context, coll, exclude=False, hide=False):
    lc = _layer_collection(context.view_layer.layer_collection, coll)
    if lc is not None:
        lc.exclude = exclude
        lc.hide_viewport = hide
    if hide:
        coll.hide_render = True


def _import_member(context, zmb_path, tpl_path, options, parent):
    before = set(bpy.data.collections)
    zmb_reader.load(context, zmb_path,
                    load_textures=options.get("load_textures", True),
                    tpl_path=tpl_path or "",
                    shading_style=options.get("shading_style", "GAME"))
    created = [c for c in bpy.data.collections if c not in before]
    coll = created[0] if created else None
    if coll is not None:
        _link_child_collection(parent, coll)
    return coll


def _tag_collection(coll, bin_path, member):
    if coll is None:
        return
    coll["ddrwii_bin_path"] = bin_path
    coll["ddrwii_bin_member"] = member
    for obj in coll.all_objects:
        obj["ddrwii_bin_path"] = bin_path
        obj["ddrwii_bin_member"] = member


# ─────────────────────────────────────────────────────────────────────────────
# Character
# ─────────────────────────────────────────────────────────────────────────────

_CHR_RE = re.compile(r"^(CHR\d+?)(\d)(\.bin)$", re.IGNORECASE)


def _texture_bins_for(model_bin: str):
    """Costume bins next to a model bin: CHR010.bin -> CHR011.bin, CHR012.bin
    ...; CHR6100.bin -> CHR6101.bin ... (two-digit variant in HP4/HP5)."""
    folder = os.path.dirname(model_bin)
    stem = os.path.splitext(os.path.basename(model_bin))[0]
    out = []
    if stem.endswith("00") and len(stem) >= 7:     # CHR%02d00 (HP4/HP5)
        base = stem[:-2]
        for n in range(1, 100):
            p = os.path.join(folder, f"{base}{n:02d}.bin")
            if os.path.isfile(p):
                out.append(p)
    if not out and stem.endswith("0"):             # CHR%02d0 (HP2/HP3/Winx)
        base = stem[:-1]
        for n in range(1, 10):
            p = os.path.join(folder, f"{base}{n}.bin")
            if os.path.isfile(p):
                out.append(p)
    return out


def _model_bin_for(texture_bin: str):
    folder = os.path.dirname(texture_bin)
    stem = os.path.splitext(os.path.basename(texture_bin))[0]
    for cand in (stem[:-2] + "00", stem[:-1] + "0"):
        p = os.path.join(folder, cand + ".bin")
        if cand != stem and os.path.isfile(p):
            return p
    return None


HEAD_ATTACH_NODES = ("mii_head", "Head", "head")


def _attach_head(context, body, head, report):
    """Draw the head model where the game does: at the body's mii_head node.

    Every game's character code scans the body's nodes for "mii_head" and
    draws part model 0 (the head .zmb, authored at the origin) with that
    node's animated world matrix.  Here the head's root objects are
    bone-parented to that bone so they follow the body's animation; the ZMB
    exporter writes them back relative to their own armature.
    """
    body_coll, body_path = body
    head_coll, _head_path = head
    body_arm = next((o for o in body_coll.objects if o.type == "ARMATURE"), None)
    if body_arm is None:
        return
    with open(body_path, "rb") as fh:
        body_zmb = zmb.parse(fh.read())
    worlds = _node_world_blender(body_zmb)
    node = next((n for n in HEAD_ATTACH_NODES
                 if n in worlds and n in body_arm.data.bones), None)
    if node is None:
        report({"WARNING"}, "Body has no mii_head bone; the head stays at the origin")
        return
    context.view_layer.update()
    place = body_arm.matrix_world @ worlds[node]
    for obj in list(head_coll.objects):
        if obj.parent is not None:
            continue
        original = obj.matrix_world.copy()
        obj.parent = body_arm
        obj.parent_type = "BONE"
        obj.parent_bone = node
        obj.matrix_parent_inverse.identity()
        context.view_layer.update()
        obj.matrix_world = place @ original
        obj["ddrwii_attached_to"] = node
    context.view_layer.update()


def _load_character(context, model_bin, texture_bin, options, report):
    _ws, model_files = zmb_wii.extract(model_bin)
    zmbs = [(m, p) for m, p in model_files.items() if p.lower().endswith(".zmb")]
    if not texture_bin:
        bins = _texture_bins_for(model_bin)
        texture_bin = bins[0] if bins else ""
    tpls = []
    if texture_bin:
        _tws, tex_files = zmb_wii.extract(texture_bin)
        tpls = [p for m, p in tex_files.items() if p.lower().endswith(".tpl")]
    else:
        report({"WARNING"}, "No costume .bin found next to the model; importing untextured")
    stem = os.path.splitext(os.path.basename(model_bin))[0]
    root = bpy.data.collections.new(stem)
    context.scene.collection.children.link(root)
    root["ddrwii_bin_path"] = model_bin
    root["ddrwii_texture_bin"] = texture_bin
    roles = ("body", "head")
    colls = []
    for i, (member, path) in enumerate(zmbs):
        tpl = tpls[i] if i < len(tpls) else ""
        coll = _import_member(context, path, tpl, options, root)
        if coll is not None:
            coll.name = f"{stem}_{roles[i] if i < len(roles) else i}"
        _tag_collection(coll, model_bin, member)
        colls.append((coll, path))
    if len(colls) >= 2 and colls[0][0] is not None and colls[1][0] is not None:
        _attach_head(context, colls[0], colls[1], report)
    report({"INFO"}, f"Imported {len(zmbs)} model(s) from {os.path.basename(model_bin)}"
                     + (f" with textures from {os.path.basename(texture_bin)}" if texture_bin else ""))
    return root


# ─────────────────────────────────────────────────────────────────────────────
# Stage
# ─────────────────────────────────────────────────────────────────────────────

def _node_world_blender(zmb_file):
    """node name -> Blender world matrix for every node of a ZMB."""
    worlds = zmb_reader._compute_node_world_mats(zmb_file)
    out = {}
    for node in list(zmb_file.bones) + list(zmb_file.mesh_nodes):
        if node.node_idx in worlds:
            out[node.name] = zmb_reader._row_to_blender_matrix(worlds[node.node_idx])
    return out


def _locator_empties(context, col_zmb, coll, prefixes=("OBJSET_", "EFF_", "LIGPOS_",
                                                       "LIGTAR_", "COL_pos_", "pos_")):
    for name, matrix in _node_world_blender(col_zmb).items():
        if not name.startswith(prefixes):
            continue
        empty = bpy.data.objects.new(name, None)
        empty.empty_display_type = "ARROWS" if name.startswith("OBJSET_") else "PLAIN_AXES"
        empty.empty_display_size = 2.0
        empty.matrix_world = matrix
        coll.objects.link(empty)


def _load_stage(context, bin_path, archive, options, report):
    _ws, files = zmb_wii.extract(bin_path)
    stem = os.path.splitext(os.path.basename(bin_path))[0]
    root = bpy.data.collections.new(stem)
    context.scene.collection.children.link(root)
    root["ddrwii_bin_path"] = bin_path

    zmb_members = [(m, p) for m, p in files.items() if p.lower().endswith(".zmb")]

    def tpl_for(member):
        base = member.rsplit(".", 1)[0]
        for cand in (base + ".tpl", base + ".TPL"):
            if cand in files:
                return files[cand]
        return ""

    col_members = [(m, p) for m, p in zmb_members if zmb_wii.stage_category(m) == "COL"]
    col_zmb = None
    if col_members:
        with open(col_members[0][1], "rb") as fh:
            col_zmb = zmb.parse(fh.read())
    placements = {}
    if col_zmb is not None:
        placements = {n: m for n, m in _node_world_blender(col_zmb).items()
                      if n.startswith("OBJSET_")}

    objects_root = placements_coll = None
    placed = unplaced = 0
    for member, path in zmb_members:
        cat = zmb_wii.stage_category(member)
        if cat == "COL":
            if not options.get("import_collision", True):
                continue
            coll = _import_member(context, path, tpl_for(member), options, root)
            _tag_collection(coll, bin_path, member)
            if coll is not None:
                _set_visibility(context, coll, hide=True)
            continue
        if cat.startswith("OBJ"):
            if objects_root is None:
                objects_root = bpy.data.collections.new(f"{stem}_object_models")
                root.children.link(objects_root)
                placements_coll = bpy.data.collections.new(f"{stem}_objects")
                root.children.link(placements_coll)
            proto = _import_member(context, path, tpl_for(member), options, objects_root)
            _tag_collection(proto, bin_path, member)
            if proto is None:
                continue
            key = zmb_wii.object_key(member)
            proto["ddrwii_object_key"] = key
            spots = [(n, m) for n, m in sorted(placements.items())
                     if zmb_wii.objset_matches(key, n)]
            if not spots:
                unplaced += 1
                _set_visibility(context, proto, exclude=True)
                continue
            # The model stays at the origin (the stage exporter writes world
            # space, so moving it would bake the placement into the export);
            # every placement is an instance of it.
            for name, matrix in spots:
                inst = bpy.data.objects.new(name, None)
                inst.instance_type = "COLLECTION"
                inst.instance_collection = proto
                inst.matrix_world = matrix
                inst["ddrwii_objset"] = name
                placements_coll.objects.link(inst)
            _set_visibility(context, proto, exclude=True)
            placed += len(spots)
            continue
        coll = _import_member(context, path, tpl_for(member), options, root)
        _tag_collection(coll, bin_path, member)

    if col_zmb is not None and options.get("import_locators", True):
        loc = bpy.data.collections.new(f"{stem}_locators")
        root.children.link(loc)
        _locator_empties(context, col_zmb, loc)
        _set_visibility(context, loc, hide=True)

    from . import ui_stage_params
    n_cams = ui_stage_params.import_stage_extras(context, bin_path, files, root, col_zmb,
                                                 stem, report)

    msg = f"Imported {len(zmb_members)} model(s) from {os.path.basename(bin_path)}"
    if n_cams:
        msg += f"; {n_cams} camera clip(s)"
    if placed:
        msg += f"; {placed} object placement(s) from OBJSET_ nodes"
    if unplaced:
        msg += f"; {unplaced} object model(s) have no OBJSET_ node"
    if objects_root is not None:
        _set_visibility(context, objects_root, exclude=True)
    report({"INFO"}, msg)
    return root


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def load(context, filepath, *, load_textures=True, shading_style="GAME",
         texture_bin="", import_collision=True, import_locators=True, report=None):
    report = report or (lambda level, msg: print(*level, msg))
    filepath = os.path.abspath(bpy.path.abspath(filepath))
    options = {"load_textures": load_textures, "shading_style": shading_style,
               "import_collision": import_collision, "import_locators": import_locators}
    archive = zmb_wii.parse_file(filepath)
    leaves = list(zmb_wii.walk(archive))
    has_zmb = any(e.kind == "ZMB" for _m, e in leaves)
    if not has_zmb:
        if any(e.kind == "TPL" for _m, e in leaves):
            model = _model_bin_for(filepath)
            if model is None:
                raise RuntimeError("This .bin only holds textures and no model .bin "
                                   "(…0.bin / …00.bin) was found next to it")
            return _load_character(context, model, filepath, options, report)
        raise RuntimeError("This .bin holds no ZMB models")
    if any(zmb_wii.stage_category(m) for m, e in leaves if e.kind == "ZMB"):
        return _load_stage(context, filepath, archive, options, report)
    texture_bin = os.path.abspath(bpy.path.abspath(texture_bin)) if texture_bin else ""
    return _load_character(context, filepath, texture_bin, options, report)
