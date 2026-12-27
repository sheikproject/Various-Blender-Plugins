"""The export: takes the model's collections and writes the .tpr, the .cat and a stage's files."""

from collections import Counter
from pathlib import Path
import json
import os
import struct

import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import options as export_options
from .budgets import COSTUME_BUDGETS
from .buffers import (
    _decl_material_blocks, _decode_strip_triangles, _rewrite_mesh_slot, _shrink_hidden_slots,
    _zero_mesh_slot)
from .cleanup import _remove_unused_materials
from .material_blocks import (
    _add_material_blocks, _material_layer_plan, _plain_template, _rebuild_block_layers, _src_block_addr)
from .material_match import _block_bytes, _block_texture_list, _match_original_block
from .new_mesh import _build_decl_mesh
from .object_info import (
    _add_objinfo_records, _mdlinfo_resource, _set_block_record_pass, _sync_objinfo_masks, _update_bounds)
from .originals import _keep_original, _source_tpr_bytes
from .scene import (
    _body_bone, _cloth_fallback_bone, _eye_game_bone, _file_pieces, _iter_model_objects, _mesh_tier,
    _object_joint, _plain_name, _repair_attached_bones, _split_long_edges, _stage_nodes_to_world,
    _world_matrix)
from .tangents import (
    _NeedTangentDecls, _add_tangent_decl, _make_decl_writable, _plain_decl_template, _prop_template,
    _resequence_vbufs, _tangent_template, _uv2_decl_template,
    _color_decl_template, _is_color_decl)
from .textures import (
    _WRITABLE_TEXTURE_FORMATS, _add_textures, _image_rgba, _linear_to_srgb, _normal_alpha_mask,
    _normal_map_pixels, _repair_normals, _write_texture)
from .vertex_layouts import (
    SHADER_LAYOUT, _decl_layout, _layout_mismatches, _material_layout_need, _material_wants_tangents)
from ..faces.morphs import _MPP_LABELS, _mpp_any, _mpp_labels, _mpp_points_object, _rewrite_mpv
from ..formats.bones import BODY_PARENT, BONES_NAMES
from ..formats.cat_morphs import mpp_decode_entry, parse_cat_mpv_mpp
from ..formats.cat_physics import parse_cat_pendulums
from ..formats.cat_xtreme2 import doa4_cat_for
from ..formats.resources import (
    _decl_info, _find_model_bases, _read_resource_data_offsets, _repack_pool, _resource_capacity_map,
    _texture_entries, _texture_region_starts)
from ..formats.untile import _tile360_chunks
from ..formats.vertex import D3D_FLOAT2, D3D_FLOAT3, _blender_to_game_axes, _game_to_blender_axes, _pack_dtype
from ..materials.animated import _ANIM_SCROLL, _anim_bake, _anim_restore, _put_scroll
from ..materials.game_values import (
    _apply_transparency, _material_cull, _material_shine, _material_transparency, _scroll_values)
from ..materials.nodes import FORMAT_INFO
from ..materials.shine import (
    GAME_SHINE_ALL, GAME_SHINE_CHAR, _LISTED_SHINE, _MAT_RECORD, _keep_own_shine, _shine_key,
    cat_shine_list, game_shine_table)
from ..materials.sources import (
    _TEX_FP_CACHE, _alpha_at_faces, _image_has_alpha, _image_is_original, _material_images, _own_spec,
    _pow2_size, _texture_names, _texture_node_image)
from ..physics.bust import _bust_bones, _bust_weight
from ..physics.cat_edit import (
    _cat_lists_into_swing, _deleted_physics_entries, _drop_physics_entries, _rewrite_node_physics,
    _rewrite_swing_chains, _swing_ids)
from ..physics.chain_bones import _newchain_bones
from ..physics.chain_presets import NEWCHAIN_BASE
from ..physics.chain_settings import _write_orig_chain_edits
from ..physics.cloth import (
    _add_cloth_pieces, _cat_add_slots, _cloth_fighter_bone, _cloth_joint, _cloth_objects,
    _cloth_parent_faces)
from ..physics.cloth_format import CLOTH_SID_BASE, _CLOTH_COPY_PTS
from ..physics.collision_shapes import (
    _coll_all_deleted, _coll_clean_name, _coll_user_shapes, _panel_leg_shapes, _torso_shape,
    _write_cat_collisions, parse_cat_collision_lists)
from ..physics.model_cat import _model_cat
from ..physics.new_chains import _add_new_chains, _newchain_defs
from ..physics.taunt_effects import _add_effects_to_cat, _pictures_glow, effect_defs, effect_objects
from ..physics.props import _add_prop_object, _add_props_to_cat
from ..stage.collision_export import _coll_imported_parts, export_stage_collision
from ..stage.mod_files import _stage_doa4mods_section, _stage_file_code
from ..stage.stage_objects import (
    STAGE_ALWAYS_DRAWN_OBJECTS, STAGE_BACKGROUND_OBJECTS, STAGE_DRAWN_OBJECTS, STAGE_EFFECT_OBJECTS,
    STAGE_NOT_DRAWN_OBJECTS)
from ..stage.xex_patches import (
    FREE_STAGE_SLOTS, STAGE_FILE_SIZE_SITES, _coll_apply_xex, _stage_sizes_apply_xex, _xex_find,
    _xex_stage_menu)


def export_model(*args, **kwargs):
    """Export (see _export_model_impl). v3.66.0: when normal-mapped faces land
    in an object without a declaration with tangents, the export runs once
    more with such a declaration added to it."""
    # Each object asks once per kind; 4mod with wings needs 4 rounds (3 were allowed: export failed)
    notes = []
    model_col = kwargs.get('model_col', args[1] if len(args) > 1 else None)
    undo = _anim_bake(model_col, notes)
    try:
        for _run in range(16):
            try:
                report = _export_model_impl(*args, **kwargs)
                break
            except _NeedTangentDecls as need:
                # Also plain declarations (see _plain_decl_template)
                objs = dict(kwargs.get('_tangent_objs') or {})
                objs.update(need.objs)
                kwargs['_tangent_objs'] = objs
        else:
            report = _export_model_impl(*args, **kwargs)
    finally:
        _anim_restore(undo)
    report['warnings'].extend(notes)
    return report


def _parse_index_list(text):
    """'190-195, 71' -> {190, ..., 195, 71}"""
    out = set()
    for part in str(text or '').replace(';', ',').split(','):
        part = part.strip()
        if not part:
            continue
        a, _s, b = part.partition('-')
        try:
            lo = int(a)
            hi = int(b) if b.strip() else lo
        except ValueError:
            continue
        out.update(range(min(lo, hi), max(lo, hi) + 1))
    return out


def _export_model_impl(context, model_col, out_path, allow_grow=True, write_textures=True, lod_mode='OFF',
                       remove_unused=True, game_xex='', stage_slot='', stage_menu='NONE', stage_name='', stage_picture='', stage_below='', stage_hidden=False,
                       _tangent_objs=None,
                       stage_patches='DOA4MODS', stage_split=0.0, stage_keep='',
                       stage_cull='MATERIAL'):
    """Export every mesh in the model's collections into the TPR.

    - An imported mesh (DOA_OBJECT_INDEX/DOA_DECL_INDEX) is written into its
      own declaration, whatever was done to it: edits, deleted/added faces,
      other meshes joined into it.
    - Its materials map back to the declaration's original blocks (game
      texture numbers on the image nodes, else the importer's names); any
      other material gets a NEW material block (cloned from the
      declaration's first block, so the shader matches the vertex format)
      with NEW textures made from its images.
    - A mesh that wasn't imported goes, face by face, to the joint its
      vertex groups weight most (or its parent bone), into that joint's
      piece in the mesh's tier (by collection: High/Low/Shadow/Other).
    - Imported pieces with no mesh left in the scene are hidden.
    - Changed images on original materials are written into their textures.
    Returns a report dict."""
    src = str(model_col['DOA_TPR_FILE'])
    # A stage into another stage slot - files named as that slot's
    stage_slot = str(stage_slot or '').strip().upper()
    if stage_slot and not os.path.basename(src).lower().startswith("stage_"):
        stage_slot = ''
    if stage_slot:
        if stage_slot == 'NEW' and stage_patches != 'DOA4MODS':
            raise ValueError("a new stage only works with the doa4mods plugin: set Loaded by to it")
        # A new stage's files carry its own name, so several can be in the mods folder
        _file_code = _stage_file_code(stage_name) if stage_slot == 'NEW' else stage_slot
        out_path = os.path.join(os.path.dirname(str(out_path)), "stage_%s.tpr" % _file_code)
    _stage_key = ("stage_" + stage_slot) if stage_slot else os.path.splitext(os.path.basename(src))[0]
    export_options.is_stage = _stage_key.lower().startswith("stage_")
    export_options.stage_cull = stage_cull if export_options.is_stage else 'MATERIAL'
    # Stages for doa4mods - files + a doa4lr.ini section, the xex is never touched
    _mods = os.path.basename(src).lower().startswith("stage_") and stage_patches == 'DOA4MODS'
    # A DOAX2 .cat is read through its DOA4 conversion (cache
    # folder); made again when the cache was cleared
    _cs = str(model_col.get("DOA_CAT_SOURCE", ""))
    if (model_col.get("DOA_CAT_FLAVOR") == 'DOAX2' and _cs and os.path.isfile(_cs)
            and not os.path.isfile(str(model_col.get("DOA_CAT_FILE", "")))):
        model_col["DOA_CAT_FILE"] = doa4_cat_for(_cs, src, model_col)
    raw, base_path = _source_tpr_bytes(model_col, src)
    _rep_bones = _repair_attached_bones(next((o for o in _iter_model_objects(model_col) if o.type == 'ARMATURE'), None),
                                        raw, 0x0C)
    if _rep_bones:
        print("DOA4 export: put back to where the file has them:", ", ".join(_rep_bones), "(and the collision shapes)")
    _LISTED_SHINE.clear()
    for _t in (GAME_SHINE_ALL, cat_shine_list(_model_cat(model_col))) + tuple(GAME_SHINE_CHAR.values()):
        _LISTED_SHINE.update(_t)
    _MAT_RECORD.clear()
    _tab = game_shine_table(src, _model_cat(model_col))
    for _m in {sl.material for o_ in model_col.all_objects for sl in o_.material_slots if sl.material is not None}:
        if "DOA_CULL" in _m and (_m.doa_shine_custom or _m.doa_color_custom):
            _a = _src_block_addr(raw, 0x0C, _m)
            _e = _tab.get(_shine_key(struct.unpack_from('>4f', raw, _a + 0xA0))) if _a is not None else None
            if _e:
                _MAT_RECORD[_m.name] = _e
    old_size = len(raw)
    # A free slot's code draws a fixed object list; a tpr with fewer objects
    # makes it draw past the end (AG1N on POL's 16 objects in MT, which draws 0-36:
    # the console powered off) - refuse instead of writing such a file
    if stage_slot in FREE_STAGE_SLOTS:
        _nobj = struct.unpack_from(">L", raw, _find_model_bases(raw, 0x0C)[0] + 0x14)[0]
        _need = max(FREE_STAGE_SLOTS[stage_slot][2]) + 1
        if _nobj < _need:
            raise ValueError("stage slot %s draws objects up to %d, but %s has only %d objects - import a stage "
                             "with at least %d objects as the base (or pick a slot that draws fewer)"
                             % (stage_slot, _need - 1, os.path.basename(src), _nobj, _need))
    # Declarations with tangents for objects that had none
    _tan_notes = []
    # Keys are an object (tangent / plain declaration) or (object, 'uv2')
    for _tok, (_tk, _tw, _tl) in sorted((_tangent_objs or {}).items(),
                                         key=lambda kv: (kv[0], 0) if isinstance(kv[0], int) else (kv[0][0], 1)):
        _to = _tok if isinstance(_tok, int) else _tok[0]
        try:
            _lay_ = _decl_layout(_decl_info(raw, 0x0C, _find_model_bases(raw, 0x0C)[0], _tk[0], _tk[1]))
            _plain_ = _lay_ != 'tan'
            _painted_ = len(_tk) > 2 and _tk[2] == 'col'
            if len(_tk) > 2:
                _lay_ = 'uv2'
            _nd = _add_tangent_decl(raw, 0x0C, _to, _tk[:2] if _painted_ else _tk, writable=_tw, like_decl=_tl)
            if _painted_:
                _tan_notes.append("object %d got a declaration with vertex colours (decl %d, laid out as object %d decl "
                                  "%d) for its painted light" % (_to, _nd, _tk[0], _tk[1]))
            elif _lay_ == 'uv2':
                _tan_notes.append("object %d got a 2-UV declaration (decl %d, laid out as object %d decl %d%s) for "
                                  "its materials with a specular / environment map and no normal map (shaders 0x28 / "
                                  "0x0C read that layout only)" % (_to, _nd, _tk[0], _tk[1], ", writable" if _tw else ""))
            elif _plain_:
                _tan_notes.append("object %d got a plain declaration (decl %d, laid out as object %d decl %d%s) so "
                                  "materials without a normal map draw as they are (colour only), not with the "
                                  "normal-mapped shader" % (_to, _nd, _tk[0], _tk[1], ", writable" if _tw else ""))
            else:
                _tan_notes.append("object %d got a declaration with tangents (decl %d, laid out as object %d decl %d%s) "
                                  "so its normal-mapped faces keep their normal map" % (_to, _nd, _tk[0], _tk[1],
                                                                                       ", writable" if _tw else ""))
        except Exception as exc:
            _tan_notes.append("object %d: no declaration with tangents could be added (%s) - its normal-mapped "
                              "faces lose the normal map" % (_to, exc))
    orig_raw = bytes(raw)
    swing_out = {}                # (object, decl) -> [(vertex, chain * 256 + joint)]
    cloth_polys = {}              # v3.49.0: (object, decl) -> [(polygon, triangle)] of cloth vertices
    xprbase = 0x0C
    model_objects = list(_iter_model_objects(model_col))
    arm_obj = next((o for o in model_objects if o.type == 'ARMATURE'), None)
    # Detachable props get objects of their own (_add_prop_object)
    prop_keys, prop_defs = {}, []
    prop_low = {}
    _prop_notes = []
    for ob_ in model_objects:
        if ob_.type == 'MESH' and ob_.get("DOA_PROP") and 'DOA_OBJECT_INDEX' not in ob_ and len(ob_.data.polygons):
            # A reflection never needs tangents, even with a normal map (the tiara lost it)
            tangent = any(_material_layout_need(m_) == 'tan' for m_ in ob_.data.materials)
            if tangent:
                for m_ in ob_.data.materials:
                    im_ = _material_images(m_).get('env') if m_ is not None else None
                    if im_ is not None and tuple(im_.size) != (0, 0):
                        _prop_notes.append("%s: %s's reflection is not written - another material of this prop has a normal "
                                           "map (a prop has one vertex layout); separate them into two props" % (ob_.name, m_.name))
            tk = _prop_template(raw, xprbase, tangent)
            if tk is None and tangent:
                tk = _prop_template(raw, xprbase, False)
            if tk is None:
                raise ValueError("%s: this model has no object to copy a prop object from" % ob_.name)
            n_ = _add_prop_object(raw, xprbase, tk, uv2=not tangent and any(
                _material_layout_need(m_) == 'uv2' for m_ in ob_.data.materials))
            prop_keys[ob_.name] = (n_, 0)
            # The low-detail object of the second record pair (the
            # shipped hats have their own; one shared object crashed the game
            # at stage transitions)
            # Laid out as a LOW-detail model - every shipped low piece and
            # low prop (6600+ blocks) is position/normal/UV (0x20 colour, 0x01, 0x0C),
            # never tangents. AODLARA's glasses (0x3C, 60-byte vertices) as their own
            # low object crashed the game at stage transitions (far camera = low models)
            tk_low = _prop_template(raw, xprbase, False)
            if tk_low is None:
                tk_low = tk
                report_notes_ = "%s: no plain object to copy the low-detail prop from - it uses the high one's layout"
                _prop_notes.append(report_notes_ % ob_.name)
            prop_low[ob_.name] = (_add_prop_object(raw, xprbase, tk_low), 0)
    # The pictures of the taunt effects: an object each, drawn only by the effect's own record
    taunt_fx = []                       # (effect, its places, its objects)
    for fx_, (pics_, places_) in effect_objects(model_objects).items():
        pics_ = [o for o in pics_ if 'DOA_OBJECT_INDEX' not in o]
        if not pics_ or not places_:
            if pics_ or places_:
                _prop_notes.append("taunt %s: %s - it is left out" % (fx_.lower(), "nothing says where it goes" if pics_
                                                                      else "its picture is gone"))
            continue
        for ob_ in pics_:
            tk = _prop_template(raw, xprbase, False)
            if tk is None:
                raise ValueError("%s: this model has no object to copy a taunt effect's picture from" % ob_.name)
            prop_keys[ob_.name] = (_add_prop_object(raw, xprbase, tk), 0)
        taunt_fx.append((fx_, places_, [prop_keys[o.name][0] for o in pics_]))
    _prop_objs = {k[0] for k in prop_keys.values()} | {k[0] for k in prop_low.values()}
    # stage collision objects (DOA_COLL_KIND) are reference data for the
    # sXX_dat.bin, never model geometry
    # Nor the animated-texture previews (one quad cycling the
    # frames of a frame set; the frames themselves stay in their object)
    meshes = [o for o in model_objects if o.type == 'MESH' and 'DOA_COLL_KIND' not in o
              and not o.get('DOA_ANIM_PREVIEW')]
    registry = [tuple(int(x) for x in p) for p in json.loads(model_col.get('DOA_IMPORTED_SLOTS', '[]'))]
    cleanname = str(model_col.get("DOA_MODEL_NAME", os.path.splitext(os.path.basename(src))[0]))
    report = {'written': [], 'hidden': [], 'new_blocks': 0, 'new_textures': 0,
              'textures_written': [], 'warnings': [], 'unassigned_triangles': 0}
    _TEX_FP_CACHE.clear()
    report['_game_xex'] = bpy.path.abspath(game_xex) if game_xex else ''

    tagged = [o for o in meshes if 'DOA_DECL_INDEX' in o and str(o.get('DOA_TPR_FILE', '')) == src]
    untagged = [o for o in meshes if o not in tagged]

    # Vertices added to a piece the face morphs reshape go to a
    # carrier piece (the game does not draw them there); when they hang on
    # the file's own chains (ryu01: two more ponytails joined into the head,
    # weighted to the ponytail chains) the carrier needs writable copies -
    # the chains are copied onto it after the geometry
    if arm_obj is not None:
        _pcs2 = None
        _mph2 = set()
        _sw_groups = {b.name for b in arm_obj.data.bones if b.get("DOA_SWING_CHAIN") is not None
                      or b.get("DOA_NEWCHAIN") is not None}
        for _o in meshes:
            if 'DOA_OBJECT_INDEX' not in _o or str(_o.get('DOA_TPR_FILE', '')) != src or not _sw_groups:
                continue
            if not any(g.name in _sw_groups for g in _o.vertex_groups):
                continue
            _k = (int(_o['DOA_OBJECT_INDEX']), int(_o['DOA_DECL_INDEX']))
            try:
                _di = _decl_info(raw, xprbase, _find_model_bases(raw, xprbase)[0], _k[0], _k[1])
            except Exception:
                continue
            if len(_o.data.vertices) <= int(_di['vert_count']):
                continue
            if _pcs2 is None:
                _pcs2 = _file_pieces(raw, xprbase, _model_cat(model_col),
                                     str(model_col.get("DOA_MODEL_NAME", "")), arm_obj)
                try:
                    for e in parse_cat_mpv_mpp(_model_cat(model_col)):
                        dec = mpp_decode_entry(e)
                        if dec:
                            for g in dec['groups']:
                                for d_, _off in g:
                                    _mph2.add((int(dec['obj']), int(d_)))
                except Exception:
                    pass
            if _k not in _mph2:
                continue
            _j = _object_joint(_o, arm_obj)
            _cands = []
            for k_, pc_ in sorted(_pcs2.items()):
                b_ = pc_['bone']
                if k_ in _mph2 or pc_['tier'] != 'high':
                    continue
                if pc_['joint'] == _j:
                    _off = (pc_['placement'].translation - _pcs2[_k]['placement'].translation).length > 1e-3
                    _cands.append(((_off, 0, k_), k_))
                    continue
                if b_ is None:
                    continue
                if b_.name == _j:
                    _cands.append(((bool(pc_['blends']), 0, k_), k_))
                elif (b_.parent is not None and b_.parent.name == _j
                      and (b_.head_local - b_.parent.head_local).length < 1e-4):
                    _cands.append(((bool(pc_['blends']), 1, k_), k_))
            _cands.sort()
            _mdl0 = _find_model_bases(raw, xprbase)[0]
            if _cands and not any(_decl_info(raw, xprbase, _mdl0, k_[0], k_[1]).get('extra')
                                  for _r, k_ in _cands if _r[0] == _cands[0][0][0]):
                try:
                    if _make_decl_writable(raw, xprbase, _cands[0][1]):
                        report['warnings'].append("physics: %s got writable copies for the chain vertices added "
                                                  "to %s" % (_pcs2[_cands[0][1]]['name'], _o.name))
                except Exception as exc:
                    report['warnings'].append("physics: could not give %s writable copies (%s)"
                                              % (_pcs2[_cands[0][1]]['name'], exc))

    # A chain made in Blender needs a piece on its body bone the
    # game lets physics write (writable copies, no morph); a bone without
    # one gets it here, before anything is planned
    _ncb = _newchain_bones(arm_obj) if arm_obj is not None else {}
    _catp = _model_cat(model_col)
    if _ncb:
        _pcs = _file_pieces(raw, xprbase, _catp, str(model_col.get("DOA_MODEL_NAME", "")), arm_obj)
        _mph = set()
        _cw = set()
        if _catp and os.path.isfile(_catp):
            try:
                for e in parse_cat_mpv_mpp(_catp):
                    dec = mpp_decode_entry(e)
                    if dec:
                        for g in dec['groups']:
                            for d, _off in g:
                                _mph.add((int(dec['obj']), int(d)))
            except Exception:
                pass
        _mdl0 = _find_model_bases(raw, xprbase)[0]
        _done = set()
        # A mesh named after a piece on the chain's body bone keeps
        # its chain faces - that piece gets the writable copies
        # (kat_meshes_separated: the hair in tin00-Head_01 and the scarf in
        # tin00-Chest_01 were moved into Head* / Chest*)
        _byname = {pc['name']: k for k, pc in _pcs.items() if pc['tier'] == 'high'}
        _chain_grp = {b.name: cid for cid, bl in _ncb.items() for b in bl}
        _named_for = {}
        for _o in meshes:
            if not _o.vertex_groups:
                continue
            if 'DOA_OBJECT_INDEX' in _o:
                # An imported piece given a chain (Chain From Mesh on a
                # DOAX2 tail / ears) gets the writable copies itself
                _k = (int(_o['DOA_OBJECT_INDEX']), int(_o.get('DOA_DECL_INDEX', 0)))
                if _k not in _pcs or _pcs[_k]['tier'] != 'high':
                    continue
            else:
                _k = _byname.get(_plain_name(_o.name))
            if _k is None:
                continue
            if _k in _mph:
                # a morphed piece replaced by a mesh without morph shape keys
                # (its original mesh deleted): the morph is left with no
                # points, the chain can have the piece
                _orig_here = any(int(o_.get('DOA_OBJECT_INDEX', -1)) == _k[0] and int(o_.get('DOA_DECL_INDEX', -1)) == _k[1]
                                 for o_ in meshes)
                _sk = _o.data.shape_keys
                if _orig_here or (_sk is not None and _mpp_any(_o.data)):
                    continue
            _gi = {g.index: g.name for g in _o.vertex_groups if g.name in _chain_grp}
            if not _gi:
                continue
            _hit = Counter(_chain_grp[_gi[g.group]] for v in _o.data.vertices for g in v.groups
                           if g.group in _gi and g.weight > 0.0)
            for _cid in _hit:
                _b0 = _ncb[_cid][0]
                if _b0.parent is not None and _body_bone(arm_obj, _b0.parent.name) == _pcs[_k]['joint']:
                    _named_for.setdefault(_cid, Counter())[_k] += _hit[_cid]
        for _cid, _cnt in sorted(_named_for.items()):
            _k = _cnt.most_common(1)[0][0]
            _mdl0 = _find_model_bases(raw, xprbase)[0]
            if not _decl_info(raw, xprbase, _mdl0, _k[0], _k[1]).get('extra'):
                try:
                    if _make_decl_writable(raw, xprbase, _k):
                        report['warnings'].append("physics: %s got writable copies so its chains can move"
                                                  % _pcs[_k]['name'])
                except Exception as exc:
                    report['warnings'].append("physics: could not give %s writable copies (%s)"
                                              % (_pcs[_k]['name'], exc))
            _done.add(_pcs[_k]['joint'])
        report['_chain_piece'] = {cid: c.most_common(1)[0][0] for cid, c in _named_for.items()}
        for _cid, _bs in sorted(_ncb.items()):
            _body = _body_bone(arm_obj, _bs[0].parent.name) if _bs[0].parent else None
            if _body is None or _body in _done:
                continue
            _cands = [k for k, pc in sorted(_pcs.items()) if pc['tier'] == 'high' and pc['joint'] == _body
                      and k not in _mph and k[0] not in _prop_objs]
            if not _cands:
                continue
            _mdl0 = _find_model_bases(raw, xprbase)[0]
            if any(_decl_info(raw, xprbase, _mdl0, k[0], k[1]).get('extra') for k in _cands):
                continue
            # the biggest piece that is not blended (rigid on the bone)
            _cands.sort(key=lambda k: (bool(_pcs[k].get('blends')),
                                       -int(_decl_info(raw, xprbase, _mdl0, k[0], k[1])['vert_count'])))
            try:
                if _make_decl_writable(raw, xprbase, _cands[0]):
                    _done.add(_body)
                    report['warnings'].append("physics: %s got writable copies so its chains can move (%s)"
                                              % (_pcs[_cands[0]]['name'], _body))
            except Exception as exc:
                report['warnings'].append("physics: could not give %s writable copies (%s)"
                                          % (_pcs[_cands[0]]['name'], exc))

    # Cloth made in Blender goes in one high-poly piece on its body
    # bone that the game writes (writable copies, no morph); the best one
    # gets the copies when none has them
    _CLOTH_COPY_PTS.clear()      # Filled by _swing_ids this export
    # The model's morph names, so shape keys named like the
    # importer's ("Eyes - Blink") count on any mesh (a new head has no
    # name table of its own - tin03's new body exported no face morphs)
    _MPP_LABELS.clear()
    try:
        _cp_ = _model_cat(model_col)
        if _cp_ and os.path.isfile(_cp_):
            _MPP_LABELS.update(_mpp_labels(_cp_, str(model_col.get("DOA_CLEAN_NAME", "") or
                                                     model_col.get("DOA_MODEL_NAME", "") or "")))
    except Exception:
        pass
    _cobs = _cloth_objects(meshes) if arm_obj is not None else {}
    report['_cloth_piece'] = {}
    if _cobs:
        _pcs = _file_pieces(raw, xprbase, _catp, str(model_col.get("DOA_MODEL_NAME", "")), arm_obj)
        _mph = set()
        if _catp and os.path.isfile(_catp):
            try:
                for e in parse_cat_mpv_mpp(_catp):
                    dec = mpp_decode_entry(e)
                    if dec:
                        for g in dec['groups']:
                            for d, _off in g:
                                _mph.add((int(dec['obj']), int(d)))
            except Exception:
                pass
        for _n, _o in sorted(_cobs.items()):
            # _make_decl_writable (run for the previous cloth object) inserts a
            # resource entry + buffers, which moves the MdlGeo chunk: a base read
            # once before the loop is stale from the second cloth object on and
            # _decl_info then reads garbage ("Object N has no declaration block")
            _mdl0 = _find_model_bases(raw, xprbase)[0]
            _fb = _cloth_fighter_bone(_cloth_joint(_o, arm_obj) or _cloth_fallback_bone(_o, arm_obj))
            # A forearm sleeve goes whole into the upper arm (hak08)
            if _fb and _fb.endswith("ForeArm") and BODY_PARENT.get(_fb):
                _fb = BODY_PARENT[_fb]
            _cands = [k for k, pc in sorted(_pcs.items()) if pc['tier'] == 'high' and _fb is not None
                      and _cloth_fighter_bone(pc['joint']) == _fb and k not in _mph
                      and k[0] not in _prop_objs]
            # Only a piece whose vertex layout the cloth's materials'
            # shaders read (v3.80.0's 2-UV declaration on tin01's Chest took
            # the jacket flaps' normal-mapped cloth from Chest*, and the faces
            # then landed in the bust-morphed Chest piece)
            _cneed = {_material_layout_need(s_.material) for s_ in _o.material_slots if s_.material is not None}
            _cneed = 'tan' if 'tan' in _cneed else ('uv2' if 'uv2' in _cneed else None)
            if _cneed is not None:
                _fit = [k for k in _cands if _decl_layout(_decl_info(raw, xprbase, _mdl0, k[0], k[1])) == _cneed]
                _cands = _fit or _cands
            if not _cands:
                # Every piece on that bone is face-morphed (ayaAA's Head): the object gets a
                # writable declaration of its own for the cloth (the export runs again)
                _own = [k for k, pc in sorted(_pcs.items()) if pc['tier'] == 'high' and _fb is not None
                        and _cloth_fighter_bone(pc['joint']) == _fb and k[0] not in _prop_objs]
                if _own and (_tangent_objs is None or _own[0][0] not in _tangent_objs):
                    _tk = (_tangent_template(raw, xprbase, False) if _cneed == 'tan'
                           else _plain_decl_template(raw, xprbase, False))
                    if _tk is None:
                        _tk = _tangent_template(raw, xprbase, False) or _plain_decl_template(raw, xprbase, False)
                    if _tk is None:
                        _tk = _own[0]     # the piece's own layout
                    if _tk is not None:
                        raise _NeedTangentDecls({_own[0][0]: (_tk, True, _own[0][1])})
                report['warnings'].append("cloth %s: no high-poly piece on %s the game can move - left static"
                                          % (_o.name, _fb or "its bone"))
                continue

            def _rank(k):
                di_ = _decl_info(raw, xprbase, _mdl0, k[0], k[1])
                return (0 if di_.get('extra') else 1, 1 if _pcs[k]['name'].rstrip('_0123456789').endswith(('*', '#')) else 0,
                        bool(_pcs[k].get('blends')), -int(di_['vert_count']), k)
            _k = min(_cands, key=_rank)
            if not _decl_info(raw, xprbase, _mdl0, _k[0], _k[1]).get('extra'):
                try:
                    if _make_decl_writable(raw, xprbase, _k):
                        report['warnings'].append("cloth: %s got writable copies so %s can move"
                                                  % (_pcs[_k]['name'], _o.name))
                except Exception as exc:
                    report['warnings'].append("cloth: could not give %s writable copies (%s)" % (_pcs[_k]['name'], exc))
                    continue
            report['_cloth_piece'][_n] = _k
            # A forearm sleeve's upper-arm half goes in the upper
            # arm's own piece (its own cloth there, pinned on that bone)
            _pb = BODY_PARENT.get(_fb) if _fb and _fb.endswith("ForeArm") else None
            if _pb:
                _mdl0 = _find_model_bases(raw, xprbase)[0]
                _c2 = [k for k, pc in sorted(_pcs.items()) if pc['tier'] == 'high'
                       and _cloth_fighter_bone(pc['joint']) == _pb and k not in _mph and k[0] not in _prop_objs]
                if _c2:
                    _kp = min(_c2, key=_rank)
                    _ok = True
                    if not _decl_info(raw, xprbase, _mdl0, _kp[0], _kp[1]).get('extra'):
                        try:
                            if _make_decl_writable(raw, xprbase, _kp):
                                report['warnings'].append("cloth: %s got writable copies so %s can move"
                                                          % (_pcs[_kp]['name'], _o.name))
                        except Exception as exc:
                            _ok = False
                            report['warnings'].append("cloth: could not give %s writable copies (%s)"
                                                      % (_pcs[_kp]['name'], exc))
                    if _ok:
                        report.setdefault('_cloth_piece_par', {})[_n] = _kp
                        for _tier in ('low',):
                            _tc = [k for k, pc in sorted(_pcs.items()) if pc['tier'] == _tier
                                   and _cloth_fighter_bone(pc['joint']) == _pb and k not in _mph]
                            _same = [k for k in _tc if (_pcs[k]['placement'].translation
                                                        - _pcs[_kp]['placement'].translation).length < 1e-4]
                            if not _same:
                                continue
                            _kl = _same[0]
                            report.setdefault('_cloth_piece_lod_par', {})[(_n, _tier)] = _kl
                            if not _decl_info(raw, xprbase, _find_model_bases(raw, xprbase)[0],
                                              _kl[0], _kl[1]).get('extra'):
                                try:
                                    _make_decl_writable(raw, xprbase, _kl)
                                except Exception as exc:
                                    report['warnings'].append("cloth: could not give %s writable copies (%s)"
                                                              % (_pcs[_kl]['name'], exc))
            # The low copy (rebuild ON) goes in a low piece on the
            # same bone with the same placement, which the second GRID_WRITE
            # moves (as 129 of 173 shipped pieces do); shadow stays rigid
            for _tier in ('low', 'shadow'):
                _tc = [k for k, pc in sorted(_pcs.items()) if pc['tier'] == _tier
                       and _cloth_fighter_bone(pc['joint']) == _fb and k not in _mph]
                if not _tc:
                    continue
                _same = [k for k in _tc if (_pcs[k]['placement'].translation
                                            - _pcs[_k]['placement'].translation).length < 1e-4]
                _kl = min(_same or _tc, key=lambda k: (0 if _decl_info(raw, xprbase, _find_model_bases(raw, xprbase)[0],
                                                                      k[0], k[1]).get('extra') else 1, k))
                report.setdefault('_cloth_piece_lod', {})[(_n, _tier)] = _kl
                if _tier == 'low' and _same and not _decl_info(raw, xprbase, _find_model_bases(raw, xprbase)[0],
                                                               _kl[0], _kl[1]).get('extra'):
                    try:
                        _make_decl_writable(raw, xprbase, _kl)
                    except Exception as exc:
                        report['warnings'].append("cloth: could not give %s writable copies (%s)"
                                                  % (_pcs[_kl]['name'], exc))

    # Chains made in Blender move the low-poly copy too (rebuild ON):
    # the low piece on each chain's body bone gets writable copies
    if _ncb and lod_mode == 'ON':
        _pcs_l = _file_pieces(raw, xprbase, _catp, str(model_col.get("DOA_MODEL_NAME", "")), arm_obj)
        _done_l = set()
        for _cid, _bs in sorted(_ncb.items()):
            _body = _body_bone(arm_obj, _bs[0].parent.name) if _bs[0].parent else None
            _fb = _cloth_fighter_bone(_body) if _body else None
            if _fb is None:
                continue
            for _k in sorted(_pcs_l):
                if (_k in _done_l or _pcs_l[_k]['tier'] != 'low' or _cloth_fighter_bone(_pcs_l[_k]['joint']) != _fb
                        or _k[0] in _prop_objs):
                    continue
                _done_l.add(_k)
                if not _decl_info(raw, xprbase, _find_model_bases(raw, xprbase)[0], _k[0], _k[1]).get('extra'):
                    try:
                        if _make_decl_writable(raw, xprbase, _k):
                            report['warnings'].append("physics: %s got writable copies so the chains move the low "
                                                      "poly too" % _pcs_l[_k]['name'])
                    except Exception as exc:
                        report['warnings'].append("physics: could not give %s writable copies (%s)"
                                                  % (_pcs_l[_k]['name'], exc))

    mdlbase, tmcloffs = _find_model_bases(raw, xprbase)

    def decl_blocks(key):
        decl = _decl_info(raw, xprbase, mdlbase, key[0], key[1])
        mbs = _decl_material_blocks(raw, decl['objbase'], key[1])
        info = [(struct.unpack_from('>L', raw, mb)[0], {t[2] for t in _block_texture_list(raw, mb)})
                for mb in mbs]
        return decl, mbs, info

    # Every declaration in the file, including pieces whose mesh was deleted
    # from the scene: a new body replacing the original pieces goes into
    # their slots (v3.24.1 - before, only pieces still in the scene could
    # receive geometry and everything else was dropped).
    cat_path = _model_cat(model_col)
    pieces = _file_pieces(raw, xprbase, cat_path, cleanname, arm_obj)
    for pn_, pk_ in prop_keys.items():
        po_ = bpy.data.objects[pn_]
        lk_ = prop_low.get(pn_)
        pivot = _world_matrix(po_).to_translation()
        # The game simulates a knocked-off prop as a ball (+0x34
        # radius) around this point; AYA02's mask had its origin at the feet,
        # 47 cm under the head - off the head it swung round that far point
        # ("flies"). An origin outside the mesh's bounds -> the mesh's middle.
        if len(po_.data.vertices):
            W_ = _world_matrix(po_)
            wco = [W_ @ v.co for v in po_.data.vertices]
            lo_ = Vector((min(c.x for c in wco), min(c.y for c in wco), min(c.z for c in wco)))
            hi_ = Vector((max(c.x for c in wco), max(c.y for c in wco), max(c.z for c in wco)))
            m_ = 0.02
            if not all(lo_[i] - m_ <= pivot[i] <= hi_[i] + m_ for i in range(3)):
                pivot = (lo_ + hi_) * 0.5
                report['warnings'].append("prop %s: its origin is off the mesh - pivot at the mesh's middle %s"
                                          % (pn_, tuple(round(x, 3) for x in pivot)))
        for k_, nm_ in ((pk_, "prop " + pn_), (lk_, "prop " + pn_ + " (low)")):
            if k_ is not None and k_ in pieces:
                pieces[k_]['placement'] = Matrix.Translation(pivot)
                pieces[k_]['name'] = nm_
        if po_.get("DOA_FIRE_PICTURE"):
            continue
        bname = str(po_.get("DOA_PROP_BONE", "Head"))
        bone = next((b for b in arm_obj.data.bones if b.name.endswith("-" + bname) and "DOA_HIELAY_INDEX" in b
                     and not b.name.startswith(("lo-", "sh-"))), None) if arm_obj is not None else None
        head = (arm_obj.matrix_world @ bone.head_local) if bone is not None else Vector()
        rel = pivot - head
        prop_defs.append({'name': pn_, 'obj': pk_[0], 'obj_low': lk_[0] if lk_ else pk_[0],
                          'bone': BONES_NAMES.index(bname) if bname in BONES_NAMES else 1,
                          'pos': tuple(_blender_to_game_axes(rel.x, rel.y, rel.z)),
                          'style': 'DROP'})

    # Pieces the CAT reshapes every frame (MPP morphs: aya00 bust jiggle on
    # Chest decls 0-2, finger poses on the hands). The game only draws their
    # ORIGINAL vertices: a fairy joined into aya00-Chest was invisible in
    # game (T3), the same fairy in LeftArm showed (T4). Added geometry for
    # such a piece goes to a "carrier": same tier, not reshaped, driven by
    # the joint's bone or a static child bone at the same point
    # (aya00-Chest* hangs off Chest at the same head and has no motion
    # channel, so with weight 1 on its own bone it moves exactly with the
    # chest).
    locked = set()
    morphed = set()     # Reshaped by the .cat's MPP morphs (faces, jiggle)
    if cat_path and os.path.isfile(cat_path):
        try:
            for e in parse_cat_mpv_mpp(cat_path):
                dec = mpp_decode_entry(e)
                if dec:
                    for g in dec['groups']:
                        for d, _off in g:
                            locked.add((int(dec['obj']), int(d)))
                            morphed.add((int(dec['obj']), int(d)))
        except Exception as exc:
            report['warnings'].append("could not read CAT morph data (%s)" % exc)
        # Swing chains (aya00 hakama cords: Hips decl 0, vertices up to
        # #3077 of 4337) move vertices by byte offset as well; a replaced
        # piece with fewer vertices would be written past its buffer.
        try:
            for c in parse_cat_pendulums(cat_path):
                for grp in c['words']:
                    for w in grp:
                        locked.add((int(c['target_obj']), (w >> 24) & 0x7F))
        except Exception as exc:
            report['warnings'].append("could not read CAT swing chains (%s)" % exc)
    # Every declaration with writable copies (decl +0x20) is written by the
    # game at run time - by the .cat's morphs, swing chains and the physics
    # types not decoded yet (aya00: Hips decl 1, both hands' decl 1, both
    # thighs). Its original vertices keep their slots; new ones go after.
    for key in pieces:
        try:
            if _decl_info(raw, xprbase, mdlbase, key[0], key[1]).get('extra'):
                locked.add(key)
        except Exception:
            pass

    def carrier_for(joint, tier, allow_locked=False):
        """A piece on `joint` (or a static child bone at its head) that
        shows added vertices. v3.43.0 - allow_locked: also a piece the game
        writes at run time (swing chains, cloth: its writable copies) but no
        morph reshapes - those draw vertices added after their own (kas00's
        added skirt, helAA's hair piece), the morphed ones do not (helAA's
        face: a DOA5 ponytail joined into it was invisible and crashed the
        console; aya00's chest fairy)."""
        best = None
        for key, pc in sorted(pieces.items()):
            if key in morphed or pc['tier'] != tier:
                continue
            if key in locked and not allow_locked:
                continue
            b = pc['bone']
            if b is None:
                continue
            if b.name == joint:
                rank = (0, key)
            elif (b.parent is not None and b.parent.name == joint
                  and (b.head_local - b.parent.head_local).length < 1e-4):
                rank = (1, key)
            else:
                continue
            if best is None or rank < best[0]:
                best = (rank, key, pc['name'])
        return best


    # contributions[key] = list of (mesh object, [poly indices], is_owner)
    contributions = {}
    evaluated = {}
    # Geometry is taken with every other modifier applied but Armature
    # modifiers switched off: the undeformed mesh, bit-exact (evaluating
    # the armature in rest position still moves vertices by ~1e-8).
    saved_mods = []
    for ob in meshes:
        for md in ob.modifiers:
            if md.type == 'ARMATURE' and md.show_viewport:
                saved_mods.append(md)
                md.show_viewport = False
    saved_pose = None
    context.view_layer.update()
    deps = context.evaluated_depsgraph_get()
    try:
        for ob in meshes:
            ev = ob.evaluated_get(deps)
            me = ev.to_mesh()
            evaluated[ob.name] = (ob, ev, me)
        if export_options.is_stage and stage_split > 0:
            report['split_triangles'] = _split_long_edges(
                [(ob, evaluated[ob.name][2]) for ob in meshes if 'DOA_OBJECT_INDEX' not in ob], stage_split)
        overflow = []
        # A duplicate of an imported piece keeps its tags, so it counted as the
        # piece itself and was written in its own local coordinates - one moved / rotated
        # as an object (helAB: copied ponytail and bows turned to the sides) landed back on
        # the original in game while its new chain bones were at the sides. A duplicate
        # whose transform differs from the original's is now an added part: written where
        # it is in Blender (relative to the original), weights and chains as they are.
        _ref_of = {}
        for ob in tagged:
            k_ = (int(ob['DOA_OBJECT_INDEX']), int(ob['DOA_DECL_INDEX']))
            if k_ not in _ref_of or _plain_name(ob.name) == ob.name:
                if k_ not in _ref_of or _plain_name(_ref_of[k_].name) != _ref_of[k_].name:
                    _ref_of[k_] = ob
        _moved_dups = []
        for ob in list(tagged):
            k_ = (int(ob['DOA_OBJECT_INDEX']), int(ob['DOA_DECL_INDEX']))
            r_ = _ref_of[k_]
            if r_ is not ob:
                d_ = _world_matrix(ob) - _world_matrix(r_)
                if max(abs(d_[i][j]) for i in range(4) for j in range(4)) > 1e-5:
                    _moved_dups.append((k_, ob))
        if _moved_dups:
            _md = {id(o) for _k, o in _moved_dups}
            tagged = [o for o in tagged if id(o) not in _md]
            for k_, ob in _moved_dups:
                overflow.append((k_, ob, list(range(len(evaluated[ob.name][2].polygons)))))
                report['warnings'].append("%s is a copy of %s moved / rotated as an object: written where it is "
                                          "in Blender (with its own weights)" % (ob.name, _ref_of[k_].name))
        for ob in tagged:
            me = evaluated[ob.name][2]
            key = (int(ob['DOA_OBJECT_INDEX']), int(ob['DOA_DECL_INDEX']))
            polys = list(range(len(me.polygons)))
            if key in locked:
                d = _decl_info(raw, xprbase, mdlbase, key[0], key[1])
                pl = next(((o, dt) for o, dt, u, l, _p in d['layers'] if u == 0x0 and l == 0), None)
                if pl is not None:
                    vb = tmcloffs + _read_resource_data_offsets(raw, xprbase)[0][int(d['vbuf_index'])]
                    ps = len(_pack_dtype(pl[1], (0.0, 0.0, 0.0)))
                    orig = {bytes(raw[vb + i * int(d['vsize']) + pl[0]:vb + i * int(d['vsize']) + pl[0] + ps])
                            for i in range(int(d['vert_count']))}
                    is_orig = [_pack_dtype(pl[1], _blender_to_game_axes(*v.co)) in orig for v in me.vertices]
                    added = [pi for pi in polys if not all(is_orig[v] for v in me.polygons[pi].vertices)]
                    _bb = _bust_bones(arm_obj) if key in morphed else {}
                    if _bb and added:
                        # Added faces weighted to the bust bones stay -
                        # the bust morph is rebuilt to move them too
                        _bc = {}
                        added = [pi for pi in added if not any(_bust_weight(ob, v, _bb, _bc)
                                                               for v in me.polygons[pi].vertices)]
                    if added:
                        j = _object_joint(ob, arm_obj) if arm_obj else None
                        _tier = str(ob.get('DOA_CAT_MODEL_NAME', 'high'))
                        c = None
                        if j and key in morphed:
                            # Added faces on the file's chains -> a
                            # carrier physics can write (chains copied there)
                            _swn = {g.index for g in ob.vertex_groups
                                    if arm_obj.data.bones.get(g.name) is not None
                                    and (arm_obj.data.bones[g.name].get("DOA_SWING_CHAIN") is not None
                                         or arm_obj.data.bones[g.name].get("DOA_NEWCHAIN") is not None)}
                            if _swn and any(g.group in _swn and g.weight > 0.0
                                            for pi in added[:4000] for v in me.polygons[pi].vertices
                                            for g in ob.data.vertices[v].groups):
                                best_w = None
                                for k_, pc_ in sorted(pieces.items()):
                                    b_ = pc_['bone']
                                    if k_ in morphed or pc_['tier'] != _tier:
                                        continue
                                    if pc_['joint'] == j:
                                        try:
                                            if _decl_info(raw, xprbase, mdlbase, k_[0], k_[1]).get('extra'):
                                                _off = (pc_['placement'].translation
                                                        - pieces[key]['placement'].translation).length > 1e-3
                                                r_ = (_off, 0, k_)
                                                if best_w is None or r_ < best_w[0]:
                                                    best_w = (r_, k_, pc_['name'])
                                        except Exception:
                                            pass
                                        continue
                                    if b_ is None:
                                        continue
                                    try:
                                        if not _decl_info(raw, xprbase, mdlbase, k_[0], k_[1]).get('extra'):
                                            continue
                                    except Exception:
                                        continue
                                    if b_.name == j:
                                        r_ = (bool(pc_['blends']), 0, k_)
                                    elif (b_.parent is not None and b_.parent.name == j
                                          and (b_.head_local - b_.parent.head_local).length < 1e-4):
                                        r_ = (bool(pc_['blends']), 1, k_)
                                    else:
                                        continue
                                    if best_w is None or r_ < best_w[0]:
                                        best_w = (r_, k_, pc_['name'])
                                c = best_w
                        if c is None:
                            c = carrier_for(j, _tier) if j else None
                        if c is None and j and key in morphed:
                            c = carrier_for(j, _tier, allow_locked=True)
                        if c is None and key in morphed:
                            report['warnings'].append(
                                "%s is reshaped by the CAT's face / jiggle morphs and the game does not draw "
                                "vertices added to it - its %d added faces will be invisible in game, and no other "
                                "piece on its bone can carry them. Put them in a separate mesh weighted to another "
                                "bone" % (ob.name, len(added)))
                        if c is None:
                            pass   # stays here, after the original vertices
                        else:
                            keep = set(added)
                            polys = [pi for pi in polys if pi not in keep]
                            overflow.append((c[1], ob, added))
                            report['warnings'].append(
                                "%s is moved vertex by vertex by the CAT (jiggle/finger morph or swing chain): its %d added faces were "
                                "exported into %s, which moves with it" % (ob.name, len(added), c[2]))
            contributions.setdefault(key, []).append((ob, polys, True))
        for ckey, ob, added in overflow:
            contributions.setdefault(ckey, []).append((ob, added, False))
        by_name = {}
        for key, pc in sorted(pieces.items()):
            for n in pc['names']:
                by_name.setdefault(n, key)
        # per tier: the body bones each piece can carry (its own; with a
        # blend-weight stream also its second bone, a hand for a forearm
        # twist), best-ranked first; pieces the CAT reshapes are skipped
        express, bones_of = {}, {}
        # Rebuilding low / shadow (ON) refills their locked pieces
        # too (bust / finger morphs, writable copies: hel00 lo-Chest,
        # lo-*Hand, lo-*ForeArm) - they were emptied and never refilled, the
        # low / shadow model came out with missing chest, hands and forearms
        lod_refill = ({k for k in locked if pieces[k]['tier'] in ('low', 'shadow')}
                      if lod_mode == 'ON' else set())
        # A locked piece whose own mesh was deleted is rebuilt from
        # whatever lands in it - it takes faces by weight like any other
        # piece, not only from a mesh named after it (one joined body:
        # its neck faces could not go to hel00-Head*, Head weights folded
        # onto Chest, 8 cm off)
        _rebuilt = {k for k in pieces if k in locked} - {
            (int(o['DOA_OBJECT_INDEX']), int(o['DOA_DECL_INDEX'])) for o in tagged}
        for key, pc in sorted(pieces.items()):
            if (key in locked and key not in lod_refill and key not in _rebuilt) or pc['joint'] is None:
                continue
            bones = {pc['joint']}
            if pc['blends'] and len(pc['chain']) > 1:
                second = pc['chain'][1]
                if arm_obj.data.bones[second].get("DOA_TWIST_BONE"):
                    # The hands' twist bone (face_scores); v3.82.0: also a
                    # hand piece that blends it (kas00 RightHand* = hand + twist) -
                    # KAS01_DOAD's 61 right-hand faces found no piece and were dropped
                    bones.add(second)
                    # And the forearm (the twist slot holds forearm weight,
                    # _chain_weights) - Emi's wrist, painted half forearm / half hand,
                    # went into the rigid forearm piece and the hand tore off
                    bones.add(_body_bone(arm_obj, second[:-len("Twist")]) or second[:-len("Twist")])
                    second = second[:-len("ForeArmTwist")] + "Hand"
                bones.add(_body_bone(arm_obj, second) or second)
            sub = pc['sub'] & 0xFF
            rank = (0 if sub == 0x90 else 1 if sub == 0xFF else 2, key[0], key[1])
            express.setdefault(pc['tier'], []).append((rank, key, pc['name'], bones, pc['joint']))
            bones_of[key] = bones
        for lst in express.values():
            lst.sort()
        _eye_head = None
        if arm_obj is not None:
            _eye_head = next((_body_bone(arm_obj, _b.name) for _b in arm_obj.data.bones
                              if _b.name.endswith("-Head") and "DOA_HIELAY_INDEX" in _b), None)
        _twist_fold = {}
        if arm_obj is not None:
            for _b in arm_obj.data.bones:
                if _b.get("DOA_TWIST_BONE") and _b.name.endswith("ForeArmTwist"):
                    _h = _b.name[:-len("ForeArmTwist")] + "Hand"
                    _twist_fold[_b.name] = _body_bone(arm_obj, _h) or _body_bone(arm_obj, _b.name)
        score_cache = {}
        _eye_used = report.setdefault('_eye_bones_used', set())
        _eye_far = report.setdefault('_eye_bones_far', set())

        def face_scores(ob):
            """Per polygon: {body bone: summed vertex weight}."""
            if ob.name in score_cache:
                return score_cache[ob.name]
            me = evaluated[ob.name][2]
            names = [vg.name for vg in ob.vertex_groups]
            # A hand with finger shape keys, or a mesh named after a
            # hand piece, stays on the hand (the finger morph only moves the
            # hand piece; v3.72.1 moved kas02's right hand to the forearm and
            # its finger keys were lost)
            _hand_keep = _plain_name(ob.name).endswith(("LeftHand", "RightHand")) or (
                ob.data.shape_keys is not None and _mpp_any(ob.data))
            vjoint = []
            for v in me.vertices:
                w = {}
                for g in v.groups:
                    if g.weight > 0 and g.group < len(names):
                        b = _body_bone(arm_obj, names[g.group])
                        # The forearm twist counts as itself, as the vertex
                        # weights write it (_chain_weights) - folded onto the
                        # forearm, wrist faces painted on the twist went into the
                        # rigid forearm piece and tore off the hand when the wrist
                        # bent (SYD, KAS01_DOAD "hand joints destroyed")
                        _bt = arm_obj.data.bones.get(names[g.group]) if arm_obj is not None else None
                        if _bt is not None and _bt.get("DOA_TWIST_BONE"):
                            b = _bt.name
                        if _bt is not None and "eye" in names[g.group].lower():
                            # only when this file has a piece on that eye bone
                            # (aya01's eye pieces are in the head file ayaAA)
                            _eb = _eye_game_bone(arm_obj, _bt)
                            # The game turns the eyes about a point fixed
                            # per character in the xex (skeleton entry 17 / 21 =
                            # the game eye bone's rest spot); an added eye bone
                            # more than 1 cm from it (Saki: 4.8 cm forward) would
                            # swing the eyes in and out of the head - they stay
                            # fixed on the Head instead
                            if (_eb and any(_eb in _bs for _bs in bones_of.values())
                                    and (_bt.head_local - arm_obj.data.bones[_eb].head_local).length <= 0.01):
                                b = _eb
                                _eye_used.add(_eb)
                            elif _eb and _bt.name != _eb:
                                _eye_far.add(_bt.name)
                        if b is None and arm_obj is not None:
                            # a bust bone places the face on the bone it sits on
                            # (Chest); before, bust-only faces counted as
                            # unweighted and went into a static object / the prop
                            bb = arm_obj.data.bones.get(names[g.group])
                            if bb is not None and bb.get("DOA_BUST") and bb.parent is not None:
                                b = _body_bone(arm_obj, bb.parent.name)
                            if bb is None and "eye" in names[g.group].lower():
                                # Eyes rigged to an eye bone the costume
                                # skeleton has not (SYD's cri00-RightEye; the eye
                                # bones live in the head file) sit in the head -
                                # before, they counted as unrigged and went into
                                # the low-poly hips
                                b = _eye_head
                        if b:
                            w[b] = w.get(b, 0.0) + g.weight
                # Hands hang on the forearm twist bone, in
                # the forearm piece that blends ForeArm + ForeArmTwist - the
                # rigid hand piece floated off the wrist in game
                for b_ in ([] if _hand_keep else [b_ for b_ in w if b_.endswith(("LeftHand", "RightHand"))]):
                    _tw = b_[:-len("Hand")] + "ForeArmTwist"
                    if arm_obj is not None and _tw in arm_obj.data.bones:
                        w[_tw] = w.get(_tw, 0.0) + w.pop(b_)
                vjoint.append(w)
            fixed = _body_bone(arm_obj, ob.parent_bone) if ob.parent_type == 'BONE' and ob.parent_bone else None
            if fixed is None and ob.get("DOA_CLOTH"):
                fixed = _cloth_fallback_bone(ob, arm_obj)
            out = []
            for p in me.polygons:
                score = {}
                for vi in p.vertices:
                    for b, w in vjoint[vi].items():
                        score[b] = score.get(b, 0.0) + w
                if not score and fixed:
                    score = {fixed: 1.0}
                out.append(score)
            # Faces weighted only to groups with no bone in the
            # armature (bones deleted, groups left; AYA02's sheet00_s08) take
            # their neighbours' bones, else the mesh's - before, they counted
            # as unrigged and went into a static object (the hat prop)
            if any(out) and not all(out):
                orphan = sorted({names[g.group] for p in me.polygons if not out[p.index]
                                 for vi in p.vertices for g in me.vertices[vi].groups
                                 if g.weight > 0 and g.group < len(names)
                                 and (arm_obj is None or names[g.group] not in arm_obj.data.bones)
                                 and not names[g.group].startswith("DOA_CLOTH")})
                vs = [None] * len(me.vertices)
                for p in me.polygons:
                    if out[p.index]:
                        for vi in p.vertices:
                            vs[vi] = out[p.index]
                todo = [p for p in me.polygons if not out[p.index]]
                n_fix = len(todo)
                while todo:
                    left = []
                    for p in todo:
                        nb = next((vs[vi] for vi in p.vertices if vs[vi]), None)
                        if nb is None:
                            left.append(p)
                            continue
                        out[p.index] = dict(nb)
                        for vi in p.vertices:
                            vs[vi] = vs[vi] or out[p.index]
                    if len(left) == len(todo):
                        tot = {}
                        for sc in out:
                            for b_, w_ in sc.items():
                                tot[b_] = tot.get(b_, 0.0) + w_
                        for p in left:
                            out[p.index] = dict(tot)
                        break
                    todo = left
                if orphan or ob.get("DOA_CLOTH") is None:
                    report['warnings'].append(
                        "%s: %d faces are weighted only to vertex groups with no bone in the armature (%s) - they "
                        "follow the faces next to them" % (ob.name, n_fix, ", ".join(orphan) or "none"))
            score_cache[ob.name] = out
            return out

        def best_piece(score, tiers):
            """The piece that can express most of the face's weight: a joint
            piece blending its two bones (waist: Chest* = Chest + Hips) beats
            a rigid one; the piece's own bone breaks ties, then rigid main
            pieces first."""
            for tier in tiers:
                best = None
                sc_ = score
                # A tier with no piece carrying the twist (low /
                # shadow: rigid pieces) takes the twist weight - mostly the
                # hand's (face_scores) - as the hand; before, those faces
                # found no piece and the rebuilt low / shadow had no hands
                _tw = [b for b in score if b in _twist_fold and not any(
                    b in bones for _r, _k, _n, bones, _o in express.get(tier, ()))]
                if _tw:
                    sc_ = dict(score)
                    for b in _tw:
                        sc_[_twist_fold[b]] = sc_.get(_twist_fold[b], 0.0) + sc_.pop(b)
                for rank, key, name, bones, own in express.get(tier, ()):
                    cov = round(sum(sc_.get(b, 0.0) for b in bones), 5)
                    fit = (cov, round(sc_.get(own, 0.0), 5), 1 if str(own).endswith("ForeArm") else 0)
                    if cov > 0 and (best is None or fit > best[0]):
                        best = (fit, (rank, key, name))
                if best is not None:
                    return best[1]
            return None

        static_cache = {}
        # Pieces the CAT reshapes / moves vertex by vertex whose own
        # mesh was deleted, replaced by a mesh named after them (AODLARA_tin01:
        # tin01-Head / -Head_01 / -Hips from another game). Their faces go
        # back into the piece (before: Head* / the forearms, without the face
        # morph and the hair physics); the morph data is rebuilt from the new
        # mesh's MPP shape keys and the chains from its swing weights.
        replaced = ({k for k in pieces if k in locked} - {
            (int(o['DOA_OBJECT_INDEX']), int(o['DOA_DECL_INDEX'])) for o in tagged}) | lod_refill

        def replace_ok(score, key):
            pc = pieces[key]
            if pc['joint'] is None:
                return False
            ok = {pc['joint']}
            if pc['blends'] and len(pc['chain']) > 1:
                second = pc['chain'][1]
                if arm_obj.data.bones[second].get("DOA_TWIST_BONE"):
                    ok.add(second)       # Twist weight counts as the twist
                    ok.add(_body_bone(arm_obj, second[:-len("Twist")]) or second[:-len("Twist")])
                    second = second[:-len("ForeArmTwist")] + "Hand"
                ok.add(_body_bone(arm_obj, second) or second)
            return all(b in ok for b, w in score.items() if w > 1e-4)
        report['replaced_pieces'] = []
        # Bust weights (bones from _make_bust_bones): faces on them
        # go into the chest piece the bust morph moves, the morph gets them
        bust = _bust_bones(arm_obj)
        bust_cache = {}
        bust_decls = {}           # tag -> (object, D, E, [piece keys it morphs])
        if bust and cat_path and os.path.isfile(cat_path):
            tags_ = {t for t, _a in bust.values()}
            for e in parse_cat_mpv_mpp(cat_path):
                if e['tag_offset'] in tags_:
                    dec_ = mpp_decode_entry(e)
                    obj_ = int(dec_['obj']) if dec_ else int(e['header']['C'])
                    ds_ = sorted({d for g in dec_['groups'] for d, _o in g}) if dec_ else []
                    keys_ = [(obj_, d) for d in ds_ if (obj_, d) in pieces]
                    if not keys_:
                        # An emptied entry (DOAX2 conversion): the
                        # object's high-detail pieces, given writable copies
                        keys_ = [k for k in sorted(pieces) if k[0] == obj_ and pieces[k].get('tier') == 'high']
                        for k_ in keys_:
                            try:
                                if not _decl_info(raw, xprbase, _find_model_bases(raw, xprbase)[0], k_[0], k_[1]).get('extra'):
                                    if _make_decl_writable(raw, xprbase, k_):
                                        report['warnings'].append("bust: %s got writable copies so the bust "
                                                                  "can move" % pieces[k_]['name'])
                            except Exception as exc:
                                report['warnings'].append("bust: could not give %s writable copies (%s)"
                                                          % (pieces[k_]['name'], exc))
                        mdlbase = _find_model_bases(raw, xprbase)[0]
                        tmcloffs = _find_model_bases(raw, xprbase)[1]
                    bust_decls[e['tag_offset']] = (obj_, int(e['header']['D']), int(e['header']['E']), keys_)

        _tan_k, _tan_m = {}, {}

        def decl_tangents(k):
            if k not in _tan_k:
                try:
                    _tan_k[k] = any(u_ == 6 for _o, _d, u_, _l, _p in
                                    _decl_info(raw, xprbase, mdlbase, k[0], k[1])['layers'])
                except Exception:
                    _tan_k[k] = False
            return _tan_k[k]

        def face_wants_tangents(ob, s_):
            mat = ob.material_slots[s_].material if s_ < len(ob.material_slots) else None
            if mat is None or "DOA_CULL" in mat:
                return None          # an imported material: no preference
            if mat.name not in _tan_m:
                _tan_m[mat.name] = _material_wants_tangents(mat)
            return _tan_m[mat.name]

        def bust_target(ob, poly, tier):
            ws = [_bust_weight(ob, v, bust, bust_cache) for v in poly.vertices]
            hit = [w for w in ws if w]
            # Any bust corner takes the face into the bust piece
            # (was: most corners) - a bust vertex left in a neighbour piece
            # stayed still while its copy moved with the breast: gaps
            if not hit:
                return None
            tag = bust[hit[0][0]][0]
            ent = bust_decls.get(tag)
            if not ent:
                return None
            keys = [k for k in ent[3] if pieces[k]['tier'] == tier]
            if not keys:
                return None
            want = face_wants_tangents(ob, poly.material_index)
            if want is not None:
                keys.sort(key=lambda k: (0 if decl_tangents(k) == want else 1, k))
            # A corner that is not bust and hangs mostly on a bone the
            # bust piece cannot carry keeps the face out of it (KAS01_DOAD: 13
            # armpit faces with LeftArm 0.85-1.0 corners went into the Chest
            # bust piece - that part of the sleeve stuck to her chest)
            _can = bones_of.get(keys[0], set())
            _me = evaluated[ob.name][2] if ob.name in evaluated else ob.data
            _nm = {g.index: g.name for g in ob.vertex_groups}
            for v_, w_ in zip(poly.vertices, ws):
                if w_:
                    continue
                tot_ = ok_ = 0.0
                for g in _me.vertices[v_].groups:
                    b_ = _body_bone(arm_obj, _nm.get(g.group, "")) if g.weight > 0 else None
                    if b_:
                        tot_ += g.weight
                        if b_ in _can:
                            ok_ += g.weight
                if tot_ > 0 and ok_ < 0.5 * tot_:
                    report['_bust_kept_out'] = report.get('_bust_kept_out', 0) + 1
                    return None
            return (None, keys[0], pieces[keys[0]]['name'])

        stage_drawn = STAGE_DRAWN_OBJECTS.get(_stage_key)
        # Stages that swap their draw lists by fight area / camera:
        # new geometry only joins objects every list draws
        _steady = STAGE_ALWAYS_DRAWN_OBJECTS.get(_stage_key)
        stage_bg = STAGE_BACKGROUND_OBJECTS.get(_stage_key, ())
        if stage_drawn is not None and _steady is not None:
            # v3.90.11: + the sky pass's objects (NY OBJ07-11, drawn outside
            # the swapped lists) - the ZMB port's 202 m sky went into the
            # arena piece OBJ208 and showed as black slivers
            stage_drawn = tuple(k for k in stage_drawn if k in _steady or k in stage_bg)
        stage_fx = STAGE_EFFECT_OBJECTS.get(_stage_key, ())
        stage_nd = STAGE_NOT_DRAWN_OBJECTS.get(_stage_key, ())

        def static_target(ob):
            """Stages: objects are drawn by number from the stage's own code,
            so new geometry must join an existing one. Only objects the stage
            draws qualify (STAGE_DRAWN_OBJECTS; v3.28.0 put a test box into
            RAY's OBJ134 and AQU's OBJ01, which are never drawn): the one with
            a surface right under the mesh's centre (the floor it stands
            on), else the smallest whose bounds (+1 m) hold it, else the
            nearest. Reported per mesh."""
            if ob.name in static_cache:
                return static_cache[ob.name]
            if 'boxes' not in static_cache:
                boxes = []
                _vt0 = _read_resource_data_offsets(raw, xprbase)[0]
                _it0 = _read_resource_data_offsets(raw, xprbase)[1]
                for key, pc in pieces.items():
                    if pc['blends'] or key in locked:
                        continue
                    if pc.get('tier') in ('low', 'shadow'):
                        continue    # Never the low / shadow model (SYD's eyes went into lo-Hips)
                    if stage_drawn is not None and key[0] not in stage_drawn:
                        continue
                    if key[0] in stage_fx:
                        continue                 # drawn with the stage's effect shaders
                    if key[0] in stage_nd:
                        continue                 # never drawn
                    try:
                        di = _decl_info(raw, xprbase, mdlbase, key[0], key[1])
                        pl = next(((o_, d_) for o_, d_, u_, l_, _p in di['layers'] if u_ == 0 and l_ == 0), None)
                        if pl is None or pl[1] != D3D_FLOAT3 or not di['vert_count']:
                            continue
                        vb = tmcloffs + _vt0[int(di['vbuf_index'])]
                        pts = np.frombuffer(bytes(raw[vb:vb + int(di['vsize']) * int(di['vert_count'])]),
                                            dtype='>f4').reshape(int(di['vert_count']), -1)[:, pl[0] // 4:pl[0] // 4 + 3]
                        pts = pts.astype(np.float64)
                        pts = np.stack([pts[:, 0], -pts[:, 2], pts[:, 1]], axis=1)   # game -> Blender axes
                        M = np.array(pc['placement'])
                        w = pts @ M[:3, :3].T + M[:3, 3]
                        idx = struct.unpack_from('>%dH' % int(di['idx_count']), raw,
                                                 tmcloffs + _it0[int(di['ibuf_index'])])
                        tris = []
                        for mb in _decl_material_blocks(raw, di['objbase'], key[1]):
                            st_, cn_ = struct.unpack_from('>2L', raw, mb + 0x10)
                            tris += [t for t in _decode_strip_triangles(list(idx[st_:st_ + cn_]))
                                     if max(t) < len(w)]
                        boxes.append((key, w.min(0), w.max(0), w, tris))
                        static_cache.setdefault('col', {})[key] = any(u_ == 0xA for _o, _d, u_, _l, _p in di['layers'])
                    except Exception:
                        continue
                static_cache['boxes'] = boxes
            me_ = evaluated[ob.name][2]
            if not len(me_.vertices):
                return None
            co = np.empty(len(me_.vertices) * 3)
            me_.vertices.foreach_get("co", co)
            M = np.array(_world_matrix(ob))
            c = (co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]).mean(0)
            best = None
            from mathutils.bvhtree import BVHTree
            # Background-pass objects (sky, distant scenery: drawn
            # first, behind everything) only take meshes outside the play
            # area - the KYN port's cliff went into the sky dome OBJ21
            def is_bg(key, lo, hi):
                # background pass, or wider than 600 m (KYN's cloud layer
                # OBJ123, 1590 m, drawn in an alpha pass)
                return key[0] in stage_bg or bool(np.max((hi - lo)[:2]) > 600.0)
            fg = [(lo, hi) for key, lo, hi, _w, _t in static_cache['boxes'] if not is_bg(key, lo, hi)]
            far = True
            if fg:
                flo, fhi = np.min([l for l, _h in fg], 0), np.max([h for _l, h in fg], 0)
                wc = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
                # outside the play area, or wider than all of it (a sky dome,
                # a cloud layer, a backdrop ring around the arena)
                far = (not bool(np.all(flo - 5.0 <= c) and np.all(c <= fhi + 5.0))
                       or bool(np.all((wc.max(0) - wc.min(0))[:2] > (fhi - flo)[:2])))
            # Arena-sized meshes near the centre are never 'far' (the
            # NY port's deleted pieces are 1-vertex stubs, so the play-area
            # bounds were a point and the whole arena went into the sky OBJ11)
            _wc = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
            if float(np.max((_wc.max(0) - _wc.min(0))[:2])) < 300.0 and float(np.linalg.norm(c[:2])) < 150.0:
                far = False
            # A mesh with vertex colours (baked lighting) goes to a
            # pre-lit piece - one with a colour element - when there is one
            # (the TAO wall lost its lighting in KYN's lit OBJ85)
            want_col = bool(me_.color_attributes) and any(static_cache.get('col', {}).values())
            # Every candidate is ranked; the best one that still has room
            # for this mesh under the 16-bit index limit wins (the AG1N port's 241
            # placed DOA2 templates all went to DAN's OBJ06: 98467 vertices)
            ranked = []
            load = static_cache.setdefault('load', {})
            need = len(me_.loops)
            for key, lo, hi, w, tris in static_cache['boxes']:
                if is_bg(key, lo, hi) != far and any(is_bg(k_, l_, h_) == far for k_, l_, h_, *_r in static_cache['boxes']):
                    continue
                if want_col and not static_cache['col'].get(key) and any(
                        static_cache['col'].get(k_) and is_bg(k_, l_, h_) == far for k_, l_, h_, *_r in static_cache['boxes']):
                    continue
                rank = None
                if tris and lo[0] <= c[0] <= hi[0] and lo[1] <= c[1] <= hi[1] and lo[2] <= c[2]:
                    hit = BVHTree.FromPolygons([tuple(v) for v in w], tris).ray_cast(
                        Vector((float(c[0]), float(c[1]), float(c[2]))), Vector((0.0, 0.0, -1.0)), 50.0)
                    if hit[0] is not None:
                        rank = (0, hit[3])            # the surface right below: nearest wins
                if rank is None:
                    # 1 m margin: a box standing on a flat floor is outside the
                    # floor's own bounds, and the sky dome holds everything
                    inside = bool(np.all(lo - 1.0 <= c) and np.all(c <= hi + 1.0))
                    vol = float(np.prod(np.maximum(hi - lo, 1e-3)))
                    dist = float(np.linalg.norm(np.maximum(lo - c, 0) + np.maximum(c - hi, 0)))
                    rank = (1, vol) if inside else (2, dist)
                ranked.append((rank, key))
            ranked.sort(key=lambda rk: rk[0])
            for rank, key in ranked:
                if load.get(key, 0) + need <= 60000:
                    best = (rank, key)
                    break
            if best is None and ranked:
                best = ranked[0]
            if best is not None:
                load[best[1]] = load.get(best[1], 0) + need
            tgt = None
            if best is not None:
                tgt = (None, best[1], pieces[best[1]]['name'])
                report['warnings'].append("%s has no body-bone weights; added to %s (the %sobject %s)" % (
                    ob.name, tgt[2], "drawn " if stage_drawn is not None else "",
                    ("it stands on", "it lies in", "nearest to it")[best[0][0]]))
            static_cache[ob.name] = tgt
            return tgt

        # Faces weighted to a chain made in Blender (DOA_NEWCHAIN)
        # go to a piece on the chain's body bone that the game lets physics
        # move: one with writable copies (decl +0x20; 82377B18 drops writes
        # to others) and no MPP morph (morphed pieces do not draw added
        # vertices); one an original chain writes first (hair)
        nc_bones = _newchain_bones(arm_obj)
        nc_cache = {}
        chain_written = set()
        if nc_bones and cat_path and os.path.isfile(cat_path):
            for c_ in parse_cat_pendulums(cat_path):
                for grp in c_['words']:
                    chain_written.add((int(c_['target_obj']), (grp[0] >> 24) & 0x7F))

        def newchain_target(cid, tier):
            ck = report.get('_chain_piece', {}).get(cid)
            if tier == 'high' and ck is not None and ck in pieces:
                return (None, ck, pieces[ck]['name'])
            if (cid, tier) not in nc_cache:
                first = nc_bones.get(cid, [None])[0]
                body = _body_bone(arm_obj, first.parent.name) if first is not None and first.parent else None
                best_ = None
                for key, pc in sorted(pieces.items()):
                    if pc['tier'] != tier or pc['joint'] != body or body is None or key in morphed:
                        continue
                    try:
                        if not _decl_info(raw, xprbase, mdlbase, key[0], key[1]).get('extra'):
                            continue
                    except Exception:
                        continue
                    rank = (0 if key in chain_written else 1, key)
                    if best_ is None or rank < best_[0]:
                        best_ = (rank, key)
                _nowrite = best_ is None
                if best_ is None and body is not None:
                    # No writable piece (the shadow tier never has one) -
                    # the chain's faces stay rigid on its bone, as in every
                    # shipped shadow; they were dropped (KAS01_DOAD: 61 sleeve
                    # and sword-cord triangles had no body weight at all)
                    for key, pc in sorted(pieces.items()):
                        if pc['tier'] != tier or pc['joint'] != body or key in morphed:
                            continue
                        rank = (bool(pc.get('blends')), key)
                        if best_ is None or rank < best_[0]:
                            best_ = (rank, key)
                nc_cache[(cid, tier)] = (None, best_[1], pieces[best_[1]]['name']) if best_ else None
                if _nowrite and tier == 'high':
                    report['warnings'].append(
                        "physics chain %d: %s has no piece the game lets physics move (writable copies and no "
                        "morph) - its faces stay with the bone" % (cid, body or "its first bone's parent"))
            return nc_cache[(cid, tier)]

        def newchain_faces(ob):
            me_ = evaluated[ob.name][2]
            out = [None] * len(me_.polygons)
            if not nc_bones or not ob.vertex_groups:
                return out
            sw = _swing_ids(me_, ob, arm_obj)
            for p_ in me_.polygons:
                ids = [sw[v] >> 8 for v in p_.vertices
                       if 0 <= sw[v] < CLOTH_SID_BASE and sw[v] >> 8 >= NEWCHAIN_BASE]
                # Any chain corner takes the face along (was: most
                # corners) - a face left in another piece kept its chain
                # corner still while the chain moved it: cracks / loose
                # triangles along the AYA02 skirt (test A6)
                if ids:
                    out[p_.index] = Counter(ids).most_common(1)[0][0] - NEWCHAIN_BASE
            return out

        _pinned = set()
        for ob in untagged:
            me = evaluated[ob.name][2]
            tier = _mesh_tier(ob)
            if ob.name in prop_keys:
                # A prop: all of it into its own object
                contributions.setdefault(prop_keys[ob.name], []).append((ob, list(range(len(me.polygons))), False))
                if ob.name in prop_low:     # And its low-detail object
                    contributions.setdefault(prop_low[ob.name], []).append((ob, list(range(len(me.polygons))), False))
                continue
            # A mesh named like a game piece ("aya00-LeftArm*",
            # "aya00-LeftHand_01") replaces / joins that piece.
            nk = by_name.get(_plain_name(ob.name))
            if (nk is not None and stage_drawn is not None and (nk[0] not in stage_drawn or nk[0] in stage_fx)
                    and not ob.get("DOA_DRAWN_BY_MODS")):
                # DOA_DRAWN_BY_MODS keeps the object's own number - doa4mods draws it
                # (a free stage's fence remains / break debris, objects past the slot's list)
                # A ported mesh called "OBJ00" went into KYN's
                # object 0, which the stage never draws
                nk = None
            if nk is not None and len(me.polygons) and not any(face_scores(ob)):
                if nk in locked and nk not in replaced:
                    pc = pieces[nk]
                    c = carrier_for(pc['joint'], pc['tier']) if pc['joint'] else None
                    if c is None and pc['joint'] and nk in morphed:
                        c = carrier_for(pc['joint'], pc['tier'], allow_locked=True)
                    if c is None:
                        pass   # kept in the piece, after its original vertices
                    else:
                        report['warnings'].append(
                            "%s is named after %s, which the CAT moves vertex by vertex (jiggle/finger morph or "
                            "swing chain): exported into %s, which moves with it" % (ob.name, pc['name'], c[2]))
                        nk = c[1]
            scores = face_scores(ob)
            nc_of = newchain_faces(ob)
            rk = nk if nk is not None and nk in replaced and stage_drawn is None else None
            n_rep = 0
            # A cloth mesh goes whole into its cloth piece (high poly)
            _cn = int(ob.get("DOA_CLOTH", 0) or 0)
            _ck = (report.get('_cloth_piece', {}).get(_cn) if tier == 'high'
                   else report.get('_cloth_piece_lod', {}).get((_cn, tier)))
            _ck = _ck if _ck in pieces else None
            _copy = ob.get("_DOA_CLOTH_COPY_SLOT") is not None
            _csw = _swing_ids(me, ob, arm_obj) if (_ck is not None or _copy) else None
            # The sleeve's upper-arm half -> the upper arm's piece
            _ckp = (report.get('_cloth_piece_par', {}).get(_cn) if tier == 'high'
                    else report.get('_cloth_piece_lod_par', {}).get((_cn, tier)))
            _ckp = _ckp if (_ck is not None and _ckp in pieces) else None
            _cpar = _cloth_parent_faces(ob, me, arm_obj) if _ckp is not None else set()
            for p in me.polygons:
                score = scores[p.index]
                tgt = newchain_target(nc_of[p.index], tier) if nc_of[p.index] is not None else None
                if tgt is None and _ck is not None and any(_csw[v_] >= CLOTH_SID_BASE for v_ in p.vertices):
                    _kk = _ckp if p.index in _cpar else _ck
                    tgt = (None, _kk, pieces[_kk]['name'])
                if tgt is None and _copy:
                    # A copied cloth's face -> its cloth's piece
                    _sids = [_csw[v_] for v_ in p.vertices if CLOTH_SID_BASE <= _csw[v_] < 0x40000000]
                    if _sids:
                        _cnf = (_sids[0] >> 8) & 0xFFFF
                        _kk = (report.get('_cloth_piece', {}).get(_cnf) if tier == 'high'
                               else report.get('_cloth_piece_lod', {}).get((_cnf, tier)))
                        if _kk in pieces:
                            tgt = (None, _kk, pieces[_kk]['name'])
                if tgt is None and bust:
                    tgt = bust_target(ob, p, tier)
                if tgt is not None:
                    _pinned.add(tgt[1])      # chain / bust piece: the faces must stay there
                if tgt is None and rk is not None and (not score or replace_ok(score, rk)):
                    tgt = (None, rk, pieces[rk]['name'])
                    n_rep += 1
                # The vertex weights decide, as for a joined mesh
                # (BODY7, joined: right; BODY9, the same meshes unjoined:
                # whole meshes went into the piece they are named after -
                # joint pieces without their twist blend, "_01" pieces
                # forwarded to the Chest* / hand* carriers). The name only
                # places faces with no body-bone weight.
                if tgt is None and score:
                    tgt = best_piece(score, (tier, 'high') if tier != 'high' else ('high',))
                if tgt is None and nk is not None:
                    tgt = (None, nk, pieces[nk]['name'])
                if tgt is None and not score:
                    # nothing rigged to a body bone (a stage, or a prop): the
                    # static object the mesh lies in
                    tgt = static_target(ob)
                if tgt is not None and os.environ.get("DOA_DEBUG_FACE") == ob.name:
                    print("FACEDBG", p.index, tgt[2], sorted(bones_of.get(tgt[1], ())),
                          [[(ob.vertex_groups[g.group].name, round(g.weight, 2)) for g in me.vertices[v_].groups
                            if not ob.vertex_groups[g.group].name.startswith("DOA_")] for v_ in p.vertices])
                if tgt is None:
                    report['unassigned_triangles'] += max(1, len(p.vertices) - 2)
                    if os.environ.get("DOA_DEBUG_UNASSIGNED"):
                        print("UNASSIGNED", ob.name, tier, p.index, nc_of[p.index], score,
                              [[(ob.vertex_groups[g.group].name, round(g.weight, 2)) for g in me.vertices[v_].groups]
                               for v_ in p.vertices])
                    continue
                lst = contributions.setdefault(tgt[1], [])
                ent = next((c for c in lst if c[0] is ob), None)
                if ent is None:
                    ent = (ob, [], False)
                    lst.append(ent)
                ent[1].append(p.index)
            if n_rep:
                report['replaced_pieces'].append((rk, ob.name, n_rep))
                report['warnings'].append("%s replaces %s (its original mesh was deleted): %d of %d faces%s" % (
                    ob.name, pieces[rk]['name'], n_rep, len(me.polygons),
                    "" if n_rep == len(me.polygons) else " - the rest are weighted to bones the piece does not have "
                    "and went to the pieces that have them"))
        # Normal-mapped materials need a declaration with tangents (only those
        # carry the colour + lightmap + normal map blocks). A face whose piece
        # has none moves to a sibling declaration of the same object that has
        # them and carries the same bones (aya00's "RightLeg" is OBJ28 decl 0,
        # without tangents; decl 1 has them - BODY7 drew the right leg
        # without its normal map and the left one with it).
        tan_cache, mat_nrm = {}, {}

        def has_tangents(k):
            if k not in tan_cache:
                try:
                    di = _decl_info(raw, xprbase, mdlbase, k[0], k[1])
                    tan_cache[k] = any(u_ == 6 for _o, _d, u_, _l, _p in di['layers'])
                except Exception:
                    tan_cache[k] = False
            return tan_cache[k]

        def normal_mapped(ob, s_):
            mat = ob.material_slots[s_].material if s_ < len(ob.material_slots) else None
            if mat is None:
                return False
            if mat.name not in mat_nrm:
                img = _material_images(mat).get('normal')
                mat_nrm[mat.name] = img is not None and tuple(img.size) != (0, 0)
            return mat_nrm[mat.name]

        def any_bones(k):
            # bones_of leaves out locked pieces; a replaced one is rebuilt
            if k in bones_of:
                return bones_of[k]
            pc = pieces.get(k)
            if pc is None or pc['joint'] is None:
                return None
            b_ = {pc['joint']}
            if pc['blends'] and len(pc['chain']) > 1:
                second = pc['chain'][1]
                if arm_obj.data.bones[second].get("DOA_TWIST_BONE"):
                    second = second[:-len("ForeArmTwist")] + "Hand"
                b_.add(_body_bone(arm_obj, second) or second)
            return b_

        _need_tan = {}
        for key in sorted(contributions):
            if (key in locked and key not in replaced) or any_bones(key) is None or has_tangents(key):
                continue
            sib = [k for k in sorted(pieces) if k[0] == key[0] and k != key and has_tangents(k)
                   and (k not in locked or k in replaced) and any_bones(k) is not None
                   and pieces[k]['tier'] == pieces[key]['tier'] and any_bones(k) >= any_bones(key)]
            if not sib:
                # The object has no declaration with tangents - one
                # is added (the export runs again) instead of the faces
                # silently losing their normal map
                if _tangent_objs is None or key[0] not in _tangent_objs:
                    if any(not owner and any(normal_mapped(ob, evaluated[ob.name][2].polygons[pi].material_index)
                                             for pi in polys) for ob, polys, owner in contributions[key]):
                        _tk = _tangent_template(raw, xprbase, bool(pieces[key].get('blends')))
                        if _tk is not None:
                            _need_tan[key[0]] = (_tk, bool(_decl_info(raw, xprbase, mdlbase, key[0], key[1]).get('extra')),
                                                 key[1])
                continue
            for ob, polys, owner in list(contributions[key]):
                if owner:
                    continue        # the piece's own original faces stay
                me = evaluated[ob.name][2]
                mv = [pi for pi in polys if normal_mapped(ob, me.polygons[pi].material_index)
                      or face_wants_tangents(ob, me.polygons[pi].material_index)]
                if not mv:
                    continue
                gone = set(mv)
                polys[:] = [pi for pi in polys if pi not in gone]
                lst = contributions.setdefault(sib[0], [])
                ent = next((c for c in lst if c[0] is ob), None)
                if ent is None:
                    ent = (ob, [], False)
                    lst.append(ent)
                ent[1].extend(mv)
                report['normal_map_moves'] = report.get('normal_map_moves', 0) + len(mv)
                report['warnings'].append("%s: %d normal-mapped / lightmapped faces moved from %s to %s (it has tangents)" % (
                    ob.name, len(mv), pieces[key]['name'], pieces[sib[0]]['name']))
            contributions[key] = [c for c in contributions[key] if c[1] or c[2]]
            if not contributions[key]:
                del contributions[key]
        if _need_tan:
            raise _NeedTangentDecls(_need_tan)
        # The other way round - normal-mapped pieces (decls with
        # tangents: shader 0x34 only) draw no specular at all (console test
        # S2: full-white mask and shine colour 1.0, nothing). A NEW material
        # with a specular map and no normal map moves to a piece of the same
        # object without tangents that carries the same bones (0x28 there has
        # a specular mask layer, 0x20 shines all over), which tin01's head
        # pieces happened to be.
        spec_cache = {}
        spec_note = set()

        def wants_spec(ob, s_, key):
            mat = ob.material_slots[s_].material if s_ < len(ob.material_slots) else None
            if mat is None:
                return False
            if (mat.name, key) not in spec_cache:
                # A plain colour material of the user's (no normal
                # map, no lightmap, no specular map of its own) that the
                # weights put in a normal-mapped piece goes to the plain piece
                # of the same object on the same bones: drawn as the colour
                # material it is, with the shine it has in the scene (hel00
                # DOA2 port: legs / arms came out with the 0x34 shader, a
                # flat normal map and no shine). A material with its own
                # specular map keeps its piece and layers (its specular goes
                # in the normal map's alpha).
                _imgs = _material_images(mat)
                # By the maps the material HAS, not where it came
                # from - an imported game material whose normal map the user
                # removed stayed on the normal-mapped piece (tin03: 6 objects
                # drawn with 0x34 + a flat normal map + lightmap)
                # Never a game material out of its own piece (kas00's
                # forearm colour + detail blocks, shader 0x22, were moved to the
                # plain piece because they have no normal map)
                _d0, _m0, _bi0 = decl_blocks(key)
                _own0 = _match_original_block(mat, _bi0, pieces[key]['name'], key) is not None
                # Specular map / environment map without a normal map:
                # placed by the 2-UV step below (shader 0x28 / 0x0C)
                spec_cache[(mat.name, key)] = (key not in _pinned and not _own0
                                               and _material_layout_need(mat) != 'uv2'
                                               and (not _material_wants_tangents(mat)
                                                    or (getattr(mat, "doa_prefer_specular", False)
                                                        and _own_spec(_imgs))))
            return spec_cache[(mat.name, key)]
            if (mat.name, key) not in spec_cache:
                imgs_ = _material_images(mat)
                sp_ = imgs_.get('specular')
                nm_ = imgs_.get('normal')
                ok = sp_ is not None and tuple(sp_.size) != (0, 0) and sp_.get("DOA_SPEC_OF") is None
                if ok:
                    _d, _m, binfo_ = decl_blocks(key)
                    ok = _match_original_block(mat, binfo_, pieces[key]['name'], key) is None
                spec_cache[(mat.name, key)] = ok
            return spec_cache[(mat.name, key)]

        def piece_bones(k):
            pc = pieces[k]
            b_ = {pc['joint']}
            if pc['blends'] and len(pc['chain']) > 1:
                second = pc['chain'][1]
                if arm_obj.data.bones[second].get("DOA_TWIST_BONE"):
                    second = second[:-len("ForeArmTwist")] + "Hand"
                b_.add(_body_bone(arm_obj, second) or second)
            return b_

        def uv_sets(k):
            try:
                return sum(1 for _o, _d, u_, _l, _p in _decl_info(raw, xprbase, mdlbase, k[0], k[1])['layers'] if u_ == 5)
            except Exception:
                return 0
        # An object marked DOA_VERTEX_COLORS is drawn with its painted light (shader 4), which only a
        # position / colour / UV declaration has: its faces go to one, or it is added (the export runs again)
        _need_col, _mdlc = {}, _find_model_bases(raw, xprbase)[0]
        for key in sorted(contributions):
            for ob, polys, owner in list(contributions[key]):
                if not ob.get("DOA_VERTEX_COLORS") or key not in pieces or _is_color_decl(raw, xprbase, _mdlc, *key):
                    continue
                sib = next((k for k in sorted(pieces) if k[0] == key[0] and _is_color_decl(raw, xprbase, _mdlc, *k)), None)
                if sib is None:
                    _ck = _color_decl_template(raw, xprbase)
                    if _ck is not None and (key[0], 'col') not in (_tangent_objs or {}):
                        _need_col[(key[0], 'col')] = (_ck, False, key[1])
                    else:
                        report['warnings'].append("%s: this stage has no object with vertex colours to copy, its painted "
                                                  "light is lost" % ob.name)
                    continue
                contributions.setdefault(sib, []).append((ob, list(polys), False))
                polys[:] = []
            contributions[key] = [c for c in contributions[key] if c[1] or c[2]]
            if not contributions[key]:
                del contributions[key]
        if _need_col:
            raise _NeedTangentDecls(_need_col)
        _need_plain = {}
        _xl_cache = {}

        def extra_layers(k):
            """The piece's blocks carry a lightmap / detail / normal
            layer (shader 0x22 detail, 0x34 ...) - a material without those
            maps must not land there (the stand-in layer drew kas06's yukata
            sleeves white, then black)."""
            if k not in _xl_cache:
                try:
                    _d, mbs_, _i = decl_blocks(k)
                    roles_ = set()
                    for mb_ in (mbs_ or []):
                        roles_ |= {r for _s, _mt, _t, r in _block_texture_list(raw, mb_)}
                    _xl_cache[k] = bool(roles_ & {'light', 'detail', 'normal'})
                except Exception:
                    _xl_cache[k] = False
            return _xl_cache[k]
        for key in sorted(contributions):
            if (key not in pieces or key in morphed or not (has_tangents(key) or extra_layers(key))
                    or pieces[key]['joint'] is None):
                continue
            sib = [k for k in sorted(pieces) if k[0] == key[0] and k != key and not has_tangents(k)
                   and not extra_layers(k)
                   and k not in morphed and (k not in locked or k in replaced) and pieces[k]['tier'] == pieces[key]['tier'] and pieces[k]['joint'] is not None
                   and piece_bones(k) >= piece_bones(key)]
            sib.sort(key=lambda k: (0 if uv_sets(k) >= 2 else 1, k))
            for ob, polys, owner in list(contributions[key]):
                me = evaluated[ob.name][2]
                for s_ in sorted({me.polygons[pi].material_index for pi in polys}):
                    mat_ = ob.material_slots[s_].material if s_ < len(ob.material_slots) else None
                    if mat_ is None or getattr(mat_, "doa_prefer_specular", False) or mat_.name in spec_note:
                        continue
                    _im = _material_images(mat_)
                    # Colour + specular + normal map has its own shader (0x3C) now
                    sp_ = None
                    if sp_ is not None:
                        spec_note.add(mat_.name)
                        report['warnings'].append(
                            "%s: has colour + specular + normal map - the game's normal-mapped shader has three "
                            "texture slots only (colour, lightmap, normal map; shine there is uniform, set by the "
                            "material's Game shine). Its specular map is not used on %s. Tick 'Specular instead of "
                            "normal map' on the material to keep the specular map (and lose the normal map) "
                            "instead" % (mat_.name, pieces[key]['name']))
                mv = [pi for pi in polys if wants_spec(ob, me.polygons[pi].material_index, key)]
                if not mv:
                    continue
                if not sib:
                    # No plain piece in this object - one is added
                    # (the export runs again) so the material draws as it is
                    # set, not with the normal-mapped shader + stand-in maps
                    # (tin03: forearms / thighs / knees drawn normal-mapped)
                    if _tangent_objs is None or key[0] not in _tangent_objs:
                        _pk = _plain_decl_template(raw, xprbase, bool(pieces[key].get('blends')))
                        if _pk is not None:
                            _need_plain[key[0]] = (_pk, bool(_decl_info(raw, xprbase, mdlbase, key[0], key[1]).get('extra')),
                                                   key[1])
                    continue
                gone = set(mv)
                polys[:] = [pi for pi in polys if pi not in gone]
                lst = contributions.setdefault(sib[0], [])
                ent = next((c for c in lst if c[0] is ob and not c[2]), None)
                if ent is None:
                    ent = (ob, [], False)
                    lst.append(ent)
                ent[1].extend(mv)
                report['warnings'].append(
                    "%s: %d plain colour faces (no normal map) go in %s, not the normal-mapped %s" % (
                        ob.name, len(mv), pieces[sib[0]]['name'], pieces[key]['name']))
            contributions[key] = [c for c in contributions[key] if c[1] or c[2]]
            if not contributions[key]:
                del contributions[key]
        if _need_plain:
            raise _NeedTangentDecls(_need_plain)
        # A material drawn with shader 0x28 / 0x0C (specular map or
        # environment map, no normal map) needs the 2-UV layout those shaders
        # read. Its faces go to a 2-UV declaration of the same object on the
        # same bones, or one is added (export runs again). v3.79 left
        # AODLARA's skin in the 60-byte tangent declarations: exploded in game.
        _need_uv2, _uv2_note = {}, set()
        _lay_cache = {}

        def layout_of(k):
            if k not in _lay_cache:
                try:
                    _lay_cache[k] = _decl_layout(_decl_info(raw, xprbase, mdlbase, k[0], k[1]))
                except Exception:
                    _lay_cache[k] = None
            return _lay_cache[k]
        for key in sorted(contributions):
            if key not in pieces or layout_of(key) == 'uv2' or key[0] in _prop_objs:
                continue
            for ob, polys, owner in list(contributions[key]):
                me = evaluated[ob.name][2]
                need_m = {}
                for pi in polys:
                    s_ = me.polygons[pi].material_index
                    if s_ not in need_m:
                        mat_ = ob.material_slots[s_].material if s_ < len(ob.material_slots) else None
                        need_m[s_] = _material_layout_need(mat_) == 'uv2'
                mv = [pi for pi in polys if need_m[me.polygons[pi].material_index]]
                if not mv:
                    continue
                if (key in locked and key not in replaced) or pieces[key]['joint'] is None:
                    _n = "%s:%s" % (ob.name, pieces[key]['name'])
                    if _n not in _uv2_note:
                        _uv2_note.add(_n)
                        report['warnings'].append(
                            "%s: faces with a specular / environment map without a normal map stay in %s (its "
                            "declaration is locked by the .cat - morph / swing / cloth); they are drawn without "
                            "those maps there" % (ob.name, pieces[key]['name']))
                    continue
                sib = [k for k in sorted(pieces) if k[0] == key[0] and k != key and layout_of(k) == 'uv2'
                       and (k not in locked or k in replaced) and any_bones(k) is not None
                       and pieces[k]['tier'] == pieces[key]['tier'] and any_bones(k) >= any_bones(key)]
                if not sib:
                    _ok = (_tangent_objs is None or (key[0], 'uv2') not in _tangent_objs)
                    _tk = _uv2_decl_template(raw, xprbase, bool(pieces[key].get('blends'))) if _ok else None
                    if _tk is not None:
                        _need_uv2[(key[0], 'uv2')] = (_tk, bool(_decl_info(raw, xprbase, mdlbase, key[0], key[1]).get('extra')),
                                                      key[1])
                    elif _ok:
                        report['warnings'].append(
                            "%s: no 2-UV declaration to copy for %s - faces with a specular / environment map "
                            "without a normal map are drawn without those maps" % (ob.name, pieces[key]['name']))
                    continue
                gone = set(mv)
                polys[:] = [pi for pi in polys if pi not in gone]
                lst = contributions.setdefault(sib[0], [])
                ent = next((c for c in lst if c[0] is ob and not c[2]), None)
                if ent is None:
                    ent = (ob, [], False)
                    lst.append(ent)
                ent[1].extend(mv)
                report['warnings'].append(
                    "%s: %d faces with a specular / environment map and no normal map go in %s (2 UV sets, "
                    "shader 0x28 / 0x0C), not %s" % (ob.name, len(mv), pieces[sib[0]]['name'], pieces[key]['name']))
            contributions[key] = [c for c in contributions[key] if c[1] or c[2]]
            if not contributions[key]:
                del contributions[key]
        if _need_uv2:
            raise _NeedTangentDecls(_need_uv2)
        if report.get('_bust_kept_out'):
            report['warnings'].append("%d faces touching bust weights stay with their other bones (arm), not in the "
                                      "bust piece" % report.pop('_bust_kept_out'))
        if report['unassigned_triangles']:
            bad = [o.name for o in untagged if not o.vertex_groups and o.parent_type != 'BONE']
            report['warnings'].append(
                "%d faces had no joint (no vertex-group weight on a bone with a game piece)%s" %
                (report['unassigned_triangles'], ("; not rigged: " + ", ".join(bad[:6])) if bad else ""))

        # ---- low / shadow models from the high-poly one
        # Only on request (ON): the low and shadow pieces are replaced by
        # copies of the high-poly faces. Never automatic: a model rebuilt this
        # way was drawn wrong from far away in game.
        report['lod_rebuilt'] = []
        _lod_drop = {}
        report['_lod_drop'] = _lod_drop
        if lod_mode == 'ON':
            high = [(k, c) for k, c in sorted(contributions.items()) if pieces.get(k, {}).get('tier') == 'high']
            for tier in ('low', 'shadow'):
                if not express.get(tier):
                    continue
                for k in [k for k in contributions if pieces.get(k, {}).get('tier') == tier]:
                    del contributions[k]
                for _k, contribs in high:
                    for ob, polys, _owner in contribs:
                        scores = face_scores(ob)
                        # The cloth's faces go in the cloth's low piece
                        _lk = report.get('_cloth_piece_lod', {}).get((int(ob.get("DOA_CLOTH", 0) or 0), tier))
                        _lk = _lk if _lk in pieces else None
                        _lsw = _swing_ids(evaluated[ob.name][2], ob, arm_obj) if _lk is not None else None
                        _lkp = report.get('_cloth_piece_lod_par', {}).get((int(ob.get("DOA_CLOTH", 0) or 0), tier))
                        _lkp = _lkp if (_lk is not None and _lkp in pieces) else None
                        _lpar = _cloth_parent_faces(ob, evaluated[ob.name][2], arm_obj) if _lkp is not None else set()
                        for pi in polys:
                            tgt = None
                            if _lk is not None and any(_lsw[v_] >= CLOTH_SID_BASE
                                                       for v_ in evaluated[ob.name][2].polygons[pi].vertices):
                                _kk = _lkp if pi in _lpar else _lk
                                tgt = (None, _kk, pieces[_kk]['name'])
                            tgt = tgt or best_piece(scores[pi], (tier,))
                            if tgt is None:
                                _lod_drop[(tier, ob.name)] = _lod_drop.get((tier, ob.name), 0) + 1
                                continue   # e.g. the head: no low/shadow head piece (none in the game either)
                            lst = contributions.setdefault(tgt[1], [])
                            ent = next((c for c in lst if c[0] is ob), None)
                            if ent is None:
                                ent = (ob, [], False)
                                lst.append(ent)
                            ent[1].append(pi)
                report['lod_rebuilt'].append(tier)
            if _lod_drop:
                report['warnings'].append(
                    "low / shadow rebuild: faces on bones with no low / shadow piece (the game has none for the head "
                    "either) are left out: %s" % ", ".join("%s %s %d" % (o_, t_, n_) for (t_, o_), n_ in sorted(_lod_drop.items())))

        # Layered see-through materials (hel00 DOA2's skirt: green
        # hik00_tex09 under red hik00_tex08, the same 66 faces): the layer
        # drawn first in the scene writes no depth, else the outer one at
        # the same depth failed the depth test and the inner showed on top
        inner_layers = set()
        for ob in untagged:
            me_ = evaluated[ob.name][2]
            if len(ob.material_slots) < 2:
                continue
            spots = {}
            nrm_ = {}
            for p_ in me_.polygons:
                mat_ = ob.material_slots[p_.material_index].material if p_.material_index < len(ob.material_slots) else None
                if mat_ is None or "DOA_CULL" in mat_ or _material_transparency(mat_, True) != 'BLEND':
                    continue
                c_ = p_.center
                k_ = (round(c_.x, 3), round(c_.y, 3), round(c_.z, 3))
                spots.setdefault(k_, set()).add(p_.material_index)
                nrm_.setdefault(k_, {})[p_.material_index] = p_.normal.copy()
            for k_, sl in spots.items():
                if len(sl) > 1:
                    order = sorted(sl)
                    for a_, i_ in enumerate(order[:-1]):
                        # stacked layers face the same way; faces turned
                        # opposite ways (inside / outside of a skirt) are not
                        if any(nrm_[k_][i_].dot(nrm_[k_][j_]) > 0.5 for j_ in order[a_ + 1:]):
                            inner_layers.add(ob.material_slots[i_].material.name)
        if inner_layers:
            report['warnings'].append("see-through layers under another layer at the same faces draw without "
                                      "depth writes (the outer one shows over them): %s" % ", ".join(sorted(inner_layers)))

        # ---- plan blocks per declaration
        tex_names = _texture_names(raw, xprbase, cleanname)
        flat_keys = {}
        piece_names = {}
        for ob in tagged:
            n = _plain_name(ob.name)
            # decl suffix: "_01", and "_00" too when the model was imported
            # a second time over a scene that still had the meshes
            if n.endswith("_%02x" % int(ob['DOA_DECL_INDEX'])):
                n = n[:-3]
            piece_names[(int(ob['DOA_OBJECT_INDEX']), int(ob['DOA_DECL_INDEX']))] = n
        # A stage object whose donor meshes are all gone is written in
        # world space and its node made identity. Stage code gives each object
        # its own matrix (free slots: identity - MT draws 0-36 that way); the
        # A4 AG1N port went into DAN objects 1-16 whose nodes (DAN's animated
        # creature, never drawn by DAN) sit 0.2-1.4 m off, and every piece put
        # there was shifted by that in game.
        _world_objs = set()
        if os.path.basename(str(src)).lower().startswith("stage_"):
            _have = {int(o['DOA_OBJECT_INDEX']) for o in tagged}
            _I4 = Matrix.Identity(4)
            for k_, pc_ in pieces.items():
                _pl = pc_.get('placement')
                if k_[0] not in _have and _pl is not None and any(
                        abs(_pl[r_][c_] - _I4[r_][c_]) > 1e-6 for r_ in range(4) for c_ in range(4)):
                    _world_objs.add(k_[0])
            for k_ in pieces:
                if k_[0] in _world_objs:
                    pieces[k_]['placement'] = Matrix.Identity(4)
        report['_stage_world_objs'] = sorted(_world_objs)
        plans = {}
        missing_imgs = set()
        new_blocks_by_obj = {}
        _tex_now = _texture_entries(raw, xprbase, tmcloffs)

        def needs_own_texture(mat, mb):
            """Never resize the user's image into an original
            texture (or drop its alpha into DXT1)."""
            if mat is not None and mat.name in _ANIM_SCROLL:
                return True              # an animation's sheet is always a new texture
            for _slot, _mt, tid, role in _block_texture_list(raw, mb):
                img = _texture_node_image(mat, tid, role)
                if img is None or tuple(img.size) == (0, 0) or tid >= len(_tex_now):
                    continue
                if tid < len(tex_names) and _image_is_original(img, tid, tex_names[tid]):
                    continue
                e = _tex_now[tid]
                if (_pow2_size(img.size[0]), _pow2_size(img.size[1])) != (e['width'], e['height']):
                    return True
                if role in ('diffuse', 'env') and e['fmt'] == 0x52 and _image_has_alpha(img):
                    return True
                if e['fmt'] == 0x86:
                    # A replaced image never goes into an uncompressed
                    # original slot - it gets its own DXT1 / DXT5 texture
                    return True
            return False
        tex_specs, tex_keys = [], {}
        for key, contribs in sorted(contributions.items()):
            decl, mbs, binfo = decl_blocks(key)
            nb = len(mbs)
            template = _plain_template(raw, mbs)
            slot_block = {}          # (mesh name, slot) -> block position
            new_here = []            # materials getting a new block, in order
            tpl_for = {}             # material -> original block it copies
            layouts = {}             # (key, material) -> shader / layer plan
            claimed = set()
            # shadow pieces: one block, no textures - every material uses it
            untextured = nb > 0 and all(tids <= {0xFFFFFFFF} for _mi, tids in binfo)
            for ob, polys, owner in contribs:
                me = evaluated[ob.name][2]
                used = sorted({me.polygons[pi].material_index for pi in polys})
                for s in used:
                    mat = ob.material_slots[s].material if s < len(ob.material_slots) else None
                    bi = _match_original_block(mat, binfo, piece_names.get(key), key)
                    _lp = None
                    if mat is not None:
                        _base_mb = mbs[bi] if bi is not None else template
                        if _base_mb is not None:
                            _lp = _material_layer_plan(mat, struct.unpack_from('>L', raw, _base_mb + 0x30)[0],
                                                       decl_tangents(key), uv_sets(key),
                                                       report if pieces.get(key, {}).get('tier', 'high') == 'high' else None)
                            # Never a shader that reads another vertex layout
                            # than this declaration's (drawn exploded in game)
                            if _lp is not None:
                                _dl = layout_of(key)
                                _sl = SHADER_LAYOUT.get(_lp[0])
                                if _dl is not None and _sl is not None and _sl != _dl:
                                    _t = ("%s on %s: shader 0x%02X reads the %s vertex layout, this declaration is %s - "
                                          "written with the declaration's own shader instead"
                                          % (mat.name, pieces.get(key, {}).get('name', key), _lp[0], _sl, _dl))
                                    if _t not in report['warnings']:
                                        report['warnings'].append(_t)
                                    _lp = None
                            if _lp is not None:
                                layouts[(key, mat.name)] = _lp
                    if bi is not None and (needs_own_texture(mat, mbs[bi]) or _lp is not None):
                        tpl_for[mat.name] = mbs[bi]
                        bi = None
                    if bi is not None and bi not in claimed:
                        claimed.add(bi)
                        slot_block[(ob.name, s)] = bi
                        continue
                    if bi is not None:   # same original material on a second mesh
                        slot_block[(ob.name, s)] = bi
                        continue
                    if untextured:
                        slot_block[(ob.name, s)] = 0
                        continue
                    shared = next((k for k, m in enumerate(new_here) if m is mat), None)
                    if shared is None:
                        new_here.append(mat)
                        shared = len(new_here) - 1
                    slot_block[(ob.name, s)] = ('new', shared)
            if new_here and template is None:
                raise ValueError("%s decl %d has no material block to clone" % key)
            pc = pieces.get(key, {})
            plans[key] = {'decl': decl, 'nb': nb, 'slot_block': slot_block, 'new': new_here,
                          'template': template, 'contribs': contribs, 'arm': arm_obj,
                          'chain': pc.get('chain', []), 'placement': pc.get('placement'),
                          'keep_slots': key in locked, 'tpl_for': tpl_for,
                          'layouts': {m_: l_ for (k_, m_), l_ in layouts.items() if k_ == key}}
            for mat in new_here:
                roles = [t[3] for t in _block_texture_list(raw, tpl_for.get(mat.name if mat else None, template))]
                _lp = plans[key]['layouts'].get(mat.name if mat else None)
                if _lp is not None:
                    roles = [r_ for _k, r_, _m in _lp[1]]
                imgs = _material_images(mat)
                for r_, im_ in imgs.items():
                    # Say so when an image has no pixels (AODLARA:
                    # four LARAD images pointing at a folder, not a file)
                    if (r_ in ('diffuse', 'specular', 'normal') and im_ is not None and tuple(im_.size) == (0, 0)
                            and (mat.name, im_.name) not in missing_imgs):
                        missing_imgs.add((mat.name, im_.name))
                        report['warnings'].append(
                            "%s: its %s image %s could not be loaded (%s) - exported as flat %s" % (
                                mat.name, r_, im_.name, bpy.path.abspath(im_.filepath) or "no file",
                                "colour" if r_ == 'diffuse' else "normal (no bump)" if r_ == 'normal' else "shine"))
                for role in roles:
                    tk = (mat.name if mat else None, role)
                    if tk in tex_keys:
                        continue
                    img = imgs.get(role)
                    if (role == 'light' and (img is None or tuple(img.size) == (0, 0))
                            and not _stage_key.lower().startswith("stage_")):
                        # No lightmap of its own (or switched off): the block keeps the
                        # costume's own lightmap texture - no made-up 32 x 32 one
                        # Not on stages - NY's new blocks showed the template's
                        # lightmaps (587, 291, 317); they get flat grey again
                        continue
                    if img is not None and img.get("DOA_TEX_INDEX") is not None:
                        # an unchanged texture of this file: point at it
                        tid0 = int(img["DOA_TEX_INDEX"])
                        if tid0 < len(tex_names) and _image_is_original(img, tid0, tex_names[tid0]):
                            tex_keys[tk] = ('id', tid0)
                            continue
                    if (img is None or tuple(img.size) == (0, 0)) and role == 'specular':
                        # no specular map: no mask texture (-1 = white), the
                        # shine is the block's colour alone - every shipped
                        # colour + mask block without a map does this (0x20)
                        tex_keys[tk] = ('id', 0xFFFFFFFF)
                        continue
                    if (img is None or tuple(img.size) == (0, 0)) and role not in ('diffuse', 'specular', 'normal',
                                                                                  'light', 'detail'):
                        # env/unknown maps: keep the template's own texture
                        tex_keys[tk] = None
                        continue
                    # A lightmap / detail layer the material has no
                    # image for gets flat grey (x2 modulate: no change), not
                    # the template's - the KYN port's TAO meshes showed KYN's
                    # own lightmaps and detail textures over their colour
                    if img is not None and tuple(img.size) != (0, 0):
                        w, h = _pow2_size(img.size[0]), _pow2_size(img.size[1])
                        # normal maps carry the specular mask in alpha (all 25
                        # in aya00 / aya05: 0x86 or DXT5): DXT1 read as alpha 1
                        # = full shine on every pixel (v3.28.1 BODY6)
                        fmt = 0x54 if role in ('normal', 'env') or (role == 'diffuse' and _image_has_alpha(img)) else 0x52
                        _has_a = fmt == 0x54
                        # No uncompressed A8R8G8B8 any more (user: opaque
                        # textures DXT1, transparent DXT5, as the game's own); the
                        # v3.72 small-texture A8R8G8B8 rule is gone
                        if role == 'env' and not _image_has_alpha(img):
                            report['warnings'].append(
                                "%s: the reflection image %s has no alpha - full strength (the game's own have the "
                                "strength in the alpha, about 5 - 50%%)" % (mat.name, img.name))
                        if role == 'diffuse' and _has_a:
                            seen = _alpha_at_faces(img, [(evaluated[o_.name][2], [pi for pi in ps
                                                     if evaluated[o_.name][2].polygons[pi].material_index < len(o_.material_slots)
                                                     and o_.material_slots[evaluated[o_.name][2].polygons[pi].material_index].material is mat])
                                                    for o_, ps, _w in contribs])
                            if seen is not None and seen < 0.02:
                                report['warnings'].append(
                                    "%s: the texture %s is see-through on these faces (%.0f%% of them show it) - "
                                    "check the UV map and the image's alpha, or set the material's Transparency "
                                    "to Opaque." % (mat.name, img.name, 100 * seen))
                    else:
                        # flat colour: one shared 32x32 per role and value
                        fk = (role, tuple(round(float(c), 3) for c in imgs.get('color', (1, 1, 1, 1)))
                              if role == 'diffuse' else round(float(imgs.get('spec', 0.5)), 3)
                              if role == 'specular' else (role,))
                        w = h = 32
                        sp = imgs.get('specular')
                        if False and role == 'normal' and sp is not None and tuple(sp.size) != (0, 0):
                            # No normal map but a specular map - a
                            # flat normal map the size of the specular map,
                            # carrying it in alpha (where 0x34 blocks read
                            # their shine mask). Before, the flat normal had
                            # alpha 0 and the specular map was dropped.
                            fk = (role, sp.name)
                            w, h = _pow2_size(sp.size[0]), _pow2_size(sp.size[1])
                        if fk in flat_keys:
                            tex_keys[tk] = flat_keys[fk]
                            continue
                        fmt = 0x54 if role == 'normal' else 0x52
                        flat_keys[fk] = len(tex_specs)
                    if img is not None and tuple(img.size) != (0, 0):
                        # One texture per image (kas00 HD: the bracelet image was
                        # written twice, once per bracelet material)
                        _ik = (img.name, role, fmt, w, h)
                        if _ik in flat_keys:
                            tex_keys[tk] = flat_keys[_ik]
                            continue
                        flat_keys[_ik] = len(tex_specs)
                    tex_keys[tk] = len(tex_specs)
                    tex_specs.append((fmt, w, h))
            if new_here:
                new_blocks_by_obj.setdefault(key[0], []).append(key)

        # ---- structural edits: new textures, then new material blocks
        new_texids = _add_textures(raw, xprbase, tex_specs) if tex_specs else []
        shine_of = {}
        report['new_textures'] = len(new_texids)
        for obj_index, keys in sorted(new_blocks_by_obj.items()):
            blocks, owners, tpl_positions = [], [], []
            mdlbase = _find_model_bases(raw, xprbase)[0]
            num = struct.unpack_from('>L', raw, mdlbase + 0x14)[0]
            tab = struct.unpack_from('>L', raw, mdlbase + 0x20)[0]
            objbase = mdlbase + struct.unpack_from('>L', raw, mdlbase + tab + 4 * obj_index)[0]
            mc = struct.unpack_from('>L', raw, objbase + 0x14)[0]
            mat_tab = struct.unpack_from('>L', raw, objbase + 0x20)[0]
            for key in keys:
                plan = plans[key]
                # template position is stable within this object
                tpl_rel = plan['template'] - plan['decl']['objbase']
                tpl = bytearray(_block_bytes(raw, objbase + tpl_rel))
                tpl_pos = struct.unpack_from('>L', tpl, 0)[0]
                tlist = tlist_tpl = _block_texture_list(raw, objbase + tpl_rel)
                tex_offs = struct.unpack_from('>L', tpl, 0x1C)[0]
                for k, mat in enumerate(plan['new']):
                    own = plan.get('tpl_for', {}).get(mat.name if mat else None)
                    tlist_m = tlist
                    if own is not None:
                        # the original block itself: its settings stay
                        own_rel = own - plan['decl']['objbase']
                        b = bytearray(_block_bytes(raw, objbase + own_rel))
                        tlist_m = _block_texture_list(raw, objbase + own_rel)
                        _lp = plan.get('layouts', {}).get(mat.name if mat else None)
                        if _lp is not None:
                            _nb, _tl = _rebuild_block_layers(b, _lp)
                            if _nb is None:
                                report['warnings'].append("%s: shader 0x%X not used - %s" % (mat.name, _lp[0], _tl))
                            else:
                                b, tlist_m = bytearray(_nb), _tl
                                report['warnings'].append("%s on %s: shader 0x%X (%s)" % (
                                    mat.name, pieces.get(key, {}).get('name', key), _lp[0],
                                    " + ".join(r_ for _k, r_, _m in _lp[1])))
                        tex_offs_m = struct.unpack_from('>L', b, 0x1C)[0]
                        struct.pack_into('>L', b, 0x00, mc + len(blocks))
                        struct.pack_into('>2L', b, 0x10, 0, 3)
                        for t, (_slot, _mt, _tid, role) in enumerate(tlist_m):
                            ti = tex_keys.get((mat.name, role))
                            if ti is None:
                                continue
                            struct.pack_into('>L', b, tex_offs_m + t * 0x40 + 8,
                                             ti[1] if isinstance(ti, tuple) else new_texids[ti])
                        # The material's own settings still apply to its copied
                        # block - a Transparency other than Auto, Backface culling and a
                        # custom texture scroll (AG1N's pond on KYO's environment block
                        # stayed opaque, one-sided and still)
                        _foreign = mat is not None and "DOA_BLEND" not in mat
                        _mode = _material_transparency(mat, _foreign)
                        if _mode is not None:
                            _apply_transparency(b, 0, _mode)
                        # A material that is not the game's gets its own shine
                        # (none unless Game shine is on), not the original block's
                        _sh = _material_shine(mat)
                        if _sh is None and _foreign:
                            _sh = (0.0, 0.0, 0.0, struct.unpack_from('>f', b, 0xB0)[0])
                        if _sh is not None:
                            struct.pack_into('>3f', b, 0xA0, *_sh[:3])
                            struct.pack_into('>f', b, 0xB0, _sh[3])
                        _keep_own_shine(b, 0x80, mat)
                        struct.pack_into('>L', b, 0x70, _material_cull(mat, struct.unpack_from('>L', b, 0x70)[0] or 2))
                        _sv = _scroll_values(mat)
                        if _sv is not None:
                            _put_scroll(b, 0, _sv)
                        blocks.append(bytes(b))
                        owners.append((key, k))
                        tpl_positions.append(struct.unpack_from('>L', _block_bytes(raw, objbase + own_rel), 0)[0])
                        continue
                    b = bytearray(tpl)
                    tlist = tlist_tpl
                    _lp = plan.get('layouts', {}).get(mat.name if mat else None)
                    if _lp is not None:
                        _nb, _tl = _rebuild_block_layers(b, _lp)
                        if _nb is None:
                            report['warnings'].append("%s: shader 0x%X not used - %s" % (mat.name, _lp[0], _tl))
                        else:
                            b, tlist = bytearray(_nb), _tl
                            report['warnings'].append("%s on %s: shader 0x%X (%s)" % (
                                mat.name, pieces.get(key, {}).get('name', key), _lp[0],
                                " + ".join(r_ for _k, r_, _m in _lp[1])))
                    struct.pack_into('>L', b, 0x00, mc + len(blocks))   # matindex
                    struct.pack_into('>L', b, 0x08, key[1])             # declaration
                    struct.pack_into('>2L', b, 0x10, 0, 3)              # range (patched later)
                    struct.pack_into('>L', b, 0x70, _material_cull(mat, 2))
                    _apply_transparency(b, 0, _material_transparency(mat, True) or 'OPAQUE')   # no material: opaque
                    if mat is not None and mat.name in inner_layers:
                        struct.pack_into('>L', b, 0x68, 0)      # no depth write: the outer layer draws over it
                    for t, (_slot, _mt, _tid, role) in enumerate(tlist):
                        ti = tex_keys.get((mat.name if mat else None, role))
                        if ti is None:
                            continue
                        struct.pack_into('>L', b, tex_offs + t * 0x40 + 8,
                                         ti[1] if isinstance(ti, tuple) else new_texids[ti])
                    # colour + mask blocks: shader 0x28 with a mask texture,
                    # 0x20 without. All 11522 shipped 0x20 blocks leave the
                    # mask layer empty; v3.29.0 put the specular map there
                    # under 0x20 and the game drew it as a camera-facing
                    # reflection (BODY6 / BODY7: "the diffuse moves with the
                    # camera", white streaks on the coat and hand plates)
                    # The shader word also fixes the vertex layout the GPU
                    # reads: every shipped 0x20 block is in a decl with 1 UV
                    # set, 0x28 with 2, 0x34 with 3 + tangents (17,000+
                    # blocks, no exception). With 0x28 in a 1-UV decl the
                    # game draws a mess of polygons. So a
                    # mask texture only where the decl has a second UV set;
                    # else no mask (0x20) and the specular map's brightness
                    # goes into the shine colour (_default_shine).
                    shader = struct.unpack_from('>L', b, 0x30)[0]
                    if shader in (0x20, 0x28) and len(tlist) == 2:
                        uv_sets = sum(1 for _o, _d, u_, _l, _p in
                                      _decl_info(raw, xprbase, mdlbase, key[0], key[1])['layers'] if u_ == 5)
                        mask = struct.unpack_from('>L', b, tex_offs + 0x40 + 8)[0]
                        if uv_sets < 2:
                            mask = 0xFFFFFFFF
                            struct.pack_into('>L', b, tex_offs + 0x40 + 8, mask)
                        elif mask == 0xFFFFFFFF:
                            # A 2-UV decl is only ever drawn with
                            # 0x28 (the layout rule above, the other way
                            # round); without a mask image the colour
                            # texture goes in both layers, as on the shipped
                            # hair blocks (helAA, decl 1: [18, 18])
                            mask = struct.unpack_from('>L', b, tex_offs + 8)[0]
                            struct.pack_into('>L', b, tex_offs + 0x40 + 8, mask)
                        shader = 0x20 if mask == 0xFFFFFFFF else 0x28
                        struct.pack_into('>L', b, 0x30, shader)
                    # shine (+0xA0 specular colour, +0xB0 power): the
                    # material's own when set, else the shipped median of
                    # the block's family, one value for every piece
                    # Game shine off = no shine added. A game
                    # material keeps its file's (as imported), the user's
                    # own gets none - the medians were the user's "changed
                    # game shade"
                    shine = _material_shine(mat)
                    _sb = _src_block_addr(raw, xprbase, mat) if shine is None else None
                    if _sb is not None:
                        # A game material keeps its own block's shine on a new block
                        shine = struct.unpack_from('>3f', raw, _sb + 0xA0) + struct.unpack_from('>f', raw, _sb + 0xB0)
                    if shine is None:
                        # Game shine off = no shine on a new block,
                        # whatever material it uses (so new
                        # pieces never shine unasked)
                        shine = (0.0, 0.0, 0.0, struct.unpack_from('>f', tpl, 0xB0)[0])
                    struct.pack_into('>3f', b, 0xA0, *shine[:3])
                    struct.pack_into('>f', b, 0xB0, shine[3])
                    # A game material keeps its own shading
                    # (+0x80 diffuse, +0x90 ambient), not the template's
                    if mat is not None and mat.get("DOA_DIFFUSE") is not None and mat.get("DOA_AMBIENT") is not None:
                        struct.pack_into('>4f', b, 0x80, *[float(c) for c in list(mat["DOA_DIFFUSE"])[:4]])
                        struct.pack_into('>4f', b, 0x90, *[float(c) for c in list(mat["DOA_AMBIENT"])[:4]])
                    if getattr(mat, "doa_color_custom", False):     # v3.53.0
                        struct.pack_into('>4f', b, 0x80, *[float(c) for c in mat.doa_diffuse_color])
                        struct.pack_into('>4f', b, 0x90, *[float(c) for c in mat.doa_ambient_color])
                    elif mat is not None and mat.get("DOA_DIFFUSE_ALPHA") is not None:
                        # An imported DOA2U material's own see-through amount
                        struct.pack_into('>f', b, 0x8C, float(mat["DOA_DIFFUSE_ALPHA"]))
                    _keep_own_shine(b, 0x80, mat)
                    _sv = _scroll_values(mat)
                    if _sv is not None:
                        _put_scroll(b, 0, _sv)
                    blocks.append(bytes(b))
                    owners.append((key, k))
                    tpl_positions.append(tpl_pos)
            positions = _add_material_blocks(raw, xprbase, obj_index, blocks)
            _add_objinfo_records(raw, xprbase, obj_index, tpl_positions, blocks)
            for (key, k), pos in zip(owners, positions):
                plans[key].setdefault('new_pos', {})[k] = pos
            report['new_blocks'] += len(blocks)

        mpp_points, mpp_replaced = {}, {}
        mpp_cand, mpp_xf, mpp_rebuild = {}, {}, set()
        # A vertex that ends up in two pieces with different weight
        # bones (seam of kat's shorts: Chest* = Chest + Hips, LeftUpLeg* =
        # UpLeg + Hips) was folded differently in each and the copies came
        # apart when posed - the gap between hips and legs. Both copies now
        # hang on the bone the pieces share (as the game's own seams do).
        if arm_obj is not None:
            # Per tier - a high vertex copied into the rebuilt low /
            # shadow pieces is not a seam (it blocked every bust point)
            n_seam = 0
            report['_shared_verts'] = set()
            for _tier_s in sorted({pc_['tier'] for pc_ in pieces.values()}):
                _occ = {}
                _user_v = set()      # copies from the user's meshes (not a piece's own original faces)
                for key_, plan_ in plans.items():
                    if not plan_.get('chain') or pieces.get(key_, {}).get('tier', 'high') != _tier_s:
                        continue
                    for ob_, polys_, _own in plan_['contribs']:
                        me_ = evaluated[ob_.name][2]
                        for pi in polys_:
                            for v_ in me_.polygons[pi].vertices:
                                _occ.setdefault((ob_.name, v_), set()).add(key_)
                                if not _own:
                                    _user_v.add((ob_.name, v_))
                # The same point in two of the user's meshes (hel00 DOA2:
                # "hel00-Chest" and "hel00-Chest*" meet at the waist, both copies
                # Chest 0.83 + Hips 0.17 - welded in Blender) is one seam vertex
                # too: one copy went to the rigid Chest piece, the other to the
                # blended Chest*, 2-5 cm apart when posed. Copies with different
                # weights in the scene stay as they are (that gap is the scene's).
                _spot = {}
                _wcache = {}

                def _wsig(obn_, v_):
                    ob_ = bpy.data.objects.get(obn_)
                    me_ = evaluated[obn_][2]
                    nm_ = {g.index: g.name for g in ob_.vertex_groups} if ob_ is not None else {}
                    return tuple(sorted((nm_.get(g.group, ""), round(g.weight, 2))
                                        for g in me_.vertices[v_].groups if g.weight > 0.005))
                for (obn, v_) in list(_occ):
                    ob_ = bpy.data.objects.get(obn)
                    if ob_ is None:
                        continue
                    if obn not in _wcache:
                        _wcache[obn] = _world_matrix(ob_)
                    co_ = _wcache[obn] @ evaluated[obn][2].vertices[v_].co
                    _spot.setdefault((round(co_.x, 4), round(co_.y, 4), round(co_.z, 4)), []).append((obn, v_))
                for _grp in _spot.values():
                    if len(set(_grp)) < 2:     # two copies of the point (one mesh or two)
                        continue
                    # Copies with different weights are joined too
                    # (hel00 DOA2: hel00-Hips / hel00-*UpLeg* meet with Hips 1.0
                    # on one side and UpLeg + Hips on the other - the seam
                    # opened 2-6 cm in game when the thighs moved)
                    ks_ = set()
                    for kv in _grp:
                        ks_ |= _occ[kv]
                    if not any(kv in _user_v for kv in _grp):
                        continue      # the game's own seam, untouched
                    for kv in _grp:
                        _occ[kv] = set(ks_)
                # Vertices in more than one piece - the bust morph
                # leaves them still (kat: the chest copy moved with the breast,
                # the neighbour's copy did not - gaps when her breasts moved)
                report['_shared_verts'] |= {(_tier_s,) + kv for kv, ks in _occ.items() if len(ks) > 1}
                for (obn, v_), keys_ in _occ.items():
                    if len(keys_) < 2 or (obn, v_) not in _user_v:
                        continue      # The game's own pieces keep their weights (unedited export)
                    # A rigid piece hangs on its own bone only (hel00 DOA2:
                    # Chest is rigid, Chest* blends Chest + Hips - the seam copies
                    # were not joined and came 2-5 cm apart)
                    chs = [tuple(plans[k_]['chain'][:2]) if (k_ not in pieces or pieces[k_]['blends'])
                           else tuple(plans[k_]['chain'][:1]) for k_ in keys_]
                    if os.environ.get("DOA_DEBUG_SEAM") and obn == os.environ.get("DOA_DEBUG_SEAM"):
                        print("SEAM", obn, v_, [pieces[k_]['name'] if k_ in pieces else k_ for k_ in keys_], chs)
                    if len(set(chs)) < 2:
                        continue
                    shared = set(chs[0])
                    for c_ in chs[1:]:
                        shared &= set(c_)
                    if len(shared) != 1:
                        continue
                    bone_ = next(iter(shared))
                    for k_ in keys_:
                        plans[k_].setdefault('seam', {})[(obn, v_)] = bone_
                    n_seam += 1
            if n_seam:
                report['warnings'].append("%d seam vertices between pieces with different weight bones hang on "
                                          "the bone those pieces share (no gaps when posed)" % n_seam)
        # ---- geometry
        mdlbase, tmcloffs = _find_model_bases(raw, xprbase)
        capacity_map = _resource_capacity_map(raw, xprbase, tmcloffs)
        written = set()
        for key, plan in sorted(plans.items()):
            decl = _decl_info(raw, xprbase, mdlbase, key[0], key[1])
            mbs = _decl_material_blocks(raw, decl['objbase'], key[1])
            # block position in the object's table -> position among this decl's blocks
            mdl_num = struct.unpack_from('>L', raw, mdlbase + 0x14)[0]
            obj_mc = struct.unpack_from('>L', raw, decl['objbase'] + 0x14)[0]
            obj_tab = struct.unpack_from('>L', raw, decl['objbase'] + 0x20)[0]
            obj_offs = struct.unpack_from('>%dL' % obj_mc, raw, decl['objbase'] + obj_tab)
            decl_pos = {decl['objbase'] + o: i for i, o in enumerate(obj_offs)}
            order = [decl_pos[mb] for mb in mbs]

            def block_of(entry):
                if isinstance(entry, tuple):
                    return order.index(plan['new_pos'][entry[1]])
                return entry   # original blocks keep their positions (first in the list)
            # The declaration's original vertices: (game-space position bytes,
            # rounded UV0) per vertex index. The CAT's MPP morphs (bust
            # jiggle, finger poses) and cloth write to vertices by BYTE
            # OFFSET, so original vertices must keep their slots.
            old_verts = []
            _vt = _read_resource_data_offsets(raw, xprbase)[0]
            _pl = next(((o, d) for o, d, u, l, _p in decl['layers'] if u == 0x0 and l == 0), None)
            _ul = next(((o, d) for o, d, u, l, _p in decl['layers'] if u == 0x5 and l == 0), None)
            if _pl is not None:
                _vb = tmcloffs + _vt[int(decl['vbuf_index'])]
                _ps = len(_pack_dtype(_pl[1], (0.0, 0.0, 0.0)))
                for i in range(int(decl['vert_count'])):
                    q = _vb + i * int(decl['vsize'])
                    uvk = None
                    if _ul is not None and _ul[1] == D3D_FLOAT2:
                        u, v = struct.unpack_from('>2f', raw, q + _ul[0])
                        uvk = (round(u, 4), round(v, 4))
                    old_verts.append((bytes(raw[q + _pl[0]:q + _pl[0] + _ps]), uvk))
            tmp = _build_decl_mesh(src, key, plan, evaluated, block_of, len(mbs), decl,
                                   old_verts, _pl[1] if _pl else None)
            if tmp is None:
                _zero_mesh_slot(raw, xprbase, mdlbase, {'DOA_OBJECT_INDEX': key[0], 'DOA_DECL_INDEX': key[1]}, tmcloffs)
                report['hidden'].append(key)
                continue
            try:
                before = len(raw)
                sa = tmp.data.attributes.get("doa_swing")
                if sa is not None:
                    _sw = [0] * len(tmp.data.vertices)
                    sa.data.foreach_get("value", _sw)
                    swing_out[key] = [(vi, sid) for vi, sid in enumerate(_sw) if sid >= 0]
                    _pa = tmp.data.attributes.get("doa_poly")
                    if _pa is not None and any(CLOTH_SID_BASE <= s_ < 0x40000000 for s_ in _sw):
                        _pv = [0] * len(tmp.data.polygons)
                        _pa.data.foreach_get("value", _pv)
                        cloth_polys[key] = [(_pv[p_.index], tuple(p_.vertices)) for p_ in tmp.data.polygons
                                            if all(CLOTH_SID_BASE <= _sw[v_] < 0x40000000 for v_ in p_.vertices)]
                res = _rewrite_mesh_slot(raw, xprbase, mdlbase, tmcloffs, tmp, None, arm_obj,
                                         capacity_map, allow_grow=allow_grow)
                written.add(key)
                if bust and plan.get('_srcs') and any(key in ent[3] for ent in bust_decls.values()):
                    # Bust points for vertices weighted to the bust
                    # bones that the morph does not move yet
                    vs_ = int(_decl_info(raw, xprbase, mdlbase, key[0], key[1])['vsize'])
                    _bc = {}
                    n_b = 0
                    for ei, sv in enumerate(plan['_srcs']):
                        if not isinstance(sv, tuple) or ei >= len(tmp.data.vertices):
                            continue
                        if (pieces[key]['tier'], sv[0], sv[1]) in report.get('_shared_verts', ()):
                            continue          # a seam: both copies stay together
                        so = bpy.data.objects.get(sv[0])
                        bw = _bust_weight(so, sv[1], bust, _bc) if so is not None else None
                        if not bw:
                            continue
                        tag, amps = bust[bw[0]]
                        ent = bust_decls.get(tag)
                        if not ent or key not in ent[3] or ent[1] == 2:
                            continue
                        c_ = tmp.data.vertices[ei].co
                        rest = _blender_to_game_axes(c_.x, c_.y, c_.z)
                        poss = [tuple(rest)] + [tuple(rest[c] + bw[1] * a[c] for c in range(3)) for a in amps]
                        poss = (poss + [tuple(rest)] * ent[2])[:ent[2]]
                        mpp_points.setdefault(tag, []).append(([(key[1] << 24) | (ei * vs_)], poss, None))
                        n_b += 1
                    if n_b:
                        mpp_replaced.setdefault(key[0], set())
                        report.setdefault('bust_vertices', 0)
                        report['bust_vertices'] += n_b
                if plan.get('_srcs'):
                    # Every written declaration is a candidate for its
                    # object's morph (rebuilt per object after this loop)
                    try:
                        _vs = int(_decl_info(raw, xprbase, mdlbase, key[0], key[1])['vsize'])
                        _co = np.empty(len(tmp.data.vertices) * 3)
                        tmp.data.vertices.foreach_get("co", _co)
                        _co = _co.reshape(-1, 3)
                        _gp = np.stack([_co[:, 0], _co[:, 2], -_co[:, 1]], 1)   # Blender -> game axes
                        mpp_cand[key] = (list(plan['_srcs']), _gp, _vs)
                        mpp_xf.update(plan.get('_xf', {}))
                    except Exception as exc:
                        report['warnings'].append("%s: morph candidates not read (%s)" % (pieces[key]['name'], exc))
                if key in replaced and key in morphed and plan.get('_srcs'):
                    mpp_rebuild.add(key[0])
                report['written'].append((key, res['vertices'], res['indices'], len(raw) != before))
            finally:
                me = tmp.data
                bpy.data.objects.remove(tmp)
                bpy.data.meshes.remove(me)

        _update_bounds(raw, xprbase, {k[0] for k in written})
        # Morphs of replaced pieces, per object over all its written
        # declarations; what the morph cannot write (other objects of the same
        # tier, the object's unwritten declarations) holds its seam points
        # Also when the replaced piece was emptied and its faces went to
        # another (new) declaration of the object (AODLARA: all of Lara's head in decl 2)
        _morph_objs = {k_[0] for k_ in morphed}
        mpp_rebuild |= {k_[0] for k_ in replaced if k_[0] in _morph_objs and any(c_[0] == k_[0] for c_ in mpp_cand)}
        if mpp_rebuild:
            _ents = parse_cat_mpv_mpp(cat_path)
            _vt, _it, _vr, _ir = _read_resource_data_offsets(raw, xprbase)
            _pos_cache = {}

            def _decl_pos(k_):
                if k_ not in _pos_cache:
                    try:
                        _di = _decl_info(raw, xprbase, mdlbase, k_[0], k_[1])
                        _pl = next(((o_, d_) for o_, d_, u_, l_, _p in _di['layers'] if u_ == 0 and l_ == 0), None)
                        if _pl is None or _pl[1] != D3D_FLOAT3 or not _di['vert_count']:
                            _pos_cache[k_] = np.zeros((0, 3))
                        else:
                            _vb = tmcloffs + _vt[int(_di['vbuf_index'])]
                            _vsz = int(_di['vsize'])
                            _pos_cache[k_] = np.array([struct.unpack_from('>3f', raw, _vb + i_ * _vsz + _pl[0])
                                                       for i_ in range(int(_di['vert_count']))])
                    except Exception:
                        _pos_cache[k_] = np.zeros((0, 3))
                return _pos_cache[k_]
            for _obj in sorted(mpp_rebuild):
                _tier = next((pieces[k_]['tier'] for k_ in mpp_cand if k_[0] == _obj and k_ in pieces), 'high')
                def _drawn(k_):
                    # pieces hidden further down (no mesh left in the scene) are not drawn either
                    if k_ in registry and k_ not in written and k_ not in report['hidden'] and k_ not in plans:
                        return False
                    try:
                        return int(_decl_info(raw, xprbase, mdlbase, k_[0], k_[1])['idx_count']) > 3
                    except Exception:
                        return False
                _fixed = [k_ for k_ in pieces if pieces[k_].get('tier') == _tier and k_ not in report['hidden']
                          and (k_[0] != _obj or k_ not in mpp_cand) and _drawn(k_)]
                _fp = [_decl_pos(k_) for k_ in _fixed]
                _fn = [pieces[k_]['name'] for k_, a_ in zip(_fixed, _fp) for _r in range(len(a_))]
                _fp = np.concatenate([a_ for a_ in _fp if len(a_)]) if any(len(a_) for a_ in _fp) else np.zeros((0, 3))
                try:
                    got = _mpp_points_object(_ents, _obj, mpp_cand, mpp_xf, _fp, report, fixed_names=_fn)
                    for tag_, pts_ in got.items():
                        mpp_points.setdefault(tag_, []).extend(pts_)
                    mpp_replaced.setdefault(_obj, set()).update(k_[1] for k_ in mpp_cand if k_[0] == _obj)
                    # old points in the object's hidden declarations move vertices nobody draws
                    mpp_replaced[_obj].update(k_[1] for k_ in report['hidden'] if k_[0] == _obj)
                    mpp_replaced[_obj].update(k_[1] for k_ in written if k_[0] == _obj)
                    mpp_replaced[_obj].update(k_[1] for k_ in pieces if k_[0] == _obj and not _drawn(k_))
                except Exception as exc:
                    report['warnings'].append("object %d: morph data not rebuilt (%s)" % (_obj, exc))

        # cull mode of original blocks, for materials imported with it known
        _pass_objs = set(new_blocks_by_obj)
        for key, plan in plans.items():
            d_now = _decl_info(raw, xprbase, mdlbase, key[0], key[1])
            mbs_now = _decl_material_blocks(raw, d_now['objbase'], key[1])
            for (obn, s_i), entry in plan['slot_block'].items():
                if isinstance(entry, tuple) or entry >= len(mbs_now):
                    continue
                ob_ = evaluated[obn][0]
                mat = ob_.material_slots[s_i].material if s_i < len(ob_.material_slots) else None
                # A material that is not the game's (no file states) on an
                # original block gets its own settings, as on a new block - Auto
                # kept Tina's opaque states and shine under Emi's see-through parts
                _foreign = mat is not None and "DOA_BLEND" not in mat
                mode = _material_transparency(mat, _foreign)
                if mode is not None:
                    _st0 = bytes(raw[mbs_now[entry] + 0x50:mbs_now[entry] + 0x6C])
                    _apply_transparency(raw, mbs_now[entry], mode)
                    if bytes(raw[mbs_now[entry] + 0x50:mbs_now[entry] + 0x6C]) != _st0:
                        # The block changed pass - its record too
                        _set_block_record_pass(raw, xprbase, key[0], mbs_now[entry])
                        _pass_objs.add(key[0])
                # Shadow shapes (shader 7) keep their block's values
                _shadow = struct.unpack_from('>L', raw, mbs_now[entry] + 0x30)[0] == 7
                shine = None if _shadow else _material_shine(mat)
                if shine is None and _foreign:
                    shine = (0.0, 0.0, 0.0, struct.unpack_from('>f', raw, mbs_now[entry] + 0xB0)[0])
                if shine is not None:
                    struct.pack_into('>3f', raw, mbs_now[entry] + 0xA0, *shine[:3])
                    struct.pack_into('>f', raw, mbs_now[entry] + 0xB0, shine[3])
                if getattr(mat, "doa_color_custom", False):
                    # Game colour (+0x80 diffuse, +0x90 ambient)
                    struct.pack_into('>4f', raw, mbs_now[entry] + 0x80, *[float(c) for c in mat.doa_diffuse_color])
                    struct.pack_into('>4f', raw, mbs_now[entry] + 0x90, *[float(c) for c in mat.doa_ambient_color])
                elif mat is not None and mat.get("DOA_DIFFUSE_ALPHA") is not None:
                    struct.pack_into('>f', raw, mbs_now[entry] + 0x8C, float(mat["DOA_DIFFUSE_ALPHA"]))
                if not _shadow:
                    _keep_own_shine(raw, mbs_now[entry] + 0x80, mat)
                _sv = _scroll_values(mat)
                if _sv is not None and struct.unpack_from('>L', raw, mbs_now[entry] + 0x18)[0]:
                    _put_scroll(raw, mbs_now[entry], _sv)
                if mat is None or "DOA_CULL" not in mat:
                    continue
                cur = struct.unpack_from('>L', raw, mbs_now[entry] + 0x70)[0]
                want = _material_cull(mat, cur)
                if want != cur:
                    struct.pack_into('>L', raw, mbs_now[entry] + 0x70, want)

        _sync_objinfo_masks(raw, xprbase, _pass_objs)
        _keep = _parse_index_list(stage_keep) if export_options.is_stage else set()
        for key in registry:
            if key[0] in _keep and key not in written and key not in plans:
                continue                       # Kept as shipped (stage_keep)
            if key not in written and key not in report['hidden'] and key not in plans:
                _zero_mesh_slot(raw, xprbase, mdlbase, {'DOA_OBJECT_INDEX': key[0], 'DOA_DECL_INDEX': key[1]}, tmcloffs)
                report['hidden'].append(key)
        report['freed'] = _shrink_hidden_slots(raw, xprbase, report['hidden'], locked)

        # ---- textures
        if write_textures:
            entries = _texture_entries(raw, xprbase, tmcloffs)
            names = _texture_names(raw, xprbase, cleanname)
            occupied = sorted(set(_texture_region_starts(raw, xprbase, tmcloffs)
                                  + [tmcloffs + o for o in _read_resource_data_offsets(raw, xprbase)[0]]
                                  + [tmcloffs + o for o in _read_resource_data_offsets(raw, xprbase)[1]]))
            jobs = {}   # texid -> (faces, image or None for flat, role, material images)
            for key, plan in plans.items():
                decl_now = _decl_info(raw, xprbase, mdlbase, key[0], key[1])
                mbs_now = _decl_material_blocks(raw, decl_now['objbase'], key[1])
                for ob, polys, _owner in plan['contribs']:
                    me = evaluated[ob.name][2]
                    faces = {}
                    for pi in polys:
                        s = me.polygons[pi].material_index
                        faces[s] = faces.get(s, 0) + 1
                    for s, nf in faces.items():
                        mat = ob.material_slots[s].material if s < len(ob.material_slots) else None
                        entry = plan['slot_block'].get((ob.name, s))
                        if entry is None:
                            continue
                        imgs = _material_images(mat)
                        if isinstance(entry, tuple):
                            mn = mat.name if mat else None
                            for (kmn, role), ti in tex_keys.items():
                                if kmn != mn or ti is None or isinstance(ti, tuple):
                                    continue
                                tid = new_texids[ti]
                                if tid not in jobs or nf > jobs[tid][0]:
                                    jobs[tid] = (nf, imgs.get(role), role, imgs)
                        else:
                            for _slot, _mt, tid, role in _block_texture_list(raw, mbs_now[entry]):
                                img = _texture_node_image(mat, tid, role)
                                if tid >= len(names) or _image_is_original(img, tid, names[tid]):
                                    continue
                                if tid not in jobs or nf > jobs[tid][0]:
                                    if tid in jobs and jobs[tid][1] is not img:
                                        report['warnings'].append(
                                            "texture %d is shared by two different images; the one on "
                                            "more faces wins" % tid)
                                    jobs[tid] = (nf, img, role, imgs)
            for tid, (_nf, img, role, imgs) in sorted(jobs.items()):
                e = entries[tid]
                if e['type'] != b'TX2D' or e['fmt'] not in _WRITABLE_TEXTURE_FORMATS:
                    report['warnings'].append("texture %d: format 0x%X can't be written, kept" % (tid, e['fmt']))
                    continue
                W, H = e['width'], e['height']
                _later = [p_ for p_ in occupied if p_ > e['start']]
                _rend = min(_later) if _later else len(raw)
                if (False and role == 'diffuse' and e['fmt'] == 0x52 and H >= 8 and img is not None
                        and tuple(img.size) != (0, 0) and _image_has_alpha(img)
                        and e['start'] + max(o_ + z_ for o_, z_ in _tile360_chunks(16, (W + 3) // 4, (H // 2 + 3) // 4))
                        <= _rend):
                    # A see-through image on an original DXT1
                    # texture (no alpha): the slot becomes DXT5 at half the
                    # height - the same bytes in the same place, same pitch
                    w20, w24 = struct.unpack_from('>2L', raw, e['info'] + 0x20)
                    H2 = H // 2
                    struct.pack_into('>L', raw, e['info'] + 0x20, (w20 & ~0xFF) | 0x54)
                    struct.pack_into('>L', raw, e['info'] + 0x24, (w24 & ~(0x1FFF << 13)) | ((H2 - 1) << 13))
                    e = dict(e, fmt=0x54, height=H2)
                    H = H2
                    report['warnings'].append("texture %d (%s): see-through - now DXT5 (%dx%d) instead of DXT1"
                                              % (tid, img.name, W, H))
                if img is not None and tuple(img.size) != (0, 0):
                    rgba = _image_rgba(img, W, H, color=(role in ('diffuse', 'env', 'light', 'detail')))
                    what = img.name
                    if role == 'normal':
                        rgba = rgba.copy()
                        nm_px = _normal_map_pixels(imgs.get('normal_socket'), img, rgba)
                        if nm_px is not None:
                            rgba = nm_px
                            what += " (as the scene's nodes feed it)"
                        _nt = []
                        rgba = _repair_normals(rgba, _nt)        # v3.90.22
                        if _nt and _nt[0][0]:
                            report['warnings'].append(
                                "%s: %d texels have no normal (black, usually colour lost under alpha 0 when the image "
                                "was saved) - filled from around them" % (img.name, _nt[0][0]))
                        rgba[..., 3] = _normal_alpha_mask(imgs, W, H)     # 0: no parallax
                else:
                    if role == 'diffuse':
                        c = np.array(imgs['color'], dtype=np.float64)
                        c[:3] = _linear_to_srgb(c[:3])
                    elif role == 'normal':
                        c = np.array([0.5, 0.5, 1.0, 0.0])      # flat; shine from the specular map
                    elif role == 'specular':
                        c = np.array([imgs['spec']] * 3 + [1.0])
                    else:
                        # A costume's lightmap layer multiplies
                        # (mode 6; tin00's own is white, mean 1.0): flat grey
                        # 0.5 drew kat's hands / legs at half brightness.
                        # Stages keep 0.5 (their x2 lightmaps).
                        c = (np.array([0.5, 0.5, 0.5, 1.0]) if os.path.basename(src).lower().startswith('stage_')
                             else np.array([1.0, 1.0, 1.0, 1.0]))
                    rgba = np.broadcast_to(c, (H, W, 4)).copy()
                    what = "flat %s" % role
                    if role == 'normal':
                        rgba[..., 3] = _normal_alpha_mask(imgs, W, H)     # 0: no parallax
                later = [p for p in occupied if p > e['start']]
                _write_texture(raw, e, rgba, min(later) if later else len(raw),
                               normal=role == 'normal' and tid in set(new_texids or ()))
                report['textures_written'].append((tid, role, what, W, H, FORMAT_INFO[e['fmt']][0]))
    finally:
        for _ob, ev, _me in evaluated.values():
            ev.to_mesh_clear()
        for md in saved_mods:
            md.show_viewport = True
        context.view_layer.update()

    if remove_unused and os.path.basename(src).lower().startswith('stage_') and stage_slot != 'NEW':
        # Never on stages - KYN with 171 of 213 textures and its
        # unused material blocks removed crashed on load, and with
        # them it loads. Stage code reaches blocks /
        # textures by number. A new stage (v4.1.4) runs no code of the stage it was
        # made from, so nothing of that one stays in its file.
        remove_unused = False
        report['warnings'].append("Stage: 'Only used materials' is not applied to stages (the stage's code uses "
                                  "its blocks and textures by number); hidden pieces still give their space back")
    if remove_unused:
        # only the materials the scene uses: empty blocks dropped, textures
        # nothing uses removed, pool repacked (also frees the space buffers
        # left behind when they were moved to the end of the file)
        report['removed_materials'], report['removed_textures'] = _remove_unused_materials(raw, xprbase)
        if report['removed_materials']:
            # Removed blocks take their pass out of the header too
            # (hel00: Arm objects kept 0x0A with no blended block left)
            _sync_objinfo_masks(raw, xprbase, range(struct.unpack_from(
                '>L', raw, _mdlinfo_resource(raw, xprbase)[1] + 0x14)[0]))
    elif report.get('freed'):
        _repack_pool(raw, xprbase)              # the hidden pieces' freed buffer space
    # The game takes a declaration's vertices from VBUF number "sum
    # over the earlier declarations of 1 + 2 * extra" (DOA4 Decomp mdl.c /
    # models.md), NOT from the number stored in it; buffers added at the end
    # of the run (writable copies, new declarations) put every later piece on
    # the wrong buffer (cri02: black square + crash; aya01 S-tests: 55
    # pieces off, meshes vanishing / glitching)
    if report.get('_stage_world_objs'):
        _n_ = _stage_nodes_to_world(raw, xprbase, set(report['_stage_world_objs']))
        report['warnings'].append("stage objects %s: donor meshes all replaced - written in world space, "
                                  "%d node matrices set to identity" % (
                                      ", ".join(str(o_) for o_ in report['_stage_world_objs']), _n_))
    _n_seq = _resequence_vbufs(raw, xprbase)
    _pictures_glow(raw, xprbase, [k for _fx, _at, objs_ in taunt_fx for k in objs_])
    if _n_seq:
        report['warnings'].append("%d vertex buffers put back in the game's order (the order of the "
                                  "declarations)" % _n_seq)
    if len(raw) > old_size and not allow_grow:
        raise ValueError("The model needs 0x%X more bytes than the TPR has; enable 'Allow file growth'"
                         % (len(raw) - old_size))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if os.path.normcase(os.path.abspath(str(out))) == os.path.normcase(os.path.abspath(base_path)):
        # Exporting over the file the model was imported from: keep the
        # original so the next export starts from it again.
        model_col["DOA_TPR_BASE"] = _keep_original(base_path, Path(base_path).read_bytes())
    out.write_bytes(raw)
    cat_src = str(model_col.get("DOA_CAT_FILE", ""))
    # Costume buffers (DOA4 Decomp chr_load.c): 20 MB for the .tpr, 4 MB for
    # the .cat; with extra parts (xxxAA) loaded after it the costume gets the
    # character's share (xex 82C5E800: Ayane 9216 / 2048 KB, others 10240 -
    # 16000 KB) and the extra part the rest. aya05 (13 MB, no extra part)
    # works in game.
    entry = COSTUME_BUDGETS.get(os.path.splitext(os.path.basename(src))[0])
    if entry is not None:
        extra, mb, cb = entry
        if len(raw) > mb:
            report['_too_big'] = (len(raw) // 1024, mb // 1024)
            report['warnings'].append(
                "the .tpr is %d KB; the game itself loads this costume into %d KB%s - a bigger file "
                "needs the doa4mods plugin" % (len(raw) // 1024, mb // 1024,
                          (" (%s, its extra part, is loaded after it)" % extra) if extra else ""))
        report['_cat_budget'] = cb
    cat_src = str(model_col.get("DOA_CAT_FILE", ""))
    if cat_src and os.path.isfile(cat_src):
        cat_dst = out.with_suffix(".cat")
        cat_base = _model_cat(model_col)
        if cat_base != cat_src and cat_base != str(model_col.get("DOA_CAT_BASE", "")):
            # The .cat was exported over (its original kept as
            # .orig) and the .blend saved without DOA_CAT_BASE - reading the
            # exported one stacked the chains made in Blender a second time
            # (aya00_customphysics: 7 chains in, 15 out)
            model_col["DOA_CAT_BASE"] = cat_base
            report['warnings'].append("%s was exported over; using its original %s" % (
                os.path.basename(cat_src), os.path.basename(cat_base)))
        cat = Path(cat_base).read_bytes()
        cat = _write_orig_chain_edits(cat, arm_obj, str(model_col.get("DOA_CLEAN_NAME", "")) or _coll_clean_name(arm_obj),
                                      report)
        _gone = _deleted_physics_entries(cat, cat_base, arm_obj)
        _clone_bones, _clone_like = {}, {}
        try:
            _fchains = parse_cat_pendulums(None, data=cat)
        except Exception:
            _fchains = []
        if _fchains and arm_obj is not None:
            _cb = {}
            for b in arm_obj.data.bones:
                if b.get("DOA_SWING_CHAIN") is not None:
                    _cb.setdefault(int(b["DOA_SWING_CHAIN"]), []).append(b)
            _next = 0x1000
            for key_, lst in swing_out.items():
                for n_, (vi, sid) in enumerate(lst):
                    ci = sid >> 8
                    if ci >= NEWCHAIN_BASE or ci >= len(_fchains) or ci not in _cb:
                        continue
                    if int(_fchains[ci]['target_obj']) == key_[0]:
                        continue
                    ck = (ci, key_[0])
                    if ck not in _clone_like:
                        _clone_like[ck] = _next
                        _clone_bones[_next] = sorted(_cb[ci], key=lambda b: int(b.get("DOA_SWING_JOINT", 0)))
                        _next += 1
                    lst[n_] = (vi, (NEWCHAIN_BASE + _clone_like[ck]) * 256 + (sid & 0xFF))
        new_cat, chains_done = _rewrite_swing_chains(cat, orig_raw, bytes(raw), xprbase, swing_out, report)
        report['cat_chains_rewritten'] = chains_done
        new_cat, report['cat_nodes_rewritten'] = _rewrite_node_physics(new_cat, orig_raw, bytes(raw), xprbase,
                                                                       swing_out, report)
        new_cat = _write_cat_collisions(new_cat, model_objects, arm_obj,
                                        str(model_col.get("DOA_CLEAN_NAME", "")) or _coll_clean_name(arm_obj), report)
        new_cat = _cat_lists_into_swing(cat, new_cat, report)
        # Chains made in Blender
        _defs = _newchain_defs(arm_obj, swing_out, pieces, report, bytes(raw), xprbase)
        if _clone_bones:
            _cdefs = _newchain_defs(arm_obj, swing_out, pieces, report, bytes(raw), xprbase, chain_bones=_clone_bones)
            _like_of = {cid: ci for (ci, _o), cid in _clone_like.items()}
            for df in _cdefs:
                df['like'] = _like_of.get(int(df['id']))
                ci_ = df['like']
                try:
                    ch_ = _fchains[ci_]
                    rec_ = int(ch_['record'])
                    root_g = struct.unpack_from('>3f', cat, rec_ + 0x14)
                    dir_g = np.array(struct.unpack_from('>3f', cat, rec_ + 0x24), dtype=np.float64)
                    seg_ = float(struct.unpack_from('>f', cat, rec_ + 4)[0])
                    nj_ = int(cat[rec_])
                    src_k = next(k_ for k_ in sorted(pieces) if k_[0] == int(ch_['target_obj']))
                    P0 = pieces[src_k]['placement']
                    Pc = pieces[(int(df['obj']), 0)]['placement'] if (int(df['obj']), 0) in pieces else P0
                    rb = P0 @ Vector(_game_to_blender_axes(*root_g))
                    rl = Pc.inverted() @ rb
                    db = P0.to_3x3() @ Vector(_game_to_blender_axes(*dir_g))
                    dl = Pc.to_3x3().inverted() @ db
                    dgm = np.array(_blender_to_game_axes(dl.x, dl.y, dl.z), dtype=np.float64)
                    dgm = dgm / max(np.linalg.norm(dgm), 1e-9)
                    df['root'] = np.array(_blender_to_game_axes(rl.x, rl.y, rl.z), dtype=np.float64)
                    df['dirs'] = [dgm * seg_ for _ in range(nj_)]
                    df['len'] = seg_
                except Exception as exc:
                    report['warnings'].append("physics: chain copy %s keeps the Blender bones (%s)" % (df['name'], exc))
            _defs += _cdefs
            report['warnings'].append("physics: %d of the file's chains copied onto the pieces their added "
                                      "vertices went to" % len(_cdefs))
        try:
            report['_torso_shape'] = _torso_shape(
                arm_obj, str(model_col.get("DOA_CLEAN_NAME", "")) or _coll_clean_name(arm_obj), model_objects)
        except Exception as exc:
            report['warnings'].append("physics: torso collision not fitted (%s)" % exc)
        try:
            report['_panel_shapes'] = _panel_leg_shapes(
                arm_obj, str(model_col.get("DOA_CLEAN_NAME", "")) or _coll_clean_name(arm_obj), model_objects)
        except Exception as exc:
            report['warnings'].append("physics: skirt leg shapes not fitted (%s)" % exc)
        try:
            _cn_ = str(model_col.get("DOA_CLEAN_NAME", "")) or _coll_clean_name(arm_obj)
            report['_user_coll'] = {int(df['id']): b''.join(_coll_user_shapes(model_objects, arm_obj, _cn_,
                                                                              int(df['id'])))
                                    for df in _defs if int(df['id']) < 0x1000}
            _nu = sum(1 for o in model_objects if o.type == 'MESH' and int(o.get("DOA_COLL_LIST", 0)) == -1)
            if _nu:
                report['warnings'].append("physics: %d added collision shapes for the chains made in Blender" % _nu)
        except Exception as exc:
            report['warnings'].append("physics: added collision shapes not written (%s)" % exc)
        # Every shape deleted: nothing automatic instead of them
        if _coll_all_deleted(arm_obj, str(model_col.get("DOA_CLEAN_NAME", "")) or _coll_clean_name(arm_obj),
                             parse_cat_collision_lists(cat), model_objects):
            report['_coll_none'] = True
            report['_torso_shape'] = report['_panel_shapes'] = b''
            report['warnings'].append("physics: all collision shapes were deleted - exported without any")
        new_cat, report['cat_chains_made'] = _add_new_chains(
            new_cat, bytes(raw), xprbase, swing_out, _defs, report)
        # Detachable props
        new_cat, report['cat_props'] = _add_props_to_cat(new_cat, prop_defs, report)
        # Effects while taunting
        if taunt_fx:
            new_cat, report['cat_taunt'] = _add_effects_to_cat(
                new_cat, [f for fx_, at_, objs_ in taunt_fx for f in effect_defs(fx_, at_, objs_, arm_obj, report)], report)
        # Morphs of pieces replaced by new meshes
        report['cat_morphs_rebuilt'] = 0
        if mpp_replaced or mpp_points:
            new_cat, report['cat_morphs_rebuilt'] = _rewrite_mpv(new_cat, cat, mpp_replaced, mpp_points, report)
        if _gone:
            new_cat = _drop_physics_entries(new_cat, _gone)
            report['warnings'].append("%d physics records whose bones were deleted are left out of the .cat"
                                      % len(_gone))
        report['cat_physics_removed'] = len(_gone)
        if report.get('_eye_bones_far'):
            report['warnings'].append(
                "eyes on %s stay fixed on the Head: the game turns eyes about its own point (fixed per character "
                "in the game, not in the files), more than 1 cm from these bones - they would swing in and out "
                "of the head" % ", ".join(sorted(report['_eye_bones_far'])))
        # Eye pieces get the eye slots (17 left / 21 right) as in
        # aya05 / bas00 - without one an object hangs from its HieLay parent
        # (aya01's eye bones: the Chest) and the eyes were lost in game
        _eslots = {}
        _wk = {k_[0] for k_, *_r in report.get('written', []) if _r and _r[0]}
        for k_, pc_ in pieces.items():
            if pc_.get('adopted') and pc_['joint'] in report.get('_eye_bones_used', ()) and k_[0] in _wk:
                _eslots[k_[0]] = 17 if pc_['bone'].head_local.x > 0 else 21
        if _eslots:
            new_cat, _ne = _cat_add_slots(new_cat, _eslots)
            if _ne:
                report['warnings'].append("eyes: %s given the eye slots in the .cat (move with the game's eye bones)" %
                                          ", ".join("object %d slot %d" % kv for kv in sorted(_eslots.items())))
        # Cloth made in Blender (MULTI_CLOTH)
        new_cat, report['cat_cloth_made'] = _add_cloth_pieces(
            new_cat, bytes(raw), xprbase, swing_out, cloth_polys, pieces, _cloth_objects(model_objects), report)
        # The cloth's work memory lies after the file in the same
        # buffer (823550C8; emulator: kasAA's 6 hair pieces, 1152 nodes, use
        # 232 KB - about 0.2 KB a node)
        _cw = 256 * int(report.get('_cloth_nodes', 0))
        if len(new_cat) + _cw > report.get('_cat_budget', 0x200000):
            report['warnings'].append(
                "the .cat is %d KB%s; the game loads this costume's .cat into %d KB" % (
                    len(new_cat) // 1024, " + about %d KB cloth work memory" % (_cw // 1024) if _cw else "",
                    report.get('_cat_budget', 0x200000) // 1024))
        same_file = os.path.normcase(os.path.abspath(cat_src)) == os.path.normcase(os.path.abspath(str(cat_dst)))
        if same_file and new_cat != Path(cat_src).read_bytes():
            model_col["DOA_CAT_BASE"] = _keep_original(cat_src, Path(cat_base).read_bytes())
        if not same_file or new_cat != Path(cat_src).read_bytes():
            cat_dst.write_bytes(new_cat)
    # stage collision: edited collision objects -> sXX_dat.bin beside the output
    coll = [ob for ob in model_objects if ob.type == 'MESH' and ob.get('DOA_COLL_KIND') in ('mesh', 'outline')
            and ob.get('DOA_COLL_SECTION') is not None]
    by_file = {}
    dat_outs = []
    for ob in coll:
        by_file.setdefault(str(ob.get('DOA_COLL_FILE', '')), []).append(ob)
    # The importer brings in every collision section of the stage's
    # dat; one whose objects are gone was deleted on purpose (a full stage
    # port), so it is emptied too
    stage_dat = str(model_col.get('DOA_STAGE_DAT', ''))
    if stage_dat and os.path.isfile(stage_dat) and not any(
            os.path.normcase(os.path.abspath(k)) == os.path.normcase(os.path.abspath(stage_dat))
            for k in by_file if k):
        by_file[stage_dat] = []
    for dat_src, obs in by_file.items():
        if not dat_src or not os.path.isfile(dat_src):
            continue
        base_dat = dat_src + ".orig" if os.path.isfile(dat_src + ".orig") else dat_src
        present = {(int(ob['DOA_COLL_SECTION']), int(ob.get('DOA_COLL_PART', 0 if ob.get('DOA_COLL_KIND') == 'mesh'
                                                               else 3))) for ob in obs}
        cleared = _coll_imported_parts(base_dat) - present
        dat_out = str(out.with_name(("s%s_dat.bin" % _file_code) if stage_slot else os.path.basename(dat_src)))
        if os.path.normcase(os.path.abspath(dat_out)) == os.path.normcase(os.path.abspath(dat_src))                 and not os.path.isfile(dat_src + ".orig"):
            Path(dat_src + ".orig").write_bytes(Path(dat_src).read_bytes())
            base_dat = dat_src + ".orig"
        export_stage_collision(base_dat, obs, dat_out, report, cleared,
                               dat_name=("s%s_dat.bin" % stage_slot) if stage_slot else None)
        if not _mods:
            _coll_apply_xex(report, dat_out, (os.path.dirname(dat_out), os.path.dirname(dat_src)))
        dat_outs.append(dat_out)
    if os.path.basename(str(out)) in STAGE_FILE_SIZE_SITES and not _mods:
        _stage_sizes_apply_xex(report, [str(out)] + dat_outs, (os.path.dirname(str(out)), os.path.dirname(src)))
    if _mods:
        _stage_doa4mods_section(report, out, src, stage_slot, stage_menu, dat_outs, stage_name, stage_picture, stage_below,
                                 stage_hidden)
    # A free slot in the versus stage menu
    if not _mods and stage_slot in FREE_STAGE_SLOTS and stage_menu and stage_menu != 'NONE':
        xp = report.get('_game_xex') or _xex_find(os.path.dirname(str(out)), os.path.dirname(src))
        if not xp or not os.path.isfile(xp):
            raise ValueError("Stage menu: no default.xex found - set DOA4 > Export > Game xex")
        toml, n = _xex_stage_menu(xp, stage_menu, FREE_STAGE_SLOTS[stage_slot][0], report)
        if n:
            Path(str(out.with_name("stage_%s.menu.patch.toml" % stage_slot))).write_text(toml)
        report['warnings'].append("stage menu: %s's entry now selects %s (id 0x%02X) - %d words of %s changed"
                                  % (stage_menu, stage_slot, FREE_STAGE_SLOTS[stage_slot][0], n,
                                     os.path.basename(xp)))
    report['size_before'] = old_size
    report['size_after'] = len(raw)
    # Every block's shader against its declaration's vertex layout
    try:
        report['layout_mismatches'] = _layout_mismatches(bytes(raw), xprbase)
    except Exception:
        report['layout_mismatches'] = []
    if report['layout_mismatches']:
        _tan_notes.insert(0, "VERTEX LAYOUT MISMATCH (these blocks draw exploded in game): " + ", ".join(
            "object %d decl %d shader 0x%02X in a %s declaration" % m_ for m_ in report['layout_mismatches']))
    report['warnings'][:0] = _tan_notes + _prop_notes
    return report
