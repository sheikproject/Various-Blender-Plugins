"""The importer for characters, items and stages (.tpr / .tp)."""

from pathlib import Path
import json
import math
import os

import bpy
import numpy as np
from mathutils import Matrix, Vector

from ..exporting.object_info import objinfo_bone_pairs
from ..exporting.originals import _file_crc
from ..exporting.scene import _cat_prop_places, _iter_model_objects
from ..faces.morphs import _mpp_name_collection
from ..formats.binary import fglb, fread
from ..formats.bones import BODY_PARENT, BONES_NAMES, FORCED_PARENT, TWIST_OF, _add_twist_bones
from ..formats.cat import cat_slot_table, find_cat_for_tpr, parse_cat
from ..formats.cat_morphs import mpp_decode_entry, parse_cat_mpv_mpp
from ..formats.cat_physics import (
    parse_cat_bone_objects, parse_cat_cloth_writes, parse_cat_object_chains, parse_cat_pendulums,
    parse_cat_physics_grids, parse_cat_point_rings, parse_cat_sheets)
from ..formats.cat_xtreme2 import doa4_cat_for
from ..formats.stage_dat import stage_dat_tracks
from ..formats.vertex import _game_to_blender_axes, freadd3dtype
from .anim_previews import _make_anim_texture_previews
from .armature import (
    _assign_bone_collections, _attach_extra_part, _mesh_components, attach_armature, create_armature)
from .collections import _child_collection, _cleanup_previous_import, _setup_model_collections
from .doa2u_stage import import_doa2u_stage
from .physics_nodes import (
    _phys_group_verts, _phys_mesh_slots, _phys_node_import, _phys_weight_rigid, _rigid_fit)
from .textures import parsetextures
from ..materials.nodes import build_material
from ..materials.shine import _set_ingame_shine, _show_game_shine, game_shine_table
from ..materials.sources import _TEX_FP_CACHE, _image_fp
from ..physics.bust import _doax2_bust_from_template, _make_bust_bones
from ..physics.chain_settings import _orig_chains_ui_all
from ..physics.collision_shapes import _import_cat_collisions
from ..stage.collision_import import import_stage_collision


IMPORT_BUST_MORPH_AS_SHAPE_KEY = False


def import_now(importoptions):
    (filename, load_textures, sew_submeshes, xray_bones, create_skeleton,
     import_low_poly, import_shadow_poly, import_other, make_smooth) = importoptions

    if not os.path.isfile(filename):
        raise FileNotFoundError(filename)
    with open(filename, "rb") as _f:
        _magic = _f.read(4)
        if _magic == b"XPR0":
            # DOA2 Ultimate (Xbox) stage
            import_doa2u_stage(filename)
            return
        if _magic == b"wwww":
            # unused stage / costume slots ship a placeholder of 'w' bytes
            # (stage_GL1/LOB/MDL/MT/SBE/SNW/ST/WAL/WL2, bra00, hak01, ...)
            raise ValueError("%s is a placeholder file (all 'w' bytes) for an unused slot, "
                             "not a model" % os.path.basename(filename))

    cleanname = os.path.splitext(os.path.basename(filename))[0]
    model_collection, model_collections = _setup_model_collections(cleanname, import_other)
    if not import_other:
        model_collections["other"] = None
    _cleanup_previous_import(filename, model_collection)
    imported_slots = []

    # Open source TPR
    with open(filename, "rb") as f:
        fglb["file"] = f
        fglb["path"] = filename

        # TPR/XPR based containers; preserve the original GMD special case.
        ext = os.path.splitext(filename)[1].upper()
        first3 = fread(0, "3s")
        xprbase = 0xC + (0x1000 if first3 == b"GMD" else 0)

        magic, size, datasize, count = fread(xprbase - 0xC, "4s3L")
        if magic != b"XPR2":
            raise ValueError("Expected XPR2 container, got %r" % magic)

        tmcloffs = xprbase + size
        vtxoffs = []
        idxoffs = []

        for i in range(count):
            rstype, rsoffs, rssize = fread(xprbase + 4 + i * 0x10, "4s2L")
            if rstype == b"VBUF":
                vtxoffs.append(fread(xprbase + rsoffs + rssize - 8) - 3)
            elif rstype == b"IBUF":
                idxoffs.append(fread(xprbase + rsoffs + rssize - 8))

        headernumbers = fread(
            xprbase + fread(xprbase - 0xC + 0x14),
            "12L",
        )
        (
            hunk0is7, hunk1is4, texnum, etexoffs, vbufnum, evbufoffs,
            ibufnum, eibufoffs, hunk7is1, hunk8is2, hunk9is3, hunk10is10
        ) = headernumbers

        mdlbase = fread(xprbase - 0xC + 0x24) + xprbase
        HieLaybase = fread(xprbase - 0xC + 0x44) + xprbase

        # CAT is part of the model-port pipeline: it classifies object indices
        # as high/low/shadow bodyparts and gives their bone type/group.
        catfile = find_cat_for_tpr(filename, model_collection)
        try:
            catfile = doa4_cat_for(catfile, filename, model_collection)     # DOAX2 .cat
        except Exception as exc:
            print("DOA4: could not read %s as a DOAX2 .cat (%s)" % (catfile, exc))
        skeletondecl, hascat = parse_cat(catfile) if catfile else ([{}, {}, {}], False)
        cat_sets = (cat_slot_table(catfile) or {}).get("sets", {}) if catfile else {}
        with open(filename, "rb") as _fb:
            bone_pairs = objinfo_bone_pairs(_fb.read(), xprbase)
        if catfile:
            model_collection["DOA_CAT_FILE"] = os.path.abspath(catfile)
        else:
            print("WARNING: no CAT file found for", filename, "- model will import without CAT body-part placement")

        # Resume the TPR stream explicitly. If an older helper left a closed
        # handle behind, fread() will transparently reopen it from fglb["path"].
        fglb["file"] = f

        # ---------------------------------------------------------------
        # HieLay skeleton
        # ---------------------------------------------------------------
        HieLayoffs = fread(
            HieLaybase + fread(HieLaybase + 0x20),
            "%dL" % fread(HieLaybase + 0x14),
            False,
        )
        HieLays = []

        for offs in HieLayoffs:
            f.seek(HieLaybase + offs)
            hmatrix = Matrix([fread("4f") for _ in range(4)]).transposed()
            idx, parent, bone_child_count = fread(HieLaybase + offs + 16 * 4, "3H")
            bchildren = fread("%dH" % bone_child_count, False)
            HieLays.append([idx, parent, bchildren, hmatrix])

        maxbonelevel = 0
        for i in range(len(HieLays)):
            loc = HieLays[i][3].decompose()[0]
            parentidx = HieLays[i][1]
            bonelevel = 0
            while parentidx != 0xFFFF:
                bonelevel += 1
                loc += HieLays[parentidx][3].decompose()[0]
                parentidx = HieLays[parentidx][1]

            rigtype, bntype, bnsubtype = -1, -1, -1
            bonename = "somebone"

            if hascat:
                for j in range(3):
                    objidx = HieLays[i][0]
                    if objidx in skeletondecl[j]:
                        rigtype = j
                        bntype, bnsubtype = skeletondecl[j][objidx]
                        strrigtype = {0: cleanname, 1: "lo", 2: "sh"}[rigtype]
                        strbntype = BONES_NAMES[bntype] if bntype < len(BONES_NAMES) else "%x" % bntype
                        strbnsubtype = {0x90: "", 0x91: "*"}.get(bnsubtype & 0xFF, "#")
                        bonename = "%s-%s%s" % (strrigtype, strbntype, strbnsubtype)

            loc = Vector(_game_to_blender_axes(*loc))
            HieLays[i] += [rigtype, bntype, bnsubtype, bonename, bonelevel, loc]
            maxbonelevel = max(maxbonelevel, bonelevel)

        # True world matrix per bone (rotation + scale + translation)
        # in Blender axes. M_b = A @ M_game @ A^-1 with A: game (x,y,z) ->
        # Blender (x,-z,y).
        _A = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))
        _Ai = _A.inverted()
        HieWorld = []
        for _i in range(len(HieLays)):
            _M, _j, _seen = HieLays[_i][3].copy(), HieLays[_i][1], {_i}
            while _j != 0xFFFF and _j not in _seen and _j < len(HieLays):
                _seen.add(_j)
                _M = HieLays[_j][3] @ _M
                _j = HieLays[_j][1]
            HieWorld.append(_A @ _M @ _Ai)

        # Skeleton fixes retained from the legacy importer.
        for hidx, h in enumerate(HieLays):
            objidx, parentidx, bchildren, hmatrix, rigtype, bntype, bnsubtype, bonename, bonelevel, loc = h
            if bntype == 1 and bnsubtype == 0x91:
                headbns = [
                    enum for enum, hh in enumerate(HieLays)
                    if hh[4] == 0 and hh[5] == 1 and hh[6] == 0x90
                ]
                if not headbns:
                    HieLays[hidx][6] = 0x90
                    HieLays[hidx][-3] = bonename[:-1]

        for hidx, h in enumerate(HieLays):
            objidx, parentidx, bchildren, hmatrix, rigtype, bntype, bnsubtype, bonename, bonelevel, loc = h
            if parentidx == 0xFFFF and bnsubtype == 0x90 and bntype in FORCED_PARENT:
                pbntype = FORCED_PARENT[bntype]
                parents = [
                    enum for enum, hh in enumerate(HieLays)
                    if hh[4] == 0 and hh[5] == pbntype
                ]
                if len(parents) == 1:
                    HieLays[hidx][1] = parents[0]
                elif len(parents) > 1:
                    HieLays[hidx][1] = parents[0]

        # Forced re-parenting above changes the hierarchy, but
        # bonelevel was computed from the ORIGINAL parents. create_armature
        # builds level by level, so a re-parented bone (LeftLeg -> LeftUpLeg,
        # etc.) was processed before its new parent existed and silently came
        # out with NO parent. Recompute levels from the final parents.
        maxbonelevel = 0
        for _i in range(len(HieLays)):
            _lvl, _p, _seen = 0, HieLays[_i][1], {_i}
            while _p != 0xFFFF and _p not in _seen and _p < len(HieLays):
                _seen.add(_p)
                _lvl += 1
                _p = HieLays[_p][1]
            HieLays[_i][8] = _lvl
            maxbonelevel = max(maxbonelevel, _lvl)

        arm_obj = None
        hieidx_to_bonename = {}
        if create_skeleton:
            arm_obj = create_armature(cleanname, HieLays, maxbonelevel, xray_bones, model_collections["rig"])
            arm_obj["DOA_TPR_FILE"] = filename
            hieidx_to_bonename = {
                b["DOA_HIELAY_INDEX"]: b.name
                for b in arm_obj.data.bones
                if "DOA_HIELAY_INDEX" in b
            }
            _add_twist_bones(arm_obj, cleanname)

        # ---------------------------------------------------------------
        # Physics/cloth grid data (parsed here; placed as either a
        # reference mesh or real vertex weights further down, after the
        # objects below exist - see the "Physics-driven vertex weights"
        # section after the main per-object loop for why: matching a grid
        # to the right mesh object needs that object's real vertex data,
        # which isn't decoded yet at this point in the function).
        physics_grids = parse_cat_physics_grids(catfile) if catfile else []

        # ---------------------------------------------------------------
        # Textures
        # ---------------------------------------------------------------
        textures = []
        if load_textures:
            magic, size, datasize, count = fread(xprbase - 0xC, "4s3L")
            txblockoffset = xprbase + size

            tempttx = parsetextures(f, txblockoffset, xprbase, cleanname)
            for texname, tempimgpath, usealpha in tempttx:
                _tex_alpha = usealpha
                try:
                    img = bpy.data.images.load(tempimgpath, check_existing=True)
                except Exception as exc:
                    print("WARNING: Blender could not load", tempimgpath, exc)
                    textures.append(None)
                    continue

                img.name = texname
                img["DOA_TEX_INDEX"] = len(textures)   # exporter: unchanged image?
                _TEX_FP_CACHE.clear()
                _fp = _image_fp(img)                   # Edited outside Blender?
                if _fp is not None:
                    img["DOA_TEX_FP"] = _fp
                img["DOA_TEX_ALPHA"] = bool(_tex_alpha)   # DXT2-5 / 8888 (decal layers)
                # Do not permanently pack by default; this keeps large 1K/2K
                # texture imports much faster.
                try:
                    img.alpha_mode = "STRAIGHT"
                except Exception:
                    pass
                # The temp file is deleted right below, and Blender
                # drops an image's pixel buffer after the import finishes
                # (measured headless: 512x512 at delete time, 0x0 afterwards,
                # so every material would point at a missing file). Pack the
                # file bytes into the image so it survives.
                try:
                    _ = tuple(img.size)
                    img.pack()
                except Exception as exc:
                    print("WARNING: could not pack", texname, exc)
                textures.append(img)

                try:
                    os.remove(tempimgpath)
                except OSError:
                    pass

        # ---------------------------------------------------------------
        # Model geometry
        # ---------------------------------------------------------------
        objoffs = fread(
            mdlbase + fread(mdlbase + 0x20),
            "%dL" % fread(mdlbase + 0x14),
            False,
        )
        objs = []

        for objidx, objoffset in enumerate(objoffs):
            objbase = mdlbase + objoffset

            objname = "OBJ%02d" % objidx
            activedeclmdl, bntype, bnsubtype = -1, -1, -1
            fndincat = False

            if hascat:
                for section in range(3):
                    if objidx in skeletondecl[section]:
                        fndincat = True
                        activedeclmdl = section
                        bntype, bnsubtype = skeletondecl[section][objidx]
                        objname = "%s-%s%s" % (
                            {0: cleanname, 1: "lo", 2: "sh"}[activedeclmdl],
                            BONES_NAMES[bntype] if bntype < len(BONES_NAMES) else "%x" % bntype,
                            {0x90: "", 0x91: "*"}.get(bnsubtype & 0xFF, "#"),
                        )
                        break

            # Tier import switches. CAT remains the source of truth for
            # high/low/shadow classification even when a tier is not loaded.
            if activedeclmdl == 1 and not import_low_poly:
                continue
            if activedeclmdl == 2 and not import_shadow_poly:
                continue
            if activedeclmdl not in (0, 1, 2) and not import_other:
                continue

            print("# %s (%d:%d)" % (objname, len(objoffs), objidx + 1))

            _, objindex = fread(objbase + 0x30, "2L")
            matoffs = fread(
                objbase + fread(objbase + 0x20),
                "%dL" % fread(objbase + 0x14),
                False,
            )

            if fread(objbase + 0x28) == 0:
                print("  no declaration in this object")
                continue

            declbase = objbase + fread(objbase + 0x28)
            decloffs = fread(
                declbase + fread(declbase + 0x20),
                "%dL" % fread(declbase + 0x14),
                False,
            )

            decls = []
            decl_uvsets = []
            for decloffset in decloffs:
                subdeclbase = declbase + decloffset
                # NOTE (checked directly): this second dword is =1 on every
                # single decl in every file surveyed so far (79/79 in
                # aya00.tpr, 6/6 in ayaAA.tpr - 85/85 overall, including
                # objects with zero extra vertex-position layers). It is
                # NOT a per-object "this has blend-shape data" flag despite
                # the name inherited from the legacy importer - it carries
                # no discriminating signal and should not be used as a
                # blend-shape presence test. Kept as `has_morph` only so the
                # field's original name/position in the struct is easy to
                # find again; its real meaning is still unknown.
                (
                    data_size, has_morph, IBUFindex, IDXcount,
                    vdatalayerscount, VERTcount, primIdxCount
                ) = fread(subdeclbase, "7L")

                vdatalayers = [
                    fread(subdeclbase + 0x30 + i * 0xC, "2LH2B")
                    for i in range(max(0, vdatalayerscount - 1))
                ]
                VBUFindex, vsize = fread(subdeclbase + data_size, "2L")
                decls.append([(VBUFindex, IBUFindex), vsize, vdatalayers, IDXcount, VERTcount])
                decl_uvsets.append(int(primIdxCount))   # +0x18 texcoord sets (DOA4 Decomp MdlDecl)

            declmats = [[] for _ in range(len(decls))]

            mat_cull = {}
            mat_states = {}
            for matoffset in matoffs:
                matbase = objbase + matoffset
                (
                    matindex, unktransparent, vdeclidx, unknull,
                    IDXstart, IDXcount, matTexCount, texsoffs
                ) = fread(matbase, "8L")

                mtrcol = [
                    fread(matbase + 0x80 + i * 0x10, "4f") for i in range(4)
                ]

                txrs = []
                for t in range(matTexCount):
                    texinfo = fread(matbase + texsoffs + t * 0x40, "16L")
                    texslot, unktextype, texglobidx = texinfo[:3]
                    # +0x10 address mode: 0 wrap, 1 mirror, 4 / 6 clamp
                    txrs.append((texslot, unktextype, texglobidx, texinfo[4]))
                # render states +0x50 blend, +0x54 / +0x58 src / dst blend,
                # +0x60 / +0x64 alpha test / reference, +0x68 z write
                _st = fread(matbase + 0x50, "7L")
                mat_states[(vdeclidx, matindex)] = {
                    "blend": _st[0], "src": _st[1], "dst": _st[2], "atest": _st[4],
                    "aref": _st[5], "zwrite": _st[6], "shader": fread(matbase + 0x30)}

                if 0 <= vdeclidx < len(declmats):
                    declmats[vdeclidx].append(
                        (matindex, mtrcol, unktransparent, IDXstart, IDXcount, txrs)
                    )
                    # +0x70 = D3DRS_CULLMODE: 2 one-sided (898 of 1033 sample
                    # materials), 0 double-sided (hair, mesh shirt, cloth)
                    mat_cull[(vdeclidx, matindex)] = fread(matbase + 0x70)

            for enumdecl, (BUFindex, vsize, vdatalayers, IDXcount, VERTcount) in enumerate(decls):
                VBUFindex, IBUFindex = BUFindex
                VBUFbase = tmcloffs + vtxoffs[VBUFindex]

                indices = list(
                    fread(tmcloffs + idxoffs[IBUFindex], "%dH" % IDXcount)
                )
                # A piece an export hid (every material draws the
                # one degenerate triangle) has nothing to show
                _dm = declmats[enumdecl] if enumdecl < len(declmats) else []
                if _dm and all(_c == 0 or (_c == 3 and _s + 2 < len(indices)
                                           and indices[_s] == indices[_s + 1] == indices[_s + 2])
                               for _mi, _mc, _ut, _s, _c, _tx in _dm):
                    print("DOA4 import: %s decl %d draws nothing (hidden by an export) - skipped" % (objname, enumdecl))
                    continue

                verts = []
                normals = []
                blendweights = []
                blendindicies = []
                uvLists = []
                tangents = []
                colors = []
                morph_layers = sorted({
                    _l for _o, _t, _u, _l, _p in vdatalayers if _u == 0x0 and _l != 0
                })
                morph_targets = {layer: [] for layer in morph_layers}

                HANDLED_USAGES = {0x0, 0x1, 0x2, 0x3, 0x5, 0x6, 0xA}
                if morph_layers:
                    # Predicted from doa4.xex's "MorphParam1"/"MorphParam2"
                    # shader constants (confirms blend-shape/morph support
                    # exists in this engine): extra POSITION streams at
                    # usage_layer>0 - the same convention multiple UV
                    # channels use - are the most likely place per-vertex
                    # morph-target shapes live. Not seen in any sample file
                    # so far, so this is unverified against real data;
                    # imported as Blender shape keys named MorphTarget<N>.
                    print(
                        "DOA4 import: %s decl has %d extra POSITION stream(s) "
                        "(usage_layer=%s) - importing as shape keys "
                        "MorphTarget<N>, unverified against real morph data" %
                        (objname, len(morph_layers), morph_layers)
                    )
                for _voff, _vtype, _vusage, _vlayer, _pad in vdatalayers:
                    if _vusage not in HANDLED_USAGES and not (_vusage == 0x0 and _vlayer in morph_targets):
                        print(
                            "DOA4 import: %s decl has an unrecognized vertex "
                            "usage code 0x%X (usage_layer=%d) - this stream "
                            "will be silently skipped" % (objname, _vusage, _vlayer)
                        )

                for vi in range(VERTcount):
                    uvs = []
                    for vdatalayeroffset, vd3dtype, vusage, vusagelayer, padding in vdatalayers:
                        vals = freadd3dtype(
                            vd3dtype, VBUFbase + vi * vsize + vdatalayeroffset
                        )

                        if vusage == 0x0:
                            if vusagelayer == 0:
                                verts.append(_game_to_blender_axes(*vals[:3]))
                            elif vusagelayer in morph_targets:
                                morph_targets[vusagelayer].append(_game_to_blender_axes(*vals[:3]))
                        elif vusage == 0x1:
                            blendweights.append(vals)
                        elif vusage == 0x2:
                            blendindicies.append(vals)
                        elif vusage == 0x3:
                            normals.append(_game_to_blender_axes(*vals[:3]))
                        elif vusage == 0x5:
                            for ui in range(0, len(vals) - 1, 2):
                                uvs.append((vals[ui], 1 - vals[ui + 1]))
                        elif vusage == 0x6:
                            tangents.append(vals)
                        elif vusage == 0xA:
                            colors.append(vals)

                    uvLists.append(uvs)

                uvLists = list(zip(*uvLists)) if uvLists else []

                # Build triangle list with the same strip handling as the
                # original importer.
                faces = []
                matfaces = []

                for enumm, mtr in enumerate(declmats[enumdecl]):
                    IDXstart, IDXcount = mtr[3], mtr[4]
                    clockwise = True

                    for ii in range(IDXstart, IDXstart + IDXcount - 2):
                        tri = indices[ii:ii + 3]
                        if len(tri) < 3:
                            break
                        if 0xFFFF in tri:
                            clockwise = True
                            continue
                        if len(tri) != len(set(tri)):
                            clockwise = not clockwise
                            continue

                        if clockwise:
                            faces.append(tuple(tri))
                        else:
                            faces.append((tri[0], tri[2], tri[1]))

                        matfaces.append(enumm)
                        clockwise = not clockwise

                mesh_name = objname if not bpy.data.meshes.get(objname) else "%s_%02x" % (objname, enumdecl)
                me = bpy.data.meshes.new(mesh_name)
                me.from_pydata(verts, [], faces)
                me.update()
                # The vertex's index in the file, kept through edits so
                # the exporter can give a moved vertex back its own slot
                _vid = me.attributes.new("doa_vid", "INT", "POINT")
                _vid.data.foreach_set("value", list(range(len(me.vertices))))

                # UV layers
                for uv_enum, uv_list in enumerate(uvLists):
                    uv_layer = me.uv_layers.new(name="UV%d" % uv_enum)
                    for poly in me.polygons:
                        for li in poly.loop_indices:
                            vi = me.loops[li].vertex_index
                            if vi < len(uv_list):
                                uv_layer.data[li].uv = uv_list[vi]

                if me.uv_layers:
                    me.uv_layers.active_index = 0

                # D3DCOLOR vertex colours (big-endian ARGB, usage 10)
                # as the point colour attribute "Col". Pre-lit meshes (colour
                # and no normal) are lit by them in game.
                has_vcol = len(colors) == len(me.vertices) and len(colors) > 0
                prelit = has_vcol and not normals
                if has_vcol:
                    _ca = me.color_attributes.new("Col", "BYTE_COLOR", "POINT")
                    _cv = np.asarray(colors, dtype=np.float32).reshape(-1, 4)
                    _cv = _cv[:, [1, 2, 3, 0]] / 255.0          # ARGB -> RGBA
                    try:
                        _ca.data.foreach_set("color_srgb", _cv.ravel())
                    except (AttributeError, TypeError):
                        _ca.data.foreach_set("color", _cv.ravel())

                # Custom normals, when the imported data length matches.
                if len(normals) == len(me.vertices):
                    try:
                        me.set_sharp_from_angle(angle=3.14159)
                    except Exception:
                        pass
                    try:
                        me.normals_split_custom_set_from_vertices(normals)
                    except Exception:
                        pass

                ob = bpy.data.objects.new(mesh_name, me)
                target_collection = (model_collections["high"] if activedeclmdl == 0 else
                                     model_collections["low"] if activedeclmdl == 1 else
                                     model_collections["shadow"] if activedeclmdl == 2 else
                                     model_collections.get("other"))
                if target_collection is None:
                    raise RuntimeError("Internal: unclassified object was not skipped and no Other collection exists")
                target_collection.objects.link(ob)
                imported_slots.append((int(objidx), int(enumdecl)))
                # Metadata required by the experimental exporter.
                ob["DOA_TPR_FILE"] = filename
                ob["DOA_OBJECT_INDEX"] = int(objidx)
                ob["DOA_DECL_INDEX"] = int(enumdecl)
                ob["DOA_VERT_COUNT"] = int(VERTcount)
                ob["DOA_VSIZE"] = int(vsize)
                ob["DOA_VBUF_INDEX"] = int(VBUFindex)
                ob["DOA_IBUF_INDEX"] = int(IBUFindex)
                ob["DOA_CAT_MODEL"] = int(activedeclmdl)
                ob["DOA_CAT_MODEL_NAME"] = {0: "high", 1: "low", 2: "shadow"}.get(activedeclmdl, "unclassified")
                ob["DOA_CAT_BNTYPE"] = int(bntype)
                ob["DOA_CAT_BNSUBTYPE"] = int(bnsubtype)
                if objidx in cat_sets:
                    # Alternative prop sets (zac00, ryu, jan): only
                    # set 0 is shown, like the game's default
                    ob["DOA_CAT_SET"] = int(cat_sets[objidx])
                    if cat_sets[objidx] != 0:
                        try:
                            ob.hide_set(True)
                        except RuntimeError:
                            pass
                        ob.hide_render = True
                ob["DOA_HAS_SKIN_WEIGHTS"] = bool(blendweights and blendindicies)
                # Keep raw blend weights (joint "*" pieces have
                # weights but no indices) as point attributes doa_bw0..3.
                if blendweights and len(blendweights) >= VERTcount:
                    _bw = np.zeros((VERTcount, 4), dtype=np.float32)
                    for _vi in range(VERTcount):
                        _w = list(blendweights[_vi])[:4]
                        _bw[_vi, :len(_w)] = _w
                    for _c in range(4):
                        _at = me.attributes.new("doa_bw%d" % _c, "FLOAT", "POINT")
                        _at.data.foreach_set("value", _bw[:, _c])
                # Low-poly and shadow-poly parts are first-class imported objects.
                # Do not discard them during import; they retain their original
                # CAT object index/model classification for a future exporter.
                bpy.context.view_layer.objects.active = ob
                ob.select_set(True)

                if morph_targets:
                    # No shape key for a target that is just a copy
                    # of the mesh (writable copies the game overwrites at run
                    # time - an exported chest with copies for its chains came
                    # back with MorphTarget keys the user never had)
                    _base = np.empty(len(me.vertices) * 3, dtype=np.float32)
                    me.vertices.foreach_get("co", _base)
                    for _layer in sorted(morph_targets):
                        _positions = morph_targets[_layer]
                        if len(_positions) != len(me.vertices):
                            print(
                                "DOA4 import: %s MorphTarget%d has %d positions for "
                                "%d vertices - skipping, data doesn't line up" %
                                (objname, _layer, len(_positions), len(me.vertices))
                            )
                            continue
                        _pa = np.asarray(_positions, dtype=np.float32).ravel()
                        if len(_pa) == len(_base) and (len(_pa) == 0 or float(np.abs(_pa - _base).max()) < 1e-5):
                            continue
                        if me.shape_keys is None:
                            ob.shape_key_add(name="Basis", from_mix=False)
                        _sk = ob.shape_key_add(name="MorphTarget%d" % _layer, from_mix=False)
                        _sk.data.foreach_set("co", _pa)

                # Create Blender 4.2 materials.
                shine_table = game_shine_table(filename, catfile)
                for matindex, mtrcol, transparentmat, IDXstart, IDXcount, txrs in declmats[enumdecl]:
                    matname = objname + "_" + str(matindex)
                    valid_txrs = []
                    if load_textures:
                        valid_txrs = [
                            r for r in txrs
                            if r[2] != 0xFFFFFFFF and 0 <= r[2] < len(textures) and textures[r[2]] is not None
                        ]
                    _info = dict(mat_states.get((enumdecl, matindex), {}))
                    _info.update(kinds=[r[1] for r in txrs], addresses=[r[3] for r in txrs],
                                 prelit=prelit, vcol=has_vcol,
                                 uv_sets=decl_uvsets[enumdecl] if enumdecl < len(decl_uvsets) else len(uvLists))

                    mat = build_material(
                        matname,
                        mtrcol,
                        transparentmat,
                        valid_txrs,
                        textures,
                        len(uvLists),
                        _info,
                    )
                    # A mask layer holding the colour texture itself is the game's
                    # "no specular map" (2-UV pieces must use shader 0x28): no Specular node
                    if mat.use_nodes and mat.node_tree is not None:
                        _nds = [n_ for n_ in mat.node_tree.nodes if n_.type == 'TEX_IMAGE']
                        _dif = {n_.get('DOA_TEX_GLOBAL_INDEX') for n_ in _nds if n_.get('DOA_ROLE') == 'diffuse'}
                        for n_ in _nds:
                            if n_.get('DOA_ROLE') == 'specular' and n_.get('DOA_TEX_GLOBAL_INDEX') in _dif:
                                mat.node_tree.nodes.remove(n_)
                    cull = mat_cull.get((enumdecl, matindex), 2)
                    mat["DOA_CULL"] = int(cull)
                    _set_ingame_shine(mat, mtrcol[2], mtrcol[3][0], shine_table)     # v3.90.20
                    _show_game_shine(mat)        # v3.90.19
                    # The block this material IS (object, declaration, material
                    # index): the export keeps that block's own settings. Matching by
                    # texture number alone failed where two blocks share a texture
                    # (kas00 OBJ30 bracelets: blocks 0 and 3 both texture 73) and the
                    # material got a plain template block with no shine
                    mat["DOA_SRC_BLOCK"] = [int(objidx), int(enumdecl), int(matindex)]
                    mat.use_backface_culling = cull != 0
                    me.materials.append(mat)

                for enumf, poly in enumerate(me.polygons):
                    if enumf < len(matfaces):
                        poly.material_index = matfaces[enumf]
                    poly.use_smooth = make_smooth

                # Vertex groups / skinning. The legacy importer created groups named
                # wgroup0/wgroup1, but Blender's Armature modifier needs groups whose
                # names match actual bone names. Use the game's blend indices to map each
                # weight component to the corresponding HieLay bone.
                if create_skeleton and arm_obj is not None:
                    group_cache = {}

                    if blendweights and not blendindicies:
                        # Confirmed against real TPRs (aya02/hel00): a usage==0x1
                        # (blend weight) layer can be present with no matching
                        # usage==0x2 (blend index) layer anywhere in the same
                        # decl. Whatever bone(s) those weights should blend
                        # towards isn't encoded per-vertex in this container -
                        # it lives somewhere else that hasn't been identified
                        # yet, possibly in the per-object "ObjInfo" record
                        # (nested inside the "MdlInfo" USER resource). Until
                        # that's solved this mesh silently falls through to
                        # the single-bone rigid fallback below, which is
                        # visually correct at a rigid joint but flattens any
                        # actual smooth blending (e.g. elbows/shoulders) that
                        # the source data intended.
                        print(
                            "DOA4 import: %s has blend weights but no blend "
                            "indices - falling back to rigid single-bone "
                            "weighting for this part (smooth blending at "
                            "this joint will look flatter than in-game)" %
                            objname
                        )

                    if blendweights and blendindicies:
                        for vi in range(min(VERTcount, len(blendweights), len(blendindicies))):
                            weights = blendweights[vi]
                            indices_for_vertex = blendindicies[vi]
                            for comp, weight in enumerate(weights):
                                if weight == 0:
                                    continue
                                if comp >= len(indices_for_vertex):
                                    continue

                                bone_idx = int(indices_for_vertex[comp])
                                if not (0 <= bone_idx < len(HieLays)):
                                    continue

                                bone_name = hieidx_to_bonename.get(bone_idx)
                                if not bone_name or bone_name not in arm_obj.data.bones:
                                    continue

                                vg = group_cache.get(bone_name)
                                if vg is None:
                                    vg = ob.vertex_groups.get(bone_name)
                                    if vg is None:
                                        vg = ob.vertex_groups.new(name=bone_name)
                                    group_cache[bone_name] = vg
                                vg.add([vi], float(weight), "REPLACE")

                    # Rigid body-part fallback: any object classified by CAT
                    # (any tier - high/low/shadow, either subtype) falls back
                    # to being assigned wholly to its corresponding bone when
                    # the VBUF has no usable skin-weight/index streams. The
                    # armature only ever contains bones built from the
                    # high-poly/"normal" naming convention (create_armature()
                    # only creates bones for rigtype==0 and bnsubtype==0x90),
                    # so the fallback target must use that same convention
                    # even when this object itself is low-poly/shadow/*, or
                    # it would look up a bone name ("lo-LeftHand" etc.) that
                    # never exists and silently do nothing - which is exactly
                    # what left every low-poly/shadow/Other mesh with zero
                    # vertex groups (and therefore undeformed by the
                    # armature) once those tiers started always importing.
                    # Joint pieces ("*" objects: knees, elbows,
                    # shoulders, ...) carry blend weights without indices.
                    # Measured on aya00 at every seam with the neighbouring
                    # rigid meshes: weight k belongs to the k-th body
                    # ancestor of the piece's own bone (w0 = LeftLeg,
                    # w1 = LeftUpLeg, w2 = Hips for LeftLeg*).
                    if (not group_cache and blendweights and not blendindicies
                            and 0 <= bntype < len(BONES_NAMES)):
                        base = BONES_NAMES[bntype]
                        is_joint_piece = (bnsubtype & 0xFF) == 0x91
                        if base.endswith("ForeArm") and not is_joint_piece:
                            second = TWIST_OF[base]          # forearm mesh: elbow end / wrist end
                        elif base.endswith("Hand") and is_joint_piece:
                            second = TWIST_OF[base]          # wrist piece: hand / forearm twist
                        else:
                            second = BODY_PARENT.get(base)   # e.g. knee piece: Leg / UpLeg
                        chain = ["%s-%s" % (cleanname, n) for n in (base, second) if n]
                        chain = [n for n in chain if n in arm_obj.data.bones]
                        if chain:
                            per_bone = {}
                            for vi in range(min(VERTcount, len(blendweights))):
                                ws = [float(x) for x in list(blendweights[vi])[:4]]
                                # w0 own bone, w1 second influence; w2/w3 are
                                # interior joint influences (no bone in the
                                # file) - shared half/half between the two.
                                extra = sum(ws[2:])
                                ws2 = [ws[0] + extra / 2] + ([ws[1] + extra / 2] if len(ws) > 1 else [])
                                for comp, weight in enumerate(ws2):
                                    if weight > 1e-6:
                                        bn = chain[min(comp, len(chain) - 1)]
                                        per_bone.setdefault(bn, {}).setdefault(round(weight, 6), []).append(vi)
                            for bn, by_w in per_bone.items():
                                vg = ob.vertex_groups.get(bn) or ob.vertex_groups.new(name=bn)
                                group_cache[bn] = vg
                                for weight, vids in by_w.items():
                                    vg.add(vids, weight, "ADD")
                    if not group_cache and 0 <= bntype < len(BONES_NAMES):
                        strbntype = BONES_NAMES[bntype]
                        strbnsubtype = {0x90: "", 0x91: "*"}.get(bnsubtype & 0xFF, "#")
                        fallback_name = "%s-%s%s" % (cleanname, strbntype, strbnsubtype)
                        if fallback_name in arm_obj.data.bones:
                            vg = ob.vertex_groups.get(fallback_name)
                            if vg is None:
                                vg = ob.vertex_groups.new(name=fallback_name)
                            vg.add(range(VERTcount), 1.0, "REPLACE")

                    # Skinned parts of stage skeletons (no CAT slot):
                    # the two ObjInfo bones weighed by the FLOAT2 blend weights
                    if (not group_cache and not ob.vertex_groups and activedeclmdl not in (0, 1, 2)
                            and blendweights and not blendindicies and objidx in bone_pairs):
                        _node_of = {_h[0]: _hi for _hi, _h in enumerate(HieLays)}
                        _names = [hieidx_to_bonename.get(_node_of.get(_b, -1)) for _b in bone_pairs[objidx]]
                        if all(_n in arm_obj.data.bones for _n in _names if _n) and all(_names):
                            _w = np.asarray([list(_x)[:2] + [0.0] * (2 - len(list(_x)[:2]))
                                             for _x in blendweights[:VERTcount]], dtype=np.float64)
                            for _k, _bn in enumerate(_names):
                                vg = ob.vertex_groups.get(_bn) or ob.vertex_groups.new(name=_bn)
                                group_cache[_bn] = vg
                                for _wv in np.unique(np.round(_w[:, _k], 6)):
                                    if _wv > 1e-6:
                                        vg.add(np.nonzero(np.round(_w[:, _k], 6) == _wv)[0].tolist(), float(_wv), "REPLACE")

                    # Unclassified "Other" objects (aya00's hip
                    # mask, eye pieces, accessories) had no vertex groups
                    # at all, so they never followed the rig. Bind them
                    # rigidly to their own HieLay bone (every HieLay entry
                    # has a bone; the object sits at that bone's matrix).
                    if not group_cache and not ob.vertex_groups:
                        own_bone = next(
                            (hieidx_to_bonename.get(_hi) for _hi, _h in enumerate(HieLays)
                             if _h[0] == objidx), None)
                        if own_bone and own_bone in arm_obj.data.bones:
                            vg = ob.vertex_groups.new(name=own_bone)
                            vg.add(range(VERTcount), 1.0, "REPLACE")

                    # Always add the Armature modifier for high/low/shadow meshes when
                    # skeleton import is enabled. This keeps all three CAT model tiers
                    # associated with the same rig, even when a low/shadow part is rigid
                    # or lacks explicit weights.
                    attach_armature(ob, arm_obj)

                me.update()

                # CAT-separated models are intentionally kept as separate
                # objects so a later exporter can preserve their object index.
                if activedeclmdl == 0:
                    objs.append(ob)

                # Place mesh according to HieLay. All CAT tiers (high/low/
                # shadow) and unclassified "Other" meshes now share the same
                # location - previously low/shadow/other were shifted away
                # from high-poly for a side-by-side viewport comparison, but
                # every tier needs to be co-located in the scene.
                for _hi, h in enumerate(HieLays):
                    if h[0] == objidx:
                        if activedeclmdl not in (0, 1, 2):
                            # "Other" meshes: full bone matrix
                            ob.matrix_basis = HieWorld[_hi]
                        else:
                            ob.location = h[-1]
                        break

                ob.select_set(False)

        # -------------------------------------------------------------
        # Physics-driven vertex weights (real skin weights on the actual
        # mesh, not just a disconnected reference mesh)
        # -------------------------------------------------------------
        # Runs after every high-poly mesh object above is already
        # imported and placed, because the matching step below needs
        # their real per-vertex data.
        #
        # Two problems, one measurement. The existing physics-reference-
        # mesh code (parse_cat_physics_grids() call further up) anchors
        # each grid by GUESSING a bone from CAT classification (prefer a
        # root bone CAT calls Head, else just the first root) - that's
        # right for ayaAA.tpr (a hair-only accessory file, which really
        # does have a Head root) but wrong for a full costume file like
        # hak08.tpr, which has NO Head-classified root at all (Head sits
        # three levels under Chest instead) - so it silently anchored to
        # whichever root came first, nowhere near the real sleeve/skirt
        # position.
        #
        # Fixed here by measuring instead of guessing: each grid's own
        # raw local node positions (converted to Blender axes, NOT yet
        # anchored to any bone) are compared directly against every
        # already-imported object's own LOCAL vertex coordinates
        # (ob.data.vertices[i].co - i.e. before that object's ob.location
        # translation). If a grid and an object share the same bone-local
        # frame, their point clouds land on top of each other with no
        # translation at all. Confirmed on hak08.tpr/.cat: sampled
        # vertices of 3 of its 6 grids land within 0-2cm of a specific
        # mesh object (furisode_l/r -> the LeftArm/RightArm sleeve mesh,
        # both exact 0.0m; ha08skart -> a Chest-classified object, exact
        # 0.0m; ha08inner -> a Hips-classified object, 1.9cm) - not
        # coincidental proximity, a real correspondence. The remaining
        # two grids (ha08obi_l/r) had no object anywhere in the file
        # within 5cm (closest was ~7cm, to an unrelated hand mesh) and
        # are correctly left unbound below rather than forced onto a
        # wrong match - some cloth pieces may only be represented by
        # their physics grid with no separate render mesh matched here,
        # or need a different search (e.g. against low-poly objects,
        # which this pass does not check).
        # Exact cloth bindings (GRID_WRITE: node -> the vertices it
        # writes). Every piece of every cloth .cat gets one bone per node,
        # its vertices weighted 1.0 to their node; the geometric matching
        # below only runs for pieces this can't place.
        exact_cloth = set()
        # Object locations set during the import only reach
        # matrix_world on an update - jan00's trouser pieces (at their leg)
        # had their sheet bones built 0.45 m away, at the unplaced piece
        bpy.context.view_layer.update()
        if catfile and objs and create_skeleton and arm_obj is not None:
            _pieces = parse_cat_cloth_writes(catfile)
            _slot = {}
            for _ob in objs:
                if "DOA_OBJECT_INDEX" in _ob and "DOA_DECL_INDEX" in _ob:
                    _slot.setdefault((int(_ob["DOA_OBJECT_INDEX"]), int(_ob["DOA_DECL_INDEX"])), _ob)
            # Boy00's sword cloth writes OBJ01, an "Other" piece
            for _k, _ob in _phys_mesh_slots(model_collection).items():
                _slot.setdefault(_k, _ob)
            _plan = []
            for pc in _pieces:
                vmap, bad = {}, 0
                for node, lst in pc["writes"].items():
                    for decl, off in lst:
                        _ob = _slot.get((pc["obj"], decl))
                        vs = int(_ob.get("DOA_VSIZE", 0)) if _ob is not None else 0
                        if not vs or off % vs or off // vs >= len(_ob.data.vertices):
                            bad += 1
                            continue
                        vmap.setdefault(node, []).append((_ob, off // vs))
                if not vmap or bad > 0.02 * max(1, pc["write_count"]):
                    print("DOA4 import: cloth '%s' - %d of %d written vertices not in object %d; left to the "
                          "geometric match" % (pc["name"], bad, pc["write_count"], pc["obj"]))
                    continue
                _plan.append((pc, vmap))
            if _plan:
                bpy.context.view_layer.objects.active = arm_obj
                arm_obj.select_set(True)
                bpy.ops.object.mode_set(mode="EDIT")
                _eb = arm_obj.data.edit_bones
                _Minv = arm_obj.matrix_world.inverted()
                for pc, vmap in _plan:
                    _ob0 = next(iter(vmap.values()))[0][0]
                    parent = next((hieidx_to_bonename.get(_hi) for _hi, _h in enumerate(HieLays)
                                   if _h[0] == pc["obj"]), None)
                    fixed_bone = {n: b for n, b in pc["fixed"]}
                    # A bone for EVERY grid node (nodes that write no
                    # vertex still pull on their neighbours), pinned nodes
                    # from their bone. v3.40.0: the strands follow the
                    # cloth's own springs - each node hangs from its grid
                    # neighbour (type 1) one step nearer a pinned node, the
                    # one between it and its bend partner (type 3) two steps
                    # up, i.e. straight up its strand (the triangles' breadth-
                    # first order hung nodes from the next strand: bones
                    # across korAA's face). Tails point down the strand.
                    P = pc["positions"]
                    heads = [_Minv @ (_ob0.matrix_world @ Vector(_game_to_blender_axes(*pos))) for pos in P]
                    s1, s3 = {}, {}
                    for a_, b_, t_ in pc.get("springs", []):
                        if t_ in (1, 3):
                            (s1 if t_ == 1 else s3).setdefault(a_, set()).add(b_)
                            (s1 if t_ == 1 else s3).setdefault(b_, set()).add(a_)
                    tri_adj = {}
                    for a_, b_, c_ in pc["triangles"]:
                        for u_, v_ in ((a_, b_), (b_, c_), (c_, a_)):
                            tri_adj.setdefault(u_, set()).add(v_)
                            tri_adj.setdefault(v_, set()).add(u_)
                    up, depth = {n: None for n in fixed_bone}, {n: 0 for n in fixed_bone}
                    for adj in (s1, tri_adj):            # springs first, triangles for the rest
                        frontier = [n for n in depth if adj.get(n)]
                        while frontier:
                            nxt = []
                            for u_ in frontier:
                                for v_ in sorted(adj.get(u_, ())):
                                    if v_ not in depth:
                                        depth[v_] = depth[u_] + 1
                                        nxt.append(v_)
                            frontier = nxt
                    for v_ in sorted(depth, key=lambda x: depth[x]):
                        if depth[v_] == 0:
                            continue
                        cand = [u_ for u_ in (s1.get(v_) or tri_adj.get(v_) or ()) if depth.get(u_) == depth[v_] - 1]
                        if not cand:
                            cand = [u_ for u_ in tri_adj.get(v_, ()) if depth.get(u_, 1 << 30) < depth[v_]]
                        if not cand:
                            continue
                        mids = [u_ for u_ in cand if any(depth.get(g_) == depth[v_] - 2 and u_ in s1.get(g_, ())
                                                         for g_ in s3.get(v_, ()))]

                        def straight(u_):
                            d_ = heads[v_] - heads[u_]
                            if up.get(u_) is None or d_.length < 1e-6:
                                return d_.length
                            e_ = heads[u_] - heads[up[u_]]
                            return -d_.normalized().dot(e_.normalized()) if e_.length > 1e-6 else d_.length
                        up[v_] = min(mids or cand, key=straight)
                    children = {}
                    for v_, u_ in up.items():
                        if u_ is not None:
                            children.setdefault(u_, []).append(v_)
                    for ni in range(len(P)):
                        bname = "%s_node%03d" % (pc["name"], ni)
                        b = _eb.get(bname) or _eb.new(bname)
                        b.head = heads[ni]
                        along = (heads[ni] - heads[up[ni]]) if up.get(ni) is not None else None
                        kids = children.get(ni, [])
                        if kids:
                            k_ = max(kids, key=lambda c_: (heads[c_] - heads[ni]).normalized().dot(along.normalized())
                                     if along is not None and along.length > 1e-6
                                     and (heads[c_] - heads[ni]).length > 1e-6 else 0.0)
                            tail = heads[k_]
                        elif along is not None and along.length > 1e-4:
                            tail = heads[ni] + along                  # strand end: one more step
                        else:
                            tail = None
                        if tail is None or (tail - heads[ni]).length < 1e-4:
                            tail = heads[ni] + Vector((0.0, 0.0, -0.01))
                        b.tail = tail
                        b["DOA_CLOTH_PIECE"] = pc["name"]
                        b["DOA_CLOTH_NODE"] = ni
                    for ni in range(len(P)):
                        b = _eb["%s_node%03d" % (pc["name"], ni)]
                        pb = None
                        if ni in fixed_bone and fixed_bone[ni] < len(BONES_NAMES):
                            pb = "%s-%s" % (cleanname, BONES_NAMES[fixed_bone[ni]])
                            b["DOA_CLOTH_FIXED"] = True
                        elif up.get(ni) is not None:
                            pb = "%s_node%03d" % (pc["name"], up[ni])
                        pb = pb if (pb and pb in _eb) else parent
                        if pb and pb in _eb:
                            b.parent = _eb[pb]
                bpy.ops.object.mode_set(mode="OBJECT")
                for pc, vmap in _plan:
                    obs_touched = set()
                    for ni, lst in vmap.items():
                        bname = "%s_node%03d" % (pc["name"], ni)
                        by_ob = {}
                        for _ob, vi in lst:
                            by_ob.setdefault(_ob, []).append(vi)
                        for _ob, vids in by_ob.items():
                            for vg in _ob.vertex_groups:
                                vg.remove(vids)
                            vg = _ob.vertex_groups.get(bname) or _ob.vertex_groups.new(name=bname)
                            vg.add(vids, 1.0, "REPLACE")
                            obs_touched.add(_ob)
                    for _ob in obs_touched:
                        if not any(m.type == "ARMATURE" for m in _ob.modifiers):
                            attach_armature(_ob, arm_obj)
                    exact_cloth.add(pc["name"])
                    print("DOA4 import: cloth '%s' -> object %d: %d node bones, %d vertices bound exactly "
                          "(GRID_WRITE), %d nodes pinned" % (pc["name"], pc["obj"], len(vmap),
                                                             sum(len(v) for v in vmap.values()), len(pc["fixed"])))
                _assign_bone_collections(arm_obj)
            physics_grids = [g for g in physics_grids if g["name"] not in exact_cloth]
        object_to_grids = {}   # ob -> [grid_name, ...] bound as real weights
        grid_best_match = {}   # grid_name -> (best_ob_or_None, best_avg_or_None)
        if catfile and physics_grids and objs and create_skeleton and arm_obj is not None:
            MATCH_SAMPLE = 40      # vertices sampled per candidate object
            MATCH_MAX_AVG_DIST = 0.05  # meters. Confirmed matches were
            # 0.0-0.02m; the confirmed non-matches were ~0.07m. This sits
            # between the two, but is a guess at the boundary - files
            # with denser/coarser grids than hak08's may need retuning.
            #
            # PARTIAL_COVERAGE: the average-distance test above only
            # catches objects that match ALONG THEIR WHOLE LENGTH (like
            # the sleeve meshes, which are entirely sleeve). It misses
            # an object where physics only covers PART of it and the
            # rest is unrelated geometry diluting the average - reported
            # directly and confirmed on hak08.tpr's obi grids: the real
            # obi cloth is part of the kimono's "hi-Chest*" object
            # (obj=35), specifically its smallest decl (1205 of that
            # object's vertices) - but that decl is a whole back panel,
            # of which only ~16% of vertices sit within 3cm of an obi
            # node (some at an exact 0.0m match) while the rest range up
            # to 20cm away (unrelated plain fabric). Average distance
            # for the whole decl was too high to clear MATCH_MAX_AVG_DIST
            # even though a real, tight partial match existed inside it.
            # Second acceptance path below catches this: a meaningful
            # FRACTION of an object's vertices sitting very close, even
            # if the object's overall average doesn't.
            MATCH_CLOSE_DIST = 0.03
            MATCH_MIN_CLOSE_FRAC = 0.08  # picked from real data: the
            # confirmed obi-in-kimono-back match showed ~16%; everything
            # else checked on this file topped out at ~10% (small,
            # unrelated detail objects) - this sits between them but is,
            # like the distance threshold above, a boundary guess from
            # one file's data, not a proven-general cutoff.

            grid_local_pts = {
                g["name"]: [Vector(_game_to_blender_axes(*p)) for p in g["positions"]]
                for g in physics_grids
            }

            # Pass 1: match each grid to its best object, without
            # mutating anything yet. Every grid's best candidate is kept
            # (even a bad one) in grid_best_match, not just the ones that
            # clear MATCH_MAX_AVG_DIST - a weak match is still a better
            # reference-mesh anchor than the old head_root guess below,
            # for any grid that doesn't get bound as real weights.
            for grid in physics_grids:
                pts = grid_local_pts[grid["name"]]
                if not pts:
                    continue

                # Node->vertex coverage first. How many of THIS
                # grid's nodes sit on (within 5 mm of) an object's own
                # vertices. Unaffected by how big the rest of the object is,
                # so it finds grids covering only part of a mesh (hak08 obi
                # -> hak08-Chest*, 96%/93% vs 7-10% for the next object).
                _pts_np = np.array([(q.x, q.y, q.z) for q in pts], dtype=np.float64)
                _cov = []
                for ob in objs:
                    _n = len(ob.data.vertices)
                    if _n == 0:
                        continue
                    _flat = np.empty(_n * 3, dtype=np.float32)
                    ob.data.vertices.foreach_get("co", _flat)
                    _vn = _flat.reshape(-1, 3).astype(np.float64)
                    _dmin = np.empty(len(_pts_np))
                    for _s in range(0, len(_pts_np), 128):
                        _blk = _pts_np[_s:_s + 128]
                        _dmin[_s:_s + 128] = np.sqrt(
                            ((_blk[:, None, :] - _vn[None, :, :]) ** 2).sum(axis=2).min(axis=1)
                        )
                    _cov.append((float(np.mean(_dmin < 0.005)),
                                 -float(np.median(_dmin)), ob, float(np.median(_dmin))))
                if _cov:
                    _cov.sort(key=lambda t: (t[0], t[1]), reverse=True)
                    _top = _cov[0]
                    if _top[0] >= 0.5:
                        grid_best_match[grid["name"]] = (_top[2], _top[3])
                        object_to_grids.setdefault(_top[2], []).append(grid["name"])
                        print(
                            "DOA4 import: physics grid '%s' matched to mesh "
                            "object '%s' by node coverage (%.0f%% of %d nodes "
                            "within 5mm of its vertices, median %.4fm) - "
                            "binding as vertex weights" %
                            (grid["name"], _top[2].name, 100 * _top[0],
                             len(_pts_np), _top[3])
                        )
                        continue

                # Score every candidate first, decide the winner after -
                # deciding "is a partial-coverage candidate better than
                # the current best" WHILE STILL SCANNING is order-
                # dependent (whichever tight full-match object happens to
                # be scanned after a strong partial match would get
                # wrongly displaced). Collect (ob, avg, close_frac) for
                # everything, then pick deterministically.
                scored = []
                for ob in objs:
                    me = ob.data
                    n = len(me.vertices)
                    if n == 0:
                        continue
                    step = max(1, n // MATCH_SAMPLE)
                    sample = [me.vertices[i].co for i in range(0, n, step)]
                    per_vert = [min((co - p).length for p in pts) for co in sample]
                    avg = sum(per_vert) / len(per_vert)
                    close_frac = sum(1 for d in per_vert if d < MATCH_CLOSE_DIST) / len(per_vert)
                    scored.append((ob, avg, close_frac))

                best_ob, best_avg, best_close_frac = None, None, 0.0
                if scored:
                    # Prefer the best whole-object average match, if one
                    # clears the tight threshold...
                    tight = [s for s in scored if s[1] <= MATCH_MAX_AVG_DIST]
                    if tight:
                        best_ob, best_avg, best_close_frac = min(tight, key=lambda s: s[1])
                    else:
                        # ...otherwise fall back to the strongest PARTIAL
                        # match (see PARTIAL_COVERAGE above), if any
                        # clears the close-fraction threshold.
                        partial = [s for s in scored if s[2] >= MATCH_MIN_CLOSE_FRAC]
                        if partial:
                            best_ob, best_avg, best_close_frac = max(partial, key=lambda s: s[2])
                        else:
                            # Nothing qualifies - still record the single
                            # closest-average candidate for grid_best_match
                            # (used as a reference-mesh anchor below), but
                            # it will not pass `accepted` further down.
                            best_ob, best_avg, best_close_frac = min(scored, key=lambda s: s[1])
                grid_best_match[grid["name"]] = (best_ob, best_avg)
                accepted = best_ob is not None and (
                    best_avg <= MATCH_MAX_AVG_DIST or best_close_frac >= MATCH_MIN_CLOSE_FRAC
                )
                if accepted:
                    object_to_grids.setdefault(best_ob, []).append(grid["name"])
                    print(
                        "DOA4 import: physics grid '%s' matched to mesh "
                        "object '%s' (avg nearest-node distance %.4fm, "
                        "%.0f%% of sampled vertices within %.2fm) - "
                        "binding as vertex weights" %
                        (grid["name"], best_ob.name, best_avg,
                         100 * best_close_frac, MATCH_CLOSE_DIST)
                    )
                else:
                    print(
                        "DOA4 import: physics grid '%s' - no mesh object "
                        "matched within %.2fm or %.0f%% close-coverage "
                        "(closest %s) - not bound as vertex weights" %
                        (grid["name"], MATCH_MAX_AVG_DIST, 100 * MATCH_MIN_CLOSE_FRAC,
                         ("%.4fm (%s)" % (best_avg, best_ob.name)) if best_ob else "none found")
                    )

            # Pass 2: create one bone per matched grid's nodes (parented
            # to whatever bone the matched object was itself rigidly
            # weighted to, so it inherits that object's base motion), then
            # give vertices NEAR a grid node K-nearest-node inverse-
            # distance weights instead of their original rigid weight.
            #
            # "NEAR" is now an explicit per-vertex distance gate
            # (NODE_BIND_MAX_DIST), not "every vertex in a matched
            # object" - a direct consequence of PARTIAL_COVERAGE above.
            # The whole point of accepting an object on a strong partial
            # match is that only PART of it is physics-driven; forcing
            # every vertex onto its nearest node regardless of distance
            # would visibly drag the unrelated 84% of a partial match
            # like the obi's back-panel decl toward the obi, which is
            # exactly the kind of wrong-looking result this whole vertex-
            # weight effort exists to avoid. Vertices outside the gate
            # keep their original rigid vertex-group weighting untouched.
            #
            # K-nearest rather than the (already-decoded, see
            # parse_cat_physics_grids) triangle data for this first pass:
            # it can't produce a negative or runaway weight from a thin
            # or degenerate triangle, and the confirmed ~1-3cm node
            # spacing on hak08.cat means K=3 already brackets a vertex
            # tightly. A proper nearest-point-on-triangle projection using
            # the real triangle data would be strictly more accurate and
            # is a reasonable upgrade later, but has more edge cases
            # (degenerate triangles, points outside every triangle) that
            # deserve their own testing pass rather than shipping
            # unverified alongside everything else here.
            if object_to_grids:
                node_bone_names = {}  # (grid_name, node_idx) -> bone name
                bpy.context.view_layer.objects.active = arm_obj
                arm_obj.select_set(True)
                bpy.ops.object.mode_set(mode="EDIT")
                for ob, grid_names in object_to_grids.items():
                    anchor_world = ob.location
                    existing_groups = [vg.name for vg in ob.vertex_groups]
                    parent_bone_name = next(
                        (n for n in existing_groups if n in arm_obj.data.bones), None
                    )
                    for gname in grid_names:
                        for ni, p in enumerate(grid_local_pts[gname]):
                            key = (gname, ni)
                            if key in node_bone_names:
                                continue
                            bname = "%s_node%03d" % (gname, ni)
                            if bname not in arm_obj.data.edit_bones:
                                bone = arm_obj.data.edit_bones.new(bname)
                                bone.head = tuple(a + b for a, b in zip(p, anchor_world))
                                bone.tail = bone.head + Vector((0, 0, 0.01))
                                bone["DOA_PHYSICS_NODE"] = True
                                bone["DOA_PHYSICS_GRID"] = gname
                                bone["DOA_PHYSICS_NODE_INDEX"] = ni
                                if parent_bone_name and parent_bone_name in arm_obj.data.edit_bones:
                                    bone.parent = arm_obj.data.edit_bones[parent_bone_name]
                            node_bone_names[key] = bname
                bpy.ops.object.mode_set(mode="OBJECT")
                _assign_bone_collections(arm_obj)

                K = 3
                NODE_BIND_MAX_DIST = 0.05
                for ob, grid_names in object_to_grids.items():
                    candidates = [
                        (p, node_bone_names[(gname, ni)])
                        for gname in grid_names
                        for ni, p in enumerate(grid_local_pts[gname])
                    ]
                    original_group_names = [vg.name for vg in ob.vertex_groups]

                    me = ob.data
                    new_groups = {}
                    n_bound = 0

                    # Which vertices belong to a physics-driven piece
                    _nv = len(me.vertices)
                    _flat = np.empty(_nv * 3, dtype=np.float32)
                    me.vertices.foreach_get("co", _flat)
                    _vco = _flat.reshape(-1, 3).astype(np.float64)
                    _cand = np.array([(p.x, p.y, p.z) for p, _b in candidates], dtype=np.float64)
                    _dmin = np.empty(_nv)
                    for _s in range(0, _nv, 256):
                        _blk = _vco[_s:_s + 256]
                        _dmin[_s:_s + 256] = np.sqrt(
                            ((_blk[:, None, :] - _cand[None, :, :]) ** 2).sum(axis=2).min(axis=1)
                        )
                    _comp = _mesh_components(me)
                    # node ownership
                    _owner = np.full(len(_cand), -1, dtype=np.int64)
                    for _ni in range(len(_cand)):
                        _dd = np.linalg.norm(_vco - _cand[_ni], axis=1)
                        _j = int(_dd.argmin())
                        if _dd[_j] < 0.001:
                            _owner[_ni] = _comp[_j]
                    _own_counts = {}
                    for _c in _owner[_owner >= 0].tolist():
                        _own_counts[_c] = _own_counts.get(_c, 0) + 1
                    _comp_size = np.bincount(_comp, minlength=int(_comp.max()) + 1)
                    _exact_v = {}
                    for _c in _comp[_dmin < 0.001].tolist():
                        _exact_v[_c] = _exact_v.get(_c, 0) + 1
                    _seed_comps = {c for c, n in _exact_v.items()
                                   if n / float(_comp_size[c]) >= 0.02}
                    if _seed_comps:
                        _eligible = np.isin(_comp, list(_seed_comps))
                    else:
                        _eligible = np.ones(_nv, dtype=bool)
                    _comp_cands = {}
                    def _cands_for(cid):
                        if not _seed_comps or _own_counts.get(cid, 0) < 8:
                            return candidates
                        got = _comp_cands.get(cid)
                        if got is None:
                            got = [candidates[i] for i in range(len(candidates))
                                   if _owner[i] == cid or _owner[i] < 0]
                            _comp_cands[cid] = got
                        return got
                    print("DOA4 import: '%s': %d/%d vertices are in a piece "
                          "that sits on physics nodes%s" %
                          (ob.name, int(_eligible.sum()), _nv,
                           "" if _seed_comps else " (no exact node match - "
                           "distance-only rule)"))

                    for vi in range(len(me.vertices)):
                        if not _eligible[vi]:
                            continue
                        co = me.vertices[vi].co
                        nearest = sorted(
                            ((co - p).length_squared, bname)
                            for p, bname in _cands_for(int(_comp[vi]))
                        )[:K]
                        if not nearest or nearest[0][0] > NODE_BIND_MAX_DIST ** 2:
                            continue  # outside the gate - leave original rigid weight alone
                        if nearest[0][0] == 0:
                            weighted = [(nearest[0][1], 1.0)]
                        else:
                            inv = [(1.0 / d2, bname) for d2, bname in nearest]
                            total = sum(w for w, _ in inv)
                            weighted = [(bname, w / total) for w, bname in inv]
                        # This vertex is being rebound to physics nodes -
                        # remove it from whatever rigid group(s) it had so
                        # it isn't simultaneously weighted to a body bone
                        # AND the new node bones.
                        for gname_orig in original_group_names:
                            try:
                                ob.vertex_groups[gname_orig].remove([vi])
                            except RuntimeError:
                                pass
                        for bname, w in weighted:
                            vg = new_groups.get(bname)
                            if vg is None:
                                vg = ob.vertex_groups.new(name=bname)
                                new_groups[bname] = vg
                            vg.add([vi], w, "REPLACE")
                        n_bound += 1

                    ob["DOA_PHYSICS_WEIGHTED"] = True
                    ob["DOA_PHYSICS_GRIDS"] = json.dumps(grid_names)
                    ob["DOA_PHYSICS_BOUND_VERTEX_COUNT"] = n_bound
                    print(
                        "DOA4 import: bound %d/%d vertices of '%s' to %d "
                        "physics-node bones across grid(s) %s (remaining "
                        "vertices, if any, keep their original rigid "
                        "weighting)" %
                        (n_bound, len(me.vertices), ob.name, len(candidates), grid_names)
                    )

        # -------------------------------------------------------------
        # Physics/cloth reference mesh - ONLY for grids that did NOT get
        # bound as real vertex weights above.
        # -------------------------------------------------------------
        # Previously this was created unconditionally for every grid,
        # regardless of whether real weights existed for it - so a grid
        # that DID get a confident, verified real-mesh match (0.0-0.02m,
        # see the section above) still got a second, separate reference
        # mesh sitting right on top of the real one it was matched to.
        # For a 0.0m match that's a second surface fighting the real
        # mesh for the same pixels - exactly the "physics still appears
        # when it shouldn't" symptom. Skipped here for anything already
        # in bound_grid_names.
        #
        # For grids that DID need a reference mesh (no confident object
        # match), the anchor is now the best available real match from
        # grid_best_match above if one exists - even a match too weak to
        # trust for vertex weights (e.g. hak08's obi_l/r at ~7cm) is very
        # likely still a better anchor than the old fallback, which
        # guesses a bone from CAT classification (prefer a root bone CAT
        # calls Head, else just the first root) and was CONFIRMED wrong
        # on hak08.tpr: it has no Head-classified root at all (Head sits
        # three levels under Chest), so the old logic silently fell back
        # to the Hips root, anchoring these near the scene origin instead
        # of the waist/torso. The old head_root logic is kept only as a
        # last-resort fallback for grids with no object match at all.
        #
        # hide_render is now also set explicitly - previously unset
        # (defaulting to visible), so these debug/reference meshes were
        # rendering in final output, not just showing in the viewport.
        bound_grid_names = {g for names in object_to_grids.values() for g in names}
        remaining_grids = [g for g in physics_grids if g["name"] not in bound_grid_names]
        if catfile and remaining_grids:
            root_indices = [i for i, h in enumerate(HieLays) if h[1] == 0xFFFF]
            head_root = next(
                (i for i in root_indices if HieLays[i][5] == 1),
                root_indices[0] if root_indices else None
            )
            children_of_root = (
                [i for i, h in enumerate(HieLays) if h[1] == head_root]
                if head_root is not None else []
            )

            physics_col = _child_collection(model_collection, "Physics (reference only)")
            for grid in remaining_grids:
                raw_positions = grid["positions"]
                best_ob, best_avg = grid_best_match.get(grid["name"], (None, None))

                if best_ob is not None:
                    anchor = best_ob.location
                    anchor_note = "measured match to '%s' (%.4fm, below vertex-weight " \
                                   "confidence threshold)" % (best_ob.name, best_avg)
                else:
                    anchor = Vector((0.0, 0.0, 0.0))
                    anchor_note = "no measured match found - using CAT bone-" \
                                   "classification guess (may be wrong; see changelog)"
                    if head_root is not None:
                        anchor = HieLays[head_root][-1]
                        centroid_x = sum(p[0] for p in raw_positions) / len(raw_positions)
                        for ci in children_of_root:
                            offset_x = HieLays[ci][-1][0] - HieLays[head_root][-1][0]
                            if abs(offset_x) > 1e-4 and (offset_x >= 0) == (centroid_x >= 0):
                                anchor = HieLays[ci][-1]
                                break

                verts = [
                    tuple(a + b for a, b in zip(_game_to_blender_axes(*p), anchor))
                    for p in raw_positions
                ]
                faces = grid.get("triangles") or []
                edges_arg = [] if faces else [(i, i + 1) for i in range(len(verts) - 1)]
                mesh_name = "%s_%s_physicsref" % (cleanname, grid["name"])
                me = bpy.data.meshes.new(mesh_name)
                me.from_pydata(verts, edges_arg, faces)
                me.update()
                ob = bpy.data.objects.new(mesh_name, me)
                physics_col.objects.link(ob)
                ob["DOA_PHYSICS_REFERENCE"] = True
                ob["DOA_CAT_FILE"] = os.path.abspath(catfile)
                ob.hide_render = True
                # Previously only hidden from render, so it still cluttered
                # the 3D viewport by default (reported directly: "physics
                # meshes still appear" - these two, for the grids with no
                # confident vertex-weight match, are the correct ones to
                # exist at all, but they were never meant to be visible by
                # default, just available). hide_set() is the same toggle
                # as clicking the eye icon in the outliner - still there,
                # still selectable/enable-able, just not shown up front.
                try:
                    ob.hide_set(True)
                except RuntimeError:
                    # hide_set() needs the object linked into the active
                    # view layer, which it always is here - but fall back
                    # to the property form rather than fail the import if
                    # some caller ever hits this from a different context.
                    ob.hide_viewport = True
                if arm_obj is not None:
                    ob.parent = arm_obj
                print(
                    "DOA4 import: physics grid '%s' -> reference mesh "
                    "'%s' (%s), hidden from view and render" %
                    (grid["name"], mesh_name, anchor_note)
                )

        # -------------------------------------------------------------
        # MPV/MPP morph targets -> real Blender shape keys
        # -------------------------------------------------------------
        # MPV/MPP (see parse_cat_mpv_mpp()) is a distinct system from the
        # MULTI_CLOTH physics grids above - a shared MPV index pointing at
        # per-target-object MPP entries, each holding blocks of either
        # vertex-index data or real bounded XYZ float payload. This is
        # the morph/blend-shape data - confirmed structurally (clean tag-
        # driven parsing, real non-NaN bounded float blocks) and, for at
        # least one MPP entry's float blocks, confirmed to sit in the
        # hand's own coordinate frame at hand-plausible (not cloth- or
        # body-plausible) displacement from the rest pose, with genuine
        # left/right mirroring in the data itself.
        #
        # v3.17.5 REWRITE: the per-vertex correspondence is now confirmed
        # exact, not approximate - the earlier "no confident object match"
        # and "ICP + nearest-point collapses the mesh" problems were both
        # caused by matching against the WRONG object. A hand-shaped
        # float block was being matched against hak08.tpr's "hi-LeftHand"
        # object (a glove/covering layer, 896 verts) because that was the
        # only "Hand"-named candidate tried. Re-scanning ALL 70 decls the
        # same way the obi grid's partial-coverage match was found (see
        # PARTIAL_COVERAGE on the physics-grid matching above) turned up
        # the REAL match: "hi-Chest" (obj=6, almost certainly the base
        # body/skin mesh, which includes the arms and hands as one
        # continuous surface under the glove) - decl0 (963 verts) and
        # decl1 (5772 verts) together, with NO rotation needed at all
        # (median nearest-real distance 0.0000m, p90 0.0000m, max
        # 0.019m). The ICP rotation "fix" from the last round was solving
        # a problem that only existed because of the wrong-object match;
        # it is removed here along with the object-average matching that
        # produced it.
        #
        # The remaining, more fundamental fix: assignment DIRECTION.
        # Matching each REAL VERTEX to its nearest target point (vertex-
        # driven) is a many-to-one operation whenever the target cloud is
        # sparser than the real mesh in some region, and reliably
        # collapses the mesh (confirmed: 97% of vertices sharing a
        # position, worst case 72-way, even after correct alignment).
        # Matching each TARGET POINT to its nearest real vertex (target-
        # driven) instead, and moving ONLY the claimed vertices while
        # leaving everything else at its Basis/rest position, is the fix:
        # confirmed on this exact data, 1258 of 1316 targets claim
        # distinct real vertices, with only 27 minor collisions (worst
        # case 7-way, not 72) - because a sparse morph target genuinely
        # only touches a small, specific subset of a larger object's
        # vertices (here: ~67 of the object's combined 6735, concentrated
        # 65-of-67 in the smaller decl0 - consistent with decl0 being
        # specifically the hand/wrist portion of the body mesh), and
        # every vertex NOT in that subset should stay untouched rather
        # than being forced onto some nearest target regardless of
        # distance.
        #
        # A grid can also genuinely span MORE THAN ONE object/decl (the
        # hand data claims vertices in both of obj=6's decls), so this
        # scans every candidate object for meaningful coverage rather
        # than picking a single "best" one.
        if catfile and objs:
            mpv_mpp = parse_cat_mpv_mpp(catfile)
            TARGET_CLAIM_DIST = 0.02  # meters. Confirmed data: "unchanged"
            # points match at ~0.0m, genuinely "moved" points still landed
            # within 0.003-0.019m of their true vertex - 0.02m comfortably
            # covers both while easily excluding an unrelated vertex a
            # real morph target was never going to reach.
            MIN_COVERAGE_FRAC = 0.30  # fraction of a BLOCK's own points
            # that must claim a match within TARGET_CLAIM_DIST in a given
            # object for that object to be treated as a contributor.
            # Raised from 0.10 after checking MPP#1/#2's blocks (the
            # 23-per-entry glove-target pair, not yet fully understood -
            # see the v3.17.6 changelog) specifically: unlike MPP#3's
            # hand target (a clean, unambiguous 95-98% match), these show
            # a dominant-but-not-overwhelming match to the right/left
            # glove object (38-50%) alongside several small ~30-80-vertex
            # accessory objects (consistently the same ones every block -
            # plausibly rings/nail details) at 25-38%, close enough to the
            # dominant match that 0.10 pulled in most of them as
            # contributors too. 0.30 keeps the clearly-dominant object in
            # every case checked so far while excluding the weakest,
            # least-certain accessory matches - a real compromise, not a
            # confirmed-correct cutoff: some of those accessories may
            # genuinely be meant to move with the target and get wrongly
            # excluded now, and this needs visual confirmation in Blender
            # either way.

            real_verts_cache = {}  # ob -> Nx3 numpy array, built once
            bbox_cache = {}        # ob -> (min_xyz, max_xyz), built once
            sample_cache = {}      # ob -> small Nx3 sample, for cheap screening
            SCREEN_SAMPLE = 60
            for ob in objs:
                me = ob.data
                if len(me.vertices):
                    _flat = np.empty(len(me.vertices) * 3, dtype=np.float32)
                    me.vertices.foreach_get("co", _flat)
                    arr = _flat.reshape(-1, 3).astype(np.float64)
                    real_verts_cache[ob] = arr
                    bbox_cache[ob] = (arr.min(axis=0), arr.max(axis=0))
                    step = max(1, len(arr) // SCREEN_SAMPLE)
                    sample_cache[ob] = arr[::step]

            n_shapekeys_made = 0

            # Structural MPP pass (exact). Entries that decode and
            # validate here are skipped by the legacy geometric pass below.
            structural_handled = set()
            _bust_jobs = []
            obj_decl_map = {}
            for _ob in objs:
                if "DOA_OBJECT_INDEX" in _ob.keys():
                    obj_decl_map[(int(_ob["DOA_OBJECT_INDEX"]), int(_ob["DOA_DECL_INDEX"]))] = _ob
            for entry in mpv_mpp:
                dec = mpp_decode_entry(entry)
                if dec is None:
                    continue
                tag = entry["tag_offset"]
                per_decl = {}  # decl -> (ob, [vertex idx], [group idx])
                bad = False
                for k, grp in enumerate(dec["groups"]):
                    for decl, off in grp:
                        _ob = obj_decl_map.get((dec["obj"], decl))
                        if _ob is None:
                            continue  # tier/decl not imported
                        vs = int(_ob["DOA_VSIZE"])
                        if vs <= 0 or off % vs or off // vs >= len(_ob.data.vertices):
                            bad = True
                            break
                        ent = per_decl.setdefault(decl, (_ob, [], []))
                        ent[1].append(off // vs)
                        ent[2].append(k)
                    if bad:
                        break
                if bad or not per_decl:
                    print("DOA4 import: MPP@0x%X structural decode failed index "
                          "validation - falling back to geometric matching" % tag)
                    continue
                conv = [np.stack([t[:, 0], -t[:, 2], t[:, 1]], axis=1) for t in dec["targets"]]
                n_chk, n_ok = 0, 0
                bases = {}
                for decl, (_ob, vidx, kidx) in per_decl.items():
                    n = len(_ob.data.vertices)
                    flat = np.empty(n * 3, dtype=np.float32)
                    _ob.data.vertices.foreach_get("co", flat)
                    base = flat.reshape(-1, 3).astype(np.float64)
                    bases[decl] = base
                    err = np.linalg.norm(base[vidx] - conv[0][kidx], axis=1)
                    n_chk += len(err)
                    n_ok += int((err < 1e-3).sum())
                if n_chk == 0 or n_ok / n_chk < 0.98:
                    print("DOA4 import: MPP@0x%X block1 is not the rest pose "
                          "(%d/%d vertices match) - falling back to geometric "
                          "matching" % (tag, n_ok, n_chk))
                    continue
                n_made = 0
                _is_bust = (
                    not IMPORT_BUST_MORPH_AS_SHAPE_KEY
                    and len(dec["targets"]) in (2, 3)
                    and all(
                        _o.name.split("_")[0].rstrip("*").endswith("-Chest")
                        for _o, _v, _k in per_decl.values()
                    )
                )
                if _is_bust:
                    for decl, (_ob, vidx, kidx) in per_decl.items():
                        # Bust bones (_make_bust_bones, after this loop)
                        _bust_jobs.append((tag, _ob, np.asarray(vidx),
                                           [conv[t_][np.asarray(kidx)] - bases[decl][np.asarray(vidx)]
                                            for t_ in range(1, len(conv))],
                                           bases[decl][np.asarray(vidx)], _ob.matrix_world.copy()))
                    for decl, (_ob, vidx, kidx) in per_decl.items():
                        _d = conv[1][np.asarray(kidx)] - bases[decl][np.asarray(vidx)]
                        _ob.data["DOA_BUST_MORPH_0x%X" % tag] = json.dumps({
                            "vertex": [int(i) for i in vidx],
                            "delta": [[round(float(c), 6) for c in row] for row in _d],
                        })
                    structural_handled.add(tag)
                    print("DOA4 import: MPP@0x%X is a chest/bust morph (jiggle-"
                          "physics driven) - stored as DOA_BUST_MORPH data, "
                          "no shape key" % tag)
                    continue
                for decl, (_ob, vidx, kidx) in per_decl.items():
                    me = _ob.data
                    vidx_a = np.asarray(vidx, dtype=np.int64)
                    kidx_a = np.asarray(kidx, dtype=np.int64)
                    if me.shape_keys is None:
                        _ob.shape_key_add(name="Basis", from_mix=False)
                    for bi in range(2, len(dec["targets"]) + 1):
                        key_name = "MPP_0x%X_b%d" % (tag, bi)
                        if key_name in me.shape_keys.key_blocks:
                            continue
                        sk = _ob.shape_key_add(name=key_name, from_mix=False)
                        sk.value = 0.0
                        arr = bases[decl].copy()
                        arr[vidx_a] = conv[bi - 1][kidx_a]
                        sk.data.foreach_set("co", arr.astype(np.float32).ravel())
                        n_made += 1
                    me["DOA_MPP_STRUCT_" + ("0x%X" % tag)] = json.dumps({
                        "obj": dec["obj"], "decl": decl,
                        "groups": len(dec["groups"]),
                        "vertices_bound": len(vidx),
                        "rest_match_frac": n_ok / n_chk,
                    })
                n_shapekeys_made += n_made
                structural_handled.add(tag)
                print("DOA4 import: MPP@0x%X -> obj %d, %d groups, %d shape "
                      "key(s) created across %d decl(s); rest-pose match "
                      "%d/%d" % (tag, dec["obj"], len(dec["groups"]), n_made,
                                 len(per_decl), n_ok, n_chk))

            if arm_obj is not None and catfile and os.path.isfile(catfile):
                for k_, w_ in _cat_prop_places(Path(catfile).read_bytes(), arm_obj).items():
                    for o_ in model_collection.all_objects:
                        if o_.type == 'MESH' and o_.get("DOA_OBJECT_INDEX") == k_ and o_.parent is None \
                                and o_.matrix_world.translation.length < 1e-5:
                            o_.location = w_
            if _bust_jobs and arm_obj is not None:
                try:
                    _make_bust_bones(arm_obj, _bust_jobs)
                except Exception as exc:
                    print("DOA4 import: bust bones not made (%s)" % exc)
            elif arm_obj is not None and model_collection.get("DOA_BUST_TEMPLATE"):
                # A DOAX2 model - DOA4 bust jiggle from the template
                try:
                    _doax2_bust_from_template(arm_obj, model_collection, cleanname, catfile)
                except Exception as exc:
                    print("DOA4 import: bust jiggle from the template not set up (%s)" % exc)
            for entry in mpv_mpp:
                if entry["tag_offset"] in structural_handled:
                    continue
                # A chest / bust morph never becomes shape keys here
                # either (an exported kas06 came back with three on its chest)
                if not IMPORT_BUST_MORPH_AS_SHAPE_KEY and int(entry["header"]["E"]) in (2, 3) and any(
                        int(_o.get("DOA_OBJECT_INDEX", -1)) == int(entry["header"]["C"])
                        and _o.name.split("_")[0].rstrip("*").endswith("-Chest") for _o in objs):
                    print("DOA4 import: MPP@0x%X is a chest/bust morph - no shape key" % entry["tag_offset"])
                    continue
                for bi, block in enumerate(entry["blocks"]):
                    if block["kind"] != "float" or not block["triples"]:
                        continue
                    target_np = np.array([
                        tuple(_game_to_blender_axes(*t)) for t in block["triples"]
                    ])
                    key_name = "MPP_0x%X_b%d" % (entry["tag_offset"], bi)
                    target_sample_step = max(1, len(target_np) // SCREEN_SAMPLE)
                    target_sample = target_np[::target_sample_step]

                    contributors = []  # ob list whose coverage clears the bar
                    all_scored = []    # every candidate checked, for diagnostics
                    target_min = target_np.min(axis=0)
                    target_max = target_np.max(axis=0)
                    for ob, real_np in real_verts_cache.items():
                        # Cheap bounding-box gate first - free, and does
                        # rule out a few pairs, but on real data most
                        # candidate objects' boxes DO overlap a target's
                        # (a draping garment's box spans nearly the whole
                        # body), so this alone barely helped (84s -> 82s
                        # measured on this file's full 50-block workload).
                        bmin, bmax = bbox_cache[ob]
                        pad = TARGET_CLAIM_DIST
                        if (np.any(bmax + pad < target_min) or
                                np.any(bmin - pad > target_max)):
                            continue

                        # The real fix: screen with a cheap ~60-point
                        # sample of BOTH clouds before ever building the
                        # full distance matrix. Measured on this file's
                        # complete 50-block x ~30-object workload: 84s ->
                        # 9.3s, because the large majority of pairs show
                        # zero sampled overlap and never need the exact
                        # computation at all. A real block-appropriate
                        # match always shows up in a 60-point sample too
                        # (confirmed: every match found earlier this
                        # session still gets through this screen) - this
                        # only skips the full computation for pairs that
                        # would have scored ~0 anyway.
                        d2_cheap = (
                            (target_sample[:, None, :] - sample_cache[ob][None, :, :]) ** 2
                        ).sum(axis=2)
                        dmin_cheap = np.sqrt(d2_cheap.min(axis=1))
                        if (dmin_cheap < TARGET_CLAIM_DIST).mean() < 0.05:
                            continue

                        d2 = ((target_np[:, None, :] - real_np[None, :, :]) ** 2).sum(axis=2)
                        dmin = np.sqrt(d2.min(axis=1))
                        coverage = float((dmin < TARGET_CLAIM_DIST).mean())
                        all_scored.append((ob, coverage))
                        if coverage >= MIN_COVERAGE_FRAC:
                            contributors.append((ob, coverage))

                    # Always show the top few candidates, accepted or not -
                    # added after finding MPP#1/#2's glove blocks have a
                    # much less clear-cut match than MPP#3's hand target
                    # (dominant but not overwhelming, several near-
                    # threshold competitors). This is the only way to
                    # actually check the accept/reject line against what
                    # Blender ends up showing, rather than trusting the
                    # cutoff blind.
                    all_scored.sort(key=lambda s: -s[1])
                    top_str = ", ".join(
                        "%s%.0f%%" % (ob.name, cov * 100) for ob, cov in all_scored[:5] if cov > 0.01
                    )
                    print(
                        "DOA4 import: MPP@0x%X block%d - candidates: %s" %
                        (entry["tag_offset"], bi, top_str or "(none above 1%)")
                    )

                    if not contributors:
                        print(
                            "DOA4 import: MPP@0x%X block%d - no object found "
                            "with >=%.0f%% of its points matching within "
                            "%.2fm - not creating a shape key for it" %
                            (entry["tag_offset"], bi, 100 * MIN_COVERAGE_FRAC,
                             TARGET_CLAIM_DIST)
                        )
                        continue

                    # Cross-object arbitration, added after checking this
                    # exact integration end-to-end (not just each step in
                    # isolation) turned up a real bug: testing each
                    # contributing object INDEPENDENTLY - which is fine
                    # for the inclusion decision above - is wrong for the
                    # claim itself when a grid spans more than one object.
                    # Two decls of the same continuous body surface (this
                    # file's case) can each independently look like a
                    # "close enough" (<2cm) match for the SAME target
                    # point, since they're geometrically adjacent - so
                    # testing them separately let both decl0 and decl1
                    # claim ~1300/1251 of the same 1316 points each,
                    # instead of the correct ~608/641 split confirmed by
                    # checking them as ONE combined pool. Fix: build one
                    # combined (object, local_index, position) pool across
                    # every contributor and let each target point pick its
                    # single globally-nearest vertex, THEN split the
                    # winning claims back out per object.
                    pool_positions = []
                    pool_owner = []     # parallel array: which ob
                    pool_local_idx = []  # parallel array: local vertex index within that ob
                    for ob, coverage in contributors:
                        real_np = real_verts_cache[ob]
                        pool_positions.append(real_np)
                        pool_owner.extend([ob] * len(real_np))
                        pool_local_idx.extend(range(len(real_np)))
                    pool_np = np.vstack(pool_positions)

                    d2 = ((target_np[:, None, :] - pool_np[None, :, :]) ** 2).sum(axis=2)
                    dmin = np.sqrt(d2.min(axis=1))
                    nearest_pool_idx = d2.argmin(axis=1)
                    claim_mask = dmin < TARGET_CLAIM_DIST

                    by_ob = {}  # ob -> list of (target_idx, local_vertex_idx)
                    for ti in np.where(claim_mask)[0]:
                        pi = int(nearest_pool_idx[ti])
                        ob = pool_owner[pi]
                        by_ob.setdefault(ob, []).append((int(ti), pool_local_idx[pi]))

                    for ob, pairs in by_ob.items():
                        me = ob.data
                        if me.shape_keys and key_name in me.shape_keys.key_blocks:
                            continue

                        local_targets = [p[1] for p in pairs]
                        dup = len(local_targets) - len(set(local_targets))

                        # Target-driven claiming (see changelog) doesn't
                        # collapse the way vertex-driven assignment did,
                        # but a high duplicate-claim rate would still mean
                        # many target points are being forced onto the
                        # same handful of vertices - the same underlying
                        # symptom, just harder to hit this way. Same
                        # defensive instinct as the vertex-driven collapse
                        # gate this replaces: check before writing, skip
                        # rather than ship something degenerate.
                        dup_frac = dup / len(pairs) if pairs else 1.0
                        if dup_frac > 0.5:
                            print(
                                "DOA4 import: MPP@0x%X block%d -> SKIPPED "
                                "shape key for '%s': %d of %d claims "
                                "(%.0f%%) landed on a vertex another claim "
                                "already used - too degenerate to ship" %
                                (entry["tag_offset"], bi, ob.name, dup,
                                 len(pairs), 100 * dup_frac)
                            )
                            continue

                        if me.shape_keys is None:
                            ob.shape_key_add(name="Basis", from_mix=False)
                        sk = ob.shape_key_add(name=key_name, from_mix=False)
                        sk.value = 0.0

                        # Bulk path: read the whole key (starts at Basis),
                        # edit in numpy, write once at the end.
                        _co_flat = np.empty(len(me.vertices) * 3, dtype=np.float32)
                        sk.data.foreach_get("co", _co_flat)
                        co_arr = _co_flat.reshape(-1, 3).astype(np.float64)

                        claimed_local = set()
                        displacement_by_local = {}
                        for ti, vi in pairs:
                            co_arr[vi] = target_np[ti]
                            claimed_local.add(vi)
                            displacement_by_local[vi] = target_np[ti] - real_verts_cache[ob][vi]

                        # Smooth falloff for the UNCLAIMED remainder of
                        # this object. Found directly by checking coverage
                        # end-to-end, not assumed: even the best-matching
                        # block only claims 38-66% of the glove's
                        # vertices - the rest is genuinely a different
                        # region (wrist/cuff) that shouldn't move, but
                        # leaving it at a hard, un-blended rest position
                        # right up against vertices that just jumped to a
                        # new pose creates exactly the sharp seam a real
                        # morph target would never have (an authored
                        # target tapers smoothly to nothing at its edge,
                        # it doesn't stop dead). Every unclaimed vertex
                        # gets a distance-weighted blend of nearby claimed
                        # vertices' displacements instead of a flat zero -
                        # vertices well outside the falloff radius end up
                        # with ~0 weight anyway, so this only changes
                        # vertices actually near the moved region.
                        FALLOFF_RADIUS = 0.05  # meters. Not derived from
                        # this data specifically - a reasonable guess at
                        # "near the boundary" for a hand-scale object;
                        # worth tuning after a visual check.
                        real_np_ob = real_verts_cache[ob]
                        claimed_idx_arr = np.array(sorted(claimed_local))
                        unclaimed_idx_arr = np.array([
                            i for i in range(len(real_np_ob)) if i not in claimed_local
                        ])
                        if len(claimed_idx_arr) and len(unclaimed_idx_arr):
                            disp_arr = np.array([displacement_by_local[i] for i in claimed_idx_arr])
                            claimed_pos = real_np_ob[claimed_idx_arr]
                            unclaimed_pos = real_np_ob[unclaimed_idx_arr]
                            dist = np.linalg.norm(
                                unclaimed_pos[:, None, :] - claimed_pos[None, :, :], axis=2
                            )
                            within = dist < FALLOFF_RADIUS
                            weight = np.clip(1.0 - dist / FALLOFF_RADIUS, 0.0, 1.0) ** 2
                            weight *= within
                            wsum = weight.sum(axis=1)
                            has_influence = wsum > 1e-9
                            if has_influence.any():
                                blended = np.zeros((len(unclaimed_idx_arr), 3))
                                blended[has_influence] = (
                                    weight[has_influence] @ disp_arr
                                ) / wsum[has_influence, None]
                                _sel = unclaimed_idx_arr[has_influence]
                                co_arr[_sel] = (
                                    real_np_ob[_sel] + blended[has_influence]
                                )

                        sk.data.foreach_set(
                            "co", co_arr.astype(np.float32).ravel()
                        )

                        coverage = dict(contributors)[ob]
                        me["DOA_MPP_INFO_" + key_name] = json.dumps({
                            "tag_offset": entry["tag_offset"],
                            "block_index": bi,
                            "coverage_frac": coverage,
                            "n_claimed": len(pairs),
                            "n_target_points": len(target_np),
                            "n_duplicate_claims": int(dup),
                        })
                        n_shapekeys_made += 1
                        print(
                            "DOA4 import: MPP@0x%X block%d -> shape key "
                            "'%s' on '%s': %d/%d target points claimed "
                            "(%.0f%% coverage%s)" %
                            (entry["tag_offset"], bi, key_name, ob.name,
                             len(pairs), len(target_np), 100 * coverage,
                             ", %d shared a vertex with another" % dup if dup else "")
                        )
            if n_shapekeys_made:
                print("DOA4 import: %d MPV/MPP shape key(s) created total" % n_shapekeys_made)

        # -------------------------------------------------------------
        # Swing/pendulum chains (CAT physics table, kind 1).
        # Each chain names its target object and lists, per joint, the
        # exact vertices it moves with their offsets in the joint frame.
        # The joint rest frames are not stored, so each is recovered by a
        # rigid fit of those offsets onto the imported vertices; a chain
        # is only used if every joint with >= 3 vertices fits to
        # <= SWING_FIT_TOL (measured: <= 1e-6 m on every real chain).
        # -------------------------------------------------------------
        if catfile and create_skeleton and arm_obj is not None:
            SWING_FIT_TOL = 5e-3   # KasCA's chain roots fit to 2.5 mm, the rest to 1e-6
            bpy.context.view_layer.update()
            mesh_by_slot = _phys_mesh_slots(model_collection)
            _A3 = np.array(((1.0, 0, 0), (0, 0, -1.0), (0, 1.0, 0)))  # game -> Blender axes
            world_cache = {}
            planned = []  # (kind, chain index, ch, parent bone, joints[(pos, R)], [[(ob, vi)] per joint])
            # Type 15 chains (bas01, tin01, zac00) use the same blocks;
            # a chain may write several decls (Blender objects) of its object
            for kind in (1, 15):
                for ci, ch in enumerate(parse_cat_pendulums(catfile, kind_wanted=kind)):
                    tag = "%s chain %d (CAT @0x%X, obj %d)" % ("swing" if kind == 1 else "type 15", ci,
                                                              ch["record"], ch["target_obj"])
                    pts, per_joint_vis, ok = [], [], True
                    k = 0
                    for blk in ch["blocks"]:
                        V, vis = [], []
                        for _off in blk:
                            hit = _phys_group_verts(mesh_by_slot, ch["target_obj"], ch["words"][k], world_cache)
                            k += 1
                            if hit is None:
                                ok = False
                                break
                            V.append(hit[1])
                            vis += hit[0]
                        if not ok:
                            break
                        # bra02 has joints with no vertices: an empty block
                        pts.append((np.array(blk, dtype=np.float64).reshape(-1, 3) @ _A3.T,
                                    np.array(V, dtype=np.float64).reshape(-1, 3)))
                        per_joint_vis.append(vis)
                    if not ok:
                        print("DOA4 import: %s skipped - target vertices not found in the imported object" % tag)
                        continue
                    fits, worst = [], 0.0
                    for O, V in pts:
                        if len(O) >= 3:
                            R, t, res = _rigid_fit(O, V)
                            worst = max(worst, res)
                            fits.append((R, t))
                        else:
                            fits.append(None)
                    if worst > SWING_FIT_TOL:
                        # Still rigged. kasCA's chain roots miss by ~2 mm,
                        # lei02's OBJ17/OBJ20 are thin stand-ins the game overwrites
                        # (0.15 m): each joint at its vertices' centre, unrotated
                        # (the exporter takes the frames from the original file)
                        print("DOA4 import: %s - joint frames do not fit (max residual %.6f m); joints placed "
                              "at their vertices' centres" % (tag, worst))
                        fits = [None] * len(pts)
                        pts = [(np.zeros((0, 3)) if not len(V) else np.zeros_like(V), V) for O, V in pts]
                    joints = []
                    for j, (O, V) in enumerate(pts):
                        if fits[j] is not None:
                            joints.append((fits[j][1], fits[j][0]))
                            continue
                        # < 3 vertices: the nearest fitted joint's rotation (korAA's
                        # chain 6 has no joint with 3: identity), position from them
                        good = [i for i, f in enumerate(fits) if f]
                        R = fits[min(good, key=lambda i: abs(i - j))][0] if good else np.eye(3)
                        joints.append(((V - O @ R.T).mean(axis=0) if len(V) else None, R))
                    known = [j for j, (t, _R) in enumerate(joints) if t is not None]
                    if not known:
                        print("DOA4 import: %s skipped - no vertices" % tag)
                        continue
                    for j, (t, R) in enumerate(joints):      # joints without vertices: along the chain
                        if t is None:
                            a = max([i for i in known if i < j], default=None)
                            b = min([i for i in known if i > j], default=None)
                            if a is not None and b is not None:
                                t = joints[a][0] + (joints[b][0] - joints[a][0]) * (j - a) / (b - a)
                            else:
                                # Chain ends without vertices go on along the
                                # chain (as the exporter's frames do), not onto the
                                # last joint (hyt02's sash ends stood 7 cm off it)
                                e_ = a if a is not None else b
                                o_ = [i for i in known if (i < e_ if a is not None else i > e_)]
                                f_ = (max(o_) if a is not None else min(o_)) if o_ else None
                                step_ = (joints[e_][0] - joints[f_][0]) / (e_ - f_) if f_ is not None else 0.0
                                t = joints[e_][0] + step_ * (j - e_)
                            joints[j] = (t, R)
                    parent_bone = next(
                        (hieidx_to_bonename.get(_hi) for _hi, _h in enumerate(HieLays) if _h[0] == ch["target_obj"]),
                        None)
                    if parent_bone is None and ch["bone_type"] < len(BONES_NAMES):
                        parent_bone = "%s-%s" % (cleanname, BONES_NAMES[ch["bone_type"]])
                    planned.append((kind, ci, ch, parent_bone, joints, per_joint_vis, worst))

            if planned:
                bpy.context.view_layer.objects.active = arm_obj
                arm_obj.select_set(True)
                bpy.ops.object.mode_set(mode="EDIT")
                eb = arm_obj.data.edit_bones
                Minv = np.array(arm_obj.matrix_world.inverted())
                to_arm = lambda p: Vector(Minv[:3, :3] @ p + Minv[:3, 3])
                chain_bone_names = []
                for kind, ci, ch, parent_bone, joints, _vis, _w in planned:
                    names, prev = [], None
                    seg = max(float(ch["params"][0]), 0.005)
                    for j, (t, R) in enumerate(joints):
                        bname = ("%s_swing%02d_%02d" if kind == 1 else "%s_swingB%02d_%02d") % (cleanname, ci, j)
                        b = eb.get(bname) or eb.new(bname)
                        b.head = to_arm(t)
                        if j + 1 < len(joints):
                            b.tail = to_arm(joints[j + 1][0])
                        elif j > 0:
                            b.tail = b.head + (b.head - to_arm(joints[j - 1][0])).normalized() * seg
                        if (b.tail - b.head).length < 1e-4:
                            b.tail = b.head + Vector((0, 0, -seg))
                        if kind == 1:
                            b["DOA_SWING_CHAIN"] = ci
                            b["DOA_SWING_JOINT"] = j
                            b["DOA_SWING_CAT_RECORD"] = int(ch["record"])
                        else:
                            # not DOA_SWING_*: the exporter only rewrites type 1 lists
                            b["DOA_SWING15_JOINT"] = j
                            b["DOA_SWING15_RECORD"] = int(ch["record"])
                        if prev is not None:
                            b.parent = prev
                        elif parent_bone and parent_bone in eb:
                            b.parent = eb[parent_bone]
                        prev = b
                        names.append(bname)
                    chain_bone_names.append(names)
                bpy.ops.object.mode_set(mode="OBJECT")
                _assign_bone_collections(arm_obj)

                for (kind, ci, ch, parent_bone, joints, per_joint_vis, worst), names in zip(planned, chain_bone_names):
                    assign = {}
                    for bname, vis in zip(names, per_joint_vis):
                        for ob, vi in vis:
                            assign.setdefault(ob, {}).setdefault(bname, []).append(vi)
                    _phys_weight_rigid(arm_obj, assign)
                    moved = 0
                    for ob in assign:
                        if kind == 1:
                            ob["DOA_SWING_CHAINS"] = json.dumps(
                                sorted(set(json.loads(ob.get("DOA_SWING_CHAINS", "[]"))) | {ci}))
                        moved += sum(len(set(v)) for v in assign[ob].values())
                    print("DOA4 import: %s chain %d (CAT @0x%X, %s parent bone, %d joints) -> %s: %d "
                          "vertices weighted to its joints (max fit residual %.1e m)" %
                          ("swing" if kind == 1 else "type 15", ci, ch["record"], BONES_NAMES[ch["bone_type"]]
                           if ch["bone_type"] < len(BONES_NAMES) else "?",
                           len(joints), ", ".join("'%s'" % o.name for o in assign), moved, worst))

        # Swing chains that move whole objects (output = object
        # numbers): a bone per segment from the record's root, rest
        # direction and segment length; each listed object rides its segment.
        if catfile and create_skeleton and arm_obj is not None:
            _ochains = parse_cat_object_chains(catfile)
            _by_obj = {}
            for _ob in _iter_model_objects(model_collection):
                if _ob.type == "MESH" and "DOA_OBJECT_INDEX" in _ob:
                    _by_obj.setdefault(int(_ob["DOA_OBJECT_INDEX"]), []).append(_ob)
            if _ochains:
                bpy.context.view_layer.update()
                _Minv_oc = arm_obj.matrix_world.inverted()

                def _seg_points(seg):
                    pts = []
                    for o in seg:
                        for _ob in _by_obj.get(o, []):
                            M = _Minv_oc @ _ob.matrix_world
                            pts += [tuple(M @ v.co) for v in _ob.data.vertices]
                    return np.array(pts, dtype=np.float64).reshape(-1, 3)
                _seg_pts = [[_seg_points(seg) for seg in ch["segments"]] for ch in _ochains]
                bpy.context.view_layer.objects.active = arm_obj
                arm_obj.select_set(True)
                bpy.ops.object.mode_set(mode="EDIT")
                _eb = arm_obj.data.edit_bones
                _made = []
                for ci, ch in enumerate(_ochains):
                    first = next((o for seg in ch["segments"] for o in seg if o in _by_obj), None)
                    base = "%s-%s" % (cleanname, BONES_NAMES[ch["bone"]]) if ch["bone"] < len(BONES_NAMES) else None
                    if not base or base not in _eb:
                        base = next((hieidx_to_bonename.get(_hi) for _hi, _h in enumerate(HieLays)
                                     if first is not None and _h[0] == first), None)
                    if base is None or base not in _eb:
                        print("DOA4 import: object chain %d (CAT @0x%X) - no bone to hang it on" % (ci, ch["record"]))
                        continue
                    L = max(float(ch["length"]), 0.005)
                    if ch["mode"] == 0:
                        rx, ry, rz = (math.radians(a) for a in ch["dir"])
                        from mathutils import Euler
                        step = Euler((rx, ry, rz), 'XYZ').to_matrix() @ Vector((0.0, -L, 0.0))
                    else:
                        dv = Vector(ch["dir"])
                        step = dv.normalized() * L if dv.length > 1e-6 else Vector((0.0, -L, 0.0))
                    step = Vector(_game_to_blender_axes(*step))
                    # The record's root / direction are in the game
                    # bone's own frame, which the armature's bones don't
                    # carry (bra01's tassel bones stood 0.45 m out round
                    # the hips): each segment's bone runs along its own
                    # pieces instead - from the end nearer where it hangs
                    # (the bone, else the segment before) along their long
                    # axis; the record only for segments without a mesh.
                    head = _eb[base].head + Vector(_game_to_blender_axes(*ch["root"]))
                    hang = _eb[base].head.copy()
                    prev, names = _eb[base], []
                    for j in range(ch["count"]):
                        bname = "%s_objchain%02d_%02d" % (cleanname, ci, j)
                        b = _eb.get(bname) or _eb.new(bname)
                        P = _seg_pts[ci][j] if j < len(_seg_pts[ci]) else np.zeros((0, 3))
                        if len(P) >= 2:
                            c = P.mean(axis=0)
                            _u, _s, vt = np.linalg.svd(P - c, full_matrices=False)
                            ax = vt[0]
                            t = (P - c) @ ax
                            e0, e1 = c + ax * t.min(), c + ax * t.max()
                            if np.linalg.norm(e1 - np.array(hang)) < np.linalg.norm(e0 - np.array(hang)):
                                e0, e1 = e1, e0
                            head, step = Vector(e0), Vector(e1 - e0)
                            if step.length < 1e-4:
                                step = Vector((0.0, 0.0, -L))
                        b.head, b.tail = head, head + step
                        hang = b.tail.copy()
                        b.parent = prev
                        b["DOA_OBJ_CHAIN_RECORD"] = int(ch["record"])
                        b["DOA_OBJ_CHAIN_SEGMENT"] = j
                        prev, head = b, head + step
                        names.append(bname)
                    _made.append((ch, names))
                bpy.ops.object.mode_set(mode="OBJECT")
                for ch, names in _made:
                    n_obj = 0
                    for j, seg in enumerate(ch["segments"]):
                        for o in seg:
                            for _ob in _by_obj.get(o, []):
                                for vg in list(_ob.vertex_groups):
                                    _ob.vertex_groups.remove(vg)
                                vg = _ob.vertex_groups.new(name=names[j])
                                vg.add(list(range(len(_ob.data.vertices))), 1.0, "REPLACE")
                                if not any(m.type == "ARMATURE" for m in _ob.modifiers):
                                    attach_armature(_ob, arm_obj)
                                n_obj += 1
                    print("DOA4 import: object chain (CAT @0x%X, mode %d, %s) -> %d segments, %d mesh pieces "
                          "ride them" % (ch["record"], ch["mode"], BONES_NAMES[ch["bone"]]
                                         if ch["bone"] < len(BONES_NAMES) else "virtual bone", ch["count"], n_obj))
                if _made:
                    _assign_bone_collections(arm_obj)

        # Type 2 cloth sheets (trouser legs, skirts, coats, sleeves)
        # and type 5 point rings (aya00's shorts hems, cuffs, skirt edges),
        # from the game's own vertex lists: one bone per grid node / point,
        # the vertices it writes weighted 1.0 to it, every other vertex
        # keeps its skinning. Sheet nodes hang row by row from the bone.
        if catfile and create_skeleton and arm_obj is not None:
            bpy.context.view_layer.update()
            _slots = _phys_mesh_slots(model_collection)
            _sheets = parse_cat_sheets(catfile)
            for sh in _sheets:
                sh["chain_cols"] = sh["cols"]
            _phys_node_import(arm_obj, cleanname, "sheet", _sheets, _slots, hieidx_to_bonename, HieLays)
            _rings = parse_cat_point_rings(catfile)
            for rg in _rings:
                rg["chain_cols"] = 0
            _phys_node_import(arm_obj, cleanname, "ring", _rings, _slots, hieidx_to_bonename, HieLays)
            try:
                _import_cat_collisions(arm_obj, cleanname, catfile, model_collection)
            except Exception as _exc:
                print("DOA4 import: collision shapes skipped (%s)" % _exc)

            # Type 3 - objects the game draws on a bone with a fixed
            # offset and turn (aya00's hip mask faces outward this way). The
            # object goes where the game draws it and rides that bone; its
            # mesh data stays as it is (the exporter writes local vertices).
            from mathutils import Matrix as _Mx
            _A = _Mx(((1.0, 0, 0), (0, 0, -1.0), (0, 1.0, 0)))
            for bo in parse_cat_bone_objects(catfile):
                if bo["bone"] >= len(BONES_NAMES):
                    continue
                bn = "%s-%s" % (cleanname, BONES_NAMES[bo["bone"]])
                targets = [o for (oi, _dc), o in _slots.items() if oi == bo["object"]]
                if bn not in arm_obj.data.bones or not targets:
                    continue
                ax, ay, az = bo["angles"]
                Rg = _Mx.Rotation(az, 3, 'Z') @ _Mx.Rotation(ay, 3, 'Y') @ _Mx.Rotation(ax, 3, 'X')
                head = arm_obj.matrix_world @ arm_obj.data.bones[bn].head_local
                M = _Mx.Translation(head + _A @ Vector(bo["offset"])) @ (_A @ Rg @ _A.transposed()).to_4x4()
                for o in targets:
                    o.matrix_world = M
                    # a low / shadow tier piece (aya00's OBJ01) stays hidden
                    _b = next((arm_obj.data.bones.get(vg.name) for vg in o.vertex_groups
                               if vg.name in arm_obj.data.bones), None)
                    while _b is not None and _b.parent is not None:
                        _b = _b.parent
                    if _b is not None and _b.name.startswith(("lo-", "sh-")):
                        o.hide_viewport = o.hide_render = True
                        o["DOA_LOD_HIDDEN"] = True
                    for vg in list(o.vertex_groups):
                        o.vertex_groups.remove(vg)
                    o.vertex_groups.new(name=bn).add(range(len(o.data.vertices)), 1.0, "REPLACE")
                    if not any(m.type == "ARMATURE" for m in o.modifiers):
                        attach_armature(o, arm_obj)
                    o["DOA_BONE_OBJECT_RECORD"] = int(bo["record"])
                print("DOA4 import: type 3 (CAT @0x%X) -> object %d on %s, offset %s, turned %s degrees" % (
                    bo["record"], bo["object"], bn, tuple(round(x, 4) for x in bo["offset"]),
                    tuple(round(math.degrees(a) if a <= math.pi else math.degrees(a) - 360.0, 1)
                          for a in bo["angles"])))

        # The game shows ONE detail level; showing high, low and
        # shadow tiers together z-fights (and low/shadow pieces have no
        # bending joints). Low/shadow tiers - and "Other" objects that ride
        # the low/shadow skeleton (aya00's low-poly mask OBJ01 + its eyes) -
        # import hidden. They are still imported and exported normally.
        for _key in ("low", "shadow"):
            _col = model_collections.get(_key)
            if _col is not None:
                _col.hide_viewport = True
                _col.hide_render = True
        if arm_obj is not None and model_collections.get("other") is not None:
            for _ob in model_collections["other"].objects:
                _bn = next((vg.name for vg in _ob.vertex_groups if vg.name in arm_obj.data.bones), None)
                if _bn:
                    _b = arm_obj.data.bones[_bn]
                    while _b.parent is not None:
                        _b = _b.parent
                    if _b.name.startswith(("lo-", "sh-")):
                        _ob.hide_viewport = True
                        _ob.hide_render = True
                        _ob["DOA_LOD_HIDDEN"] = True

        if create_skeleton and arm_obj is not None:
            try:
                _attach_extra_part(arm_obj, cleanname, HieLays, hieidx_to_bonename)
            except Exception as exc:
                print("WARNING: could not place %s on its costume:" % cleanname, exc)

        # Store which CAT tiers/declarations were actually imported. The exporter
        # uses this registry so deleting a Blender object can zero its game
        # declaration, while unimported low/shadow tiers remain untouched.
        model_collection["DOA_TPR_FILE"] = filename
        model_collection["DOA_TPR_SIZE"] = os.path.getsize(filename)
        model_collection["DOA_TPR_CRC"] = _file_crc(filename)
        model_collection["DOA_IMPORTED_SLOTS"] = json.dumps(imported_slots)
        model_collection["DOA_IMPORTED_LOW"] = bool(import_low_poly)
        model_collection["DOA_IMPORTED_SHADOW"] = bool(import_shadow_poly)
        model_collection["DOA_IMPORTED_OTHER"] = bool(import_other)
        if catfile:
            model_collection["DOA_CAT_FILE"] = os.path.abspath(catfile)
            model_collection["DOA_CAT_CRC"] = _file_crc(catfile)
            try:        # Readable morph shape key names
                _mpp_name_collection(model_collection)
            except Exception as exc:
                print("DOA4 import: morph keys not named (%s)" % exc)
            try:        # The file's chains with their settings as sliders
                _orig_chains_ui_all(arm_obj)
            except Exception as exc:
                print("DOA4 import: chain settings not read (%s)" % exc)

        if create_skeleton and arm_obj:
            bpy.context.view_layer.objects.active = arm_obj
            arm_obj.select_set(True)
            bpy.ops.object.mode_set(mode="POSE")
            try:
                arm_obj.data.pose_position = "POSE"
            except Exception:
                pass
            bpy.ops.object.mode_set(mode="OBJECT")

    # Stage collision sibling (stage_AQU.tp -> sAQU_dat.bin)
    _bn = os.path.basename(filename)
    if _bn.lower().startswith("stage_") and _bn.lower().endswith((".tp", ".tpr")):
        _stem = os.path.splitext(_bn)[0][len("stage_"):]
        _cands = [os.path.join(os.path.dirname(filename), "s%s_dat.bin" % _stem)]
        for _cp in _cands:
            if os.path.isfile(_cp):
                model_collection["DOA_STAGE_DAT"] = os.path.abspath(_cp)
                if create_skeleton and arm_obj is not None:
                    arm_obj["DOA_STAGE_DAT"] = os.path.abspath(_cp)
                    _n_tr = len(stage_dat_tracks(open(_cp, "rb").read()))
                    if _n_tr:
                        print("DOA4 import: %s has %d stage motion tracks (DOA4 > Motion)" %
                              (os.path.basename(_cp), _n_tr))
                try:
                    import_stage_collision(_cp, model_collection)
                except Exception as exc:
                    print("WARNING: could not import collision", _cp, exc)

    try:
        _make_anim_texture_previews(model_collection)
    except Exception as exc:                 # a preview must never stop an import
        print("WARNING: animated texture preview:", exc)
    print("Imported", filename)
