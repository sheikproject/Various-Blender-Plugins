"""Buffers for a piece whose faces changed or that is new."""

from collections import Counter
import struct

import bpy
import numpy as np
from mathutils import Matrix, Vector

from .scene import _chain_weights, _world_matrix
from ..formats.vertex import _blender_to_game_axes, _game_to_blender_axes, _pack_dtype
from ..materials.sources import _material_uv_layer
from ..physics.cat_edit import _swing_ids
from ..physics.cloth_format import CLOTH_SID_BASE


def _mesh_vertex_colors(me):
    """v3.45.0: (per-loop, per-vertex) sRGB RGBA colours of a mesh's colour
    attribute - "Col" (the importer's), else the active / first one (a
    DOA5 / 3DS port's "_0_0_Color_id": the stage's baked lighting) - or
    (None, None)."""
    ca = me.color_attributes
    attr = ca.get("Col") or (ca[ca.active_color_index] if len(ca) and 0 <= ca.active_color_index < len(ca) else None) \
        or (ca[0] if len(ca) else None)
    if attr is None or not len(attr.data):
        return None, None
    v = np.empty(len(attr.data) * 4, dtype=np.float32)
    try:
        attr.data.foreach_get("color_srgb", v)
    except (AttributeError, TypeError):
        attr.data.foreach_get("color", v)
    v = v.reshape(-1, 4)
    if attr.domain == 'CORNER':
        lv = np.empty(len(me.loops), dtype=np.int64)
        me.loops.foreach_get("vertex_index", lv)
        per_v = np.zeros((len(me.vertices), 4), dtype=np.float32)
        per_v[lv] = v
        return v, per_v
    if attr.domain == 'POINT':
        lv = np.empty(len(me.loops), dtype=np.int64)
        me.loops.foreach_get("vertex_index", lv)
        return v[lv], v
    return None, None


def _build_decl_mesh(src, key, plan, evaluated, block_of, block_count, decl,
                     old_verts=(), pos_dtype=None):
    """Temporary (unlinked) mesh for one declaration: the owner mesh's
    vertices first, in their own order (so an unchanged mesh keeps its
    indices and original strips), then vertices split at UV/normal seams,
    then every other contribution moved into the owner piece's local space.
    Faces carry their block position as material index. None if empty."""
    uv_count = max(1, sum(1 for _o, _d, u, _l, _p in decl['layers'] if u == 0x5))
    verts, normals, uvs, foreign = [], [], [], []
    vids = []                     # file index of each owner vertex (doa_vid), else -1
    swing = []                    # chain * 256 + joint of a swing-weighted vertex, else -1
    cols = []                     # SRGB RGBA vertex colour, else -1
    srcs = []                     # v3.47.0: (mesh name, vertex) each export vertex comes from
    plan['_xf'] = {}
    has_col = any(u == 0xA for _o, _d, u, _l, _p in decl['layers'])
    faces, face_mat = [], []
    face_poly, _pc = [], [0]      # Source polygon of each triangle (cloth springs)
    owner = next((c for c in plan['contribs'] if c[2]), None)
    owner_ob = owner[0] if owner else None
    owner_range = (0, 0)
    for ob, polys, is_owner in plan['contribs']:
        if not polys:
            continue
        _o, _ev, me = evaluated[ob.name]
        cw = None
        if is_owner:
            xf, nxf = None, None
        else:
            # into the owner piece's local space, or where the importer
            # places the slot when the owner mesh was deleted (its bone)
            ref = _world_matrix(owner_ob) if owner_ob is not None else (plan.get('placement') or Matrix.Identity(4))
            m = ref.inverted_safe() @ _world_matrix(ob)
            xf, nxf = m, m.to_3x3().inverted_safe().transposed()
            plan['_xf'][ob.name] = (xf, nxf)
            if plan.get('chain') and ob.vertex_groups:
                cw = _chain_weights(me, ob, plan.get('arm'), plan['chain'])
                _sm = plan.get('seam')
                if _sm:
                    _ch = plan['chain']
                    for (obn_, v_), b_ in _sm.items():
                        if obn_ == ob.name and v_ < len(cw) and b_ in _ch[:2]:
                            cw[v_] = (1.0, 0.0) if _ch[0] == b_ else (0.0, 1.0)
        cn = me.corner_normals
        # UV layer per material slot
        by_slot = {}
        for pi in polys:
            by_slot.setdefault(me.polygons[pi].material_index, []).append(pi)
        slot_uv = {}
        for s, pis in by_slot.items():
            mat = ob.material_slots[s].material if s < len(ob.material_slots) else None
            entry = plan['slot_block'].get((ob.name, s))
            if isinstance(entry, int) and is_owner:
                slot_uv[s] = None    # original block: UVn -> set n
            else:
                slot_uv[s] = _material_uv_layer(mat, me, pis)
        layers = list(me.uv_layers)
        by_name = {l.name: l for l in layers}
        set_layers = [by_name.get("UV%d" % i) or (layers[0] if layers else None)
                      for i in range(uv_count)]
        index = {}
        base = len(verts)
        moved = set()
        old_pos = {k for k, _u in old_verts}
        if is_owner and pos_dtype is not None:
            for v in me.vertices:
                if _pack_dtype(pos_dtype, _blender_to_game_axes(*v.co)) not in old_pos:
                    moved.add(v.index)
        vid_of = [-1] * len(me.vertices)
        if is_owner and me.attributes.get("doa_vid") is not None and me.attributes["doa_vid"].domain == 'POINT':
            me.attributes["doa_vid"].data.foreach_get("value", vid_of)
        sw_of = _swing_ids(me, ob, plan.get('arm'))
        lcol, vcol = _mesh_vertex_colors(me) if has_col else (None, None)
        if is_owner:
            # one export vertex per Blender vertex, in order
            verts.extend([None] * len(me.vertices))
            normals.extend([None] * len(me.vertices))
            uvs.extend([None] * len(me.vertices))
            foreign.extend([False] * len(me.vertices))
            vids.extend(vid_of)
            swing.extend(sw_of)
            cols.extend([-1] * len(me.vertices))
            srcs.extend((ob.name, vi_) for vi_ in range(len(me.vertices)))
        for pi in polys:
            p = me.polygons[pi]
            s = p.material_index
            entry = plan['slot_block'].get((ob.name, s))
            if entry is None:
                continue
            blk = block_of(entry)
            src_layer = slot_uv.get(s)
            ids = []
            for li in p.loop_indices:
                vi = me.loops[li].vertex_index
                if src_layer is not None:
                    uv = tuple(src_layer.data[li].uv)
                    cuv = tuple([uv] * uv_count)
                else:
                    cuv = tuple(tuple(l.data[li].uv) if l is not None else (0.0, 0.0) for l in set_layers)
                n = tuple(cn[li].vector)
                col = tuple(float(c) for c in lcol[li]) if lcol is not None else -1
                # Split only at UV seams and genuinely sharp normals (> 5
                # degrees): an imported mesh's custom normals differ by ~1e-4
                # between the corners of one vertex and must not split it.
                # And at vertex-colour seams (baked lighting)
                k = (vi, tuple(round(c, 6) for uv in cuv for c in uv),
                     tuple(round(c, 3) for c in col) if col != -1 else None)
                ei = None
                cands = index.get(k, ())
                if cands and is_owner and pos_dtype is not None and vi not in moved:
                    # still exactly an original game vertex: never split it
                    # on normals (Blender can drop a custom normal at a
                    # degenerate corner, e.g. 4 vertices of aya00 lo-Chest)
                    ei = cands[0][1]
                for cand_n, cand_i in (() if ei is not None else cands):
                    if cand_n[0] * n[0] + cand_n[1] * n[1] + cand_n[2] * n[2] > 0.9962:
                        ei = cand_i
                        break
                if ei is None:
                    n_key = n
                    co = me.vertices[vi].co
                    if xf is not None:
                        co = xf @ co
                        n = tuple((nxf @ Vector(n)).normalized())
                    if is_owner and verts[base + vi] is None:
                        ei = base + vi
                        verts[ei], normals[ei], uvs[ei] = tuple(co), n, cuv
                        cols[ei] = col
                    else:
                        ei = len(verts)
                        verts.append(tuple(co))
                        normals.append(n)
                        uvs.append(cuv)
                        foreign.append(False if is_owner else (cw[vi] if cw else True))
                        vids.append(vid_of[vi])
                        swing.append(sw_of[vi])
                        cols.append(col)
                        srcs.append((ob.name, vi))
                    index.setdefault(k, []).append((n_key, ei))
                ids.append(ei)
            for i in range(1, len(ids) - 1):
                faces.append((ids[0], ids[i], ids[i + 1]))
                face_mat.append(blk)
                face_poly.append(_pc[0])
            _pc[0] += 1
        if is_owner:
            # vertices no face uses keep their place (indices stay stable)
            for vi in range(len(me.vertices)):
                if verts[base + vi] is None:
                    verts[base + vi] = tuple(me.vertices[vi].co)
                    normals[base + vi] = tuple(me.vertices[vi].normal)
                    uvs[base + vi] = tuple([(0.0, 0.0)] * uv_count)
                    if vcol is not None:
                        cols[base + vi] = tuple(float(c) for c in vcol[vi])
            owner_range = (base, len(verts))
    if not faces:
        return None
    if (owner_ob is not None or plan.get('keep_slots')) and old_verts and pos_dtype is not None:
        # written by the game at run time: original vertices keep their
        # slots (unreferenced placeholders when the mesh was deleted)
        verts, normals, uvs, foreign, faces = _restore_vertex_slots(
            verts, normals, uvs, foreign, faces, owner_range, old_verts, pos_dtype, uv_count, vids,
            carry=[swing, cols, srcs])
    plan['_srcs'] = srcs
    if len(verts) >= 0xFFFF:
        raise ValueError("%s decl %d would get %d vertices; DoA4 uses 16-bit indices"
                         % (owner_ob.name if owner_ob else key, key[1], len(verts)))
    me = bpy.data.meshes.new("doa_export_decl")
    me.from_pydata(verts, [], faces)
    for _ in range(max(1, block_count)):
        me.materials.append(None)
    me.polygons.foreach_set("material_index", face_mat)
    if any(CLOTH_SID_BASE <= sw < 0x40000000 for sw in swing) and len(face_poly) == len(me.polygons):
        pa_ = me.attributes.new("doa_poly", 'INT', 'FACE')
        pa_.data.foreach_set("value", face_poly)
    for layer in range(uv_count):
        uvl = me.uv_layers.new(name="UV%d" % layer)
        flat = np.empty(len(me.loops) * 2, dtype=np.float32)
        lv = np.empty(len(me.loops), dtype=np.int64)
        me.loops.foreach_get("vertex_index", lv)
        arr = np.array([u[layer] for u in uvs], dtype=np.float32)
        flat[:] = arr[lv].ravel()
        uvl.data.foreach_set("uv", flat)
    attr = me.attributes.new("doa_foreign", 'BOOLEAN', 'POINT')
    attr.data.foreach_set("value", [bool(f) for f in foreign])
    if any(sw >= 0 for sw in swing):
        a = me.attributes.new("doa_swing", 'INT', 'POINT')
        a.data.foreach_set("value", swing)
    if any(c != -1 for c in cols):
        # Colours for the decl's D3DCOLOR element; vertices without
        # one keep their record's bytes (doa_has_col False)
        ca = me.color_attributes.new("Col", 'BYTE_COLOR', 'POINT')
        flat = np.array([c if c != -1 else (1.0, 1.0, 1.0, 1.0) for c in cols], dtype=np.float32).ravel()
        try:
            ca.data.foreach_set("color_srgb", flat)
        except (AttributeError, TypeError):
            ca.data.foreach_set("color", flat)
        a = me.attributes.new("doa_has_col", 'BOOLEAN', 'POINT')
        a.data.foreach_set("value", [c != -1 for c in cols])
    if any(CLOTH_SID_BASE <= sw < 0x40000000 for sw in swing):
        # Cloth vertices are drawn through their blend weights, the
        # cloth writing them in the piece's bone space - an unweighted one
        # (aya01's sleeves: 36 of 66 per layer had only the cloth groups) got
        # (0, 0) and collapsed while the other layer moved: weird motion and
        # z-fighting. Every cloth vertex takes the piece's rigid pair (the one
        # its fully weighted vertices use), like the shipped cloth.
        _rig = Counter(f for f in foreign if isinstance(f, tuple) and max(f) >= 0.99 and abs(sum(f) - 1.0) < 0.02)
        _rp = _rig.most_common(1)[0][0] if _rig else (1.0, 0.0)
        for _i, _sw in enumerate(swing):
            if CLOTH_SID_BASE <= _sw < 0x40000000 and _i < len(foreign) and foreign[_i] is not False:
                foreign[_i] = _rp
    if any(isinstance(f, tuple) for f in foreign):
        # added geometry's own vertex-group weights on the piece's (w0, w1)
        for c in range(2):
            a = me.attributes.new("doa_fw%d" % c, 'FLOAT', 'POINT')
            a.data.foreach_set("value", [f[c] if isinstance(f, tuple) else float(c == 0) for f in foreign])
    me.update()
    try:
        me.normals_split_custom_set_from_vertices(normals)
    except Exception:
        pass
    ob = bpy.data.objects.new("doa_export_decl", me)
    ob["DOA_TPR_FILE"] = src
    ob["DOA_OBJECT_INDEX"], ob["DOA_DECL_INDEX"] = key
    ob["DOA_VBUF_INDEX"], ob["DOA_IBUF_INDEX"] = int(decl['vbuf_index']), int(decl['ibuf_index'])
    return ob


def _restore_vertex_slots(verts, normals, uvs, foreign, faces, owner_range, old_verts,
                          pos_dtype, uv_count, vids=None, carry=()):
    """Put every owner vertex that is still an original game vertex (same
    position, and same UV0 when there is one) back at its original index;
    everything else goes after the original vertex count. Original slots
    left empty (deleted vertices) get an unreferenced copy of the old
    vertex, so its record is kept and nothing is drawn with it.
    The CAT addresses vertices by byte offset (MPP bust jiggle on aya00
    Chest decls 0-2, finger poses on both hands, cloth GRID_WRITE); a
    joined mesh interleaves its vertices with the original ones, which made
    the jiggle grab the wrong vertices in game (v3.23.1)."""
    n_old = len(old_verts)
    cand_full, cand_pos = {}, {}
    for i, (pk, uk) in enumerate(old_verts):
        cand_full.setdefault((pk, uk), []).append(i)
        cand_pos.setdefault(pk, []).append(i)
    used = [False] * n_old
    slot = [None] * len(verts)
    b0, b1 = owner_range
    keys = {}
    for ei in range(b0, b1):
        pk = _pack_dtype(pos_dtype, _blender_to_game_axes(*verts[ei]))
        u, v = uvs[ei][0] if uvs[ei] else (0.0, 0.0)
        keys[ei] = (pk, (round(u, 4), round(1.0 - v, 4)))
    for exact in (True, False):          # position + UV first, then position only
        for ei in range(b0, b1):
            if slot[ei] is not None:
                continue
            pk, uk = keys[ei]
            for oi in (cand_full.get((pk, uk), ()) if exact else cand_pos.get(pk, ())):
                if not used[oi]:
                    used[oi] = True
                    slot[ei] = oi
                    break
    # A moved original vertex keeps its slot (its file index is the
    # importer's doa_vid attribute) - before, every moved vertex was appended
    # and its slot kept as an unused copy (aya00 LeftUpLeg moved 1 cm: 336 ->
    # 672 vertices, the CAT's offsets then pointing at the stale copies)
    if vids is not None:
        for ei in range(b0, min(b1, len(vids))):
            oi = vids[ei]
            if slot[ei] is None and 0 <= oi < n_old and not used[oi]:
                # a vertex joined in from another piece carries that piece's
                # index: only take the slot back within 10 cm of where it was
                ox, oy, oz = _game_to_blender_axes(*struct.unpack('>3f', old_verts[oi][0][:12]))
                x, y, z = verts[ei]
                if (x - ox) ** 2 + (y - oy) ** 2 + (z - oz) ** 2 <= 0.01:
                    used[oi] = True
                    slot[ei] = oi
    # added vertices no face uses (e.g. a joined mesh whose faces went to a
    # carrier piece) are dropped; original slots always stay
    referenced = {i for f in faces for i in f}
    nxt = n_old
    for ei in range(len(verts)):
        if slot[ei] is None and ei in referenced:
            slot[ei] = nxt
            nxt += 1
    nv, nn, nu, nf = [None] * nxt, [None] * nxt, [None] * nxt, [False] * nxt
    for ei in range(len(verts)):
        k = slot[ei]
        if k is None:
            continue
        nv[k], nn[k], nu[k], nf[k] = verts[ei], normals[ei], uvs[ei], foreign[ei]
    for oi in range(n_old):
        if nv[oi] is None:
            pk, uk = old_verts[oi]
            x, y, z = struct.unpack('>3f', pk[:12])
            nv[oi] = tuple(_game_to_blender_axes(x, y, z))
            nn[oi] = (0.0, 0.0, 1.0)
            nu[oi] = tuple([(uk[0], 1.0 - uk[1]) if uk else (0.0, 0.0)] * uv_count)
    faces = [tuple(slot[i] for i in f) for f in faces]
    for lst in carry:           # per-vertex lists that follow the vertices (-1 for placeholders)
        moved = [-1] * nxt
        for ei in range(min(len(lst), len(slot))):
            if slot[ei] is not None:
                moved[slot[ei]] = lst[ei]
        lst[:] = moved
    return nv, nn, nu, nf, faces
