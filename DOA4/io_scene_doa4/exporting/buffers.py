"""Vertex and index buffers, triangle strips, and rewriting a piece in place."""

from collections import Counter
import heapq
import struct

import mathutils.kdtree
import numpy as np

from .new_mesh import _mesh_vertex_colors
from ..formats.resources import (
    _align, _append_resource, _decl_info, _find_model_bases, _iter_blocks, _read_resource_data_offsets,
    _write_resource_in_place)
from ..formats.vertex import D3D_COLOR, D3D_FLOAT2, _blender_to_game_axes, _pack_dtype


def doa_export_props(ob):
    required = ("DOA_TPR_FILE", "DOA_OBJECT_INDEX", "DOA_DECL_INDEX", "DOA_VBUF_INDEX", "DOA_IBUF_INDEX")
    missing = [k for k in required if k not in ob]
    if missing:
        raise ValueError("Object is not a DOA4-imported mesh; missing: " + ", ".join(missing))
    return {k: ob[k] for k in required}


def _mesh_uv_by_vertex(mesh, layer_index):
    if layer_index < 0 or layer_index >= len(mesh.uv_layers):
        return [(0.0, 0.0)] * len(mesh.vertices)
    uv_layer = mesh.uv_layers[layer_index]
    values = [(0.0, 0.0)] * len(mesh.vertices)
    seen = [False] * len(mesh.vertices)
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            vi = mesh.loops[li].vertex_index
            if not seen[vi]:
                uv = uv_layer.data[li].uv
                values[vi] = (float(uv.x), 1.0 - float(uv.y))
                seen[vi] = True
    return values


def _mesh_weights_for_vertex(ob, arm_obj, vi, max_count=4):
    groups = []
    for g in ob.data.vertices[vi].groups:
        if g.weight <= 0.0:
            continue
        if g.group >= len(ob.vertex_groups):
            continue
        vg = ob.vertex_groups[g.group]
        bone = arm_obj.data.bones.get(vg.name) if arm_obj else None
        if bone is not None and bone.get("DOA_BUST"):
            continue
        # Physics bones (cloth nodes, swing joints) are not in the
        # game's HieLay skeleton - the game moves those vertices at runtime
        # from the CAT data. In the vertex buffer they belong to the body
        # bone the physics hangs from, so export them as their nearest
        # ancestor that has a HieLay index.
        while bone is not None and (bone.get("DOA_PHYSICS_NODE") or bone.get("DOA_SWING_JOINT") is not None
                                    or "DOA_HIELAY_INDEX" not in bone):
            bone = bone.parent
        if bone is not None:
            groups.append((g.weight, bone.name))
    merged = {}
    for w, n in groups:
        merged[n] = merged.get(n, 0.0) + w
    groups = [(w, n) for n, w in merged.items()]
    groups.sort(reverse=True)
    groups = groups[:max_count]
    total = sum(w for w, _ in groups)
    if total > 0:
        groups = [(w / total, n) for w, n in groups]
    return groups


def _build_new_vbuf(ob, arm_obj, old_blob, decl):
    me = ob.data
    if len(me.vertices) == 0:
        raise ValueError("Mesh '%s' has no vertices" % ob.name)
    uv_layers = [_mesh_uv_by_vertex(me, i) for i in range(max(1, len(me.uv_layers)))]
    # The importer stores the file's normals as custom split normals; v.normal
    # is Blender's recomputed vertex normal (up to 90 degrees off on aya00).
    # Average each vertex's corner normals instead (a lone degenerate corner
    # can't hold its custom normal, so the first corner alone isn't safe).
    normals = [tuple(v.normal) for v in me.vertices]
    try:
        cn = np.empty(len(me.loops) * 3, dtype=np.float64)
        me.corner_normals.foreach_get("vector", cn)
        lv = np.empty(len(me.loops), dtype=np.int64)
        me.loops.foreach_get("vertex_index", lv)
        acc = np.zeros((len(me.vertices), 3))
        np.add.at(acc, lv, cn.reshape(-1, 3))
        length = np.linalg.norm(acc, axis=1)
        for vi in np.nonzero(length > 1e-8)[0]:
            normals[vi] = tuple(acc[vi] / length[vi])
    except AttributeError:
        pass  # Blender < 4.1: no corner_normals; keep vertex normals
    # Which old record each vertex continues. Matching is by exact position,
    # not by index: deleting vertices, joining another mesh in, or any
    # reorder shifts indices, and the old record carries data Blender
    # doesn't hold (blend weights, tangents, colours).
    #   exact   - same position as an old vertex: keep that record's extra
    #             streams (weights, tangent, colour, morph) as they are;
    #   nearest - an edited vertex of an imported mesh: weights/colour from
    #             the closest old vertex, tangent recomputed;
    #   foreign - geometry added from another mesh ("doa_foreign" point
    #             attribute): rigid to the piece's own joint (w0 = 1; w0 is
    #             always the piece's own bone, v3.22.1), tangent computed.
    old_vcount = int(decl['vert_count'])
    old_stride = int(decl['vsize'])
    if len(old_blob) < old_vcount * old_stride:
        old_vcount = len(old_blob) // max(1, old_stride)
    template = old_blob[:old_stride] if old_blob and len(old_blob) >= old_stride else bytes(old_stride)
    pos_layer = next(((o, d) for o, d, u, l, _p in decl['layers'] if u == 0x0 and l == 0), None)
    foreign = [False] * len(me.vertices)
    fattr = me.attributes.get("doa_foreign")
    if fattr is not None and fattr.domain == 'POINT':
        fattr.data.foreach_get("value", foreign)
    fw = None
    if me.attributes.get("doa_fw0") is not None and me.attributes.get("doa_fw1") is not None:
        fw = [[0.0] * len(me.vertices), [0.0] * len(me.vertices)]
        for c in range(2):
            me.attributes["doa_fw%d" % c].data.foreach_get("value", fw[c])
    source = [None] * len(me.vertices)   # old record index
    exact = [False] * len(me.vertices)
    if pos_layer is not None and old_vcount:
        po, pd = pos_layer
        psize = len(_pack_dtype(pd, (0.0, 0.0, 0.0)))
        old_keys = [bytes(old_blob[i * old_stride + po:i * old_stride + po + psize]) for i in range(old_vcount)]
        by_key = {}
        for i, k in enumerate(old_keys):
            by_key.setdefault(k, i)
        kd = None
        for vi, v in enumerate(me.vertices):
            if foreign[vi]:
                continue
            k = _pack_dtype(pd, _blender_to_game_axes(v.co.x, v.co.y, v.co.z))
            if vi < old_vcount and old_keys[vi] == k:
                source[vi], exact[vi] = vi, True
            elif k in by_key:
                source[vi], exact[vi] = by_key[k], True
            else:
                if kd is None:
                    kd = mathutils.kdtree.KDTree(old_vcount)
                    for i in range(old_vcount):
                        kd.insert(struct.unpack('>3f', old_keys[i][:12]) if psize >= 12 else (0, 0, 0), i)
                    kd.balance()
                source[vi] = kd.find(_blender_to_game_axes(v.co.x, v.co.y, v.co.z))[1]
    tangents = None
    if any(u == 0x6 for _o, _d, u, _l, _p in decl['layers']) and not all(exact):
        tangents = [(1.0, 0.0, 0.0)] * len(me.vertices)
        try:
            # The game's tangent convention (every normal-mapped decl
            # of aya04 / kas00 / hel00 / tin01, 95-100% of vertices): along
            # -U, flipped on mirrored UV halves - (N x T) points along +V of
            # the stored UVs. Stored V is 1 - Blender's V, so that is
            # MikkTSpace's tangent times -bitangent_sign. Before, the plain
            # MikkTSpace tangent (+U) turned every new normal map by 180
            # degrees (AYA02_DOAD: folds lit from the wrong side). Corners
            # are averaged and the result made perpendicular to the normal.
            me.calc_tangents(uvmap=me.uv_layers[0].name)
            acc = np.zeros((len(me.vertices), 3))
            for loop in me.loops:
                t_ = loop.tangent
                acc[loop.vertex_index] -= loop.bitangent_sign * np.array((t_.x, t_.y, t_.z))
            for vi in range(len(me.vertices)):
                n_ = np.array(normals[vi], dtype=np.float64)
                nl = np.linalg.norm(n_)
                t_ = acc[vi]
                if nl > 1e-9:
                    n_ = n_ / nl
                    t_ = t_ - np.dot(t_, n_) * n_
                tl = np.linalg.norm(t_)
                if tl > 1e-9:
                    tangents[vi] = tuple(float(x) for x in t_ / tl)
        except (RuntimeError, IndexError):
            pass  # no UVs / not computable: keep a fixed tangent
    # Every blend-weight stream in ayaAA/aya00-05 comes WITHOUT a blend-index
    # stream: the 2-3 bones each weight refers to are implied per object and
    # the importer can't recover them exactly. Writing vertex-group weights
    # back would overwrite real joint blending with 1.0/0.0, so they come
    # from the matched old record.
    has_blend_indices = any(u == 0x2 for _o, _d, u, _l, _p in decl['layers'])
    vcols = None
    if any(u == 0xA for _o, _d, u, _l, _p in decl['layers']) and me.attributes.get("doa_has_col") is not None:
        _l, vcols = _mesh_vertex_colors(me)
        hc = [False] * len(me.vertices)
        me.attributes["doa_has_col"].data.foreach_get("value", hc)
        if vcols is not None:
            vcols = [tuple(vcols[i]) if hc[i] else None for i in range(len(me.vertices))]
    out = bytearray()
    for vi, v in enumerate(me.vertices):
        own_record = source[vi] is not None
        if own_record:
            si = source[vi]
            rec = bytearray(old_blob[si * old_stride:(si + 1) * old_stride])
        else:
            rec = bytearray(template)
        weights = _mesh_weights_for_vertex(ob, arm_obj, vi)
        for layer_off, dtype, usage, usage_layer, _padding in decl['layers']:
            if usage == 0x0 and usage_layer == 0:
                vals = _blender_to_game_axes(v.co.x, v.co.y, v.co.z)
                packed = _pack_dtype(dtype, vals)
            elif usage == 0x0 and not exact[vi] and not (
                    me.shape_keys and me.shape_keys.key_blocks.get("MorphTarget%d" % usage_layer)):
                packed = _pack_dtype(dtype, _blender_to_game_axes(v.co.x, v.co.y, v.co.z))
            elif usage == 0x6 and (tangents is not None and not exact[vi]):
                packed = _pack_dtype(dtype, _blender_to_game_axes(*tangents[vi]))
            elif usage == 0x6:
                continue  # exact match: the record's own tangent
            elif usage == 0x1 and not has_blend_indices:
                if own_record:
                    continue
                if fw is not None and foreign[vi]:
                    packed = _pack_dtype(dtype, [fw[0][vi], fw[1][vi], 0.0, 0.0])
                else:
                    packed = _pack_dtype(dtype, [1.0, 0.0, 0.0, 0.0])
            elif usage == 0x0 and usage_layer != 0:
                # Morph-target position stream (see import_now): only ever
                # written from an actual matching shape key, never
                # synthesized - unverified against real morph data, so
                # falling back to the template bytes (i.e. leaving it alone)
                # is the safe default if the mesh doesn't have one.
                key_blocks = me.shape_keys.key_blocks if me.shape_keys else {}
                sk = key_blocks.get("MorphTarget%d" % usage_layer)
                if sk is None or vi >= len(sk.data):
                    continue
                co = sk.data[vi].co
                vals = _blender_to_game_axes(co.x, co.y, co.z)
                packed = _pack_dtype(dtype, vals)
            elif usage == 0x3 and usage_layer == 0:
                packed = _pack_dtype(dtype, _blender_to_game_axes(*normals[vi]))
            elif usage == 0x5:
                if usage_layer >= len(uv_layers):
                    vals = (0.0, 0.0)
                else:
                    vals = uv_layers[usage_layer][vi]
                packed = _pack_dtype(dtype, vals)
            elif usage == 0x1:
                # Always go through _pack_dtype so the written chunk is sized
                # for the stream's real dtype (4 bytes for UBYTE4N, the common
                # case, 8/16 for half4/float4, etc). A fixed-size zero fallback
                # here previously wrote the wrong byte count and smeared into
                # whatever field follows in the vertex record.
                vals = [0.0, 0.0, 0.0, 0.0]
                for n, (w, _) in enumerate(weights[:4]):
                    vals[n] = w
                packed = _pack_dtype(dtype, vals)
            elif usage == 0xA and dtype == D3D_COLOR and vcols is not None and vcols[vi] is not None \
                    and not exact[vi]:
                # D3DCOLOR, big-endian ARGB (the importer's order)
                r, g, b, a = (max(0, min(255, int(round(c * 255.0)))) for c in vcols[vi])
                packed = _pack_dtype(dtype, [a, r, g, b])
            elif usage == 0x2:
                indices = [0, 0, 0, 0]
                for n, (_, bone_name) in enumerate(weights[:4]):
                    if arm_obj and bone_name in arm_obj.data.bones:
                        indices[n] = int(arm_obj.data.bones[bone_name].get("DOA_HIELAY_INDEX", 0))
                packed = _pack_dtype(dtype, indices)
            else:
                # Tangent/color/morph/unknown stream stays as template bytes.
                continue
            rec[layer_off:layer_off + len(packed)] = packed
        out.extend(rec)
    return out


def _stripify_triangles(triangles, start_order=None):
    """Greedily join triangles that share an edge into longer strips.

    Only cyclic rotations of a triangle's vertex order are ever used - never
    a reflection - so a triangle's winding (front-face direction) is always
    preserved exactly as Blender gave it.

    start_order optionally gives the sequence of triangle indices to try
    starting new strips from (default: input order). See
    _stripify_triangles_best() below, which tries more than one order and
    keeps whichever produces fewer total indices.

    Returns a list of strips; each strip is a list of >=3 vertex indices
    that decodes back to its original triangles under the same
    alternating-winding rule import_now() uses to decode strips: window j
    (0-based) of strip S is the face (S[j], S[j+1], S[j+2]) if j is even, or
    (S[j], S[j+2], S[j+1]) if j is odd.
    """
    n = len(triangles)
    used = [False] * n
    # Directed-edge indexes built from every cyclic rotation of every
    # triangle, so a strip extension can be found regardless of which of
    # the triangle's 3 vertices happens to be "first" in its stored order.
    # even_index[(x, y)] -> [(tri_idx, z), ...] where (x, y, z) is some
    #   cyclic rotation of that triangle - used when the next window is even.
    # odd_index[(x, y)]  -> [(tri_idx, z), ...] where (x, z, y) is some
    #   cyclic rotation - used when the next window is odd (the strip's
    #   trailing pair maps to positions 0 and 2 of that window, not 0 and 1).
    even_index = {}
    odd_index = {}
    for i, (u, v, w) in enumerate(triangles):
        for (x, y, z) in ((u, v, w), (v, w, u), (w, u, v)):
            even_index.setdefault((x, y), []).append((i, z))
            odd_index.setdefault((x, z), []).append((i, y))

    def find_candidate(index, key):
        for i, val in index.get(key, ()):
            if not used[i]:
                return i, val
        return None

    strips = []
    for start in (start_order if start_order is not None else range(n)):
        if used[start]:
            continue
        used[start] = True
        strip = list(triangles[start])
        while True:
            j = len(strip) - 2  # window index of the next triangle to append
            p, q = strip[-2], strip[-1]
            cand = find_candidate(even_index if j % 2 == 0 else odd_index, (p, q))
            if cand is None:
                break
            ti, new_vert = cand
            used[ti] = True
            strip.append(new_vert)
        strips.append(strip)
    return strips


def _stripify_triangles_swaps(triangles):
    """Stripifier that uses the same tricks as the game's own strips.

    Real DOA4 index buffers are ~1.3 indices per triangle on dense meshes:
    long strips that turn with "swaps" (a b c b d - one repeated index makes
    a degenerate window, so the strip leaves the last triangle through its
    other free edge) and few restarts. _stripify_triangles() can only leave
    through the last edge, which cost 10-20% more indices than the original.

    Moves, cheapest first, at the end of a strip ..., p, q, z:
      - extend across edge (q, z): 1 index per triangle;
      - swap (insert p before z) and extend across edge (p, z): 2 indices;
      - repeat z (two degenerate windows) and continue with any unused
        triangle that contains z: 3 indices;
      - otherwise restart (0xFFFF) at the unused triangle with the fewest
        unused neighbours.
    Among candidates, the one with the fewest unused neighbours is taken.
    A strip's start rotation is the one with the longest plain extension
    (bounded lookahead). Windows decode exactly as in import_now(), and
    only cyclic rotations are used, so winding is always preserved.

    Returns one flat index list with 0xFFFF between strips (no trailing
    restart).
    """
    n = len(triangles)
    if n == 0:
        return []
    used = [False] * n
    even_index = {}
    odd_index = {}
    vert_tris = {}
    edge_tris = {}
    for i, (u, v, w) in enumerate(triangles):
        for (x, y, z) in ((u, v, w), (v, w, u), (w, u, v)):
            even_index.setdefault((x, y), []).append((i, z))
            odd_index.setdefault((x, z), []).append((i, y))
            vert_tris.setdefault(x, []).append(i)
            edge_tris.setdefault((min(x, y), max(x, y)), []).append(i)
    adj = [set() for _ in range(n)]
    for lst in edge_tris.values():
        for t in lst:
            adj[t].update(lst)
    for t in range(n):
        adj[t].discard(t)
    deg = [len(a) for a in adj]  # unused neighbours, kept current by mark()
    heap = [(deg[i], i) for i in range(n)]
    heapq.heapify(heap)

    def mark(i):
        used[i] = True
        for o in adj[i]:
            deg[o] -= 1
            if not used[o]:
                heapq.heappush(heap, (deg[o], o))

    def edge_cands(strip, taken=()):
        idx = even_index if (len(strip) - 2) % 2 == 0 else odd_index
        return [(i, z) for i, z in idx.get((strip[-2], strip[-1]), ())
                if not used[i] and i not in taken]

    def lookahead(rot, start, limit=24):
        strip = list(rot)
        taken = {start}
        while len(taken) <= limit:
            c = edge_cands(strip, taken)
            if not c:
                break
            i, z = min(c, key=lambda t: deg[t[0]])
            taken.add(i)
            strip.append(z)
        return len(taken)

    out = []
    while heap:
        d, start = heapq.heappop(heap)
        if used[start] or d != deg[start]:
            continue  # stale heap entry
        u, v, w = triangles[start]
        strip = list(max(((u, v, w), (v, w, u), (w, u, v)),
                         key=lambda r: lookahead(r, start)))
        mark(start)
        while True:
            c = edge_cands(strip)
            if c:
                i, z = min(c, key=lambda t: deg[t[0]])
                mark(i)
                strip.append(z)
                continue
            if len(set(strip[-3:])) == 3:
                trial = strip[:-1] + [strip[-3], strip[-1]]
                c = edge_cands(trial)
                if c:
                    i, z = min(c, key=lambda t: deg[t[0]])
                    mark(i)
                    strip = trial
                    strip.append(z)
                    continue
            last = strip[-1]
            vc = [i for i in vert_tris.get(last, ()) if not used[i]]
            if not vc:
                break
            prev = strip[-3]
            i = min(vc, key=lambda t: (prev not in triangles[t], deg[t]))
            a, b, c3 = triangles[i]
            r = (a, b, c3) if a == last else (b, c3, a) if b == last else (c3, a, b)
            strip.append(last)
            # The new triangle's window starts at the repeated vertex.
            if (len(strip) - 1) % 2 == 0:
                strip.extend((r[1], r[2]))
            else:
                strip.extend((r[2], r[1]))
            mark(i)
        if out:
            out.append(0xFFFF)
        out.extend(strip)
    return out


def _decode_strip_triangles(indices):
    """Decode one material range exactly as import_now() does."""
    faces = []
    clockwise = True
    for ii in range(len(indices) - 2):
        tri = indices[ii:ii + 3]
        if 0xFFFF in tri:
            clockwise = True
            continue
        if tri[0] == tri[1] or tri[1] == tri[2] or tri[0] == tri[2]:
            clockwise = not clockwise
            continue
        faces.append(tuple(tri) if clockwise else (tri[0], tri[2], tri[1]))
        clockwise = not clockwise
    return faces


def _triangle_multiset(triangles):
    """Winding-preserving, order-independent identity of a triangle list."""
    return Counter(min((a, b, c), (b, c, a), (c, a, b)) for a, b, c in triangles)


def _stripify_triangles_best(triangles):
    """Encode triangles as one restart-delimited strip index list (no
    trailing restart), keeping the shortest of _stripify_triangles_swaps()
    and the older plain / degree-ordered _stripify_triangles() runs.
    """
    def flat(strips):
        out = []
        for s in strips:
            if out:
                out.append(0xFFFF)
            out.extend(s)
        return out

    candidates = [_stripify_triangles_swaps(triangles),
                  flat(_stripify_triangles(triangles))]
    n = len(triangles)
    if n > 1:
        edge_owner = {}
        degree = [0] * n
        for i, (u, v, w) in enumerate(triangles):
            for e in ((u, v), (v, w), (w, u)):
                key = frozenset(e)
                for other in edge_owner.get(key, ()):
                    degree[i] += 1
                    degree[other] += 1
                edge_owner.setdefault(key, []).append(i)
        by_degree = sorted(range(n), key=lambda i: degree[i])
        candidates.append(flat(_stripify_triangles(triangles, start_order=by_degree)))
    return min(candidates, key=len)


def _triangles_by_material(me):
    tris = {}
    for poly in me.polygons:
        verts = list(poly.vertices)
        if len(verts) < 3:
            continue
        m = int(poly.material_index)
        bucket = tris.setdefault(m, [])
        # Fan triangulation for n-gons. Blender's polygons are normally triangles
        # here, but this makes replacement meshes robust to n-gons.
        for i in range(1, len(verts) - 1):
            bucket.append((int(verts[0]), int(verts[i]), int(verts[i + 1])))
    return tris


def _build_new_ibuf(me, material_count, original_ranges=None):
    """Build one strip range per material.

    original_ranges optionally lists the source declaration's index list for
    each material, in slot order. A material whose triangles are unchanged
    (same vertex indices and winding, in any order) reuses its original
    indices verbatim, so an unedited mesh round-trips byte-identical; only
    edited materials are re-stripified (_stripify_triangles_best()).

    Each material range is drawn on its own and starts a fresh strip, so the
    ranges are packed back to back with no 0xFFFF between them - the same
    layout as the game's own files.

    Returns (raw bytes, [(start, count)] per material, index count,
    number of materials that reused their original indices).
    """
    bymat = _triangles_by_material(me)
    all_indices = []
    ranges = [(0, 0)] * max(1, material_count)
    reused = 0
    for m in range(max(1, material_count)):
        start = len(all_indices)
        tris = bymat.get(m, [])
        for a, b, c in tris:
            if max(a, b, c) >= 0xFFFF:
                raise ValueError("Mesh '%s' has more than 65534 vertices; DOA4 uses 16-bit indices" % me.name)
        orig = original_ranges[m] if original_ranges and m < len(original_ranges) else None
        if orig is not None and _triangle_multiset(_decode_strip_triangles(orig)) == _triangle_multiset(tris):
            all_indices.extend(orig)
            reused += 1
        else:
            # A block with no faces draws one degenerate triangle rather
            # than a zero-count range.
            all_indices.extend(_stripify_triangles_best(tris) or [0, 0, 0])
        ranges[m] = (start, len(all_indices) - start)
    raw = struct.pack('>%dH' % len(all_indices), *all_indices) if all_indices else b''
    return raw, ranges, len(all_indices), reused


def _decl_material_blocks(raw, objbase, decl_index):
    """Absolute offsets of the material blocks that draw this declaration,
    in the order import_now() turns them into Blender material slots."""
    mat_count = struct.unpack_from('>L', raw, objbase + 0x14)[0]
    mat_tab = struct.unpack_from('>L', raw, objbase + 0x20)[0]
    mat_offs = struct.unpack_from('>%dL' % mat_count, raw, objbase + mat_tab)
    return [
        objbase + mo for mo in mat_offs
        if struct.unpack_from('>L', raw, objbase + mo + 8)[0] == decl_index
    ]


def _patch_decl_material_ranges(raw, objbase, decl_index, ranges):
    matching_mb = _decl_material_blocks(raw, objbase, decl_index)

    if len(matching_mb) != len(ranges):
        # A mismatch here means the Blender material slot list no longer
        # lines up 1:1, in order, with this declaration's original TPR
        # materials (a slot was added/removed/reordered after import).
        # ranges[] was built from len(ob.data.materials), so silently
        # patching only the first min(len) entries would assign each
        # Blender material's triangle range to the WRONG original TPR
        # material. Fail loudly instead of writing a mismatched mapping.
        raise ValueError(
            "This declaration originally had %d material(s) but the mesh "
            "now has %d material slot(s); the exporter can't safely map "
            "slots to TPR materials when the count changed. Keep the "
            "original material slot count and order." %
            (len(matching_mb), len(ranges))
        )

    for mat_i, mb in enumerate(matching_mb):
        idx_start, idx_count = ranges[mat_i]
        struct.pack_into('>L', raw, mb + 0x10, idx_start)
        struct.pack_into('>L', raw, mb + 0x14, idx_count)


def _vertex_positions_changed(old_blob, new_blob, decl, tol=1e-5):
    """True when a re-encoded vertex buffer moved or added vertices (the
    exporter re-quantizes normals of unedited meshes; that alone must not
    rewrite a decl's copies)."""
    stride = int(decl['vsize'])
    if len(old_blob) != len(new_blob) or stride <= 0:
        return True
    pos = next(((o, d) for o, d, u, l, _p in decl['layers'] if u == 0x0 and l == 0), None)
    if pos is None or pos[1] != 0x2A23B9:
        return old_blob != new_blob
    n = len(old_blob) // stride
    if n == 0 or pos[0] + 12 > stride:
        return old_blob != new_blob

    def field(blob, o, nb):
        rows = np.frombuffer(blob, np.uint8, n * stride).reshape(n, stride)
        return rows[:, o:o + nb].copy().view('>f4').astype(np.float64)
    if np.abs(field(old_blob, pos[0], 12) - field(new_blob, pos[0], 12)).max() > tol:
        return True
    # UV edits too - the game draws the copies, so new UVs on an
    # unmoved mesh never showed (helAA's hair piece: 78 vertices)
    for o, d, u, _l, _p in decl['layers']:
        if u == 5 and d == D3D_FLOAT2 and o + 8 <= stride:
            if np.abs(field(old_blob, o, 8) - field(new_blob, o, 8)).max() > tol:
                return True
    return False


def _rewrite_mesh_slot(raw, xprbase, mdlbase, tmcloffs, ob,
                       source_vbuf_bytes, arm_obj, capacity_map,
                       allow_grow=False):
    """Rewrite one declaration from a Blender mesh. A buffer that doesn't fit
    its original span raises ValueError (nothing written), or with
    allow_grow is appended at the end of the file (_append_resource())."""
    meta = doa_export_props(ob)
    decl = _decl_info(
        raw, xprbase, mdlbase,
        int(meta['DOA_OBJECT_INDEX']),
        int(meta['DOA_DECL_INDEX'])
    )

    vtxoffs, idxoffs, vtx_resource_indices, idx_resource_indices = \
        _read_resource_data_offsets(raw, xprbase)

    vbuf_list_index = int(decl['vbuf_index'])
    ibuf_list_index = int(decl['ibuf_index'])
    if not (0 <= vbuf_list_index < len(vtxoffs)):
        raise ValueError("VBUF list index %d is out of range" % vbuf_list_index)
    if not (0 <= ibuf_list_index < len(idxoffs)):
        raise ValueError("IBUF list index %d is out of range" % ibuf_list_index)

    actual_vbuf_resource = vtx_resource_indices[vbuf_list_index]
    actual_ibuf_resource = idx_resource_indices[ibuf_list_index]
    print(
        "DOA4 slot mapping: VBUF list %d -> resource %d; "
        "IBUF list %d -> resource %d" %
        (vbuf_list_index, actual_vbuf_resource,
         ibuf_list_index, actual_ibuf_resource)
    )

    vbase = tmcloffs + vtxoffs[vbuf_list_index]
    old_vblob = bytes(
        raw[vbase:vbase + int(decl['vert_count']) * int(decl['vsize'])]
    )
    new_vblob = _build_new_vbuf(ob, arm_obj, old_vblob, decl)

    # The source declaration's own index list per material slot, so that
    # unedited materials keep their original strips (see _build_new_ibuf()).
    ibase = tmcloffs + idxoffs[ibuf_list_index]
    old_idx_count = int(decl['idx_count'])
    old_ibuf = bytes(raw[ibase:ibase + old_idx_count * 2])
    original_ranges = []
    original_spans = []
    for mb in _decl_material_blocks(raw, decl['objbase'], int(meta['DOA_DECL_INDEX'])):
        s, c = struct.unpack_from('>2L', raw, mb + 0x10)
        if s + c > old_idx_count:
            original_ranges = None
            break
        original_ranges.append(list(struct.unpack_from('>%dH' % c, raw, ibase + s * 2)))
        original_spans.append((s, c))

    new_ibuf, ranges, new_idx_count, reused = _build_new_ibuf(
        ob.data, len(ob.data.materials), original_ranges
    )
    # Every material reused its original strips in the original layout:
    # leave the IBUF bytes (and its padding) exactly as they were.
    ibuf_unchanged = (new_ibuf == old_ibuf and original_ranges is not None
                      and reused == len(original_ranges) == len(ranges))
    # The materials may use only part of the buffer - stage AQU
    # object 1 declares 65535 indices and draws 255; the rest is data no mesh
    # points at. Every material on its original strip at its original place
    # = unchanged, whatever lies around them.
    if (not ibuf_unchanged and original_ranges is not None
            and reused == len(original_ranges) == len(ranges)
            and [tuple(r) for r in ranges] == original_spans):
        ibuf_unchanged = True
        new_idx_count = old_idx_count

    # Game files declare every VBUF as align16(vertex bytes) + 2 (all 484
    # declarations of ayaAA/aya00-05); the extra 2 bytes may belong to the
    # next occupant, so only the aligned bytes are written.
    new_vblob_padded = bytes(new_vblob) + b'\0' * (
        ((len(new_vblob) + 0xF) & ~0xF) - len(new_vblob)
    )
    ibuf_padded_size = (len(new_ibuf) + 0xF) & ~0xF
    new_ibuf_padded = bytes(new_ibuf) + b'\0' * (
        ibuf_padded_size - len(new_ibuf)
    )

    # Check both buffers before writing either, so a slot that can't take
    # the new data is left completely untouched.
    vcap = capacity_map.get(actual_vbuf_resource, 0)
    icap = capacity_map.get(actual_ibuf_resource, 0)
    vok = len(new_vblob_padded) <= vcap
    iok = ibuf_unchanged or len(new_ibuf_padded) <= icap
    if (not vok or not iok) and not allow_grow:
        details = []
        if not vok:
            details.append(
                "VBUF %d needs 0x%X bytes but has 0x%X" %
                (actual_vbuf_resource, len(new_vblob_padded), vcap)
            )
        if not iok:
            details.append(
                "IBUF %d needs 0x%X bytes but has 0x%X" %
                (actual_ibuf_resource, len(new_ibuf_padded), icap)
            )
        raise ValueError(
            "Replacement exceeds the original in-file buffer allocation; "
            "the exporter will not grow the TPR. " + "; ".join(details)
        )

    # The decl's writable copies hold the same vertices in every
    # shipped file (aya00: equal to 1e-6); before, they kept the old mesh
    # (shipped copies differ from the base in float low bits, so they are
    # only refreshed when the base vertices really change)
    copy_resources = [vtx_resource_indices[vbuf_list_index + k]
                      for k in range(1, 1 + 2 * int(decl.get('extra', 0)))
                      if vbuf_list_index + k < len(vtx_resource_indices)]
    if copy_resources and not _vertex_positions_changed(old_vblob, bytes(new_vblob), decl):
        copy_resources = []
    if not allow_grow:
        short = [r for r in copy_resources if len(new_vblob_padded) > capacity_map.get(r, 0)]
        if short:
            raise ValueError(
                "Replacement exceeds the original in-file buffer allocation; the "
                "exporter will not grow the TPR. VBUF copies %s are too small" % short)
    for res in [actual_vbuf_resource] + copy_resources:
        if len(new_vblob_padded) <= capacity_map.get(res, 0):
            _write_resource_in_place(
                raw, res, new_vblob_padded,
                xprbase, tmcloffs, capacity_map,
                declared_size=len(new_vblob_padded) + 2
            )
        else:
            _append_resource(raw, res, new_vblob_padded,
                             xprbase, tmcloffs,
                             declared_size=len(new_vblob_padded) + 2)
    if ibuf_unchanged:
        pass
    elif iok:
        _write_resource_in_place(
            raw, actual_ibuf_resource, new_ibuf_padded,
            xprbase, tmcloffs, capacity_map
        )
    else:
        _append_resource(raw, actual_ibuf_resource, new_ibuf_padded,
                         xprbase, tmcloffs)

    # subbase+0x18 (prim_idx_count in _decl_info) is NOT an index count: it
    # is 0-3 in every declaration of ayaAA/aya00-05 (e.g. 1 for a 20092-index
    # IBUF). Writing IndexCount-2 there, as before v3.20.2, put garbage into
    # a field of unknown meaning, so it is left as shipped.
    struct.pack_into('>L', raw, decl['subbase'] + 0x0C, new_idx_count)
    struct.pack_into('>L', raw, decl['subbase'] + 0x14, len(ob.data.vertices))
    struct.pack_into(
        '>L', raw, decl['subbase'] + decl['data_size'], int(decl['vbuf_index'])
    )
    struct.pack_into(
        '>L', raw, decl['subbase'] + decl['data_size'] + 4, int(decl['vsize'])
    )
    _patch_decl_material_ranges(
        raw, decl['objbase'], int(meta['DOA_DECL_INDEX']), ranges
    )

    return {
        'object': int(meta['DOA_OBJECT_INDEX']),
        'decl': int(meta['DOA_DECL_INDEX']),
        'vertices': len(ob.data.vertices),
        'indices': new_idx_count,
        'vbuf_resource': actual_vbuf_resource,
        'ibuf_resource': actual_ibuf_resource,
        'vbuf_in_place': vok,
        'ibuf_in_place': iok,
        'grown': not (vok and iok),
        'ibuf_unchanged': ibuf_unchanged,
        'materials_reused': reused,
    }


def _zero_mesh_slot(raw, xprbase, mdlbase, ob_meta, tmcloffs=None):
    """Hide a declaration. Every material range is pointed at one degenerate
    triangle (0, 0, 0), so nothing is drawn but the game never gets a
    zero-count draw or a range indexing stale data. Vertex count and VBUF
    are left alone (index 0 stays valid)."""
    decl = _decl_info(raw, xprbase, mdlbase, int(ob_meta['DOA_OBJECT_INDEX']), int(ob_meta['DOA_DECL_INDEX']))
    if tmcloffs is None:
        tmcloffs = _find_model_bases(raw, xprbase)[1]
    _vt, idxoffs, _vr, _ir = _read_resource_data_offsets(raw, xprbase)
    ibase = tmcloffs + idxoffs[int(decl['ibuf_index'])]
    # The whole old index range is zeroed, not only the first three -
    # stage code draws some pieces with its own counts (NY's per-fighter pass:
    # objects 192 / 194, 9206 indices); a 3-index buffer gave it the next
    # buffer's data as indices (big black slabs on the ZMB port)
    n_old = max(3, int(decl['idx_count']))
    raw[ibase:ibase + 2 * n_old] = bytes(2 * n_old)
    struct.pack_into('>L', raw, decl['subbase'] + 0x0C, 3)
    # +0x18 is a 0-3 field of unknown meaning, not a count: left alone.
    for mb in _decl_material_blocks(raw, decl['objbase'], int(ob_meta['DOA_DECL_INDEX'])):
        struct.pack_into('>2L', raw, mb + 0x10, 0, 3)
    return {'object': int(ob_meta['DOA_OBJECT_INDEX']), 'decl': int(ob_meta['DOA_DECL_INDEX']), 'deleted': True}


def _shrink_hidden_slots(raw, xprbase, keys, locked):
    """Hidden declarations give their buffers back - 1 vertex, the
    one degenerate triangle (VBUF size = 16-aligned bytes | 2, IBUF 16
    bytes: the shipped size rule). The next pool repack drops the rest.
    Before, a full stage port kept all of the stage's original vertices in
    the file (KYN: 808,866 in 330 hidden pieces), and a re-import showed
    them. Pieces the game writes at run time (writable copies, .cat
    targets) and buffers another declaration shares are left alone.
    Returns the number shrunk."""
    mdlbase, tmcloffs = _find_model_bases(raw, xprbase)
    _vt, _it, vres, ires = _read_resource_data_offsets(raw, xprbase)
    users_v, users_i = Counter(), Counter()
    for k, ob, _blocks in _iter_blocks(raw, xprbase):
        dl = struct.unpack_from('>L', raw, ob + 0x28)[0]
        nd = struct.unpack_from('>L', raw, ob + dl + 0x14)[0] if dl else 0
        for d in range(nd):
            di = _decl_info(raw, xprbase, mdlbase, k, d)
            users_v[int(di['vbuf_index'])] += 1
            users_i[int(di['ibuf_index'])] += 1
            for e in range(2 * int(di['extra'])):
                users_v[int(di['vbuf_index']) + 1 + e] += 1

    def size_word(res):
        _t, off, size, _n = struct.unpack_from('>4s3L', raw, xprbase + 4 + res * 16)
        return xprbase + off + size - 4

    done = 0
    for key in sorted(set(tuple(k) for k in keys)):
        if key in locked:
            continue
        di = _decl_info(raw, xprbase, mdlbase, key[0], key[1])
        vi, ii = int(di['vbuf_index']), int(di['ibuf_index'])
        if di['extra'] or users_v[vi] != 1 or users_i[ii] != 1 or vi >= len(vres) or ii >= len(ires):
            continue
        if int(di['idx_count']) != 3 or int(di['vert_count']) <= 1:
            continue
        vw = size_word(vres[vi])
        vs = struct.unpack_from('>L', raw, vw)[0]
        struct.pack_into('>L', raw, vw, _align(int(di['vsize']), 16) | (vs & 3))
        # The index buffer keeps its size (all zero indices, see
        # _zero_mesh_slot): code that draws with its own count stays in it
        struct.pack_into('>L', raw, di['subbase'] + 0x14, 1)
        done += 1
    return done
