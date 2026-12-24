"""Shape keys and shape points, and writing them back into the .cat."""

import json
import os
import re as _re_mpp
import struct

import bpy
import numpy as np
from mathutils import Vector

from ..formats.bones import BONES_NAMES
from ..formats.cat import cat_slot_table
from ..formats.cat_morphs import _cat_pose_maps, parse_cat_mpv_mpp
from ..formats.vertex import _blender_to_game_axes
from ..physics.model_cat import _model_cat


_MPP_LABELS = {}       # v3.71.3: {(tag, b): readable name} of the model being exported


def _mpp_ids(me):
    """v3.59.0: {game id 'MPP_0x<tag>_b<n>': shape key name} of a mesh."""
    try:
        return dict(json.loads(me.get("DOA_MPP_NAMES", "{}")))
    except Exception:
        return {}


def _mpp_key(me, tag, b):
    """The shape key of morph tag, block b (b1 = rest) - readable or old name."""
    sk = me.shape_keys
    if sk is None:
        return None
    iid = "MPP_0x%X_b%d" % (tag, b)
    nm = _mpp_ids(me).get(iid)
    # A new mesh with the readable names (no name table of its own)
    lab = _MPP_LABELS.get((tag, b))
    kb = ((sk.key_blocks.get(nm) if nm else None) or sk.key_blocks.get(iid)
          or (sk.key_blocks.get(lab) if lab else None))
    if kb is None and lab and lab.startswith(("Left hand", "Right hand")):
        # A hand whose keys carry the other hand's names (kas02's
        # left hand: copied keys "Right hand - ...")
        other = ("Right hand" + lab[len("Left hand"):]) if lab.startswith("Left hand") else             ("Left hand" + lab[len("Right hand"):])
        kb = sk.key_blocks.get(other)
    return kb


def _mpp_of_key(me, name):
    """(tag, b) of a shape key name, or None."""
    for iid, nm in _mpp_ids(me).items():
        if nm == name:
            name = iid
            break
    m = _re_mpp.match(r"MPP_0x([0-9A-Fa-f]+)_b(\d+)$", name)
    if m:
        return (int(m.group(1), 16), int(m.group(2)))
    for t, lab in _MPP_LABELS.items():          # Readable name, any mesh
        if lab == name:
            return t
    return None


def _mpp_has(me, tag):
    sk = me.shape_keys
    if sk is None:
        return False
    for kb in sk.key_blocks:
        t = _mpp_of_key(me, kb.name)
        if t and t[0] == tag:
            return True
    # Hand keys named after the other hand
    return any(_mpp_key(me, tag, b) is not None for b in range(2, 4))


def _mpp_any(me):
    sk = me.shape_keys
    return sk is not None and any(_mpp_of_key(me, kb.name) for kb in sk.key_blocks)


def _mpp_labels(cat, model):
    """v3.59.0: {(tag, b): 'Eyes - Blink'} for the morphs of a .cat."""
    try:
        ents = parse_cat_mpv_mpp(cat)
    except Exception:
        return {}
    slot = {}
    try:
        for ents_t in ((cat_slot_table(cat) or {}).get("tiers") or []):
            for code, s_, o_, _set in ents_t:
                slot.setdefault(o_, s_)
    except Exception:
        pass
    try:
        pm = _cat_pose_maps(cat)
    except Exception:
        pm = {}
    head_like = len(model) >= 5 and model[3:5].isalpha() and model[3:5].isupper()
    out, heads, hands = {}, 0, 0
    for i, e in enumerate(ents):
        tag, E, o_ = int(e['tag_offset']), int(e['header']['E']), int(e['header']['C'])
        s_ = slot.get(o_)
        bone = BONES_NAMES[s_] if s_ is not None and s_ < len(BONES_NAMES) else None
        part = None
        if bone == "Head" or (bone is None and head_like):
            part = ("eyes", "mouth")[heads] if heads < 2 else None
            heads += 1
        elif bone in ("RightHand", "LeftHand"):
            part = bone
        elif bone is None and hands < 2:
            part = ("RightHand", "LeftHand")[hands]      # side 0 = first morph = right hand
            hands += 1
        for b in range(2, E + 1):
            key = b - 1
            if part in ("eyes", "mouth"):
                poses = sorted(p_ for p_, k in pm.get(part, {}).items() if k == key)
                words = []
                for p_ in poses:
                    if part == "eyes" and p_ == 1:
                        words.append("Blink")
                    elif part == "mouth" and p_ == 2:
                        words.append("Open")
                    elif part == "mouth" and 3 <= p_ < 100:
                        words.append("talk %d" % (p_ - 2))
                    else:
                        words.append("expression %d" % p_)
                if len(words) > 3:
                    words = words[:3] + ["..."]
                lab = "%s - %s" % (part.capitalize(), ", ".join(words) or "shape %d" % key)
            elif part:
                poses = sorted(p_ for p_, k in pm.get("hand", {}).items() if k == key)
                lab = "%s - %s" % ("Right hand" if part == "RightHand" else "Left hand",
                                   ("pose " + ", ".join(str(p_) for p_ in poses[:4])) if poses else "shape %d" % key)
            else:
                lab = "Morph %d - shape %d" % (i + 1, key)
            out[(tag, b)] = lab[:56]
    return out


def _mpp_name_keys(ob, labels):
    """Renames ob's morph shape keys to their labels; returns how many."""
    me = ob.data
    sk = me.shape_keys
    if sk is None or not labels:
        return 0
    ids, n = _mpp_ids(me), 0
    pairs = [(kb, _mpp_of_key(me, kb.name)) for kb in sk.key_blocks]
    used = {kb.name for kb in sk.key_blocks}
    for kb, t in pairs:
        if t is None or t not in labels:
            continue
        iid = "MPP_0x%X_b%d" % t
        want = labels[t]
        if kb.name != want:
            nm, j = want, 2
            while nm in used:
                nm = "%s (%d)" % (want, j)
                j += 1
            used.discard(kb.name)
            kb.name = nm
            used.add(kb.name)
            n += 1
        ids[iid] = kb.name
    me["DOA_MPP_NAMES"] = json.dumps(ids)
    return n


def _mpp_name_collection(col):
    """Names the morph shape keys of every mesh of a DOA model collection."""
    cat = _model_cat(col)
    if not cat or not os.path.isfile(cat):
        return 0
    model = str(col.get("DOA_CLEAN_NAME", "") or col.get("DOA_MODEL_NAME", "") or
                os.path.splitext(os.path.basename(str(col.get("DOA_TPR_FILE", ""))))[0])
    labels = _mpp_labels(cat, model)
    return sum(_mpp_name_keys(o, labels) for o in col.all_objects
               if o.type == 'MESH' and o.data.shape_keys is not None)


def _mpp_points_from_keys(entries, key, srcs, xfs, vsize, report):
    """Morph points of a replaced piece (key = (object, decl)) from
    its new mesh's shape keys "MPP_0x<tag>_b<n>" (the importer's names: b1
    is the rest pose = the Basis, b<n> target n - 1). Returns {tag: [(index
    words, [game-space position per target], [normal per target] or None)]}:
    one point per source vertex that some target moves, its words every
    exported copy of it (decl << 24 | byte offset)."""
    out = {}
    by_src = {}
    for ei, sv in enumerate(srcs):
        if isinstance(sv, tuple):
            by_src.setdefault(sv, []).append(ei)
    for e in entries:
        h = e['header']
        if int(h['C']) != key[0]:
            continue
        tag, E, D = e['tag_offset'], int(h['E']), int(h['D'])
        prefix = "MPP_0x%X_b" % tag
        pts = []
        cache = {}
        missing = set()
        for (obname, vi), eis in sorted(by_src.items()):
            if obname not in cache:
                ob = bpy.data.objects.get(obname)
                sk = ob.data.shape_keys if ob is not None and ob.type == 'MESH' else None
                cache[obname] = None
                if sk is None or not _mpp_has(ob.data, tag):
                    continue
                ref = sk.reference_key
                n = len(ref.data)
                arrs, nrms = [], []
                for t in range(E):
                    kb = ref if t == 0 else _mpp_key(ob.data, tag, t + 1)
                    if kb is None:
                        missing.add(t + 1)
                        kb = ref
                    a = np.empty(n * 3, dtype=np.float32)
                    kb.data.foreach_get("co", a)
                    arrs.append(a.reshape(-1, 3).astype(np.float64))
                    if D == 2:
                        try:
                            nrms.append(np.array(kb.normals_vertex_get(), dtype=np.float64).reshape(-1, 3))
                        except Exception:
                            nrms.append(None)
                cache[obname] = (arrs, nrms, xfs.get(obname))
            got = cache[obname]
            if got is None:
                continue
            arrs, nrms, xf = got
            if vi >= len(arrs[0]):
                continue
            pos = []
            for a in arrs:
                co = Vector(a[vi])
                if xf is not None:
                    co = xf[0] @ co
                pos.append(tuple(_blender_to_game_axes(co.x, co.y, co.z)))
            if max(max(abs(pos[t][c] - pos[0][c]) for c in range(3)) for t in range(E)) < 1e-6:
                continue
            nr = None
            if D == 2:
                nr = []
                for t in range(E):
                    nv = Vector(nrms[t][vi]) if nrms and nrms[t] is not None else Vector((0.0, 0.0, 1.0))
                    if xf is not None:
                        nv = xf[1] @ nv
                    nv = nv.normalized() if nv.length > 1e-9 else Vector((0.0, 0.0, 1.0))
                    nr.append(tuple(_blender_to_game_axes(nv.x, nv.y, nv.z)))
            pts.append(([(key[1] << 24) | (ei * vsize) for ei in eis], pos, nr))
        if missing and pts:
            report['warnings'].append("morph 0x%X: no shape key %s on the new mesh - those targets are its rest "
                                      "shape" % (tag, ", ".join(prefix + str(m) for m in sorted(missing))))
        out[tag] = pts
    return out


def _mpp_points_object(entries, obj, cands, xfs, fixed_pos, report, tol=2e-5, fixed_names=None):
    """The morph points of one object from the shape keys, over ALL its
    exported declarations at once. cands: {(obj, decl): (srcs, game-space
    positions (n, 3), vsize)} of the declarations written now. One point per
    position a shape key moves; its index words are EVERY exported vertex of
    the object at that rest position - the copies a face split into another
    declaration got (AODLARA tin01: the normal-mapped half of the face went to
    decl 2 and stayed behind: torn triangles) and the vertices of other meshes
    welded there (the neck of tin01-Hips* under the face). fixed_pos: positions
    of vertices this morph cannot write (other objects of the same tier, the
    object's unwritten declarations): a point there keeps its rest position in
    every target, so the seam never opens. Returns {tag: [(words, positions,
    normals)]}."""
    from mathutils.kdtree import KDTree
    keys = sorted(k for k in cands if k[0] == obj)
    if not keys:
        return {}
    copies = []
    for k in keys:
        srcs, P, vsize = cands[k]
        for ei in range(len(P)):
            copies.append((k[1], ei, vsize, P[ei], srcs[ei] if ei < len(srcs) else None))
    kd = KDTree(len(copies))
    for i, c in enumerate(copies):
        kd.insert(Vector(c[3]), i)
    kd.balance()
    kf = None
    if fixed_pos is not None and len(fixed_pos):
        kf = KDTree(len(fixed_pos))
        for i, p in enumerate(fixed_pos):
            kf.insert(Vector(p), i)
        kf.balance()
    # the source vertices that reach this object, per mesh
    src_vs = {}
    for k in keys:
        for sv in cands[k][0]:
            if isinstance(sv, tuple):
                src_vs.setdefault(sv[0], set()).add(sv[1])
    out = {}
    for e in entries:
        h = e['header']
        if int(h['C']) != obj:
            continue
        tag, E, D = e['tag_offset'], int(h['E']), int(h['D'])
        cand_pts, missing = [], set()
        for obname in sorted(src_vs):
            ob = bpy.data.objects.get(obname)
            sk = ob.data.shape_keys if ob is not None and ob.type == 'MESH' else None
            if sk is None or not _mpp_has(ob.data, tag):
                continue
            ref = sk.reference_key
            n = len(ref.data)
            arrs, nrms = [], []
            for t in range(E):
                kb = ref if t == 0 else _mpp_key(ob.data, tag, t + 1)
                if kb is None:
                    missing.add(t + 1)
                    kb = ref
                a = np.empty(n * 3, dtype=np.float32)
                kb.data.foreach_get("co", a)
                arrs.append(a.reshape(-1, 3).astype(np.float64))
                if D == 2:
                    try:
                        nrms.append(np.array(kb.normals_vertex_get(), dtype=np.float64).reshape(-1, 3))
                    except Exception:
                        nrms.append(None)
            xf = xfs.get(obname)
            for vi in sorted(src_vs[obname]):
                if vi >= n:
                    continue
                pos = []
                for a in arrs:
                    co = Vector(a[vi])
                    if xf is not None:
                        co = xf[0] @ co
                    pos.append(tuple(_blender_to_game_axes(co.x, co.y, co.z)))
                mv = max(max(abs(pos[t][c] - pos[0][c]) for c in range(3)) for t in range(E))
                if mv < 1e-6:
                    continue
                nr = None
                if D == 2:
                    nr = []
                    for t in range(E):
                        nv = Vector(nrms[t][vi]) if nrms and nrms[t] is not None else Vector((0.0, 0.0, 1.0))
                        if xf is not None:
                            nv = xf[1] @ nv
                        nv = nv.normalized() if nv.length > 1e-9 else Vector((0.0, 0.0, 1.0))
                        nr.append(tuple(_blender_to_game_axes(nv.x, nv.y, nv.z)))
                cand_pts.append((mv, pos, nr, (obname, vi)))
        # biggest movement first: where two keyed vertices share a spot the one that moves most leads
        cand_pts.sort(key=lambda c: -c[0])
        taken, pts, held, held_at = set(), [], 0, set()
        # A copy of another keyed vertex at the same spot is that vertex's
        # (Emi: three mouth cards hidden at one spot - the talk card took all
        # three and the expression cards never showed)
        keyed = {c[3] for c in cand_pts}
        for _mv, pos, nr, own in cand_pts:
            words = []
            for _co, i, _d in kd.find_range(Vector(pos[0]), tol):
                if i in taken:
                    continue
                _src = copies[i][4]
                if isinstance(_src, tuple) and _src in keyed and _src != own:
                    continue
                taken.add(i)
                dc, ei, vsize, _p, _s = copies[i]
                words.append((dc << 24) | (ei * vsize))
            if not words:
                continue
            _fr = kf.find_range(Vector(pos[0]), tol) if kf is not None else []
            if _fr:
                if fixed_names is not None:
                    held_at.update(fixed_names[i_] for _c, i_, _d in _fr)
                pos = [pos[0]] * E                      # on a seam with what the morph cannot move
                nr = [nr[0]] * E if nr else nr
                held += 1
            pts.append((sorted(words), pos, nr))
        if missing and pts:
            report['warnings'].append("morph 0x%X: no shape key %s on the new mesh - those targets are its rest "
                                      "shape" % (tag, ", ".join("MPP_0x%X_b%d" % (tag, m) for m in sorted(missing))))
        if held:
            report['warnings'].append("morph 0x%X (object %d): %d points on a seam with a piece this morph cannot "
                                      "move are held still in every shape, so no gap opens there%s" % (
                                          tag, obj, held, (" (" + ", ".join(sorted(held_at)) + ")") if held_at else ""))
        out[tag] = pts
    return out


def _rewrite_mpv(cat, orig_cat, replaced, new_points, report):
    """Rebuild the MPP morph entries (MPV chunk, header +0xC) for
    pieces replaced by new meshes. replaced: {object: {decls}} whose old
    points are dropped; new_points: {original tag offset: [(words, positions,
    normals)]} appended. Entry layout (binder 82374E98, appliers 82374FA0 /
    82375330): 'MPP', A, B, C object, D (2: + normals), E targets, +0x18 the
    index list's and the E targets' offsets; the list is decl << 24 | byte
    offset per vertex, bit 31 starting the next point (not on the first),
    0xFFFFFFFF ending it; each target holds 3 floats per point (6 with
    normals), absolute positions written straight into the vertex copies.
    Untouched entries stay byte for byte; the chunk keeps its size modulo
    0x100 (the cloth chunk after it moves, header +0x14 follows)."""
    d = bytes(cat)
    if d[:4] != b"CAT\0":
        return cat, 0
    u = lambda b, o: struct.unpack_from('>L', b, o)[0]
    mpv, o_mpv = u(d, 0xC), u(orig_cat, 0xC)
    if not mpv or d[mpv:mpv + 4] != b"MPV\0" or bytes(orig_cat[o_mpv:o_mpv + 4]) != b"MPV\0":
        return cat, 0
    cnt = u(d, mpv + 0x20)
    if cnt != u(orig_cat, o_mpv + 0x20):
        return cat, 0
    ptrs = [u(d, mpv + 0x24 + 4 * i) for i in range(cnt)]
    otags = [o_mpv + u(orig_cat, o_mpv + 0x24 + 4 * i) for i in range(cnt)]
    cloth = u(d, 0x14)
    end = cloth if cloth > mpv else len(d)
    live = [p for p in ptrs if p]
    head_len = min(live) if live else ((0x24 + 4 * cnt + 15) & ~15)
    pad16 = lambda b: b + b"\0" * (-len(b) % 16)
    out_entries, new_ptrs, changed = [], [], 0
    pos = head_len
    for i, p in enumerate(ptrs):
        if not p:
            new_ptrs.append(0)
            continue
        t = mpv + p
        A, B, C, D, E = struct.unpack_from('>5L', d, t + 4)
        offs = struct.unpack_from('>%dL' % (E + 1), d, t + 0x18)
        nxt = sorted([mpv + q for q in ptrs if q and mpv + q > t] + [end])[0]
        old = d[t:nxt]
        rep_decls = replaced.get(C, set())
        add = new_points.get(otags[i], [])
        if not rep_decls and not add:
            out_entries.append(old)
            new_ptrs.append(pos)
            pos += len(old)
            continue
        stride = 24 if D == 2 else 12
        words, q = [], t + offs[0]
        while True:
            w = u(d, q)
            if w == 0xFFFFFFFF:
                break
            words.append(w)
            q += 4
        groups, cur = [], []
        for w in words:
            if w >> 31 and cur:
                groups.append(cur)
                cur = []
            cur.append(w & 0x7FFFFFFF)
        if cur:
            groups.append(cur)
        pts = []
        for gi, g in enumerate(groups):
            keep = [w for w in g if ((w >> 24) & 0x7F) not in rep_decls]
            if keep:
                pts.append((keep, [d[t + offs[1 + k] + gi * stride:t + offs[1 + k] + (gi + 1) * stride]
                                   for k in range(E)]))
        kept = len(pts)
        have = {w for wl, _b in pts for w in wl}
        add = [(wl, poss, nrs) for wl, poss, nrs in add if not any(w in have for w in wl)]
        if not rep_decls and not add:
            out_entries.append(old)          # nothing new: byte for byte
            new_ptrs.append(pos)
            pos += len(old)
            continue
        for wl, poss, nrs in add:
            blobs = []
            for k in range(E):
                b = struct.pack('>3f', *poss[k])
                if stride == 24:
                    b += struct.pack('>3f', *(nrs[k] if nrs else (0.0, 0.0, 1.0)))
                blobs.append(b)
            pts.append((list(wl), blobs))
        lst = []
        for k, (wl, _b) in enumerate(pts):
            for j, w in enumerate(wl):
                lst.append(w | (0x80000000 if j == 0 and k > 0 else 0))
        idx = pad16(struct.pack('>%dL' % (len(lst) + 1), *(lst + [0xFFFFFFFF])))
        tblocks = [pad16(b"".join(bl[k] for _w, bl in pts)) for k in range(E)]
        hdr_len = (0x18 + 4 * (E + 1) + 15) & ~15
        tab, at = [hdr_len], hdr_len + len(idx)
        for tb in tblocks:
            tab.append(at)
            at += len(tb)
        ent = bytearray(hdr_len)
        ent[0:4] = b"MPP\0"
        struct.pack_into('>5L', ent, 4, A, 0, C, D, E)
        struct.pack_into('>%dL' % (E + 1), ent, 0x18, *tab)
        ent = bytes(ent) + idx + b"".join(tblocks)
        out_entries.append(ent)
        new_ptrs.append(pos)
        pos += len(ent)
        changed += 1
        if i == 4:
            report['_bust_points'] = len(pts)       # slot 5: the bust jiggle (823733E8)
        report['warnings'].append("morph 0x%X (object %d): %d points kept, %d new (shape keys / bust weights)%s"
                                  % (otags[i], C, kept, len(add),
                                     (" - rebuilt declarations %s" % sorted(rep_decls)) if rep_decls else ""))
    if not changed:
        return cat, 0
    head = bytearray(d[mpv:mpv + head_len])
    for i, np_ in enumerate(new_ptrs):
        struct.pack_into('>L', head, 0x24 + 4 * i, np_)
    chunk = bytes(head) + b"".join(out_entries)
    delta = len(chunk) - (end - mpv)
    if delta % 0x100:
        chunk += b"\0" * (0x100 - delta % 0x100)
        delta = len(chunk) - (end - mpv)
    out = bytearray(d[:mpv] + chunk + d[end:])
    if cloth > mpv:
        struct.pack_into('>L', out, 0x14, cloth + delta)
    return bytes(out), changed
