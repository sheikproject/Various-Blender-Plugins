"""Changing the physics records of a .cat when vertices or pieces changed."""

import struct

import numpy as np

from ..formats.cat_physics import (
    parse_cat_object_chains, parse_cat_pendulums, parse_cat_point_rings, parse_cat_sheets)
from ..formats.resources import _align, _decl_info, _find_model_bases, _read_resource_data_offsets
from ..importing.physics_nodes import _rigid_fit
from .chain_bones import _newchain_joint_map
from .chain_presets import NEWCHAIN_BASE
from .cloth import _cloth_copy_first, _cloth_node_bones, _cloth_pin_segments, _seg_dist
from .cloth_format import CLOTH_COPY_BASE, CLOTH_PART_GROUP, CLOTH_PIN_GROUP, CLOTH_SID_BASE, _CLOTH_COPY_PTS


def _cloth_twins(me, part):
    """The inside layer of a double-sided cloth: vertices outside
    `part` (vertex indices) used only by faces lying wholly on the cloth's own
    points. hel07's dress panels: only the outside was marked, the inside then
    counted as the rigid body the cloth is sewn to - all 28 nodes pinned."""
    part = set(part)
    key = lambda i: tuple(round(c, 5) for c in me.vertices[i].co)
    spots = {key(i) for i in part}
    cand = {v.index for v in me.vertices if v.index not in part and key(v.index) in spots}
    on = part | cand
    for p in me.polygons:
        vs = p.vertices
        if not all(v in on for v in vs):
            cand.difference_update(vs)
    used = {v for p in me.polygons for v in p.vertices}
    return cand & used


def _swing_ids(me, ob, arm_obj):
    """Per vertex of an (evaluated) mesh: chain * 256 + joint of the swing
    bone ("<model>_swingNN_JJ", DOA_SWING_CHAIN / _JOINT) it is weighted to
    most, when that weight is at least half; else -1."""
    out = [-1] * len(me.vertices)
    cn = ob.get("DOA_CLOTH") if ob is not None else None
    if cn is not None and int(cn) > 0:
        # A mesh made cloth: every vertex is a cloth node (bit 0:
        # pinned, vertex group DOA_CLOTH_PIN); chain weights do not count
        pg = ob.vertex_groups.get(CLOTH_PIN_GROUP)
        part = ob.vertex_groups.get(CLOTH_PART_GROUP)      # Only part of the mesh
        base_ = CLOTH_SID_BASE | (int(cn) & 0xFFFF) << 8
        segs = _cloth_pin_segments(ob, arm_obj) if arm_obj is not None else []
        # The cloth's seam with the mesh's rigid part is always pinned -
        # a cloth vertex joined by an edge to (or lying on) a vertex that is not
        # cloth. AODLARA tin01-Chest*: 3 of the jacket flaps' 17 seam vertices were
        # in DOA_CLOTH_PIN; in game the flaps tore off the jacket and fell 18 cm
        attach = set()
        if part is not None:
            inpart = {v.index for v in me.vertices
                      if any(g.group == part.index and g.weight >= 0.5 for g in v.groups)}
            inpart |= _cloth_twins(me, inpart)      # v3.90.24
            for e in me.edges:
                a_, b_ = e.vertices
                if (a_ in inpart) != (b_ in inpart):
                    attach.add(a_ if a_ in inpart else b_)
            rigid = {}
            for v in me.vertices:
                if v.index not in inpart:
                    rigid.setdefault((round(v.co.x, 5), round(v.co.y, 5), round(v.co.z, 5)), True)
            for i in inpart:
                c_ = me.vertices[i].co
                if (round(c_.x, 5), round(c_.y, 5), round(c_.z, 5)) in rigid:
                    attach.add(i)
        for v in me.vertices:
            if part is not None and v.index not in inpart:
                continue
            pin = (pg is not None and any(g.group == pg.index and g.weight >= 0.5 for g in v.groups)) or v.index in attach
            par = 0
            if pin and len(segs) > 1:
                w_ = ob.matrix_world @ v.co
                par = 2 if _seg_dist(w_, segs[1][1], segs[1][2]) < _seg_dist(w_, segs[0][1], segs[0][2]) else 0
            out[v.index] = base_ | (1 if pin else 0) | par
        # Only part of the mesh is cloth (DOA_CLOTH_PART) - the rest
        # keeps its chain weights (KAS01_DOAD: the sleeve and sword-cord chains
        # in the skirt's mesh were dropped, "no exported vertex is weighted")
        if part is None:
            return out
    if arm_obj is None or not ob.vertex_groups:
        return out
    # Copies of shipped cloth (vertices on its node bones that are
    # not the piece's own) - cloth numbers from _cloth_objects' slot
    if ob.get("_DOA_CLOTH_COPY_SLOT") is not None:
        nodes = _cloth_node_bones(arm_obj)
        names = {vg.index: vg.name for vg in ob.vertex_groups if vg.name in nodes}
        first = _cloth_copy_first(ob)
        slot = int(ob["_DOA_CLOTH_COPY_SLOT"])
        for v in me.vertices:
            if v.index < first:
                continue
            g = max(v.groups, key=lambda g: g.weight, default=None)
            if g is not None and g.group in names and g.weight >= 0.5:
                pc_, _nd, fixed, _pn = nodes[names[g.group]]
                _cn = CLOTH_COPY_BASE + slot * 32 + (pc_ & 31)
                out[v.index] = CLOTH_SID_BASE | (_cn << 8) | (1 if fixed else 0)
                # Where this copy vertex is and which original node it copies
                _w = ob.matrix_world @ v.co
                _CLOTH_COPY_PTS.setdefault(_cn, {})[(round(_w.x, 4), round(_w.y, 4), round(_w.z, 4))] = int(_nd)
    gid = {}
    ncmap = _newchain_joint_map(arm_obj)
    for vg in ob.vertex_groups:
        b = arm_obj.data.bones.get(vg.name)
        if b is not None and b.get("DOA_SWING_CHAIN") is not None and b.get("DOA_SWING_JOINT") is not None:
            gid[vg.index] = int(b["DOA_SWING_CHAIN"]) * 256 + int(b["DOA_SWING_JOINT"])
        # Chains made in Blender (DOA_NEWCHAIN)
        if b is not None and b.name in ncmap:
            gid[vg.index] = (NEWCHAIN_BASE + ncmap[b.name][0]) * 256 + ncmap[b.name][1]
        # Type 2 sheet / type 5 ring nodes (_phys_id)
        for kind, label in ((0, "SHEET"), (1, "RING")):
            if b is not None and b.get("DOA_%s_RECORD" % label) is not None and b.get("DOA_%s_NODE" % label) is not None:
                gid[vg.index] = _phys_id(kind, int(b["DOA_%s_RECORD" % label]), int(b["DOA_%s_NODE" % label]))
    if not gid:
        return out
    for v in me.vertices:
        if out[v.index] >= CLOTH_SID_BASE:
            continue                            # A copied cloth's vertex
        best, bw = -1, 0.5
        nc, ncw = {}, {}
        for g in v.groups:
            if g.group in gid and g.weight >= bw:
                best, bw = gid[g.group], g.weight
            if g.group in gid and NEWCHAIN_BASE * 256 <= gid[g.group] < 0x40000000:
                c_ = gid[g.group] >> 8
                nc[c_] = nc.get(c_, 0.0) + g.weight
                if g.weight > ncw.get(c_, (0.0, -1))[0]:
                    ncw[c_] = (g.weight, gid[g.group])
        if best < 0 and nc:
            # Spread over a chain made in Blender: its strongest joint
            c_ = max(nc, key=nc.get)
            if nc[c_] >= 0.5:
                best = ncw[c_][1]
        if best >= 0 or out[v.index] < 0:      # Keep a copied cloth's id
            out[v.index] = best
    return out


def _phys_id(kind, record, node):
    """Vertex id of a type 2 sheet (kind 0) / type 5 ring (kind 1) node, next
    to the swing ids (chain * 256 + joint) in the same int attribute."""
    return 0x40000000 | (kind << 29) | ((record >> 4) & 0x3FFFF) << 10 | (node & 0x3FF)


def _phys_id_split(sid):
    if sid < 0 or not sid & 0x40000000:
        return None
    return (sid >> 29) & 1, ((sid >> 10) & 0x3FFFF) << 4, sid & 0x3FF


def _shortest_arc_y(y):
    """Rotation taking +y to the unit vector y by the shortest arc."""
    c = float(y[1])
    v = np.array([y[2], 0.0, -y[0]])            # (0, 1, 0) x y
    if c < -0.999999:
        return np.diag([1.0, -1.0, -1.0])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1.0 + c)


# Vertices added to cloth sheets and rings get entries in the .cat's lists, so
# they move too. The new lists have to be inside the swing section: put after
# the end of the file they crash the game (_cat_lists_into_swing).
NODE_PHYSICS_REWRITE = True


def _cat_lists_into_swing(orig, new, report):
    """Physics lists the rewrites appended after the end of the
    .cat go inside the swing section instead, right before MPV, with MPV and
    the cloth chunk moved down by a multiple of 0x100 (both use offsets from
    their own start; header +0xC / +0x14 follow). Console: kas00 with the
    sheet lists at the file end crashed ("crash test B"), the same bytes
    appended with nothing pointing at them did not ("crash test C"); every
    shipped .cat keeps its lists inside the swing section. The game reads
    the same data either way (emulator: identical vertex writes)."""
    L0 = len(orig)
    if len(new) <= L0 or new[:4] != b"CAT\0":
        return new
    u = lambda b, x: struct.unpack_from('>L', b, x)[0]
    base, mpv, cloth = u(new, 8), u(new, 0xC), u(new, 0x14)
    if not base or not mpv or u(orig, 0xC) != mpv or mpv <= base:
        return new
    d = bytearray(new)
    app = bytes(d[L0:])
    n = (len(app) + 0xFF) & ~0xFF
    moved = 0
    for x in range(0x18, mpv, 4):
        if x + 4 <= L0 and u(orig, x) != u(d, x):
            a = base + u(d, x)
            if L0 <= a < len(d):
                struct.pack_into('>L', d, x, mpv + (a - L0) - base)
                moved += 1
    if not moved:
        return new
    out = bytearray(d[:mpv]) + app + b'\0' * (n - len(app)) + bytearray(d[mpv:L0])
    struct.pack_into('>L', out, 0xC, mpv + n)
    if cloth and cloth >= mpv:
        struct.pack_into('>L', out, 0x14, cloth + n)
    report['cat_lists_in_swing'] = moved
    return bytes(out)


# ---------------------------------------------------------------------------
# New swing chains made in Blender ("normal physics")
# ---------------------------------------------------------------------------
# Pointer fields of each .cat swing record type, as offsets from the swing
# list start - the game's binder 823460B0 turns exactly these into pointers
# (82346148 per type; 823467E8 = a sub-list of 5 pointers at +4..+0x14).
# Type -2 entries are records of the type before them. Checked by running
# the game's own setup (82355340 + 823550C8) in the emulator on every
# shipped .cat with 0x100 bytes inserted at the end of the swing list: the
# physics block and the bound data match the original word for word.
_SWING_PTR_FIELDS = {
    1: (0x48, 0x4C, 0x50, 0x54, 0x58, 0x5C, 0x60),
    2: tuple(range(0x38, 0x60, 4)),
    4: tuple(range(0x38, 0x64, 4)),
    5: (0x1C, 0x20, 0x24, 0x28, 0x2C, 0x30),
    7: (0x04, 0x08, 0x0C, 0x10, 0x14, 0x18),
    12: (0x40,),
    15: (0x68, 0x6C, 0x70, 0x74),
    16: tuple(range(0x38, 0x60, 4)) + (0x64,),
    -5: (0x04,),
    -6: (0x08,),
}
_SWING_SUB = {1: 0x5C, 2: 0x50, 4: 0x50, 5: 0x28, 16: 0x50, -5: 0x04}


def _swing_pointer_slots(d):
    """(swing list start, {file offset of every word the game binds as an
    offset from the list start})."""
    u = lambda o: struct.unpack_from('>L', d, o)[0]
    base = u(8) if len(d) >= 0x18 else 0
    slots = set()
    if not base or base >= len(d):
        return 0, slots

    def sub(off):
        if off and off != 0xFFFFFFFF:
            for k in (4, 8, 0xC, 0x10, 0x14):
                slots.add(base + off + k)
    p, last = base, None
    while p + 8 <= len(d) and d[p] != 0xFF:
        t = d[p] - 256 if d[p] >= 0x80 else d[p]
        off = u(p + 4)
        if t == -2:
            if off == 0xFFFFFFFF:
                p += 8
                continue
            t = last
        else:
            last = t
        if off and off != 0xFFFFFFFF:
            slots.add(p + 4)
            r = base + off
            for f in _SWING_PTR_FIELDS.get(t, ()):
                slots.add(r + f)
            if t in _SWING_SUB:
                sub(u(r + _SWING_SUB[t]))
            if t == 1 and u(r + 0x60):
                a = base + u(r + 0x60)
                for k in range(0, 0x14, 4):
                    slots.add(a + k)
                sub(u(a + 0x10))
            if t == 16 and u(r + 0x60):
                q = base + u(r + 0x60)
                while q < len(d) and d[q] != 0xFF:
                    if d[q] in (0, 2):
                        slots.add(q + 0xC)
                    q += 0x10
        p += 8
    return base, slots


def _deleted_physics_entries(cat, cat_path, arm_obj):
    """Positions in the .cat's physics list of records whose bones
    the user deleted from the armature (swing chains, type 15 chains, object
    chains, cloth sheets) - kat_meshes_separated: 759 deleted bones and all
    their physics came back in game. Only when the armature shows physics
    is handled in Blender (a record bone or a chain made in Blender)."""
    if arm_obj is None:
        return set()
    keep = set()
    handled = False
    for b in arm_obj.data.bones:
        for k in ("DOA_SWING_CAT_RECORD", "DOA_SWING15_RECORD", "DOA_OBJ_CHAIN_RECORD", "DOA_SHEET_RECORD"):
            if b.get(k) is not None:
                keep.add(int(b[k]))
                handled = True
        if b.get("DOA_NEWCHAIN") is not None:
            handled = True
    if not handled and any("DOA_HIELAY_INDEX" in b for b in arm_obj.data.bones):
        # Every physics bone deleted - the importer makes them for
        # every chain / sheet whenever it builds the skeleton (tin03: all 783
        # swing bones deleted and all the swing physics still exported)
        handled = True
    if not handled:
        return set()
    made = set()
    try:
        for kind in (1, 15):
            made |= {int(ch['record']) for ch in parse_cat_pendulums(None, data=cat, kind_wanted=kind)}
    except Exception:
        pass
    try:
        made |= {int(ch['record']) for ch in parse_cat_object_chains(cat_path)}
    except Exception:
        pass
    try:
        made |= {int(sh['record']) for sh in parse_cat_sheets(None, data=cat)}
    except Exception:
        pass
    base = struct.unpack_from('>L', cat, 8)[0]
    out, p, i = set(), base, 0
    while base and p + 8 <= len(cat) and cat[p] != 0xFF:
        addr = base + struct.unpack_from('>L', cat, p + 4)[0]
        if addr in made and addr not in keep:
            out.add(i)
        p += 8
        i += 1
    return out


def _drop_physics_entries(cat, positions):
    """Remove list entries (by position; entries added later sit after the
    original ones) - the records stay in the file, unused."""
    if not positions:
        return cat
    d = bytearray(cat)
    base = struct.unpack_from('>L', d, 8)[0]
    ents, p = [], base
    while p + 8 <= len(d) and d[p] != 0xFF:
        ents.append(bytes(d[p:p + 8]))
        p += 8
    kept = [e for i, e in enumerate(ents) if i not in positions]
    blob = b''.join(kept) + bytes([0xFF]) + bytes(7)
    d[base:base + len(blob)] = blob
    d[base + len(blob):p + 8] = bytes(p + 8 - base - len(blob))
    return bytes(d)


def _cat_insert_swing(d, at, n):
    """Insert n zero bytes (a multiple of 0x100: the MPV and cloth chunks
    behind keep their alignment) at file offset `at`, inside or at the end
    of the swing section; every swing pointer, the MPV / cloth offsets
    (header +0xC / +0x14) and the swing start (+8) that lie at or past it
    move along."""
    d = bytearray(d)
    u = lambda o: struct.unpack_from('>L', d, o)[0]
    base, slots = _swing_pointer_slots(d)
    for a in slots:
        v = u(a)
        if v and v != 0xFFFFFFFF and base + v >= at:
            struct.pack_into('>L', d, a, v + n)
    for h in (8, 0xC, 0x14):
        v = u(h)
        if v and v >= at:
            struct.pack_into('>L', d, h, v + n)
    return bytes(d[:at]) + bytes(n) + bytes(d[at:])


def _rewrite_node_physics(cat, orig_raw, raw, xprbase, swing_out, report):
    """Vertices added to a type 2 sheet (skirts, trousers, coats)
    or a type 5 ring (aya00's leg physics) - weighted to its
    "<model>_sheetSS_*" / "_ringRR_PP" bones - get entries of their own:
    the game writes node + node frame * offset into one word group per
    entry of a node's 999-ended offset list (8233B8B8 / 82343DB8). Before,
    such vertices were left out and did not move (kas00's added skirt).
    Each new vertex goes into its node's list with the offset of the
    nearest original vertex of that node plus its distance from it, turned
    into the node's frame: exact for a copy in place, close for one moved
    a little. The node frame: the rigid fit of the node's own vertices (3
    or more), else the game's rule for these sheets (emulator, kas00: the
    shortest turn from +y to the strand going up, the strand's last node
    without a frame) through the node positions the file's vertices give.
    Sheets that write node positions directly (no offset list) cannot carry
    extra vertices: a warning. The original entries stay as they are; the
    new lists are appended to the .cat. Returns (cat, records rewritten)."""
    mine = {}
    for key, lst in swing_out.items():
        for vi, sid in lst:
            sp = _phys_id_split(sid)
            if sp is not None:
                mine.setdefault((sp[0], sp[1]), []).append((key, vi, sp[2]))
    if not mine:
        return cat, 0
    if not NODE_PHYSICS_REWRITE:
        return cat, 0
    cat = bytearray(cat)
    base = struct.unpack_from('>L', cat, 8)[0]
    o_mdl = _find_model_bases(bytearray(orig_raw), xprbase)
    n_mdl = _find_model_bases(bytearray(raw), xprbase)
    o_vt = _read_resource_data_offsets(bytearray(orig_raw), xprbase)[0]
    n_vt = _read_resource_data_offsets(bytearray(raw), xprbase)[0]
    caches = ({}, {})

    def buf(which, obj, decl):
        data, mdl, vt = (orig_raw, o_mdl, o_vt) if which == 0 else (raw, n_mdl, n_vt)
        c = caches[which]
        if (obj, decl) not in c:
            di = _decl_info(data, xprbase, mdl[0], obj, decl)
            c[(obj, decl)] = (mdl[1] + vt[int(di['vbuf_index'])], int(di['vsize']))
        return c[(obj, decl)]

    def pos(which, obj, decl, off):
        vb, _vs = buf(which, obj, decl)
        return np.array(struct.unpack_from('>3f', orig_raw if which == 0 else raw, vb + off), dtype=np.float64)

    done = 0
    recs = {(0, r['record']): r for r in parse_cat_sheets(None, data=cat)}
    recs.update({(1, r['record']): r for r in parse_cat_point_rings(None, data=cat)})
    for (kind, rec), items in sorted(mine.items()):
        rc = recs.get((kind, rec))
        if rc is None:
            continue
        obj = int(rc['object'])
        label = ("sheet", "ring")[kind]
        nodes = rc['nodes']
        orig_set = set()
        for nd in nodes:
            for _e, g in nd:
                for w in g:
                    d = (w >> 24) & 0x7F
                    try:
                        orig_set.add((d, (w & 0xFFFFFE) // buf(0, obj, d)[1]))
                    except Exception:
                        pass
        new = [(key[1], vi, n) for key, vi, n in items if key[0] == obj and (key[1], vi) not in orig_set
               and 0 <= n < len(nodes)]
        if not new:
            continue
        if not any(e is not None for nd in nodes for e, _g in nd):
            report['warnings'].append(
                "%s %s (.cat 0x%X) writes its nodes' positions straight into the vertices: the %d vertices "
                "added to it cannot follow it (they stay with the bone)" % (label, obj, rec, len(new)))
            continue
        # node rest data from the original file
        E = [np.array([e for e, _g in nd if e is not None], dtype=np.float64).reshape(-1, 3) for nd in nodes]
        V = [np.array([pos(0, obj, (g[0] >> 24) & 0x7F, g[0] & 0xFFFFFE) for e, g in nd if e is not None],
                      dtype=np.float64).reshape(-1, 3) for nd in nodes]
        cols = int(rc.get('cols', 0)) if kind == 0 else 0
        flags = int(rc.get('flags', 0))
        n = len(nodes)

        def nxt(i):
            return i + 1 if cols and (i % cols) + 1 < cols else None
        P = np.array([V[i].mean(0) if len(V[i]) else np.full(3, np.nan) for i in range(n)])
        for _ in range(n):                  # nodes without vertices: from their neighbours
            if not np.isnan(P[:, 0]).any():
                break
            for i in range(n):
                if np.isnan(P[i, 0]):
                    nb = [j for j in (i - 1, i + 1, i - cols, i + cols) if cols and 0 <= j < n and not np.isnan(P[j, 0])]
                    if nb:
                        P[i] = np.mean([P[j] for j in nb], 0)
        P[np.isnan(P)] = 0.0
        R = [np.eye(3)] * n
        fitted = {}
        for i in range(n):
            if len(E[i]) >= 3 and np.linalg.matrix_rank(E[i] - E[i].mean(0), tol=1e-4) >= 2:
                Ri, ti, res = _rigid_fit(E[i], V[i])
                if res < 1e-3:
                    fitted[i] = (Ri, ti)
        model = kind == 0 and flags & 0x100 and cols
        for _it in range(30 if model else 1):
            R = []
            for i in range(n):
                if i in fitted:
                    R.append(fitted[i][0])
                    continue
                j = nxt(i) if model else None
                if model and j is not None and np.linalg.norm(P[j] - P[i]) > 1e-6:
                    R.append(_shortest_arc_y(-(P[j] - P[i]) / np.linalg.norm(P[j] - P[i])))
                else:
                    R.append(np.eye(3))
            for i in range(n):
                if i in fitted:
                    P[i] = fitted[i][1]
                elif len(V[i]):
                    P[i] = (V[i] - E[i] @ R[i].T).mean(0)
        # the new entries, one per point (a point can sit in several decls)
        add = [dict() for _ in range(n)]
        for d, vi, ni in sorted(new):
            if model and nxt(ni) is None and ni > 0 and (ni % cols):
                ni = ni - 1                 # the strand's last node has no frame: its neighbour
            vb, vs = buf(1, obj, d)
            v = np.array(struct.unpack_from('>3f', raw, vb + vi * vs), dtype=np.float64)
            add[ni].setdefault(tuple(np.round(v, 7)), (v, []))[1].append(d << 24 | vi * vs)
        # rebuild the offset list (+0x5C sheets, +0x20 rings) and the words
        # (+0x48 / +0x24): every original entry as it was, the new ones after
        # its node's own
        r = int(rc['record'])
        lo_at, lw_at = (r + 0x5C, r + 0x48) if kind == 0 else (r + 0x20, r + 0x24)
        q = base + struct.unpack_from('>L', cat, lo_at)[0]
        wq = base + struct.unpack_from('>L', cat, lw_at)[0]
        oblob, wblob, added = bytearray(), bytearray(), 0
        for i in range(n):
            while abs(struct.unpack_from('>f', cat, q)[0] - 999.0) > 1e-3:
                oblob += cat[q:q + 16]
                q += 16
                while True:                 # this entry's word group
                    w = struct.unpack_from('>L', cat, wq)[0]
                    wblob += cat[wq:wq + 4]
                    wq += 4
                    if not w & 1:
                        break
            term = bytes(cat[q:q + 16])
            q += 16
            for v, words in add[i].values():
                if len(V[i]):
                    k = int(np.argmin(np.linalg.norm(V[i] - v, axis=1)))
                    o = E[i][k] + R[i].T @ (v - V[i][k])
                else:
                    o = R[i].T @ (v - P[i])
                oblob += struct.pack('>4f', float(o[0]), float(o[1]), float(o[2]), 0.0)
                for m_, w in enumerate(words):
                    wblob += struct.pack('>L', w | (1 if m_ + 1 < len(words) else 0))
                added += 1
            oblob += term
        cat.extend(b'\0' * (_align(len(cat), 16) - len(cat)))
        o_off = len(cat)
        cat += oblob
        w_off = len(cat)
        cat += wblob + struct.pack('>2L', 0xFFFFFFFF, 0)
        struct.pack_into('>L', cat, lo_at, o_off - base)
        struct.pack_into('>L', cat, lw_at, w_off - base)
        report['warnings'].append("%s .cat 0x%X: %d added vertices (%d points) now follow it" % (
            label, rec, len(new), added))
        done += 1
    if done:
        cat.extend(b'\0' * (_align(len(cat), 16) - len(cat)))
    return bytes(cat), done


def _rewrite_low_copies(cat, raw, xprbase, swing_out, pieces, report):
    """The low poly model has no sheets or rings of its own: a type -6 record
    copies their moved points over from the high poly piece (source word, then
    the words of its low copies). A rebuilt low poly has new points, and the
    old list left its hair and skirts standing still in the reflections: the
    list is made again, each low point from the nearest high point of the
    same node."""
    mdl, vt = _find_model_bases(bytearray(raw), xprbase), _read_resource_data_offsets(bytearray(raw), xprbase)[0]
    moved = {'high': {}, 'low': {}}
    for key, lst in swing_out.items():
        tier = pieces.get(key, {}).get('tier')
        if tier not in moved or not lst:
            continue
        di = _decl_info(raw, xprbase, mdl[0], key[0], key[1])
        vb, size = mdl[1] + vt[int(di['vbuf_index'])], int(di['vsize'])
        for vi, sid in lst:
            if _phys_id_split(sid) is not None:
                moved[tier].setdefault(sid, []).append(
                    (key[0], (key[1] << 24) | vi * size, struct.unpack_from('>3f', raw, vb + vi * size)))
    lists = {}
    for sid, low in moved['low'].items():
        high = moved['high'].get(sid)
        if not high:
            continue
        at = np.array([p for _o, _w, p in high])
        for obj, word, p in low:
            src = high[int(((at - np.array(p)) ** 2).sum(1).argmin())]
            lists.setdefault((src[0], obj), {}).setdefault(src[1], []).append(word)
    if not lists:
        return cat
    cat = bytearray(cat)
    base = struct.unpack_from('>L', cat, 8)[0]
    have, end = {}, base
    while cat[end] != 0xFF:
        off = struct.unpack_from('>L', cat, end + 4)[0]
        if cat[end] == 0xFA and off not in (0, 0xFFFFFFFF):
            have.setdefault(struct.unpack_from('>2H', cat, base + off + 2), []).append(base + off)
        end += 8
    new = [k for k in lists if k not in have]
    if new:
        n = _align(8 * len(new), 0x100)
        cat = bytearray(_cat_insert_swing(bytes(cat), end + 8, n))
        cat[end + 8 * len(new):end + 8 * len(new) + 8] = cat[end:end + 8]
        have = {k: [r + n if r > end else r for r in v] for k, v in have.items()}
    cat.extend(b'\0' * (_align(len(cat), 16) - len(cat)))
    for i, k in enumerate(new):
        have[k] = [len(cat)]
        struct.pack_into('>4bL', cat, end + 8 * i, -6, 0, 0, 0, len(cat) - base)
        cat += struct.pack('>4HLL', 0xFFFF, k[0], k[1], 0, 0, 0)
    for k, words in sorted(lists.items()):
        for r in have[k]:
            struct.pack_into('>L', cat, r + 8, len(cat) - base)
            cat += b'\xff' * 4 * (r != have[k][-1])       # one list for them all, the others are empty
        for src, dst in sorted(words.items()):
            cat += struct.pack('>%dL' % (1 + len(dst)), src, *[w | 1 for w in dst[:-1]], dst[-1])
        cat += b'\xff' * 4
        cat.extend(b'\0' * (_align(len(cat), 16) - len(cat)))
    report['cat_low_copies'] = sum(len(w) for w in lists.values())
    return bytes(cat)


def _rewrite_swing_chains(cat, orig_raw, raw, xprbase, swing_out, report):
    """Swing chains (CAT type 1, vertex output 0xFFFE) list the vertices each
    joint writes as {offset in the joint's frame} + {decl << 24 | byte
    offset, bit 0 = another vertex at the same point}; the game writes
    frame * offset + joint position into the target object's vertex buffers
    (8233B068, DOA4 Decomp chr_phys.c). A chain whose vertices changed gets
    new lists from the exported vertices weighted to its bones, the joints'
    rest frames taken from the original file by the importer's rigid fit.
    The lists are appended to the .cat (it may grow); the record's +0x50 /
    +0x54 / +0x58 point at them. Returns (new .cat bytes, chains rewritten)."""
    chains = parse_cat_pendulums(None, data=cat)
    if not chains or not swing_out:
        return cat, 0
    cat = bytearray(cat)
    base = struct.unpack_from('>L', cat, 8)[0]
    o_mdl = _find_model_bases(bytearray(orig_raw), xprbase)
    n_mdl = _find_model_bases(bytearray(raw), xprbase)
    o_vt = _read_resource_data_offsets(bytearray(orig_raw), xprbase)[0]
    n_vt = _read_resource_data_offsets(bytearray(raw), xprbase)[0]

    def positions(data, mdl, vt, obj, decl, cache):
        if (obj, decl) not in cache:
            di = _decl_info(data, xprbase, mdl[0], obj, decl)
            vb = mdl[1] + vt[int(di['vbuf_index'])]
            cache[(obj, decl)] = (vb, int(di['vsize']), int(di['vert_count']))
        return cache[(obj, decl)]

    done = 0
    o_cache, n_cache = {}, {}
    for ci, ch in enumerate(chains):
        obj = int(ch['target_obj'])
        mine = [(key[1], vi, sid & 0xFF) for key, lst in swing_out.items() if key[0] == obj
                for vi, sid in lst if sid >> 8 == ci]
        if not mine:
            continue                      # untouched: keeps writing its original slots
        nj = int(ch['joint_count'])
        # original vertices and their offsets -> joint rest frames
        fits, k = [], 0
        orig_set = set()
        for blk in ch['blocks']:
            O, V = [], []
            for off in blk:
                grp = ch['words'][k]
                k += 1
                d = (grp[0] >> 24) & 0x7F
                vb, vs, vc = positions(orig_raw, o_mdl, o_vt, obj, d, o_cache)
                b = grp[0] & 0xFFFFFE
                O.append(off)
                V.append(struct.unpack_from('>3f', orig_raw, vb + b))
                for w in grp:            # a point may be in several decls (gen01)
                    wd = (w >> 24) & 0x7F
                    wvs = vs if wd == d else positions(orig_raw, o_mdl, o_vt, obj, wd, o_cache)[1]
                    orig_set.add((wd, (w & 0xFFFFFE) // wvs))
            if len(O) >= 3:
                R, t, _res = _rigid_fit(np.array(O, dtype=np.float64), np.array(V, dtype=np.float64))
                fits.append((R, t))
            elif O:
                fits.append(('few', np.array(O, dtype=np.float64), np.array(V, dtype=np.float64)))
            else:
                fits.append(None)
        good = [i for i, f in enumerate(fits) if f is not None and not isinstance(f[0], str)]
        if not good:
            report['warnings'].append("swing chain %d: no joint frame could be recovered; left as it was" % ci)
            continue
        frames = []
        for j, f in enumerate(fits):
            if f is not None and not isinstance(f[0], str):
                frames.append(f)
                continue
            R = fits[min(good, key=lambda i: abs(i - j))][0]
            if f is not None:
                frames.append((R, (f[2] - f[1] @ R.T).mean(axis=0)))
            else:
                frames.append((R, None))
        for j in range(nj):               # joints without vertices: along the chain
            if frames[j][1] is None:
                known = [i for i in range(nj) if frames[i][1] is not None]
                a = max([i for i in known if i < j], default=None)
                b = min([i for i in known if i > j], default=None)
                if a is not None and b is not None:
                    t = frames[a][1] + (frames[b][1] - frames[a][1]) * (j - a) / (b - a)
                elif a is not None:
                    prev = max([i for i in known if i < a], default=None)
                    step = (frames[a][1] - frames[prev][1]) / (a - prev) if prev is not None else 0
                    t = frames[a][1] + step * (j - a)
                else:
                    nxt = min([i for i in known if i > b], default=None)
                    step = (frames[nxt][1] - frames[b][1]) / (nxt - b) if nxt is not None else 0
                    t = frames[b][1] - step * (b - j)
                frames[j] = (frames[j][0], t)
        # exported vertices of this chain
        new_set = set()
        per_joint = [dict() for _ in range(nj)]
        for d, vi, j in sorted(mine):
            if j >= nj:
                continue
            vb, vs, vc = positions(raw, n_mdl, n_vt, obj, d, n_cache)
            pos = struct.unpack_from('>3f', raw, vb + vi * vs)
            per_joint[j].setdefault(pos, []).append(d << 24 | vi * vs)
            new_set.add((d, vi))
        # a vertex two chains write is weighted to one of them (kasCA)
        others = {(key[1], vi) for key, lst in swing_out.items() if key[0] == obj
                  for vi, sid in lst if sid >> 8 != ci}
        if new_set <= orig_set and not (orig_set - new_set - others):
            same = True
            for d, vi in orig_set:
                ovb, ovs, _ = positions(orig_raw, o_mdl, o_vt, obj, d, o_cache)
                nvb, nvs, _ = positions(raw, n_mdl, n_vt, obj, d, n_cache)
                if orig_raw[ovb + vi * ovs:ovb + vi * ovs + 12] != raw[nvb + vi * nvs:nvb + vi * nvs + 12]:
                    same = False
                    break
            if same:
                continue                  # the same vertices at the same places
        r = int(ch['record'])
        C = struct.unpack_from('>L', cat, r + 0x50)[0] + base
        term = bytes(cat[C:C + 16])
        p = C
        while abs(struct.unpack_from('>f', cat, p)[0] - 999.0) > 1e-3:
            p += 16
        term = bytes(cat[p:p + 16])       # the file's own end-of-joint marker
        cblob, dblob = bytearray(), bytearray()
        for j in range(nj):
            R, t = frames[j]
            for pos, words in per_joint[j].items():
                e = R.T @ (np.array(pos, dtype=np.float64) - t)
                cblob += struct.pack('>4f', float(e[0]), float(e[1]), float(e[2]), 0.0)
                for n_, w in enumerate(words):
                    dblob += struct.pack('>L', w | (1 if n_ + 1 < len(words) else 0))
            cblob += term
        cat.extend(b'\0' * (_align(len(cat), 16) - len(cat)))
        c_off = len(cat)
        cat += cblob
        d_off = len(cat)
        cat += dblob
        e_off = len(cat)
        cat += struct.pack('>2L', 0xFFFFFFFF, 0)
        struct.pack_into('>3L', cat, r + 0x50, c_off - base, d_off - base, e_off - base)
        done += 1
    if done:
        cat.extend(b'\0' * (_align(len(cat), 16) - len(cat)))
    return bytes(cat), done
