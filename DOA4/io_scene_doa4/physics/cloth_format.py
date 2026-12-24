"""Reading and writing a cloth piece of the .cat."""

import struct

import numpy as np


CLOTH_SID_BASE = 0x3F000000   # vertex ids of cloth made in Blender: base | cloth << 8 | pinned
CLOTH_PIN_GROUP = "DOA_CLOTH_PIN"
CLOTH_PART_GROUP = "DOA_CLOTH_PART"   # The vertices that are cloth (none: the whole mesh)


def _cloth_a16(n):
    return (n + 15) & ~15


def _cloth_tag(s):
    b = s.encode() + bytes(16)
    return b[:16]


CLOTH_COPY_BASE = 0x4000
_CLOTH_COPY_SRC = {}          # Copy cloth number -> original piece index
_CLOTH_COPY_PTS = {}          # Copy cloth number -> {(rounded world pos): original node}


def _cloth_clone_piece(src, name, obj, Q, q_node, writes, obj2=None, writes2=None):
    """A shipped CLOTH_DATA piece moved rigidly onto a copy of its
    mesh. Q: the copy's node positions (piece space, game axes), q_node:
    {copy node: original node}, writes / writes2: {copy node: [words]}.
    Returns (bytes, info) or (None, reason)."""
    u = lambda b, o: struct.unpack_from(">L", b, o)[0]
    src = bytes(src)
    size = u(src, 0x18)
    o_gd, o_fg, o_gw, o_td, o_cl = (u(src, k) for k in (0x24, 0x2C, 0x30, 0x34, 0x38))
    if not (o_gd and o_fg and o_gw and o_td):
        return None, "the original piece has no grid / pins / writes / strands"
    tbl, N = u(src, o_gd + 0x20), u(src, o_gd + 0x24)
    P0 = np.array([struct.unpack_from(">3f", src, o_gd + tbl + 48 * k) for k in range(N)], dtype=np.float64)
    pairs = [(q, n) for q, n in q_node.items() if 0 <= n < N]
    if len(pairs) < 3:
        return None, "only %d of its nodes found in the copy" % len(pairs)
    A = P0[[n for _q, n in pairs]]
    B = np.array([Q[q] for q, _n in pairs], dtype=np.float64)
    ca, cb = A.mean(0), B.mean(0)
    U, _S, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    dfix = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ dfix @ U.T
    t = cb - R @ ca
    resid = float(np.sqrt((((A @ R.T + t) - B) ** 2).sum(1)).max())
    # sections in file order, each to the next one
    secs = sorted((o, k) for k, o in ((0x24, o_gd), (0x2C, o_fg), (0x30, o_gw), (0x34, o_td), (0x38, o_cl)) if o)
    bounds = {}
    for j, (o, k) in enumerate(secs):
        bounds[k] = (o, secs[j + 1][0] if j + 1 < len(secs) else size)
    part = {k: bytearray(src[a:b]) for k, (a, b) in bounds.items()}
    gd = part[0x24]
    for k in range(N):
        x, y, z = (R @ P0[k]) + t
        struct.pack_into(">3f", gd, tbl + 48 * k, float(x), float(y), float(z))
    fg = part[0x2C]
    ft, fc = u(fg, 0x14), u(fg, 0x1C)
    for k in range(fc):
        q = ft + 0x20 * k
        x, y, z = (R @ np.array(struct.unpack_from(">3f", fg, q), dtype=np.float64)) + t
        struct.pack_into(">3f", fg, q, float(x), float(y), float(z))
    # GRID_WRITE: the copy's vertices per original node

    def grid_write(obj_, wr):
        per = {}
        for q, ws in wr.items():
            n = q_node.get(q)
            if n is not None:
                per.setdefault(n, []).extend(ws)
        lst, nw_ = [], 0
        for n in range(N):
            lst.append(0x80000000 | n)
            for w in per.get(n, ()):
                lst.append(w)
                nw_ += 1
        lst.append(0xFFFFFFFF)
        g_ = bytearray(_cloth_a16(0x60 + 4 * len(lst)))
        g_[0:16] = _cloth_tag("GRID_WRITE")
        struct.pack_into(">9L", g_, 0x10, 1, 0x60, obj_, 0x60, N, nw_, 0, 0, 0xFFFFFFFE)
        struct.pack_into(">%dL" % len(lst), g_, 0x60, *lst)
        return g_, nw_
    gw, nw = grid_write(obj, writes)
    nw2 = 0
    if obj2 is not None and writes2:
        gw2, nw2 = grid_write(obj2, writes2)
        struct.pack_into(">L", gw, 0x28, len(gw))
        gw += gw2
    part[0x30] = gw
    out = bytearray(src[:secs[0][0]])
    offs = {}
    for o, k in secs:
        out += bytes(_cloth_a16(len(out)) - len(out))
        offs[k] = len(out)
        out += part[k]
    out += bytes(_cloth_a16(len(out)) - len(out))
    for k, o in offs.items():
        struct.pack_into(">L", out, k, o)
    struct.pack_into(">L", out, 0x18, len(out))
    # v3.90.23: +0x50 (the collision list's KEY_CHAIN) moves with the list - it
    # was left at the source's offset, past the clone's end (ayaAB crashed)
    _k50 = u(src, 0x50)
    if _k50 and 0x38 in offs:
        _o38 = u(src, 0x38)
        struct.pack_into(">L", out, 0x50, offs[0x38] + _k50 - _o38 if _o38 <= _k50 < size else 0)
    nb = name[:15].encode("ascii", "replace")
    out[0x70:0x80] = _cloth_tag(name[:15])
    tail = bytearray(src[size:size + 0x70]) if len(src) >= size + 0x70 else bytearray(0x70)
    if len(tail) == 0x70:
        tail[0x30:0x40] = bytes(16)
        tail[0x30:0x30 + len(nb)] = nb
    out += tail
    fixed_n = u(fg, 0x1C)
    return bytes(out), {'nodes': N, 'fixed': fixed_n, 'writes': nw, 'low_writes': nw2, 'resid': resid,
                        'matched': len(set(n for _q, n in pairs)), 'turn': float(np.degrees(np.arccos(
                            max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))))),
                        'shift': float(np.linalg.norm(t))}


def _cloth_parse(piece):
    """A CLOTH_DATA piece as data: nodes [(pos4, springs[(node, rest, type, pad)], tris[(a, b)],
    faces[face idx], depth, pad)], faces [(w0, a, b, c)], fixes [(pos4, bone, node, w2, w3)],
    writes [(obj, {node: [words]}, hdr_words)], threads [(w0, [(node, nx, pv)], block)], blocks."""
    u = lambda o: struct.unpack_from(">L", piece, o)[0]
    o_gd, o_fg, o_gw, o_td = u(0x24), u(0x2C), u(0x30), u(0x34)
    gd = o_gd
    tbl, N, fa, nf = u(gd + 0x20), u(gd + 0x24), u(gd + 0x28), u(gd + 0x2C)
    noff = lambda o: (o - tbl) // 48
    nodes = []
    for n in range(N):
        q = gd + tbl + 48 * n
        pos = struct.unpack_from(">4f", piece, q)
        ns, so, nt, to, nfc, fo, dep, pad = struct.unpack_from(">8L", piece, q + 16)
        spr = [(noff(u(gd + so + 16 * k)), struct.unpack_from(">f", piece, gd + so + 16 * k + 4)[0],
                u(gd + so + 16 * k + 8), u(gd + so + 16 * k + 12)) for k in range(ns)]
        tri = [(noff(u(gd + to + 8 * k)), noff(u(gd + to + 8 * k + 4))) for k in range(nt)]
        fcs = [(u(gd + fo + 4 * k) - fa) // 16 for k in range(nfc)]
        nodes.append((pos, spr, tri, fcs, dep, pad))
    faces = [(u(gd + fa + 16 * k), noff(u(gd + fa + 16 * k + 4)), noff(u(gd + fa + 16 * k + 8)),
              noff(u(gd + fa + 16 * k + 12))) for k in range(nf)]
    ft, fc = u(o_fg + 0x14), u(o_fg + 0x1C)
    fixes = []
    for k in range(fc):
        q = o_fg + ft + 0x20 * k
        pos = struct.unpack_from(">4f", piece, q)
        b, no, w2, w3 = struct.unpack_from(">4L", piece, q + 16)
        fixes.append((pos, b, noff(no), w2, w3))
    writes, g = [], o_gw
    while True:
        lo, obj, nn, nw = u(g + 0x14), u(g + 0x18), u(g + 0x20), u(g + 0x24)
        per, q, cur = {}, g + lo, None
        while u(q) != 0xFFFFFFFF:
            w = u(q)
            q += 4
            if w & 0x80000000:
                cur = w & 0x7FFFFFFF
                per.setdefault(cur, [])
            else:
                per.setdefault(cur, []).append(w)
        writes.append((obj, per, [u(g + k) for k in range(0x10, 0x60, 4)]))
        nx = u(g + 0x28)
        if not nx:
            break
        g += nx
    td = o_td
    tt, nt, prm, nb = u(td + 0x14), u(td + 0x1C), u(td + 0x28), u(td + 0x2C)
    blocks = [bytes(piece[td + prm + 0x40 * k:td + prm + 0x40 * k + 0x40]) for k in range(nb)]
    threads = []
    for k in range(nt):
        r = td + tt + 0x18 * k
        w0, w1, lo_, ln_, o2, cnt = struct.unpack_from(">6L", piece, r)
        lst = [(noff(u(td + lo_ + 12 * j)), struct.unpack_from(">l", piece, td + lo_ + 12 * j + 4)[0],
                struct.unpack_from(">l", piece, td + lo_ + 12 * j + 8)[0]) for j in range(ln_)]
        blk = ((u(td + o2) - prm) // 0x40) if cnt else None
        threads.append(((w0, w1), lst, blk))
    return {'nodes': nodes, 'faces': faces, 'fixes': fixes, 'writes': writes, 'threads': threads,
            'blocks': blocks, 'gd_hdr': [u(gd + k) for k in range(0x10, 0x20, 4)],
            'td_hdr': [u(td + k) for k in (0x10, 0x18, 0x20, 0x24)], 'fg_hdr': [u(o_fg + k) for k in (0x10, 0x18)]}


def _cloth_encode(src, P):
    """CLOTH_DATA bytes from src's header / property / collision list and the data P."""
    u = lambda o: struct.unpack_from(">L", src, o)[0]
    nodes, faces = P['nodes'], P['faces']
    N = len(nodes)
    noff = lambda n: 0x40 + 48 * n
    E = 0x40 + 48 * N
    S = sum(len(nd[1]) for nd in nodes)
    T = _cloth_a16(E + 0x10 + 16 * S)
    NP = sum(len(nd[2]) for nd in nodes)
    FT = _cloth_a16(T + 0x10 + 8 * NP)
    NF3 = sum(len(nd[3]) for nd in nodes)
    FA = _cloth_a16(FT + 0x10 + 4 * NF3)
    END = FA + 0x10 + 16 * len(faces)
    gd = bytearray(END)
    gd[0:16] = _cloth_tag("GRID_DATA")
    h = P['gd_hdr']
    struct.pack_into(">8L", gd, 0x10, h[0], 0x30, END - 0x30, END, 0x40, N, FA + 0x10, len(faces))
    gd[0x30:0x40] = _cloth_tag("GRID")
    gd[E:E + 16] = _cloth_tag("EDGE")
    gd[T:T + 16] = _cloth_tag("TRIANGLE")
    gd[FT:FT + 16] = _cloth_tag("FACE_TABLE")
    gd[FA:FA + 16] = _cloth_tag("FACE")
    sp, tp, fp = E + 0x10, T + 0x10, FT + 0x10
    for f_i, (w0, a, b, c) in enumerate(faces):
        struct.pack_into(">4L", gd, FA + 0x10 + 16 * f_i, w0, noff(a), noff(b), noff(c))
    for n, (pos, spr, tri, fcs, dep, pad) in enumerate(nodes):
        q = noff(n)
        struct.pack_into(">4f", gd, q, *pos)
        struct.pack_into(">8L", gd, q + 16, len(spr), sp, len(tri), tp, len(fcs), fp, dep, pad)
        for b, rest, t, pd in spr:
            struct.pack_into(">LfLL", gd, sp, noff(b), rest, t, pd)
            sp += 16
        for x, y in tri:
            struct.pack_into(">2L", gd, tp, noff(x), noff(y))
            tp += 8
        for fi in fcs:
            struct.pack_into(">L", gd, fp, FA + 0x10 + 16 * fi)
            fp += 4
    fx = P['fixes']
    fg = bytearray(0x20 + 0x20 * len(fx))
    fg[0:16] = _cloth_tag("FIX_GRID")
    struct.pack_into(">4L", fg, 0x10, P['fg_hdr'][0], 0x20, P['fg_hdr'][1], len(fx))
    for k, (pos, b, n, w2, w3) in enumerate(fx):
        struct.pack_into(">4f4L", fg, 0x20 + 0x20 * k, *pos, b, noff(n), w2, w3)
    gws = []
    for obj, per, hw in P['writes']:
        lst, nw = [], 0
        for n in range(N):
            if not per.get(n):
                continue                  # shipped lists name only the nodes that write
            lst.append(0x80000000 | n)
            for w in per[n]:
                lst.append(w)
                nw += 1
        lst.append(0xFFFFFFFF)
        g = bytearray(_cloth_a16(0x60 + 4 * len(lst)))
        g[0:16] = _cloth_tag("GRID_WRITE")
        hw = list(hw)
        hw[0x04 // 4], hw[0x08 // 4], hw[0x0C // 4], hw[0x10 // 4], hw[0x14 // 4], hw[0x18 // 4] = \
            0x60, obj, 0x60, N, nw, 0
        struct.pack_into(">20L", g, 0x10, *hw)
        struct.pack_into(">%dL" % len(lst), g, 0x60, *lst)
        gws.append(g)
    gw = bytearray()
    for k, g in enumerate(gws):
        if k + 1 < len(gws):
            struct.pack_into(">L", g, 0x28, len(g))
        gw += g
    th, blocks = P['threads'], P['blocks']
    nt = len(th)
    L0 = _cloth_a16(0x30 + 0x18 * nt)
    loffs, p_ = [], L0
    for _w, lst, _b in th:
        loffs.append(p_)
        p_ += 12 * len(lst)
    O2 = _cloth_a16(p_)
    PRM = _cloth_a16(O2 + 4 * nt)
    td = bytearray(PRM + 0x40 * len(blocks))
    td[0:16] = _cloth_tag("THREAD_DATA")
    th_h = P['td_hdr']
    struct.pack_into(">8L", td, 0x10, th_h[0], 0x30, th_h[1], nt, th_h[2], th_h[3], PRM if blocks else 0, len(blocks))
    for k, ((w0, w1), lst, blk) in enumerate(th):
        if blk is None:
            struct.pack_into(">6L", td, 0x30 + 0x18 * k, w0, w1, loffs[k], len(lst), 0, 0)
        else:
            struct.pack_into(">6L", td, 0x30 + 0x18 * k, w0, w1, loffs[k], len(lst), O2 + 4 * k, 1)
            struct.pack_into(">L", td, O2 + 4 * k, PRM + 0x40 * blk)
        for j, (n, nx, pv) in enumerate(lst):
            struct.pack_into(">Lll", td, loffs[k] + 12 * j, noff(n), nx, pv)
    for k, q_ in enumerate(blocks):
        td[PRM + 0x40 * k:PRM + 0x40 * k + 0x40] = q_
    # sections in the source's order; header / property / collision from the source
    size = u(0x18)
    o_cl = u(0x38)
    secs = sorted((o, k) for k, o in ((0x24, u(0x24)), (0x2C, u(0x2C)), (0x30, u(0x30)), (0x34, u(0x34)),
                                      (0x38, o_cl)) if o)
    bounds = {k: (o, secs[j + 1][0] if j + 1 < len(secs) else size) for j, (o, k) in enumerate(secs)}
    part = {0x24: gd, 0x2C: fg, 0x30: gw, 0x34: td}
    if o_cl:
        part[0x38] = bytes(P['coll']) if P.get('coll') else bytes(src[bounds[0x38][0]:bounds[0x38][1]])
    out = bytearray(src[:secs[0][0]])
    for _o, k in secs:
        out += bytes(_cloth_a16(len(out)) - len(out))
        struct.pack_into(">L", out, k, len(out))
        out += part[k]
    out += bytes(_cloth_a16(len(out)) - len(out))
    struct.pack_into(">L", out, 0x18, len(out))
    # v3.90.23: +0x50 points into the collision list (its KEY_CHAIN): it moves
    # with the list (was left at the source's offset - past the piece's end
    # once the sections changed size: ayaAB crashed on load)
    k50 = u(0x50)
    if o_cl and k50 and bounds[0x38][0] <= k50 < bounds[0x38][1]:
        struct.pack_into(">L", out, 0x50, struct.unpack_from(">L", out, 0x38)[0] + k50 - bounds[0x38][0])
    out += bytes(src[size:])
    return bytes(out)


def _cloth_merge(P, C, copy_writes):
    """P with C's nodes added as a separate set (C: the parse of a clone of the same piece);
    copy_writes [(obj, {C node: [words]})] go to the merged nodes N + n."""
    N = len(P['nodes'])
    M = dict(P)
    sh = lambda n: n + N
    M['nodes'] = list(P['nodes']) + [(pos, [(sh(b), r, t, pd) for b, r, t, pd in spr], [(sh(x), sh(y)) for x, y in tri],
                                      [fi + len(P['faces']) for fi in fcs], dep, pad)
                                     for pos, spr, tri, fcs, dep, pad in C['nodes']]
    M['faces'] = list(P['faces']) + [(w0, sh(a), sh(b), sh(c)) for w0, a, b, c in C['faces']]
    M['fixes'] = list(P['fixes']) + [(pos, b, sh(n), w2, w3) for pos, b, n, w2, w3 in C['fixes']]
    M['threads'] = list(P['threads']) + [(w, [(sh(n), nx, pv) for n, nx, pv in lst], blk)
                                         for w, lst, blk in C['threads']]
    wr = [(obj, dict(per), hw) for obj, per, hw in P['writes']]
    for obj, per in copy_writes:
        tgt = next((w for w in wr if w[0] == obj), None)
        if tgt is None:
            tgt = (obj, {}, list(wr[0][2]))
            wr.append(tgt)
        for n, ws in per.items():
            tgt[1].setdefault(sh(n), []).extend(ws)
    M['writes'] = wr
    return M


def _cloth_tpl_from_piece(piece):
    """A cloth template ({'prop', 'param', 'coll'}) from a shipped
    CLOTH_DATA piece: PROPERTY (+0x20, 0xA0), the strand limit block
    (0x40, in THREAD_DATA; none: b''), the collision list (+0x38 up to the
    next part / the piece's trailer)."""
    u = lambda o: struct.unpack_from(">L", piece, o)[0]
    offs = {k: u(k) for k in (0x20, 0x24, 0x2C, 0x30, 0x34, 0x38)}
    prop = bytes(piece[offs[0x20]:offs[0x20] + 0xA0])
    co = offs[0x38]
    later = [v for v in offs.values() if v > co]
    coll = bytes(piece[co:(min(later) if later else len(piece) - 0x70)])
    t = offs[0x34]
    tend = min([v for v in offs.values() if v > t] or [len(piece) - 0x70])
    k = bytes(piece).find(bytes.fromhex("0000000100000040"), t, tend)
    return {'prop': prop, 'param': bytes(piece[k:k + 0x40]) if k >= 0 else b"", 'coll': coll}
