"""Writing new chains into the .cat."""

from collections import Counter
import struct

import numpy as np

from ..formats.bones import BONES_NAMES
from ..formats.cat_physics import parse_cat_pendulums
from ..formats.resources import _align, _decl_info, _find_model_bases, _read_resource_data_offsets
from ..formats.vertex import _blender_to_game_axes
from .cat_edit import _cat_insert_swing
from .chain_bones import _newchain_bones, _newchain_frames
from .chain_presets import (
    NEWCHAIN_AUTO, NEWCHAIN_BASE, NEWCHAIN_FIELDS, NEWCHAIN_HIPS_SHAPES, NEWCHAIN_SHORT_PANEL,
    _chain_auto_settings)
from .collision_shapes import _coll_list_for_chain, _nearest_chain, parse_cat_collision_lists


def _newchain_defs(arm_obj, swing_out, pieces, report, raw=None, xprbase=0x0C, chain_bones=None):
    """The chains made in Blender as _add_new_chains takes them: each goes
    on the object most of its vertices were exported into; the bones' heads
    and tails are turned into that object's game space (the piece's
    placement), which is the space of its body bone (8233B068 writes the
    vertices in the chain bone's space). The record's segment length is the
    bones' mean length."""
    defs = []
    for cid, bones in sorted((chain_bones if chain_bones is not None else _newchain_bones(arm_obj)).items()):
        cnt = Counter()
        for key, lst in swing_out.items():
            n_ = sum(1 for _v, sid in lst if sid >> 8 == NEWCHAIN_BASE + cid)
            if n_:
                cnt[key] += n_
        name = "%d (%s)" % (cid, bones[0].name)
        if not cnt:
            report['warnings'].append("physics chain %s: no exported vertex is weighted to its bones - not made" % name)
            continue
        # The object physics can move (fighter bone, writable
        # copies) with most of the chain's vertices - aya00_customphysics had
        # a whole static object (OBJ00, 5440 vertices) weighted to a chain's
        # first bone, and the chain went there and was dropped
        # Never a low / shadow piece - none of the 1385 shipped
        # chain records targets one (1081 high, 304 props). With the low /
        # shadow rebuild ON, TR2 Lara's ponytail had as many vertices in
        # lo-Head as in tin02-Head_01 and the chain went to lo-Head: the
        # high-poly hair stayed static and only the low one swung
        def lod_piece(k):
            return (pieces.get(k) or {}).get('tier') in ('low', 'shadow')
        lod_n = {k: n_ for k, n_ in cnt.items() if lod_piece(k)}
        if len(lod_n) < len(cnt):
            for k in lod_n:
                del cnt[k]

        def movable(k):
            pc_ = pieces.get(k)
            if not pc_ or lod_piece(k) or str(pc_.get('joint') or '').split('-', 1)[-1] not in BONES_NAMES:
                return False
            if raw is None:
                return True
            try:
                return bool(_decl_info(raw, xprbase, _find_model_bases(raw, xprbase)[0], k[0], k[1]).get('extra'))
            except Exception:
                return False
        per_obj = Counter()
        for k, n_ in cnt.items():
            if movable(k):
                per_obj[k[0]] += n_
        if per_obj:
            obj = per_obj.most_common(1)[0][0]
            key = max((k for k in cnt if k[0] == obj and movable(k)), key=lambda k: cnt[k])
        else:
            key = cnt.most_common(1)[0][0]
        others = sorted({k[0] for k in cnt} - {key[0]})
        if others:
            report['warnings'].append("physics chain %s: vertices of %s are weighted to its bones but the chain moves "
                                      "%s only - they follow the chain's body bone" % (
                                          name, ", ".join("%s (%d)" % (next((pieces[k]['name'] for k in cnt if k[0] == o
                                                                             and k in pieces), o),
                                                                       sum(n_ for k, n_ in cnt.items() if k[0] == o))
                                                          for o in others),
                                          pieces[key]['name'] if key in pieces else key))
        pc = pieces.get(key)
        bname = str(pc.get('joint') or '').split('-', 1)[-1] if pc else ''
        if bname not in BONES_NAMES:
            report['warnings'].append("physics chain %s: its vertices went into %s, which has no fighter bone - "
                                      "not made" % (name, pc['name'] if pc else key))
            continue
        # The low-poly copy (rebuild ON) gets a twin record on its
        # low piece, when that piece is on the same bone and writable
        low_key = None
        if raw is not None:
            lows = Counter()
            for k_, n_ in lod_n.items():
                pl_ = pieces.get(k_) or {}
                if pl_.get('tier') == 'low' and str(pl_.get('joint') or '').split('-', 1)[-1] == bname:
                    try:
                        if _decl_info(raw, xprbase, _find_model_bases(raw, xprbase)[0], k_[0], k_[1]).get('extra'):
                            lows[k_] += n_
                    except Exception:
                        pass
            if lows:
                low_key = lows.most_common(1)[0][0]
            elif any((pieces.get(k_) or {}).get('tier') == 'low' for k_ in lod_n):
                report['warnings'].append("physics chain %s: its low-poly copy is in a piece without writable "
                                          "copies - static there" % name)
        for twin_key in ([key] + ([low_key] if low_key is not None else [])):
          pc = pieces.get(twin_key)
          M = np.array(pc['placement'], dtype=np.float64)
          Minv = np.linalg.inv(M)
          W = np.array(arm_obj.matrix_world, dtype=np.float64)

          def game(v):
              loc = Minv @ (W @ np.array((v[0], v[1], v[2], 1.0)))
              return np.array(_blender_to_game_axes(loc[0], loc[1], loc[2]), dtype=np.float64)
          heads = [game(b.head_local) for b in bones]
          # A segment runs from its joint to the next one. AYA02_DOAD's
          # ported rig has every bone pointing straight up (+Z, length = the
          # distance to the next joint): head -> tail made the tail a column
          # standing on the hips and the skirt panels point up - balanced
          # upright, they never fell. The last bone keeps its own direction
          # only when it continues the chain (within 60 degrees), else it
          # carries on the previous segment's.
          vecs = []
          for i, (b_, h_) in enumerate(zip(bones, heads)):
              own = game(b_.tail_local) - h_
              if i + 1 < len(bones) and np.linalg.norm(heads[i + 1] - h_) > 1e-6:
                  vecs.append(heads[i + 1] - h_)
              elif vecs and (np.linalg.norm(own) < 1e-9 or float(np.dot(own, vecs[-1])) <
                             0.5 * np.linalg.norm(own) * np.linalg.norm(vecs[-1])):
                  vecs.append(vecs[-1] / max(np.linalg.norm(vecs[-1]), 1e-9) * max(np.linalg.norm(own), 1e-6))
              else:
                  vecs.append(own)
          L = float(np.mean([np.linalg.norm(v) for v in vecs]))
          dirs = [v / max(np.linalg.norm(v), 1e-9) * L for v in vecs]
          b0 = bones[0]
          like = int(b0.get("DOA_NEWCHAIN_LIKE", -1))
          params = {}
          for n_, _o in NEWCHAIN_FIELDS:
              v_ = b0.get("DOA_NEWCHAIN_" + n_.upper())
              if v_ is not None and float(v_) > NEWCHAIN_AUTO:
                  params[n_] = float(v_)
          rest_ = b0.get("DOA_NEWCHAIN_REST")
          defs.append({'id': cid, 'name': name if twin_key == key else name + " (low poly)",
                       'bone': BONES_NAMES.index(bname), 'obj': twin_key[0],
                       'root': heads[0], 'dirs': dirs, 'len': L, 'like': like if like >= 0 else None,
                       'params': params, 'rest': float(rest_) if rest_ is not None and float(rest_) >= 0.0 else None,
                       'lod_objs': {k[0] for k in lod_n} | {key[0]}})
    return defs


def _add_new_chains(cat, raw, xprbase, swing_out, defs, report):
    """A swing chain (type 1, vertex output) for each chain of bones
    made in Blender. defs: [{'id', 'name', 'bone' (fighter bone 0-31),
    'obj', 'root', 'dirs' (segment vectors, game axes, in the bone's space,
    all of the record's length), 'len', 'like' (chain number to copy the
    settings and collision shapes of, or None), 'params' {name: value}}].
    The vertices weighted to joint j (swing ids (NEWCHAIN_BASE + id) * 256 +
    j) get offsets in that segment's frame (_newchain_frames), so the game
    shows them where they were modelled while the segments point along the
    bones. The list entries go at the end of the swing list and the records
    and their lists before MPV, each block a multiple of 0x100 bytes with
    every pointer behind it moved (_cat_insert_swing). Returns (cat, made)."""
    if not defs or bytes(cat[:4]) != b"CAT\0":
        return cat, 0
    d = bytearray(cat)
    u = lambda o: struct.unpack_from('>L', d, o)[0]
    chains = parse_cat_pendulums(None, data=d)
    vchains = [c for c in chains if c['target_classified']]     # output 0xFFFE: writes vertices
    n_mdl = _find_model_bases(bytearray(raw), xprbase)
    n_vt = _read_resource_data_offsets(bytearray(raw), xprbase)[0]
    cache = {}

    def decl(obj, dc):
        if (obj, dc) not in cache:
            di = _decl_info(raw, xprbase, n_mdl[0], obj, dc)
            cache[(obj, dc)] = (n_mdl[1] + n_vt[int(di['vbuf_index'])], int(di['vsize']), int(di.get('extra', 0)))
        return cache[(obj, dc)]
    # Skirt panels on Hips collide with the legs: the .cat's own list
    # with the most leg shapes (leg bones 6 / 7 / 12 / 13, virtual leg bones
    # 0x82-0x89), edits from the "<model> Collisions" objects included
    leg_list = None
    try:
        _best = None
        for lo_, ent_ in parse_cat_collision_lists(bytes(d)).items():
            legs_ = sum(1 for sh_ in ent_['shapes'] if sh_['bone'] in (6, 7, 12, 13) or 0x82 <= sh_['bone'] <= 0x89)
            if legs_ and any(sh_['bone'] == 2 for sh_ in ent_['shapes']) and (_best is None or legs_ > _best[0]):
                _best = (legs_, lo_)
        leg_list = _best[1] if _best else None
    except Exception:
        leg_list = None
    built = []
    for df in defs:
        cid = NEWCHAIN_BASE + int(df['id'])
        mine = [(key[1], vi, sid & 0xFF) for key, lst in swing_out.items() if key[0] == df['obj']
                for vi, sid in lst if sid >> 8 == cid]
        # low / shadow copies follow the body bone, as in every shipped costume
        stray = sum(1 for key, lst in swing_out.items() if key[0] != df['obj'] and key[0] not in df.get('lod_objs', ())
                    for vi, sid in lst if sid >> 8 == cid)
        if stray:
            report['warnings'].append("physics chain %s: %d vertices went into other objects and do not move with it"
                                      % (df['name'], stray))
        if not mine:
            report['warnings'].append("physics chain %s: no exported vertex is weighted to its bones - not made"
                                      % df['name'])
            continue
        nj = len(df['dirs'])
        frames = _newchain_frames(df['root'], df['dirs'])
        if min(f[2] for f in frames) < 0.05:
            report['warnings'].append(
                "physics chain %s: a segment points along the bone's x axis; the game's segment frame "
                "is unstable there and its vertices may twist" % df['name'])
        per_joint = [dict() for _ in range(nj)]
        static = 0
        for dc, vi, j in sorted(mine):
            vb, vs, extra = decl(df['obj'], dc)
            if not extra:
                static += 1             # the game only writes a decl's writable copies (82377B18)
                continue
            pos = struct.unpack_from('>3f', raw, vb + vi * vs)
            per_joint[min(j, nj - 1)].setdefault(pos, []).append(dc << 24 | vi * vs)
        if static:
            report['warnings'].append("physics chain %s: %d vertices are in a piece the game does not let physics "
                                      "move (no writable copies) and stay put" % (df['name'], static))
        if not any(per_joint):
            continue
        like = df.get('like')
        tpl = chains[like] if like is not None and 0 <= like < len(chains) else None
        panel = (BONES_NAMES[int(df['bone'])] == "Hips" and like is None
                 and float(df['len']) * nj < NEWCHAIN_SHORT_PANEL)
        if tpl is None and not panel:
            same = [c for c in vchains if c['bone_type'] == df['bone']]
            tpl = _nearest_chain(d, same, df['root']) or (same or vchains or [None])[0]
        rec = bytearray(0x64)
        if tpl is not None:
            rec[:0x48] = d[tpl['record']:tpl['record'] + 0x48]
            shapes = u(tpl['record'] + 0x48)
            if like is None and not panel:
                shapes = _coll_list_for_chain(d, chains, int(df['bone']), df['root']) or shapes
            rest = float(np.linalg.norm(struct.unpack_from('>3f', d, tpl['record'] + 0x24)))
        else:
            rec[3] = 1
            auto = _chain_auto_settings(BONES_NAMES[int(df['bone'])], float(df['len']) * nj)
            for name, off in NEWCHAIN_FIELDS:
                struct.pack_into('>f', rec, off, auto[name])
            shapes = leg_list if panel and not report.get('_panel_shapes') else None
            rest = auto['rest']
        if df.get('rest') is not None:
            rest = float(df['rest'])
        rec[0], rec[1] = nj, int(df['bone'])
        struct.pack_into('>f', rec, 4, float(df['len']))
        d0 = np.array(df['dirs'][0], dtype=np.float64)
        d0 = d0 / max(np.linalg.norm(d0), 1e-9)
        struct.pack_into('>3f', rec, 0x14, *(float(x) for x in df['root']))
        struct.pack_into('>3f', rec, 0x24, *(float(x) * rest for x in d0))
        for name, off in NEWCHAIN_FIELDS:
            if name in df.get('params', {}):
                struct.pack_into('>f', rec, off, float(df['params'][name]))
        cblob, dblob, npts = bytearray(), bytearray(), 0
        for j in range(nj):
            R, t, _zl = frames[j]
            for pos, words in per_joint[j].items():
                e = R.T @ (np.array(pos, dtype=np.float64) - t)
                cblob += struct.pack('>4f', float(e[0]), float(e[1]), float(e[2]), 0.0)
                for k, w in enumerate(words):
                    dblob += struct.pack('>L', w | (1 if k + 1 < len(words) else 0))
                npts += 1
            cblob += struct.pack('>4f', 999.0, 0.0, 0.0, 0.0)
        df['panel'] = panel
        built.append((df, rec, shapes, cblob, dblob, npts))
    if not built:
        return cat, 0
    ntype1 = sum(1 for c in chains)
    if ntype1 + len(built) > 120:
        report['warnings'].append("%d swing chains: the game has room for 128 per fighter (with the extra part's)"
                                  % (ntype1 + len(built)))
    # 1) the list entries, right before the list's end marker (a costume
    # without swing data gets a list of its own before MPV / the cloth)
    base = u(8)
    if base:
        T = base
        while d[T] != 0xFF:
            T += 8
        n1 = _align(8 * len(built) + 8, 0x100)
        d = bytearray(_cat_insert_swing(d, T, n1))
        # the copied collision lists lie behind the list: they moved too
        built = [(df, rec, (sh + n1 if sh is not None and base + sh >= T else sh), cb, db, n_)
                 for df, rec, sh, cb, db, n_ in built]
    else:
        T = u(0xC) or u(0x14) or _align(len(d), 0x100)
        d.extend(bytes(max(0, T - len(d))))
        d = bytearray(_cat_insert_swing(d, T, _align(8 * len(built) + 8, 0x100)))
        struct.pack_into('>L', d, 8, T)
        base = T
    d[T + 8 * len(built)] = 0xFF
    # 2) records and lists before MPV (or the cloth chunk, or the file end)
    A = u(0xC) or u(0x14)
    if not A:
        d.extend(bytes(_align(len(d), 0x100) - len(d)))
        A = len(d)
    blob, recs = bytearray(), []
    pad = lambda b: b.extend(bytes(_align(len(b), 16) - len(b)))
    for df, rec, shapes, cblob, dblob, npts in built:
        r_at = len(blob)
        blob += rec
        pad(blob)
        out_at = len(blob)
        blob += struct.pack('>L', 0xFFFE0000 | (int(df['obj']) & 0x7FF))
        pad(blob)
        # A chain on Chest / Head with a template list gets its own:
        # the template's shapes + the fitted torso (cri02's scarf fell
        # through her chest with cri00's two neck capsules only)
        _bn_ = BONES_NAMES[int(df['bone'])] if int(df['bone']) < len(BONES_NAMES) else ""
        _own = None
        # v3.68.0: + the shapes added in Blender for this chain
        _extra = (report.get('_user_coll') or {}).get(int(df['id']), b'')
        _torso_ = _bn_ in ("Chest", "Head") and report.get('_torso_shape')
        if shapes is not None and (_torso_ or _extra):
            _own = bytearray()
            at_ = base + shapes
            while at_ + 0x1C <= len(d) and d[at_ + 1] != 0xFF and len(_own) < 0x1C * 48:
                _own += d[at_:at_ + 0x1C]
                at_ += 0x1C
            if _torso_:
                _own += report['_torso_shape']
            _own += _extra
            shapes = None
        if shapes is None:
            shapes_at = len(blob)
            if _own is not None:
                blob += _own
            # Long Chest chains too (kat's 46 cm scarf tails went
            # through her hips / thighs in game); the shapes name their bones
            # Panels too (no leg list in the file: aya01's)
            # Panels: the legs only, fitted to the model
            if _own is not None:
                pass
            elif df.get('panel') and report.get('_panel_shapes'):
                blob += report['_panel_shapes']
            elif (not report.get('_coll_none') and BONES_NAMES[int(df['bone'])] in ("Hips", "Chest")
                    and (BONES_NAMES[int(df['bone'])] == "Hips"
                         or float(df['len']) * len(df['dirs']) >= NEWCHAIN_SHORT_PANEL)):
                blob += NEWCHAIN_HIPS_SHAPES
            if _own is None:
                blob += _extra
            blob += bytes([0, 0xFF]) + bytes(0x1A)
            pad(blob)
        c_at = len(blob)
        blob += cblob
        w_at = len(blob)
        blob += dblob
        e_at = len(blob)
        blob += struct.pack('>2L', 0xFFFFFFFF, 0)
        pad(blob)
        recs.append((r_at, out_at, shapes_at if shapes is None else None, shapes, c_at, w_at, e_at, df, npts))
    n2 = _align(len(blob), 0x100)
    d = bytearray(_cat_insert_swing(d, A, n2))
    d[A:A + len(blob)] = blob
    rel = lambda x: A + x - base
    for k, (r_at, out_at, sh_at, shapes, c_at, w_at, e_at, df, npts) in enumerate(recs):
        r = A + r_at
        struct.pack_into('>L', d, r + 0x48, rel(sh_at) if sh_at is not None else shapes)
        struct.pack_into('>5L', d, r + 0x4C, rel(out_at), rel(c_at), rel(w_at), rel(e_at), 0)
        struct.pack_into('>L', d, r + 0x60, 0)
        struct.pack_into('>BBBBL', d, T + 8 * k, 1, 0, 0, 0, rel(r_at))
        report['warnings'].append("physics chain %s: made (%d joints on %s, %d points)" % (
            df['name'], len(df['dirs']), BONES_NAMES[int(df['bone'])] if int(df['bone']) < len(BONES_NAMES)
            else df['bone'], npts))
    return bytes(d), len(built)
