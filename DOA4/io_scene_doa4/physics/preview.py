"""The physics preview: the game's chain step, run while the timeline plays."""

import os
import struct
import time

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

from ..exporting.originals import _source_tpr_bytes
from ..exporting.scene import _body_bone, _file_pieces, _iter_model_objects
from ..formats.bones import BONES_NAMES
from .chain_bones import _newchain_bones, _newchain_frames, _swing_chain_bones
from .chain_presets import NEWCHAIN_FIELDS
from .chain_settings import _chain_settings, _model_col_of_armature, _orig_rest_dir, _orig_settings
from .collision_shapes import _coll_cache_prepare, _coll_clean_name, _coll_live_list, _newchain_coll_plan
from .model_cat import _arm_cat, _model_cat


# ---------------------------------------------------------------------------
# Physics Preview - the game's chain step (82338668 reset / 82338C30
# step / 82339498 shapes / 82338208 floor; DOA4 Decomp chr_phys.c) run on the
# chains made in Blender while the animation plays. Game space (y up), one
# step per 1/60 s, the body bones' game frames from the pieces' placements.
# Blender then bends the chain bones to the simulated segments (its own
# skinning blends weights; the game moves each vertex with one joint).
# ---------------------------------------------------------------------------
_PHYS_PREVIEW = {}
_G_C = Matrix(((1, 0, 0, 0), (0, 0, 1, 0), (0, -1, 0, 0), (0, 0, 0, 1)))     # Blender -> game axes
_G_CI = _G_C.inverted()


def _phys_shape(t, p, a):
    """82339758.. shapes on p (game local, list of 3), a = 6 floats. 1 = moved."""
    import math as _m
    def push(idx, d, ln, r):
        s_ = 1.0 if ln == 0.0 else (r - ln) / ln
        for k_, i_ in enumerate(idx):
            p[i_] += d[k_] * s_
    if t == 0:
        d = [p[0] - a[0], a[1] - p[0], p[1] - a[2], a[3] - p[1], p[2] - a[4], a[5] - p[2]]
        if min(d) < 0:
            return 0
        k = min(range(5), key=lambda i: (d[i], i))
        if d[5] < min(d[:5]):
            p[2] += d[5]
            return 1
        m_ = d[k]
        if k == 0: p[0] -= m_
        elif k == 1: p[0] += m_
        elif k == 2: p[1] -= m_
        elif k == 3: p[1] += m_
        else: p[2] -= m_
        return 1
    if t == 1:
        if not (a[0] < p[0] < a[1] and a[2] < p[1] < a[3] and a[4] < p[2] < a[5]):
            return 0
        r = (a[5] - a[4]) * 0.5
        d = [0.0, 0.0, p[2] - (a[4] + r)]
        if p[0] > a[1] - r: d[0] = p[0] - (a[1] - r)
        elif p[0] < a[0] + r: d[0] = p[0] - (a[0] + r)
        if p[1] > a[3] - r: d[1] = p[1] - (a[3] - r)
        elif p[1] < a[2] + r: d[1] = p[1] - (a[2] + r)
        ln = _m.sqrt(sum(x * x for x in d))
        if ln >= r:
            return 0
        push((0, 1, 2), d, ln, r)
        return 1
    if t in (2, 6):
        k = int(a[0])
        ax, u, w = (0, 2, 1) if k < 1 else (1, 0, 2) if k == 1 else (2, 0, 1)
        d = [p[u] - a[1], 0.0, p[w] - a[2]]
        if p[ax] > a[5]: d[1] = p[ax] - a[5]
        elif p[ax] < a[4]: d[1] = p[ax] - a[4]
        ln = _m.sqrt(sum(x * x for x in d))
        if (ln >= a[3]) if t == 2 else (ln <= a[3]):
            return 0
        push((u, ax, w), d, ln, a[3])
        return 1
    if t == 3:
        d = [p[0] - a[0], p[1] - a[1], p[2] - a[2]]
        ln = _m.sqrt(sum(x * x for x in d))
        if ln >= a[3]:
            return 0
        push((0, 1, 2), d, ln, a[3])
        return 1
    if t == 4:
        q = [(p[0] - a[0]) / a[3], (p[1] - a[1]) / a[4], (p[2] - a[2]) / a[5]]
        ln = _m.sqrt(sum(x * x for x in q))
        if ln >= 1.0:
            return 0
        s_ = 1.0 if ln == 0.0 else (1.0 - ln) / ln
        for k in range(3):
            p[k] += q[k] * s_ * a[3 + k]
        return 1
    if t == 5:
        hit = 0
        for k in range(3):
            if p[k] < a[2 * k]: p[k] = a[2 * k]; hit = 1
            elif p[k] > a[2 * k + 1]: p[k] = a[2 * k + 1]; hit = 1
        return hit
    if t == 7:
        d = [p[0] - a[0], p[1] - a[1], 0.0]
        if p[2] > a[5]: d[2] = p[2] - a[5]; r = a[3]
        elif p[2] < a[4]: d[2] = p[2] - a[4]; r = a[2]
        else: r = (p[2] - a[4]) / (a[5] - a[4]) * (a[3] - a[2]) + a[2]
        ln = _m.sqrt(sum(x * x for x in d))
        if ln >= r:
            return 0
        push((0, 1, 2), d, ln, r)
        return 1
    return 0


def _phys_rot_local(axis, angle):
    """Column-vector rotation for the game's pre_rotate (0x10000 = 360 deg)."""
    import math as _m
    return Matrix.Rotation(angle * (2.0 * _m.pi / 65536.0), 4, 'XYZ'[axis])


def _phys_frames(arm_obj, st):
    """{fighter bone index or 0x80+n: game world matrix (column vectors)} now."""
    W = arm_obj.matrix_world
    W0i = st['W0'].inverted()
    out = {}
    for i, (bname, place) in st['frames'].items():
        pb = arm_obj.pose.bones.get(bname)
        if pb is None:
            continue
        motion = W @ pb.matrix @ pb.bone.matrix_local.inverted() @ W0i
        out[i] = _G_C @ motion @ place @ _G_CI
    for src, dst, rx, ry, rz in ((8, 0x84, 0, -0x4000, 0), (4, 0x85, 0, 0x4000, 0), (6, 0x82, -0x4000, 0, -0x4000),
                                 (7, 0x83, -0x4000, 0x8000, 0x4000), (14, 0x88, 0, 0x4000, 0),
                                 (10, 0x89, 0, -0x4000, 0), (12, 0x86, -0x4000, 0, 0x4000),
                                 (13, 0x87, -0x4000, 0x8000, -0x4000)):
        if src in out:
            out[dst] = out[src] @ _phys_rot_local(0, -rx) @ _phys_rot_local(1, -ry) @ _phys_rot_local(2, -rz)
    return out


def _phys_on(scene):
    return bool(getattr(scene, "doa_phys_preview", False) or getattr(scene, "doa_phys_preview_orig", False))


def _phys_previewed(arm_obj, scene):
    """v3.69.0: {('new', chain) / ('orig', file chain): bones} previewed in scene."""
    out = {}
    if getattr(scene, "doa_phys_preview", False):
        out.update({('new', k): v for k, v in _newchain_bones(arm_obj).items()})
    if getattr(scene, "doa_phys_preview_orig", False):
        out.update({('orig', k): v for k, v in _swing_chain_bones(arm_obj).items()})
    return out


def _phys_rest_all(arm_obj):
    """Every preview-able bone (new chains, the file's swing chains) back to rest."""
    for d in (_newchain_bones(arm_obj), _swing_chain_bones(arm_obj)):
        for b in d.values():
            for bb in b:
                pb = arm_obj.pose.bones.get(bb.name)
                if pb is not None:
                    pb.matrix_basis = Matrix()


def _phys_build(arm_obj, scene=None):
    """Preview state: per chain its settings, root / rest direction in its body
    bone's game frame, shapes; the frames of the fighter bones."""
    col = _model_col_of_armature(arm_obj)
    if col is None:
        return None
    src = str(col.get('DOA_TPR_FILE', ""))
    cat = _model_cat(col)
    try:
        raw, _b = _source_tpr_bytes(col, src)
        clean = str(col.get("DOA_MODEL_NAME", os.path.splitext(os.path.basename(src))[0]))
        pieces = _file_pieces(raw, 0x0C, cat, clean, arm_obj)
    except Exception as exc:
        print("DOA4 physics preview: %s" % exc)
        return None
    by_joint = {}
    for k, pc in sorted(pieces.items()):
        if pc.get('joint') and pc['tier'] == 'high':
            by_joint.setdefault(pc['joint'], Matrix(pc['placement']))
    frames = {}
    for i, n in enumerate(BONES_NAMES[:15]):
        bn = next((b.name for b in arm_obj.data.bones if b.name.endswith("-" + n) and "DOA_HIELAY_INDEX" in b
                   and not b.name.startswith(("lo-", "sh-"))), None)
        if bn is None:
            continue
        place = by_joint.get(bn) or (arm_obj.matrix_world @ arm_obj.data.bones[bn].matrix_local)
        frames[i] = (bn, place)
    W = arm_obj.matrix_world
    chains = []
    try:
        catb = open(cat, 'rb').read() if cat and os.path.isfile(cat) else b''
    except OSError:
        catb = b''
    for (kind_, cid), bones in sorted(_phys_previewed(arm_obj, scene or bpy.context.scene).items(),
                                      key=lambda kv: (kv[0][0] != 'orig', kv[0][1])):
        b0 = bones[0]
        heads = [W @ b.head_local for b in bones]
        if kind_ == 'orig':
            # The file's chain as the game runs it - the record's
            # settings, pivot and rest direction (body bone frame)
            rec = int(b0["DOA_SWING_CAT_RECORD"])
            if not catb or rec + 0x68 > len(catb) or catb[rec + 1] not in frames:
                continue
            bi = catb[rec + 1]
            f_ = lambda o: struct.unpack_from('>f', catb, rec + o)[0]
            cfg = {n_: f_(o_) for n_, o_ in NEWCHAIN_FIELDS}
            rv = Vector(struct.unpack_from('>3f', catb, rec + 0x24))
            cfg['rest'] = rv.length
            vecs = []
            for i, b in enumerate(bones):
                own = W @ b.tail_local - heads[i]
                vecs.append(heads[i + 1] - heads[i] if i + 1 < len(bones) and
                            (heads[i + 1] - heads[i]).length > 1e-6 else own)
            d0 = rv.normalized() if rv.length > 1e-9 else Vector(
                _orig_rest_dir(arm_obj, _coll_clean_name(arm_obj), catb, rec, bones))
            # the frames the file's vertex offsets were made in (the imported
            # joints = 8233B068's segment frames of the bind pose, game axes)
            _G0 = _G_C @ frames[bi][1] @ _G_CI
            _r0 = np.array(tuple(_G0 @ Vector(struct.unpack_from('>3f', catb, rec + 0x14))), dtype=np.float64)
            _tj = [np.array(tuple(_G_C @ h), dtype=np.float64) for h in heads]
            _dirs = [_tj[0] - _r0] + [_tj[i] - _tj[i - 1] for i in range(1, len(_tj))]
            bind = []
            for R_, t_, _z in _newchain_frames(_r0, _dirs):
                M_ = Matrix.Identity(4)
                for r_ in range(3):
                    for k_ in range(3):
                        M_[r_][k_] = float(R_[r_, k_])
                    M_[r_][3] = float(t_[r_])
                bind.append(M_.inverted())
            chains.append({'cid': cid, 'rec': rec, 'bones': [b.name for b in bones], 'bone': bi,
                           'len': max(f_(4), 1e-4), 'root': Vector(struct.unpack_from('>3f', catb, rec + 0x14)),
                           'd0': d0, 'dir': rv.copy(), 'cfg': cfg, 'shapes': [], 'rest_vecs': vecs,
                           'rest_heads': heads, 'body': frames[bi][0], 'seg': None, 'bind': bind})
            continue
        body = _body_bone(arm_obj, b0.parent.name) if b0.parent else None
        bname = str(body or "").split('-', 1)[-1]
        if bname not in BONES_NAMES or BONES_NAMES.index(bname) not in frames:
            continue
        bi = BONES_NAMES.index(bname)
        vecs = []
        for i, b in enumerate(bones):
            own = W @ b.tail_local - heads[i]
            if i + 1 < len(bones) and (heads[i + 1] - heads[i]).length > 1e-6:
                vecs.append(heads[i + 1] - heads[i])
            elif vecs and (own.length < 1e-9 or own.dot(vecs[-1]) < 0.5 * own.length * vecs[-1].length):
                vecs.append(vecs[-1].normalized() * max(own.length, 1e-6))
            else:
                vecs.append(own)
        L = sum(v.length for v in vecs) / len(vecs)
        place = frames[bi][1]
        G0 = _G_C @ place @ _G_CI
        Gi = G0.inverted()
        root = Gi @ (_G_C @ heads[0])
        d0 = (Gi.to_3x3() @ (_G_C.to_3x3() @ vecs[0])).normalized()
        cfg = _chain_settings(arm_obj, bones)
        shapes = []           # The export's list (_phys_coll_refresh)
        chains.append({'cid': cid, 'bones': [b.name for b in bones], 'bone': bi, 'len': L, 'root': root,
                       'd0': d0, 'dir': d0 * cfg['rest'], 'cfg': cfg, 'shapes': shapes, 'rest_vecs': vecs,
                       'rest_heads': heads, 'body': frames[bi][0], 'seg': None})
    lo = min((W @ Vector(c)).z for o in _iter_model_objects(col) if o.type == 'MESH' and len(o.data.vertices)
             and "DOA_COLL_LIST" not in o for c in o.bound_box) \
        if any(o.type == 'MESH' for o in _iter_model_objects(col)) else -1.0
    st = {'frames': frames, 'chains': chains, 'floor': lo, 'last': None, 'W0': W.copy(), 'cat': catb}
    _phys_coll_refresh(arm_obj, st, True)
    return st


def _coll_scene_sig(objs):
    """What the collision objects look like now (moved / scaled /
    edited / added / deleted / retargeted)."""
    out = []
    for o in objs:
        if o.type != 'MESH' or "DOA_COLL_LIST" not in o:
            continue
        if o.mode == 'EDIT':
            try:
                o.update_from_editmode()          # Vertex moves act live too
            except Exception:
                pass
        try:
            co = np.empty(len(o.data.vertices) * 3, dtype=np.float32)
            o.data.vertices.foreach_get("co", co)
            cs = round(float(co.sum()), 5)
        except Exception:
            cs = 0.0
        out.append((o.name, tuple(round(x, 5) for r in o.matrix_basis for x in r),
                    tuple(round(x, 5) for r in o.matrix_parent_inverse for x in r), o.parent_bone,
                    len(o.data.vertices), cs, int(o["DOA_COLL_LIST"]), str(o.get("DOA_COLL_CHAINS", "")),
                    int(o.get("DOA_COLL_TYPE", 0)), int(o.get("DOA_COLL_BONE", 0))))
    return tuple(sorted(out))


def _phys_coll_refresh(arm_obj, st, force=False):
    """Each previewed chain's shapes = the list the export writes
    for it, from the collision objects as they are (checked 3x a second)."""
    now = time.perf_counter()
    if not force and now - st.get('coll_t', 0.0) < (0.05 if _phys_modal_running() else 0.3):
        return
    st['coll_t'] = now
    col = _model_col_of_armature(arm_obj)
    objs = list(_iter_model_objects(col)) if col is not None else []
    sig = _coll_scene_sig(objs)
    if not force and sig == st.get('coll_sig'):
        return
    st['coll_sig'] = sig
    cache = st.setdefault('coll_cache', {})
    cache.pop('live', None)
    cache.pop('by_list', None)
    clean = (str(col.get("DOA_CLEAN_NAME", "")) if col is not None else "") or _coll_clean_name(arm_obj)
    bmap = _newchain_bones(arm_obj)
    for c in st['chains']:
        if c.get('rec') is not None:
            # A file chain: its own list (record +0x48), as edited
            try:
                _coll_cache_prepare(st.get('cat', b''), objs, cache)
                lo_ = struct.unpack_from('>L', st['cat'], c['rec'] + 0x48)[0]
                c['shapes'] = [(e[0], e[1], struct.unpack_from('>6f', e, 4))
                               for e in _coll_live_list(arm_obj, clean, cache, lo_)] if lo_ else []
            except Exception as exc:
                print("DOA4 physics preview: collisions of file chain %s: %s" % (c.get('cid'), exc))
            continue
        bones = bmap.get(c.get('cid'))
        if not bones:
            continue
        try:
            plan = _newchain_coll_plan(arm_obj, clean, st.get('cat', b''), objs, c['cid'], bones, c['bone'],
                                       c['len'], cache)
        except Exception as exc:
            print("DOA4 physics preview: collisions of chain %s: %s" % (c.get('cid'), exc))
            continue
        c['shapes'] = [(e[0], e[1], struct.unpack_from('>6f', e, 4)) for e, _src in plan]


def _phys_preview_reset(arm_obj):
    _PHYS_PREVIEW.pop(arm_obj.name, None)


def _phys_live_settings(arm_obj, c):
    """The chain's settings as they are now (sliders act at once)."""
    if c.get('rec') is not None:
        b0 = arm_obj.data.bones.get(c['bones'][0])
        cfg = _orig_settings(_arm_cat(arm_obj)[0], c['rec'], b0) if b0 is not None else {}
        if cfg:                 # As edited in the panel
            if 'rest' in cfg:
                c['dir'] = c['d0'] * cfg['rest']
            c['cfg'] = dict(c['cfg'], **cfg)
        return
    bones = [arm_obj.data.bones.get(n) for n in c['bones']]
    if all(b is not None for b in bones):
        c['cfg'] = _chain_settings(arm_obj, bones)
        c['dir'] = c['d0'] * c['cfg']['rest']


def _phys_step(c, G, floor_y, reset):
    import math as _m
    cfg = c['cfg']
    B = G.get(c['bone'])
    if B is None:
        return
    p = B @ c['root']
    rd = B.to_3x3() @ c['dir']
    L = c['len']
    n = len(c['bones'])

    def collide(p0, seg):
        if not c['shapes']:
            return seg
        q = [p0[k] + seg[k] for k in range(3)]
        cur, hit, moved, local, Mi = None, 0, False, None, None
        sh = c['shapes']
        for i_, (b_, t_, a_) in enumerate(sh):
            if b_ != cur:
                cur = b_
                M = G.get(b_)
                Mi = M.inverted() if M is not None else None
                local = list(Mi @ Vector(q)) if Mi is not None else None
                hit = 0
            if local is not None:
                hit |= _phys_shape(t_, local, a_)
            nxt = sh[i_ + 1][0] if i_ + 1 < len(sh) else None
            if local is not None and (nxt is None or (nxt != cur and hit)):
                q = list(G[cur] @ Vector(local))
                moved = True
        return [q[k] - p0[k] for k in range(3)] if moved else seg

    def floor_limit(v, py):
        v[1] = max(-L, min(L, v[1]))
        if py + v[1] < floor_y:
            d = floor_y - py
            if py < floor_y and d > L:
                v[0], v[1], v[2] = 0.0, L, 0.0
            else:
                v[1] = 0.0
                if v[0] == 0.0 and v[2] == 0.0:
                    v[0] = 1.0
                ln = _m.sqrt(v[0] * v[0] + v[2] * v[2]) or 1.0
                f = _m.sqrt(abs(L * L - d * d)) / ln
                v[0] *= f
                v[2] *= f
                v[1] = d
        return v

    if reset or c['seg'] is None:
        segs = []
        stiff = cfg['stiffness']
        decay = cfg['stiff_decay']
        rdv = Vector(rd)
        pp = Vector(p)
        for i in range(n):
            vy = -(cfg['gravity'] * 0.5)
            if 0.0 <= cfg['damping'] < 1.0:
                vy /= 1.0 - cfg['damping']
            t = Vector((rdv.x, rdv.y + vy, rdv.z))
            pull = segs[i - 1]['dir'] if i else rdv
            d = (pull - t) * stiff + t
            d = d.normalized() * L if d.length > 0 else Vector((0.0, -L, 0.0))
            rdv = rdv * decay
            d = Vector(collide(pp, list(d)))
            d = Vector(floor_limit(list(d), pp.y))
            segs.append({'pos': pp.copy(), 'dir': d, 'vel': Vector((0.0, vy, 0.0)), 'prev': Vector()})
            pp = pp + d
        c['seg'] = segs
        return
    g = cfg['gravity'] * 0.5
    stiff, decay, maxm = cfg['stiffness'], cfg['stiff_decay'], cfg['max_move']
    rdv = Vector(rd)
    target = rdv.copy()
    pp = Vector(p)
    for s_ in c['seg']:
        rest = rdv.copy()
        rdv = rdv * decay
        a = s_['pos'] - pp
        s_['vel'] = (s_['vel'] + a - s_['prev']) * cfg['damping']
        s_['prev'] = a
        s_['vel'].y -= g
        v = a * cfg['follow'] + s_['vel'] + rest + (target - s_['dir']) * stiff
        if v.length > maxm:
            v = v * (maxm / v.length)
        d = s_['dir'] + v
        d = d * (L / d.length) if d.length > 0 else d
        d = Vector(collide(pp, list(d)))
        d = Vector(floor_limit(list(d), pp.y))
        s_['dir'] = d
        s_['pos'] = pp.copy()
        pp = pp + d
        target = d.copy()


def _phys_pose(arm_obj, st, G, keep_selected=False):
    """Bend the chain bones onto the simulated segments. v3.47.0: only bones
    whose pose changes are written (settled chains write nothing), and with
    keep_selected the bones being moved by hand are left alone."""
    W = arm_obj.matrix_world
    Wi = W.inverted()
    W0 = st['W0']
    for c in st['chains']:
        if not c['seg']:
            continue
        pbody = arm_obj.pose.bones.get(c['body'])
        motion = W @ pbody.matrix @ pbody.bone.matrix_local.inverted() @ W0.inverted()
        mrot = motion.to_quaternion()
        parent_pose = None
        parent_rest = None
        for j, bn in enumerate(c['bones']):
            pb = arm_obj.pose.bones.get(bn)
            if pb is None:
                break
            sim_head = _G_CI @ c['seg'][j]['pos']
            sim_dir = _G_CI.to_3x3() @ c['seg'][j]['dir']
            rest_dir = mrot @ c['rest_vecs'][j]
            q = rest_dir.rotation_difference(sim_dir) if rest_dir.length > 1e-9 and sim_dir.length > 1e-9 else Quaternion()
            rot = (q @ mrot).to_matrix() @ (W0 @ pb.bone.matrix_local).to_3x3()
            world = Matrix.Translation(sim_head) @ rot.to_4x4()
            if c.get('bind'):
                # A file chain - its bone follows its game segment
                # frame (sim) from the bind frame it was imported in
                if j == 0:
                    _sf = _newchain_frames(np.array(tuple(c['seg'][0]['pos']), dtype=np.float64),
                                           [np.array(tuple(s_['dir']), dtype=np.float64) for s_ in c['seg']])
                if j < len(_sf) and j < len(c['bind']):
                    R_, t_, _z = _sf[j]
                    Ms = Matrix.Identity(4)
                    for r_ in range(3):
                        for k_ in range(3):
                            Ms[r_][k_] = float(R_[r_, k_])
                        Ms[r_][3] = float(t_[r_])
                    world = _G_CI @ Ms @ c['bind'][j] @ _G_C @ W0 @ pb.bone.matrix_local
            pose = Wi @ world
            rest = pb.bone.matrix_local
            if pb.parent is None:
                basis = rest.inverted() @ pose
            else:
                ppose = parent_pose if j > 0 else pb.parent.matrix
                prest = parent_rest if j > 0 else pb.parent.bone.matrix_local
                basis = (ppose @ prest.inverted() @ rest).inverted() @ pose
            if not (keep_selected and getattr(pb.bone, "select", getattr(pb, "select", False))):
                old = pb.matrix_basis
                if any(abs(old[i][k] - basis[i][k]) > 1e-6 for i in range(4) for k in range(4)):
                    pb.matrix_basis = basis
            parent_pose, parent_rest = pose, rest


@bpy.app.handlers.persistent
def _doa_phys_frame(scene, _dg=None):
    if not _phys_on(scene):
        return
    fps = scene.render.fps / max(scene.render.fps_base, 1e-6)
    steps = max(1, int(round(60.0 / max(fps, 1.0))))
    for arm_obj in [o for o in scene.objects if o.type == 'ARMATURE' and _phys_previewed(o, scene)]:
        st = _PHYS_PREVIEW.get(arm_obj.name)
        if st is None:
            # bones back to their modelled pose first
            _phys_rest_all(arm_obj)
            st = _phys_build(arm_obj, scene)
            if st is None:
                continue
            _PHYS_PREVIEW[arm_obj.name] = st
        f = scene.frame_current
        reset = st['last'] is None or f <= scene.frame_start or f < st['last'] or f - st['last'] > 8
        G = _phys_frames(arm_obj, st)
        floor_y = st['floor'] + 0.003
        _phys_coll_refresh(arm_obj, st)
        for c in st['chains']:
            _phys_live_settings(arm_obj, c)
            if reset:
                _phys_step(c, G, floor_y, True)
            else:
                for _i in range(steps * (f - st['last'])):
                    _phys_step(c, G, floor_y, False)
        st['last'] = f
        st['tick'] = time.perf_counter()
        _phys_pose(arm_obj, st, G)


def _phys_modal_running():
    """A modal operator (moving / rotating something) is running."""
    try:
        return any(len(w.modal_operators) for w in bpy.context.window_manager.windows)
    except Exception:
        return False


_PHYS_BUSY = [False]


def _phys_tick(scene, keep_selected):
    """One real-time update of every previewed armature in scene: as many
    60 Hz steps as the time since the last one (at most 4)."""
    if _PHYS_BUSY[0]:
        return
    _PHYS_BUSY[0] = True
    try:
        now = time.perf_counter()
        for arm_obj in [o for o in scene.objects if o.type == 'ARMATURE' and _phys_previewed(o, scene)]:
            st = _PHYS_PREVIEW.get(arm_obj.name)
            if st is None:
                _PHYS_BUSY[0] = False
                _doa_phys_frame(scene)
                _PHYS_BUSY[0] = True
                continue
            _phys_coll_refresh(arm_obj, st)      # Before the time check
            n = int(round((now - st.get('tick', now)) * 60.0))
            if n <= 0:
                continue
            st['tick'] = now
            G = _phys_frames(arm_obj, st)
            floor_y = st['floor'] + 0.003
            for c in st['chains']:
                _phys_live_settings(arm_obj, c)
                for _i in range(min(n, 4)):
                    _phys_step(c, G, floor_y, c['seg'] is None)
            _phys_pose(arm_obj, st, G, keep_selected)
    finally:
        _PHYS_BUSY[0] = False


@bpy.app.handlers.persistent
def _doa_phys_depsgraph(scene, _dg=None):
    """While something is being moved, the step runs here - after
    Blender has evaluated each mouse move - so the move is never fought;
    the bones being moved are left alone."""
    if not _phys_on(scene):
        return
    # A collision shape changed (dragged, gizmo, typed value, edit
    # mode): the previews take it now, not at the next 0.3 s check
    try:
        hit = _dg is not None and any(
            isinstance(u.id, bpy.types.Object) and "DOA_COLL_LIST" in u.id.original
            or isinstance(u.id, bpy.types.Mesh) and any("DOA_COLL_LIST" in o for o in bpy.data.objects
                                                        if o.data is u.id.original)
            for u in _dg.updates)
    except Exception:
        hit = False
    if hit:
        for st_ in _PHYS_PREVIEW.values():
            st_['coll_t'] = 0.0
    if _phys_modal_running() or hit:
        _phys_tick(scene, True)


def _doa_phys_timer():
    """Real time - while the animation is not playing the chains
    keep simulating at 60 steps a second on the current pose: move the hips
    (or any body bone) in Pose Mode, change a setting, and they react."""
    on = [sc for sc in bpy.data.scenes if _phys_on(sc)]
    if not on:
        return None
    try:
        playing = any(w.screen.is_animation_playing for w in bpy.context.window_manager.windows)
    except Exception:
        playing = False
    if not playing and not _phys_modal_running():
        for scene in on:
            _phys_tick(scene, False)
        try:
            for w in bpy.context.window_manager.windows:
                for a in w.screen.areas:
                    if a.type == 'VIEW_3D':
                        a.tag_redraw()
        except Exception:
            pass
    return 1.0 / 60.0


def _phys_preview_toggle(self, context):
    _PHYS_PREVIEW.clear()
    for arm_obj in [o for o in self.objects if o.type == 'ARMATURE']:
        _phys_rest_all(arm_obj)
    if _phys_on(self):
        _doa_phys_frame(self)
        if not bpy.app.timers.is_registered(_doa_phys_timer):
            bpy.app.timers.register(_doa_phys_timer, first_interval=1.0 / 60.0)


class DOA_OT_phys_preview_reset(bpy.types.Operator):
    bl_idname = "doa.phys_preview_reset"
    bl_label = "Restart Preview"
    bl_description = "Put the hair and cloth back to their starting position"

    def execute(self, context):
        _PHYS_PREVIEW.clear()
        _doa_phys_frame(context.scene)
        return {'FINISHED'}
