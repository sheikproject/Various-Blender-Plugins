"""Face, finger and lip shapes during a motion."""

import os
import struct

import bpy
import numpy as np

from ..faces.morphs import _mpp_has, _mpp_key, _mpp_of_key
from ..formats.cat_morphs import _cat_pose_maps, mpp_decode_entry, parse_cat_mpv_mpp
from .pose import MOT_CHAR_IDS
from ..physics.chain_settings import _model_col_of_armature


# ---------------------------------------------------------------------------
# Finger / face shape keys of a motion (doa4.xex, emulator-checked).
# Nothing in a .mot drives them: every motion slot has a move script in the
# character program (<char>.bin section 21, script = slot & 0x3FF; run by
# 8240CE58 once per frame, 'op 1 N' waits for motion frame N) and its ops set
#   hands  0x4C (side, pose, blend) / 0x2E (side, pose) -> 82372370
#   face   0x14 X / 0x42 X / 0x5E X (expression; 0x42 / 0x5E via 82C57E4C)
#          -> 82372CB0, eyes + mouth weight lists (82CE86F8 / 82CE88F0)
#   lips   0x03 hw with hw & 0xF000 == 0x5000 -> lip-sync record
#          ((char | 0x5000) << 16 | hw & 0xFFF) of section 24 (82372EE0)
# Pose ids become MPP morph targets through the costume .cat command 0x500
# ('apa'): [count, ptr, eyes {n, pairs}, mouth {n, pairs}] and the hand entry
# {n, pairs, n, transitions} (82374858); hands blend through the transition
# table (82371ED0 / 82372040), eyes / mouth fade per list entry (82373758,
# 82373880), lip-sync bytes (b - 0x40) / 128 per channel bit b -> pose b + 3
# (82373980 / 82373B90). Hands = the body .cat's first two MPP morphs (MPV
# order), eyes / mouth = the first two of the head file (<char>AA.cat).
# ---------------------------------------------------------------------------

# opcode -> argument count (doa4.xex 0x82C51230; missing = no arguments)
MOVE_SCRIPT_ARGS = {0x0: 2, 0x1: 1, 0x2: 1, 0x3: 1, 0x8: 1, 0xA: 1, 0xC: 1, 0xD: 1, 0x11: 1, 0x12: 1,
                    0x14: 1, 0x15: 1, 0x1F: 1, 0x20: 1, 0x21: 1, 0x22: 1, 0x24: 1, 0x25: 1, 0x26: 1,
                    0x27: 1, 0x28: 1, 0x29: 1, 0x2A: 1, 0x2D: 1, 0x2E: 2, 0x31: 1, 0x32: 1, 0x34: 1,
                    0x35: 1, 0x36: 1, 0x37: 1, 0x38: 1, 0x3B: 1, 0x3C: 1, 0x3D: 1, 0x3E: 1, 0x3F: 1,
                    0x41: 2, 0x42: 1, 0x45: 2, 0x46: 1, 0x47: 1, 0x49: 1, 0x4A: 1, 0x4B: 1, 0x4C: 3,
                    0x4D: 2, 0x51: 1, 0x52: 1, 0x53: 2, 0x55: 1, 0x56: 1, 0x57: 1, 0x58: 1, 0x59: 1,
                    0x5A: 1, 0x5B: 1, 0x5E: 1, 0x62: 1, 0x63: 1, 0x64: 1, 0x65: 2, 0x67: 1, 0x68: 1,
                    0x6A: 2, 0x6B: 1, 0x6D: 1, 0x6E: 1, 0x6F: 2, 0x72: 1, 0x74: 2, 0x75: 3, 0x76: 1,
                    0x77: 1, 0x78: 1, 0x79: 1, 0x7A: 1, 0x7B: 1, 0x7C: 1, 0x7D: 1, 0x7E: 1, 0x80: 1,
                    0x82: 1, 0x83: 2, 0x85: 2, 0x86: 2, 0x87: 3, 0x89: 2, 0x8A: 2, 0x8B: 2, 0x8C: 2,
                    0x8D: 2, 0x8E: 2, 0x8F: 3, 0x90: 1, 0x91: 1, 0x92: 1, 0x93: 2, 0x95: 1, 0x96: 2,
                    0x97: 1, 0x98: 1, 0x9A: 1, 0x9B: 3, 0x9C: 1, 0x9D: 1, 0x9E: 2, 0x9F: 1, 0x6800: 1,
                    0x6801: 1, 0x6804: 2, 0x6805: 2, 0x6900: 1, 0x6901: 1, 0x7781: 1, 0x7782: 2,
                    0x7783: 3, 0xFFFD: 1}


# expression id -> (eyes list, mouth list) of (pose, frames, weight); ids 0-7
# (82CE86F8) and 0x2000-0x2009 (82CE88F0)
_FACE_LISTS_A = (
    (((0, 8, 1.0), (0, 0, 0.0)), ((0, 8, 1.0), (0, 0, 0.0))),
    (((1, 8, 1.0), (0, 0, 0.0)), ((2, 8, 0.4), (0, 0, 0.0))),
    (((0, 8, 1.0), (0, 0, 0.0)), ((0, 8, 1.0), (0, 0, 0.0))),
    (((0, 8, 1.0), (0, 0, 0.0)), ((0, 8, 1.0), (0, 0, 0.0))),
    (((0, 3, 1.0), (1, 4, 1.0), (0, 5, 1.0), (0, 0, 0.0)), None),
    (((0, 3, 1.0), (1, 4, 1.0), (0, 10, 1.0), (0, 10, 1.0), (1, 4, 1.0), (0, 5, 1.0), (0, 0, 0.0)), None),
    (((0, 3, 1.0), (1, 4, 1.0), (1, 4, 1.0), (0, 5, 1.0), (0, 0, 0.0)), None),
    (((0, 8, 1.0), (0, 0, 0.0)), ((0, 8, 1.0), (0, 0, 0.0))))
_FACE_LISTS_B = (
    (None, ((2, 8, 1.0), (2, 8, 0.4), (2, 6, 1.0), (2, 8, 0.4), (2, 4, 1.0), (2, 8, 0.4), (2, 8, 1.0),
            (2, 8, 0.4), (0, 6, 1.0), (0, 0, 0.0))),
    (None, ((2, 4, 0.5), (0, 0, 0.0))),
    (((0, 8, 1.0), (0, 0, 0.0)), ((0, 8, 1.0), (0, 0, 0.0))),
    (None, ((0, 4, 1.0), (0, 0, 0.0))),
    (None, ((2, 6, 1.0), (2, 6, 0.4), (2, 6, 1.0), (2, 6, 0.4), (0, 6, 1.0), (0, 0, 0.0))),
    (None, ((2, 8, 1.0), (2, 4, 1.0), (0, 8, 1.0), (0, 0, 0.0))),
    (None, ((2, 8, 1.0), (2, 8, 0.4), (2, 8, 1.0), (2, 8, 0.4), (0, 8, 1.0), (0, 0, 0.0))),
    (None, ((2, 4, 1.0), (2, 4, 0.4), (2, 4, 1.0), (2, 4, 0.4), (0, 12, 1.0), (0, 0, 0.0))),
    (None, ((2, 6, 1.0), (2, 4, 0.4), (0, 4, 1.0), (0, 0, 0.0))),
    (((1, 4, 1.0), (1, 10, 1.0), (0, 6, 1.0), (0, 0, 0.0)), ((2, 8, 1.0), (2, 4, 1.0), (0, 8, 1.0), (0, 0, 0.0))))
_FACE_EXPR_TABLE = (0x2003, 0x2000, 0x2001, 0x2002, 0x2004, 0x2005, 0x2006, 0x2007)   # 82C57E4C
_BLEND_STEP = 1.00001       # 822BC8A4: per-frame fade step = this / (frames + 1)


def _char_program_path(mot_path):
    """The character program (.bin) next to a .mot: ayane.mot / c_ayane.mot /
    m_ayane.mot -> ayane.bin (leifan.mot -> leifang.bin)."""
    d = os.path.dirname(os.path.abspath(mot_path))
    name = os.path.splitext(os.path.basename(mot_path))[0].lower()
    for pre in ("c_", "m_"):
        if name.startswith(pre):
            name = name[len(pre):]
    for cand in (name, name + "g"):
        p = os.path.join(d, cand + ".bin")
        if os.path.isfile(p):
            return p
    return None


def parse_move_script(data, slot):
    """[(op, args)] of motion slot's move script, or [] (section 21)."""
    try:
        sec = struct.unpack_from(">L", data, 21 * 4)[0]
        p = struct.unpack_from(">L", data, sec + 4 * (slot & 0x3FF))[0]
    except struct.error:
        return []
    out = []
    while 0 < p and p + 2 <= len(data) and len(out) < 4096:
        op = struct.unpack_from(">H", data, p)[0]
        if op == 0xFFFF:
            break
        if op in (0x6666, 0x7777) and not out:
            p += 2
            continue
        n = MOVE_SCRIPT_ARGS.get(op, 0)
        out.append((op, struct.unpack_from(">%dh" % n, data, p + 2) if n else ()))
        p += 2 + 2 * n
    return out


def _char_anime_records(data):
    """{record id: (frames, data offset)} of the program's section 24."""
    out = {}
    try:
        sec = struct.unpack_from(">L", data, 24 * 4)[0]
        n, lst = struct.unpack_from(">LL", data, sec)
        for i in range(min(n, 4096)):
            r = struct.unpack_from(">L", data, lst + 4 * i)[0]
            rid, fr = struct.unpack_from("<LH", data, r)
            out.setdefault(rid, (fr, r + 7))
    except struct.error:
        pass
    return out


def _sim_hand(events, nframes, pmap, trans, nkeys, start_pose=0):
    """Per-frame {key: weight} of one hand (82372040): events {frame: (pose, blend)}."""
    key = lambda pose: min(pmap.get(pose, 0), max(nkeys - 1, 0))
    cur = start_pose
    path, segs, tick, n, active = [key(cur)], 0, 0, 0, False
    wts = {key(cur): 1.0}
    out = []
    for f in range(nframes):
        if f in events:
            pose, blend = events[f]
            fk, tk = key(cur), key(pose)
            if active:                      # restarted mid-blend: from what shows now
                fk = max(wts, key=wts.get)
            cur = pose
            dflt = (-1, -1) if (fk == 0 or tk == 0 or fk == tk) else (0, -1)
            a, b = trans.get((fk, tk), dflt)
            path = [fk] + ([a] if a >= 0 else []) + ([b] if b >= 0 else []) + [tk]
            segs = len(path) - 1
            n = blend if blend >= 0 else 10
            tick, active = 0, True
        if active:
            tick += 1
            t = min(1.0, tick * _BLEND_STEP / (n + 1))
            if tick - 1 >= n:
                active = False
            s = segs * t
            i = min(int(s), segs)
            fr = s - i
            if fr < 0.001:
                k1 = k2 = path[i]
            elif fr > 0.999:
                k1 = k2 = path[min(i + 1, segs)]
            else:
                k1, k2 = path[i], path[i + 1]
            wts = {k1: 1.0} if k1 == k2 else {k1: 1.0 - fr, k2: fr}
        out.append(dict(wts))
    return out


def _sim_face_part(starts, lips, nframes, pmap, nkeys):
    """Per-frame {key: weight} of eyes or mouth: starts {frame: weight list}
    (82373758 / 82373880), lips {frame: (record bytes, offset, frames)} for
    the mouth's lip-sync (82373980 / 82373B90; it wins unless a list fades
    to a non-rest pose that frame)."""
    def key(pose):
        if 8 <= pose < 100:
            pose += 0x5D
        return min(pmap.get(pose, 0), max(nkeys - 1, 0))
    cur, curw, prev, prevw = 0, 1.0, 0, 1.0
    lst, li, need, running, tick, n = None, 0, False, False, 0, 0
    rec, chans = None, {}
    wts = {0: 1.0}
    out = []
    for f in range(nframes):
        if f in starts:
            lst, li, need = starts[f], 0, True
        if f in lips:
            rec, chans = list(lips[f]), {}
        upd_list = 0
        if need and lst is not None and li < len(lst):
            prev, prevw = cur, curw
            cur, frames, curw = lst[li]
            n, tick, running, need = frames, 0, True, False
            li += 1
            if frames == 0:
                lst = None
        if running:
            tick += 1
            t = min(1.0, tick * _BLEND_STEP / (n + 1))
            upd_list = 2 if cur else 1
            if tick - 1 >= n:
                running = False
                need = lst is not None and li < len(lst)
            lw = {}
            for k, w in ((key(cur), curw * t), (key(prev), (1.0 - t) * prevw)):
                lw[k] = lw.get(k, 0.0) + w
            lw[0] = lw.get(0, 0.0) + max(0.0, 1.0 - sum(lw.values()))
        upd_rec = 0
        if rec is not None:
            data, p, left = rec
            m = data[p] if p < len(data) else 0
            p += 1
            if m != 0xFE:
                chans = {}
                b = 0
                while m:
                    if m & 1:
                        chans[b + 3] = ((data[p] if p < len(data) else 0x40) - 0x40) * 0.0078125
                        p += 1
                    m >>= 1
                    b += 1
            left -= 1
            rec = [data, p, left] if left > 0 else None
            upd_rec = 1
            rw = {}
            for pose, w in chans.items():
                k = min(pmap.get(pose, 0), max(nkeys - 1, 0))
                rw[k] = rw.get(k, 0.0) + w
            rw[0] = rw.get(0, 0.0) + max(0.0, 1.0 - sum(rw.values()))
        if upd_list and upd_list > upd_rec:
            wts = lw
        elif upd_rec:
            wts = rw
        out.append(dict(wts))
    return out


def _key_owner_objects(tag, arm_obj, cat_path):
    """Meshes carrying shape keys MPP_0x<tag>_b*: of this armature's model,
    or of a collection imported from cat_path."""
    obs = []
    cat_n = os.path.normcase(os.path.abspath(cat_path)) if cat_path else None
    pre = "MPP_0x%X_b" % tag
    for ob in bpy.data.objects:
        if ob.type != "MESH" or ob.data.shape_keys is None:
            continue
        if not _mpp_has(ob.data, tag):
            continue
        own = ob.find_armature()
        mine = own == arm_obj
        if not mine and cat_n:
            # the model collection holds the file (head models have their own armature)
            cols = list(ob.users_collection)
            mc = _model_col_of_armature(own) if own is not None else None
            if mc is not None:
                cols.append(mc)
            for c in bpy.data.collections:
                if any(c.children.get(x.name) is not None for x in ob.users_collection):
                    cols.append(c)
            for c in cols:
                cc = str(c.get("DOA_CAT_FILE", ""))
                if cc and os.path.normcase(os.path.abspath(cc)) == cat_n:
                    mine = True
        if mine:
            obs.append(ob)
    return obs


def _mpp_morphs(cat_path, min_targets):
    """[(tag, target count)] of a .cat's MPP morphs in MPV order."""
    out = []
    try:
        for e in parse_cat_mpv_mpp(cat_path):
            dec = mpp_decode_entry(e)
            if dec is not None and len(dec["targets"]) >= min_targets:
                out.append((e["tag_offset"], len(dec["targets"])))
    except Exception:
        pass
    return out


def _head_cat_for(prefix, body_cat):
    """<char>AA.cat: an imported collection's, else next to the body .cat."""
    want = (prefix[:3] + "aa.cat").lower()
    for c in bpy.data.collections:
        cc = str(c.get("DOA_CAT_FILE", ""))
        if cc and os.path.basename(cc).lower() == want and os.path.isfile(cc):
            return cc
    if body_cat:
        d = os.path.dirname(os.path.dirname(os.path.abspath(body_cat)))
        for p in (os.path.join(d, prefix[:3] + "AA", prefix[:3] + "AA.cat"),
                  os.path.join(os.path.dirname(os.path.abspath(body_cat)), prefix[:3] + "AA.cat")):
            if os.path.isfile(p):
                return p
    return None


def mot_shape_key_tracks(mot_path, slot, nframes, prefix, body_cat):
    """[(tag, cat path, [per-frame {key: weight}])] for the hands, eyes and
    mouth of motion slot (see the block comment above); [] if the character
    program is missing."""
    bin_path = _char_program_path(mot_path)
    if bin_path is None:
        print("DOA4 import: motion - no character program (.bin) next to %s, no finger / face keys"
              % os.path.basename(mot_path))
        return []
    data = open(bin_path, "rb").read()
    script = parse_move_script(data, slot)
    cid = MOT_CHAR_IDS.get(prefix[:3].lower(), -1)
    default_hand = {0: 1, 3: 1, 2: 0x1D, 0x11: 0x14}.get(cid)
    hands = ({}, {})
    face_starts = ({}, {})
    lips = {}
    anime = None
    frame, skip = 0, 0
    for op, args in script:
        if skip:
            if op == 0x6802:
                skip = 0
            continue
        if op == 0x6800:          # the else-side of a variant block (0x6801 taken)
            skip = 1
            continue
        if op == 0x01 and args:
            frame = max(frame, args[0])
        elif op in (0x4C, 0x2E) and len(args) >= 2:
            side, pose = args[0], args[1]
            blend = args[2] if op == 0x4C else -1
            if pose == 0 and default_hand is not None:
                pose = default_hand
            for s in ((0, 1) if side >= 2 else (side,)):
                if s in (0, 1):
                    hands[s][frame] = (pose, blend)
        elif op in (0x14, 0x42, 0x5E) and args:
            x = args[0]
            if op != 0x14:
                if not 0 <= x < len(_FACE_EXPR_TABLE):
                    continue
                x = _FACE_EXPR_TABLE[x]
            lists = (_FACE_LISTS_A[x] if 0 <= x < len(_FACE_LISTS_A) else
                     _FACE_LISTS_B[x - 0x2000] if 0x2000 <= x < 0x2000 + len(_FACE_LISTS_B) else
                     _FACE_LISTS_A[x - 0x4000] if 0x4000 <= x < 0x4000 + len(_FACE_LISTS_A) else None)
            if lists:
                for part in (0, 1):
                    if lists[part]:
                        face_starts[part][frame] = lists[part]
        elif op == 0x03 and args and (args[0] & 0xF000) == 0x5000 and cid >= 0:
            if anime is None:
                anime = _char_anime_records(data)
            rid = ((cid | 0x5000) << 16) | (args[0] & 0xFFF)
            if rid in anime:
                fr, off = anime[rid]
                lips[frame] = (data, off, fr)
    tracks = []
    maps = _cat_pose_maps(body_cat) if body_cat else _cat_pose_maps("")
    hand_mpp = [m for m in _mpp_morphs(body_cat, 4)][:2] if body_cat else []
    for s, (tag, nt) in enumerate(hand_mpp):
        if hands[s] or maps["hand"]:
            tracks.append((tag, body_cat, _sim_hand(hands[s], nframes, maps["hand"], maps["trans"], nt,
                                                    default_hand or 0)))
    head_cat = _head_cat_for(prefix, body_cat)
    if head_cat:            # also when idle: clears the previous motion's face keys
        face_mpp = _mpp_morphs(head_cat, 2)[:2]
        for part, (tag, nt) in enumerate(face_mpp):
            tracks.append((tag, head_cat, _sim_face_part(face_starts[part], lips if part == 1 else {},
                                                         nframes, maps["eyes" if part == 0 else "mouth"], nt)))
    print("DOA4 import: motion %d script (%s): %d hand, %d face, %d lip-sync event(s)"
          % (slot, os.path.basename(bin_path), len(hands[0]) + len(hands[1]),
             len(face_starts[0]) + len(face_starts[1]), len(lips)))
    return tracks


def _bake_shape_key_tracks(tracks, arm_obj, start_frame, action_name):
    """Key MPP_0x<tag>_b<key + 1> = weight per frame on every mesh carrying
    them (Key datablock actions; key 0 is the rest pose)."""
    n_keys = 0
    for tag, cat_path, frames in tracks:
        used = sorted({k for fw in frames for k in fw if k > 0})
        for ob in _key_owner_objects(tag, arm_obj, cat_path):
            key = ob.data.shape_keys
            kb = key.key_blocks
            old = key.animation_data.action if key.animation_data else None
            if old is not None and old.get("DOA_MOT_SK") and not old.use_fake_user:
                key.animation_data.action = None
                if old.users == 0:
                    bpy.data.actions.remove(old)
            act = None
            for k in used:
                kb_ = _mpp_key(ob.data, tag, k + 1)
                if kb_ is None:
                    continue
                name = kb_.name
                if act is None:
                    act = bpy.data.actions.new("%s_%s" % (action_name, ob.name))
                    act["DOA_MOT_SK"] = 1
                    key.animation_data_create()
                    key.animation_data.action = act
                path = 'key_blocks["%s"].value' % name
                try:
                    fc = act.fcurves.new(path, index=0)
                except AttributeError:   # Blender 5 layered actions
                    fc = act.fcurve_ensure_for_datablock(key, path, index=0)
                vals = np.array([fw.get(k, 0.0) for fw in frames], dtype=np.float32)
                fc.keyframe_points.add(len(vals))
                co = np.empty(len(vals) * 2, dtype=np.float32)
                co[0::2] = np.arange(len(vals), dtype=np.float32) + start_frame
                co[1::2] = vals
                fc.keyframe_points.foreach_set("co", co)
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"
                fc.update()
                n_keys += 1
            for b in kb:     # keys this motion leaves alone go back to rest
                t_ = _mpp_of_key(ob.data, b.name)
                if t_ and t_[0] == tag and act is not None and t_[1] - 1 not in used:
                    b.value = 0.0
    return n_keys
