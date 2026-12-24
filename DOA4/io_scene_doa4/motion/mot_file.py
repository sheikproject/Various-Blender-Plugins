"""Reading motions (.mot)."""

from collections import Counter
import math
import struct

import numpy as np


# ---------------------------------------------------------------------------
# .mot motions - see the v3.22.0 changelog for how this was decoded
# ---------------------------------------------------------------------------
MOT_KEY_HALFWORDS = {0: 5, 1: 2, 2: 3, 3: 4}   # header & 3 -> key size
MOT_TIME_PER_FRAME = 4                          # key times are 1/240 s; 60 fps
MOT_ANGLE = 2.0 * math.pi / 65536.0
MOT_DISTANCE = 1.0 / 10000.0                    # metres per unit
_MOT_A3 = np.array(((1.0, 0, 0), (0, 0, -1.0), (0, 1.0, 0)))  # game -> Blender axes
_MOT_LIMBS = {  # first channel: (upper, lower, end, side, kind)
    12: ("RightArm", "RightForeArm", "RightHand", -1, "arm"),
    20: ("LeftArm", "LeftForeArm", "LeftHand", 1, "arm"),
    28: ("RightUpLeg", "RightLeg", "RightFoot", -1, "leg"),
    36: ("LeftUpLeg", "LeftLeg", "LeftFoot", 1, "leg"),
}
MOT_BODY_BONES = (("Hips", "Chest", "Head") + tuple(n for v in _MOT_LIMBS.values() for n in v[:3])
                  + ("LeftForeArmTwist", "RightForeArmTwist"))


def parse_mot(filename):
    """Read a DOA4 .mot file -> {slot_index: [track, ...]} for every used
    slot; a track is a list of (time, value, extra_halfwords, key_type).
    Slots that point at the file's shared empty motion are left out."""
    with open(filename, "rb") as f:
        d = f.read()
    u32 = lambda o: struct.unpack_from(">L", d, o)[0]
    table_end = u32(0)
    slots, n = [], 0
    while 4 * n < table_end and table_end <= u32(4 * n) < len(d):
        slots.append(u32(4 * n))
        n += 1
    empty = Counter(slots).most_common(1)[0][0] if slots else None

    def track(a):
        keys, t, p = [], 0, a
        for _ in range(8192):
            hd, lo = struct.unpack_from(">HH", d, p)
            v = ((hd >> 12) << 16) | lo
            if v & 0x80000:
                v -= 0x100000
            dur, typ = hd & 0xFFC, hd & 3
            if dur == 0:
                keys.append((t, v, (), typ))
                return keys
            m = MOT_KEY_HALFWORDS[typ]
            extra = struct.unpack_from(">%dH" % (m - 2), d, p + 4) if m > 2 else ()
            keys.append((t, v, extra, typ))
            t += dur
            p += 2 * m
        raise ValueError("unterminated .mot track at 0x%X" % a)

    cache, motions = {}, {}
    for i, mo in enumerate(slots):
        if mo == empty and Counter(slots)[empty] > 1:
            continue
        if mo not in cache:
            ptrs, p = [], mo
            while p + 4 <= len(d) and 0x10 <= u32(p) < mo and u32(p) % 4 == 0:
                ptrs.append(u32(p))
                p += 4
            cache[mo] = [track(a) for a in ptrs]
        motions[i] = cache[mo]
    return motions


def _mot_sample(keys, t):
    """Linear interpolation (the 24/16-bit tangents are not decoded yet)."""
    if t <= keys[0][0]:
        return keys[0][1]
    for (t0, v0, _e, _k), (t1, v1, _e1, _k1) in zip(keys, keys[1:]):
        if t <= t1:
            return v0 + (v1 - v0) * (t - t0) / max(t1 - t0, 1)
    return keys[-1][1]


def _mot_euler(ax, ay, az):
    """Game-axis rotation R = Rz @ Ry @ Rx from 16-bit angle units (order
    measured: root ZYX scores 0.92 vs <=0.88 for other orders)."""
    def r(axis, a):
        c, s = math.cos(a), math.sin(a)
        if axis == 0:
            return np.array(((1, 0, 0), (0, c, -s), (0, s, c)))
        if axis == 1:
            return np.array(((c, 0, s), (0, 1, 0), (-s, 0, c)))
        return np.array(((c, -s, 0), (s, c, 0), (0, 0, 1)))
    m = r(2, az * MOT_ANGLE) @ r(1, ay * MOT_ANGLE) @ r(0, ax * MOT_ANGLE)
    return _MOT_A3 @ m @ _MOT_A3.T


def _mot_frame(x, y):
    x = x / np.linalg.norm(x)
    y = y - x * np.dot(x, y)
    y = y / np.linalg.norm(y)
    return np.column_stack([x, y, np.cross(x, y)])


def _mot_rodrigues(axis, ang):
    a = axis / np.linalg.norm(axis)
    K = np.array(((0, -a[2], a[1]), (a[2], 0, -a[0]), (-a[1], a[0], 0)))
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def _mot_delta(R, new_pivot, rest_pivot):
    D = np.eye(4)
    D[:3, :3] = R
    D[:3, 3] = new_pivot - R @ rest_pivot
    return D


def mot_solve_pose(v, rest_head, ground):
    """One frame. v(channel) -> value; rest_head(name) -> armature-space rest
    head (np.array) or None. Returns {body bone: 4x4 armature-space delta}.
    Channels: 0-2 root position (x, y, z; y = height above ground), 3-5 root
    rotation, 6-8 Chest, 9-11 Head (local), then per limb (12 right hand, 20
    left hand, 28 right foot, 36 left foot): target x, y, z (x/z relative to
    the root, y above ground), end-bone rotation x, y, z (world), one angle
    not decoded yet, pole angle (knee/elbow swivel about the joint->target
    axis, measured from the pelvis/chest outward axis)."""
    out = {}
    lift = np.array((0.0, 0.0, ground))
    root = np.array((v(0), -v(2), v(1))) * MOT_DISTANCE - lift
    Rr = _mot_euler(v(3), v(4), v(5))
    out["Hips"] = Dh = _mot_delta(Rr, root, rest_head("Hips"))
    c0 = rest_head("Chest")
    Rc = Rr @ _mot_euler(v(6), v(7), v(8))
    out["Chest"] = Dc = _mot_delta(Rc, (Dh @ np.append(c0, 1))[:3], c0)
    h0 = rest_head("Head")
    if h0 is not None:
        out["Head"] = _mot_delta(Rc @ _mot_euler(v(9), v(10), v(11)), (Dc @ np.append(h0, 1))[:3], h0)
    for g, (up, lo, end, side, kind) in _MOT_LIMBS.items():
        Dp, Rp = (Dc, Rc) if kind == "arm" else (Dh, Rr)
        H0, K0, T0 = rest_head(up), rest_head(lo), rest_head(end)
        if H0 is None or K0 is None or T0 is None:
            continue
        H = (Dp @ np.append(H0, 1))[:3]
        T = np.array((v(0) + v(g), -(v(2) + v(g + 2)), v(g + 1))) * MOT_DISTANCE - lift
        L1, L2 = np.linalg.norm(K0 - H0), np.linalg.norm(T0 - K0)
        dv = T - H
        dist = float(np.clip(np.linalg.norm(dv), abs(L1 - L2) + 1e-4, L1 + L2 - 1e-4))
        u = dv / max(np.linalg.norm(dv), 1e-9)
        pole = _mot_rodrigues(-u, v(g + 7) * MOT_ANGLE) @ (Rp @ np.array((side, 0.0, 0.0)))
        pole -= u * np.dot(pole, u)
        pole /= max(np.linalg.norm(pole), 1e-9)
        a = (L1 * L1 - L2 * L2 + dist * dist) / (2 * dist)
        K = H + u * a + pole * math.sqrt(max(L1 * L1 - a * a, 0.0))
        Tc = H + u * dist
        rest_pole = np.array((0, -1.0, 0)) if kind == "leg" else np.array((0, 1.0, 0))
        out[up] = _mot_delta(_mot_frame(K - H, pole) @ _mot_frame(K0 - H0, rest_pole).T, H, H0)
        out[lo] = _mot_delta(_mot_frame(Tc - K, pole) @ _mot_frame(T0 - K0, rest_pole).T, K, K0)
        out[end] = _mot_delta(_mot_euler(v(g + 3), v(g + 4), v(g + 5)), Tc, T0)
        if kind == "arm" and rest_head(lo + "Twist") is not None:
            # forearm twist: forearm rotation + the hand's roll about the
            # forearm axis (swing-twist split of hand relative to forearm)
            Rf, Rh = out[lo][:3, :3], out[end][:3, :3]
            ax = (T0 - K0) / np.linalg.norm(T0 - K0)
            Rrel = Rf.T @ Rh
            w = math.sqrt(max(1.0 + np.trace(Rrel), 1e-12)) / 2.0
            vq = np.array((Rrel[2, 1] - Rrel[1, 2], Rrel[0, 2] - Rrel[2, 0], Rrel[1, 0] - Rrel[0, 1])) / (4.0 * w)
            ang = 2.0 * math.atan2(float(np.dot(vq, ax)), w)
            out[lo + "Twist"] = _mot_delta(Rf @ _mot_rodrigues(ax, ang), Tc, T0)
    return out
