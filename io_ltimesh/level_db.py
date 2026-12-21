"""Stage camera settings in level.db.bin (no bpy).

level.db.bin is a generic BIN object database: 0x40 header, blob, relocation
groups (kind 0 = pointer fixups, kind 1 = class-id words, one per object),
object/type descriptors, pointer list.  Each object starts with its class id
(Bob Jenkins lookup2 of the class name, initval 0x9e3779b9) and is the raw
memory image of the C++ object, so values can be edited in place.

The fighting camera of a stage is a Game::camBehaviorThreeAngle object (the
2-player camera; most stages also have a Game::camBehaviorFourPlayer).  Field
meanings were read from the game code and by comparing all retail stages:
  +0x0C  field of view (degrees)
  +0x40  -> float[count] camera yaw angles (degrees), +0x44 count
  +0x48  -> per angle (sin a, 0, -cos a, 0), derived
  +0x98  0.5 / tan(fov / 2), derived;  +0x9C scales with it
  +0xC0  start view direction (from angle[0] and the pitch), derived
  +0x100 pitch (degrees, looking down)           [three-angle camera]
  FourPlayer: +0xA0 pitch, +0x100 yaw (degrees)
Other values are exposed by offset with the best guess at their meaning.
"""
from __future__ import annotations

import math
import struct
from typing import Dict, List, Tuple

THREE_ANGLE = 0xFF434612
FOUR_PLAYER = 0xA202922A
CLASS_NAMES = {THREE_ANGLE: "Two-player camera", FOUR_PLAYER: "Four-player camera"}

# (key, offset, label, kind)  kind: f = float, i = int
FIELDS = {
    THREE_ANGLE: [
        ("fov", 0x0C, "Field of view (deg)", "f"),
        ("pitch", 0x100, "Pitch, looking down (deg)", "f"),
        ("follow_a", 0x88, "Follow speed A (0.35-0.6)", "f"),
        ("follow_b", 0x8C, "Follow speed B (0.3-1)", "f"),
        ("dist_a", 0xA0, "Distance setting A (2-20)", "f"),
        ("dist_b", 0xA4, "Distance setting B (4-15)", "f"),
        ("dist_c", 0xA8, "Distance setting C (8-20)", "f"),
        ("dist_d", 0xAC, "Distance setting D (10-30)", "f"),
        ("height", 0xB8, "Height setting (5-30)", "f"),
        ("offset", 0xBC, "Offset setting (-2..2)", "f"),
    ],
    FOUR_PLAYER: [
        ("fov", 0x0C, "Field of view (deg)", "f"),
        ("pitch", 0xA0, "Pitch, looking down (deg)", "f"),
        ("yaw", 0x100, "Yaw (deg)", "f"),
        ("follow_a", 0x88, "Follow speed A", "f"),
        ("follow_b", 0x8C, "Follow speed B", "f"),
        ("dist_d", 0xAC, "Distance setting (8-10)", "f"),
    ],
}


def _u32(d, o):
    return struct.unpack_from("<I", d, o)[0]


def _f32(d, o):
    return struct.unpack_from("<f", d, o)[0]


def find_cameras(data: bytes) -> List[Tuple[int, int]]:
    """[(file offset of object, class id)] for the stage camera objects."""
    if len(data) < 0x40:
        raise ValueError("level.db.bin is too small")
    ds, gc, pc, oc, tc = _u32(data, 0x10), _u32(data, 0x18), _u32(data, 0x1C), _u32(data, 0x24), _u32(data, 0x2C)
    g = 0x40 + ds
    kinds = [_u32(data, g + i * 16) for i in range(gc)]
    counts = [_u32(data, g + i * 16 + 4) for i in range(gc)]
    pl = g + gc * 16 + oc * 0x80 + tc * 0x40
    if pl + pc * 4 > len(data):
        raise ValueError("level.db.bin layout not recognised")
    ptrs = [_u32(data, pl + i * 4) for i in range(pc)]
    out, off = [], 0
    for k, c in zip(kinds, counts):
        if k == 1:
            for o in ptrs[off:off + c]:
                cid = _u32(data, 0x40 + o)
                if cid in FIELDS:
                    out.append((0x40 + o, cid))
        off += c
    return out


def read(path: str) -> List[dict]:
    data = open(path, "rb").read()
    cams = []
    for base, cid in find_cameras(data):
        cam = {"offset": base, "class": cid, "name": CLASS_NAMES[cid], "values": {}}
        for key, off, _label, kind in FIELDS[cid]:
            cam["values"][key] = _u32(data, base + off) if kind == "i" else _f32(data, base + off)
        n, ap = _u32(data, base + 0x44), _u32(data, base + 0x40)
        cam["angles"] = [_f32(data, 0x40 + ap + i * 4) for i in range(min(n, 16))] if ap else []
        cams.append(cam)
    return cams


def write(path: str, dest: str, cams: List[dict]) -> List[str]:
    """Write edited cameras (same list shape as read()) in place."""
    d = bytearray(open(path, "rb").read())
    found = dict(find_cameras(bytes(d)))
    report = []
    for cam in cams:
        base, cid = cam["offset"], cam["class"]
        if found.get(base) != cid:
            raise ValueError("level.db.bin changed since the camera settings were read")
        v = cam["values"]
        old_fov = _f32(d, base + 0x0C)
        pitch_off = 0x100 if cid == THREE_ANGLE else 0xA0
        old_pitch, old_yaw4 = _f32(d, base + pitch_off), _f32(d, base + 0x100)
        n0, ap0 = _u32(d, base + 0x44), _u32(d, base + 0x40)
        old_angles = [_f32(d, 0x40 + ap0 + i * 4) for i in range(n0)] if ap0 else []
        for key, off, _label, kind in FIELDS[cid]:
            if key in v:
                struct.pack_into("<I" if kind == "i" else "<f", d, base + off, v[key])
        # derived values the game reads from the file
        fov = float(v.get("fov", old_fov))
        if abs(fov - old_fov) > 1e-6 and 1.0 <= fov < 179.0:
            k_old, k_new = _f32(d, base + 0x98), 0.5 / math.tan(math.radians(fov) / 2.0)
            struct.pack_into("<f", d, base + 0x98, k_new)
            if abs(k_old) > 1e-9:
                struct.pack_into("<f", d, base + 0x9C, _f32(d, base + 0x9C) * k_new / k_old)
        n, ap, dp = _u32(d, base + 0x44), _u32(d, base + 0x40), _u32(d, base + 0x48)
        angles = list(cam.get("angles") or [])[:n]
        for i, a in enumerate(angles):
            if i < len(old_angles) and abs(float(a) - old_angles[i]) < 1e-4:
                continue                              # unchanged: keep the file's exact values
            struct.pack_into("<f", d, 0x40 + ap + i * 4, float(a))
            if dp and cid == THREE_ANGLE:
                r = math.radians(a)
                struct.pack_into("<4f", d, 0x40 + dp + i * 16, math.sin(r), 0.0, -math.cos(r), 0.0)
        pitch_key = "pitch"
        yaw = (_f32(d, 0x40 + ap) if (ap and n) else 180.0) if cid == THREE_ANGLE else _f32(d, base + 0x100)
        pitch = _f32(d, base + (0x100 if cid == THREE_ANGLE else 0xA0))
        changed = (abs(pitch - old_pitch) > 1e-4 or
                   (cid == THREE_ANGLE and angles[:1] and old_angles[:1] and abs(angles[0] - old_angles[0]) > 1e-4) or
                   (cid == FOUR_PLAYER and abs(_f32(d, base + 0x100) - old_yaw4) > 1e-4))
        ry, rp = math.radians(yaw), math.radians(pitch)
        if changed:
          struct.pack_into("<4f", d, base + 0xC0, -math.sin(ry) * math.cos(rp), -math.sin(rp),
                         math.cos(ry) * math.cos(rp), _f32(d, base + 0xCC))
        report.append(f"{cam['name']}: fov {fov:g}, pitch {pitch:g}" + (f", angles {angles}" if angles else ""))
        del pitch_key
    open(dest, "wb").write(bytes(d))
    return report
