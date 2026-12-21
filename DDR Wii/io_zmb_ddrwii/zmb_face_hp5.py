"""Convert HP2/HP3/HP4 character faces to the HP5 (DDR II) layout.

HP2-HP4 heads draw the eyes and mouth as a CHILD pass on top of a skin root
pass:

    root   (skin texture, UV set 0 = batch p4)
      child (+0x15 frame set 1 eyes / 2 mouth, blend 0x83, alpha overlay
             frames, UV set 1 = batch p5 of the 32-byte batch records)

HP5 heads (and the HP4 characters Konami re-shipped in HP5, e.g. HP4
CHR7100 -> HP5 CHR20800) make the frame set the ROOT pass instead:

    root   (+0x15 frame set, blend 0, opaque frames with the skin baked in,
            UV set = the old UV set 1, 20-byte batch records)

This module performs that conversion:

* ZMB: the face child replaces its root record (keeping the root's culling
  and shading), other children of that root are kept, and every submesh
  drawn with that root has its batch table rewritten in place as 20-byte
  records whose UV stream is the old p5.
* TPL: every eye/mouth frame is composited over the skin that the root pass
  showed underneath it.  The skin is looked up through the mesh (frame UV ->
  triangle -> skin UV), exactly like the game drew the two passes, and the
  result is stored opaque as CMPR, as HP5 does.

Pure Python + numpy, usable inside and outside Blender.
"""
from __future__ import annotations

import glob
import os
import re
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import zmb_format
from . import zmb_tpl
from . import zmb_wii

FRAME_SET_EYES, FRAME_SET_MOUTH = 1, 2


def _u32(d, o):
    return struct.unpack_from(">I", d, o)[0]


def _u16(d, o):
    return struct.unpack_from(">H", d, o)[0]


@dataclass
class FaceSet:
    root_index: int
    root_off: int
    child_off: int
    kind: int                      # 1 eyes, 2 mouth
    skin_slot: int                 # texture the root pass showed
    frame_slots: List[int]
    other_children: List[int] = field(default_factory=list)
    submeshes: List[int] = field(default_factory=list)   # descriptor offsets


# ─────────────────────────────────────────────────────────────────────────────
# Analysis
# ─────────────────────────────────────────────────────────────────────────────

def _material_layout(d: bytes):
    mt = _u32(d, 0x1C)
    if not mt:
        return None
    count = _u32(d, mt)
    version = struct.unpack_from(">f", d, mt + 4)[0]
    return count, (0x50 if version >= 3.0 else 0x38), _u32(d, mt + 8)


def _slots(d: bytes, rec: int) -> List[int]:
    n, p = d[rec + 0x17], _u32(d, rec + 0x18)
    return [_u32(d, p + 4 * i) for i in range(n)] if p and n else []


def _submesh_descriptors(d: bytes) -> List[int]:
    out = []
    nh = _u32(d, 0x20)
    for i in range(max(0, _u32(d, nh) - 1)):
        base = nh + 0xB0 + i * 0xA0
        if base + 0xA0 > len(d) or d[base] == 0:
            continue
        ns, sp = _u16(d, base + 0x9A), _u32(d, base + 0x9C)
        if 1 <= ns <= 64 and sp >= 0x40 and sp + ns * 0x40 <= len(d):
            out.extend(sp + k * 0x40 for k in range(ns))
    return out


def find_face_sets(d: bytes) -> List[FaceSet]:
    """Eye/mouth frame sets stored as child passes (the HP2-HP4 layout)."""
    layout = _material_layout(d)
    if layout is None:
        return []
    count, size, rp = layout
    sets = []
    for r in range(count):
        root = rp + r * size
        nch, chp = _u16(d, root + 0x2A), _u32(d, root + 0x2C)
        children = [chp + c * size for c in range(nch)] if chp else []
        faces = [c for c in children if d[c + 0x15] in (FRAME_SET_EYES, FRAME_SET_MOUTH)]
        if not faces:
            continue
        if len(faces) > 1:
            raise ValueError(f"material {r} has {len(faces)} eye/mouth child passes")
        child = faces[0]
        skin = _slots(d, root)
        sets.append(FaceSet(
            root_index=r, root_off=root, child_off=child, kind=d[child + 0x15],
            skin_slot=skin[0] if skin else -1, frame_slots=_slots(d, child),
            other_children=[c for c in children if c != child]))
    if sets:
        by_root = {s.root_index: s for s in sets}
        for sd in _submesh_descriptors(d):
            s = by_root.get(_u32(d, sd))
            if s is not None:
                s.submeshes.append(sd)
        _check_exclusive_slots(d, sets, count, size, rp)
    return sets


def _check_exclusive_slots(d, sets, count, size, rp):
    """Frame images get rewritten, so nothing else may show them."""
    frame = {slot: s for s in sets for slot in s.frame_slots}
    face_children = {s.child_off for s in sets}
    for r in range(count):
        root = rp + r * size
        recs = [root]
        nch, chp = _u16(d, root + 0x2A), _u32(d, root + 0x2C)
        recs += [chp + c * size for c in range(nch)] if chp else []
        for rec in recs:
            if rec in face_children:
                continue
            shared = [x for x in _slots(d, rec) if x in frame]
            if shared:
                raise ValueError(
                    f"texture slot(s) {shared} are eye/mouth frames but material {r} "
                    "also uses them; baking would change that material too")


def is_hp5_layout(d: bytes) -> bool:
    layout = _material_layout(d)
    if layout is None:
        return False
    count, size, rp = layout
    return any(d[rp + r * size + 0x15] in (1, 2) for r in range(count))


# ─────────────────────────────────────────────────────────────────────────────
# ZMB rewrite
# ─────────────────────────────────────────────────────────────────────────────

def convert_zmb(d: bytes, sets: List[FaceSet]) -> bytes:
    out = bytearray(d)
    layout = _material_layout(d)
    _count, size, _rp = layout
    for s in sets:
        root = bytes(d[s.root_off:s.root_off + size])
        rec = bytearray(d[s.child_off:s.child_off + size])
        rec[0x10] = root[0x10]          # shaded
        rec[0x11] = root[0x11]          # no-cull belongs to the surface
        rec[0x12] = 0x00                # opaque, Z write, no alpha test (HP5)
        rec[0x16] = 0x00                # HP5 face roots keep this clear
        if s.other_children:
            # keep the remaining children (e.g. a reflection) contiguous where
            # the old child array started
            start = _u32(d, s.root_off + 0x2C)
            for k, c in enumerate(s.other_children):
                out[start + k * size:start + (k + 1) * size] = d[c:c + size]
            struct.pack_into(">H", rec, 0x2A, len(s.other_children))
            struct.pack_into(">I", rec, 0x2C, start)
        else:
            struct.pack_into(">H", rec, 0x2A, 0)
            struct.pack_into(">I", rec, 0x2C, 0)
        out[s.root_off:s.root_off + size] = rec
        for sd in s.submeshes:
            _rewrite_batches_uv2(out, d, sd)
    return bytes(out)


def _rewrite_batches_uv2(out: bytearray, d: bytes, sd: int) -> None:
    flags = _u32(d, sd + 4)
    count, table = _u32(d, sd + 8), _u32(d, sd + 0x20)
    if not (flags >> 16):
        raise ValueError(f"submesh 0x{sd:X} has no second UV stream (20-byte batches)")
    records = []
    for b in range(count):
        o = table + b * 32
        ci, p1, p2, p3, p4, p5 = struct.unpack_from(">6I", d, o)
        records.append(struct.pack(">5I", ci, p1, p2, p3, p5 or p4))
    blob = b"".join(records)
    out[table:table + count * 32] = blob + bytes(count * 32 - len(blob))
    struct.pack_into(">I", out, sd + 4, flags & 0xFFFF)


# ─────────────────────────────────────────────────────────────────────────────
# Texture bake
# ─────────────────────────────────────────────────────────────────────────────

def _triangles(d: bytes, sets: List[FaceSet]) -> Dict[int, list]:
    """root index -> [(uv1 corners 3x2, uv2 corners 3x2)] from the source ZMB."""
    z = zmb_format.parse(d)
    wanted = {s.root_index for s in sets}
    tris: Dict[int, list] = {r: [] for r in wanted}
    for mn in z.mesh_nodes:
        for sm in mn.submeshes:
            if sm.material_index not in wanted:
                continue
            _v, _loops, faces, uv1, *_ = zmb_format.build_indexed_mesh(sm)
            uv2 = zmb_format.build_uv2_loops(sm)
            if not uv2:
                continue
            for start, n in faces:
                tris[sm.material_index].append((
                    np.array(uv1[start:start + 3], np.float64),
                    np.array(uv2[start:start + 3], np.float64)))
    return tris


def _wrap_index(i, n, mode):
    if mode == zmb_tpl.GX_REPEAT:
        return np.mod(i, n)
    if mode == zmb_tpl.GX_MIRROR:
        m = np.mod(i, 2 * n)
        return np.where(m < n, m, 2 * n - 1 - m)
    return np.clip(i, 0, n - 1)


def _sample(img, image, uv):
    """Bilinear GX-style sample of an (H, W, 4) image at UVs (N, 2)."""
    h, w = img.shape[:2]
    x = uv[:, 0] * w - 0.5
    y = uv[:, 1] * h - 0.5
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    xs = [_wrap_index(x0, w, image.wrap_s), _wrap_index(x0 + 1, w, image.wrap_s)]
    ys = [_wrap_index(y0, h, image.wrap_t), _wrap_index(y0 + 1, h, image.wrap_t)]
    f = img.astype(np.float64)
    top = f[ys[0], xs[0]] * (1 - fx) + f[ys[0], xs[1]] * fx
    bot = f[ys[1], xs[0]] * (1 - fx) + f[ys[1], xs[1]] * fx
    return top * (1 - fy) + bot * fy


def _skin_under_frame(w, h, frame_image, tris, skin_img, skin_image):
    """Skin RGBA (H, W, 4) as the root pass showed it under every frame texel."""
    acc = np.zeros((h, w, 4), np.float64)
    hits = np.zeros((h, w), np.float64)
    eps = 1e-6
    for uv1, uv2 in tris:
        p = uv2 * (w, h) - 0.5                   # texel-centre coordinates
        x_lo, x_hi = int(np.floor(p[:, 0].min())), int(np.ceil(p[:, 0].max()))
        y_lo, y_hi = int(np.floor(p[:, 1].min())), int(np.ceil(p[:, 1].max()))
        if (x_hi - x_lo + 1) * (y_hi - y_lo + 1) > 4 * w * h:
            continue
        xs, ys = np.meshgrid(np.arange(x_lo, x_hi + 1), np.arange(y_lo, y_hi + 1))
        xs, ys = xs.ravel(), ys.ravel()
        (ax, ay), (bx, by), (cx, cy) = p
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-12:
            continue
        l0 = ((by - cy) * (xs - cx) + (cx - bx) * (ys - cy)) / den
        l1 = ((cy - ay) * (xs - cx) + (ax - cx) * (ys - cy)) / den
        l2 = 1.0 - l0 - l1
        inside = (l0 >= -eps) & (l1 >= -eps) & (l2 >= -eps)
        if not inside.any():
            continue
        xs, ys = xs[inside], ys[inside]
        bary = np.stack([l0[inside], l1[inside], l2[inside]], 1)
        skin_uv = bary @ uv1
        colors = _sample(skin_img, skin_image, skin_uv)
        if frame_image.wrap_s == zmb_tpl.GX_CLAMP or frame_image.wrap_t == zmb_tpl.GX_CLAMP:
            ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
            xs, ys, colors = xs[ok], ys[ok], colors[ok]
        xi = _wrap_index(xs, w, frame_image.wrap_s)
        yi = _wrap_index(ys, h, frame_image.wrap_t)
        np.add.at(acc, (yi, xi), colors)
        np.add.at(hits, (yi, xi), 1.0)
    covered = hits > 0
    out = np.zeros_like(acc)
    out[covered] = acc[covered] / hits[covered][:, None]
    return _dilate(out, covered)


def _dilate(img, covered, max_steps=4096):
    """Fill texels no triangle reaches from their covered neighbours, so the
    filtered/mipmapped edges of the frame keep the skin colour."""
    img = img.copy()
    covered = covered.copy()
    if not covered.any():
        return img
    for _ in range(max_steps):
        if covered.all():
            break
        s = np.zeros_like(img)
        n = np.zeros(covered.shape, np.float64)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            m = np.roll(np.roll(covered, dy, 0), dx, 1)
            v = np.roll(np.roll(img, dy, 0), dx, 1)
            s += v * m[..., None]
            n += m
        grow = (~covered) & (n > 0)
        if not grow.any():
            break
        img[grow] = s[grow] / n[grow][:, None]
        covered |= grow
    return img


def bake_tpl(tpl_bytes: bytes, zmb_bytes: bytes, sets: List[FaceSet]) -> Tuple[bytes, List[str]]:
    tpl = zmb_tpl.parse_bytes(tpl_bytes)
    if tpl is None:
        raise ValueError("not a TPL")
    entries = zmb_tpl.entries_from(tpl)
    tris = _triangles(zmb_bytes, sets)
    log = []
    for s in sets:
        if not (0 <= s.skin_slot < len(tpl.images)):
            raise ValueError(f"skin slot {s.skin_slot} is not in the TPL "
                             f"({len(tpl.images)} images)")
        skin_image = tpl.images[s.skin_slot]
        skin_img = zmb_tpl.decode_rgba(tpl, skin_image)
        if not tris[s.root_index]:
            raise ValueError(f"material {s.root_index}: no geometry with a second UV set")
        cache = {}
        for slot in s.frame_slots:
            if not (0 <= slot < len(tpl.images)):
                raise ValueError(f"frame slot {slot} is not in the TPL")
            image = tpl.images[slot]
            frame = zmb_tpl.decode_rgba(tpl, image).astype(np.float64)
            h, w = frame.shape[:2]
            key = (w, h, image.wrap_s, image.wrap_t)
            if key not in cache:
                cache[key] = _skin_under_frame(w, h, image, tris[s.root_index],
                                               skin_img, skin_image)
            skin = cache[key]
            a = frame[..., 3:4] / 255.0
            rgb = frame[..., :3] * a + skin[..., :3] * (1.0 - a)
            rgba = np.concatenate([rgb, np.full((h, w, 1), 255.0)], -1)
            rgba = np.clip(np.rint(rgba), 0, 255).astype(np.uint8)
            entries[slot] = zmb_tpl.make_entry(rgba, 14, like=entries[slot])
            log.append(f"slot {slot}: {('eyes', 'mouth')[s.kind - 1]} frame "
                       f"{w}x{h} baked over skin slot {s.skin_slot}")
    return zmb_tpl.build_tpl(entries), log


# ─────────────────────────────────────────────────────────────────────────────
# Character .bin helpers
# ─────────────────────────────────────────────────────────────────────────────

def _has_head(path: str) -> bool:
    try:
        _head_member(zmb_wii.parse_file(path))
        return True
    except Exception:
        return False


def resolve_model_bin(path: str) -> str:
    """The character's model .bin for a picked file: the file itself when it
    holds [body.zmb, head.zmb], else the model next to a picked costume .bin
    (CHR6101.bin -> CHR6100.bin, CHR011.bin -> CHR010.bin)."""
    if _has_head(path):
        return path
    folder, name = os.path.split(path)
    stem, ext = os.path.splitext(name)
    for zeros in ("00", "0"):
        if len(stem) > len(zeros) and stem[-len(zeros):].isdigit():
            cand = os.path.join(folder, stem[:-len(zeros)] + zeros + ext)
            if os.path.isfile(cand) and _has_head(cand):
                return cand
    raise ValueError(f"{name} is not a character model .bin (it needs the body and head "
                     "ZMB, e.g. CHR6100.bin / CHR010.bin) and no model .bin was found "
                     "next to it")


def costume_bins(model_bin: str) -> List[str]:
    """CHR7100.bin -> CHR7101.bin, CHR7102.bin ...; CHR010.bin -> CHR011.bin ..."""
    folder, name = os.path.split(model_bin)
    stem, ext = os.path.splitext(name)
    m = re.fullmatch(r"(.+?)(00|0)", stem)
    if not m:
        return []
    base, zeros = m.group(1), m.group(2)
    digits = len(zeros)
    out = []
    for path in sorted(glob.glob(os.path.join(folder, base + "?" * digits + ext))):
        s = os.path.splitext(os.path.basename(path))[0]
        tail = s[len(base):]
        if tail.isdigit() and int(tail) != 0:
            out.append(path)
    return out


def _head_member(archive) -> Tuple[str, bytes]:
    leaves = [(i, e) for i, e in enumerate(archive.entries)
              if not e.empty and e.archive is None]
    if len(leaves) < 2:
        raise ValueError("expected [body.zmb, head.zmb] in the model .bin")
    i, e = leaves[1]
    if e.data[:6] != b"ZMB GC":
        raise ValueError("member 1 of the model .bin is not a ZMB")
    return zmb_wii.entry_label(i, e), e.data


def _head_tpl_member(archive) -> Tuple[str, bytes]:
    leaves = [(i, e) for i, e in enumerate(archive.entries)
              if not e.empty and e.archive is None]
    if len(leaves) < 2:
        raise ValueError("expected [body.tpl, head.tpl] in the costume .bin")
    i, e = leaves[1]
    if e.data[:4] != zmb_tpl.TPL_MAGIC:
        raise ValueError("member 1 of the costume .bin is not a TPL")
    return zmb_wii.entry_label(i, e), e.data


@dataclass
class ConvertResult:
    face_sets: List[FaceSet]
    written: List[str]
    log: List[str]


def convert_character(model_bin: str, costumes: Optional[List[str]] = None,
                      out_dir: str = "", backup: bool = True) -> ConvertResult:
    """Convert the head in model_bin and the head TPL in every costume bin.

    out_dir empty: rewrite the files in place (a .bak of each original is kept
    once).  Otherwise write converted copies with the same names to out_dir.
    """
    if costumes is None:
        costumes = costume_bins(model_bin)
    model = zmb_wii.parse_file(model_bin)
    member, head = _head_member(model)
    sets = find_face_sets(head)
    if not sets:
        if is_hp5_layout(head):
            raise ValueError("this head already uses the HP5 face layout")
        raise ValueError("no eye/mouth child passes in this head")
    log = [f"{os.path.basename(model_bin)}: material {s.root_index} "
           f"{('eyes', 'mouth')[s.kind - 1]} -> root pass, frames {s.frame_slots}, "
           f"skin slot {s.skin_slot}, {len(s.submeshes)} submesh(es)" for s in sets]
    if not costumes:
        raise ValueError("no costume .bin files found next to the model .bin; "
                         "their head TPLs must be baked too")
    new_head = convert_zmb(head, sets)
    jobs = [(model_bin, {member: new_head})]
    baked = 0
    for c in costumes:
        arch = zmb_wii.parse_file(c)
        try:
            tmember, tpl = _head_tpl_member(arch)
        except ValueError as exc:
            log.append(f"WARNING {os.path.basename(c)} skipped: {exc} "
                       "(this costume has no head texture to convert)")
            continue
        baked += 1
        new_tpl, tlog = bake_tpl(tpl, head, sets)
        log += [f"{os.path.basename(c)}: {line}" for line in tlog]
        jobs.append((c, {tmember: new_tpl}))
    if not baked:
        raise ValueError("none of the costume .bin files has a head TPL to bake")
    written = []
    for path, members in jobs:
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            arch = zmb_wii.parse_file(path)
            for m, data in members.items():
                zmb_wii.replace(arch, m, data)
            dst = os.path.join(out_dir, os.path.basename(path))
            with open(dst, "wb") as fh:
                fh.write(zmb_wii.build(arch))
            written.append(dst)
        else:
            zmb_wii.write_members(path, members, backup=backup)
            written.append(path)
    return ConvertResult(sets, written, log)
