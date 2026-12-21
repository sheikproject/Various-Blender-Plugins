"""
zmb_passgraph.py — add / remove material passes and create new materials
=======================================================================

CzanModel material graph (all five DOLs, HP2 loader 0x800DFB80):

  header(+0x1C) -> {u32 root count, f32 version, u32 root array}
  root array     = count x pass record (0x38 v1 / 0x50 v3)
  pass +0x2A/+0x2C = child count / child array (contiguous records)

The loader adds the file base to the root-array pointer, and for every root
and each of its direct children to +0x18 (slot list), +0x2C (children),
+0x34 (frame end ticks) and v3 +0x3C (UV keys).  Grandchildren are not
relocated, so new passes are only ever children of a root.  The draw code
walks a root's children with the record stride: kind 0 = mesh UVs (stream
p5 / "UVMap2" on 32-byte batches), 1/3 projected, 2/4 sphere-map reflection.
Every game file uses at most one child per root; the draw loop supports more.

rebuild_pass_graph() writes the whole graph again after the end of the file
(0x20 aligned): every pass list, every child array, the root array, and the
header pointer/count.  The old records stay where they were, unreferenced.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from . import zmb_material as zm

# Defaults taken from the game files (HP3-HP5, Winx): colors 0x95 grey
# (forced to white at load for textured passes), shaded, culling on.
_DEFAULT_COLORS = bytes.fromhex("959595ff959595ff000000ff00000000")

PASS_PRESETS = {
    # name: (kind, blend byte, anim type)
    "REFLECTION": (4, 0x81, 0),      # additive sphere map (most common child)
    "SPHERE": (2, 0x81, 0),          # additive sphere map, kind 2
    "OVERLAY": (0, 0x83, 0),         # alpha-blended overlay on UVMap2
    "ADDITIVE": (0, 0x81, 0),        # additive overlay on UVMap2 (glow)
    "PROJECTED": (1, 0x81, 0),       # projected coordinates
}


@dataclass
class PassSpec:
    src: Optional[Tuple[int, ...]] = None    # (root index, *child path) in the source graph
    template_root: Optional[int] = None      # new pass: copy this source root's record
    kind: Optional[int] = None               # +0x13
    blend: Optional[int] = None              # +0x12 (full byte, bit 7 = alpha test > 0)
    flags: Optional[Tuple[int, int]] = None  # +0x10 shaded, +0x11 no-cull
    values: Optional[zm.PassValues] = None   # None = keep the pass's current values


@dataclass
class RootSpec:
    root: PassSpec
    children: Optional[List[PassSpec]] = None   # None = keep the source children


def default_record(stride: int, kind: int, blend: int) -> bytes:
    rec = bytearray(stride)
    rec[0:16] = _DEFAULT_COLORS
    rec[0x10] = 1
    rec[0x11] = 0
    rec[0x12] = blend & 0xFF
    rec[0x13] = kind & 0xFF
    return bytes(rec)


same_layout = zm.same_layout


def has_external_structure(info) -> bool:
    """Root array or pass records stored outside the material section."""
    if info is None:
        return False
    lo, hi, stride = info.offset, info.end, info.stride
    if info.root_count and not (lo <= info.root_pointer
                                and info.root_pointer + stride * info.root_count <= hi):
        return True
    return any(not (lo <= off and off + stride <= hi) for off in info.passes_by_offset)


def empty_values() -> zm.PassValues:
    return zm.PassValues(0, [], [], 0.0, 0.0, [])


def rebuild_pass_graph(out: bytes, source: bytes, roots: List[RootSpec]) -> bytes:
    """Write the material graph described by `roots` (index order) after the
    end of `out`.  Existing passes are taken from `out` where its records are
    valid, otherwise from `source`."""
    src_info = zm._parse_for_edit(source)
    if src_info is None:
        raise RuntimeError("The source ZMB has no material table")
    out_info = zm._parse_for_edit(out)
    stride = src_info.stride
    v3 = stride >= 0x40
    mat_off = struct.unpack_from(">I", out, 0x1C)[0]
    sec_end = struct.unpack_from(">I", out, 0x20)[0]
    layout = same_layout(out, source, out_info, src_info)

    def trusted(ptr: int, size: int) -> bool:
        if mat_off <= ptr and ptr + size <= sec_end:
            return True
        return layout and 0x30 <= ptr and ptr + size <= len(out)

    out_paths: Dict[Tuple[int, ...], zm.MaterialPass] = {}
    if out_info is not None and out_info.root_count == src_info.root_count:
        for r, path, p in zm.iter_pass_paths(out_info):
            out_paths[(r,) + path] = p
    src_paths = {(r,) + path: p for r, path, p in zm.iter_pass_paths(src_info)}

    def resolve(key: Tuple[int, ...]):
        """(record bytes, values, lists usable as stored)"""
        o = out_paths.get(key)
        s = src_paths.get(key)
        if o is not None and trusted(o.offset, stride):
            lists_ok = ((not o.texture_count or trusted(o.texture_pointer, 4 * o.texture_count))
                        and (not o.texture_anim_count
                             or trusted(o.texture_anim_pointer, 4 * o.texture_anim_count))
                        and (not v3 or not o.uv_anim_count
                             or trusted(o.uv_anim_pointer, 0x10 * o.uv_anim_count)))
            rec = bytearray(out[o.offset:o.offset + stride])
            if lists_ok:
                return rec, zm.pass_values(o), True
            return rec, zm.pass_values(s) if s is not None else empty_values(), False
        if s is not None:
            return bytearray(source[s.offset:s.offset + stride]), zm.pass_values(s), False
        return None, None, False

    data = bytearray(out)
    needed_slots = [0]

    def append(blob: bytes) -> int:
        while len(data) % 0x20:
            data.append(0)
        at = len(data)
        data.extend(blob)
        return at

    def emit(spec: PassSpec, is_root: bool) -> Tuple[bytearray, int]:
        """Finished record (children not set) for one pass."""
        rec, vals, lists_ok = (None, None, False)
        if spec.src is not None:
            rec, vals, lists_ok = resolve(spec.src)
        if rec is None and spec.template_root is not None:
            rec, vals, _ok = resolve((spec.template_root,))
            lists_ok = False
            vals = None
        if rec is None:
            rec = bytearray(default_record(stride, spec.kind or 0, spec.blend or 0))
            lists_ok = False
        if spec.src is None:
            # A new pass: no inherited lists, children or extra pointers.
            rec[0x2A:0x30] = b"\0" * 6
            if v3:
                rec[0x40:stride] = b"\0" * (stride - 0x40)
        if not lists_ok and v3 and is_root:
            rec[0x48:0x50] = b"\0" * 8     # +0x4C is relocated when +0x48 != 0
        if spec.kind is not None:
            rec[0x13] = spec.kind & 0xFF
        if spec.blend is not None:
            rec[0x12] = spec.blend & 0xFF
        if spec.flags is not None:
            rec[0x10] = 1 if spec.flags[0] else 0
            rec[0x11] = 1 if spec.flags[1] else 0
        want = spec.values if spec.values is not None else (vals or empty_values())
        keep_lists = lists_ok and vals is not None and want.same(vals, v3)
        if want.textures:
            needed_slots[0] = max(needed_slots[0], max(want.textures) + 1)
        rec[0x15] = want.anim_type & 0xFF
        struct.pack_into(">ff", rec, 0x20, want.scroll_u, want.scroll_v)
        rec[0x1F] = 1 if (want.scroll_u != 0.0 or want.scroll_v != 0.0) else 0
        if not keep_lists:
            if len(want.textures) > 0xFF:
                raise ValueError("A pass can list at most 255 textures")
            rec[0x17] = len(want.textures)
            ptr = append(b"".join(struct.pack(">I", int(t)) for t in want.textures)) \
                if want.textures else 0
            struct.pack_into(">I", rec, 0x18, ptr)
            ptr = append(b"".join(struct.pack(">I", int(t)) for t in want.times)) \
                if want.times else 0
            struct.pack_into(">II", rec, 0x30, len(want.times), ptr)
            if v3:
                keys = want.uv_keys
                if len(keys) > 0xFFFF:
                    raise ValueError("Too many UV keys")
                ptr = append(b"".join(struct.pack(">fffBBH", *k) for k in keys)) if keys else 0
                struct.pack_into(">H", rec, 0x3A, len(keys))
                struct.pack_into(">I", rec, 0x3C, ptr)
        if not is_root and not (spec.src is not None and lists_ok):
            # Grandchildren are never relocated by the loader; drop stale ones.
            child_count = struct.unpack_from(">H", rec, 0x2A)[0]
            if child_count and not trusted(struct.unpack_from(">I", rec, 0x2C)[0],
                                           child_count * stride):
                rec[0x2A:0x30] = b"\0" * 6
        return rec, 0

    root_records = []
    for spec in roots:
        rec, _ = emit(spec.root, True)
        if spec.children is None:
            r = spec.root.src[0] if spec.root.src is not None else None
            src_root = src_info.root(r) if r is not None else None
            children = [PassSpec(src=(r, i)) for i in range(len(src_root.children))] \
                if src_root is not None else []
        else:
            children = spec.children
        if len(children) > 0x7FFF:
            raise ValueError("Too many child passes")
        blobs = [emit(c, False)[0] for c in children]
        ptr = append(b"".join(bytes(b) for b in blobs)) if blobs else 0
        struct.pack_into(">H", rec, 0x2A, len(blobs))
        struct.pack_into(">I", rec, 0x2C, ptr)
        root_records.append(bytes(rec))
    root_ptr = append(b"".join(root_records))
    struct.pack_into(">I", data, mat_off, len(root_records))
    struct.pack_into(">I", data, mat_off + 8, root_ptr)
    tex_off, _a, capacity = zm._texture_capacity(bytes(data))
    if needed_slots[0] > capacity:
        b = struct.unpack_from(">H", data, tex_off + 2)[0]
        struct.pack_into(">H", data, tex_off, max(needed_slots[0], b))
    while len(data) % 0x20:
        data.append(0)
    return bytes(data)
