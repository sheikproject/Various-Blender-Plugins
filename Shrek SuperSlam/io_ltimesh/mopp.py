"""Havok 2.3 MOPP code: decoder, query interpreter and generator.

The interpreter mirrors the game's own AABB/sphere MOPP virtual machine
(Shrek.exe FUN_005AD870, set up by FUN_005ADEB0), so generated code can be
checked offline exactly the way the game will walk it.

Raw hkMoppCode block (hkrawdata info="moppcode", identical header in all 477
retail blocks):
  +0x00 offset xyz, scale      int24 = (point - offset) * scale
  +0x10 255, 0, 0, 0
  +0x20 total size, 1, 0, 0
  +0x30 bytecode

Bytecode (subset the generator emits; the interpreter handles the full set
used by retail files):
  0x00          return
  0x01..0x04 x y z      zoom n bits: shift -= n, origin = (p + origin) << n
  0x05/06/07    jump 8/16/24-bit
  0x09..0x0B    add / set terminal offset
  0x10..0x12 hi lo j    split X/Y/Z: left = next, right = next + j (8-bit)
  0x13..0x1C    diagonal splits
  0x20..0x22 t j        single plane split
  0x23..0x25 hi lo jl jr  split with 16-bit jumps relative to next
  0x26..0x28 min max    bounds cull
  0x29..0x2B    24-bit bounds cull
  0x30..0x4F    terminal (op - 0x30)   0x50..0x53 terminal 8/16/24/32-bit
  0x60..0x6B    properties
Level coordinates are int24 >> shift (shift starts at 16), relative to the
current origin; a query is a centre and radius in those coordinates.
"""

from __future__ import annotations

import math
import struct
from typing import List, Optional, Sequence, Tuple

HEADER = 0x30
TOP_SHIFT = 16


# ---------------------------------------------------------------------------
# raw block
# ---------------------------------------------------------------------------

def decode(raw: bytes):
    ox, oy, oz, scale = struct.unpack_from("<4f", raw, 0)
    return (ox, oy, oz), scale, raw[HEADER:]


def encode(offset, scale, code: bytes) -> bytes:
    total = HEADER + len(code)
    return (struct.pack("<4f", offset[0], offset[1], offset[2], scale) +
            struct.pack("<4I", 255, 0, 0, 0) + struct.pack("<4I", total, 1, 0, 0) + code)


# ---------------------------------------------------------------------------
# interpreter (sphere query), mirrors FUN_005ADEB0 / FUN_005AD870
# ---------------------------------------------------------------------------

def query_sphere(raw: bytes, center, radius: float) -> List[int]:
    offset, scale, code = decode(raw)
    q = [int(round((center[i] - offset[i]) * scale)) - 1 for i in range(3)]
    r24 = int(round(radius * scale))
    hits: List[int] = []

    def sar(v, n):
        return v >> n                       # arithmetic shift (Python ints)

    def s16(v):                              # (int)*(short*)(&v + 2): upper 16 bits, signed
        v &= 0xFFFFFFFF
        hi = (v >> 16) & 0xFFFF
        return hi - 0x10000 if hi & 0x8000 else hi

    frame = [s16(q[0]), s16(q[1]), s16(q[2]), (r24 >> 16) + 1, 0, 0, 0, 0, TOP_SHIFT, 0]
    _run(code, 0, frame, q, r24, hits, 0)
    return hits


def _run(code: bytes, pc: int, f: list, q, r24, hits, depth):
    if depth > 4096:
        raise ValueError("MOPP recursion too deep")
    f = list(f)
    n = len(code)
    while pc < n:
        op = code[pc]
        if op == 0x00:
            return
        if 0x01 <= op <= 0x04:
            shift = f[8] - op
            origin = [(code[pc + 1 + i] + f[4 + i]) << op for i in range(3)]
            f = [(q[i] >> shift) - origin[i] for i in range(3)] + [(r24 >> shift) + 1] + origin + [f[7], shift, f[9]]
            pc += 4
        elif op == 0x05:
            pc += code[pc + 1] + 2
        elif op == 0x06:
            pc += code[pc + 1] * 0x100 + code[pc + 2] + 3
        elif op == 0x07:
            pc += ((code[pc + 1] << 8) | code[pc + 2]) * 0x100 + code[pc + 3] + 4
        elif op == 0x09:
            f[7] += code[pc + 1]; pc += 2
        elif op == 0x0A:
            f[7] += (code[pc + 1] << 8) | code[pc + 2]; pc += 3
        elif op == 0x0B:
            f[7] = struct.unpack_from(">I", code, pc + 1)[0]; pc += 5
        elif 0x10 <= op <= 0x1C:
            hi, lo, jump = code[pc + 1], code[pc + 2], code[pc + 3]
            x, y, z, r = f[0], f[1], f[2], f[3]
            if op <= 0x12:
                c, rr, a, b = f[op - 0x10], r, hi, lo
            else:
                rr15 = r + 1 + (r >> 1)
                a, b = hi << 1, lo << 1
                if op == 0x13: c, rr = z + y, rr15
                elif op == 0x14: c, rr = (y - z) + 0xFF, rr15
                elif op == 0x15: c, rr = z + x, rr15
                elif op == 0x16: c, rr = (x - z) + 0xFF, rr15
                elif op == 0x17: c, rr = y + x, rr15
                elif op == 0x18: c, rr = (x - y) + 0xFF, rr15
                else:
                    a, b, rr = hi * 3, lo * 3, r << 2
                    if op == 0x19: c = z + y + x
                    elif op == 0x1A: c = (y - z) + 0xFF + x
                    elif op == 0x1B: c = (z - y) + 0xFF + x
                    else: c = ((x - z) - y) + 0x1FE
            nxt = pc + 4
            if b <= rr + c:
                second = nxt + jump
                if c <= rr + a:
                    _run(code, nxt, f, q, r24, hits, depth + 1)
                pc = second
            else:
                pc = nxt
        elif 0x20 <= op <= 0x22:
            t, jump = code[pc + 1], code[pc + 2]
            c, r = f[op - 0x20], f[3]
            nxt = pc + 3
            if t <= r + c:
                second = nxt + jump
                if c <= r + 1 + t:
                    _run(code, nxt, f, q, r24, hits, depth + 1)
                pc = second
            else:
                pc = nxt
        elif 0x23 <= op <= 0x25:
            hi, lo = code[pc + 1], code[pc + 2]
            jl = (code[pc + 3] << 8) | code[pc + 4]
            jr = (code[pc + 5] << 8) | code[pc + 6]
            c, r = f[op - 0x23], f[3]
            if c + r < lo:
                pc = pc + 7 + jl
            else:
                right = pc + 7 + jr
                if c <= r + hi:
                    _run(code, pc + 7 + jl, f, q, r24, hits, depth + 1)
                pc = right
        elif 0x26 <= op <= 0x28:
            lo, hi = code[pc + 1], code[pc + 2]
            c, r = f[op - 0x26], f[3]
            if r + c < lo or hi + r < c:
                return
            pc += 3
        elif 0x29 <= op <= 0x2B:
            ax = op - 0x29
            lo = (code[pc + 1] << 16) | (code[pc + 2] << 8) | code[pc + 3]
            hi = code[pc + 6] + ((code[pc + 4] << 8) | code[pc + 5]) * 0x100
            if r24 + q[ax] < lo or hi + r24 < q[ax]:
                return
            pc += 7
        elif 0x30 <= op <= 0x4F:
            hits.append(f[7] + op - 0x30); return
        elif op == 0x50:
            hits.append(f[7] + code[pc + 1]); return
        elif op == 0x51:
            hits.append(f[7] + ((code[pc + 1] << 8) | code[pc + 2])); return
        elif op == 0x52:
            hits.append(f[7] + ((code[pc + 1] << 16) | (code[pc + 2] << 8) | code[pc + 3])); return
        elif op == 0x53:
            hits.append(f[7] + struct.unpack_from(">I", code, pc + 1)[0]); return
        elif 0x60 <= op <= 0x63:
            pc += 2
        elif 0x64 <= op <= 0x67:
            pc += 3
        elif 0x68 <= op <= 0x6B:
            pc += 5
        else:
            raise ValueError(f"MOPP: unknown opcode 0x{op:02X} at {pc}")


# ---------------------------------------------------------------------------
# generator
# ---------------------------------------------------------------------------

def build(vertices: Sequence[Sequence[float]], triangles: Sequence[Sequence[int]], radius: float = 0.05) -> bytes:
    """Build MOPP code whose terminals are the triangle indices."""
    if not triangles:
        raise ValueError("MOPP: no triangles")
    lo = [min(v[i] for v in vertices) for i in range(3)]
    hi = [max(v[i] for v in vertices) for i in range(3)]
    margin = radius + 1e-3
    offset = [lo[i] - margin for i in range(3)]
    extent = max(hi[i] - lo[i] for i in range(3)) + 2 * margin
    scale = float((1 << 24) - 2) / max(extent, 1e-6)
    scale = struct.unpack("<f", struct.pack("<f", scale))[0]     # what the game will read
    boxes = []
    for t in triangles:
        mn, mx = [], []
        for i in range(3):
            vals = [(vertices[k][i] - offset[i]) * scale for k in t]
            pad = radius * scale
            mn.append(max(0, int(math.floor(min(vals) - pad)) - 1))
            mx.append(min((1 << 24) - 1, int(math.ceil(max(vals) + pad)) + 1))
        boxes.append((mn, mx))
    code = _node(list(range(len(triangles))), boxes, TOP_SHIFT, [0, 0, 0])
    return encode(offset, scale, code + b"\x00")


def _terminal(idx: int) -> bytes:
    if idx < 0x20:
        return bytes([0x30 + idx])
    if idx < 0x100:
        return bytes([0x50, idx])
    if idx < 0x10000:
        return bytes([0x51, idx >> 8, idx & 0xFF])
    return bytes([0x52, (idx >> 16) & 0xFF, (idx >> 8) & 0xFF, idx & 0xFF])


def _node(items: List[int], boxes, shift: int, origin: List[int]) -> bytes:
    lv_lo = [min(boxes[i][0][a] for i in items) >> shift for a in range(3)]
    lv_hi = [max(boxes[i][1][a] for i in items) >> shift for a in range(3)]
    rel_lo = [lv_lo[a] - origin[a] for a in range(3)]
    # Zoom in while the subtree fits a finer level (better precision).
    prefix = b""
    n = 0
    for cand in (4, 3, 2, 1):
        if shift - cand < 0:
            continue
        ns = shift - cand
        nlo = [(min(boxes[i][0][a] for i in items) >> shift) << cand for a in range(3)]
        nhi = [max(boxes[i][1][a] for i in items) >> ns for a in range(3)]
        if all(0 <= rel_lo[a] <= 255 for a in range(3)) and all(nhi[a] - nlo[a] <= 254 for a in range(3)):
            n = cand
            break
    zoomed = bool(n and len(items) > 1)
    if zoomed:
        prefix = bytes([n] + rel_lo)
        origin = [(rel_lo[a] + origin[a]) << n for a in range(3)]
        shift -= n
    if len(items) == 1:
        return prefix + _terminal(items[0])
    if zoomed or shift == TOP_SHIFT:
        # cull queries outside this subtree on every axis (as retail trees do)
        for a in range(3):
            blo = (min(boxes[i][0][a] for i in items) >> shift) - origin[a]
            bhi = (max(boxes[i][1][a] for i in items) >> shift) - origin[a]
            prefix += bytes([0x26 + a, max(0, min(255, blo)), max(0, min(255, bhi))])

    # median split on the axis whose halves overlap least (thresholds are
    # conservative as-is: the VM adds 1 to the query radius itself)
    best = None
    for a in range(3):
        order = sorted(items, key=lambda i: boxes[i][0][a] + boxes[i][1][a])
        mid = len(order) // 2
        lmax = max(boxes[i][1][a] for i in order[:mid])
        rmin = min(boxes[i][0][a] for i in order[mid:])
        span = max(boxes[i][1][a] for i in order) - min(boxes[i][0][a] for i in order)
        cost = (max(0, lmax - rmin), -span)
        if best is None or cost < best[0]:
            best = (cost, a, order, mid)
    _cost, axis, items, mid = best
    left, right = items[:mid], items[mid:]
    left_hi = min(255, max(0, (max(boxes[i][1][axis] for i in left) >> shift) - origin[axis]))
    right_lo = min(255, max(0, (min(boxes[i][0][axis] for i in right) >> shift) - origin[axis]))
    lcode = _node(left, boxes, shift, origin)
    rcode = _node(right, boxes, shift, origin)
    if len(lcode) <= 255:
        return prefix + bytes([0x10 + axis, left_hi, right_lo, len(lcode)]) + lcode + rcode
    if len(lcode) <= 0xFFFF - 4:
        return prefix + bytes([0x23 + axis, left_hi, right_lo, 0, 0, len(lcode) >> 8, len(lcode) & 0xFF]) + lcode + rcode
    # huge left subtree: right child is a 24-bit jump stub placed first
    stub = bytes([0x07, (len(lcode) >> 16) & 0xFF, (len(lcode) >> 8) & 0xFF, len(lcode) & 0xFF])
    return prefix + bytes([0x23 + axis, left_hi, right_lo, 0, 4, 0, 0]) + stub + lcode + rcode
