"""GameCube GCNM / TXPK writer for custom and ported Shrek SuperSlam models.

Everything here was derived from the retail main.dol and retail GCNM files:

* GCNM is big-endian; the loader relocates per structure type (no fixup
  table), so new structures may be appended to a retail template file.
* Each submesh is   descriptor(0x3C) -> render record(0x38) + controller(8)
  -> vertex info(0x40).  The render record owns the GX display list(s), the
  per-batch index format table and a GX attribute table (POS/NRM/TEX0).
* Skinning runs on the CPU (DOL type-6 kernel at 0x80194B3C).  The program is
  a u16 command stream:
     1 pair   (primary<<8 | secondary)   2/3 set primary/secondary bone
     4 n  rigid on primary        5 n  rigid on secondary
     6 n  blend  (2 weight bytes per vertex from the weight stream)
     7/8/9 n  position patches (w1, w2, output index) for 3rd/4th influences
     11 n  LCLoadBlocks  n x 32-byte lines of the stream into cache slot
     12 n  LCStoreBlocks n lines of the processed slot to the output array
     13    rotate processing slot (3 slots)
     15 k  LCQueueWait(k)          10  end
  Chunks hold a whole number of 8-vertex groups (3 lines); one cache slot is
  4 KB, retail never exceeds 126 lines (336 vertices).  The patch sources
  follow the main section in one extra chunk that is never stored.
* vertex_info+0x18 low 16 bits (little-endian) = weight stream size / 2.
* GX triangles are clockwise w.r.t. their (outward) normals.

No Blender API at import time: the Blender-facing collection code lives in
gamecube.py.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

MAX_CHUNK_VERTS = 336           # 126 lines, as retail
MAX_PATCH_VERTS = 336
GX_TRIANGLES = 0x90
IDX16_FORMAT = (0x1E00, 3)      # 16-bit position/normal and UV indices
MAX_BATCH_TRIANGLES = 1800      # ~32 KB display list per batch (retail max 43 KB)


def gc_hash(text: str) -> int:
    value = 0
    for char in str(text).encode("ascii", "ignore"):
        if 65 <= char <= 90:
            char += 32
        value = ((value << 5) | (value >> 27)) & 0xFFFFFFFF
        value ^= char
    return value


@dataclass
class GCSubmeshInput:
    """One material's geometry, already in GCNM game space."""
    label: str
    material: str
    # corners: (position xyz, normal xyz, uv, influences ((bone, weight), ...))
    corners: List[Tuple[Tuple[float, float, float], Tuple[float, float, float],
                        Tuple[float, float], Tuple[Tuple[int, float], ...]]]
    triangles: List[Tuple[int, int, int]]        # GX (clockwise) corner order
    textures: List[str] = field(default_factory=lambda: [""] * 8)


# ---------------------------------------------------------------------------
# small binary helpers
# ---------------------------------------------------------------------------

def _u32(data, off):
    return struct.unpack_from(">I", data, off)[0]


def _u16(data, off):
    return struct.unpack_from(">H", data, off)[0]


def _align(buf: bytearray, alignment: int) -> int:
    while len(buf) % alignment:
        buf.append(0)
    return len(buf)


def _append(buf: bytearray, blob: bytes, alignment: int = 4) -> int:
    off = _align(buf, alignment)
    buf += blob
    return off


def _name_record(name: str) -> bytes:
    raw = struct.pack(">I", gc_hash(name)) + str(name).encode("ascii", "replace")[:59] + b"\0"
    return raw + bytes(max(0, 0x20 - len(raw))) + bytes((-max(len(raw), 0x20)) % 4)


def _s16(value: float, scale: float, clamped: List[int]) -> int:
    raw = int(round(float(value) * scale))
    if raw < -32768 or raw > 32767:
        clamped[0] += 1
        raw = max(-32768, min(32767, raw))
    return raw


# ---------------------------------------------------------------------------
# skin program
# ---------------------------------------------------------------------------

def _quantize_influences(influences: Sequence[Tuple[int, float]]) -> List[Tuple[int, int]]:
    merged: Dict[int, float] = {}
    for bone, weight in influences:
        if weight > 0.0:
            merged[int(bone)] = merged.get(int(bone), 0.0) + float(weight)
    items = sorted(merged.items(), key=lambda kv: -kv[1])[:4]
    if not items:
        return [(0, 256)]
    total = sum(w for _b, w in items)
    q = [[b, int(round(w / total * 256.0))] for b, w in items]
    q = [x for x in q if x[1] > 0] or [[items[0][0], 256]]
    q[0][1] += 256 - sum(x[1] for x in q)
    if len(q) > 1 and q[0][1] > 255:          # a byte holds at most 255
        q[1][1] += q[0][1] - 255
        q[0][1] = 255
    if len(q) == 1:
        q[0][1] = 256
    return [(int(b), int(w)) for b, w in q]


@dataclass
class _SkinPlan:
    order: List[int]                 # stream vertex -> source unique vertex
    commands: bytes
    weights: bytes
    main_count: int                  # padded main section (vertex_info+2)
    published: int                   # total stream records (vertex_info+0x1C)
    patch_sources: List[int]         # unique vertex per patch source record
    folded: int                      # vertices whose 3rd/4th influence was folded


def build_skin_program(skins: Sequence[List[Tuple[int, int]]]) -> _SkinPlan:
    """Order vertices and emit a DOL type-6 program for them."""
    count = len(skins)
    skins = [list(s) for s in skins]
    folded = 0
    def key(i):
        s = skins[i]
        return (0, s[0][0], s[0][0]) if len(s) == 1 else (1, s[0][0], s[1][0])

    order = sorted(range(count), key=lambda i: (key(i), i))
    main_count = ((count + 7) // 8) * 8 or 8
    chunks = []
    start = 0
    while start < main_count:
        size = min(MAX_CHUNK_VERTS, main_count - start)
        chunks.append((start, size))
        start += size

    patches = []                     # (output index, (b3,w3), (b4,w4))
    for out_index, src in enumerate(order):
        s = skins[src]
        if len(s) > 2:
            third = s[2]
            fourth = s[3] if len(s) > 3 else (s[2][0], 0)
            patches.append((out_index, third, fourth))
    patches.sort(key=lambda p: (p[1][0], p[2][0], p[0]))
    # Patch sources follow the main section in chunks of whole 8-vertex groups.
    # The kernel consumes patch records from the current cache slot exactly
    # like run vertices, so several patch chunks are loaded/rotated the same way.
    patch_chunks = []
    start = 0
    while start < len(patches):
        size = min(MAX_PATCH_VERTS, len(patches) - start)
        patch_chunks.append((start, size))
        start += size
    patch_count = sum(((size + 7) // 8) * 8 for _s, size in patch_chunks)

    lines = [size * 12 // 32 for _s, size in chunks]
    lines += [((size + 7) // 8) * 8 * 12 // 32 for _s, size in patch_chunks]

    cmd: List[int] = []
    weight = bytearray()
    issued: List[Tuple[str, int]] = []
    next_load = 0

    def load():
        nonlocal next_load
        cmd.extend((11, lines[next_load]))
        issued.append(("L", next_load))
        next_load += 1

    def wait_for(chunk_index):
        cmd.extend((15, len(issued) - 1 - issued.index(("L", chunk_index))))

    for _ in range(min(3, len(lines))):
        load()
    current_pair = None
    for ci, (cstart, csize) in enumerate(chunks):
        wait_for(ci)
        i = cstart
        end = min(cstart + csize, count)
        while i < end:
            k = key(order[i])
            j = i
            while j < end and key(order[j]) == k:
                j += 1
            pair = (k[1], k[2])
            if pair != current_pair:
                cmd.extend((1, (pair[0] << 8) | pair[1]))
                current_pair = pair
            n = j - i
            if k[0] == 0:
                cmd.extend((4, n))
            else:
                cmd.extend((6, n))
                for v in range(i, j):
                    s = skins[order[v]]
                    weight += bytes((s[0][1], s[1][1]))
            i = j
        cmd.extend((12, lines[ci]))
        issued.append(("S", ci))
        if next_load < len(lines):
            load()
        cmd.append(13)
    patch_sources: List[int] = []
    for pi, (pstart, psize) in enumerate(patch_chunks):
        ci = len(chunks) + pi
        if pi == 0:
            cmd.extend((15, 0))          # every store done before patching outputs
        else:
            wait_for(ci)
        p = pstart
        pend = pstart + psize
        while p < pend:
            pair = (patches[p][1][0], patches[p][2][0])
            q = p
            while q < pend and (patches[q][1][0], patches[q][2][0]) == pair:
                q += 1
            if pair != current_pair:
                cmd.extend((1, (pair[0] << 8) | pair[1]))
                current_pair = pair
            cmd.extend((9, q - p))
            for out_index, third, fourth in patches[p:q]:
                weight += struct.pack(">BBH", third[1], fourth[1], out_index)
                patch_sources.append(order[out_index])
            p = q
        patch_sources.extend([patch_sources[-1]] * (((psize + 7) // 8) * 8 - psize))
        if next_load < len(lines):
            load()
        cmd.append(13)
    cmd.append(10)
    return _SkinPlan(order, struct.pack(f">{len(cmd)}H", *cmd), bytes(weight),
                     main_count, main_count + patch_count, patch_sources, folded)


# ---------------------------------------------------------------------------
# GCNM writer
# ---------------------------------------------------------------------------

@dataclass
class _Template:
    data: bytearray
    toc: int
    toc_count: int
    mesh_row: int
    mesh_desc: int
    bone_count: int
    material_rows: List[int]
    sub_desc: int


def _read_template(raw: bytes) -> _Template:
    data = bytearray(raw)
    if data[:4] != b"GCNM":
        raise ValueError("GameCube template is not a GCNM .gcmesh")
    count, toc = _u32(data, 8), _u32(data, 12)
    mesh_row = mesh_desc = None
    materials = []
    for i in range(count):
        row = toc + i * 12
        kind = data[row]
        if kind == 1:
            materials.append(row)
        elif kind == 2 and mesh_row is None:
            mesh_row, mesh_desc = row, _u32(data, row + 4)
    if mesh_row is None or not materials:
        raise ValueError("GameCube template has no mesh or material rows")
    sub_count, sub_table, bone_count = _u32(data, mesh_desc + 8), _u32(data, mesh_desc + 12), _u32(data, mesh_desc + 16)
    sub_desc = 0
    for j in range(sub_count):
        d = _u32(data, sub_table + j * 8 + 4)
        if d:
            vi = _u32(data, _u32(data, d + 0x28) + 4)
            if _u16(data, vi) == 6:
                sub_desc = d
                break
    if not sub_desc:
        raise ValueError("GameCube template has no type-6 skinned submesh to clone")
    return _Template(data, toc, count, mesh_row, mesh_desc, bone_count, materials, sub_desc)


def build_gcmesh(template_raw: bytes, submeshes: Sequence[GCSubmeshInput]) -> Tuple[bytes, List[str]]:
    t = _read_template(template_raw)
    data = t.data
    report: List[str] = []
    if not submeshes:
        raise ValueError("Nothing to export")

    # --- materials -------------------------------------------------------
    tmpl_mat_row = t.material_rows[0]
    tmpl_mat_desc = _u32(data, tmpl_mat_row + 4)
    tmpl_mat_size = _u32(data, tmpl_mat_row) & 0x00FFFFFF
    if tmpl_mat_size < 0x58 or tmpl_mat_size > 0x400:
        tmpl_mat_size = 0x60
    blank_tex = 0
    for row in t.material_rows:
        md = _u32(data, row + 4)
        for k in range(8):
            p = _u32(data, md + 0x18 + k * 8)
            if p and p + 5 <= len(data) and data[p + 4] == 0:
                blank_tex = p
                break
        if blank_tex:
            break
    if not blank_tex:
        blank_tex = _append(data, bytes(0x20))
    tex_records: Dict[str, int] = {}
    material_ptr: Dict[str, int] = {}
    new_rows: List[bytes] = []
    for sm in submeshes:
        if sm.material in material_ptr:
            continue
        name_ptr = _append(data, _name_record(sm.material))
        desc = bytearray(data[tmpl_mat_desc:tmpl_mat_desc + tmpl_mat_size])
        struct.pack_into(">I", desc, 0, name_ptr)
        struct.pack_into(">II", desc, 8, 0, 0)
        names = (list(sm.textures) + [""] * 8)[:8]
        for k, tex in enumerate(names):
            if tex:
                if tex not in tex_records:
                    tex_records[tex] = _append(data, _name_record(tex)[:0x20].ljust(0x20, b"\0"))
                ptr = tex_records[tex]
            else:
                ptr = blank_tex
            struct.pack_into(">I", desc, 0x18 + k * 8, ptr)
        desc_ptr = _append(data, bytes(desc), 16)
        new_rows.append(struct.pack(">III", _u32(data, tmpl_mat_row), desc_ptr, name_ptr))
        material_ptr[sm.material] = name_ptr

    # --- submesh structures ----------------------------------------------
    sd = t.sub_desc
    t_render = _u32(data, sd + 0x24)
    t_ctrl = _u32(data, sd + 0x28)
    t_vi = _u32(data, t_ctrl + 4)
    t_d30 = _u32(data, sd + 0x30)
    t_attr = _u32(data, t_render + 0x24)
    t_desc = bytes(data[sd:sd + 0x3C])
    t_render_b = bytes(data[t_render:t_render + 0x38])
    t_vi_b = bytes(data[t_vi:t_vi + 0x40])
    t_ctrl_b = bytes(data[t_ctrl:t_ctrl + 8])
    t_d30_b = bytes(data[t_d30:t_d30 + 0x24]) if t_d30 else b""
    attr_entries = []
    if t_attr:
        p = t_attr
        while p + 8 <= len(data) and data[p] != 0 and len(attr_entries) < 8:
            attr_entries.append((data[p], _u32(data, p) & 0x00FFFFFF, _u32(data, p + 4)))
            p += 8
    if not attr_entries:
        attr_entries = [(0x09, 12, 0), (0x0A, 12, 0), (0x0D, 4, 0)]
    old_bounds = struct.unpack_from(">4f", t_desc, 0)

    # The mesh TOC row is (kind<<24 | block size, descriptor): the block runs
    # from the descriptor over all of the mesh's data, so reserve the
    # descriptor and submesh table first and write every stream after them.
    mesh_ptr = _append(data, bytes(0x40), 32)
    table_ptr = _append(data, bytes(8 * len(submeshes)), 16)
    sub_ptrs: List[int] = []
    for sm in submeshes:
        clamped = [0]
        # unique stream vertices by quantized position+normal+skin
        uniq: Dict[tuple, int] = {}
        verts: List[tuple] = []
        uv_index: Dict[tuple, int] = {}
        uvs: List[Tuple[int, int]] = []
        corner_vert: List[int] = []
        corner_uv: List[int] = []
        for pos, nrm, uv, infl in sm.corners:
            qp = tuple(_s16(c, 4096.0, clamped) for c in pos)
            ln = math.sqrt(sum(c * c for c in nrm)) or 1.0
            qn = tuple(max(-32768, min(32767, int(round(c / ln * 16384.0)))) for c in nrm)
            skin = tuple(_quantize_influences(infl))
            k = (qp, qn, skin)
            if k not in uniq:
                uniq[k] = len(verts)
                verts.append(k)
            corner_vert.append(uniq[k])
            qu = (_s16(uv[0], 512.0, clamped), _s16(1.0 - uv[1], 512.0, clamped))
            if qu not in uv_index:
                uv_index[qu] = len(uvs)
                uvs.append(qu)
            corner_uv.append(uv_index[qu])
        if len(verts) > 0xFFFF or len(uvs) > 0xFFFF:
            raise ValueError(f"{sm.label}: {len(verts)} vertices exceed the 16-bit GX index range; split the mesh")
        for _p, _n, skin in verts:
            for bone, _w in skin:
                if bone >= t.bone_count:
                    raise ValueError(f"{sm.label}: bone index {bone} exceeds the template's {t.bone_count} bones")
        plan = build_skin_program([list(v[2]) for v in verts])
        stream_of = {src: out for out, src in enumerate(plan.order)}

        stream = bytearray()
        for out in range(plan.main_count):
            src = plan.order[out] if out < len(plan.order) else plan.order[-1]
            qp, qn, _s = verts[src]
            stream += struct.pack(">6h", *qp, *qn)
        for i in range(plan.published - plan.main_count):
            src = plan.patch_sources[i]
            qp, qn, _s = verts[src]
            stream += struct.pack(">6h", *qp, *qn)
        pos_ptr = _append(data, bytes(stream), 32)
        weight_ptr = _append(data, plan.weights or b"\0\0", 4)
        cmd_ptr = _append(data, plan.commands, 4)
        uv_ptr = _append(data, b"".join(struct.pack(">hh", *u) for u in uvs), 32)

        # GX display lists: clockwise triangles, absolute 16-bit pos/nrm/uv
        # indices, split into batches no larger than retail ever uses.
        flat = []
        for tri in sm.triangles:
            for c in tri:
                v = stream_of[corner_vert[c]]
                flat.append((v, v, corner_uv[c]))
        batch_ptrs, batch_sizes = [], []
        per_batch = MAX_BATCH_TRIANGLES * 3
        for s in range(0, len(flat), per_batch):
            part = flat[s:s + per_batch]
            dl = bytearray(struct.pack(">BH", GX_TRIANGLES, len(part)))
            for v in part:
                dl += struct.pack(">HHH", *v)
            while len(dl) % 32:
                dl.append(0)
            batch_ptrs.append(_append(data, bytes(dl), 32))
            batch_sizes.append(len(dl))
        bc = len(batch_ptrs)
        ptr_table = _append(data, struct.pack(f">{bc}I", *batch_ptrs), 4)
        size_table = _append(data, struct.pack(f">{bc}I", *batch_sizes), 4)
        fmt_table = _append(data, struct.pack(">II", *IDX16_FORMAT) * bc, 4)
        meta_table = 0
        if bc > 1:
            records = _append(data, struct.pack(">III", 0x00000000, 0x01000000, 0x02000000), 4)
            meta_table = _append(data, struct.pack(">II", 3, records) * (bc - 1), 4)
        attr = bytearray()
        for attr_id, stride, ptr in attr_entries:
            if attr_id == 0x0D:
                ptr = uv_ptr
            attr += struct.pack(">II", (attr_id << 24) | stride, ptr)
        attr += b"\0\0\0\0"
        attr_ptr = _append(data, bytes(attr), 4)

        vi = bytearray(t_vi_b)
        struct.pack_into(">HH", vi, 0, 6, plan.main_count)
        struct.pack_into(">III", vi, 4, pos_ptr, weight_ptr, cmd_ptr)
        half = len(plan.weights) // 2
        vi[0x18] = half & 0xFF
        vi[0x19] = (half >> 8) & 0xFF
        struct.pack_into(">I", vi, 0x1C, plan.published)
        struct.pack_into(">HH", vi, 0x20, 1, len(uvs))
        struct.pack_into(">I", vi, 0x3C, uv_ptr)
        vi_ptr = _append(data, bytes(vi), 32)
        ctrl = bytearray(t_ctrl_b)
        struct.pack_into(">I", ctrl, 4, vi_ptr)
        ctrl_ptr = _append(data, bytes(ctrl), 4)
        render = bytearray(t_render_b)
        struct.pack_into(">I", render, 0x1C, ((bc - 1) << 16) | (_u32(render, 0x1C) & 0xFFFF))
        struct.pack_into(">IIIII", render, 0x24, attr_ptr, meta_table, ptr_table, size_table, fmt_table)
        render_ptr = _append(data, bytes(render), 32)
        d30_ptr = _append(data, t_d30_b, 4) if t_d30_b else 0

        # bounds: sphere around the new geometry (generous, avoids culling)
        pts = [tuple(c / 4096.0 for c in v[0]) for v in verts]
        lo = [min(p[k] for p in pts) for k in range(3)]
        hi = [max(p[k] for p in pts) for k in range(3)]
        center = [(a + b) * 0.5 for a, b in zip(lo, hi)]
        radius = max(math.sqrt(sum((p[k] - center[k]) ** 2 for k in range(3))) for p in pts)
        desc = bytearray(t_desc)
        struct.pack_into(">4f", desc, 0, max(radius * 1.25 + 0.25, old_bounds[0]), *center)
        struct.pack_into(">II", desc, 0x14, len(flat), len(sm.triangles))
        struct.pack_into(">II", desc, 0x24, render_ptr, ctrl_ptr)
        struct.pack_into(">II", desc, 0x30, d30_ptr, material_ptr[sm.material])
        desc_ptr = _append(data, bytes(desc), 4)
        sub_ptrs.append(desc_ptr)
        note = (f"{sm.label}: {len(verts)} vertices ({plan.main_count}+{plan.published - plan.main_count} stream), "
                f"{len(sm.triangles)} triangles in {bc} batch(es), {len(uvs)} UVs, {len(plan.commands)//2} skin words")
        if plan.folded:
            note += f", {plan.folded} vertices limited to 2 weights"
        if clamped[0]:
            note += f", {clamped[0]} values clamped (positions must stay within +-8 units, UVs within +-64)"
        report.append(note)

    # --- mesh descriptor + TOC -------------------------------------------
    for j, p in enumerate(sub_ptrs):
        struct.pack_into(">II", data, table_ptr + j * 8, 0, p)
    mesh = bytearray(data[t.mesh_desc:t.mesh_desc + 0x40])
    struct.pack_into(">I", mesh, 8, len(sub_ptrs))
    struct.pack_into(">I", mesh, 12, table_ptr)
    data[mesh_ptr:mesh_ptr + 0x40] = mesh
    block_end = _align(data, 32)
    mesh_size = block_end - mesh_ptr
    if mesh_size > 0x00FFFFFF:
        raise ValueError("GameCube mesh block exceeds 16 MB")
    rows = [bytes(data[t.toc + i * 12:t.toc + i * 12 + 12]) for i in range(t.toc_count)]
    out_rows = []
    inserted = False
    for row in rows:
        if row[0] == 2 and not inserted:
            out_rows.extend(new_rows)
            inserted = True
            row = struct.pack(">II", (2 << 24) | mesh_size, mesh_ptr) + row[8:]
        out_rows.append(row)
    if not inserted:
        out_rows.extend(new_rows)
    toc_ptr = _append(data, b"".join(out_rows), 16)
    struct.pack_into(">II", data, 8, len(out_rows), toc_ptr)
    _align(data, 32)
    return bytes(data), report


# ---------------------------------------------------------------------------
# GCNT / TXPK writer (CMPR)
# ---------------------------------------------------------------------------

def _resize_pow2(np, img, max_size: int):
    """Resize float RGBA (top-down) to power-of-two dimensions <= max_size."""
    h, w = img.shape[:2]

    def target(n):
        p = 8
        while p * 2 <= min(max(n, 8), max_size):
            p *= 2
        return p
    W, H = target(w), target(h)
    ys = np.minimum(((np.arange(H) + 0.5) * h / H).astype(np.int64), h - 1)
    xs = np.minimum(((np.arange(W) + 0.5) * w / W).astype(np.int64), w - 1)
    if W < w or H < h:                      # area filter when shrinking
        fy, fx = max(1, h // H), max(1, w // W)
        hh, ww = (h // fy) * fy, (w // fx) * fx
        small = img[:hh, :ww].reshape(hh // fy, fy, ww // fx, fx, 4).mean(axis=(1, 3))
        h2, w2 = small.shape[:2]
        ys = np.minimum(((np.arange(H) + 0.5) * h2 / H).astype(np.int64), h2 - 1)
        xs = np.minimum(((np.arange(W) + 0.5) * w2 / W).astype(np.int64), w2 - 1)
        return small[ys][:, xs]
    return img[ys][:, xs]


def encode_cmpr(np, img) -> Tuple[bytes, bool]:
    """GX CMPR: 8x8 tiles of four big-endian DXT1-style blocks."""
    H, W = img.shape[:2]
    alpha = bool((img[..., 3] < 128).any())
    blocks = img.reshape(H // 4, 4, W // 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 4)
    rgb = blocks[..., :3]
    a = blocks[..., 3]
    transparent = a < 128
    has_t = transparent.any(1)
    mx = np.where(transparent[..., None], -1, rgb).max(1)
    mn = np.where(transparent[..., None], 256, rgb).min(1)
    mx = np.where(has_t[:, None] & (mx < 0), 0, mx)
    mn = np.where(has_t[:, None] & (mn > 255), 0, mn)

    def q565(c):
        c = np.clip(np.rint(c), 0, 255).astype(np.uint32)
        return (((c[:, 0] * 31 + 127) // 255) << 11) | (((c[:, 1] * 63 + 127) // 255) << 5) | ((c[:, 2] * 31 + 127) // 255)

    e0, e1 = q565(mx), q565(mn)
    swap = e0 < e1
    e0, e1 = np.where(swap, e1, e0), np.where(swap, e0, e1)
    c0 = np.where(has_t, e1, e0)
    c1 = np.where(has_t, e0, e1)
    four = c0 > c1
    four_eq = (c0 == c1) & ~has_t

    def rgbf(c):
        return np.stack([((c >> 11) & 31) * 255.0 / 31, ((c >> 5) & 63) * 255.0 / 63, (c & 31) * 255.0 / 31], -1)

    p0, p1 = rgbf(c0), rgbf(c1)
    p2 = np.where(four[:, None], (2 * p0 + p1) / 3, (p0 + p1) / 2)
    p3 = np.where(four[:, None], (p0 + 2 * p1) / 3, 1e9)
    pal = np.stack([p0, p1, p2, p3], 1)
    dist = ((rgb[:, :, None, :] - pal[:, None, :, :]) ** 2).sum(-1)
    sel = dist.argmin(-1).astype(np.uint32)
    sel = np.where(transparent & has_t[:, None], 3, sel)
    sel = np.where(four_eq[:, None], 0, sel)
    bits = np.zeros(len(blocks), dtype=np.uint32)
    for i in range(16):
        bits |= sel[:, i] << np.uint32(30 - 2 * i)
    block_bytes = np.zeros((len(blocks), 8), dtype=np.uint8)
    block_bytes[:, 0] = c0 >> 8
    block_bytes[:, 1] = c0 & 255
    block_bytes[:, 2] = c1 >> 8
    block_bytes[:, 3] = c1 & 255
    for i in range(4):
        block_bytes[:, 4 + i] = (bits >> np.uint32(24 - 8 * i)) & 255
    grid = block_bytes.reshape(H // 4, W // 4, 8)
    out = bytearray()
    for ty in range(0, H // 4, 2):
        for tx in range(0, W // 4, 2):
            out += grid[ty, tx].tobytes() + grid[ty, tx + 1].tobytes()
            out += grid[ty + 1, tx].tobytes() + grid[ty + 1, tx + 1].tobytes()
    return bytes(out), alpha


_GCNT_TOOL = b" treyarchgct.8bi v2.2.4#0"


def gcnt_from_rgba(np, img, max_size: int) -> bytes:
    img = _resize_pow2(np, np.asarray(img, dtype=np.float64), max_size)
    H, W = img.shape[:2]
    payload, alpha = encode_cmpr(np, img)
    header = bytearray(0x40)
    header[0:4] = b"GCNT"
    struct.pack_into(">III", header, 4, 3, 0x40, len(payload))
    struct.pack_into(">HH", header, 0x10, W, H)
    header[0x14] = 14
    header[0x15] = 2 if alpha else 1
    header[0x20:0x20 + len(_GCNT_TOOL)] = _GCNT_TOOL
    return bytes(header) + payload


def build_txpk(textures: Sequence[Tuple[str, bytes]]) -> bytes:
    count = len(textures)
    head = bytearray(b"TXPK" + struct.pack(">III", 1, count, 0))
    head += bytes(count * 0x30)
    out = bytearray(head)
    for i, (name, blob) in enumerate(textures):
        while len(out) % 0x1000:
            out.append(0)
        off = len(out)
        out += blob
        e = 0x10 + i * 0x30
        struct.pack_into(">I", out, e, gc_hash(name))
        nb = name.encode("ascii", "replace")[:27]
        out[e + 4:e + 4 + len(nb)] = nb
        struct.pack_into(">II", out, e + 0x20, off, len(blob))
    while len(out) % 0x20:
        out.append(0)
    return bytes(out)
