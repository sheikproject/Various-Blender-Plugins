"""From-scratch writer for PC .ltimesh (LTIM v0x501) files.

Built from the decompiled loader (Ltimesh_Parse 0x5C8470, mesh relocation
0x5C8110 / submesh relocation 0x5C8010, stream upload 0x5C9480 / 0x5C9540,
material lookup 0x5C7D10) and retail files.  Unlike the old exporter, which
patched a retail file in place, this writes a new file that contains only the
structures the game reads.  A retail .ltimesh of the same slot is used for
the skeleton (bind matrices), the 'shrekskin' shader record and constant
header words; nothing else is carried over.

No Blender API here; the Blender side collects geometry into MeshPart.

File layout written (little-endian, every pointer is a file offset; header
+0x10 = 0 so the loader adds the load address):

  0x00 header   'LTIM' 0x501 count toc 0 ...
  TOC           count x 12: (kind<<24 | size, data, name record)
                kind 1 = material (all before the meshes), kind 2 = mesh
  name record   [engine hash][ascii name][zero pad to 32]   (compared as 32 bytes)
  material      0x60 desc: +0 name rec, +4 shader rec, +8/+C runtime links,
                +0x18 + k*8 texture record of slot k (0..7)
  mesh          0x40 desc + table (sub_count x [1, submesh header]) right after it:
                +0 name rec, +8 sub count, +C table, +10 bone count,
                +14 bind matrices (bone count x 64), +20.. bounds
  submesh       0x70 header:
                +00 material name rec   +08 palette count  +0C palette (u16)
                +10 center xyz, +1C 1.0, +20 radius        +28 prim type 5 (strip)
                +2C index count  +30 face desc  +34 vertex desc (64 B/v)
                +38 uv desc (8 B/v)  +3C aux desc (24 B/v, dynamic, runtime filled)
                +40 render desc (64 B/v)  +44 batch count  +48 batch table
                +4C vertex count  +50 stride 64  +60 control block
  control       [ptr shader rec][u16 palette...][pad 4][face desc][u16 strip]
  stream desc   [data ptr][byte size][usage/format word][0]
  batch (0x1C)  [bone count][remap ptr][first vertex][vertex count]
                [first index][index count][index count - 2];  remap = u16
                indices into the part's palette.  The vertex shader holds at
                most 24 bones, so parts using more are split into batches.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

MAX_BATCH_BONES = 24
STRIDE = 64
MAX_NAME = 27

Influences = Tuple[Tuple[int, float], ...]


@dataclass
class MeshPart:
    """One material of one mesh group, in game space (Y-up)."""
    mesh: str
    material: str
    textures: List[str]
    # corners: (position, normal, uv (Blender convention), influences)
    corners: List[Tuple[Tuple[float, float, float], Tuple[float, float, float],
                        Tuple[float, float], Influences]] = field(default_factory=list)
    triangles: List[Tuple[int, int, int]] = field(default_factory=list)   # Blender winding
    label: str = ""
    shader: str = ""          # material function, e.g. 'shrekskin' (default: template's)
    stride: int = 64          # 64 skinned; static: 24 (pos,color,uv) 32 (pos,nrm,uv) 36 (pos,nrm,color,uv)
    colors: List[int] = field(default_factory=list)   # per corner ARGB (static strides 24/36)

STATIC_STRIDES = (24, 32, 36)

# Texture-pointer slots per shader (offsets +0x18 + k*8), from every retail
# material: only these fields are relocated by the shader classes.
SHADER_SLOTS = {"shrekskin": 8, "shrek_specular": 2}
DEFAULT_SLOTS = 1
SHADER_STRIDE = {"shreksimple": 24, "shrek_grass": 24, "shrek_scrolluv": 24, "shrek_layered": 36,
                 "shrek_staticlit": 32, "shrek_specular": 36, "shrekskin": 64}
# Retail material descriptors per shader (pointers zeroed), used when the
# template has no material of that shader.
DEFAULT_MATERIALS = {
    "shreksimple": "00000000000000000000000000000000" "03000000000000000000000000000000" "00000000000000000000000000000000" "00000000",
    "shrek_staticlit": "00000000000000000000000000000000" "03000000000000000000000000000000" "02000000000000000000000001000000" "00000000",
    "shrek_specular": "00000000000000000000000000000000" "02000000000000000000000000000000" "00000000000000000100000000000000",
    "shrek_scrolluv": "00000000000000000000000000000000" "02000000000000000000000000000000" "9a99193f000000000000000000000000" "00000000000000000000000000000000" "00000000",
    "shrek_grass": "00000000000000000000000000000000" "02000000000000000000000000000000" "0ad7a33c05000000",
}


def shader_slots(shader: str) -> int:
    return SHADER_SLOTS.get(shader, DEFAULT_SLOTS)


def engine_hash(text: str) -> int:
    value = 0
    for ch in str(text):
        value = ((value << 5) | (value >> 27)) & 0xFFFFFFFF
        value ^= ord(ch)
    return value


def name_record(name: str) -> bytes:
    raw = struct.pack("<I", engine_hash(name)) + name.encode("ascii", "replace") + b"\0"
    return raw.ljust(max(0x20, (len(raw) + 3) & ~3), b"\0")


def _u32(d, o):
    return struct.unpack_from("<I", d, o)[0]


class _Buf:
    def __init__(self):
        self.b = bytearray()

    def align(self, n):
        while len(self.b) % n:
            self.b.append(0)
        return len(self.b)

    def put(self, blob, align=4):
        off = self.align(align)
        self.b += blob
        return off

    def reserve(self, size, align=4):
        return self.put(bytes(size), align)

    def w32(self, off, *vals):
        struct.pack_into(f"<{len(vals)}I", self.b, off, *vals)


# ---------------------------------------------------------------------------
# template
# ---------------------------------------------------------------------------

@dataclass
class Template:
    mesh_desc: bytes
    mesh_row_word: int
    material_row_word: int
    material_desc: bytes
    shader_record: bytes
    sub_header: bytes
    bone_count: int
    bind_matrices: bytes
    mesh_name: str
    material_descs: Dict[str, Tuple[int, bytes]]
    vertex_usage: int
    uv_usage: int
    aux_usage: int
    render_usage: int
    face_usage: int


def read_template(raw: bytes) -> Template:
    d = raw
    if d[:4] != b"LTIM" or _u32(d, 4) != 0x501:
        raise ValueError("Template is not a PC .ltimesh (LTIM 0x501)")
    count, toc = _u32(d, 8), _u32(d, 12)
    mesh_row = mat_row = None
    for i in range(count):
        row = toc + i * 12
        kind = d[row + 3]
        if kind == 2 and mesh_row is None:
            mesh_row = row
        elif kind == 1 and mat_row is None:
            mat_row = row
    if mesh_row is None or mat_row is None:
        raise ValueError("Template has no mesh or no material")
    md = _u32(d, mesh_row + 4)
    bones = _u32(d, md + 0x10)
    matrices = _u32(d, md + 0x14)
    sh = _u32(d, _u32(d, md + 0x0C) + 4)
    mat_desc = _u32(d, mat_row + 4)
    shader = _u32(d, mat_desc + 4)

    def usage(desc_ptr):
        return _u32(d, desc_ptr + 8) if desc_ptr else 0

    name_ptr = _u32(d, md)
    mesh_name = d[name_ptr + 4:name_ptr + 0x40].split(b"\0", 1)[0].decode("ascii", "replace")
    material_descs: Dict[str, Tuple[int, bytes]] = {}
    for i in range(count):
        row = toc + i * 12
        if d[row + 3] != 1:
            continue
        dp = _u32(d, row + 4)
        sp = _u32(d, dp + 4)
        shader_name = d[sp + 4:sp + 0x20].split(bytes(1), 1)[0].decode("ascii", "replace")
        size = _u32(d, row) & 0x00FFFFFF
        if shader_name not in material_descs and 0x18 < size <= 0x400:
            material_descs[shader_name] = (_u32(d, row), bytes(d[dp:dp + size]))
    return Template(
        mesh_desc=bytes(d[md:md + 0x40]),
        mesh_row_word=_u32(d, mesh_row),
        material_row_word=_u32(d, mat_row),
        material_desc=bytes(d[mat_desc:mat_desc + 0x60]),
        shader_record=bytes(d[shader:shader + 0x20]),
        sub_header=bytes(d[sh:sh + 0x70]),
        bone_count=bones,
        bind_matrices=bytes(d[matrices:matrices + bones * 64]) if bones else b"",
        mesh_name=mesh_name,
        material_descs=material_descs,
        vertex_usage=usage(_u32(d, sh + 0x34)),
        uv_usage=usage(_u32(d, sh + 0x38)),
        aux_usage=usage(_u32(d, sh + 0x3C)),
        render_usage=usage(_u32(d, sh + 0x40)),
        face_usage=usage(_u32(d, sh + 0x30)),
    )


# ---------------------------------------------------------------------------
# geometry preparation
# ---------------------------------------------------------------------------

def _normalize_influences(infl: Influences) -> List[Tuple[int, float]]:
    merged: Dict[int, float] = {}
    for bone, weight in infl:
        if weight > 0.0:
            merged[int(bone)] = merged.get(int(bone), 0.0) + float(weight)
    items = sorted(merged.items(), key=lambda kv: -kv[1])[:4]
    total = sum(w for _b, w in items)
    if not items or total <= 0.0:
        return [(0, 1.0)]
    return [(b, w / total) for b, w in items]


def _strip(tris):
    """Encode Blender (counter-clockwise, outward) triangles as one D3D strip.

    Retail strips are clockwise in Direct3D terms: the triangle starting at
    index i is (s[i], s[i+1], s[i+2]) for even i and (s[i+1], s[i], s[i+2])
    for odd i, and that order faces away from the vertex normals.  Each
    triangle is joined with degenerate indices and placed with the right
    parity, so every triangle keeps the retail winding (the old exporter's
    [b,b,a,c,c] pattern flipped every other triangle).
    """
    s: List[int] = []
    for a, b, c in tris:
        if a == b or b == c or a == c:
            continue
        x, y, z = a, c, b                 # clockwise = reversed Blender order
        start = len(s) + 2 if s else 0    # where the real triangle begins
        order = (x, y, z) if start % 2 == 0 else (y, x, z)
        if s:
            s += [s[-1], order[0]]
        s += order
    return s


@dataclass
class _Batch:
    bones: List[int]                 # global bone ids, local index = position
    vertices: List[int]              # unique corner ids
    triangles: List[Tuple[int, int, int]]


def _make_batches(part: MeshPart, skins: List[List[Tuple[int, float]]]) -> List[_Batch]:
    """Greedy split of triangles into batches of <= 24 bones."""
    def tri_bones(tri):
        out = set()
        for c in tri:
            for b, _w in skins[c]:
                out.add(b)
        return out

    all_bones = set()
    for s in skins:
        all_bones.update(b for b, _w in s)
    if len(all_bones) <= MAX_BATCH_BONES:
        verts = list(range(len(part.corners)))
        return [_Batch(sorted(all_bones), verts, list(part.triangles))]
    order = sorted(part.triangles, key=lambda t: tuple(sorted(tri_bones(t))))
    batches: List[_Batch] = []
    cur_bones: set = set()
    cur_tris: List[Tuple[int, int, int]] = []
    for tri in order:
        tb = tri_bones(tri)
        if len(tb) > MAX_BATCH_BONES:
            raise ValueError(f"{part.label}: one triangle uses {len(tb)} bones")
        if cur_tris and len(cur_bones | tb) > MAX_BATCH_BONES:
            batches.append((cur_bones, cur_tris))
            cur_bones, cur_tris = set(), []
        cur_bones |= tb
        cur_tris.append(tri)
    if cur_tris:
        batches.append((cur_bones, cur_tris))
    out = []
    for bones, tris in batches:
        verts = []
        seen = set()
        for tri in tris:
            for c in tri:
                if c not in seen:
                    seen.add(c)
                    verts.append(c)
        out.append(_Batch(sorted(bones), verts, tris))
    return out


# ---------------------------------------------------------------------------
# writer
# ---------------------------------------------------------------------------

def build_ltim(template_raw: bytes, parts: Sequence[MeshPart]) -> Tuple[bytes, List[str]]:
    t = read_template(template_raw)
    if not parts:
        raise ValueError("Nothing to export")
    report: List[str] = []
    for p in parts:
        for label, name in (("mesh", p.mesh), ("material", p.material)):
            if not name or len(name) > MAX_NAME or not name.isascii():
                raise ValueError(f"{p.label}: {label} name {name!r} must be 1-{MAX_NAME} ASCII characters")
        for tex in p.textures:
            if tex and (len(tex) > MAX_NAME or not tex.isascii()):
                raise ValueError(f"{p.label}: texture name {tex!r} must be <= {MAX_NAME} ASCII characters")

    out = _Buf()
    out.reserve(0x20)
    meshes: List[str] = []
    for p in parts:
        if p.mesh not in meshes:
            meshes.append(p.mesh)
    materials: List[Tuple[str, Tuple[str, ...], str]] = []
    for p in parts:
        key = (p.material, tuple((list(p.textures) + [""] * 8)[:8]), p.shader or "")
        if key not in materials:
            materials.append(key)
    names_used = [m for m, _t, _s in materials]
    if len(set(names_used)) != len(names_used):
        dup = sorted({m for m in names_used if names_used.count(m) > 1})
        raise ValueError(f"Material name(s) {dup} are used with different textures; give each material its own name")
    toc_count = len(materials) + len(meshes)
    toc = out.reserve(toc_count * 12, 16)

    # shared records
    shader_rec = out.put(t.shader_record)
    template_shader = t.shader_record[4:].split(bytes(1), 1)[0].decode("ascii", "replace")
    shader_recs: Dict[str, int] = {template_shader: shader_rec, "": shader_rec}

    def shader_record(name):
        if name not in shader_recs:
            shader_recs[name] = out.put(name_record(name)[:0x20])
        return shader_recs[name]
    blank_tex = out.put(bytes(0x20))
    tex_rec: Dict[str, int] = {}

    def texture_record(name):
        if not name:
            return blank_tex
        if name not in tex_rec:
            tex_rec[name] = out.put(name_record(name)[:0x20])
        return tex_rec[name]

    rows: List[bytes] = []
    mat_name_rec: Dict[str, int] = {}
    mat_shader: Dict[str, int] = {}
    for name, textures, shader in materials:
        nrec = out.put(name_record(name))
        sname = shader or template_shader
        if sname in t.material_descs:
            row_word, base = t.material_descs[sname]
        elif sname in DEFAULT_MATERIALS:
            base = bytes.fromhex(DEFAULT_MATERIALS[sname])
            row_word = (1 << 24) | len(base)
        else:
            base, row_word = t.material_desc, t.material_row_word
        desc = bytearray(base)
        mat_shader[name] = shader_record(shader)
        struct.pack_into("<IIII", desc, 0, nrec, mat_shader[name], 0, 0)
        for k in range(min(shader_slots(sname), (len(desc) - 0x18) // 8)):
            tex = textures[k] if k < len(textures) else ""
            struct.pack_into("<I", desc, 0x18 + k * 8, texture_record(tex))
        dptr = out.put(bytes(desc), 16)
        rows.append(struct.pack("<III", row_word, dptr, nrec))
        mat_name_rec[name] = nrec

    for mesh_name in meshes:
        mparts = [p for p in parts if p.mesh == mesh_name]
        nrec = out.put(name_record(mesh_name))
        mdesc = out.reserve(0x40, 16)
        table = out.reserve(8 * len(mparts), 4)
        skinned = any(p.stride == STRIDE for p in mparts)
        matrices = out.put(t.bind_matrices, 16) if (t.bind_matrices and skinned) else 0
        sub_ptrs: List[int] = []
        all_pts: List[Tuple[float, float, float]] = []
        for p in mparts:
            sub_ptrs.append(_write_part(out, t, p, mat_name_rec[p.material], mat_shader[p.material], report, all_pts))
        md = bytearray(t.mesh_desc)
        struct.pack_into("<IIIIII", md, 0, nrec, 0, len(sub_ptrs), table, t.bone_count if skinned else 0, matrices)
        struct.pack_into("<II", md, 0x18, 0, 0)
        struct.pack_into("<I", md, 0x3C, sum(len(p.triangles) for p in mparts))   # triangle count
        if all_pts:
            lo = [min(q[k] for q in all_pts) for k in range(3)]
            hi = [max(q[k] for q in all_pts) for k in range(3)]
            c = [(a + b) * 0.5 for a, b in zip(lo, hi)]
            r = max(math.sqrt(sum((q[k] - c[k]) ** 2 for k in range(3))) for q in all_pts)
            struct.pack_into("<5f", md, 0x20, c[0], c[1], c[2], 1.0, r)
        out.b[mdesc:mdesc + 0x40] = md
        for j, sp in enumerate(sub_ptrs):
            out.w32(table + j * 8, 0, sp)
        size = out.align(16) - mdesc
        rows.append(struct.pack("<III", (2 << 24) | min(size, 0xFFFFFF), mdesc, nrec))

    for i, row in enumerate(rows):
        out.b[toc + i * 12:toc + i * 12 + 12] = row
    out.b[0:4] = b"LTIM"
    out.w32(4, 0x501, toc_count, toc, 0)
    out.align(16)
    data = bytes(out.b)
    validate_ltim(data)
    return data, report


def _write_static_part(out: _Buf, t: Template, p: MeshPart, mat_rec: int, shader_rec: int,
                       report: List[str], all_pts) -> int:
    """Stage/prop part: no skin, only the vertex stream, faces and control block."""
    st = p.stride
    vb = bytearray()
    for i, (pos, nrm, uv, _infl) in enumerate(p.corners):
        color = p.colors[i] if i < len(p.colors) else 0xFFFFFFFF
        u, v = uv[0], 1.0 - uv[1]
        if st == 24:
            vb += struct.pack("<3fI2f", *pos, color, u, v)
        elif st == 32:
            vb += struct.pack("<3f3f2f", *pos, *nrm, u, v)
        else:
            vb += struct.pack("<3f3fI2f", *pos, *nrm, color, u, v)
    vc = len(p.corners)
    if vc > 0xFFFF:
        raise ValueError(f"{p.label}: {vc} vertices exceed 65535; split the mesh")
    strip = _strip(p.triangles)
    if not strip:
        raise ValueError(f"{p.label}: no triangles")
    pts = [c[0] for c in p.corners]
    all_pts.extend(pts)
    ctrl = out.align(16)
    face_bytes = struct.pack(f"<{len(strip)}H", *strip)
    face_desc = ctrl + 4
    out.b += struct.pack("<I", shader_rec) + struct.pack("<4I", face_desc + 16, len(face_bytes),
                                                         t.face_usage or 0x00080000, 0) + face_bytes
    vdesc = out.align(4)
    out.b += struct.pack("<4I", vdesc + 16, len(vb), t.vertex_usage or 0x00080000, 0) + vb
    lo = [min(q[k] for q in pts) for k in range(3)]
    hi = [max(q[k] for q in pts) for k in range(3)]
    center = [(a + b) * 0.5 for a, b in zip(lo, hi)]
    radius = max(math.sqrt(sum((q[k] - center[k]) ** 2 for k in range(3))) for q in pts)
    h = bytearray(t.sub_header)
    struct.pack_into("<IIII", h, 0, mat_rec, 0, 0, 0)
    struct.pack_into("<5f", h, 0x10, center[0], center[1], center[2], 1.0, radius)
    struct.pack_into("<IIII", h, 0x24, 0, 5, len(strip), face_desc)
    struct.pack_into("<IIIIII", h, 0x34, vdesc, 0, 0, 0, 0, 0)
    struct.pack_into("<II", h, 0x4C, vc, st)
    struct.pack_into("<III", h, 0x54, 0, 0, 0)
    struct.pack_into("<I", h, 0x60, ctrl)
    h[0x64:0x70] = bytes(12)
    hptr = out.put(bytes(h), 16)
    report.append(f"{p.label or p.material}: {vc} vertices, {len(p.triangles)} triangles, static stride {st}")
    return hptr


def _write_part(out: _Buf, t: Template, p: MeshPart, mat_rec: int, shader_rec: int,
                report: List[str], all_pts) -> int:
    if p.stride in STATIC_STRIDES:
        return _write_static_part(out, t, p, mat_rec, shader_rec, report, all_pts)
    if p.stride != STRIDE:
        raise ValueError(f"{p.label}: unsupported vertex stride {p.stride}")
    skins = [_normalize_influences(c[3]) for c in p.corners]
    for s in skins:
        for b, _w in s:
            if b >= t.bone_count and t.bone_count:
                raise ValueError(f"{p.label}: bone {b} is outside the template's {t.bone_count} bones")
    batches = _make_batches(p, skins)
    palette = sorted({b for bt in batches for b in bt.bones})
    pal_index = {b: i for i, b in enumerate(palette)}
    batched = len(batches) > 1

    # vertex order = batch order (vertices are duplicated per batch)
    vb = bytearray(); uvb = bytearray(); rb = bytearray()
    strip_all: List[int] = []
    batch_rows = []
    remaps = []
    pts = []
    for bt in batches:
        first_v = len(vb) // STRIDE
        local = {c: first_v + i for i, c in enumerate(bt.vertices)}
        bone_slot = {b: i for i, b in enumerate(bt.bones)} if batched else pal_index
        for c in bt.vertices:
            pos, nrm, uv, _infl = p.corners[c]
            s = skins[c]
            idx = [float(bone_slot[b]) for b, _w in s] + [255.0] * (4 - len(s))
            wts = [w for _b, w in s] + [0.0] * (4 - len(s))
            vb += struct.pack("<3f3f2f4f4f", *pos, *nrm, uv[0], 1.0 - uv[1], *idx, *wts)
            uvb += struct.pack("<2f", uv[0], 1.0 - uv[1])
            gl = [b for b, _w in s] + [255] * (4 - len(s))
            loc = [int(i) for i in idx] if not batched else gl
            wb = [max(0, min(255, int(round(w * 255.0)))) for w in wts]
            rb += struct.pack("<3fI3fI", *pos, 0, *nrm, 0)
            rb += bytes(min(255, g) for g in gl) + struct.pack("<4f", *wts)
            rb += bytes(min(255, x) for x in loc) + bytes(wb) + b"\xCD\xCD\xCD\xCD"
            pts.append(pos)
        first_i = len(strip_all)
        strip = _strip([(local[a], local[b], local[c]) for a, b, c in bt.triangles])
        strip_all += strip
        if batched:
            remaps.append([pal_index[b] for b in bt.bones])
            batch_rows.append((len(bt.bones), first_v, len(bt.vertices), first_i, len(strip)))
    vc = len(vb) // STRIDE
    if vc > 0xFFFF:
        raise ValueError(f"{p.label}: {vc} vertices exceed 65535; split the mesh")
    if not strip_all:
        raise ValueError(f"{p.label}: no triangles")
    all_pts.extend(pts)

    # control block: [shader rec ptr][u16 palette][pad][face desc][strip]
    ctrl = out.align(16)
    face_bytes = struct.pack(f"<{len(strip_all)}H", *strip_all)
    pal_bytes = struct.pack(f"<{len(palette)}H", *palette) if palette else b""
    head = struct.pack("<I", shader_rec) + pal_bytes
    head = head.ljust((len(head) + 3) & ~3, b"\0")
    face_desc = ctrl + len(head)
    face_data = face_desc + 16
    out.b += head + struct.pack("<4I", face_data, len(face_bytes), t.face_usage or 0x00080000, 0) + face_bytes

    def stream(payload, usage):
        dsc = out.align(4)
        out.b += struct.pack("<4I", dsc + 16, len(payload), usage, 0) + payload
        return dsc

    vdesc = stream(bytes(vb), t.vertex_usage or 0x00080000)
    udesc = stream(bytes(uvb), t.uv_usage or 0x00080000)
    adesc = stream(bytes(vc * 24), t.aux_usage or 0x02080000)
    rdesc = stream(bytes(rb), t.render_usage or 0x00000002)
    btable = 0
    if batched:
        rptrs = [out.put(struct.pack(f"<{len(r)}H", *r)) for r in remaps]
        btable = out.align(4)
        for (nb, fv, nv, fi, ni), rp in zip(batch_rows, rptrs):
            out.b += struct.pack("<7I", nb, rp, fv, nv, fi, ni, max(0, ni - 2))

    lo = [min(q[k] for q in pts) for k in range(3)]
    hi = [max(q[k] for q in pts) for k in range(3)]
    center = [(a + b) * 0.5 for a, b in zip(lo, hi)]
    radius = max(math.sqrt(sum((q[k] - center[k]) ** 2 for k in range(3))) for q in pts)
    h = bytearray(t.sub_header)
    struct.pack_into("<IIII", h, 0, mat_rec, 0, len(palette), ctrl + 4 if palette else 0)
    struct.pack_into("<5f", h, 0x10, center[0], center[1], center[2], 1.0, radius)
    struct.pack_into("<IIII", h, 0x24, 0, 5, len(strip_all), face_desc)
    struct.pack_into("<IIIIII", h, 0x34, vdesc, udesc, adesc, rdesc, len(batch_rows), btable)
    struct.pack_into("<II", h, 0x4C, vc, STRIDE)
    struct.pack_into("<III", h, 0x54, 0, 0, 0)
    struct.pack_into("<I", h, 0x60, ctrl)
    h[0x64:0x70] = bytes(12)
    hptr = out.put(bytes(h), 16)
    report.append(f"{p.label or p.material}: {vc} vertices, {len(p.triangles)} triangles, "
                  f"{len(palette)} bones" + (f" in {len(batch_rows)} batches" if batched else ""))
    return hptr


# ---------------------------------------------------------------------------
# validation (mirrors what Ltimesh_Parse and the renderer read)
# ---------------------------------------------------------------------------

def validate_ltim(data: bytes) -> None:
    n = len(data)

    def ptr(off, size, what):
        if off <= 0 or off + size > n:
            raise ValueError(f"LTIM check: {what} 0x{off:X}+0x{size:X} is outside the file")

    if data[:4] != b"LTIM" or _u32(data, 4) != 0x501 or _u32(data, 8) == 0:
        raise ValueError("LTIM check: bad header")
    count, toc = _u32(data, 8), _u32(data, 12)
    ptr(toc, count * 12, "TOC")
    mats = []
    for i in range(count):
        row = toc + i * 12
        kind, dp, nr = data[row + 3], _u32(data, row + 4), _u32(data, row + 8)
        ptr(nr, 0x20, f"row {i} name")
        if kind == 1:
            ptr(dp, 0x18, f"material {i}")
            if _u32(data, dp) != nr:
                raise ValueError(f"LTIM check: material {i} name pointer differs from its row")
            sp = _u32(data, dp + 4)
            ptr(sp, 0x20, "shader record")
            sname = data[sp + 4:sp + 0x20].split(bytes(1), 1)[0].decode("ascii", "replace")
            size = _u32(data, row) & 0x00FFFFFF
            for k in range(min(shader_slots(sname), max(0, (size - 0x18) // 8))):
                ptr(_u32(data, dp + 0x18 + k * 8), 0x20, f"material {i} texture {k}")
            mats.append(bytes(data[nr:nr + 0x20]))
        elif kind == 2:
            ptr(dp, 0x40, f"mesh {i}")
            sc, table, bones, mtx = _u32(data, dp + 8), _u32(data, dp + 12), _u32(data, dp + 16), _u32(data, dp + 20)
            ptr(table, sc * 8, "submesh table")
            if bones:
                ptr(mtx, bones * 64, "bind matrices")
            for j in range(sc):
                sh = _u32(data, table + j * 8 + 4)
                ptr(sh, 0x64, f"submesh {j}")
                if bytes(data[_u32(data, sh):_u32(data, sh) + 0x20]) not in mats:
                    raise ValueError(f"LTIM check: submesh {j} material is not an earlier material row")
                vc, st = _u32(data, sh + 0x4C), _u32(data, sh + 0x50)
                for off, per in ((0x34, st), (0x38, 8), (0x3C, 24), (0x40, 64)):
                    dsc = _u32(data, sh + off)
                    if off != 0x34 and dsc == 0 and st != STRIDE:
                        continue          # static parts have no skin streams
                    if off != 0x34 and st != STRIDE:
                        per = _u32(data, dsc + 4) // max(vc, 1)   # layered extra streams
                    ptr(dsc, 16, f"submesh {j} stream +0x{off:X}")
                    ptr(_u32(data, dsc), _u32(data, dsc + 4), f"submesh {j} stream +0x{off:X} data")
                    if _u32(data, dsc + 4) != vc * per:
                        raise ValueError(f"LTIM check: submesh {j} stream +0x{off:X} size mismatch")
                fd = _u32(data, sh + 0x30)
                ptr(fd, 16, f"submesh {j} faces")
                fp, fs = _u32(data, fd), _u32(data, fd + 4)
                ptr(fp, fs, f"submesh {j} face data")
                if fs != _u32(data, sh + 0x2C) * 2:
                    raise ValueError(f"LTIM check: submesh {j} index count mismatch")
                idx = struct.unpack_from(f"<{fs // 2}H", data, fp)
                if idx and max(idx) >= vc:
                    raise ValueError(f"LTIM check: submesh {j} index {max(idx)} >= {vc} vertices")
                pc, pp = _u32(data, sh + 8), _u32(data, sh + 0x0C)
                if pc:
                    ptr(pp, pc * 2, f"submesh {j} palette")
                    pal = struct.unpack_from(f"<{pc}H", data, pp)
                    if bones and max(pal) >= bones:
                        raise ValueError(f"LTIM check: submesh {j} palette bone {max(pal)} >= {bones}")
                ctrl = _u32(data, sh + 0x60)
                ptr(ctrl, 4, f"submesh {j} control")
                ptr(_u32(data, ctrl), 0x20, f"submesh {j} control record")
                nb, bt = _u32(data, sh + 0x44), _u32(data, sh + 0x48)
                local_limit = pc if not nb else MAX_BATCH_BONES
                if nb:
                    ptr(bt, nb * 0x1C, f"submesh {j} batches")
                    covered = 0
                    for k in range(nb):
                        b = struct.unpack_from("<7I", data, bt + k * 0x1C)
                        ptr(b[1], b[0] * 2, f"submesh {j} batch {k} remap")
                        if b[0] > MAX_BATCH_BONES or b[2] + b[3] > vc or b[4] + b[5] > fs // 2:
                            raise ValueError(f"LTIM check: submesh {j} batch {k} out of range")
                        covered += b[3]
                    if covered != vc:
                        raise ValueError(f"LTIM check: submesh {j} batches cover {covered}/{vc} vertices")
                vp = _u32(data, _u32(data, sh + 0x34))
                for v in (range(vc) if st == STRIDE else ()):
                    ids = struct.unpack_from("<4f", data, vp + v * st + 32)
                    for x in ids:
                        if x != 255.0 and not (0 <= x < max(local_limit, 1)):
                            raise ValueError(f"LTIM check: submesh {j} vertex {v} bone slot {x}")
        else:
            raise ValueError(f"LTIM check: unknown TOC kind {kind}")
