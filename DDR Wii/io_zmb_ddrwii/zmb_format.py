"""
DDR Wii .zmb Binary Format  –  Pure Python reader/writer
=========================================================

Big-Endian GC/Wii format.

FILE LAYOUT (offsets from file start)
──────────────────────────────────────
0x00   ZmbHeader              (fixed, 0x40 bytes)
0x30   TextureNameTable       (variable – see header)
0x80   MaterialTable          (variable)
0x110  BoneTable header       (bone count, name table ptr)
0x120  Bone name blob         (Shift-JIS, for reference)
0x1c0  BoneNodeArray          (n_bones * 0xA0 bytes)
         – Last entry(ies) in the array that have non-zero
           submesh data are "mesh nodes" (e.g. emi_body)
         – A mesh node's submesh descriptor array starts
           immediately after its own 0xA0-byte node record.

DATA SECTIONS (per submesh)
────────────────────────────
All sections are packed contiguously in this order:
  1. Batch tables for all submeshes  (batch_count * 20 bytes each)
  2. Vertex-index lists              (u32 per index, all batches sequential)
  3. UV-index lists                  (u32 per index)
  4. Normal-index lists              (u32 per index)
  5. Bone-weight-index lists         (u32 per index)
  6. Vertex positions                (3 × float32 per vertex)
  7. Normals                         (3 × float32 per normal)
  8. UV coordinates                  (2 × float32 per UV)
  9. Bone weights                    (padding / 0xFF at EOF)

BATCH ENTRY  (20 bytes, or 32 when descriptor +0x04 high u16 != 0)
────────────────────────────────────
  +0x00  u32  (flags << 16) | strip_vertex_count
  +0x04  u32  p1 -> position-index list   (u32 each, low 16 bits used)
  +0x08  u32  p2 -> normal-index list
  +0x0C  u32  p3 -> RGBA8 color-index list
  +0x10  u32  p4 -> UV-index list (UV set 0, root pass)
  32-byte records only:
  +0x14  u32  p5 -> UV-index list (UV set 1, child passes; same UV pool)
  +0x18  u32  extra stream (unused by the supplied files)
  +0x1C  u32  extra stream (unused by the supplied files)

Vertices form a triangle strip; consecutive duplicate indices
signal a strip restart (degenerate triangle).

SUBMESH DESCRIPTOR  (0x40 bytes)
─────────────────────────────────
  +0x00  u32  material_index (root pass)
  +0x04  u32  high u16: 32-byte batch records; low u16: skinned (weight table)
  +0x08  u32  batch_count
  +0x0C  u32  vertex_count
  +0x10  u32  weight-table entry count
  +0x14  u32  normal_count
  +0x18  u32  uv_count
  +0x1C  u32  RGBA8 color count
  +0x20  u32  batch_table_offset
  +0x24  u32  vertex_array_offset   (float32 XYZ; 0x10 stride if node-table version < 2.0)
  +0x28  u32  weight_table_offset
  +0x2C  u32  normal_array_offset   (float32 XYZ; same stride rule)
  +0x30  u32  uv_array_offset       (float32 UV)
  +0x34  u32  RGBA8 color pool
  +0x38  u32  unk
  +0x3C  u32  unk
"""

import struct
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
from . import zmb_material


# ─────────────────────────────────────────────────────────────────────────────
# Low-level helpers
# ─────────────────────────────────────────────────────────────────────────────

def _ru32(data: bytes, off: int) -> int:
    return struct.unpack_from(">I", data, off)[0]

def _rf32(data: bytes, off: int) -> float:
    return struct.unpack_from(">f", data, off)[0]

def _ru16(data: bytes, off: int) -> int:
    return struct.unpack_from(">H", data, off)[0]

def _wu32(val: int) -> bytes:
    return struct.pack(">I", val)

def _wf32(val: float) -> bytes:
    return struct.pack(">f", val)

def _read_cstring(data: bytes, off: int, maxlen: int = 32) -> str:
    end = data.find(b"\x00", off, off + maxlen)
    if end == -1:
        end = off + maxlen
    return data[off:end].decode("latin-1", errors="replace")


# ─────────────────────────────────────────────────────────────────────────────
# Data classes
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class BatchEntry:
    bone_flags: int                   # high 16 bits of ci field
    strip_count: int                  # number of vertex indices in this strip
    vtx_indices:   List[int] = field(default_factory=list)
    uv_indices:    List[int] = field(default_factory=list)
    nrm_indices:   List[int] = field(default_factory=list)
    bone_indices:  List[int] = field(default_factory=list)
    color_indices: List[int] = field(default_factory=list)
    uv2_indices:   List[int] = field(default_factory=list)   # p5 (32-byte batches)


@dataclass
class Submesh:
    material_index: int
    batch_count: int
    vertex_count: int
    uv_count: int
    normal_count: int
    batch_table_off: int
    vertex_array_off: int
    normal_array_off: int
    uv_array_off: int
    bone_weight_off: int
    weight_table_off: int = 0   # character: per-vertex weight table (+0x28)
    color_count: int = 0        # stage: declared RGBA8 pool count (+0x1C)
    color_array_off: int = 0    # stage: RGBA8 pool pointer (+0x34)
    vtx_stride: int = 12        # executable-defined position stride: 0x0C
    batches: List[BatchEntry] = field(default_factory=list)
    vertices: List[Tuple[float, float, float]] = field(default_factory=list)
    normals:  List[Tuple[float, float, float]] = field(default_factory=list)
    uvs:      List[Tuple[float, float]] = field(default_factory=list)
    colors:   List[Tuple[float, float, float, float]] = field(default_factory=list)


@dataclass
class BoneNode:
    name: str
    local_matrix: List[float]     # 4×4 row-major
    aabb_min: Tuple[float, float, float]
    aabb_max: Tuple[float, float, float]
    parent_idx: int = -1
    node_idx: int = -1
    parent_node_idx: int = -1


@dataclass
class MeshNode:
    name: str
    local_matrix: List[float]
    aabb_min: Tuple[float, float, float]
    aabb_max: Tuple[float, float, float]
    parent_idx: int = -1   # index into mesh_nodes list (-1 = root)
    node_idx: int = -1
    parent_node_idx: int = -1
    submeshes: List[Submesh] = field(default_factory=list)


@dataclass
class ZmbFile:
    scale: float
    texture_names: List[str]
    material_count: int
    bones: List[BoneNode]
    mesh_nodes: List[MeshNode]
    texture_table: Optional[zmb_material.TextureTableInfo] = None
    material_table: Optional[zmb_material.MaterialTableInfo] = None
    raw: bytes = field(default=b"", repr=False)  # original bytes for export round-trip
    is_stage: bool = field(default=False)
    source_path: str = field(default="", repr=False)  # path of the file this was parsed from
    node_version: float = 2.0   # node-table header +0x04
    geom_stride: int = 12       # on-disk position/normal stride (16 when node_version < 2.0)


# ─────────────────────────────────────────────────────────────────────────────
# Reader
# ─────────────────────────────────────────────────────────────────────────────

MAGIC = b"ZMB GC\x00\x00"
BONE_NODE_STRIDE  = 0xA0   # each BoneNode / MeshNode record is 160 bytes
NODE_HDR_SIZE     = 0xB0   # the node-table header block before the first node
SUBMESH_DESC_SIZE = 0x40
BATCH_ENTRY_SIZE  = 20


def parse(data: bytes, force_stage: bool = False) -> ZmbFile:
    if data[:8] != MAGIC:
        raise ValueError(f"Not a ZMB GC file (magic={data[:8]!r})")

    scale = _rf32(data, 0x14)

    # ── Texture/material metadata ───────────────────────────────────────────
    # HP2/Winx use a BE u32 texture count (00 00 00 NN), while HP3/4/5
    # duplicate the same count in both u16 halves (00 NN 00 NN).  Both layouts
    # contain exactly NN names.  Adding the halves was the source of the bogus
    # extra texture entries in older importers.
    tex_table_off = _ru32(data, 0x18)
    mat_table_off = _ru32(data, 0x1c)
    node_hdr_off = _ru32(data, 0x20)
    if node_hdr_off <= 0 or node_hdr_off + NODE_HDR_SIZE > len(data):
        raise ValueError("Invalid ZMB node-table pointer")

    # Some HP2 stage OBJSET blocks deliberately contain no embedded texture or
    # material section.  The stage loader supplies those resources externally,
    # while the submesh descriptors retain their numeric material/slot ids.
    # Zero header pointers are therefore authoritative absence markers, not an
    # invalid file.  Never invent a table by scanning binary data for plausible
    # strings or records.
    texture_table = None
    texture_names = []
    if tex_table_off:
        texture_end = mat_table_off if mat_table_off > tex_table_off else node_hdr_off
        texture_table = zmb_material.parse_texture_table(data, tex_table_off, texture_end)
        texture_names = list(texture_table.names)

    material_table = None
    material_count = 0
    if mat_table_off:
        runtime_texture_count = texture_table.runtime_count if texture_table is not None else 0
        material_table = zmb_material.parse_material_table(
            data, runtime_texture_count, mat_table_off, node_hdr_off)
        material_count = material_table.root_count

    # ── Bone / mesh node table ───────────────────────────────────────────────
    declared_node_count = _ru32(data, node_hdr_off)
    # Node-table version (+0x04).  CzanModel's loader (identical in the HP2,
    # HP3, HP4, HP5 and Winx executables) compacts position and normal pools
    # from a 0x10-byte on-disk stride to 0x0C when this version is below 2.0.
    # HP1-era resources such as HP2's HP1A_01.zmb use version 1.0.
    node_version = _rf32(data, node_hdr_off + 4)
    geom_stride = 16 if (node_version == node_version and node_version < 2.0) else 12
    # CzanModel's table count includes the implicit root represented by the
    # 0xB0-byte node-table header.  Only count-1 physical 0xA0-byte records
    # follow it.  Reading the declared count used to consume the first submesh
    # descriptor as a fake empty node in every supplied HP/Winx file.
    n_nodes = max(0, declared_node_count - 1)

    # NODE_HDR_SIZE (0xB0) covers the 16-byte header, the ShiftJIS name blob,
    # several identity matrices and the root-parent sentinel.
    # Real bone/mesh nodes begin immediately after it.
    first_node_off = node_hdr_off + NODE_HDR_SIZE

    # Pre-determine is_stage by scanning bone names before parsing submeshes.
    # This is needed so _parse_submesh gets the correct is_stage flag.
    _char_kw = ('hip','spine','arm','leg','foot','hand','neck','collar',
                'shoulder','elbow','knee','toe','finger','thumb','index','middle',
                'head','bone_','pelvis','chest','clavicle','wrist','ankle',
                'wing','tail','hair','skirt','ribbon','acc','db_','zdraw_')
    _pre_bone_names = []; _pre_n_sm = []
    for _pi in range(n_nodes):
        _pb = node_hdr_off + NODE_HDR_SIZE + _pi * BONE_NODE_STRIDE
        if _pb + BONE_NODE_STRIDE > len(data): break
        _pname = _read_cstring(data, _pb, 32)
        _pnsub    = _ru16(data, _pb + 0x9A)
        _psub_ptr = _ru32(data, _pb + 0x9c)
        if not _pname:
            continue  # skip padding/sentinel nodes with empty names
        # Count as mesh node only when n_sub is plausible AND sub_ptr is a valid offset
        _sub_valid = (1 <= _pnsub <= 512 and
                      _psub_ptr >= 0x40 and
                      _psub_ptr + _pnsub * 0x40 <= len(data))
        if not _sub_valid:
            _pre_bone_names.append(_pname)
        else:
            _pre_n_sm.append(_pnsub)
    _has_char_bone_pre = any(any(kw in b.lower() for kw in _char_kw) for b in _pre_bone_names)
    _max_sm_pre = max(_pre_n_sm) if _pre_n_sm else 0
    # Stage node name keywords (BG=background, DRAW=draw call, COL=collision, EFF=effect)
    _stage_node_kw = ('bg','draw','col_','eff_','stg','zdraw_stg','light','amb','map','deco')
    # Re-scan all node names quickly to check for stage-like names
    _all_node_names = []
    for _i2 in range(n_nodes):
        _b2 = node_hdr_off + NODE_HDR_SIZE + _i2 * BONE_NODE_STRIDE
        if _b2 + 32 > len(data): break
        _n2 = data[_b2:_b2+32].split(b"\x00")[0].decode("latin1","replace")
        if _n2.strip():
            _all_node_names.append(_n2)
    _has_stage_name = any(any(nm.lower().startswith(kw) for kw in _stage_node_kw)
                          for nm in _all_node_names)
    if force_stage:
        is_stage = True
    elif _has_char_bone_pre:
        is_stage = False
    elif len(_pre_bone_names) == 0 and _max_sm_pre <= 10 and not _has_stage_name:
        is_stage = False
    elif _has_stage_name and len(_pre_bone_names) == 0:
        is_stage = True
    else:
        is_stage = True

    bones: List[BoneNode] = []
    mesh_nodes: List[MeshNode] = []
    # +0x94 is a NODE-array index; map it to bone-array index as we go.
    node_to_bone: dict = {}
    _mesh_node_by_node: dict = {}   # node-array index → mesh_nodes list index

    for i in range(n_nodes):
        base = first_node_off + i * BONE_NODE_STRIDE
        if base + BONE_NODE_STRIDE > len(data):
            break  # don't read past EOF

        # Submesh descriptor blocks start with a u32 material-index whose
        # most-significant byte is always 0x00 (indices < 256).  All valid
        # bone nodes begin with a printable ASCII name character (>= 0x20).
        # This lets us skip submesh data that follows the last real bone.
        if data[base] == 0:
            continue

        name = _read_cstring(data, base, 32)

        # 4×4 transform matrix at +0x30
        mat_off = base + 0x30
        mat = [_rf32(data, mat_off + j * 4) for j in range(16)]

        # AABB at +0x70 (min) and +0x80 (max)
        aabb_min = (_rf32(data, base + 0x70), _rf32(data, base + 0x74), _rf32(data, base + 0x78))
        aabb_max = (_rf32(data, base + 0x80), _rf32(data, base + 0x84), _rf32(data, base + 0x88))

        # Check if this is a mesh node (has valid submesh table pointer)
        n_submeshes = _ru16(data, base + 0x9A)
        submesh_table_ptr = _ru32(data, base + 0x9c)

        is_mesh_node = (
            1 <= n_submeshes <= 64
            and submesh_table_ptr >= 0x40
            and submesh_table_ptr + n_submeshes * SUBMESH_DESC_SIZE <= len(data)
        )

        # +0x94 stores a 1-based NODE-array index (0 = root).
        # Map it to a BONE-array index via node_to_bone.
        v94 = _ru32(data, base + 0x94)
        parent_node = v94 - 1  # node position, -1 = root
        parent_idx = node_to_bone.get(parent_node, -1) if v94 > 0 else -1

        if is_mesh_node:
            # Compute parent index into mesh_nodes list
            _mn_parent = -1
            if v94 > 0:
                _parent_node_idx = v94 - 1  # 1-based → 0-based
                _mn_parent = _mesh_node_by_node.get(_parent_node_idx, -1)
            mn = MeshNode(name=name, local_matrix=mat,
                          aabb_min=aabb_min, aabb_max=aabb_max,
                          parent_idx=_mn_parent,
                          node_idx=i,
                          parent_node_idx=parent_node)
            _mesh_node_by_node[i] = len(mesh_nodes)  # record before append
            # CzanModel's draw path binds both position and normal arrays with a
            # fixed 0x0C-byte stride.  The previous 16-byte heuristic inspected
            # unrelated data after single-submesh arrays and occasionally promoted
            # a weight-table entry into a fictional fourth vertex component.  That
            # produced the long triangular spikes seen on Winx accessory meshes.
            # Use the executable-defined disk stride for every submesh independently.
            for si in range(n_submeshes):
                sd_off = submesh_table_ptr + si * SUBMESH_DESC_SIZE
                sm = _parse_submesh(data, sd_off, geom_stride, is_stage=is_stage)
                mn.submeshes.append(sm)
            mesh_nodes.append(mn)
        else:
            node_to_bone[i] = len(bones)  # record node→bone mapping
            bones.append(BoneNode(name=name, local_matrix=mat,
                                  aabb_min=aabb_min, aabb_max=aabb_max,
                                  parent_idx=parent_idx,
                                  node_idx=i,
                                  parent_node_idx=parent_node))

    # is_stage was pre-determined above before submesh parsing
    return ZmbFile(scale=scale, texture_names=texture_names,
                   material_count=material_count, bones=bones,
                   mesh_nodes=mesh_nodes, texture_table=texture_table,
                   material_table=material_table, raw=data, is_stage=is_stage,
                   node_version=node_version, geom_stride=geom_stride)


def _parse_submesh(data: bytes, sd_off: int, vtx_stride: int = 12, is_stage: bool = False) -> Submesh:
    material_index  = _ru32(data, sd_off + 0x00)
    batch_count     = _ru32(data, sd_off + 0x08)
    vertex_count    = _ru32(data, sd_off + 0x0C)
    normal_count    = _ru32(data, sd_off + 0x14)
    uv_count        = _ru32(data, sd_off + 0x18)
    batch_table_off = _ru32(data, sd_off + 0x20)
    vertex_off      = _ru32(data, sd_off + 0x24)
    normal_off      = _ru32(data, sd_off + 0x2C)
    uv_off          = _ru32(data, sd_off + 0x30)
    bone_off           = _ru32(data, sd_off + 0x34)
    weight_table_off   = _ru32(data, sd_off + 0x28)  # character skin-weight table
    # +0x1C/+0x34 declare the RGBA8 color pool for every model type.  The
    # p3 stream indexes it; TEV multiplies the texture by this color.
    color_count        = _ru32(data, sd_off + 0x1C)
    color_array_off    = bone_off

    # Batch entry stride: 20 bytes normally, 32 bytes when bit 16 of descriptor+0x04 is set.
    unk04 = _ru32(data, sd_off + 0x04)
    batch_stride = 32 if (unk04 >> 16) & 1 else BATCH_ENTRY_SIZE

    sm = Submesh(
        material_index  = material_index,
        batch_count     = batch_count,
        vertex_count    = vertex_count,
        uv_count        = uv_count,
        normal_count    = normal_count,
        batch_table_off = batch_table_off,
        vertex_array_off= vertex_off,
        normal_array_off= normal_off,
        uv_array_off    = uv_off,
        bone_weight_off = bone_off,
        weight_table_off= (0 if is_stage else weight_table_off),
        color_count     = color_count,
        color_array_off = color_array_off,
        vtx_stride      = vtx_stride,
    )

    # ── Batch streams ────────────────────────────────────────────────────────
    # Every CzanModel build (HP2, HP3, HP4, HP5 and Winx) submits the four
    # batch streams in one fixed order, for characters and stages alike:
    #   p1 = position index   (descriptor +0x0C count, +0x24 pool)
    #   p2 = normal index     (descriptor +0x14 count, +0x2C pool)
    #   p3 = RGBA8 color index(descriptor +0x1C count, +0x34 pool)
    #   p4 = UV index         (descriptor +0x18 count, +0x30 pool)
    # 32-byte batch records (descriptor +0x04 high u16 != 0) append three more
    # pointers after these four; the first four keep the same meaning.
    # GX consumes the low 16 bits of each stored u32 index, so high control
    # bits can never become Blender vertex indices.
    def _stream(pointer, pool_count, strip_count, stream_name, required=False):
        # A zero count/pointer is an explicit absent stream (e.g. HP2 OBJSET
        # blocks or static markers without normals).
        if pool_count <= 0 or pointer <= 0:
            if required and strip_count:
                raise ValueError(
                    f"Submesh at 0x{sd_off:X} has no {stream_name} stream")
            return []
        end = pointer + strip_count * 4
        if pointer >= len(data) or end > len(data):
            raise ValueError(
                f"{stream_name} index stream at 0x{pointer:X} lies outside file")
        return [(_ru32(data, pointer + j * 4) & 0xFFFF)
                for j in range(strip_count)]

    color_count_any = _ru32(data, sd_off + 0x1C)
    for bi in range(batch_count):
        boff  = batch_table_off + bi * batch_stride
        ci    = _ru32(data, boff)
        bone_flags   = (ci >> 16) & 0xFFFF
        strip_count  = ci & 0xFFFF
        p_vtx  = _ru32(data, boff + 4)
        p_nrm  = _ru32(data, boff + 8)
        p_col  = _ru32(data, boff + 12)
        p_uv   = _ru32(data, boff + 16)

        vtx_idx   = _stream(p_vtx, vertex_count, strip_count, "position", required=True)
        nrm_idx   = _stream(p_nrm, normal_count, strip_count, "normal")
        color_idx = _stream(p_col, color_count_any, strip_count, "color")
        uv_idx    = _stream(p_uv, uv_count, strip_count, "UV")
        bone_idx  = []
        # 32-byte records: p5 (+0x14) is a second UV index stream into the
        # same pool.  The submit code switches to it for child passes, which
        # is how HP2/HP3/HP4 eye and mouth overlays get their own mapping.
        uv2_idx = []
        if batch_stride == 32:
            uv2_idx = _stream(_ru32(data, boff + 20), uv_count, strip_count, "UV2")
        sm.batches.append(BatchEntry(
            bone_flags   = bone_flags,
            strip_count  = strip_count,
            vtx_indices  = vtx_idx,
            uv_indices   = uv_idx,
            nrm_indices  = nrm_idx,
            bone_indices  = bone_idx,
            color_indices = color_idx,
            uv2_indices   = uv2_idx,
        ))

    # ── Vertex positions ─────────────────────────────────────────────────────
    for vi in range(vertex_count):
        off = vertex_off + vi * vtx_stride
        if vertex_off <= 0 or off + 12 > len(data):
            raise ValueError(
                f"Submesh at 0x{sd_off:X} declares a position pool outside the file")
        sm.vertices.append((
            _rf32(data, off),
            _rf32(data, off + 4),
            _rf32(data, off + 8),
        ))

    # ── Normals ──────────────────────────────────────────────────────────────
    for ni in range(normal_count):
        off = normal_off + ni * vtx_stride
        if normal_off <= 0 or off + 12 > len(data):
            break
        sm.normals.append((
            _rf32(data, off),
            _rf32(data, off + 4),
            _rf32(data, off + 8),
        ))

    # ── UVs ──────────────────────────────────────────────────────────────────
    # The UV pool is always descriptor +0x30 (float32 pairs).
    _uv_source_off = uv_off
    actual_uv_count = (min(uv_count, max(0, (len(data) - _uv_source_off) // 8))
                       if _uv_source_off > 0 else 0)
    import math as _math
    for ui in range(actual_uv_count):
        off = _uv_source_off + ui * 8
        u, v = _rf32(data, off), _rf32(data, off + 4)
        # Zero is valid UV metadata and must not be replaced by an average.
        sm.uvs.append((0.0, 0.0) if (_math.isnan(u) or _math.isnan(v)) else (u, v))

    # ── RGBA8 color pool (stages and characters) ─────────────────────────────
    if color_count > 0 and color_array_off > 0:
        for ci in range(color_count):
            off = color_array_off + ci * 4
            if off + 4 > len(data):
                break
            r, g, b, a = data[off:off + 4]
            sm.colors.append((r / 255.0, g / 255.0, b / 255.0, a / 255.0))

    return sm


# ─────────────────────────────────────────────────────────────────────────────
# Triangle-strip → triangle list conversion
# ─────────────────────────────────────────────────────────────────────────────

def tstrip_to_triangles_with_pos(strip: list):
    """
    Like tstrip_to_triangles but returns each triangle corner as
    (vertex_index, strip_position) so callers can look up UV/normal
    indices by their original position in the strip rather than by
    searching the strip list with .index() (which breaks for repeated
    vertex indices).

    Consecutive duplicate indices trigger a strip restart (reset
    parity, skip the degenerate triangle).
    """
    result = []
    parity = 0
    pp_v, pp_s = -1, -1
    p_v,  p_s  = -1, -1

    for s, v in enumerate(strip):
        if p_v != -1 and v == p_v:
            # strip restart
            pp_v, pp_s = -1, -1
            p_v,  p_s  = v, s
            parity = 0
            continue

        if pp_v != -1 and p_v != -1:
            v0, v1, v2 = pp_v, p_v, v
            s0, s1, s2 = pp_s, p_s, s
            if v0 != v1 and v1 != v2 and v0 != v2:
                # GX strip winding: parity-0 faces are CCW as (p, pp, cur)
                if parity == 0:
                    result.append(((v1, s1), (v0, s0), (v2, s2)))
                else:
                    result.append(((v0, s0), (v1, s1), (v2, s2)))
            parity ^= 1

        pp_v, pp_s = p_v, p_s
        p_v,  p_s  = v, s

    return result


def tstrip_to_triangles(strip: list) -> List[Tuple[int, int, int]]:
    """
    Convert a triangle-strip index list to individual (v0, v1, v2) triangles.

    Consecutive duplicate indices signal a strip restart (winding resets).
    """
    return [(v0, v1, v2)
            for (v0, _), (v1, _), (v2, _) in tstrip_to_triangles_with_pos(strip)]


def build_uv2_loops(submesh: Submesh):
    """UV set 1 per corner, in the same order as build_indexed_mesh, or []."""
    if not any(batch.uv2_indices for batch in submesh.batches):
        return []
    uvs = submesh.uvs
    count = len(uvs)
    out = []
    for batch in submesh.batches:
        idx = batch.uv2_indices or batch.uv_indices
        for corner in tstrip_to_triangles_with_pos(batch.vtx_indices):
            for _vi, sp in corner:
                ui = idx[sp] if sp < len(idx) else 0
                out.append(uvs[min(ui, count - 1)] if count else (0.0, 0.0))
    return out


def build_indexed_mesh(submesh: Submesh):
    """
    Return (verts, loops, faces, uv_loops, nrm_loops, color_loops, face_flags)
    ready for Blender.

    verts:     list of (x, y, z)
    loops:     flat list of vertex indices (one per corner)
    faces:     list of (loop_start, loop_count) for BMesh/from_pydata
    uv_loops:  list of (u, v) matching each entry in loops
    nrm_loops: list of (nx, ny, nz) matching each entry in loops
    """
    verts = submesh.vertices

    loop_verts: List[int] = []
    loop_uvs:   List[Tuple[float, float]] = []
    loop_nrms:  List[Tuple[float, float, float]] = []
    loop_colors: List[Tuple[float, float, float, float]] = []
    face_flags: List[int] = []
    face_starts: List[int] = []
    face_counts: List[int] = []

    uv_count  = len(submesh.uvs)
    nrm_count = len(submesh.normals)
    color_count = len(submesh.colors)
    _fallback_nrm = (0.0, 1.0, 0.0)
    _fallback_color = (1.0, 1.0, 1.0, 1.0)

    for batch in submesh.batches:
        # Convert triangle strip to (vertex_index, strip_position) pairs
        # so we can look up UV / normal indices by strip position directly —
        # no fragile list.index() calls that break on repeated vertex indices.
        strip_with_pos = tstrip_to_triangles_with_pos(batch.vtx_indices)

        for (i0, sp0), (i1, sp1), (i2, sp2) in strip_with_pos:
            # UV lookup (clamp to available UV data)
            uid0 = batch.uv_indices[sp0]  if sp0 < len(batch.uv_indices)  else 0
            uid1 = batch.uv_indices[sp1]  if sp1 < len(batch.uv_indices)  else 0
            uid2 = batch.uv_indices[sp2]  if sp2 < len(batch.uv_indices)  else 0
            # Clamp OOB UV indices to the last available UV entry.
            # This avoids the harsh (0.5,0.5) fallback line artifact.
            uv0  = submesh.uvs[min(uid0, uv_count-1)] if uv_count > 0 else (0.0, 0.0)
            uv1  = submesh.uvs[min(uid1, uv_count-1)] if uv_count > 0 else (0.0, 0.0)
            uv2  = submesh.uvs[min(uid2, uv_count-1)] if uv_count > 0 else (0.0, 0.0)

            # Normal lookup
            ni0 = batch.nrm_indices[sp0] if sp0 < len(batch.nrm_indices) else 0
            ni1 = batch.nrm_indices[sp1] if sp1 < len(batch.nrm_indices) else 0
            ni2 = batch.nrm_indices[sp2] if sp2 < len(batch.nrm_indices) else 0
            n0  = submesh.normals[ni0] if ni0 < nrm_count else _fallback_nrm
            n1  = submesh.normals[ni1] if ni1 < nrm_count else _fallback_nrm
            n2  = submesh.normals[ni2] if ni2 < nrm_count else _fallback_nrm

            ci0 = batch.color_indices[sp0] if sp0 < len(batch.color_indices) else 0
            ci1 = batch.color_indices[sp1] if sp1 < len(batch.color_indices) else 0
            ci2 = batch.color_indices[sp2] if sp2 < len(batch.color_indices) else 0
            c0 = submesh.colors[ci0] if ci0 < color_count else _fallback_color
            c1 = submesh.colors[ci1] if ci1 < color_count else _fallback_color
            c2 = submesh.colors[ci2] if ci2 < color_count else _fallback_color

            face_starts.append(len(loop_verts))
            face_flags.append(int(batch.bone_flags))
            face_counts.append(3)

            loop_verts += [i0, i1, i2]
            loop_uvs   += [uv0, uv1, uv2]
            loop_nrms  += [n0, n1, n2]
            loop_colors += [c0, c1, c2]

    return (verts, loop_verts, list(zip(face_starts, face_counts)),
            loop_uvs, loop_nrms, loop_colors, face_flags)


# ─────────────────────────────────────────────────────────────────────────────
# Writer helpers  (used by zmb_writer)
# ─────────────────────────────────────────────────────────────────────────────

def triangles_to_tstrips(faces: List[Tuple[int, int, int]]) -> List[List[int]]:
    """
    Naive triangle → individual strip conversion.
    Each triangle becomes its own 3-vertex strip.  A real implementation would
    stitch adjacent triangles, but this is safe and correct for round-tripping.
    A degenerate pair (duplicate index) is inserted between strips.
    """
    strips = []
    for f in faces:
        strips.append(list(f))
    return strips


# ─────────────────────────────────────────────────────────────────────────────
# Weight-table reader
# ─────────────────────────────────────────────────────────────────────────────

def parse_weight_table(data: bytes, weight_table_off: int, vertex_count: int):
    """
    Parse the per-vertex skin-weight table (submesh descriptor +0x28).

    Layout
    ------
    The table is an array of (vertex_count) 8-byte entries:
        +0  u32  influence_count  (always 1–3 in practice)
        +4  u32  influences_ptr   → array of influence_count × 64-byte records

    Each 64-byte record:
        +0   char[32]  bone_name  (null-padded ASCII)
        +32  char[24]  padding
        +56  u32       bone_index (unused here – we use the name)
        +60  f32       weight

    Returns
    -------
    List of length vertex_count, each element a list of (bone_name, weight) tuples.
    If the table offset is 0 or invalid, returns an empty list.
    """
    if not weight_table_off or weight_table_off >= len(data):
        return []

    result = []
    for vi in range(vertex_count):
        entry_off = weight_table_off + vi * 8
        if entry_off + 8 > len(data):
            result.append([])
            continue

        cnt = _ru32(data, entry_off)
        ptr = _ru32(data, entry_off + 4)

        if cnt == 0 or cnt > 16 or ptr < 0x40 or ptr + cnt * 64 > len(data):
            result.append([])
            continue

        influences = []
        for i in range(cnt):
            base  = ptr + i * 64
            name  = _read_cstring(data, base, 32)
            w     = _rf32(data, base + 60)
            if name and w > 0.0:
                influences.append((name, w))
        result.append(influences)

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Material table reader: mat_idx → primary texture index
# ─────────────────────────────────────────────────────────────────────────────

def read_mat_tex_slots(data: bytes, mat_table_off: int,
                       mat_count: int, node_hdr_off: int) -> list:
    """
    Read the texture-index slot table from the ZMB material section.

    The first material entry at +0x18 contains an absolute pointer to the
    start of the slot table.  slot_table[i] = texture_name_index for mat i.

    Returns a list of length mat_count, or empty list if the pointer is invalid.
    """
    if mat_count <= 0 or mat_table_off <= 0:
        return []
    mat_data_ptr = _ru32(data, mat_table_off + 8)
    if mat_data_ptr + 0x18 + 4 > len(data):
        return []
    slot_table_ptr = _ru32(data, mat_data_ptr + 0x18)
    if not (mat_table_off <= slot_table_ptr < node_hdr_off):
        return []
    if slot_table_ptr + mat_count * 4 > len(data):
        return []
    return [_ru32(data, slot_table_ptr + i * 4) for i in range(mat_count)]


def _find_mat_entry_size(data: bytes, mat_data_off: int,
                         node_hdr_off: int, mat_count: int) -> int:
    # The material-table version, not pattern scanning, selects the CzanModel
    # record layout: v1 = 0x38, v3 = 0x50.  Recover the table header from the
    # known material-data pointer when possible, then retain the signature scan
    # only as a fallback for unknown third-party files.
    for candidate in range(max(0, mat_data_off - 0x40), mat_data_off):
        if candidate + 12 <= len(data) and _ru32(data, candidate + 8) == mat_data_off:
            version = _rf32(data, candidate + 4)
            if abs(version - 1.0) < 0.01:
                return 0x38
            if abs(version - 3.0) < 0.01:
                return 0x50
    starts = []
    end = max(mat_data_off, node_hdr_off - 12)
    for off in range(mat_data_off, end):
        if data[off:off+8] == b"\x95\x95\x95\xff\x95\x95\x95\xff":
            starts.append(off)
    if len(starts) >= 2:
        return starts[1] - starts[0]
    return 0x38 if mat_count else 0


def read_material_texture_indices(data: bytes, mat_table_off: int,
                                  mat_count: int, node_hdr_off: int,
                                  n_textures: int) -> list:
    """
    Resolve each material's primary texture index from its own texture-stage
    pointer at material_entry +0x18.

    DDR Wii character files store one pointer per material, usually to a table
    of one or more texture stage indices. Reading only material 0's table as a
    global slot table misassigns HP4/WC body textures.
    """
    if mat_count <= 0 or mat_table_off <= 0:
        return []
    mat_data_off = _ru32(data, mat_table_off + 8)
    entry_size = _find_mat_entry_size(data, mat_data_off, node_hdr_off, mat_count)
    if entry_size <= 0 or mat_data_off + entry_size > len(data):
        return []

    result = []
    for mi in range(mat_count):
        entry_off = mat_data_off + mi * entry_size
        tex_idx = None
        if entry_off + 0x1c <= len(data):
            stage_ptr = _ru32(data, entry_off + 0x18)
            if mat_table_off <= stage_ptr < node_hdr_off and stage_ptr + 4 <= len(data):
                candidate = _ru32(data, stage_ptr)
                if 0 <= candidate < n_textures:
                    tex_idx = candidate
        result.append(tex_idx if tex_idx is not None else (mi if mi < n_textures else 0))
    return result


def parse_material_tex_indices(data: bytes, mat_table_off: int,
                                mat_count: int, node_hdr_off: int,
                                n_textures: int) -> list:
    """
    For each material slot (0..mat_count-1), find the PRIMARY texture index
    by scanning the material entry for a pointer into the tex-stage table region.

    The tex-stage tables live in the UPPER part of the material region (near the
    end, just before the node-header).  Each table entry is a u32 texture index.
    We scan each material entry byte-by-byte for a pointer in that region whose
    first u32 is a valid texture index (0 .. n_textures-1).

    Returns a list of length mat_count where result[i] is the primary tex index
    for material i, or i as a fallback.
    """
    if mat_count <= 0 or mat_table_off <= 0:
        return list(range(mat_count))

    entry_size = (node_hdr_off - mat_table_off - 4) // mat_count
    if entry_size <= 0:
        return list(range(mat_count))

    # Stage tables live between roughly the last third of the material region
    # and just after the node header.
    stage_min = mat_table_off + (node_hdr_off - mat_table_off) * 2 // 3
    stage_max = node_hdr_off + 0x20

    result = []
    for mi in range(mat_count):
        entry_off = mat_table_off + 4 + mi * entry_size
        # Two-pass scan: prefer non-sequential pointers (real TEV stage bindings)
        # over sequential ones (global tex-object table offsets that give wrong results).
        # Sequential: v1 == v0+1 (e.g. table[offset] = [1,2,3,...])
        # Non-sequential: v1 != v0+1 (e.g. [2,4,...] = eye animation cycle = real binding)
        _best_nonseq = None
        _best_seq    = None
        for byte_off in range(0, entry_size - 3):
            if entry_off + byte_off + 4 > len(data):
                break
            ptr = _ru32(data, entry_off + byte_off)
            if stage_min <= ptr <= stage_max and ptr + 8 <= len(data):
                v0 = _ru32(data, ptr)
                v1 = _ru32(data, ptr + 4)
                if v0 <= 2 and 0 <= v1 < n_textures:
                    if v1 != v0 + 1:       # non-sequential → real TEV binding
                        if _best_nonseq is None:
                            _best_nonseq = v0
                    else:                   # sequential → global table, use as fallback
                        if _best_seq is None:
                            _best_seq = v0
        primary = _best_nonseq if _best_nonseq is not None else _best_seq
        # If no valid stage ptr found, fall back to tex[0] (face/base texture)
        result.append(primary if primary is not None else 0)

    return result
