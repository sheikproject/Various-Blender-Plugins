"""
zmb_stage_params.py — stage camera clips (CAM) and parameter archives (ZAR)
==========================================================================

Executable-verified (HP4 stage loader; same layout in HP2/HP3/HP5/Winx data).

CAM clip  (STGnnn_CAM.bin members; also GAME_DEF_CAM / GAME_APL_CAM files)
    +0x00 f32 duration (seconds)
    +0x04 6 × { u32 key count, u32 offset }      tracks, in this order:
          0 position   key = f32 time, x, y, z            (16 bytes)
          1 rotation   key = f32 time, qx, qy, qz, qw     (20 bytes)
          2 fov        key = f32 time, degrees            (8 bytes)
          3 target     key = f32 time, x, y, z            (16 bytes)
          4 near clip  key = f32 time, value              (8 bytes)
          5 far clip   key = f32 time, value              (8 bytes)
    +0x34 12 bytes kept verbatim; header is 0x40 bytes, tracks follow in
          order and the clip is padded to 16 bytes.
    Rotation: the quaternion turns the camera's local +Y away from the view
    direction (the camera looks down local -Y) with local -Z as "up".

ZAR parameter archive  ("ZAR\\0" "WII\\0" f32 1.0, u32 flags,
                        u32 type-section offset, u32 data-section offset)
    type section : +0x0C table offset; types are 8 bytes
                   { u24 size (u16 lo, u8 hi), u8 pointer count,
                     u32 pointer-list offset } ; a pointer list is
                   pointer-count × { u16 field offset, u16 0 }.
    data section : +0x04 block count, +0x08 table offset; blocks are 8 bytes
                   { u16 type (0xFFFF = raw bytes), u16 element count,
                     u32 data offset } ; pointer fields hold block indices.
                   Block 0 is the root object.

Stage _Prm.bin
    member 0  root type {u8 mode; u8 pad[3]; char *name}  monitor movie:
              0 = the default stage movie, 1 = movie/bgv/<name>.thp,
              2 = movie/stage/<genre>_<name>_NN.thp; HP5 adds 3 =
              movie/stage/<name>.thp and an unnamed mode 4
    member 1  root array of {u8 effect, u8 b1, u8 b2}: record i belongs to
              the i-th EFF_03_* locator of the COL model; "effect" is the
              stage effect played there (b1 is overwritten at load).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

# ─────────────────────────────────────────────────────────────────────────────
# CAM
# ─────────────────────────────────────────────────────────────────────────────

CAM_TRACKS = ("position", "rotation", "fov", "target", "near", "far")
CAM_KEY_FLOATS = (4, 5, 2, 4, 2, 2)
CAM_HEADER = 0x40


@dataclass
class CamClip:
    duration: float
    tracks: List[List[Tuple[float, ...]]]
    tail: bytes = b"\x00" * 12
    padding: bytes = b""    # bytes after the last key in the original clip


def is_cam(data: bytes) -> bool:
    if len(data) < CAM_HEADER:
        return False
    dur = struct.unpack_from(">f", data, 0)[0]
    if not (0.0 < dur < 100000.0):
        return False
    expect = CAM_HEADER
    for k in range(6):
        count, off = struct.unpack_from(">II", data, 4 + k * 8)
        if count > 100000 or off != expect or (k == 0 and count == 0):
            return False
        expect = off + count * CAM_KEY_FLOATS[k] * 4
    return expect <= len(data) < expect + 0x20


def parse_cam(data: bytes) -> CamClip:
    if not is_cam(data):
        raise ValueError("not a CAM clip")
    dur = struct.unpack_from(">f", data, 0)[0]
    tracks = []
    for k in range(6):
        count, off = struct.unpack_from(">II", data, 4 + k * 8)
        n = CAM_KEY_FLOATS[k]
        tracks.append([struct.unpack_from(f">{n}f", data, off + i * n * 4) for i in range(count)])
    end = CAM_HEADER + sum(len(t) * n * 4 for t, n in zip(tracks, CAM_KEY_FLOATS))
    return CamClip(dur, tracks, bytes(data[0x34:0x40]), bytes(data[end:]))


def build_cam(clip: CamClip) -> bytes:
    out = bytearray(CAM_HEADER)
    struct.pack_into(">f", out, 0, clip.duration)
    for k, keys in enumerate(clip.tracks):
        if not keys and k == 0:
            raise ValueError("CAM position track needs at least one key")
        n = CAM_KEY_FLOATS[k]
        struct.pack_into(">II", out, 4 + k * 8, len(keys), len(out))
        for key in keys:
            out += struct.pack(f">{n}f", *[float(v) for v in key[:n]])
    out[0x34:0x40] = (clip.tail + b"\x00" * 12)[:12]
    pad = (16 - len(out) % 16) % 16
    if len(clip.padding) >= pad and (len(clip.padding) - pad) % 16 == 0:
        out += clip.padding          # original padding (sometimes not zero)
    else:
        out += b"\x00" * pad
    return bytes(out)


# ─────────────────────────────────────────────────────────────────────────────
# ZAR
# ─────────────────────────────────────────────────────────────────────────────

ZAR_MAGIC = b"ZAR\x00WII\x00"
RAW = 0xFFFF


@dataclass
class ZarType:
    size: int
    pointers: List[int]


@dataclass
class ZarBlock:
    type_index: int
    count: int
    data: bytes


@dataclass
class ZarFile:
    head: bytes                      # 0x00..type section (kept verbatim)
    type_section: bytes              # kept verbatim
    types: List[ZarType]
    data_head: bytes                 # data-section header (0x20 bytes)
    blocks: List[ZarBlock] = field(default_factory=list)
    trailing: bytes = b""            # bytes after the last block (kept)

    def element_size(self, block: ZarBlock) -> int:
        return 1 if block.type_index == RAW else self.types[block.type_index].size


def is_zar(data: bytes) -> bool:
    return data[:8] == ZAR_MAGIC and len(data) >= 0x20


def parse_zar(data: bytes) -> ZarFile:
    if not is_zar(data):
        raise ValueError("not a ZAR archive")
    t_off, d_off = struct.unpack_from(">II", data, 0x10)
    table = struct.unpack_from(">I", data, t_off + 0x0C)[0]
    types = []
    # Types run from the table to the first pointer list (or the data section).
    first_list = d_off
    i = 0
    while t_off + table + i * 8 + 8 <= first_list:
        lo, hi, nptr, plist = struct.unpack_from(">HBBI", data, t_off + table + i * 8)
        size = (hi << 16) | lo
        ptrs = [struct.unpack_from(">H", data, t_off + plist + j * 4)[0] for j in range(nptr)]
        if nptr:
            first_list = min(first_list, t_off + plist)
        types.append(ZarType(size, ptrs))
        i += 1
    count, btable = struct.unpack_from(">II", data, d_off + 4)
    blocks = []
    end = d_off + btable + count * 8
    for b in range(count):
        tidx, n, off = struct.unpack_from(">HHI", data, d_off + btable + b * 8)
        esize = 1 if tidx == RAW else types[tidx].size
        start = d_off + off
        blocks.append(ZarBlock(tidx, n, bytes(data[start:start + n * esize]) if n else b""))
        if n:
            end = max(end, start + n * esize)
    return ZarFile(bytes(data[:t_off]), bytes(data[t_off:d_off]), types,
                   bytes(data[d_off:d_off + 0x20]), blocks, bytes(data[end:]))


def build_zar(zar: ZarFile) -> bytes:
    d_off = len(zar.head) + len(zar.type_section)
    out = bytearray(zar.head + zar.type_section)
    struct.pack_into(">I", out, 0x14, d_off)
    data = bytearray(zar.data_head[:0x20].ljust(0x20, b"\x00"))
    struct.pack_into(">II", data, 4, len(zar.blocks), 0x20)
    data += bytes(len(zar.blocks) * 8)
    entries = []
    for block in zar.blocks:
        if block.count == 0:
            entries.append((block.type_index, 0, 0))
            continue
        if len(data) % 0x20:
            data += bytes(0x20 - len(data) % 0x20)
        entries.append((block.type_index, block.count, len(data)))
        data += block.data
    for b, (tidx, n, off) in enumerate(entries):
        struct.pack_into(">HHI", data, 0x20 + b * 8, tidx, n, off)
    return bytes(out + data + zar.trailing)


# ── Stage _Prm helpers ───────────────────────────────────────────────────────

MOVIE_MODES = (("0", "Stage Default", "The stage's default monitor movie (by genre)"),
               ("1", "BGV Movie", "movie/bgv/<name>.thp"),
               ("2", "Genre Movie", "movie/stage/<genre>_<name>_NN.thp"),
               ("3", "Stage Movie (HP5)", "movie/stage/<name>.thp"),
               ("4", "Mode 4 (HP5)", "Used by a few HP5 stages, without a name"))


def _root(zar: ZarFile) -> Optional[ZarBlock]:
    return zar.blocks[0] if zar.blocks else None


def is_movie_param(zar: ZarFile) -> bool:
    root = _root(zar)
    return (root is not None and root.type_index != RAW and root.count >= 1
            and zar.types[root.type_index].size == 8
            and zar.types[root.type_index].pointers == [4])


def is_effect_param(zar: ZarFile) -> bool:
    root = _root(zar)
    return (root is not None and root.type_index != RAW
            and zar.types[root.type_index].size == 3
            and not zar.types[root.type_index].pointers)


def get_movie(zar: ZarFile) -> Tuple[int, str]:
    root = _root(zar)
    mode = root.data[0]
    idx = struct.unpack_from(">I", root.data, 4)[0]
    name = ""
    if 0 < idx < len(zar.blocks):
        name = zar.blocks[idx].data.split(b"\x00", 1)[0].decode("latin1")
    return mode, name


def set_movie(zar: ZarFile, mode: int, name: str) -> None:
    root = _root(zar)
    raw = bytearray(root.data)
    raw[0] = mode & 0xFF
    idx = struct.unpack_from(">I", raw, 4)[0]
    text = name.encode("latin1", "replace")[:250] + b"\x00"
    if 0 < idx < len(zar.blocks) and zar.blocks[idx].type_index == RAW:
        zar.blocks[idx] = ZarBlock(RAW, len(text), text)
    else:
        zar.blocks.append(ZarBlock(RAW, len(text), text))
        struct.pack_into(">I", raw, 4, len(zar.blocks) - 1)
    root.data = bytes(raw)


def get_effects(zar: ZarFile) -> List[Tuple[int, int, int]]:
    root = _root(zar)
    return [tuple(root.data[i * 3:i * 3 + 3]) for i in range(root.count)]


def set_effects(zar: ZarFile, records: List[Tuple[int, int, int]]) -> None:
    root = _root(zar)
    root.count = len(records)
    root.data = b"".join(bytes(int(v) & 0xFF for v in r[:3]) for r in records)
