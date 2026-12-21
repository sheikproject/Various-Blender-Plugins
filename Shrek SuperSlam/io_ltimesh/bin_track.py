"""Reader/writer for level track.bin files (generic serialized BIN).

From the decompiled loader (BinRead_IsSongFile 0x410DF0, relocation
0x410D10, name lookup BinRead_ResolveExternal 0x410EE0 / 0x410C10) and all 55
retail stages:

  header 0x40   +0x10 blob size, +0x18 relocation-group count, +0x1C pointer count,
                +0x24 object-descriptor count, +0x2C type-descriptor count
  blob          at 0x40; every pointer is a blob offset
  groups        0x10 each: kind (0 = add load address), count, (list ptr), extra
  objects       0x80 each: path[0x3C], name[0x3C], type, blob offset
                type 1 = the level root, type 2 = Game::LevelMesh (offset -> record+0x24)
  types         0x40 each: name[0x3C], blob offset  (cameras, splines, boxes, lights, havok)
  pointer list  u32 blob offsets of every pointer field (group 0)

Blob layout of every retail stage:
  +0x00 [records ptr = 0x10, record count, 0, 0]  <- what Level_LoadRenderInstances walks
  +0x10 placed-object records, 0x40 each:
        +00 position xyz, +0C (unused word), +10 quaternion xyzw, +20 name ptr,
        +24 (descriptor target), +28 flags, +2C parent, +30 havok link, +34 anim
        instance, +38 aux, +3C 0xCDCDCDCD
        flags: 1 parent, 2 animated (songs.bin), 0x40 physics (havok table),
               0x40000000 marker
  names of the records, then the tail (root, splines, boxes, lights, havok,
  cameras and their strings).  Havok rows (0x18): body name ptr, mesh name ptr
  (shares the record's string), record index, enabled, 2 words.

Editing keeps every record index stable: records are never reordered or
removed (other tables reference them by index); new records are appended.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

REC = 0x40
FLAG_PARENT, FLAG_ANIMATED, FLAG_PHYSICS, FLAG_MARKER = 0x1, 0x2, 0x40, 0x40000000


def _u32(d, o):
    return struct.unpack_from("<I", d, o)[0]


def _i32(d, o):
    return struct.unpack_from("<i", d, o)[0]


def _cstr(d, o, limit=0x200):
    end = d.find(b"\0", o, o + limit)
    return d[o:end if end >= 0 else o + limit].decode("latin-1")


def _fixed(d, o, n):
    return d[o:o + n].split(b"\0", 1)[0].decode("latin-1")


@dataclass
class Record:
    name: str
    position: Tuple[float, float, float]
    quaternion: Tuple[float, float, float, float]       # x, y, z, w
    flags: int = 0
    parent: int = -1
    link: int = -1
    instance: int = -1
    aux: int = -1
    word0c: int = 0
    new: bool = False
    name_ptr: int = 0          # original string offset (kept while the name is unchanged)
    original_name: str = ""


@dataclass
class TrackBin:
    header: bytes
    blob: bytes
    group_extra: int
    group_word8: int
    root_desc: bytes                      # 0x80 descriptor of the type-1 root
    types: List[Tuple[str, int]]
    descriptors: List[Tuple[str, str, int]]   # (path, name, record index) in file order
    records: List[Record]
    rec_end: int
    tail_start: int
    pointers: List[int]
    path: str = ""

    # --- editing helpers -------------------------------------------------
    def index_of(self, name: str) -> Optional[int]:
        low = name.lower()
        for i, r in enumerate(self.records):
            if r.name.lower() == low:
                return i
        return None

    def add(self, name: str, position, quaternion=(0.0, 0.0, 0.0, 1.0), flags=0) -> int:
        if self.index_of(name) is not None:
            raise ValueError(f"track.bin already has an object named {name!r}")
        self.records.append(Record(name, tuple(position), tuple(quaternion), flags, new=True))
        path = self.descriptors[0][0] if self.descriptors else _fixed(self.root_desc, 0, 0x3C) + "/track"
        self.descriptors.append((path, name, len(self.records) - 1))
        return len(self.records) - 1

    def add_havok_row(self, body: str, record: int = -1, kind: int = 1) -> int:
        """Append a havok-table row (body name <-> record).  Physics objects
        also need record.flags |= FLAG_PHYSICS and record.link = row."""
        if not hasattr(self, "new_havok"):
            self.new_havok = []
        rows = self.havok_rows()
        if any(h["body"].lower() == body.lower() for h in rows) or \
                any(b.lower() == body.lower() for b, _r, _k in self.new_havok):
            raise ValueError(f"track.bin already has a havok row for body {body!r}")
        self.new_havok.append((body, record, kind))
        return len(rows) + len(self.new_havok) - 1

    def havok_rows(self) -> List[dict]:
        ref = dict(self.types).get("havok")
        if ref is None:
            return []
        arr, cnt = _u32(self.blob, ref), _u32(self.blob, ref + 4)
        out = []
        for i in range(cnt):
            h = arr + i * 0x18
            out.append({"row": i, "offset": h,
                        "body": _cstr(self.blob, _u32(self.blob, h)) if _u32(self.blob, h) else "",
                        "mesh": _cstr(self.blob, _u32(self.blob, h + 4)) if _u32(self.blob, h + 4) else "",
                        "record": _i32(self.blob, h + 8), "enabled": _u32(self.blob, h + 12)})
        return out


def read(path_or_bytes) -> TrackBin:
    d = path_or_bytes if isinstance(path_or_bytes, (bytes, bytearray)) else open(path_or_bytes, "rb").read()
    d = bytes(d)
    B = 0x40
    ds, gc, pc, oc, tc = _u32(d, 0x10), _u32(d, 0x18), _u32(d, 0x1C), _u32(d, 0x24), _u32(d, 0x2C)
    if gc != 1:
        raise ValueError(f"track.bin has {gc} relocation groups; only 1 (retail) is supported")
    blob = d[B:B + ds]
    gt = B + ds
    if _u32(d, gt) != 0 or _u32(d, gt + 4) != pc:
        raise ValueError("track.bin relocation group is not a plain pointer list")
    ot = gt + 0x10
    tt = ot + oc * 0x80
    pl = tt + tc * 0x40
    pointers = [_u32(d, pl + i * 4) for i in range(pc)]
    types = [(_fixed(d, tt + i * 0x40, 0x3C), _u32(d, tt + i * 0x40 + 0x3C)) for i in range(tc)]
    if _u32(blob, 0) != 0x10:
        raise ValueError("track.bin does not start with the placed-object list")
    n = _u32(blob, 4)
    rec_end = 0x10 + n * REC
    records = []
    for i in range(n):
        r = 0x10 + i * REC
        records.append(Record(
            name=_cstr(blob, _u32(blob, r + 0x20)),
            position=struct.unpack_from("<3f", blob, r),
            quaternion=struct.unpack_from("<4f", blob, r + 0x10),
            flags=_u32(blob, r + 0x28), parent=_i32(blob, r + 0x2C), link=_i32(blob, r + 0x30),
            instance=_i32(blob, r + 0x34), aux=_i32(blob, r + 0x38), word0c=_u32(blob, r + 0x0C),
            name_ptr=_u32(blob, r + 0x20), original_name=_cstr(blob, _u32(blob, r + 0x20))))
    descriptors = []
    root_desc = b""
    root_ref = None
    for i in range(oc):
        o = ot + i * 0x80
        kind, ref = _u32(d, o + 0x78), _u32(d, o + 0x7C)
        if kind == 1:
            root_desc = d[o:o + 0x80]
            root_ref = ref
        elif kind == 2:
            idx = (ref - 0x24 - 0x10) // REC
            if not (0 <= idx < n) or (ref - 0x24 - 0x10) % REC:
                raise ValueError(f"descriptor {i} does not point at a record")
            descriptors.append((_fixed(d, o, 0x3C), _fixed(d, o + 0x3C, 0x3C), idx))
        else:
            raise ValueError(f"track.bin descriptor type {kind} is not supported")
    tail_locs = [p for p in pointers if p >= rec_end]
    tail_start = min([root_ref] + [r for _n, r in types] + tail_locs)
    return TrackBin(d[:B], blob, _u32(d, gt + 12), _u32(d, gt + 8), root_desc, types, descriptors, records,
                    rec_end, tail_start, pointers)


def write(t: TrackBin) -> bytes:
    old = t.blob
    blob = bytearray()
    n = len(t.records)
    blob += struct.pack("<IIII", 0x10, n, 0, 0)
    blob += bytes(n * REC)
    pointers = [0]

    # names area: every old string kept (tail rows share them), new ones appended
    names_old = old[t.rec_end:t.tail_start]
    name_map: Dict[int, int] = {}
    pool: Dict[str, int] = {}
    pos = t.rec_end
    base = len(blob)
    out_names = bytearray()
    while pos < t.tail_start:
        end = old.find(b"\0", pos, t.tail_start)
        if end < 0:
            break
        s = old[pos:end]
        if s:
            off = base + len(out_names)
            name_map[pos] = off
            pool.setdefault(s.decode("latin-1"), off)
            out_names += _slot(s)
        pos = end + 1
    blob += out_names

    def string(s):
        if s not in pool:
            pool[s] = len(blob)
            blob.extend(_slot(s.encode("latin-1")))
        return pool[s]

    for i, r in enumerate(t.records):
        if not r.name or len(r.name) >= 0x3C:
            raise ValueError(f"object name {r.name!r} must be 1-59 characters")
        ro = 0x10 + i * REC
        q = r.quaternion
        if not r.new and r.name == r.original_name and r.name_ptr in name_map:
            name_off = name_map[r.name_ptr]
        else:
            name_off = string(r.name)
        struct.pack_into("<3fI4fI", blob, ro, *r.position, r.word0c, *q, name_off)
        struct.pack_into("<IIiiiiI", blob, ro + 0x24, 0, r.flags, r.parent, r.link, r.instance, r.aux, 0xCDCDCDCD)
        pointers.append(ro + 0x20)
    while len(blob) % 16:
        blob.append(0)
    delta = len(blob) - t.tail_start
    blob += old[t.tail_start:]

    def reloc(v):
        if v >= t.tail_start:
            return v + delta
        if v in name_map:
            return name_map[v]
        if v == 0:
            return 0
        raise ValueError(f"tail pointer to 0x{v:X} has no new location")

    for p in t.pointers:
        if p < t.rec_end:
            continue                              # header / record pointers rebuilt above
        np_ = p + delta
        struct.pack_into("<I", blob, np_, reloc(_u32(old, p)))
        pointers.append(np_)

    # havok rows follow renamed physics records
    hv = dict(t.types).get("havok")
    if hv is not None:
        arr, cnt = _u32(blob, hv + delta), _u32(blob, hv + delta + 4)
        for k in range(cnt):
            h = arr + k * 0x18
            idx = _i32(blob, h + 8)
            mp = _u32(blob, h + 4)
            rec = t.records[idx] if 0 <= idx < n else None
            if rec is not None and mp and not rec.new and rec.name != rec.original_name:
                struct.pack_into("<I", blob, h + 4, string_at(blob, pool, t.records[idx].name))

    # new havok rows: rebuild the table at the end of the blob (old rows + new)
    new_rows = list(getattr(t, "new_havok", []) or [])
    if new_rows:
        if hv is None:
            raise ValueError("track.bin has no havok table")
        hdr_off = hv + delta
        arr, cnt = _u32(blob, hdr_off), _u32(blob, hdr_off + 4)
        old_rows = bytes(blob[arr:arr + cnt * 0x18])
        appended = []
        for body, rec, kind in new_rows:           # strings first, then one contiguous array
            mesh_ptr = string_at(blob, pool, t.records[rec].name) if 0 <= rec < n else 0
            body_ptr = string_at(blob, pool, body)
            appended.append(struct.pack("<IIiIII", body_ptr, mesh_ptr, rec, kind, 0, 0))
        while len(blob) % 16:
            blob.append(0)
        final_arr = len(blob)
        blob += old_rows + b"".join(appended)
        struct.pack_into("<II", blob, hdr_off, final_arr, cnt + len(new_rows))
        for k in range(cnt + len(new_rows)):
            ro = final_arr + k * 0x18
            for off in (0, 4):
                if _u32(blob, ro + off):
                    pointers.append(ro + off)

    pointers = sorted(set(pointers))
    # descriptors
    descs = bytearray(t.root_desc[:0x7C] + struct.pack("<I", _u32(t.root_desc, 0x7C) + delta))
    for path, name, idx in t.descriptors:
        rec_name = t.records[idx].name
        e = bytearray(bytes([0xCD]) * 0x80)              # retail fills unused bytes with 0xCD
        pb, nb = path.encode("latin-1")[:0x3B], rec_name.encode("latin-1")[:0x3B]
        e[0:len(pb) + 1] = pb + bytes(1)
        e[0x3C:0x3C + len(nb) + 1] = nb + bytes(1)
        struct.pack_into("<II", e, 0x78, 2, 0x10 + idx * REC + 0x24)
        descs += e
    types = bytearray()
    for name, ref in t.types:
        e = bytearray(bytes([0xCD]) * 0x40)
        nb = name.encode("latin-1")[:0x3B]
        e[0:len(nb) + 1] = nb + bytes(1)
        struct.pack_into("<I", e, 0x3C, ref + delta)
        types += e
    hdr = bytearray(t.header)
    struct.pack_into("<I", hdr, 0x10, len(blob))
    struct.pack_into("<I", hdr, 0x18, 1)
    struct.pack_into("<I", hdr, 0x1C, len(pointers))
    struct.pack_into("<I", hdr, 0x24, 1 + len(t.descriptors))
    struct.pack_into("<I", hdr, 0x2C, len(t.types))
    group = struct.pack("<IIII", 0, len(pointers), t.group_word8, t.group_extra)
    data = bytes(hdr) + bytes(blob) + group + bytes(descs) + bytes(types) + struct.pack(f"<{len(pointers)}I", *pointers)
    validate(data)
    return data


def _slot(raw: bytes) -> bytes:
    """Names are stored in 16-byte slots (zero padded), as in every retail file."""
    raw = raw + bytes(1)
    return raw + bytes((-len(raw)) % 16)


def string_at(blob: bytearray, pool: Dict[str, int], s: str) -> int:
    if s not in pool:
        while len(blob) % 16:
            blob.append(0)
        pool[s] = len(blob)
        blob.extend(_slot(s.encode("latin-1")))
    return pool[s]


def validate(data: bytes) -> None:
    """Re-read and check every pointer, descriptor and havok row."""
    t = read(data)
    blob = t.blob
    for p in t.pointers:
        if p + 4 > len(blob) or _u32(blob, p) >= len(blob):
            raise ValueError(f"track.bin check: pointer at 0x{p:X} is out of range")
    names = {}
    for path, name, idx in t.descriptors:
        if t.records[idx].name != name:
            raise ValueError(f"track.bin check: descriptor {name!r} points at {t.records[idx].name!r}")
        names.setdefault(name.lower(), idx)   # retail has a few duplicates; lookup takes the first
    for r in t.records:
        if r.flags & FLAG_PARENT and not (0 <= r.parent < len(t.records)):
            raise ValueError(f"track.bin check: {r.name} has invalid parent {r.parent}")
    for h in t.havok_rows():
        if not (-1 <= h["record"] < len(t.records)):
            raise ValueError(f"track.bin check: havok row {h['row']} points at object {h['record']}")
