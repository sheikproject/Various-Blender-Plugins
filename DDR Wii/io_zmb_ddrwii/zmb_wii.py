"""
zmb_wii.py — reader / writer for the "WII\\0" resource containers (.bin)
=======================================================================

Every DDR Wii game (HP2-HP5, Winx) packs its stage and character data in a
small nested archive:

    +0x00  "WII\\0"
    +0x04  f32 version (1.0)
    +0x08  u32 entry count N
    +0x0C  u32 flags   (name width per entry: 0x02 = 16, 0x04 = 24, 0x08 = 32,
                        0x10 = 64 bytes; 0 = unnamed)
    +0x10  N × { u32 offset, u32 size }   (offsets relative to the archive)
    [+0x10+N*8  N × char[width] names]    (when the flags give a width)
    ... entries, each aligned (0x20 in retail files, 0x800 in some)

An entry is either another WII archive or a leaf (ZMB, TPL, ZAB, camera
paths, ZAR parameter blocks, ...).  Entries of size 0 point at the next
entry's data (stage "_EFF" placeholders do this).

The rebuild keeps the original version word, flags, names, alignment and
padding style so an untouched archive is rebuilt byte-for-byte.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import tempfile
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Tuple

MAGIC = b"WII\x00"
TPL_MAGIC = b"\x00\x20\xaf\x30"
# Header flags give the width of the name that follows each entry.
NAME_SIZES = {0x02: 16, 0x04: 24, 0x08: 32, 0x10: 64}
FLAG_NAMES = 0x10


def name_size(flags: int) -> int:
    for bit, size in NAME_SIZES.items():
        if flags & bit:
            return size
    return 0


@dataclass
class WiiEntry:
    name: str = ""
    data: bytes = b""                    # leaf payload (empty for archives)
    archive: Optional["WiiArchive"] = None
    empty: bool = False                  # size-0 placeholder entry
    tail: int = 0                        # original padding after this entry

    @property
    def is_archive(self) -> bool:
        return self.archive is not None

    @property
    def kind(self) -> str:
        if self.archive is not None:
            return "WII"
        head = self.data[:4]
        if head == b"ZMB ":
            return "ZMB"
        if head == b"ZAB ":
            return "ZAB"
        if head == TPL_MAGIC:
            return "TPL"
        if head == b"ZAR\x00":
            return "ZAR"
        if head == b"TEB\x00":
            return "TEB"
        if head[:2] == b"\x40\x40":
            return "CAM"
        return "DATA"


@dataclass
class WiiArchive:
    version_word: int = 0x3F800000
    flags: int = 0
    align: int = 0x20
    entries: List[WiiEntry] = field(default_factory=list)
    raw: bytes = field(default=b"", repr=False)   # original bytes (exact rebuild)
    dirty: bool = False

    @property
    def named(self) -> bool:
        return name_size(self.flags) > 0


def is_wii(data: bytes, offset: int = 0) -> bool:
    return data[offset:offset + 4] == MAGIC and len(data) >= offset + 0x10


def _u32(data: bytes, offset: int) -> int:
    return struct.unpack_from(">I", data, offset)[0]


def _detect_align(offsets: List[int]) -> int:
    """Largest power of two (0x20..0x800) dividing every entry offset."""
    if not offsets:
        return 0x20
    align = 0x800
    while align > 0x20 and any(o % align for o in offsets):
        align //= 2
    return align


def parse(data: bytes, offset: int = 0, size: Optional[int] = None) -> WiiArchive:
    if not is_wii(data, offset):
        raise ValueError("not a WII resource container")
    version_word = _u32(data, offset + 4)
    count = _u32(data, offset + 8)
    flags = _u32(data, offset + 12)
    if count > 0x10000:
        raise ValueError(f"implausible WII entry count {count}")
    nsize = name_size(flags)
    header_end = 0x10 + count * 8 + count * nsize
    end = offset + (size if size is not None else len(data) - offset)
    archive = WiiArchive(version_word=version_word, flags=flags,
                         raw=bytes(data[offset:end]))
    offsets = []
    spans = []
    for i in range(count):
        rel, length = struct.unpack_from(">II", data, offset + 0x10 + i * 8)
        name = ""
        if nsize:
            no = offset + 0x10 + count * 8 + i * nsize
            name = data[no:no + nsize].split(b"\x00", 1)[0].decode("latin1")
        start = offset + rel
        if length == 0:
            archive.entries.append(WiiEntry(name=name, empty=True))
            continue
        offsets.append(rel)
        if start + length > len(data):
            raise ValueError(f"WII entry {i} runs past the end of the file")
        if is_wii(data, start):
            entry = WiiEntry(name=name, archive=parse(data, start, length))
        else:
            entry = WiiEntry(name=name, data=bytes(data[start:start + length]))
        archive.entries.append(entry)
        spans.append((rel, length, entry))
    spans.sort(key=lambda t: t[0])
    container_len = end - offset
    for k, (rel, length, entry) in enumerate(spans):
        nxt = spans[k + 1][0] if k + 1 < len(spans) else container_len
        entry.tail = max(0, nxt - (rel + length))
    archive.align = _detect_align(offsets)
    return archive


def parse_file(path: str) -> WiiArchive:
    with open(path, "rb") as fh:
        return parse(fh.read())


def _pad(buf: bytearray, align: int) -> None:
    rem = len(buf) % align
    if rem:
        buf.extend(b"\x00" * (align - rem))


def _is_dirty(archive: WiiArchive) -> bool:
    return archive.dirty or not archive.raw or any(
        e.archive is not None and _is_dirty(e.archive) for e in archive.entries)


def build(archive: WiiArchive) -> bytes:
    if not _is_dirty(archive):
        return archive.raw
    count = len(archive.entries)
    nsize = name_size(archive.flags)
    header_end = 0x10 + count * 8 + count * nsize
    out = bytearray(header_end)
    out[0:4] = MAGIC
    struct.pack_into(">III", out, 4, archive.version_word, count, archive.flags)
    if archive.named:
        for i, entry in enumerate(archive.entries):
            raw = entry.name.encode("latin1")[:nsize]
            no = 0x10 + count * 8 + i * nsize
            out[no:no + len(raw)] = raw
    _pad(out, archive.align)
    table = []
    for entry in archive.entries:
        if entry.empty:
            table.append(None)
            continue
        payload = build(entry.archive) if entry.archive is not None else entry.data
        start = len(out)
        out.extend(payload)
        before = len(out)
        _pad(out, archive.align)
        # Keep any extra padding the original had after an entry.
        if len(out) - before < entry.tail:
            out.extend(bytes(entry.tail - (len(out) - before)))
            _pad(out, archive.align)
        table.append((start, len(payload)))
    # Size-0 placeholders point at the next real entry (or the end).
    for i, item in enumerate(table):
        if item is None:
            nxt = next((t[0] for t in table[i + 1:] if t is not None), len(out))
            table[i] = (nxt, 0)
    for i, (start, length) in enumerate(table):
        struct.pack_into(">II", out, 0x10 + i * 8, start, length)
    return bytes(out)


# ─────────────────────────────────────────────────────────────────────────────
# Paths inside an archive: "STG001_MDL.bin/DRAW_STG001_01.zmb" or "0" / "1"
# ─────────────────────────────────────────────────────────────────────────────

def entry_label(index: int, entry: WiiEntry) -> str:
    return entry.name or str(index)


def walk(archive: WiiArchive, prefix: str = "") -> Iterator[Tuple[str, WiiEntry]]:
    for i, entry in enumerate(archive.entries):
        path = f"{prefix}{entry_label(i, entry)}"
        if entry.archive is not None:
            yield from walk(entry.archive, path + "/")
        elif not entry.empty:
            yield path, entry


def find(archive: WiiArchive, path: str) -> Optional[WiiEntry]:
    parts = path.split("/")
    current = archive
    entry = None
    for depth, part in enumerate(parts):
        entry = None
        for i, candidate in enumerate(current.entries):
            if entry_label(i, candidate) == part:
                entry = candidate
                break
        if entry is None:
            return None
        if depth < len(parts) - 1:
            if entry.archive is None:
                return None
            current = entry.archive
    return entry


def _owner(archive: WiiArchive, path: str) -> Optional[WiiArchive]:
    parent = path.rsplit("/", 1)[0] if "/" in path else ""
    if not parent:
        return archive
    entry = find(archive, parent)
    return entry.archive if entry is not None else None


def replace(archive: WiiArchive, path: str, data: bytes) -> None:
    entry = find(archive, path)
    if entry is None or entry.archive is not None:
        raise KeyError(f"no leaf '{path}' in the WII archive")
    data = bytes(data)
    if data != entry.data:
        entry.data = data
        _owner(archive, path).dirty = True


# ─────────────────────────────────────────────────────────────────────────────
# Extraction workspace
# ─────────────────────────────────────────────────────────────────────────────

MANIFEST = "ddrwii_bin_manifest.json"


def _extension(entry: WiiEntry) -> str:
    return {"ZMB": ".zmb", "TPL": ".tpl", "ZAB": ".zab"}.get(entry.kind, ".dat")


def workspace_dir(bin_path: str) -> str:
    bin_path = os.path.abspath(bin_path)
    digest = hashlib.sha1(bin_path.lower().encode("utf-8")).hexdigest()[:10]
    stem = os.path.splitext(os.path.basename(bin_path))[0]
    return os.path.join(tempfile.gettempdir(), "ddrwii_bin", f"{stem}_{digest}")


def extract(bin_path: str, out_dir: Optional[str] = None) -> Tuple[str, Dict[str, str]]:
    """Write every leaf to a workspace folder.

    Returns (folder, {member path -> extracted file path}).  A manifest lets
    the files be put back into the same .bin later (see repack_from_workspace).
    """
    bin_path = os.path.abspath(bin_path)
    archive = parse_file(bin_path)
    out_dir = out_dir or workspace_dir(bin_path)
    os.makedirs(out_dir, exist_ok=True)
    files: Dict[str, str] = {}
    stem = os.path.splitext(os.path.basename(bin_path))[0]
    for member, entry in walk(archive):
        base = member.replace("/", "__")
        if not any(ch.isalpha() for ch in base):
            base = f"{stem}_{base}"
        ext = _extension(entry)
        if not base.lower().endswith(ext):
            base += ext
        dest = os.path.join(out_dir, base)
        with open(dest, "wb") as fh:
            fh.write(entry.data)
        files[member] = dest
    with open(os.path.join(out_dir, MANIFEST), "w", encoding="utf-8") as fh:
        json.dump({"bin_path": bin_path,
                   "files": {m: os.path.basename(p) for m, p in files.items()}},
                  fh, indent=1)
    return out_dir, files


def member_for_file(path: str) -> Optional[Tuple[str, str]]:
    """Map an extracted file back to (bin path, member path)."""
    path = os.path.abspath(path)
    manifest = os.path.join(os.path.dirname(path), MANIFEST)
    if not os.path.exists(manifest):
        return None
    with open(manifest, encoding="utf-8") as fh:
        info = json.load(fh)
    base = os.path.basename(path)
    for member, fname in info.get("files", {}).items():
        if fname.lower() == base.lower():
            return info["bin_path"], member
    return None


def write_members(bin_path: str, members: Dict[str, bytes], backup: bool = True) -> str:
    """Replace leaves of a .bin in place.  Returns the backup path ('' if none)."""
    with open(bin_path, "rb") as fh:
        original = fh.read()
    archive = parse(original)
    for member, data in members.items():
        replace(archive, member, data)
    rebuilt = build(archive)
    backup_path = ""
    if backup:
        backup_path = bin_path + ".bak"
        if not os.path.exists(backup_path):
            with open(backup_path, "wb") as fh:
                fh.write(original)
    with open(bin_path, "wb") as fh:
        fh.write(rebuilt)
    return backup_path


def repack_files(paths: List[str], backup: bool = True) -> List[Tuple[str, List[str]]]:
    """Put extracted workspace files back into the .bin(s) they came from."""
    by_bin: Dict[str, Dict[str, bytes]] = {}
    for path in paths:
        mapping = member_for_file(path)
        if mapping is None:
            continue
        bin_path, member = mapping
        with open(path, "rb") as fh:
            by_bin.setdefault(bin_path, {})[member] = fh.read()
    done = []
    for bin_path, members in by_bin.items():
        write_members(bin_path, members, backup=backup)
        done.append((bin_path, sorted(members)))
    return done


# ─────────────────────────────────────────────────────────────────────────────
# Stage helpers (rules from the stage loader shared by HP2-HP5/Winx)
# ─────────────────────────────────────────────────────────────────────────────

STAGE_PREFIXES = ("DRAW_", "BG_", "COL_", "OBJA_N_", "OBJA_Z_", "OBJA_S_",
                  "OBJB_N_", "OBJB_Z_", "OBJB_S_")
OBJECT_SUFFIXES = ("_NC", "_BC")


def stage_category(member_name: str) -> str:
    base = os.path.basename(member_name)
    for prefix in STAGE_PREFIXES:
        if base.startswith(prefix):
            return prefix.rstrip("_")
    return ""


def object_key(member_name: str) -> str:
    """The name an OBJA_/OBJB_ model is matched under: the prefix, the
    extension and a trailing _NC/_BC (then _MOV) are removed."""
    base = os.path.splitext(os.path.basename(member_name))[0]
    for prefix in STAGE_PREFIXES:
        if base.startswith(prefix):
            base = base[len(prefix):]
            break
    for suffix in OBJECT_SUFFIXES:
        if base.endswith(suffix):
            base = base[:-len(suffix)]
            break
    if base.endswith("_MOV"):
        base = base[:-4]
    return base


def objset_matches(key: str, node_name: str) -> bool:
    """Game test: strncmp(key, node_name + 7, strlen(key)) == 0."""
    return node_name.startswith("OBJSET_") and node_name[7:7 + len(key)] == key
