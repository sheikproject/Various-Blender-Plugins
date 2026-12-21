"""ZMB texture/material metadata parser shared by importer and exporter.

The CzanModel implementations in HP2/HP3/HP4/HP5/Winx use two texture-table
header encodings and two material-record layouts.  This module deliberately
uses only declared counts, pointers, and the material-version field.  It does
not infer reflection or animation from filenames.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import struct
from typing import Dict, Iterable, List, Optional, Set, Tuple


def _u16(data: bytes, off: int) -> int:
    return struct.unpack_from(">H", data, off)[0] if 0 <= off <= len(data) - 2 else 0


def _u32(data: bytes, off: int) -> int:
    return struct.unpack_from(">I", data, off)[0] if 0 <= off <= len(data) - 4 else 0


def _f32(data: bytes, off: int) -> float:
    return struct.unpack_from(">f", data, off)[0] if 0 <= off <= len(data) - 4 else 0.0


def _cstr(data: bytes, off: int, size: int = 32) -> str:
    if off < 0 or off >= len(data):
        return ""
    raw = data[off:min(len(data), off + size)].split(b"\0", 1)[0]
    return raw.decode("latin1", "replace")


def _name_entry(name: str) -> bytes:
    raw = (name or "").encode("latin1", "replace")[:31]
    return raw + b"\0" * (32 - len(raw))


@dataclass
class TextureTableInfo:
    offset: int
    end: int
    encoding: str
    count: int                 # number of on-disk texture names
    runtime_count: int         # number of runtime texture slots
    dynamic_count: int         # runtime-only slots with no filename entry
    raw_count_a: int
    raw_count_b: int
    names: List[str] = field(default_factory=list)
    header_tail: bytes = b""

    def to_dict(self) -> dict:
        return {
            "offset": self.offset,
            "end": self.end,
            "encoding": self.encoding,
            "count": self.count,
            "runtime_count": self.runtime_count,
            "dynamic_count": self.dynamic_count,
            "raw_count_a": self.raw_count_a,
            "raw_count_b": self.raw_count_b,
            "names": list(self.names),
        }


@dataclass
class UvAnimationKey:
    """One 0x10-byte version-3 UV key.

    Layout used by CzanModel (HP2/HP3/HP4/HP5/Winx):
      +0x00 f32 time in seconds
      +0x04 f32 U translation
      +0x08 f32 V translation
      +0x0C u8  U flag: 0 = linear to next key, 1 = step/hold, 0xFF = end of U track
      +0x0D u8  V flag: same meaning for the V track
    The texture matrix receives m[0][3] = -U and m[1][3] = +V.
    """
    offset: int
    raw_hex: str
    words: List[int]
    floats: List[float]

    @property
    def time(self) -> float:
        return float(self.floats[0])

    @property
    def u(self) -> float:
        return float(self.floats[1])

    @property
    def v(self) -> float:
        return float(self.floats[2])

    @property
    def flag_u(self) -> int:
        return (self.words[3] >> 24) & 0xFF

    @property
    def flag_v(self) -> int:
        return (self.words[3] >> 16) & 0xFF

    def to_dict(self) -> dict:
        return {
            "offset": self.offset,
            "raw_hex": self.raw_hex,
            "words": list(self.words),
            "floats": list(self.floats),
            "time": self.time,
            "u": self.u,
            "v": self.v,
            "flag_u": self.flag_u,
            "flag_v": self.flag_v,
        }


def uv_track(keys: List["UvAnimationKey"], component: int) -> List[Tuple[float, float, bool]]:
    """Return [(time, value, step)] for one UV component (0 = U, 1 = V).

    The executable stops a component track at the first key whose flag for
    that component is 0xFF; that key is not part of the track.
    """
    track: List[Tuple[float, float, bool]] = []
    for key in keys:
        flag = key.flag_u if component == 0 else key.flag_v
        if flag == 0xFF:
            break
        value = key.u if component == 0 else key.v
        track.append((key.time, value, flag == 1))
    if not track and keys:
        # A track terminated at its first key evaluates to that key's value.
        key = keys[0]
        track.append((key.time, key.u if component == 0 else key.v, True))
    return track


def evaluate_uv_track(track: List[Tuple[float, float, bool]], seconds: float) -> float:
    """Evaluate a UV track like CzanModel's texture-matrix update."""
    if not track:
        return 0.0
    if len(track) == 1:
        return track[0][1]
    t0 = track[0][0]
    span = track[-1][0] - t0
    t = seconds
    if span > 0.0:
        cycles = int((t - t0) / span)
        if cycles:
            t -= cycles * span
    index = 0
    for i, (kt, _value, _step) in enumerate(track):
        if kt <= t:
            index = i
        else:
            break
    kt, value, step = track[index]
    if step or index + 1 >= len(track):
        return value
    nt, nvalue, _ = track[index + 1]
    if nt == kt:
        return value
    return value + (t - kt) / (nt - kt) * (nvalue - value)


@dataclass
class MaterialPass:
    offset: int
    stride: int
    root_index: int
    depth: int
    flags: Tuple[int, int, int, int]
    texture_pointer: int
    texture_index: Optional[int]
    child_count: int
    child_pointer: int
    texture_anim_count: int
    texture_anim_pointer: int
    texture_anim_times: List[int] = field(default_factory=list)
    uv_scroll_rate: float = 0.0
    uv_anim_count: int = 0
    uv_anim_pointer: int = 0
    uv_anim_keys: List[UvAnimationKey] = field(default_factory=list)
    children: List["MaterialPass"] = field(default_factory=list)
    # Decoded CzanModel record fields (all five executables share this layout).
    ambient_color: Tuple[int, int, int, int] = (0x95, 0x95, 0x95, 0xFF)   # +0x00 GX ambient
    material_color: Tuple[int, int, int, int] = (0x95, 0x95, 0x95, 0xFF)  # +0x04 GX material
    extra_color: Tuple[int, int, int, int] = (0, 0, 0, 0xFF)              # +0x08
    extra_float: float = 0.0                                              # +0x0C
    tex_flags: int = 0             # +0x14 byte
    anim_type: int = 0             # +0x15 byte: 0 timed, 1 eye set, 2 mouth set
    tex_flags2: int = 0            # +0x16 byte
    texture_count: int = 0         # +0x17 byte: number of slot indices listed at +0x18 (0 = untextured)
    texture_indices: List[int] = field(default_factory=list)
    uv_matrix_enabled: bool = False   # +0x1F (game sets it when +0x20/+0x24 are non-zero)
    uv_scroll_u: float = 0.0          # +0x20 U per 1/60 s (texture matrix m03 -= rate)
    uv_scroll_v: float = 0.0          # +0x24 V per 1/60 s (texture matrix m13 += rate)
    sort_value: int = 0               # +0x28 u16

    @property
    def shaded(self) -> bool:
        return bool(self.flags[0] & 1)

    @property
    def no_cull(self) -> bool:
        return bool(self.flags[1] & 1)

    @property
    def blend_flags(self) -> int:
        return self.flags[2]

    @property
    def kind(self) -> int:
        return self.flags[3]

    @property
    def blend_mode(self) -> int:
        """GXSetBlendMode selector from +0x12 (low 7 bits).

        0 = SRCALPHA/INVSRCALPHA, depth write, no alpha test
        1 = additive SRCALPHA/ONE, no depth write
        2 = ZERO/INVSRCALPHA (darkens what is behind by source alpha)
        3 = SRCALPHA/INVSRCALPHA with alpha test
        """
        return self.flags[2] & 0x7F

    @property
    def alpha_test_any(self) -> bool:
        """Bit 7 of +0x12: alpha test passes alpha > 0 instead of alpha > 160."""
        return bool(self.flags[2] & 0x80)

    @property
    def alpha_threshold(self) -> float:
        """Alpha at or below this value is discarded (GXSetAlphaCompare GREATER)."""
        if self.blend_mode == 0:
            return -1.0
        return 0.0 if self.alpha_test_any else 160.0 / 255.0

    @property
    def textured(self) -> bool:
        return self.texture_count > 0

    @property
    def is_reflection(self) -> bool:
        # CzanModel's special texcoord path selects environment/reflection
        # generation for material pass kind 4.  Filenames are irrelevant.
        return self.kind == 4

    def texture_frame_indices(self, texture_count: int) -> List[int]:
        """Return frame texture indices for the pass.

        CzanModel stores one starting texture index at +0x18 and a declared
        frame count/timing array at +0x30/+0x34.  Frames occupy consecutive
        texture slots; the timing values are cumulative end ticks.
        """
        # The pass stores an explicit list of slot indices (count at +0x17,
        # list at +0x18); the runtime frame number selects an entry from it.
        if self.texture_indices:
            frames = self.texture_anim_count if self.texture_anim_count > 0 else 1
            return list(self.texture_indices[:max(1, min(frames, len(self.texture_indices)))])
        if self.texture_index is None or self.texture_index < 0:
            return []
        return [self.texture_index]

    def to_dict(self, texture_count: int = 0) -> dict:
        return {
            "offset": self.offset,
            "stride": self.stride,
            "root_index": self.root_index,
            "depth": self.depth,
            "flags": list(self.flags),
            "shaded": self.shaded,
            "no_cull": self.no_cull,
            "blend_flags": self.blend_flags,
            "kind": self.kind,
            "is_reflection": self.is_reflection,
            "texture_pointer": self.texture_pointer,
            "texture_index": self.texture_index,
            "texture_frame_indices": self.texture_frame_indices(texture_count),
            "child_count": self.child_count,
            "child_pointer": self.child_pointer,
            "texture_anim_count": self.texture_anim_count,
            "texture_anim_pointer": self.texture_anim_pointer,
            "texture_anim_times": list(self.texture_anim_times),
            "uv_scroll_rate": self.uv_scroll_rate,
            "uv_anim_count": self.uv_anim_count,
            "uv_anim_pointer": self.uv_anim_pointer,
            "uv_anim_keys": [k.to_dict() for k in self.uv_anim_keys],
            "ambient_color": list(self.ambient_color),
            "material_color": list(self.material_color),
            "extra_color": list(self.extra_color),
            "extra_float": self.extra_float,
            "blend_mode": self.blend_mode,
            "alpha_test_any": self.alpha_test_any,
            "tex_flags": self.tex_flags,
            "tex_flags2": self.tex_flags2,
            "anim_type": self.anim_type,
            "texture_count": self.texture_count,
            "texture_indices": list(self.texture_indices),
            "uv_matrix_enabled": self.uv_matrix_enabled,
            "uv_scroll_u": self.uv_scroll_u,
            "uv_scroll_v": self.uv_scroll_v,
            "sort_value": self.sort_value,
            "children": [c.to_dict(texture_count) for c in self.children],
        }


@dataclass
class MaterialTableInfo:
    offset: int
    end: int
    root_count: int
    version: float
    root_pointer: int
    stride: int
    roots: List[MaterialPass] = field(default_factory=list)
    passes_by_offset: Dict[int, MaterialPass] = field(default_factory=dict)

    def root(self, index: int) -> Optional[MaterialPass]:
        return self.roots[index] if 0 <= index < len(self.roots) else None

    def to_dict(self, texture_count: int = 0) -> dict:
        return {
            "offset": self.offset,
            "end": self.end,
            "root_count": self.root_count,
            "version": self.version,
            "root_pointer": self.root_pointer,
            "stride": self.stride,
            "roots": [r.to_dict(texture_count) for r in self.roots],
        }


def parse_texture_table(data: bytes, tex_off: Optional[int] = None,
                        table_end: Optional[int] = None) -> TextureTableInfo:
    if tex_off is None:
        tex_off = _u32(data, 0x18)
    if table_end is None:
        table_end = _u32(data, 0x1C)
    if tex_off <= 0 or tex_off + 16 > len(data):
        raise ValueError("Invalid ZMB texture-table pointer")
    table_end = min(len(data), table_end if table_end and table_end > tex_off else len(data))

    a = _u16(data, tex_off)
    b = _u16(data, tex_off + 2)
    max_names = max(0, (table_end - (tex_off + 16)) // 32)

    # CzanModel uses two related counts.  In the ordinary layouts they are
    # either 0/N (HP2/Winx) or N/N (HP3/HP5).  Some HP4 stages declare
    # runtime_count/name_count as N/(N-1): the final slot is supplied at
    # runtime by the movie system and therefore has no filename record.
    if a == 0:
        encoding = "u32"
        name_count = b
        runtime_count = b
    elif a == b:
        encoding = "paired_u16"
        name_count = b
        runtime_count = a
    else:
        encoding = "runtime_named_u16"
        runtime_count = a
        name_count = b
        if runtime_count < name_count:
            raise ValueError(
                f"Texture metadata declares runtime count {runtime_count} smaller "
                f"than named count {name_count}")

    if name_count > max_names:
        raise ValueError(
            f"Texture metadata declares {name_count} names, only {max_names} fit before material table")
    names = [_cstr(data, tex_off + 16 + i * 32, 32) for i in range(name_count)]
    return TextureTableInfo(
        offset=tex_off,
        end=table_end,
        encoding=encoding,
        count=name_count,
        runtime_count=runtime_count,
        dynamic_count=max(0, runtime_count - name_count),
        raw_count_a=a,
        raw_count_b=b,
        names=names,
        header_tail=bytes(data[tex_off + 4:tex_off + 16]),
    )


def build_texture_section(names: Iterable[str], source: TextureTableInfo) -> bytearray:
    names = list(names)
    if len(names) > 0xFFFF:
        raise ValueError("ZMB texture table exceeds 65535 entries")
    out = bytearray()
    named_count = len(names)
    if source.encoding == "paired_u16":
        out += struct.pack(">HH", named_count, named_count)
    elif source.encoding == "runtime_named_u16":
        runtime_count = named_count + max(0, int(source.dynamic_count))
        if runtime_count > 0xFFFF:
            raise ValueError("ZMB runtime texture table exceeds 65535 slots")
        out += struct.pack(">HH", runtime_count, named_count)
    else:
        out += struct.pack(">HH", 0, named_count)
    out += source.header_tail[:12].ljust(12, b"\0")
    for name in names:
        out += _name_entry(name)
    while len(out) & 0x0F:
        out += b"\0"
    return out


def material_stride_from_version(version: float) -> int:
    if math.isfinite(version):
        if abs(version - 1.0) < 0.01:
            return 0x38
        if abs(version - 3.0) < 0.01:
            return 0x50
    raise ValueError(f"Unsupported ZMB material-table version {version!r}")


def parse_material_table(data: bytes, texture_count: int,
                         mat_off: Optional[int] = None,
                         table_end: Optional[int] = None) -> MaterialTableInfo:
    if mat_off is None:
        mat_off = _u32(data, 0x1C)
    if table_end is None:
        table_end = _u32(data, 0x20)
    if mat_off <= 0 or mat_off + 12 > len(data):
        raise ValueError("Invalid ZMB material-table pointer")
    table_end = min(len(data), table_end if table_end and table_end > mat_off else len(data))
    root_count = _u32(data, mat_off)
    version = _f32(data, mat_off + 4)
    root_ptr = _u32(data, mat_off + 8)
    stride = material_stride_from_version(version)
    if root_count > 0x10000:
        raise ValueError(f"Implausible material root count {root_count}")
    # Edited files may keep the root array (and child arrays) after the
    # geometry: the loader adds the file base to header +8 and pass +0x2C.
    if root_count and not ((mat_off <= root_ptr <= table_end - stride * root_count)
                           or (table_end <= root_ptr and root_ptr + stride * root_count <= len(data))):
        raise ValueError("Material root pointer/count lie outside the file")

    info = MaterialTableInfo(mat_off, table_end, root_count, version, root_ptr, stride)

    def _ok(ptr: int, size: int) -> bool:
        # Lists normally sit inside the material section; edited files may
        # keep enlarged lists after the geometry (the loader adds the file
        # base to every pass pointer, so any in-file offset is valid).
        return (mat_off <= ptr <= table_end - size) or (0x30 <= ptr and ptr + size <= len(data))
    visiting: Set[int] = set()

    def parse_pass(off: int, root_index: int, depth: int) -> Optional[MaterialPass]:
        if off in info.passes_by_offset:
            return info.passes_by_offset[off]
        if off in visiting or depth > 32:
            return None
        # Records sit inside the material section or (edited files) wholly
        # after it; a record straddling the section end is not a record.
        if not ((mat_off <= off <= table_end - stride)
                or (table_end <= off and off + stride <= len(data))):
            return None
        visiting.add(off)
        flags = tuple(data[off + 0x10:off + 0x14])
        if len(flags) != 4:
            visiting.remove(off)
            return None
        tex_ptr = _u32(data, off + 0x18)
        tex_count = data[off + 0x17]
        tex_list: List[int] = []
        if tex_count and tex_count <= 0x400 and _ok(tex_ptr, 4 * tex_count):
            tex_list = [_u32(data, tex_ptr + 4 * i) for i in range(tex_count)]
        tex_idx: Optional[int] = None
        if _ok(tex_ptr, 4):
            candidate = _u32(data, tex_ptr)
            # The slot index addresses the model's TPL texture objects.  Some
            # HP2 stages reference one slot past the named list (the TPL holds
            # it), so only implausible values are rejected here.
            if 0 <= candidate < max(texture_count, 0x400):
                tex_idx = candidate
        child_count = _u16(data, off + 0x2A)
        child_ptr = _u32(data, off + 0x2C)
        anim_count = _u32(data, off + 0x30)
        anim_ptr = _u32(data, off + 0x34)
        anim_times: List[int] = []
        if anim_count:
            if anim_count <= texture_count + 0x400 and _ok(anim_ptr, anim_count * 4):
                anim_times = [_u32(data, anim_ptr + i * 4) for i in range(anim_count)]
            else:
                # Preserve the declared count/pointer, but don't read outside the section.
                anim_times = []

        uv_scroll_rate = _f32(data, off + 0x20)
        if not math.isfinite(uv_scroll_rate):
            uv_scroll_rate = 0.0
        uv_scroll_v = _f32(data, off + 0x24)
        if not math.isfinite(uv_scroll_v):
            uv_scroll_v = 0.0
        uv_count = 0
        uv_ptr = 0
        uv_keys: List[UvAnimationKey] = []
        if stride >= 0x40:
            uv_count = _u16(data, off + 0x3A)
            uv_ptr = _u32(data, off + 0x3C)
            # Version-3 CzanModel reads 0x10-byte UV key records. Keep both raw
            # integer and float views; the exporter preserves the exact bytes.
            if uv_count and uv_count <= 0x1000 and _ok(uv_ptr, uv_count * 0x10):
                for i in range(uv_count):
                    ko = uv_ptr + i * 0x10
                    raw = bytes(data[ko:ko + 0x10])
                    uv_keys.append(UvAnimationKey(
                        offset=ko,
                        raw_hex=raw.hex(),
                        words=list(struct.unpack(">4I", raw)),
                        floats=list(struct.unpack(">4f", raw)),
                    ))

        result = MaterialPass(
            offset=off,
            stride=stride,
            root_index=root_index,
            depth=depth,
            flags=flags,
            texture_pointer=tex_ptr,
            texture_index=tex_idx,
            child_count=child_count,
            child_pointer=child_ptr,
            texture_anim_count=anim_count,
            texture_anim_pointer=anim_ptr,
            texture_anim_times=anim_times,
            uv_scroll_rate=uv_scroll_rate,
            uv_anim_count=uv_count,
            uv_anim_pointer=uv_ptr,
            uv_anim_keys=uv_keys,
            ambient_color=tuple(data[off:off + 4]),
            material_color=tuple(data[off + 4:off + 8]),
            extra_color=tuple(data[off + 8:off + 12]),
            extra_float=(_f32(data, off + 0x0C) if math.isfinite(_f32(data, off + 0x0C)) else 0.0),
            tex_flags=data[off + 0x14],
            tex_flags2=data[off + 0x16],
            anim_type=data[off + 0x15],
            texture_count=tex_count,
            texture_indices=tex_list,
            uv_matrix_enabled=(bool(data[off + 0x1F]) or uv_scroll_rate != 0.0
                               or uv_scroll_v != 0.0 or bool(uv_keys)),
            uv_scroll_u=uv_scroll_rate,
            uv_scroll_v=uv_scroll_v,
            sort_value=_u16(data, off + 0x28),
        )
        info.passes_by_offset[off] = result
        if child_count and child_count <= 0x1000 and (
                (mat_off <= child_ptr <= table_end - child_count * stride)
                or (table_end <= child_ptr and child_ptr + child_count * stride <= len(data))):
            for i in range(child_count):
                child = parse_pass(child_ptr + i * stride, root_index, depth + 1)
                if child is not None:
                    result.children.append(child)
        visiting.remove(off)
        return result

    for i in range(root_count):
        root = parse_pass(root_ptr + i * stride, i, 0)
        if root is not None:
            info.roots.append(root)
    return info


def material_json(root: Optional[MaterialPass], texture_count: int) -> str:
    return json.dumps(root.to_dict(texture_count) if root else {}, separators=(",", ":"))


def rebase_section_pointers(section: bytes, old_base: int, old_end: int,
                            new_base: int) -> bytearray:
    """Copy a self-contained ZMB section and relocate in-section pointers.

    CzanModel material records and their shared timing/texture tables contain
    absolute file offsets. Every known build aligns these pointers to four bytes.
    Scanning aligned words is intentionally limited to the old section range,
    avoiding the previous exporter's destructive record reconstruction.
    """
    out = bytearray(section)
    delta = new_base - old_base
    if delta == 0:
        return out
    for rel in range(0, len(out) - 3, 4):
        value = struct.unpack_from(">I", out, rel)[0]
        if old_base <= value < old_end:
            struct.pack_into(">I", out, rel, value + delta)
    return out


def patch_material_root_flags(section: bytearray, section_file_base: int,
                              info: MaterialTableInfo, root_index: int,
                              shaded: Optional[bool] = None,
                              backface_culling: Optional[bool] = None,
                              blend_mode: Optional[int] = None,
                              alpha_test_any: Optional[bool] = None) -> None:
    root = info.root(root_index)
    if root is None:
        return
    rel = root.offset - info.offset
    if not (0 <= rel <= len(section) - root.stride):
        return
    if shaded is not None:
        section[rel + 0x10] = 1 if shaded else 0
    if backface_culling is not None:
        # Engine metadata: 0 = culling enabled, 1 = no-cull.
        section[rel + 0x11] = 0 if backface_culling else 1
    if blend_mode is not None or alpha_test_any is not None:
        value = section[rel + 0x12]
        if blend_mode is not None:
            value = (value & 0x80) | (int(blend_mode) & 0x7F)
        if alpha_test_any is not None:
            value = (value & 0x7F) | (0x80 if alpha_test_any else 0)
        section[rel + 0x12] = value


def patch_texture_index(section: bytearray, info: MaterialTableInfo,
                        pass_offset: int, texture_index: int) -> None:
    """Patch the u32 texture slot referenced by one pass without flattening it."""
    p = info.passes_by_offset.get(pass_offset)
    if p is None or p.texture_pointer == 0:
        return
    rel = p.texture_pointer - info.offset
    if 0 <= rel <= len(section) - 4:
        struct.pack_into(">I", section, rel, int(texture_index))


# ─────────────────────────────────────────────────────────────────────────────
# Editable pass data (texture frame lists, frame timing, UV animation)
# ─────────────────────────────────────────────────────────────────────────────
#
# Executable rules (HP2 loader 0x800e5xxx, same in HP3/HP4/HP5/Winx):
#   * the loader adds the file base to +0x18 (slot list), +0x2C (children),
#     +0x34 (frame end ticks) and +0x3C (UV keys), so these lists may live
#     anywhere in the file;
#   * +0x17 = number of slot indices, +0x30 = number of end ticks (timed
#     passes list one cumulative end tick per frame, 60 ticks per second;
#     the model's animation length is the last tick / 60);
#   * +0x15 = 0 timed/static, 1 eye set, 2 mouth set (frames chosen by game
#     events, no ticks);
#   * +0x20/+0x24 = U/V scroll per tick, +0x1F = 1 when a scroll rate is set;
#   * v3 (stride 0x50): +0x3A u16 key count, +0x3C 16-byte UV keys.
#   * texture slots must be below the texture table's runtime count (the
#     u16 at the table start, or twice the name count when it is 0).

@dataclass
class PassValues:
    anim_type: int
    textures: List[int]
    times: List[int]
    scroll_u: float
    scroll_v: float
    uv_keys: List[Tuple[float, float, float, int, int, int]]   # t, u, v, flag_u, flag_v, tail16

    def same(self, other: "PassValues", v3: bool) -> bool:
        if (self.anim_type != other.anim_type or self.textures != other.textures
                or self.times != other.times):
            return False
        if struct.pack(">ff", self.scroll_u, self.scroll_v) != struct.pack(
                ">ff", other.scroll_u, other.scroll_v):
            return False
        if v3:
            if len(self.uv_keys) != len(other.uv_keys):
                return False
            for a, b in zip(self.uv_keys, other.uv_keys):
                if struct.pack(">fffBBH", *a) != struct.pack(">fffBBH", *b):
                    return False
        return True


def pass_values(p: MaterialPass) -> PassValues:
    keys = []
    for k in p.uv_anim_keys:
        w3 = k.words[3]
        keys.append((k.floats[0], k.floats[1], k.floats[2],
                     (w3 >> 24) & 0xFF, (w3 >> 16) & 0xFF, w3 & 0xFFFF))
    return PassValues(int(p.anim_type), list(p.texture_indices), list(p.texture_anim_times),
                      float(p.uv_scroll_u), float(p.uv_scroll_v), keys)


def iter_pass_paths(info: MaterialTableInfo):
    """Yield (root index, child path tuple, pass) for every pass."""
    def walk(root_index, path, p):
        yield root_index, path, p
        for i, child in enumerate(p.children):
            yield from walk(root_index, path + (i,), child)
    for r, root in enumerate(info.roots):
        yield from walk(r, (), root)


def _parse_for_edit(data: bytes) -> Optional[MaterialTableInfo]:
    try:
        tex_off = _u32(data, 0x18)
        count = max(_u16(data, tex_off), _u16(data, tex_off + 2) * 2, 0x400)
        return parse_material_table(data, count, _u32(data, 0x1C), _u32(data, 0x20))
    except Exception:
        return None


def _texture_capacity(data: bytes) -> Tuple[int, int, int]:
    tex_off = _u32(data, 0x18)
    a, b = _u16(data, tex_off), _u16(data, tex_off + 2)
    return tex_off, a, (a if a else b * 2)


def same_layout(out: bytes, source: bytes, out_info, src_info) -> bool:
    """True when out keeps source's bytes after the material section, so
    pointers past the section (lists appended by earlier edits) are valid."""
    if out_info is None or src_info is None:
        return False
    return (out_info.offset == src_info.offset and out_info.end == src_info.end
            and len(out) >= len(source)
            and out[src_info.end:len(source)] == source[src_info.end:])


def finalize_passes(out: bytes, source: bytes,
                    overrides: Dict[int, Dict[Tuple[int, ...], PassValues]]) -> bytes:
    """Make every pass of `out` hold the source values (plus `overrides`).

    Passes whose data already matches are left byte-for-byte alone.  A list
    that does not fit where it is stored is appended to the end of the file
    (0x20 aligned) and the pass pointer is moved there.
    """
    src_info = _parse_for_edit(source)
    out_info = _parse_for_edit(out)
    if src_info is None or out_info is None:
        return out
    v3 = out_info.stride >= 0x40
    wanted: Dict[Tuple[int, Tuple[int, ...]], PassValues] = {}
    for r, path, p in iter_pass_paths(src_info):
        wanted[(r, path)] = pass_values(p)
    for r, per_path in (overrides or {}).items():
        for path, values in per_path.items():
            if (r, tuple(path)) in wanted:
                wanted[(r, tuple(path))] = values
    data = bytearray(out)
    needed_slots = 0

    def append(blob: bytes) -> int:
        while len(data) % 0x20:
            data.append(0)
        at = len(data)
        data.extend(blob)
        return at

    sec_start, sec_end = out_info.offset, out_info.end

    def fits(ptr: int, old_count: int, size: int, new_count: int) -> bool:
        # Rewrite in place only inside the material section: a pointer to
        # anywhere else may be stale (lists appended to an older export are
        # not carried over by the writers) and must never be written through.
        return (new_count <= old_count and sec_start <= ptr
                and ptr + new_count * size <= sec_end)

    layout = same_layout(out, source, out_info, src_info)
    for r, path, p in iter_pass_paths(out_info):
        want = wanted.get((r, path))
        if want is None:
            continue
        if not layout and not (sec_start <= p.offset and p.offset + out_info.stride <= sec_end):
            # A record outside the copied material section is stale in a
            # rebuilt file (rebuild_pass_graph handles those graphs).
            continue
        if want.textures:
            needed_slots = max(needed_slots, max(want.textures) + 1)
        have = pass_values(p)
        if have.same(want, v3) and p.texture_count == len(p.texture_indices):
            continue
        off = p.offset
        data[off + 0x15] = want.anim_type & 0xFF
        # texture slot list (+0x17 count, +0x18 pointer)
        tex_blob = b"".join(struct.pack(">I", int(t)) for t in want.textures)
        if want.textures != have.textures or p.texture_count != len(p.texture_indices):
            if len(want.textures) > 0xFF:
                raise ValueError("A pass can list at most 255 textures")
            if want.textures and fits(p.texture_pointer, p.texture_count, 4, len(want.textures)):
                data[p.texture_pointer:p.texture_pointer + len(tex_blob)] = tex_blob
            elif want.textures:
                struct.pack_into(">I", data, off + 0x18, append(tex_blob))
            data[off + 0x17] = len(want.textures)
        # frame end ticks (+0x30 count, +0x34 pointer)
        if want.times != have.times:
            blob = b"".join(struct.pack(">I", int(t)) for t in want.times)
            if want.times and fits(p.texture_anim_pointer, p.texture_anim_count, 4, len(want.times)):
                data[p.texture_anim_pointer:p.texture_anim_pointer + len(blob)] = blob
            elif want.times:
                struct.pack_into(">I", data, off + 0x34, append(blob))
            struct.pack_into(">I", data, off + 0x30, len(want.times))
        # scroll rates (+0x20/+0x24) and the scroll flag (+0x1F)
        struct.pack_into(">ff", data, off + 0x20, want.scroll_u, want.scroll_v)
        data[off + 0x1F] = 1 if (want.scroll_u != 0.0 or want.scroll_v != 0.0) else 0
        # v3 UV keys (+0x3A count, +0x3C pointer)
        if v3:
            blob = b"".join(struct.pack(">fffBBH", *k) for k in want.uv_keys)
            if len(want.uv_keys) > 0xFFFF:
                raise ValueError("Too many UV keys")
            if want.uv_keys and fits(p.uv_anim_pointer, p.uv_anim_count, 0x10, len(want.uv_keys)):
                data[p.uv_anim_pointer:p.uv_anim_pointer + len(blob)] = blob
            elif want.uv_keys:
                struct.pack_into(">I", data, off + 0x3C, append(blob))
            struct.pack_into(">H", data, off + 0x3A, len(want.uv_keys))
    # Texture slot capacity: raise the runtime count if a pass needs more.
    tex_off, a, capacity = _texture_capacity(bytes(data))
    if needed_slots > capacity:
        b = _u16(bytes(data), tex_off + 2)
        struct.pack_into(">H", data, tex_off, max(needed_slots, b))
    if len(data) != len(out):
        while len(data) % 0x20:
            data.append(0)
    return bytes(data)


def patch_texture_names(data: bytearray, names) -> int:
    """Rewrite texture names in place (32-byte entries; count unchanged).

    Used by exporters that keep the source table size.  Returns how many
    names changed; names beyond the table's entries are not added here.
    """
    if not names:
        return 0
    try:
        info = parse_texture_table(bytes(data))
    except Exception:
        return 0
    changed = 0

    def stem(n):
        while "." in n:
            n = n.rsplit(".", 1)[0]
        return n

    for i, name in enumerate(names[:info.count]):
        if not name or i >= len(info.names):
            continue
        if stem(name) == stem(info.names[i]):
            continue          # unchanged: keep the original bytes
        entry = _name_entry(stem(name) + ".tga")
        off = info.offset + 16 + i * 32
        data[off:off + 32] = entry
        changed += 1
    return changed
