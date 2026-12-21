"""GameCube/Wii TPL texture reader used to give imported ZMB materials their
real images, wrap modes and filters.

CzanModel binds texture slots by index into the TPL that ships next to each
ZMB block (texture object N = TPL image N).  The TPL header, not the ZMB,
stores the GX wrap and filter state, so it is read here and applied to the
Blender image nodes.

Pure Python + numpy (bundled with Blender).  The second half of the module
encodes images back to GX formats and rebuilds TPL files (texture manager).
"""
from __future__ import annotations

import os
import re
import struct
from dataclasses import dataclass, field
from typing import List, Optional

try:
    import numpy as np
except Exception:  # pragma: no cover - Blender always ships numpy
    np = None

TPL_MAGIC = b"\x00\x20\xaf\x30"

# GX texture formats: (block width, block height, bits per pixel)
_BLOCK = {
    0: (8, 8, 4),    # I4
    1: (8, 4, 8),    # I8
    2: (8, 4, 8),    # IA4
    3: (4, 4, 16),   # IA8
    4: (4, 4, 16),   # RGB565
    5: (4, 4, 16),   # RGB5A3
    6: (4, 4, 32),   # RGBA8
    8: (8, 8, 4),    # C4
    9: (8, 4, 8),    # C8
    10: (4, 4, 16),  # C14X2
    14: (8, 8, 4),   # CMPR
}

GX_CLAMP, GX_REPEAT, GX_MIRROR = 0, 1, 2


@dataclass
class TplImage:
    index: int
    width: int
    height: int
    fmt: int
    wrap_s: int
    wrap_t: int
    min_filter: int
    mag_filter: int
    data_offset: int
    palette_format: int = -1
    palette_offset: int = 0
    palette_count: int = 0
    lod_bias: float = 0.0
    edge_lod: int = 0
    min_lod: int = 0
    max_lod: int = 0
    unpacked: int = 0

    @property
    def blender_extension(self) -> str:
        """Blender image-node extension that matches the GX wrap mode."""
        wrap = self.wrap_s if self.wrap_s == self.wrap_t else max(self.wrap_s, self.wrap_t)
        if wrap == GX_MIRROR:
            return "MIRROR"
        if wrap == GX_REPEAT:
            return "REPEAT"
        return "EXTEND"

    @property
    def blender_interpolation(self) -> str:
        return "Closest" if self.mag_filter == 0 else "Linear"


@dataclass
class TplFile:
    path: str
    images: List[TplImage] = field(default_factory=list)
    raw: bytes = b""


def parse(path: str) -> Optional[TplFile]:
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError:
        return None
    return parse_bytes(data, path)


def parse_bytes(data: bytes, path: str = "<memory>") -> Optional[TplFile]:
    if data[:4] != TPL_MAGIC or len(data) < 12:
        return None
    count, table = struct.unpack_from(">II", data, 4)
    if count > 4096 or table + count * 8 > len(data):
        return None
    tpl = TplFile(path=path, raw=data)
    for i in range(count):
        image_header, palette_header = struct.unpack_from(">II", data, table + i * 8)
        if image_header + 0x24 > len(data):
            return None
        height, width, fmt, offset, wrap_s, wrap_t, min_f, mag_f = struct.unpack_from(
            ">HHIIIIII", data, image_header)
        image = TplImage(i, width, height, fmt, wrap_s, wrap_t, min_f, mag_f, offset)
        image.lod_bias = struct.unpack_from(">f", data, image_header + 0x1C)[0]
        (image.edge_lod, image.min_lod, image.max_lod,
         image.unpacked) = data[image_header + 0x20:image_header + 0x24]
        if palette_header and palette_header + 12 <= len(data):
            p_count, _unpacked, _pad, p_fmt, p_off = struct.unpack_from(">HBBII", data, palette_header)
            image.palette_count = p_count
            image.palette_format = p_fmt
            image.palette_offset = p_off
        tpl.images.append(image)
    return tpl


def _image_size(image: TplImage) -> int:
    bw, bh, bpp = _BLOCK.get(image.fmt, (4, 4, 32))
    blocks_x = (image.width + bw - 1) // bw
    blocks_y = (image.height + bh - 1) // bh
    return blocks_x * blocks_y * bw * bh * bpp // 8


def _untile(values, image: TplImage):
    """Rearrange per-pixel values stored in GX block order into (H, W, ...)."""
    bw, bh, _bpp = _BLOCK[image.fmt]
    bx = (image.width + bw - 1) // bw
    by = (image.height + bh - 1) // bh
    tail = values.shape[1:]
    values = values[:bx * by * bw * bh].reshape((by, bx, bh, bw) + tail)
    values = values.swapaxes(1, 2).reshape((by * bh, bx * bw) + tail)
    return values[:image.height, :image.width]


def _rgb565(v):
    r = ((v >> 11) & 0x1F).astype(np.uint16)
    g = ((v >> 5) & 0x3F).astype(np.uint16)
    b = (v & 0x1F).astype(np.uint16)
    out = np.empty(v.shape + (4,), np.uint8)
    out[..., 0] = (r << 3) | (r >> 2)
    out[..., 1] = (g << 2) | (g >> 4)
    out[..., 2] = (b << 3) | (b >> 2)
    out[..., 3] = 255
    return out


def _rgb5a3(v):
    out = np.empty(v.shape + (4,), np.uint8)
    opaque = (v & 0x8000) != 0
    r5 = (v >> 10) & 0x1F
    g5 = (v >> 5) & 0x1F
    b5 = v & 0x1F
    r4 = (v >> 8) & 0x0F
    g4 = (v >> 4) & 0x0F
    b4 = v & 0x0F
    a3 = (v >> 12) & 0x07
    out[..., 0] = np.where(opaque, (r5 << 3) | (r5 >> 2), r4 * 17)
    out[..., 1] = np.where(opaque, (g5 << 3) | (g5 >> 2), g4 * 17)
    out[..., 2] = np.where(opaque, (b5 << 3) | (b5 >> 2), b4 * 17)
    out[..., 3] = np.where(opaque, 255, (a3 << 5) | (a3 << 2) | (a3 >> 1))
    return out


def _ia8(v):
    out = np.empty(v.shape + (4,), np.uint8)
    i = (v & 0xFF).astype(np.uint8)
    out[..., 0] = i
    out[..., 1] = i
    out[..., 2] = i
    out[..., 3] = (v >> 8).astype(np.uint8)
    return out


def _palette(tpl: TplFile, image: TplImage):
    if image.palette_count <= 0:
        return None
    raw = np.frombuffer(tpl.raw, dtype=">u2", count=image.palette_count,
                        offset=image.palette_offset).astype(np.uint32)
    if image.palette_format == 0:
        return _ia8(raw)
    if image.palette_format == 1:
        return _rgb565(raw)
    return _rgb5a3(raw)


def _decode_cmpr(buf, image: TplImage):
    w8 = (image.width + 7) // 8
    h8 = (image.height + 7) // 8
    blocks = np.frombuffer(buf, dtype=np.uint8, count=w8 * h8 * 32).reshape(h8, w8, 2, 2, 8)
    c0 = blocks[..., 0].astype(np.uint32) << 8 | blocks[..., 1]
    c1 = blocks[..., 2].astype(np.uint32) << 8 | blocks[..., 3]
    p0 = _rgb565(c0).astype(np.int32)
    p1 = _rgb565(c1).astype(np.int32)
    gt = (c0 > c1)[..., None]
    # GX hardware blends CMPR colours with 5/8 + 3/8 weights (as Dolphin
    # does), not the 2/3 + 1/3 of PC DXT1.  In 3-colour mode the fourth
    # entry is colour 1 with zero alpha.
    p2 = np.where(gt, (p0 * 5 + p1 * 3) >> 3, (p0 + p1 + 1) >> 1)
    p3 = np.where(gt, (p0 * 3 + p1 * 5) >> 3, p1)
    p3[..., 3] = np.where(gt[..., 0], 255, 0)
    p2[..., 3] = 255
    palette = np.stack([p0, p1, p2, p3], axis=-2).reshape(-1, 4, 4)   # (N, color, ch)
    bits = blocks[..., 4:8]                                  # (h8,w8,2,2,4 rows)
    shifts = np.array([6, 4, 2, 0], dtype=np.uint8)
    idx = ((bits[..., None] >> shifts) & 3).reshape(-1, 16).astype(np.int64)
    pix = palette[np.arange(palette.shape[0])[:, None], idx]          # (N, 16, 4)
    # (h8, w8, sy, sx, row, col, ch) -> (h8, sy, row, w8, sx, col, ch)
    pix = pix.reshape(h8, w8, 2, 2, 4, 4, 4).transpose(0, 2, 4, 1, 3, 5, 6)
    pix = pix.reshape(h8 * 8, w8 * 8, 4)
    return pix[:image.height, :image.width].astype(np.uint8)


def decode_rgba(tpl: TplFile, image: TplImage):
    """Return an (H, W, 4) uint8 array in top-down row order, or None."""
    if np is None or image.fmt not in _BLOCK:
        return None
    size = _image_size(image)
    if image.data_offset + size > len(tpl.raw):
        return None
    buf = tpl.raw[image.data_offset:image.data_offset + size]
    fmt = image.fmt
    if fmt == 14:
        return _decode_cmpr(buf, image)
    if fmt == 6:
        bw, bh = 4, 4
        bx = (image.width + 3) // 4
        by = (image.height + 3) // 4
        blk = np.frombuffer(buf, np.uint8).reshape(by * bx, 2, 16, 2)
        vals = np.empty((by * bx, 16, 4), np.uint8)
        vals[..., 3] = blk[:, 0, :, 0]
        vals[..., 0] = blk[:, 0, :, 1]
        vals[..., 1] = blk[:, 1, :, 0]
        vals[..., 2] = blk[:, 1, :, 1]
        return _untile(vals.reshape(-1, 4), image)
    if fmt in (0, 8):
        b = np.frombuffer(buf, np.uint8)
        vals = np.empty(b.size * 2, np.uint8)
        vals[0::2] = b >> 4
        vals[1::2] = b & 0x0F
    elif fmt in (1, 2, 9):
        vals = np.frombuffer(buf, np.uint8)
    else:
        vals = np.frombuffer(buf, ">u2").astype(np.uint32)
    if fmt == 0:
        i = (vals * 17).astype(np.uint8)
        rgba = np.stack([i, i, i, i], -1)
    elif fmt == 1:
        rgba = np.stack([vals, vals, vals, vals], -1).astype(np.uint8)
    elif fmt == 2:
        i = ((vals & 0x0F) * 17).astype(np.uint8)
        a = ((vals >> 4) * 17).astype(np.uint8)
        rgba = np.stack([i, i, i, a], -1)
    elif fmt == 3:
        rgba = _ia8(vals)
    elif fmt == 4:
        rgba = _rgb565(vals)
    elif fmt == 5:
        rgba = _rgb5a3(vals)
    else:  # palette formats
        palette = _palette(tpl, image)
        if palette is None:
            return None
        indices = vals & 0x3FFF if fmt == 10 else vals
        indices = np.minimum(indices.astype(np.int64), len(palette) - 1)
        rgba = palette[indices]
    return _untile(rgba, image)


def find_for_zmb(zmb_path: str, slot_count: int, explicit: str = "") -> Optional[str]:
    """Locate the TPL that holds a ZMB block's texture objects.

    Order: explicit path; same stem; next numbered block (the extracted
    resource order is zmb N followed by its tpl N+1); otherwise the single
    TPL in the folder whose image count matches the declared slot count.
    Returns None when the match is ambiguous rather than guessing.
    """
    if explicit:
        return explicit if os.path.isfile(explicit) else None
    folder = os.path.dirname(os.path.abspath(zmb_path))
    stem = os.path.splitext(os.path.basename(zmb_path))[0]
    candidates = []
    same = os.path.join(folder, stem + ".tpl")
    if os.path.isfile(same):
        candidates.append(same)
    match = re.match(r"^(\d+)", stem)
    if match:
        digits = match.group(1)
        nxt = os.path.join(folder, f"{int(digits) + 1:0{len(digits)}d}.tpl")
        if os.path.isfile(nxt):
            candidates.append(nxt)
    for path in candidates:
        tpl = parse(path)
        if tpl is not None and len(tpl.images) >= max(1, slot_count):
            return path
    if slot_count <= 0:
        return None
    try:
        names = [n for n in os.listdir(folder) if n.lower().endswith(".tpl")]
    except OSError:
        return None
    exact = []
    for name in sorted(names):
        tpl = parse(os.path.join(folder, name))
        if tpl is not None and len(tpl.images) == slot_count:
            exact.append(tpl)
    if not exact:
        return None
    # Several matches are only acceptable when they are the same file content
    # (extracted copies); otherwise the choice would be a guess.
    if all(t.raw == exact[0].raw for t in exact[1:]):
        return exact[0].path
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Encoding (texture manager)
# ─────────────────────────────────────────────────────────────────────────────

FORMAT_NAMES = {0: "I4", 1: "I8", 2: "IA4", 3: "IA8", 4: "RGB565", 5: "RGB5A3",
                6: "RGBA8", 8: "C4", 9: "C8", 10: "C14X2", 14: "CMPR"}
ENCODABLE = (0, 1, 2, 3, 4, 5, 6, 14)
GX_LINEAR, GX_LIN_MIP_LIN = 1, 5


def _level_size(width: int, height: int, fmt: int) -> int:
    bw, bh, bpp = _BLOCK.get(fmt, (4, 4, 32))
    return ((width + bw - 1) // bw) * ((height + bh - 1) // bh) * bw * bh * bpp // 8


def data_size(image: TplImage) -> int:
    """Bytes of pixel data including every mip level."""
    return sum(_level_size(max(1, image.width >> lvl), max(1, image.height >> lvl), image.fmt)
               for lvl in range(image.max_lod + 1))


def _tile(values, fmt: int):
    """(H, W, C) -> (N, C) in GX block order (inverse of _untile)."""
    bw, bh, _bpp = _BLOCK[fmt]
    h, w = values.shape[:2]
    by, bx = (h + bh - 1) // bh, (w + bw - 1) // bw
    pad = np.pad(values, ((0, by * bh - h), (0, bx * bw - w), (0, 0)), mode="edge")
    return pad.reshape(by, bh, bx, bw, -1).swapaxes(1, 2).reshape(-1, values.shape[-1])


def _q(channel, bits):
    top = (1 << bits) - 1
    return ((channel.astype(np.uint32) * top + 127) // 255).astype(np.uint32)


def _intensity(rgba):
    rgb = rgba[..., :3].astype(np.uint32)
    return ((rgb[..., 0] * 77 + rgb[..., 1] * 150 + rgb[..., 2] * 29 + 128) >> 8).astype(np.uint8)


def _to565(rgb):
    return (_q(rgb[..., 0], 5) << 11) | (_q(rgb[..., 1], 6) << 5) | _q(rgb[..., 2], 5)


def _encode_rgb5a3(rgba):
    r, g, b, a = (rgba[..., i] for i in range(4))
    opaque = a >= 0xF0
    v_op = 0x8000 | (_q(r, 5) << 10) | (_q(g, 5) << 5) | _q(b, 5)
    v_tr = (_q(a, 3) << 12) | (_q(r, 4) << 8) | (_q(g, 4) << 4) | _q(b, 4)
    return np.where(opaque, v_op, v_tr).astype(np.uint32)


def _encode_cmpr(rgba):
    h, w = rgba.shape[:2]
    h8, w8 = (h + 7) // 8, (w + 7) // 8
    pad = np.pad(rgba, ((0, h8 * 8 - h), (0, w8 * 8 - w), (0, 0)), mode="edge")
    # (h8, sy, row, w8, sx, col, ch) -> (h8, w8, sy, sx, 16, ch)
    blocks = pad.reshape(h8, 2, 4, w8, 2, 4, 4).transpose(0, 3, 1, 4, 2, 5, 6)
    blocks = blocks.reshape(-1, 16, 4).astype(np.float32)
    n = blocks.shape[0]
    clear = blocks[..., 3] < 128                        # (N, 16)
    weight = (~clear).astype(np.float32)[..., None]
    count = np.maximum(weight.sum(axis=1), 1.0)
    rgb = blocks[..., :3]
    mean = (rgb * weight).sum(axis=1) / count           # (N, 3)
    centred = (rgb - mean[:, None]) * weight
    cov = np.einsum("nki,nkj->nij", centred, centred)
    axis = np.ones((n, 3), np.float32)
    for _ in range(4):
        axis = np.einsum("nij,nj->ni", cov, axis)
        axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-6)
    proj = np.einsum("nki,ni->nk", rgb - mean[:, None], axis)
    big = np.where(clear, -1e9, proj)
    small = np.where(clear, 1e9, proj)
    hi = rgb[np.arange(n), big.argmax(axis=1)]
    lo = rgb[np.arange(n), small.argmin(axis=1)]
    c_hi = _to565(np.clip(hi, 0, 255))
    c_lo = _to565(np.clip(lo, 0, 255))
    any_clear = clear.any(axis=1)
    all_clear = clear.all(axis=1)
    # 4-colour blocks need c0 > c1; 3-colour (alpha) blocks need c0 <= c1.
    c0 = np.where(any_clear, np.minimum(c_hi, c_lo), np.maximum(c_hi, c_lo))
    c1 = np.where(any_clear, np.maximum(c_hi, c_lo), np.minimum(c_hi, c_lo))
    c0 = np.where(all_clear, 0, c0).astype(np.uint32)
    c1 = np.where(all_clear, 0, c1).astype(np.uint32)
    p0 = _rgb565(c0).astype(np.int32)[..., :3]
    p1 = _rgb565(c1).astype(np.int32)[..., :3]
    four = (c0 > c1)[:, None]
    p2 = np.where(four, (p0 * 5 + p1 * 3) >> 3, (p0 + p1 + 1) >> 1)
    p3 = np.where(four, (p0 * 3 + p1 * 5) >> 3, p1)
    palette = np.stack([p0, p1, p2, p3], axis=1).astype(np.float32)   # (N, 4, 3)
    dist = ((rgb[:, :, None, :] - palette[:, None, :, :]) ** 2).sum(axis=-1)  # (N,16,4)
    # In 3-colour mode index 3 is transparent: never use it for opaque pixels.
    dist[..., 3] = np.where(four, dist[..., 3], np.inf)
    idx = dist.argmin(axis=-1).astype(np.uint32)
    idx = np.where(clear & ~four, 3, idx)
    # Equal endpoints in a fully opaque block decode as 3-colour mode, where
    # index 3 would be transparent; colour 0 is identical there anyway.
    idx = np.where((~any_clear & (c0 == c1))[:, None], 0, idx)
    rows = idx.reshape(n, 4, 4)
    packed = (rows[..., 0] << 6) | (rows[..., 1] << 4) | (rows[..., 2] << 2) | rows[..., 3]
    out = np.empty((n, 8), np.uint8)
    out[:, 0] = c0 >> 8
    out[:, 1] = c0 & 0xFF
    out[:, 2] = c1 >> 8
    out[:, 3] = c1 & 0xFF
    out[:, 4:8] = packed
    return out.tobytes()


def encode_level(rgba, fmt: int) -> bytes:
    """Encode one (H, W, 4) uint8 top-down RGBA image."""
    if np is None:
        raise RuntimeError("numpy is required to encode TPL textures")
    rgba = np.ascontiguousarray(rgba, dtype=np.uint8)
    if fmt == 14:
        return _encode_cmpr(rgba)
    if fmt == 6:
        t = _tile(rgba, 6).reshape(-1, 16, 4)
        out = np.empty((t.shape[0], 2, 16, 2), np.uint8)
        out[:, 0, :, 0] = t[..., 3]
        out[:, 0, :, 1] = t[..., 0]
        out[:, 1, :, 0] = t[..., 1]
        out[:, 1, :, 1] = t[..., 2]
        return out.tobytes()
    if fmt in (0, 1, 2, 3):
        i = _intensity(rgba)
        a = rgba[..., 3]
        t = _tile(np.stack([i, a], -1), fmt)
        i, a = t[:, 0].astype(np.uint32), t[:, 1].astype(np.uint32)
        if fmt == 0:
            v = _q(i, 4)
            return ((v[0::2] << 4) | v[1::2]).astype(np.uint8).tobytes()
        if fmt == 1:
            return i.astype(np.uint8).tobytes()
        if fmt == 2:
            return ((_q(a, 4) << 4) | _q(i, 4)).astype(np.uint8).tobytes()
        return ((a << 8) | i).astype(">u2").tobytes()
    t = _tile(rgba, fmt)
    if fmt == 4:
        return _to565(t).astype(">u2").tobytes()
    if fmt == 5:
        return _encode_rgb5a3(t).astype(">u2").tobytes()
    raise ValueError(f"cannot encode GX format {FORMAT_NAMES.get(fmt, fmt)}")


def _downsample(rgba):
    h, w = rgba.shape[:2]
    src = rgba.astype(np.uint32)
    if h > 1:
        src = src[0:(h // 2) * 2:2] + src[1:(h // 2) * 2:2]
    else:
        src = src * 2
    if w > 1:
        src = src[:, 0:(w // 2) * 2:2] + src[:, 1:(w // 2) * 2:2]
    else:
        src = src * 2
    return ((src + 2) // 4).astype(np.uint8)


def encode_image(rgba, fmt: int, mip_levels: int = 1) -> bytes:
    out = bytearray()
    level = np.ascontiguousarray(rgba, dtype=np.uint8)
    for lvl in range(max(1, mip_levels)):
        if lvl:
            level = _downsample(level)
        out += encode_level(level, fmt)
    return bytes(out)


def suggest_format(rgba) -> int:
    """CMPR for opaque or 1-bit alpha, RGB5A3 for soft alpha (as the games do)."""
    a = rgba[..., 3]
    soft = np.count_nonzero((a > 8) & (a < 247))
    return 5 if soft > a.size * 0.002 else 14


# ─────────────────────────────────────────────────────────────────────────────
# TPL rebuild
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TplEntry:
    width: int
    height: int
    fmt: int
    data: bytes
    wrap_s: int = GX_REPEAT
    wrap_t: int = GX_REPEAT
    min_filter: int = GX_LINEAR
    mag_filter: int = GX_LINEAR
    lod_bias: float = 0.0
    edge_lod: int = 0
    min_lod: int = 0
    max_lod: int = 0
    unpacked: int = 0
    palette_format: int = -1
    palette_data: bytes = b""
    palette_count: int = 0
    palette_unpacked: int = 0


def entries_from(tpl: TplFile) -> List[TplEntry]:
    """Copy every image of a parsed TPL verbatim (data, mips, palette)."""
    out = []
    for image in tpl.images:
        size = data_size(image)
        entry = TplEntry(image.width, image.height, image.fmt,
                         tpl.raw[image.data_offset:image.data_offset + size],
                         image.wrap_s, image.wrap_t, image.min_filter, image.mag_filter,
                         image.lod_bias, image.edge_lod, image.min_lod, image.max_lod,
                         image.unpacked)
        if image.palette_count:
            entry.palette_format = image.palette_format
            entry.palette_count = image.palette_count
            entry.palette_data = tpl.raw[image.palette_offset:
                                         image.palette_offset + image.palette_count * 2]
        out.append(entry)
    return out


def make_entry(rgba, fmt: int, like: Optional[TplEntry] = None,
               mipmaps: Optional[bool] = None) -> TplEntry:
    """Encode an RGBA image as a new TPL entry, copying sampler state from
    `like` (the image it replaces) when given."""
    h, w = rgba.shape[:2]
    if w > 1024 or h > 1024:
        raise ValueError(f"{w}x{h} is larger than the GX limit of 1024x1024")
    if fmt not in ENCODABLE:
        fmt = 5
    if mipmaps is None:
        mipmaps = like is not None and like.max_lod > 0
    wanted = (like.max_lod + 1) if (like is not None and like.max_lod > 0) else 4
    levels = 1
    if mipmaps:
        while levels < wanted and (w >> levels) >= 1 and (h >> levels) >= 1:
            levels += 1
    entry = TplEntry(w, h, fmt, encode_image(rgba, fmt, levels))
    if like is not None:
        entry.wrap_s, entry.wrap_t = like.wrap_s, like.wrap_t
        entry.mag_filter, entry.lod_bias = like.mag_filter, like.lod_bias
        entry.min_filter = like.min_filter
    entry.max_lod = levels - 1
    if levels > 1:
        entry.min_filter = GX_LIN_MIP_LIN
    elif entry.min_filter > GX_LINEAR:
        entry.min_filter = GX_LINEAR
    return entry


def build_tpl(entries: List[TplEntry]) -> bytes:
    count = len(entries)
    table = 0x0C
    headers = table + count * 8
    pal_headers = headers + count * 0x24
    n_pal = sum(1 for e in entries if e.palette_count)
    cursor = pal_headers + n_pal * 0x0C
    cursor = (cursor + 0x1F) & ~0x1F
    layout = []
    for e in entries:
        pal_off = 0
        if e.palette_count:
            pal_off = cursor
            cursor = (cursor + len(e.palette_data) + 0x1F) & ~0x1F
        data_off = cursor
        cursor = (cursor + len(e.data) + 0x1F) & ~0x1F
        layout.append((pal_off, data_off))
    out = bytearray(cursor)
    out[0:4] = TPL_MAGIC
    struct.pack_into(">II", out, 4, count, table)
    pal_slot = pal_headers
    for i, (e, (pal_off, data_off)) in enumerate(zip(entries, layout)):
        ih = headers + i * 0x24
        ph = 0
        if e.palette_count:
            ph = pal_slot
            pal_slot += 0x0C
            struct.pack_into(">HBBII", out, ph, e.palette_count, e.palette_unpacked, 0,
                             e.palette_format, pal_off)
            out[pal_off:pal_off + len(e.palette_data)] = e.palette_data
        struct.pack_into(">II", out, table + i * 8, ih, ph)
        struct.pack_into(">HHIIIIIIf", out, ih, e.height, e.width, e.fmt, data_off,
                         e.wrap_s, e.wrap_t, e.min_filter, e.mag_filter, e.lod_bias)
        out[ih + 0x20:ih + 0x24] = bytes((e.edge_lod, e.min_lod, e.max_lod, e.unpacked))
        out[data_off:data_off + len(e.data)] = e.data
    return bytes(out)

