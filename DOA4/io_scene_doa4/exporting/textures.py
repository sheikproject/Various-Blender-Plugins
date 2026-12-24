"""Encoding images to the game's texture formats and adding them to the file."""

import os
import struct

import numpy as np

from ..formats.resources import _align, _append_aligned, _find_model_bases
from ..formats.untile import _tile360_chunks
from ..materials.nodes import FORMAT_INFO


def _xbox_swap(data, texel_pitch):
    """Byte order between Xbox 360 tiled texture data and DDS order (its own
    inverse) - the same swap untilechunk() does."""
    a = np.frombuffer(bytes(data), dtype=np.uint8)
    if texel_pitch == 4:
        return a.reshape(-1, 4)[:, ::-1].tobytes()
    if texel_pitch == 1:
        return a.tobytes()
    return a.reshape(-1, 2)[:, ::-1].tobytes()


def _dxt_blocks(rgba):
    H, W, _ = rgba.shape
    return (rgba.reshape(H // 4, 4, W // 4, 4, 4).transpose(0, 2, 1, 3, 4)
            .reshape(-1, 16, 4))


def _to565(c):
    q = np.clip(np.rint(c * [31, 63, 31]), 0, [31, 63, 31]).astype(np.uint32)
    return (q[..., 0] << 11) | (q[..., 1] << 5) | q[..., 2]


def _from565(v):
    v = v.astype(np.uint32)
    return np.stack([((v >> 11) & 31) / 31.0, ((v >> 5) & 63) / 63.0, (v & 31) / 31.0], -1)


def _dxt_color_blocks(rgb, holes=None):
    """rgb (N, 16, 3) -> (N, 8) uint8 DXT colour blocks, endpoints along each
    block's principal axis. holes (N, 16) selects DXT1's 3-colour mode with
    those texels transparent."""
    N = rgb.shape[0]
    mean = rgb.mean(1, keepdims=True)
    d = rgb - mean
    cov = np.einsum('nki,nkj->nij', d, d)
    # The exact main axis (power iteration from grey is slow to find it when
    # red and green run opposite ways, as in normal maps)
    axis = np.linalg.eigh(cov)[1][:, :, 2] if N else np.zeros((0, 3))
    axis = np.where(axis.sum(1, keepdims=True) < 0, -axis, axis)
    t = np.einsum('nki,ni->nk', d, axis)
    c0 = _to565(np.clip(mean[:, 0] + axis * t.max(1, keepdims=True), 0, 1))
    c1 = _to565(np.clip(mean[:, 0] + axis * t.min(1, keepdims=True), 0, 1))
    four = holes is None
    if four:  # 4-colour mode needs c0 > c1
        c0, c1 = np.maximum(c0, c1), np.minimum(c0, c1)
        e0, e1 = _from565(c0), _from565(c1)
        pal = np.stack([e0, e1, (2 * e0 + e1) / 3, (e0 + 2 * e1) / 3], 1)
    else:  # 3-colour + transparent mode needs c0 <= c1
        c0, c1 = np.minimum(c0, c1), np.maximum(c0, c1)
        e0, e1 = _from565(c0), _from565(c1)
        pal = np.stack([e0, e1, (e0 + e1) / 2, np.zeros_like(e0)], 1)
    dist = ((rgb[:, :, None, :] - pal[:, None, :, :]) ** 2).sum(-1)
    if four:
        idx = dist.argmin(-1).astype(np.uint32)
        # Two rounds of least-squares end colours, kept where better
        for _ in range(2 if N else 0):
            w = np.array([1.0, 0.0, 2 / 3, 1 / 3])[idx]
            aa, bb, ab = (w * w).sum(1), ((1 - w) ** 2).sum(1), (w * (1 - w)).sum(1)
            det = aa * bb - ab * ab
            ax = np.einsum('nk,nki->ni', w, rgb)
            bx = np.einsum('nk,nki->ni', 1 - w, rgb)
            dd = np.where(np.abs(det) < 1e-9, 1.0, det)[:, None]
            n0 = _to565(np.clip((bb[:, None] * ax - ab[:, None] * bx) / dd, 0, 1))
            n1 = _to565(np.clip((aa[:, None] * bx - ab[:, None] * ax) / dd, 0, 1))
            n0, n1 = np.maximum(n0, n1), np.minimum(n0, n1)
            f0, f1 = _from565(n0), _from565(n1)
            p2 = np.stack([f0, f1, (2 * f0 + f1) / 3, (f0 + 2 * f1) / 3], 1)
            d2 = ((rgb[:, :, None, :] - p2[:, None, :, :]) ** 2).sum(-1)
            better = (np.abs(det) >= 1e-9) & (d2.min(-1).sum(1) < dist.min(-1).sum(1))
            if not better.any():
                break
            c0, c1 = np.where(better, n0, c0), np.where(better, n1, c1)
            dist = np.where(better[:, None, None], d2, dist)
            idx = dist.argmin(-1).astype(np.uint32)
        idx[c0 == c1] = 0
    else:
        dist[:, :, 3] = np.inf
        idx = dist.argmin(-1).astype(np.uint32)
        idx[holes] = 3
    bits = (idx << (2 * np.arange(16, dtype=np.uint32))).sum(1).astype(np.uint32)
    out = np.zeros((N, 8), np.uint8)
    out[:, 0] = c0 & 0xFF
    out[:, 1] = c0 >> 8
    out[:, 2] = c1 & 0xFF
    out[:, 3] = c1 >> 8
    for k in range(4):
        out[:, 4 + k] = (bits >> (8 * k)) & 0xFF
    return out


def _dxt5_alpha_blocks(a):
    """a (N, 16) -> (N, 8) DXT5 alpha blocks (8-value mode, a0 > a1)."""
    N = a.shape[0]
    a0 = np.clip(np.rint(a.max(1) * 255), 0, 255).astype(np.int64)
    a1 = np.clip(np.rint(a.min(1) * 255), 0, 255).astype(np.int64)
    flat = a0 == a1
    a1 = np.where(flat & (a0 == 255), 254, a1)
    a0 = np.where(flat & (a0 < 255), a0 + 1, a0)
    w = np.arange(8)
    pal = np.where(w == 0, a0[:, None], np.where(
        w == 1, a1[:, None], ((8 - w) * a0[:, None] + (w - 1) * a1[:, None]) / 7.0))
    idx = np.abs(a[:, :, None] * 255 - pal[:, None, :]).argmin(-1).astype(np.uint64)
    bits = (idx << (3 * np.arange(16, dtype=np.uint64))).sum(1)
    out = np.zeros((N, 8), np.uint8)
    out[:, 0] = a0
    out[:, 1] = a1
    for k in range(6):
        out[:, 2 + k] = ((bits >> np.uint64(8 * k)) & np.uint64(0xFF)).astype(np.uint8)
    return out


# descriptor word +0x1C of a normal texture written by _dxt5_normal_blocks: r from alpha, g from
# green, b from blue, a = 0 (no parallax). 0xD10 is the plain order; the game's 8888 ones have 0xC14
_NORMAL_SWIZZLE = 0x1116


def _repair_normals(rgba, notes=None):
    """A normal map as the game needs it. Shader 0x34 uses the texel
    as it is (no normalise), so its length goes into the shine: black texels
    (RGB lost under alpha 0) flash white, uneven lengths show as squares.
    Texels that point backwards are filled from around them, the steps a DXT
    source has at its 4 x 4 block edges are smoothed, every normal gets length
    1. rgba (H, W, 4) 0..1 -> the same shape."""
    v = np.asarray(rgba[..., :3], dtype=np.float32) * 2.0 - 1.0
    ln = np.linalg.norm(v, axis=-1)
    bad = v[..., 2] < 0.05
    holes = int(bad.sum())
    if holes == bad.size:
        return rgba
    if holes:
        grow = bad
        for _ in range(3):      # the darkened rim of a hole
            g = np.pad(grow, 1, mode='wrap')
            near = g[2:, 1:-1] | g[:-2, 1:-1] | g[1:-1, 2:] | g[1:-1, :-2]
            grow = grow | (near & (np.abs(ln - 1.0) > 0.08))
        bad = grow
    v /= np.maximum(ln, 1e-6)[..., None]
    if holes:
        w = (~bad).astype(np.float32)
        levels = [(v * w[..., None], w)]
        while max(levels[-1][1].shape) > 1:
            a, b = levels[-1]
            a = np.pad(a, ((0, a.shape[0] & 1), (0, a.shape[1] & 1), (0, 0)))
            b = np.pad(b, ((0, b.shape[0] & 1), (0, b.shape[1] & 1)))
            levels.append((a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2],
                           b[::2, ::2] + b[1::2, ::2] + b[::2, 1::2] + b[1::2, 1::2]))
        f = levels[-1][0] / np.maximum(levels[-1][1], 1e-6)[..., None]
        for a, b in levels[-2::-1]:
            up = f.repeat(2, 0).repeat(2, 1)[:b.shape[0], :b.shape[1]]
            f = np.where(b[..., None] > 0, a / np.maximum(b, 1e-6)[..., None], up)
        v = f
    blocky = 0.0
    if min(v.shape[:2]) >= 16:
        st = [float(np.abs(np.diff(v[..., :2], axis=1))[:, k::4].mean()) for k in range(4)]
        blocky = st[3] / max(1e-6, sum(st[:3]) / 3.0)
    if blocky > 1.25:           # a DXT source: every 4th step stands out
        for ax in (1, 0):
            q = np.moveaxis(v, ax, 0).copy()
            n = q.shape[0] // 4
            e = np.arange(1, n) * 4
            p2, p1, p0, q0, q1, q2 = (q[e + k] for k in (-3, -2, -1, 0, 1, 2))
            d = q0 - p0 - ((p0 - p1) + (q1 - q0)) * 0.5      # the step minus the slope around it
            m = np.linalg.norm(d, axis=-1, keepdims=True)
            d = d * np.clip((0.40 - m) / 0.20, 0.0, 1.0)     # real edges stay
            for k, s in ((-2, 0.17), (-1, 0.33), (0, -0.33), (1, -0.17)):
                q[e + k] += d * s
            v = np.moveaxis(q, 0, ax)
    v = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)
    if notes is not None:
        notes.append((holes, blocky))
    out = np.array(rgba, dtype=np.float64)
    out[..., :3] = v * 0.5 + 0.5
    return out


def _dxt5_normal_blocks(rgb):
    """_dxt5_normal_part on a few threads (numpy works outside Python's lock);
    equal blocks are encoded once. Same bytes, 4mod's big maps in less time."""
    from concurrent.futures import ThreadPoolExecutor
    rgb = np.ascontiguousarray(rgb)
    rows = rgb.reshape(len(rgb), -1)
    one, back = np.unique(rows.view(np.dtype((np.void, rows.dtype.itemsize * rows.shape[1]))).ravel(),
                          return_index=True, return_inverse=True)[1:]
    rgb = rgb[one]
    parts = [rgb[i:i + 4096] for i in range(0, len(rgb), 4096)]
    with ThreadPoolExecutor(max(1, min(6, (os.cpu_count() or 2) // 2))) as ex:
        return np.concatenate(list(ex.map(_dxt5_normal_part, parts)))[np.ravel(back)]


def _dxt5_normal_part(rgb):
    """v3.90.22: (N, 16, 3) normals -> (N, 16) DXT5 bytes with X in the alpha
    block (8 steps of 8 bits), Y in green and Z in red + blue; the texture
    descriptor puts them back in place (_NORMAL_SWIZZLE). The end colours are
    searched for the direction and the length (counts 16 times): the shader
    does not normalise, so a length error shows as a bright or dark square."""
    first_a = _dxt5_alpha_blocks(rgb[:, :, 0])
    out = np.empty((len(rgb), 16), np.uint8)
    out[:, :8] = first_a
    w4 = np.array([1.0, 0.0, 2 / 3, 1 / 3], dtype=np.float32)
    top = (63, 31)
    moves = [(0, a, 0, b) for a in range(-1, 2) for b in range(-1, 2) if a or b]
    moves += [(a, 0, b, 0) for a in range(-1, 2) for b in range(-1, 2) if a or b]
    for at in range(0, len(rgb), 16384):
        r = (rgb[at:at + 16384] * 2.0 - 1.0).astype(np.float32)
        ab = first_a[at:at + 16384].astype(np.int64)
        a0, a1 = ab[:, 0:1], ab[:, 1:2]
        k8 = np.arange(8)
        pal_x = np.where(k8 == 0, a0, np.where(k8 == 1, a1, ((8 - k8) * a0 + (k8 - 1) * a1) / 7.0))
        bits = sum(ab[:, 2 + k] << (8 * k) for k in range(6))
        xi = (bits[:, None] >> (3 * np.arange(16))) & 7
        x = (np.take_along_axis(pal_x, xi, 1) / 127.5 - 1.0).astype(np.float32)
        y, z = r[:, :, 1], r[:, :, 2]
        x2 = x * x
        xs = r[:, :, 0] * x - 1.0           # the part of (n . n' - 1) that X already gives
        # the line through the block's (y, z)
        lo, hi = y.min(1), y.max(1)
        zl = np.take_along_axis(z, y.argmin(1)[:, None], 1)[:, 0]
        zh = np.take_along_axis(z, y.argmax(1)[:, None], 1)[:, 0]
        q = lambda v, t: np.clip(np.rint((v * 0.5 + 0.5) * t), 0, t).astype(np.int16)
        e = np.stack([q(hi, 63), q(zh, 31), q(lo, 63), q(zl, 31)], 1)
        lim = np.array([63, 31, 63, 31], dtype=np.int16)

        def cost(t, rows, want_idx=False):
            f = t.astype(np.float32) / lim * 2 - 1
            py = f[:, 0:1] * w4 + f[:, 2:3] * (1 - w4)
            pz = f[:, 1:2] * w4 + f[:, 3:4] * (1 - w4)
            yy, zz, ss = y[rows], z[rows], xs[rows]
            d = (yy[:, :, None] - py[:, None]) ** 2 + (zz[:, :, None] - pz[:, None]) ** 2
            d += 16.0 * (ss[:, :, None] + yy[:, :, None] * py[:, None] + zz[:, :, None] * pz[:, None]) ** 2
            # Never longer than 1: the shine is a power of it (1.14 ** 15 = 7
            # times too bright) - cri01's skull had white dots on every sharp edge
            d += 400.0 * np.maximum(x2[rows][:, :, None] + (py * py + pz * pz)[:, None] - 1.01, 0.0) ** 2
            return d.argmin(-1) if want_idx else d.min(-1).sum(-1)

        act = np.arange(len(r))
        best = cost(e, act)
        for _round in range(8):
            hit = np.zeros(len(act), bool)
            for mv in moves:
                t = np.clip(e[act] + np.array(mv, dtype=np.int16), 0, lim)
                er = cost(t, act)
                ok = er < best[act] - 1e-6
                if ok.any():
                    e[act[ok]], best[act[ok]] = t[ok], er[ok]
                    hit |= ok
            act = act[hit]
            if not len(act):
                break
        c0 = e[:, 1].astype(np.int64) << 11 | e[:, 0].astype(np.int64) << 5 | e[:, 1]
        c1 = e[:, 3].astype(np.int64) << 11 | e[:, 2].astype(np.int64) << 5 | e[:, 3]
        swap = c0 < c1
        c0, c1 = np.where(swap, c1, c0), np.where(swap, c0, c1)
        e = np.where(swap[:, None], e[:, [2, 3, 0, 1]], e)
        idx = cost(e, np.arange(len(r)), True).astype(np.uint32)
        idx[c0 == c1] = 0
        bits = (idx << (2 * np.arange(16, dtype=np.uint32))).sum(1).astype(np.uint32)
        o = out[at:at + 16384]
        # Where it is still too long, the X step nearest to the right one that is not
        f = e.astype(np.float32) / lim * 2 - 1
        w_ = w4[idx]
        yz = (f[:, 0:1] * w_ + f[:, 2:3] * (1 - w_)) ** 2 + (f[:, 1:2] * w_ + f[:, 3:4] * (1 - w_)) ** 2
        bad = np.nonzero((x2 + yz > 1.02).any(1))[0]
        if len(bad):
            px = (pal_x[bad] / 127.5 - 1.0)[:, None, :]
            er = np.abs(px - r[bad, :, 0][:, :, None])
            er = er + 10.0 * np.maximum(px * px + yz[bad][:, :, None] - 1.02, 0.0)
            keep = x2[bad] + yz[bad] <= 1.02
            nx = np.where(keep, xi[bad], er.argmin(-1)).astype(np.int64)
            xb = (nx << (3 * np.arange(16))).sum(1)
            for k in range(6):
                o[bad, 2 + k] = (xb >> (8 * k)) & 0xFF
        for k, v in enumerate((c0 & 255, c0 >> 8, c1 & 255, c1 >> 8)):
            o[:, 8 + k] = v
        for k in range(4):
            o[:, 12 + k] = (bits >> (8 * k)) & 0xFF
    return out


def _unswizzle_normal_dds(path):
    """Rewrite a DDS made from a texture with _NORMAL_SWIZZLE as a plain
    uncompressed one, for Blender (a temp file; nothing of the game's)."""
    with open(path, "rb") as f:
        d = f.read()
    H, W = struct.unpack_from('<2L', d, 12)
    bw, bh = (W + 3) // 4, (H + 3) // 4
    b = np.frombuffer(d, np.uint8, bw * bh * 16, 128).reshape(-1, 16).astype(np.int64)
    k8 = np.arange(8)
    a0, a1 = b[:, 0:1], b[:, 1:2]
    pal = np.where(k8 == 0, a0, np.where(k8 == 1, a1, ((8 - k8) * a0 + (k8 - 1) * a1) / 7.0))
    bits = sum(b[:, 2 + k] << (8 * k) for k in range(6))
    x = np.take_along_axis(pal, (bits[:, None] >> (3 * np.arange(16))) & 7, 1)
    e0, e1 = _from565(b[:, 8] | b[:, 9] << 8), _from565(b[:, 10] | b[:, 11] << 8)
    cp = np.stack([e0, e1, (2 * e0 + e1) / 3, (e0 + 2 * e1) / 3], 1) * 255.0
    bits = sum(b[:, 12 + k] << (8 * k) for k in range(4))
    c = cp[np.arange(len(b))[:, None], (bits[:, None] >> (2 * np.arange(16))) & 3]
    px = np.stack([c[:, :, 2], c[:, :, 1], x, np.full_like(x, 255.0)], -1)      # B, G, R, A
    px = px.reshape(bh, bw, 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(bh * 4, bw * 4, 4)[:H, :W]
    h = list(struct.unpack_from('<32L', d, 0))
    h[5] = W * H * 4
    h[20:27] = [0x41, 0, 32, 0xFF0000, 0xFF00, 0xFF, 0xFF000000]
    with open(path, "wb") as f:
        f.write(struct.pack('<32L', *h))
        f.write(np.clip(np.rint(px), 0, 255).astype(np.uint8).tobytes())


def _encode_texture(rgba, fmt):
    """rgba (H, W, 4) float 0..1, top row first -> DDS-order bytes."""
    if fmt == 0x86:  # A8R8G8B8: B, G, R, A in memory
        q = np.clip(np.rint(rgba * 255), 0, 255).astype(np.uint8)
        return q[..., [2, 1, 0, 3]].tobytes()
    if fmt == 2:  # L8
        lum = rgba[..., :3] @ np.array([0.299, 0.587, 0.114])
        return np.clip(np.rint(lum * 255), 0, 255).astype(np.uint8).tobytes()
    b = _dxt_blocks(rgba)
    if fmt == 0x52:
        holes = b[:, :, 3] < 0.5
        out = _dxt_color_blocks(b[:, :, :3])
        has = holes.any(1)
        if has.any():
            out[has] = _dxt_color_blocks(b[has, :, :3], holes[has])
        return out.tobytes()
    if fmt == 0x53:
        a4 = np.clip(np.rint(b[:, :, 3] * 15), 0, 15).astype(np.uint64)
        bits = (a4 << (4 * np.arange(16, dtype=np.uint64))).sum(1)
        al = np.stack([((bits >> np.uint64(8 * k)) & np.uint64(0xFF)).astype(np.uint8)
                       for k in range(8)], 1)
        return np.concatenate([al, _dxt_color_blocks(b[:, :, :3])], 1).tobytes()
    if fmt == 0x54:
        return np.concatenate([_dxt5_alpha_blocks(b[:, :, 3]),
                               _dxt_color_blocks(b[:, :, :3])], 1).tobytes()
    raise ValueError("Texture format 0x%X (%s) can't be written yet" %
                     (fmt, FORMAT_INFO.get(fmt, ("?",))[0]))


_WRITABLE_TEXTURE_FORMATS = (2, 0x52, 0x53, 0x54, 0x86)


def _write_texture(raw, entry, rgba, region_end, normal=False):
    """Encode rgba (entry's own size) into the entry's format and tile it in
    place. Only the bytes Untile360() reads are written; padding stays."""
    fmt = entry['fmt']
    _name, pitch = FORMAT_INFO[fmt]
    fnc = 1 if fmt in (2, 0x86, 0x4A) else 4
    W, H = entry['width'], entry['height']
    tw, th = (W + fnc - 1) // fnc, (H + fnc - 1) // fnc
    # Pad to whole blocks by edge replication.
    ph, pw = th * fnc - H, tw * fnc - W
    if ph or pw:
        rgba = np.pad(rgba, ((0, ph), (0, pw), (0, 0)), mode='edge')
    if normal and fmt == 0x54:
        linear = _dxt5_normal_blocks(_dxt_blocks(rgba)[:, :, :3]).tobytes()
        struct.pack_into('>L', raw, entry['info'] + 0x28, _NORMAL_SWIZZLE)
    else:
        linear = _encode_texture(rgba, fmt)
    base = entry['start']
    pos = 0
    for off, size in _tile360_chunks(pitch, tw, th):
        if base + off + size > region_end:
            raise ValueError("Texture %d data would run past its region" % entry['resource'])
        raw[base + off:base + off + size] = _xbox_swap(linear[pos:pos + size], pitch)
        pos += size


def _linear_to_srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def _resample_matrix(n_out, n_in):
    """(n_out, n_in) weights: box average when shrinking, linear when
    growing."""
    m = np.zeros((n_out, n_in))
    if n_out <= n_in:
        edges = np.linspace(0, n_in, n_out + 1)
        for o in range(n_out):
            lo, hi = edges[o], edges[o + 1]
            for i in range(int(lo), min(n_in, int(np.ceil(hi)))):
                m[o, i] = min(hi, i + 1) - max(lo, i)
    else:
        pos = (np.arange(n_out) + 0.5) * n_in / n_out - 0.5
        i0 = np.clip(np.floor(pos).astype(int), 0, n_in - 1)
        i1 = np.clip(i0 + 1, 0, n_in - 1)
        f = np.clip(pos - i0, 0, 1)
        m[np.arange(n_out), i0] += 1 - f
        m[np.arange(n_out), i1] += f
    return m / m.sum(1, keepdims=True)


def _image_rgba(image, width, height, color=True):
    """Blender image resampled to width x height as float RGBA, top row
    first. Pixels are read from the image itself (image.copy() of a painted
    or generated image that was never saved comes back blank)."""
    w0, h0 = image.size
    px = np.empty(w0 * h0 * image.channels, dtype=np.float32)
    image.pixels.foreach_get(px)
    px = px.reshape(h0, w0, image.channels).astype(np.float64)
    if image.channels < 4:
        pad = [px[..., :1]] * (3 - image.channels) if image.channels < 3 else []
        px = np.concatenate([px] + pad + [np.ones((h0, w0, 1))], -1)[..., :4]
    if (w0, h0) != (width, height):
        px = np.einsum('oh,hwc->owc', _resample_matrix(height, h0), px)
        px = np.einsum('ow,hwc->hoc', _resample_matrix(width, w0), px)
    px = px[::-1]
    if color and image.is_float:
        px[..., :3] = _linear_to_srgb(px[..., :3])
    return np.clip(px, 0.0, 1.0)


def _upstream_image(socket, depth=0):
    """First image-texture image feeding a node socket (through any nodes)."""
    if socket is None or not socket.is_linked or depth > 8:
        return None
    for link in socket.links:
        node = link.from_node
        if node.type == 'TEX_IMAGE' and node.image is not None:
            if node.get('DOA_ROLE') in ('light', 'detail'):   # layered on top
                continue
            return node.image
        for inp in node.inputs:
            img = _upstream_image(inp, depth + 1)
            if img is not None:
                return img
    return None


def _normal_map_pixels(normal_socket, img, rgba):
    """The colour the scene's Normal Map node really gets - the
    image through Separate / Math / Combine Color nodes (kat: green flipped
    with 1 - G). rgba: the image's pixels (H, W, 4) in 0..1. Returns rgba
    or None when the chain has nodes it does not know."""
    if normal_socket is None or not normal_socket.is_linked:
        return None
    nm = normal_socket.links[0].from_node
    if nm.type != 'NORMAL_MAP':
        return None
    col = nm.inputs.get("Color")
    if col is None or not col.is_linked:
        return None
    chan = {"Red": 0, "Green": 1, "Blue": 2, "R": 0, "G": 1, "B": 2}

    def ev(sock, depth=0):
        if depth > 16:
            raise ValueError
        if not sock.is_linked:
            v = sock.default_value
            return float(v) if isinstance(v, float) else np.array(v[:3], dtype=np.float32)
        lk = sock.links[0]
        n, out = lk.from_node, lk.from_socket
        if n.type == 'TEX_IMAGE' and n.image is img:
            return rgba[..., :3] if out.name == "Color" else rgba[..., 3]
        if n.type in ('SEPARATE_COLOR', 'SEPRGB') and getattr(n, "mode", 'RGB') == 'RGB':
            c = ev(n.inputs[0], depth + 1)
            return c[..., chan[out.name]]
        if n.type in ('COMBINE_COLOR', 'COMBRGB') and getattr(n, "mode", 'RGB') == 'RGB':
            parts = [ev(n.inputs[i], depth + 1) for i in range(3)]
            shp = next((q.shape for q in parts if hasattr(q, "shape")), rgba.shape[:2])
            return np.stack([np.broadcast_to(q, shp) for q in parts], axis=-1)
        if n.type == 'MATH':
            a = ev(n.inputs[0], depth + 1)
            b = ev(n.inputs[1], depth + 1)
            op = n.operation
            r = {'ADD': lambda: a + b, 'SUBTRACT': lambda: a - b, 'MULTIPLY': lambda: a * b,
                 'DIVIDE': lambda: a / b if not np.isscalar(b) or b else a}.get(op)
            if r is None:
                raise ValueError
            r = r()
            return np.clip(r, 0.0, 1.0) if n.use_clamp else r
        raise ValueError
    try:
        c = ev(col)
    except Exception:
        return None
    if not hasattr(c, "shape") or c.shape[-1] != 3:
        return None
    out = rgba.copy()
    out[..., :3] = np.clip(c, 0.0, 1.0)
    return out


def _tx2d_descriptor(fmt, width, height):
    """40-byte TX2D descriptor exactly as the game's 264 sample textures:
    pitch word 0x80000002 | (row pitch / 32) << 22 with the row aligned to
    128 texels (DXT) or 32 (ARGB/L8); address word = pool offset | format;
    size word = (w-1) | (h-1) << 13; 0xd10 / 0xc14 endian word; last
    word 0x200 = dimension 2D (all 264 have it; v3.23.0 wrote 0 there,
    i.e. a 1D texture, which crashed the game on a real console)."""
    dxt = fmt in (0x52, 0x53, 0x54, 0x71)
    pitch = _align(width, 128 if dxt else 32) // 32
    return struct.pack('>10L', 0x30001, 0, 0xffff0000, 0xffff0000,
                       0x80000002 | (pitch << 22), fmt,
                       (width - 1) | ((height - 1) << 13),
                       0xd10 if dxt else 0xc14, 0, 0x200)


def _texture_data_size(fmt, width, height):
    """The room the game's own files give a texture without mips -
    its blocks padded to whole 32 x 32 tiles (2721 of 2721 shipped textures
    checked). The old size (the end of the tiled data) was short for 151 of
    them (thin / small ones: a 128 x 32 DXT1 got 0x1000, the game 0x2000),
    so the GPU read the rest from the next resource."""
    _name, pitch = FORMAT_INFO[fmt]
    fnc = 1 if fmt in (2, 0x86, 0x4A) else 4
    tw, th = (width + fnc - 1) // fnc, (height + fnc - 1) // fnc
    end = max(o + s for o, s in _tile360_chunks(pitch, tw, th))
    padded = _align(tw, 32) * _align(th, 32) * pitch
    return _align(max(end, padded), 0x1000)


def _add_textures(raw, xprbase, specs):
    """Add TX2D resources for [(fmt, width, height)], with zeroed pixel data
    appended to the pool. Returns their texture indices (texglobidx).

    The resource table is one contiguous run per type (USER, TX2D, VBUF,
    IBUF) and USER 0 is a directory of those runs: [7, USER count, TX2D
    count, TX2D start, VBUF count, VBUF start, IBUF count, IBUF start, 1,
    2, 3, 0x10] in all 7 sample files. New entries therefore go at the end
    of the TX2D run (their descriptors after the last TX2D descriptor), and
    the directory's TX2D count and the later runs' starts are updated.
    v3.23.0-3 appended them after the IBUFs without touching the directory,
    so the game's texture list ended before them and any material using a
    new texture read past it (the in-game crashes)."""
    n = len(specs)
    count = struct.unpack_from('>L', raw, xprbase)[0]
    entries = [list(struct.unpack_from('>4s3L', raw, xprbase + 4 + i * 16)) for i in range(count)]
    tex_idx = [i for i, e in enumerate(entries) if e[0] in (b'TX2D', b'TX3D', b'TXCM')]
    ntex = len(tex_idx)
    if tex_idx:
        ins = tex_idx[-1] + 1
        desc_at = xprbase + entries[tex_idx[-1]][1] + entries[tex_idx[-1]][2]
    else:
        ins = next((i for i, e in enumerate(entries) if e[0] != b'USER'), count)
        desc_at = xprbase + (entries[ins][1] if ins < count else
                             max(e[1] + e[2] for e in entries))
    tab_at = xprbase + 4 + ins * 16
    old_tm = xprbase + struct.unpack_from('>L', raw, xprbase - 0x0C + 4)[0]
    name_off = entries[tex_idx[0] if tex_idx else 0][3]

    # descriptors first (they sit after the table, so tab_at is unaffected)
    raw[desc_at:desc_at] = b''.join(_tx2d_descriptor(f, w, h) for f, w, h in specs)
    raw[tab_at:tab_at] = b'\0' * (16 * n)

    def moved(off_rel):
        p = xprbase + off_rel
        return off_rel + 16 * n + (40 * n if p >= desc_at else 0)

    new_entries = entries[:ins] + [None] * n + entries[ins:]
    new_desc_rel = moved(desc_at - xprbase) - 40 * n   # where the first new descriptor landed
    for i, e in enumerate(new_entries):
        if e is None:
            k = i - ins
            e = [b'TX2D', new_desc_rel + 40 * k, 40, name_off]
            name = moved(name_off) if xprbase + name_off >= tab_at else name_off
            struct.pack_into('>4s3L', raw, xprbase + 4 + i * 16, b'TX2D', e[1], 40, name)
            continue
        t, off, size, name = e
        struct.pack_into('>4s3L', raw, xprbase + 4 + i * 16, t, moved(off),
                         size, moved(name) if xprbase + name >= tab_at else name)
    struct.pack_into('>L', raw, xprbase, count + n)

    # USER 0 directory: TX2D count, later runs' start indices
    u0 = xprbase + struct.unpack_from('>L', raw, xprbase + 4 + 4)[0]
    u0_size = struct.unpack_from('>L', raw, xprbase + 4 + 8)[0]
    words = list(struct.unpack_from('>%dL' % (u0_size // 4), raw, u0))
    first_tex = tex_idx[0] if tex_idx else ins
    for p in range(2, min(len(words), 8) - 1, 2):
        c, st = words[p], words[p + 1]
        if tex_idx and (c, st) == (ntex, first_tex):
            words[p] = c + n
        elif st >= ins:
            words[p + 1] = st + n
    struct.pack_into('>%dL' % len(words), raw, u0, *words)

    # keep the data pool page aligned (header slack, or grow by pages)
    pool = old_tm + 56 * n
    last = pool
    while last > tab_at and raw[last - 1] == 0:
        last -= 1
    new_tm = max(old_tm, _align(last, 0x1000))
    if new_tm < pool:
        del raw[new_tm:pool]
    elif new_tm > pool:
        raw[pool:pool] = b'\0' * (new_tm - pool)
    struct.pack_into('>L', raw, xprbase - 0x0C + 4, new_tm - xprbase)

    tmcloffs = _find_model_bases(raw, xprbase)[1]
    for k, (f, w, h) in enumerate(specs):
        pos = _append_aligned(raw, b'\0' * _texture_data_size(f, w, h), 0x1000)
        struct.pack_into('>L', raw, xprbase + new_desc_rel + 40 * k + 0x14, (pos - tmcloffs) | f)
    raw.extend(b'\0' * (_align(len(raw), 0x800) - len(raw)))
    struct.pack_into('>L', raw, xprbase - 0x0C + 8, len(raw) - tmcloffs)
    return list(range(ntex, ntex + n))


def _normal_alpha_mask(imgs, width, height):
    """Alpha of an exported normal map: the material's specular map
    (brightness), else 0 - the game reads the specular mask of normal-mapped
    character materials from there (aya00's normal maps: alpha 0 on most
    cloth, ~0.2 with detail on shiny parts)."""
    # 0 - the normal-mapped shader (0x34, k_xs_34_ps) reads the
    # normal map's alpha as a PARALLAX HEIGHT (uv += view.xy * alpha *
    # ParallaxFactor when alpha != 0); its shine has no mask texture
    # (pow(N.H) * BumpFactor). v3.47's specular map in this alpha shifted
    # the colour texture around instead of masking shine.
    return np.zeros((height, width))
