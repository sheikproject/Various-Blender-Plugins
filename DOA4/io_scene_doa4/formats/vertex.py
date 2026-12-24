"""Vertex number formats of the Xbox 360, both ways, and the change of axes to Blender's."""

import struct

from .binary import fglb, fread


# ---------------------------------------------------------------------------
# Vertex type decoding
# ---------------------------------------------------------------------------

def HalfToFloat(h):
    s = (h & 0x8000) << 16
    e = (h >> 10) & 0x1F
    f = h & 0x3FF
    if e == 31:
        s |= 0x7F800000 | (f << 13) if f else 0
    elif not e == f == 0:
        if e == 0 and f != 0:
            while not (f & 0x400):
                f <<= 1
                e -= 1
            e += 1
            f &= ~0x400
        s |= ((e + 112) << 23) | (f << 13)
    return struct.unpack("f", struct.pack("I", s))[0]


def tosigned(unsigned, signflag):
    return unsigned - (0 if unsigned < signflag else signflag * 2)


def _game_to_blender_axes(x, y, z):
    """Convert a DoA4 (DirectX/Xbox 360, left-handed Y-up) vector to
    Blender's right-handed Z-up convention.

    Confirmed against real HieLay bone data (aya02.tpr): accumulating raw
    translations up the bone parent chain gives a clean standing-height
    gradient on the GAME Y axis (feet y=-0.84 -> hips y=0 -> chest y=+0.18
    -> head y=+0.47) while game Z stays flat (~0) for all of them - i.e.
    game Y is "up", not game Z. Imported without this conversion, that
    height axis lands on Blender's Y (front/back), not Z (up), which is
    exactly a character lying on the ground instead of standing. This is a
    pure -90 degree rotation about X (determinant +1), so it never needs a
    separate winding/normal flip - _blender_to_game_axes() below is its
    exact inverse.
    """
    return x, -z, y


def _blender_to_game_axes(x, y, z):
    """Inverse of _game_to_blender_axes(), for writing mesh data back out."""
    return x, z, -y


def Dec4NToFloat4(I):
    x = tosigned(I & 0x3FF, 0x200) / 511
    y = tosigned(I >> 10 & 0x3FF, 0x200) / 511
    z = tosigned(I >> 20 & 0x3FF, 0x200) / 511
    w = tosigned(I >> 30, 2) / 1
    return (x, y, z, w)


def HenD3NToFloat3(I):
    x = tosigned(I & 0x7FF, 0x400) / 1023
    y = tosigned(I >> 11 & 0x7FF, 0x400) / 1023
    z = tosigned(I >> 22, 0x200) / 511
    return (x, y, z)


def _clampi(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def Float4ToDec4N(x, y, z, w):
    """Inverse of Dec4NToFloat4: pack 4 floats into a Dec4N-style DWORD
    (10/10/10/2 bits, signed, matching the same 511/1 scale the reader uses)."""
    xi = _clampi(int(round(x * 511)), -0x200, 0x1FF) & 0x3FF
    yi = _clampi(int(round(y * 511)), -0x200, 0x1FF) & 0x3FF
    zi = _clampi(int(round(z * 511)), -0x200, 0x1FF) & 0x3FF
    wi = _clampi(int(round(w)), -2, 1) & 0x3
    return xi | (yi << 10) | (zi << 20) | (wi << 30)


def Float3ToHenD3N(x, y, z):
    """Inverse of HenD3NToFloat3: pack 3 floats into a HenD3N-style DWORD
    (11/11/10 bits, signed, matching the same 1023/511 scale the reader uses)."""
    xi = _clampi(int(round(x * 1023)), -0x400, 0x3FF) & 0x7FF
    yi = _clampi(int(round(y * 1023)), -0x400, 0x3FF) & 0x7FF
    zi = _clampi(int(round(z * 511)), -0x200, 0x1FF) & 0x3FF
    return xi | (yi << 11) | (zi << 22)


d3dtypes = {
    0x2C23A5: "2f",
    0x2A23B9: "3f",
    0x1A23A6: "4f",
    0x182886: "4B",
    0x1A2286: "4B",
    0x2C235F: "2H",
    0x1A2360: "4H",
    0x1A2187: "L",
    0x2A2190: "L",
    0x1A2086: "4B",
}


def freadd3dtype(declt, offset=-1):
    if offset != -1:
        fglb["file"].seek(offset)

    if declt not in d3dtypes:
        return []

    # extractifsingle=False: single-value formats ("L") must stay a 1-tuple,
    # otherwise list(int) raises (v3.19.0 - first hit by stage_AQU.tp)
    result = list(fread(d3dtypes[declt], False))
    if declt in (0x2C235F, 0x1A2360):
        result = [HalfToFloat(v) for v in result]
    elif declt == 0x1A2086:
        result = [v / 255.0 for v in result]
    elif declt == 0x1A2187:
        result = list(Dec4NToFloat4(result[0]))
    elif declt == 0x2A2190:
        result = list(HenD3NToFloat3(result[0]))
    return result


# ---------------------------------------------------------------------------
# Blender operator
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Experimental-but-flexible TPR geometry exporter
# ---------------------------------------------------------------------------
# Unlike the first prototype, this exporter does NOT require Blender meshes
# to keep the game's original vertex/index count. It reuses the original
# declaration's vertex format, appends rebuilt VBUF/IBUF data to the TPR, and
# patches the declaration/resource pointers and counts.
#
# A mesh can therefore have a different number of vertices and a completely
# different topology. The target object/declaration is identified by the
# metadata that the importer stores on each mesh. Deleting an imported mesh
# from the model collection zeros that declaration during export.

D3D_FLOAT2 = 0x2C23A5
D3D_FLOAT3 = 0x2A23B9
D3D_FLOAT4 = 0x1A23A6
D3D_UBYTE4N = 0x1A2086
D3D_UBYTE4 = 0x1A2286
D3D_COLOR = 0x182886
D3D_DEC4N = 0x1A2187
D3D_HEND3N = 0x2A2190
D3D_FLOAT16_4 = 0x1A2360
D3D_FLOAT16_2 = 0x2C235F


# Every dtype the importer's freadd3dtype() can decode (see d3dtypes above)
# must have a corresponding encoder here, or a round-trip import->export on
# a mesh using that stream will hard-fail. Keep this set in sync with
# d3dtypes when either table changes.
_EXPORT_SUPPORTED_DTYPES = frozenset(d3dtypes.keys())


def _pack_dtype(dtype, values):
    vals = list(values)
    if dtype == D3D_FLOAT2:
        return struct.pack('>2f', float(vals[0]), float(vals[1]))
    if dtype == D3D_FLOAT3:
        return struct.pack('>3f', float(vals[0]), float(vals[1]), float(vals[2]))
    if dtype == D3D_FLOAT4:
        return struct.pack('>4f', *(float(v) for v in vals[:4]))
    if dtype == D3D_FLOAT16_4:
        return struct.pack('>4e', *(float(v) for v in vals[:4]))
    if dtype == D3D_FLOAT16_2:
        return struct.pack('>2e', float(vals[0]), float(vals[1]))
    if dtype in (D3D_UBYTE4N, D3D_UBYTE4, D3D_COLOR):
        if dtype == D3D_UBYTE4N:
            vals = [max(0, min(255, int(round(float(v) * 255.0)))) for v in vals[:4]]
        else:
            vals = [max(0, min(255, int(round(float(v))))) for v in vals[:4]]
        return struct.pack('<4B', *vals)
    if dtype == D3D_DEC4N:
        while len(vals) < 4:
            vals.append(0.0)
        packed = Float4ToDec4N(*(float(v) for v in vals[:4]))
        return struct.pack('>L', packed)
    if dtype == D3D_HEND3N:
        while len(vals) < 3:
            vals.append(0.0)
        packed = Float3ToHenD3N(*(float(v) for v in vals[:3]))
        return struct.pack('>L', packed)
    raise ValueError(
        "Unsupported vertex dtype 0x%06x (not in _EXPORT_SUPPORTED_DTYPES; "
        "add an encoder next to _pack_dtype if the importer can read it)" % dtype
    )
