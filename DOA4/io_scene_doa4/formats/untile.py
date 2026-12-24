"""Putting Xbox 360 textures, stored in tiles, back in normal order."""

import struct


# ---------------------------------------------------------------------------
# Xbox 360 texture untile routines
# ---------------------------------------------------------------------------

def _tile360_chunks(TexelPitch, Width, Height):
    """(offset into the tiled buffer, byte count) for each linear row chunk,
    in linear order - the address math of Untile360(), shared by both
    directions. Width/Height are in blocks (texels for uncompressed)."""
    v12 = 1 << ((TexelPitch >> 4) - (TexelPitch >> 2) + 3)
    v51 = (TexelPitch >> 2) + (TexelPitch >> 1 >> (TexelPitch >> 2))
    v36 = ~(v12 - 1) & v12
    v42 = ~(v12 - 1) & Width
    rectWidth = Width if Width < v36 else v36

    for i in range(Height):
        v47 = (((Width + 0x1F) & 0xFFFFFFE0) >> 5) * (i >> 5)
        v44 = (i >> 4) & 1
        v46 = 16 * (i & 1) + (((i >> 3) & 1) << (v51 + 6))
        v41 = 4 * (i & 6)
        v45 = 0xFF & (2 * ((i >> 3) & 1))
        v22 = (
            v46
            + (((v41 << (v51 + 6)) >> 6) & 0xF)
            + 2 * (
                ((v41 << (v51 + 6)) >> 6 & 0xFFFFFFF0)
                + ((v47 << (v51 + 6)) & 0x1FFFFFFF)
            )
        )
        yield 8 * (
            (v22 & 0xFFFFFE00)
            + 4 * (
                ((v44 + 2 * (v45 & 3)) & 0xFFFFFFFE)
                + 8 * (
                    ((v22 >> 6) & 7)
                    + 8 * (((0xFF & v44) + 2 * (v45 & 3)) & 1)
                )
            )
        ) + (v22 & 0x3F), rectWidth << v51

        v48 = v36
        while v48 < v42:
            v25 = ((v41 + (v48 & 7)) << (v51 + 6)) >> 6
            v26 = v46 + (v25 & 0xF) + 2 * (
                (v25 & 0xFFFFFFF0)
                + (((v47 + (v48 >> 5)) << (v51 + 6)) & 0x1FFFFFFF)
            )
            v27 = v44 + 2 * ((v45 + (0xFF & (v48 >> 3))) & 3)
            v28 = ((v26 >> 6) & 7) + 8 * (
                ((0xFF & v44) + 2 * ((v45 + (0xFF & (v48 >> 3))) & 3)) & 1
            )
            yield 8 * (
                (v26 & 0xFFFFFE00) + 4 * ((v27 & 0xFFFFFFFE) + 8 * v28)
            ) + (v26 & 0x3F), v12 << v51
            v48 += v12

        if v48 < Width:
            v31 = v44 + 2 * ((v45 + (0xFF & (v48 >> 3))) & 3)
            v32 = (
                v46
                + (((v41 + (v48 & 7)) << (v51 + 6) >> 6) & 0xF)
                + 2 * (
                    (((v41 + (v48 & 7)) << (v51 + 6) >> 6) & 0xFFFFFFF0)
                    + (((v47 + (v48 >> 5)) << (v51 + 6)) & 0x1FFFFFFF)
                )
            )
            yield 8 * (
                (v32 & 0xFFFFFE00)
                + 4 * (
                    (v31 & 0xFFFFFFFE)
                    + 8 * (((v32 >> 6) & 7) + 8 * (v31 & 1))
                )
            ) + (v32 & 0x3F), (Width - v48) << v51


def Untile360(outBuff, inBuff, inBuffOffset, TexelPitch, Width, Height):
    for off, size in _tile360_chunks(TexelPitch, Width, Height):
        untilechunk(outBuff, inBuff, inBuffOffset + off, size, TexelPitch)


def untilechunk(outBuff, inBuff, sourceOff, size, TexelPitch):
    inBuff.seek(sourceOff)
    if TexelPitch == 4:
        data = struct.unpack(">%dL" % int(size / 4), inBuff.read(size))
        outBuff.write(struct.pack("<%dL" % int(size / 4), *data))
    else:
        data = inBuff.read(size)
        if TexelPitch != 1:
            data = bytes(data[(i - 1) if i % 2 else (i + 1)] for i in range(size))
        outBuff.write(data)


def fixDoa5VolumeTexture(outBuff, inBuff, TexelPitch, Width, Height):
    inBuff.seek(0)
    bytewidth = int(TexelPitch / 2) * int(Width / 2)
    cnksize = TexelPitch * 16
    columns = int(Width / 2 / 32)

    textures = 2
    for t in range(textures):
        for y in range(int(Height / 8)):
            if y % textures == t:
                for yb in range(8):
                    for x in range(columns):
                        if x % 4 in (0, 1):
                            if y % 4 in (0, 3):
                                p = 0
                            else:
                                p = 1 if x % 2 == 0 else -1
                            inBuff.seek(
                                y * 8 * bytewidth
                                + yb * bytewidth
                                + x * cnksize
                                + p * cnksize
                            )
                            outBuff.write(inBuff.read(cnksize))
