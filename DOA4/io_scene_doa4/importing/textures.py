"""Reading the textures of a .tpr and saving them as .dds."""

import io
import os
import struct
import tempfile

import bpy

from ..exporting.textures import _NORMAL_SWIZZLE, _unswizzle_normal_dds
from ..formats.binary import fread, freadstring
from ..formats.untile import Untile360, fixDoa5VolumeTexture
from ..materials.nodes import FORMAT_INFO


def parsetextures(l, txblockoffs, xprbase, cleanname):
    texturesinfo = []
    magic, size, datasize, count = fread(xprbase - 0xC, "4s3L")

    print("textures =", count)

    for i in range(count):
        textype, texinfooff, texunk0, texnameoff = fread(
            xprbase + 4 + i * 0x10, "4s3L"
        )
        if textype not in (b"TX2D", b"TX3D", b"TXCM"):
            continue

        texname = os.path.basename(freadstring(xprbase + texnameoff))
        if not texname:
            texname = cleanname + "_%03d.dds" % (i + 1)

        infbase = xprbase + texinfooff
        if fread(infbase) == 0x030001:
            infbase -= 0xC

        in_buff_offset = (txblockoffs + fread(infbase + 0x20)) & 0xFFFFF000

        if i == 0:
            tempoffset = in_buff_offset - txblockoffs
            if tempoffset != 0:
                in_buff_offset = txblockoffs
                txblockoffs -= tempoffset

        doafmt = fread(infbase + 0x20) & 0xFF
        dxfmt, texel_pitch = FORMAT_INFO[doafmt]

        if textype == b"TX3D":
            width = 1 + (fread(infbase + 0x24) & 0x7FF)
            height = 1 + ((fread(infbase + 0x24) >> 11) & 0x7FF)
            width *= 2
            height *= 2
            textypenote = "\t(volume texture)"
        else:
            width = 1 + (fread(infbase + 0x24) & 0x1FFF)
            height = 1 + ((fread(infbase + 0x24) >> 13) & 0x1FFF)
            textypenote = ""

        sides = 1
        dds27 = 0x1000
        dds28 = 0

        if textype == b"TXCM":
            sides = 6
            dds27 = 0x1008
            dds28 = 0xFE00
            textypenote = "\t(cube texture)"

        fnc = 1 if doafmt in (2, 0x86, 0x4A) else 4
        tiled_width = int((width + fnc - 1) / fnc)
        tiled_height = int((height + fnc - 1) / fnc) * sides

        no_mip_size = int(
            width * height * {0x52: 0.5, 0x86: 4, 0x4A: 2}.get(doafmt, 1)
        ) * sides

        dds_cap = [0x20534444, 0x7C, 0x81007, height, width, no_mip_size] + [0] * (32 - 6)
        dds_cap[19] = 0x20
        dds_cap[27] = dds27
        dds_cap[28] = dds28
        dds_cap[20] = {0x86: 0x41, 0x4A: 0x20001, 2: 0x20000}.get(doafmt, 4)
        dds_cap[21] = {
            0x52: 0x31545844,
            0x53: 0x33545844,
            0x54: 0x35545844,
            0x71: 0x32495441,
        }.get(doafmt, 0)

        if doafmt in (0x86, 0x71):
            dds_cap[22:27] = [0x20, 0xFF0000, 0xFF00, 0xFF, 0xFF000000]
            if doafmt == 0x71:
                dds_cap[7] = 1
        elif doafmt == 2:
            dds_cap[22:24] = [8, 0xFF]
        elif doafmt == 0x4A:
            dds_cap[22:25] = [0x10, 0xFF00, 0xFF]

        print("%3d %4s %4d x %4d %s %s" %
              (count - i, dxfmt, width, height, texname, textypenote))

        # Blender's temp folder can be gone (cleaned while Blender
        # runs) - the import stopped with "No such file or directory"
        _tdir = bpy.app.tempdir or tempfile.gettempdir()
        try:
            os.makedirs(_tdir, exist_ok=True)
        except OSError:
            _tdir = tempfile.gettempdir()
        tempimgpath = os.path.join(_tdir, texname)
        with open(tempimgpath, "wb") as sf:
            if textype != b"TX3D":
                # DDS headers are a fixed little-endian 128-byte (32x DWORD)
                # layout. Packing with unprefixed "L" uses the platform's
                # native C `unsigned long` size, which is 4 bytes on Windows
                # but 8 bytes on 64-bit Linux/Mac - so this wrote a 256-byte
                # header with every field spread across double-wide slots on
                # non-Windows Python, producing a DDS every reader rejects.
                sf.write(struct.pack("<32L", *dds_cap))
                Untile360(sf, l, in_buff_offset, texel_pitch, tiled_width, tiled_height)
            else:
                with io.BytesIO() as tempstream:
                    dds_cap[4] = int(width / 2)
                    dds_cap[5] = int(no_mip_size / 2)
                    dds_cap[3] = int(height / 2)
                    sf.write(struct.pack("<32L", *dds_cap))
                    Untile360(tempstream, l, in_buff_offset, texel_pitch, tiled_width, tiled_height)
                    fixDoa5VolumeTexture(sf, tempstream, texel_pitch, width, height)

        if textype == b"TX2D" and doafmt == 0x54 and fread(infbase + 0x28) == _NORMAL_SWIZZLE:
            _unswizzle_normal_dds(tempimgpath)         # v3.90.22
        alpha = doafmt in (0x86, 0x53, 0x54)
        texturesinfo.append((texname, tempimgpath, alpha))

    return texturesinfo
