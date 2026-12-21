"""
Gravity Rush (PS Vita) GFX2 / GXT / EAF  -  Blender importer + in-place exporter
Side panel, texture files, YureMono physics, .skel writer v0.5.0
===================================================================================

Format knowledge below was reverse-engineered from the supplied kit13/kit17/kit99/middlezone GFX samples,
kit01_base.skel, kit01_backflip_00.skel/.anim and the game's decrypted EBOOT.  Everything marked VERIFIED was checked
numerically on those files; everything marked ASSUMED has not been confirmed on
other files and may need adjusting.

GFX2 container (VERIFIED)
  0x00 'GFX2' | 0x04 build date | 0x08 file hash | 0x0C file size | 0x10 chunk count
  0x14 object-section base | 0x18 bulk-section base | 0x1C buffer count | 0x30 directory
  directory entry (16 bytes): hash, flag, offset (from object base), size ; type = flag & 0xFF
  type 3  (16 B) buffer descriptor : file hash | (idx<<16 | kind<<24) | bulk offset | size
  type 4 chunk                    : submesh count + owning node ID + bounds/metadata
  type 16 chunk                   : [5 header words] + node id per skin-palette bone
  type 17 (16 B) external ref     : target file hash | target entry hash | flag
  type 2 chunk                    : node local TRS record; rigid child meshes use type-4 links
  buffer roles (idx): 1 vertex stream A (36, 28, or 12 B/vertex), 2 index buffer (u16 triangle list,
  absolute vertex indices, one per submesh), 10 inverse-bind matrices (64 B each),
  20 vertex stream B (24 B/vertex), 7 embedded GXT texture.

Vertex stream A, 36 bytes (VERIFIED)
  half3 pos + pad | half3 normal + pad | signed s16 u, v in fixed point with 10 fractional bits (/1024) | half3 tangent + pad | half3 bitangent + pad
20-byte vertex stream (verified in the uploaded road/scene assets): half3 position + pad, half3 normal + pad, signed fixed-point UV0.
16-byte vertex stream (props / effect quads): half3 position + pad, RGBA8 colour, signed fixed-point UV0.
8-byte vertex stream (occlusion meshes *_oc.gfx): half3 position + pad only.
24-byte vertex streams: half3 position + pad, half3 normal + pad, then RGBA8 colour + UV0 or UV0 + UV1.
Vertex size is taken exactly from buffer size / vertex count whenever the index buffers use every
vertex (true for nearly all retail meshes); layout scoring is only the fallback.
Compact vertex stream, 12 bytes (checked against kit17_base / kit99_base and EBOOT layout use)
  half3 position | half padding | signed s16 u, v in fixed point with 10 fractional bits (/1024); no stored normal/tangent frame
Vertex stream B, 24 bytes (VERIFIED)
  float weight[4] | u16 bone[4]    (bone = index into the mesh's palette / inverse-bind list)
Type 6 draw records link submeshes to type 8 materials; a material's slots link (1-based) to type 9
samplers, whose word 0 links (1-based) to a type 17 texture reference (see material_samplers).
Inverse-bind matrices: row-vector convention, translation in row 3 (VERIFIED);
  bone world bind matrix = inverse(IBM[k]).  Palette[k] - 1 = node directory index of bone k
  (palette and type-4 owner-node links are 1-based; 0 = none).
.skel (20SE): self-relative header offsets; N local TRS records (rotation, translation, scale),
  N u16 parents and N u32 name hashes. Skeleton nodes map to GFX nodes by name hash (GFX node
  record +0x3C); the mapped TRS equals the GFX node TRS exactly (see parse_skel_resource).
GXT v1/v2 store the raw SceGxmTexture control words, v3 stores type/format/u16 size fields
  (see parse_gxt). Formats: 0x81 PVRTC 4bpp, 0x83 PVRTC-II 4bpp, 0x85 UBC1/DXT1, 0x86 UBC2/DXT3,
  0x87 UBC3/DXT5, 0x0C RGBA8 (swizzled or linear). Swizzled data is in Morton order per mip
  level. All 3,729 textures in the retail tex/ and gcd/ folders decode (checked 2026-10-29).
"""

bl_info = {
    "name": "Gravity Rush (Vita) GFX2 import / export",
    "author": "reverse-engineered from eboot + sample files",
    "version": (0, 6, 0),
    "blender": (2, 93, 0),
    "location": "View3D > Sidebar (N) > Gravity Rush, File > Import / Export",
    "description": "Import GFX2 meshes, textures, materials, vertex colors and skeletons; safely export supported edits",
    "category": "Import-Export",
}

import os
import re
import struct
import sys
import tempfile
import zlib

import numpy as np

try:
    import bpy
    from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty,
                           FloatVectorProperty, IntProperty, PointerProperty, StringProperty)
    from bpy_extras.io_utils import ExportHelper, ImportHelper
    import mathutils
except ImportError:  # running as a plain script / CLI
    bpy = None

# --------------------------------------------------------------------------------------
# core format code (no Blender dependency)
# --------------------------------------------------------------------------------------

# The game stores UVs as signed 16-bit fixed point with 10 fractional bits (scale 1024). Treating them as
# unsigned makes values such as 0xFFF5 decode near 63.99 instead of the correct -0.0107.
UV_SCALE = 1024.0
VERT_DTYPE = np.dtype([
    ("pos", "<f2", (3,)), ("p3", "<f2"),
    ("nrm", "<f2", (3,)), ("n3", "<f2"),
    ("uv", "<i2", (2,)),
    ("tan", "<f2", (3,)), ("t3", "<f2"),
    ("bit", "<f2", (3,)), ("b3", "<f2"),
])
# Compact 12-byte vertices are half3 position + half padding + signed 16-bit fixed-point UVs (10 fractional bits, /1024).
# The previous patch incorrectly read the first two half-floats together as a float32 X,
# which could turn valid character coordinates into values such as 23.2 and collapse Z to 0.
VERT12_DTYPE = np.dtype([
    ("pos", "<f2", (3,)), ("p3", "<f2"), ("uv", "<i2", (2,)),
])
# Environment and small rigid pieces also use 20-byte vertices: half3 position + pad,
# half3 normal + pad, and signed fixed-point UV0. The padding halfs are near zero but
# need not be bitwise zero in every scene resource.
VERT20_DTYPE = np.dtype([
    ("pos", "<f2", (3,)), ("p3", "<f2"),
    ("nrm", "<f2", (3,)), ("n3", "<f2"), ("uv", "<i2", (2,)),
])
# Environment/static meshes also use a 28-byte stream:
# half3 position + pad, half3 normal + pad, RGBA8 vertex color,
# signed fixed-point UV0 + UV1. The supplied middlezone asset stores identical UV sets.
VERT28_DTYPE = np.dtype([
    ("pos", "<f2", (3,)), ("p3", "<f2"),
    ("nrm", "<f2", (3,)), ("n3", "<f2"),
    ("color", "u1", (4,)), ("uv", "<i2", (2,)), ("uv1", "<i2", (2,)),
])
# The opening-scene asset also has a 44-byte vertex variant. Its first 28 bytes use
# the same position/normal/color/two-UV layout as VERT28; an additional 16-byte tail
# follows each vertex. Keep that payload opaque and preserve it in the original stream.
VERT44_DTYPE = np.dtype([
    ("pos", "<f2", (3,)), ("p3", "<f2"),
    ("nrm", "<f2", (3,)), ("n3", "<f2"),
    ("color", "u1", (4,)), ("uv", "<i2", (2,)), ("uv1", "<i2", (2,)),
    ("tail", "u1", (16,)),
])
# Props and effect quads use 16 bytes: half3 position + pad, RGBA8 vertex colour, signed
# fixed-point UV0 (checked on black_plane_kn_01: colour 00 00 00 ff, UVs 0..1).
VERT16_DTYPE = np.dtype([
    ("pos", "<f2", (3,)), ("p3", "<f2"), ("color", "u1", (4,)), ("uv", "<i2", (2,)),
])
# 24-byte streams come in two variants (both checked on retail files):
#   colour: half3 position + pad, half3 normal + pad, RGBA8 colour, UV0      (bighand_base)
#   uv2:    half3 position + pad, half3 normal + pad, UV0, UV1               (at_potato_sk_02)
VERT24C_DTYPE = np.dtype([
    ("pos", "<f2", (3,)), ("p3", "<f2"), ("nrm", "<f2", (3,)), ("n3", "<f2"),
    ("color", "u1", (4,)), ("uv", "<i2", (2,)),
])
VERT24U_DTYPE = np.dtype([
    ("pos", "<f2", (3,)), ("p3", "<f2"), ("nrm", "<f2", (3,)), ("n3", "<f2"),
    ("uv", "<i2", (2,)), ("uv1", "<i2", (2,)),
])
# Occlusion meshes (*_oc.gfx) store only half3 position + pad: 8 bytes, no UV or normal.
VERT8_DTYPE = np.dtype([("pos", "<f2", (3,)), ("p3", "<f2")])
SKIN_DTYPE = np.dtype([("w", "<f4", (4,)), ("i", "<u2", (4,))])
assert VERT_DTYPE.itemsize == 36 and VERT44_DTYPE.itemsize == 44 and VERT28_DTYPE.itemsize == 28 and VERT20_DTYPE.itemsize == 20 and VERT12_DTYPE.itemsize == 12 and VERT16_DTYPE.itemsize == 16 and VERT8_DTYPE.itemsize == 8 and SKIN_DTYPE.itemsize == 24

# game space is Y-up; Blender is Z-up:  (x, y, z) -> (x, -z, y)
AXIS = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)


class GfxError(Exception):
    pass


# Node names. Files store only FNV-1a hashes of node names (GFX node record +0x3C, .skel
# hash table). These 1,528 names were recovered by hashing strings from the EBOOT, Lua,
# XML and generated variants of the game's naming scheme (bn_l_forearm, dm_r_fingerC3, ...):
# kit01 191/193, kit03 169/171, kit13 145/147, all 34 townsfolk nodes. Unknown nodes keep
# an "n###" name; the exporter accepts both.
_BONE_NAMES_Z = (
    "eNptXF13o7qyfN+/BgmwnUeDnWSfk7XuWtwfwHISMvEZYudUnJk7+9dfA1J3teQnqvpLQpBG1Jh5PvWHcfzr+dQ/H15+xmMh"
    "wAnygkpBVUQS1r+M58t7YWnilUr9++EIIV8/j7gUCe1/FnfW5BKqEafX/nL+nPEwhkrXIc8YCPbhlCLzhpWGVYbVhq0MWxu2"
    "MeyOmSsMM3NxZi5umcv59U88FhG4CHwE8axmSNZSYSVQrvRE3nA+XSb2Ml+NpU7Ac6GXw/M4FK4vCsOcYTayNKxS5k0Vb6p4"
    "U6U0kaWJLNNIGq8yeZXJq0xeZfJqk1ebvNrkrUzkykSu0kgaYW3y1iZvbfLWJm9j8jYmb2PyNibvzuTdmbw7znMFR07MGUaR"
    "5i5w5i5wehecTufTluD1hgOGcVvcsLkbNp/bmhu5zY3cxuR+vRzGQQ0NwRtzam7Mqbkxp+bGnJobc2puzKlJ59QSvDGn9sac"
    "2htzam/Mqb0xp/bGnNp0TjuCN+a0uzGn3Y057W7MaXdjTrsbc9qZOZ1P15tLsCdcEq4I14SfOPmJszv2dOL5HLaKnCAfUSPe"
    "RryNeFvxtuJtxbsT7068u8U7nC4DlsabcJfwNL5MeJXwOuHzs+vl/XhyEfgIllLTU1pAIcgJWuLDk3U6FhG4CCSkjKCKYJnP"
    "+deAIl6BQJwSzx7PnpI9JXsq9lTsqdlTs2fFnhV71uxZs2fDng177thzR56pkzIhD6+B4zVwvAaO16AfD/8M89bp9Xyej2/j"
    "+fc1KDRoYc4wb1hpWKXMmyreVPGmijdVvKlSmiqlqVKaKqWpUpoqlalSmSqVqVKZKpWpUpsqtalSmyq1qVKbKitTZWWqrEyV"
    "lamykip/vk/HS9ylvp3Pl/4g6FnQi6BXQaOiMOyCvWAoooiwi3vD4WPYPheEHWGKeaOYN4p505iG6jRUp6E6DdVpqE4T61y3"
    "nbTlZx539GRzKY8xP75P02HqatspcS3MKTJ2r8jYS0XGXjFrzBiNqRw6bJFwl3Cf8DLhVcLrhK8SruOPOvSoo9KEaC7hFnwf"
    "Dq/xWETgIvARlBFUEfTDaUk8LnXO55n+5/A7HHw4luE4Z479AR8CCkFOkBdUCtLUWtBK0FrQRlCvpXut3WvxXqv3ofz0/lgo"
    "DGnPP/WJLMz6vGGlYZVhtWHhFJ4xHL4un+9/+v99bFJTWOWr6WLmcTHzuJh5XMw8LmYeFzOPC8/jZTz8Or4se66RnvwjPftH"
    "evoHXBIOo8R9wdgPfwJ4O55+DNgWhjnDPLPGRDYmsjGRrYlsTWRrIncmcmcidyZybyL3JnIfI6/NNaLr5Yq3dSCFYbEAQp9K"
    "aB8kFWu6s6akhsuTXJ7kE5on+TwpiSjzpDJPqhKaJ1V5Um1oUyQ0q9Hk69K4hOZJ+bo0PqF5Ur4uTRKRL0ITFiGqWiMpKiMp"
    "KgveTvk9e4MljykzS5VZ6syyyizrzLIxFnmjNxafWcrMUmWWOrOsMss6s9B8mmx9mmx9mmx9mmx9mmx9mmx9muzcm+zcm+zc"
    "m+zcm+zcm+zc2+y82uy82uy82uy82uy82uy8VMxlrne72FzKb8T4lN+IyfiNmCrlN2LqhJtzOl8u548is7jM4jNLmVmqzFJn"
    "Fh796/g6FAl3CfcJLxNeJbxOOI933agVljpLvaWlpZWltaUyUNxmvOsm6F03QROMw4QN4xi3ejMIKePwQ0CvtrgFm6BXWCoM"
    "s/w4fy+6w9ifBrlxJ+gUeoWlwkphrTCcH+RZ/fVywFtB2DE2DuPxTEomFZOaCKdwBidw/IrwmvCGcHjefL3yZjAwZ5g3rDQs"
    "zuD9/D2+DuFRNb9Wxa1JIPqEWwzOkMTbFIakXmdI4m0LQ1KvMyTx7gpDUq8zJPHuC0NSrzMk8d4XhqReZ0jifSgMSb3OEPKO"
    "w/Ardp+FOCaeSckkXvLv44X7vXCf8G0asOWI+UXcpYYsYpuFxCqXw3EsFDqCbCY7JZYKK4W1wpXCtcKNwrCcl/fjj9BuLufw"
    "ovL7uskvFDqFXmGpcEvBW4puyN6QvSV7y/al/OFLNdFInBLPHs+ekj0leyr2VOyp2VNHz/dp0oF/fIY+T7xIDVnGchLDjyi5"
    "B8jYEebwknClmMIl2mtxT8U9FfdU3FNxT8V9T+ESXWrxkoqXVLyk4iUVL6l42VO4RFdavNKASgI6XbeO1q2jdeto3Tpat47W"
    "rdN163TdOl23jtato3XraN06WreO1q3Tdet03Tpdt47WraN162jdOlq3jtat03XrdN06XbdO162L67ZIUB+H4ykqDx/Hr6/j"
    "OFw715fhiyxf5CaXm+ba846kEOQEqbcUVAmqBa0ErQVtBM2N6OP7n3/GYUuwIOwUNwQppKGQliCFtBSyI0ghOwrZE6SQPYXc"
    "E6SQewp5IEghDxTySJBCHinkb4IU8jeF/EvhvxU+KTxQ4oESn8n+TPYXsr+Q/ZXsr2QfyD6Q/Y3sb2T/muC0P43HQoAiJ8hH"
    "JCaxlBFUEdQR9FKql7xeEpfd9+l8/BrofYq4S/iSeV7+nj6H8dfxS1Gh0CmM6iWi6gtRfSGqL0T1hai+ENUXovpCVF+I6gtR"
    "faGqL1T1haq+UNUXqvpCVV+o6guj+sKovjCqL4zqC6P6wqi+MKovctUXueoLo/rCqL4wqi+M6guj+sKovjCqL4zqC1J9Qaov"
    "SPUFqb4g1Rei+iKqvjCqL4zqC6P6wqi+MKovjOoLo/rCqL4wqi+M6guj+sKovjCqL4zqC6P6QlRfsOoLq+wiV3aRK7uwyi5y"
    "ZRe5sgur7CJXdpEru7DKLnJlF7myC6vsIld2kSu7sMourLKLXNlFruzCKrvIlV3kyi6ssotc2UWu7MIqu8iVXVhlV2hrz6e1"
    "M433X5SBQTIwSAZGJrsik12Rya7IZFdksisy2RWZ7IpMdkUmuyKTXZHJrshkV2SyKzLZFZnsikx2RSa7IpNdkcmuyGRXZLIr"
    "MtkVmeyKTHZFJrsik12RyK64IbsikV1xQ3ZFIrvihuyKRHbFDdkVieyKG7IrEtkVieyKTHZFJrsik12Rya7IZFdksisy2RWJ"
    "7IpEdkUiuyKRXZHIrkhkVySyK6zsCiu7wsqusLIrrOwKK7vCyq4Q2RWiqiKqqhBVFVFVhaqqUFUVqqpCVVWoqgpVVaF7Teh+"
    "ErqjhO4pobtK6L4SqqpCVFWQqgpSVcGqKlhVBauqYFUVrKqCVVWQqgpSVUGqKkhVBamqIFUVpKqCVFUYVRVGVYVRVWFUVRhV"
    "FUZVBauqSFVVsKqKVFUFq6pIVVWwqopUVQWrqkhVVbCqilRVBauqSFVVsKqKVFUFq6pIVVWwqopUVQWrqkhVVbCqilRVBauq"
    "SFVVsKqKVFUFq6pgVRWsqoJVVbCqikRVRaKqIlVVkaqqSFVVpKoqMlUVmaoKVVWhqipIVQWpqlBVFaqqQlVVqKoKVVWhqipU"
    "VYWqqlBVFVFVhaqqUFUVqqpCVVWQqgpSVUGqKkhVBamqIFUVpKrGRvX1eTwNAgpFBJ1Cr7BUWAnUUKcFnFo1X9M1uxa0ErQW"
    "tBF0J6jXUXodpddheh1n6f1fl8P4M4hxATvCnnBJmHNrwivCa8Ibwst0v/VHjtOdEY+FAEVOkBdUCqoE1YJWgtaCNoLuIpLC"
    "TgZzapPBnAzmZDAngzkZzMlgTgZzOlivpXut3WvxXqv3Ul4iveb7nqylwkqh5vcyP4kstVSppcqeAiqFUkpsleZXml9pftVT"
    "rOQr0Pxa82vNrzW/1nw5kZXmrzR/pfkrzV9pvlyeteavNX+t+WvNX2u+XNSN5m80f6P5G83faL7cCltJ30r2VpK3kruV1K2c"
    "eyO5jeQ2kttIbiO5jeS2kttKbiu5reS2kttK7k5yd5K7k9yd5O4kdye5e8ndS+5ecveSu5fcveTeS+695N5L7r3k3kvuveQ+"
    "SO6D5D5I7oPkPkjug+Q+Su6j5D5K7qPkPkruo+T2hSKCTqFXWCqsFNYKqazcwXoD6v2nt5801mP4h4IJuAh8AE20SPj59ON7"
    "eWYt0CssFVYKa4UrhWuFy59MLP85v90s6/DN5Hf4wHQ6bgUUETUCxNRGsItgH8G9BN1L8YcI5n9O+D0cPs+nUH/BjrAnXBKu"
    "CMeTWmhTMO6dYd6w0rDKsJoY1+AKnM/ZnCuTu+5v+kNc40A8k1LIM4c9c9gzh71w2AuHvXDYK4e9cthrCPszjOP593Ur8j5g"
    "+Ov1Y/nkNBwLAXVELoJFNItk3qpbNm/bJ8v8TetcIHysWs54+VjMCfaES8IV4ZrwEyc/cXbHni563o+nagbzJ1MRLL7zcu7L"
    "51EBiMdHUEZQRbCcVfgiyivxTEomFZOayYrJmsmGyR0RVzDhGbgwg6DdK2wUtjNcvipR+CawUWsTrPJVR0LjtZ6+8bgeghod"
    "0fzpRSANk/BdhNBR0GKbtJZwnP+lZcLT5wvX46S+LIf5GixfAixILvAoF3bshwMC+BMstDRCSmaNIcbVGrYzbB/Z9C6zoKDg"
    "WjaLeqnlzlgay7KMRjPiX+NIf2JjWlZ0ZKVJicZ62/hrZLFIfzA/N7Vc50kSIRkmBY/o1CUDi5cwXN3ld4ozmOUfgtft/kJm"
    "LYaxntCitTBOfC3jxLdjnPj2jBPfPePE98CYfFFkSOiW+PLxf8JDwPzitqBzWNipxyuatjQT4V8MTXz48RSPTkDo1fOPbQSQ"
    "sRRAxiqCVQBdPDoBGt55AWQsBZAxFu7mwvLLkQnTL0ccG0LXnU3LT0EimoeNP+IQ2ChsFe4U7hXeK3xQ+Kjwb4X/UvhvhU8K"
    "D7Gphd81WPpi6aulg6Vvkc6/VQjHfl68+ZcA1yOkRUJbJKRFIrZIxBYJbpEwLRLcImFaJPjpAtMv5R9zDTGufWShecI0T2TN"
    "E1nzhGmeyJonsuYJaZ6g5gnbLW/mNNbL3RK2WyLplsi7JdJuCdstYbolpFsidkvEbgntluBuCeqWSLolqFsi6ZagbomkW4K6"
    "JZJuCeqWSLolqFsi6ZagbomkW8J2SyTdEkm3RNotId0SsVtCuiW4W8a4oFUFtI6gl6D4pze91IXjvIzyojVf8W8m84tWOG4j"
    "aCJoI9hFsI/gPoKHCObeI29Pir3iZvXXdZ+Fw+ll6A9v04br/ef/9eP55XA546/rsW+nJjCBAz7O178cgfcKr48IxZ5wqbij"
    "mI5iuiVm3l87hV4hBVQCNVQjNVDjakFPgroZDePwS85y3k9OIGw1JvhxwM9hfv9l5g0rDasMqw1bGbY2bMPseTh8LHx5aMXx"
    "A/PMjCt4zpfj+TTDudEP/z2PMzu/vX0NlxlCT/Jqauf/rCMMo9wnvEx4JVwvXWTesNIwm1cbtmJmSpqKpqCpJ+X+5/k/BHV6"
    "E/FMSiYVE66lM5vIhsiTqf1kij+Z6k+m/JOp/2QGeAr3R2Q8XmfG68x4nRmvM+N1ZrzOjNeZ8bow3tLA4u0zPVzG8+t19Muv"
    "fpjUg+WHuYbNUVfLp/F/3vR74/eZvzT+MvNXxl8Z/9f78ZNnwNzG+CTG34gpk5jyRkyVxOh8/h99VSFP"
)
_BONE_NAME_TABLE = None


def fnv1a(text):
    h = 0x811C9DC5
    for c in text.encode("utf-8"):
        h = ((h ^ c) * 0x01000193) & 0xFFFFFFFF
    return h


def bone_name_table():
    """hash -> recovered node name."""
    global _BONE_NAME_TABLE
    if _BONE_NAME_TABLE is None:
        import base64
        names = zlib.decompress(base64.b64decode("".join(_BONE_NAMES_Z))).decode("utf-8").split("\n")
        _BONE_NAME_TABLE = {fnv1a(n): n for n in names if n}
    return _BONE_NAME_TABLE


def node_names(gfx, extra_hashes=None):
    """node id -> unique display name (recovered name, or n### when unknown)."""
    table = bone_name_table()
    hashes = dict(extra_hashes or {})
    hashes.update(gfx_node_hashes(gfx))
    out, used = {}, set()
    for node in sorted(hashes):
        name = table.get(hashes[node])
        if not name or name in used:
            name = "n%03d" % node
        used.add(name)
        out[node] = name
    return out


class Chunk:
    __slots__ = ("index", "hash", "flag", "off", "size")

    def __init__(self, index, h, flag, off, size):
        self.index, self.hash, self.flag, self.off, self.size = index, h, flag, off, size

    @property
    def type(self):
        return self.flag & 0xFF


class Buf:
    __slots__ = ("dir_index", "idx", "kind", "off", "size")

    def __init__(self, dir_index, idx, kind, off, size):
        self.dir_index, self.idx, self.kind, self.off, self.size = dir_index, idx, kind, off, size


class MeshInfo:
    def __init__(self, vb):
        self.vb = vb
        self.ibs = []
        self.skin = None
        self.ibm = None
        self.pair_index = None
        self.palette = None
        self.palette_chunk_index = None
        self.nverts = 0
        self.stride = None
        self.vertex_tail = 0  # non-vertex trailer bytes included in some scene buffer descriptors
        self.layout24 = None  # "color" or "uv2" for 24-byte streams
        self.submesh_materials = []
        self.node_id = None
        self.node_chunk_index = None
        self.lod = 0  # 0 = always drawn, 1.. = LOD0.. (type-4 flags byte 1, low nibble)


class GfxFile:
    def __init__(self, data, path=None):
        self.data = bytearray(data)
        self.path = path
        d = self.data
        if len(d) < 0x30 or bytes(d[:4]) != b"GFX2":
            raise GfxError("not a GFX2 file")
        (self.date, self.file_hash, self.file_size, self.count,
         self.data_base, self.bulk_base, self.nbuf) = struct.unpack_from("<7I", d, 4)
        if 0x30 + 16 * self.count > len(d):
            raise GfxError("directory runs past end of file")
        self.chunks = [Chunk(i, *struct.unpack_from("<4I", d, 0x30 + 16 * i)) for i in range(self.count)]
        self.buffers, self.palette_chunks, self.ext_refs = [], [], []
        self.ext_ref_entries = {}  # directory index -> (target file hash, target entry hash)
        for c in self.chunks:
            if c.type == 3 and c.size == 16:
                _, w, off, size = struct.unpack_from("<4I", d, self.data_base + c.off)
                b = Buf(c.index, (w >> 16) & 0xFF, (w >> 24) & 0xFF, self.bulk_base + off, size)
                if b.off + b.size > len(d):
                    raise GfxError("buffer %d runs past end of file" % c.index)
                self.buffers.append(b)
            elif c.type == 16:
                self.palette_chunks.append(c)
            elif c.type == 17 and c.size == 16:
                fh, eh, fl, _ = struct.unpack_from("<4I", d, self.data_base + c.off)
                self.ext_refs.append((fh, eh))
                self.ext_ref_entries[c.index] = (fh, eh)

    def chunk_data(self, chunk):
        start = self.data_base + chunk.off
        return bytes(self.data[start:start + chunk.size])

    # -- meshes ---------------------------------------------------------------
    def _index_max(self, b):
        if b.size % 6:
            raise GfxError("index buffer %d size is not a multiple of 6" % b.dir_index)
        if not b.size:
            return -1
        vals = np.frombuffer(self.data, "<u2", count=b.size // 2, offset=b.off)
        return int(vals.max())

    def _submesh_material_roots(self):
        """Return the material-record directory index referenced by each type-6 draw record.

        In GFX2, a type-6 record's first u32 points to a type-9 record immediately
        following its type-8 material descriptor. The sequence matches index buffers.
        """
        roots = []
        for c in self.chunks:
            if c.type != 6 or c.size < 4:
                continue
            root = struct.unpack_from("<I", self.data, self.data_base + c.off)[0]
            if root < len(self.chunks) and self.chunks[root].type == 9:
                roots.append(root)
            else:
                roots.append(None)
        return roots

    # Material (type 8) -> sampler (type 9) -> texture link (type 17), all 1-based (0 = none).
    # VERIFIED on the retail models: a sampler's word 0 is always 0 or a link to a type-17
    # record (13,413 / 6,253 sampled, nothing else); word 1 is the colour used without a
    # texture (ff7f7f00 = flat normal). Material slots are the words that link to samplers:
    # 0xB0 and 0x30 descriptors use 0x04 / 0x14 / 0x1C = base colour / normal / reflection
    # (kit01 body: body, body_nml, -; eyes: face_01, flat normal, eye_reflection).
    SLOT_ROLES = {0xB0: ("BASE_COLOR", "NORMAL", "REFLECTION"), 0x30: ("BASE_COLOR", "NORMAL", "REFLECTION")}
    FLAT_NORMAL = 0xFF7F7F00

    def material_samplers(self):
        """material index -> [(offset, sampler index, texture-link index or None, constant)]."""
        n = len(self.chunks)
        out = {}
        for c in self.chunks:
            if c.type != 8 or c.size < 8 or self.data_base + c.off + c.size > len(self.data):
                continue
            raw = self.chunk_data(c)
            slots = []
            for off in range(4, len(raw) - 3, 4):
                w = struct.unpack_from("<I", raw, off)[0]
                if not (0 < w <= n) or self.chunks[w - 1].type != 9:
                    continue
                samp = self.chunks[w - 1]
                if samp.size < 8:
                    continue
                link, const = struct.unpack_from("<II", self.data, self.data_base + samp.off)
                tex = link - 1 if 0 < link <= n and self.chunks[link - 1].type == 17 else None
                slots.append((off, w - 1, tex, const))
            out[c.index] = slots
        return out

    def material_texture_slots(self):
        """material index -> [(texture-link index, role)] in slot order.

        Roles come from the slot position for verified descriptor layouts, otherwise
        BASE_COLOR for the first slot and UNKNOWN after it (the importer then uses the
        texture name). A slot whose sampler falls back to a flat normal is a normal slot.
        """
        out = {}
        for mat, slots in self.material_samplers().items():
            roles = self.SLOT_ROLES.get(self.chunks[mat].size)
            links = []
            for i, (_off, _samp, tex, const) in enumerate(slots):
                if roles and i < len(roles):
                    role = roles[i]
                elif const == self.FLAT_NORMAL:
                    role = "NORMAL"
                else:
                    role = "BASE_COLOR" if i == 0 else "UNKNOWN"
                if tex is not None and tex in self.ext_ref_entries and all(tex != t for t, _r in links):
                    links.append((tex, role))
            out[mat] = links
        return out

    def material_texture_refs(self):
        """material index -> texture-link indices it uses, in slot order."""
        return {mat: [t for t, _r in links] for mat, links in self.material_texture_slots().items()}

    def submesh_material_map(self):
        """Map source index-buffer directory index -> material type-8 directory index.

        Each type-6 draw record stores a type-9 material root followed by the
        index-buffer directory index plus one (zero is reserved as null). This is
        safer than assuming all type-6 records have the same order as the buffers.
        """
        result = {}
        for c in self.chunks:
            if c.type != 6 or c.size < 8:
                continue
            root, ib_ref = struct.unpack_from("<2I", self.data, self.data_base + c.off)
            ib_index = int(ib_ref) - 1
            if ib_ref == 0 or not (0 <= ib_index < len(self.chunks)):
                continue
            if self.chunks[ib_index].type != 3:
                continue
            if root >= len(self.chunks) or self.chunks[root].type != 9:
                continue
            material_index = root - 1
            if material_index >= 0 and self.chunks[material_index].type == 8:
                result[ib_index] = material_index
        return result

    def _ibs_from_records(self, meshes):
        """Give each mesh the index buffers its mesh record draws (type 4 -> type-6 draws ->
        type-3 buffers). Retail files list a mesh's index buffers right after its vertex
        buffer in draw order, but submeshes added by extend_model keep their buffers after
        every retail one, so the links decide."""
        n = len(self.chunks)
        by_dir = {b.dir_index: b for b in self.buffers}

        def link(c, word):
            if c.size < 4 * word + 4:
                return None
            v = struct.unpack_from("<I", self.data, self.data_base + c.off + 4 * word)[0]
            return v - 1 if 0 < v <= n else None

        found = {}
        for c in self.chunks:
            if c.type != 4 or c.size < 80:
                continue
            nsub = struct.unpack_from("<I", self.data, self.data_base + c.off)[0]
            if not 0 < nsub <= c.size // 4 - 20:
                continue
            vd = link(c, 4)
            if vd is None or self.chunks[vd].type != 5:
                continue
            vb = link(self.chunks[vd], 2)
            ibs = []
            for k in range(nsub):
                dr = link(c, 12 + k)
                ib = link(self.chunks[dr], 1) if dr is not None and self.chunks[dr].type == 6 else None
                if ib not in by_dir:
                    ibs = None
                    break
                ibs.append(by_dir[ib])
            if ibs and vb in by_dir:
                found[vb] = ibs
        if not found:
            return
        claimed = {b.dir_index for ibs in found.values() for b in ibs}
        for m in meshes:
            if m.vb.dir_index in found:
                m.ibs = list(found[m.vb.dir_index])
            else:
                m.ibs = [b for b in m.ibs if b.dir_index not in claimed]

    def _detect_layout24(self, m, n):
        """Pick the 24-byte variant: uv2 when the second pair mostly repeats UV0, colour when
        bytes 16..19 look like RGBA8 (opaque alpha or a handful of distinct values)."""
        raw = np.frombuffer(self.data, np.uint8, count=n * 24, offset=m.vb.off).reshape(n, 24)
        a, b = raw[:, 16:20], raw[:, 20:24]
        if np.mean(np.all(a == b, axis=1)) >= 0.5:
            return "uv2"
        distinct = len(np.unique(a.view("<u4")))
        if np.mean(a[:, 3] == 255) >= 0.9 or distinct <= max(4, n // 20):
            return "color"
        return "uv2"

    def _dtype(self, m):
        if m.stride == 24:
            return VERT24C_DTYPE if m.layout24 == "color" else VERT24U_DTYPE
        return {44: VERT44_DTYPE, 36: VERT_DTYPE, 28: VERT28_DTYPE, 20: VERT20_DTYPE,
                16: VERT16_DTYPE, 12: VERT12_DTYPE, 8: VERT8_DTYPE}[m.stride]

    def _score_vertex_layout(self, m, stride, tail=0):
        """Score ambiguous vertex layouts against normals, padding, colors and UV signatures.

        A few scene streams contain a 20-byte non-vertex trailer after complete 28-byte
        vertices. Tail is stripped only for candidate scoring/vertex count; bytes remain
        untouched for round-trip safety.
        """
        n = (m.vb.size - tail) // stride
        try:
            if stride == 44:
                v = np.frombuffer(self.data, VERT44_DTYPE, count=n, offset=m.vb.off)
                pos = v["pos"].astype(np.float64)
                nrm = v["nrm"].astype(np.float64)
                if not np.isfinite(pos).all() or not np.isfinite(nrm).all():
                    return -1e9
                lengths = np.linalg.norm(nrm, axis=1)
                vec_error = float(np.median(np.abs(lengths - 1.0)))
                pad_error = float(np.median(np.abs(v["p3"].astype(np.float64))))
                pad_error += float(np.median(np.abs(v["n3"].astype(np.float64))))
                if not np.isfinite(vec_error) or not np.isfinite(pad_error):
                    return -1e9
                opaque = float(np.mean(v["color"][:, 3] >= 250))
                uv_match = float(np.mean(np.all(v["uv"] == v["uv1"], axis=1)))
                return 8.0 - 4.0 * vec_error - 3.0 * pad_error + 0.75 * opaque + 0.25 * uv_match
            if stride == 36:
                v = np.frombuffer(self.data, VERT_DTYPE, count=n, offset=m.vb.off)
                arrays = [v[k].astype(np.float64) for k in ("pos", "nrm", "tan", "bit")]
                if not all(np.isfinite(a).all() for a in arrays):
                    return -1e9
                # Normals, tangents and bitangents are normalized in the source stream.
                vec_error = 0.0
                for k in ("nrm", "tan", "bit"):
                    lengths = np.linalg.norm(v[k].astype(np.float64), axis=1)
                    vec_error += float(np.median(np.abs(lengths - 1.0)))
                pad_error = float(np.median(np.abs(v["p3"].astype(np.float64))))
                pad_error += float(np.median(np.abs(v["n3"].astype(np.float64))))
                pad_error += float(np.median(np.abs(v["t3"].astype(np.float64))))
                pad_error += float(np.median(np.abs(v["b3"].astype(np.float64))))
                if not np.isfinite(vec_error) or not np.isfinite(pad_error):
                    return -1e9
                return 6.0 - 3.0 * vec_error - 2.0 * pad_error
            if stride == 28:
                v = np.frombuffer(self.data, VERT28_DTYPE, count=n, offset=m.vb.off)
                pos = v["pos"].astype(np.float64)
                nrm = v["nrm"].astype(np.float64)
                if not np.isfinite(pos).all() or not np.isfinite(nrm).all():
                    return -1e9
                lengths = np.linalg.norm(nrm, axis=1)
                vec_error = float(np.median(np.abs(lengths - 1.0)))
                pad_error = float(np.median(np.abs(v["p3"].astype(np.float64))))
                pad_error += float(np.median(np.abs(v["n3"].astype(np.float64))))
                if not np.isfinite(vec_error) or not np.isfinite(pad_error):
                    return -1e9
                # The confirmed 28-byte layout has unit normals, both zero pads, RGBA8,
                # and two equal signed fixed-point UV sets in the sample environment mesh.
                opaque = float(np.mean(v["color"][:, 3] >= 250))
                uv_match = float(np.mean(np.all(v["uv"] == v["uv1"], axis=1)))
                return 8.0 - 4.0 * vec_error - 3.0 * pad_error + 0.75 * opaque + 0.25 * uv_match
            if stride in (20, 24):
                v = np.frombuffer(self.data, VERT20_DTYPE if stride == 20 else VERT24U_DTYPE, count=n, offset=m.vb.off)
                pos = v["pos"].astype(np.float64)
                nrm = v["nrm"].astype(np.float64)
                if not np.isfinite(pos).all() or not np.isfinite(nrm).all():
                    return -1e9
                lengths = np.linalg.norm(nrm, axis=1)
                vec_error = float(np.median(np.abs(lengths - 1.0)))
                pad_error = float(np.median(np.abs(v["p3"].astype(np.float64))))
                pad_error += float(np.median(np.abs(v["n3"].astype(np.float64))))
                if not np.isfinite(vec_error) or not np.isfinite(pad_error):
                    return -1e9
                # Compared with misaligned 12/28-byte interpretations, this layout has
                # near-unit normal vectors and near-zero fourth-half padding fields.
                return 7.0 - 4.0 * vec_error - 3.0 * pad_error
            if stride in (16, 8):
                v = np.frombuffer(self.data, VERT16_DTYPE if stride == 16 else VERT8_DTYPE, count=n, offset=m.vb.off)
                pos = v["pos"].astype(np.float64)
                if not np.isfinite(pos).all():
                    return -1e9
                pad = float(np.median(np.abs(v["p3"].astype(np.float64))))
                # Same padding signal as the 12-byte layout; 16 also carries RGBA8 colour.
                return (3.5 if stride == 16 else 3.0) - 8.0 * pad
            v = np.frombuffer(self.data, VERT12_DTYPE, count=n, offset=m.vb.off)
            pos = v["pos"].astype(np.float64)
            if not np.isfinite(pos).all():
                return -1e9
            pad = float(np.median(np.abs(v["p3"].astype(np.float64))))
            # A strong structural signal: the fourth half-float is padding, not a coordinate.
            return 4.0 - 8.0 * pad
        except (ValueError, IndexError, FloatingPointError):
            return -1e9

    def _choose_mesh_stride(self, m, skin_sizes=()):
        max_index = max((self._index_max(b) for b in m.ibs), default=-1)
        # When the index buffers reference every vertex, the stride is simply buffer size
        # divided by vertex count. Scoring alone mistook ~1,700 retail meshes (24-byte read
        # as 12/20, 36-byte as 20/28), which imported as scrambled geometry.
        if max_index >= 0:
            used = np.unique(np.concatenate([
                np.frombuffer(self.data, "<u2", count=b.size // 2, offset=b.off) for b in m.ibs]))
            n = max_index + 1
            if len(used) == n:
                for tail in (0, 20):
                    if (m.vb.size - tail) % n == 0 and (m.vb.size - tail) // n in (44, 36, 28, 24, 20, 16, 12, 8):
                        stride = (m.vb.size - tail) // n
                        if tail and stride != 28:
                            continue
                        if self._score_vertex_layout(m, stride, tail) > -1e8:
                            m.stride, m.vertex_tail, m.nverts = stride, tail, n
                            if stride == 24:
                                m.layout24 = self._detect_layout24(m, n)
                            return
        candidates = []
        # Standard layouts require exact division. Two buffers in the supplied opening
        # scene are a verified exception: 20 trailing bytes follow a complete 28-byte
        # vertex stream. Allow that exact, observed trailer only for the 28-byte layout.
        for stride in (44, 36, 28, 24, 20, 16, 12, 8):
            tails = (0, 20) if stride == 28 else (0,)
            for tail in tails:
                payload_size = m.vb.size - tail
                if payload_size <= 0 or payload_size % stride:
                    continue
                nverts = payload_size // stride
                if max_index >= nverts:
                    continue
                # A matching skin stream is strong evidence only when its size matches
                # the actual vertex payload, not the full descriptor including trailer.
                score = self._score_vertex_layout(m, stride, tail)
                if nverts * SKIN_DTYPE.itemsize in set(int(x) for x in skin_sizes):
                    score += 8.0
                candidates.append((score, stride, tail, nverts))
        if not candidates:
            raise GfxError(
                "vertex buffer %d (size %d) has no supported 44/36/28/24/20/16/12/8-byte layout for maximum index %d"
                % (m.vb.dir_index, m.vb.size, max_index))
        candidates.sort(key=lambda row: (row[0], -row[2], row[1]), reverse=True)
        _score, m.stride, m.vertex_tail, m.nverts = candidates[0]
        if m.stride == 24:
            m.layout24 = self._detect_layout24(m, m.nverts)

    def find_meshes(self):
        meshes, pairs, cur, pending = [], [], None, None
        for b in self.buffers:
            if b.idx == 1:
                cur = MeshInfo(b)
                meshes.append(cur)
            elif b.idx == 2 and cur is not None:
                cur.ibs.append(b)
            elif b.idx == 10:
                pending = b
            elif b.idx == 20 and pending is not None:
                pairs.append((pending, b))
                pending = None

        self._ibs_from_records(meshes)
        skin_sizes = [sk.size for _ibm, sk in pairs]
        for m in meshes:
            self._choose_mesh_stride(m, skin_sizes)

        used = set()
        for m in meshes:
            for j, (ibm, sk) in enumerate(pairs):
                if (j not in used and sk.size == SKIN_DTYPE.itemsize * m.nverts
                        and ibm is not None and ibm.size % 64 == 0):
                    m.skin, m.ibm, m.pair_index = sk, ibm, j
                    used.add(j)
                    break
            if m.ibm is not None:
                nb = m.ibm.size // 64
                # Type-16 palette headers carry the skin-buffer directory reference in
                # header word 4. Counts alone are NOT unique: e.g. kit13 has two separate
                # 460-vertex / 33-bone meshes with different palette chunks. Selecting the
                # first equal-count palette gives one mesh the other's bone IDs.
                skin_dir = int(m.skin.dir_index) if m.skin is not None else -1
                palette_match = None
                for pc in self.palette_chunks:
                    if pc.size < 20:
                        continue
                    head = struct.unpack_from("<5I", self.data, self.data_base + pc.off)
                    if (head[0] == nb and head[1] == m.nverts and head[4] == skin_dir):
                        palette_match = pc
                        break
                if palette_match is not None:
                    words = struct.unpack_from("<%dI" % (palette_match.size // 4), self.data,
                                               self.data_base + palette_match.off)
                    if len(words) >= 5 + nb:
                        # Palette entries are 1-based node directory indices (0 = none), like
                        # the type-6 index-buffer links. VERIFIED: as 0-based, every bone's
                        # inverse-bind pose sits on the neighbouring node (kit01 470/470).
                        m.palette = [int(w) - 1 for w in words[5:5 + nb]]
                        m.palette_chunk_index = palette_match.index

        # Assign material by the type-6 draw record's explicit index-buffer link.
        # Older builds paired materials to buffers only by flattened order, which
        # could assign a valid but incorrect texture/specular set to a submesh.
        material_by_ib = self.submesh_material_map()
        for m in meshes:
            m.submesh_materials = [material_by_ib.get(b.dir_index) for b in m.ibs]
        # Type-4 records are in mesh order. The first word is the submesh count and
        # the third word is the scene-node ID which owns the mesh. Using this link is
        # important for rigid child pieces; the old importer discarded it entirely.
        node_records = [c for c in self.chunks if c.type == 4 and c.size >= 12]
        if len(node_records) == len(meshes):
            for m, c in zip(meshes, node_records):
                nsub, _flags, node_id = struct.unpack_from("<3I", self.data, self.data_base + c.off)
                if nsub == len(m.ibs):
                    # 1-based like the palette: as 1-based it always names a type-2 node record
                    # (2,868/2,868 sampled); as 0-based it hits material records.
                    m.node_id = int(node_id) - 1 if node_id else None
                    m.node_chunk_index = c.index
                    if c.size >= 16:
                        # Flags byte 1: low nibble = LOD level + 1 (0 = no LOD). VERIFIED on
                        # 3,747 models: total vertices never grow with the level in 98%.
                        flags = struct.unpack_from("<I", self.data, self.data_base + c.off + 12)[0]
                        m.lod = (flags >> 8) & 0xF
        return meshes

    def node_local_matrix(self, node_id):
        """Decode a type-2 node TRS record as a row-vector 4x4 matrix.

        The first 44 bytes contain position.xyz, an always-one pad, quaternion.xyzw,
        and scale.xyz. Extra bytes are node metadata and are not part of the TRS.
        Returns None if the node doesn't have a valid transform record.
        """
        if node_id is None or not (0 <= int(node_id) < len(self.chunks)):
            return None
        c = self.chunks[int(node_id)]
        if c.type != 2 or c.size < 44:
            return None
        x = np.frombuffer(self.data, dtype="<f4", count=11, offset=self.data_base + c.off).astype(np.float64)
        if not np.isfinite(x).all():
            return None
        t = x[0:3]
        q = x[4:8]
        scale = x[8:11]
        qlen = float(np.linalg.norm(q))
        if qlen < 1e-8 or not (0.0 < np.abs(scale).max() < 1.0e6):
            return None
        q = q / qlen
        qx, qy, qz, qw = q
        # Quaternion formula is written explicitly so the core parser doesn't depend
        # on scipy (which is unavailable in Blender's embedded Python).
        r_col = np.array([
            [1 - 2*(qy*qy + qz*qz), 2*(qx*qy - qz*qw), 2*(qx*qz + qy*qw)],
            [2*(qx*qy + qz*qw), 1 - 2*(qx*qx + qz*qz), 2*(qy*qz - qx*qw)],
            [2*(qx*qz - qy*qw), 2*(qy*qz + qx*qw), 1 - 2*(qx*qx + qy*qy)],
        ], dtype=np.float64)
        mat = np.eye(4, dtype=np.float64)
        # Positions and IBMs in this GFX2 are row-vector matrices (translation in row 3).
        mat[:3, :3] = np.diag(scale) @ r_col.T
        mat[3, :3] = t
        return mat

    def mesh_node_matrix(self, node_id, parents=None):
        """Build the node-relative transform for a rigid mesh, excluding the model root.

        Type-4 links identify the node; type-2 records store its local TRS; the 20SE
        table gives child->parent links. The outer node whose parent is node 0 is the
        file/model placement root, not part of the character's local mesh coordinates,
        so it is deliberately not multiplied into a mesh transform. If no hierarchy is
        available, the node's own local transform is still usable.
        """
        parents = parents or {}
        current = int(node_id) if node_id is not None else None
        if current is None:
            return np.eye(4, dtype=np.float64)
        world = np.eye(4, dtype=np.float64)
        seen = set()
        used = False
        while current is not None and current not in seen:
            seen.add(current)
            local = self.node_local_matrix(current)
            if local is None:
                break
            world = world @ local
            used = True
            parent = parents.get(current, -1)
            if parent < 0:
                break
            # Do not apply the scene/model placement root (typically node 1 -> node 0).
            if parents.get(parent, -1) == 0:
                break
            current = int(parent)
        return world if used else np.eye(4, dtype=np.float64)

    def read_vertices(self, m):
        if m.stride == 44:
            raw = np.frombuffer(self.data, VERT44_DTYPE, count=m.nverts, offset=m.vb.off)
            return {"pos": raw["pos"].astype(np.float64),
                    "nrm": raw["nrm"].astype(np.float64),
                    "uv": raw["uv"].copy(),
                    "tan": None, "bit": None,
                    "color": raw["color"].copy()}
        if m.stride == 36:
            raw = np.frombuffer(self.data, VERT_DTYPE, count=m.nverts, offset=m.vb.off)
            return {"pos": raw["pos"].astype(np.float64),
                    "nrm": raw["nrm"].astype(np.float64),
                    "uv": raw["uv"].copy(),
                    "tan": raw["tan"].astype(np.float64),
                    "bit": raw["bit"].astype(np.float64),
                    "color": None}
        if m.stride == 24:
            raw = np.frombuffer(self.data, self._dtype(m), count=m.nverts, offset=m.vb.off)
            return {"pos": raw["pos"].astype(np.float64),
                    "nrm": raw["nrm"].astype(np.float64),
                    "uv": raw["uv"].copy(),
                    "tan": None, "bit": None,
                    "color": raw["color"].copy() if m.layout24 == "color" else None}
        if m.stride == 20:
            raw = np.frombuffer(self.data, VERT20_DTYPE, count=m.nverts, offset=m.vb.off)
            return {"pos": raw["pos"].astype(np.float64),
                    "nrm": raw["nrm"].astype(np.float64),
                    "uv": raw["uv"].copy(),
                    "tan": None, "bit": None, "color": None}
        if m.stride == 28:
            raw = np.frombuffer(self.data, VERT28_DTYPE, count=m.nverts, offset=m.vb.off)
            return {"pos": raw["pos"].astype(np.float64),
                    "nrm": raw["nrm"].astype(np.float64),
                    "uv": raw["uv"].copy(),
                    "tan": None, "bit": None,
                    "color": raw["color"].copy()}
        if m.stride in (16, 8):
            raw = np.frombuffer(self.data, VERT16_DTYPE if m.stride == 16 else VERT8_DTYPE,
                                count=m.nverts, offset=m.vb.off)
            pos = raw["pos"].astype(np.float64)
            tris = self.read_submeshes(m)
            nrm = _vertex_normals(pos, np.concatenate(tris) if tris else np.zeros((0, 3), np.int64))
            return {"pos": pos, "nrm": nrm,
                    "uv": raw["uv"].copy() if m.stride == 16 else np.zeros((m.nverts, 2), np.int16),
                    "tan": None, "bit": None,
                    "color": raw["color"].copy() if m.stride == 16 else None}
        raw = np.frombuffer(self.data, VERT12_DTYPE, count=m.nverts, offset=m.vb.off)
        pos = raw["pos"].astype(np.float64)
        uv = raw["uv"].copy()
        tris = self.read_submeshes(m)
        nrm = _vertex_normals(pos, np.concatenate(tris) if tris else np.zeros((0, 3), np.int64))
        return {"pos": pos, "nrm": nrm, "uv": uv, "tan": None, "bit": None, "color": None}

    def read_skin(self, m):
        if m.skin is None:
            return None
        return np.frombuffer(self.data, SKIN_DTYPE, count=m.nverts, offset=m.skin.off)

    def read_ibm(self, m):
        if m.ibm is None:
            return None
        return np.frombuffer(self.data, "<f4", count=m.ibm.size // 4, offset=m.ibm.off).reshape(-1, 4, 4).astype(np.float64)

    def read_submeshes(self, m):
        out = []
        for b in m.ibs:
            if b.size % 6:
                raise GfxError("index buffer %d size is not a multiple of 6" % b.dir_index)
            t = np.frombuffer(self.data, "<u2", count=b.size // 2, offset=b.off).reshape(-1, 3).astype(np.int64)
            if t.size and t.max() >= m.nverts:
                raise GfxError("index buffer %d references vertex %d >= %d" % (b.dir_index, t.max(), m.nverts))
            out.append(t)
        return out

    # -- textures -------------------------------------------------------------
    def find_gxt(self, entry_hash=None, allow_fallback=True):
        # External type-17 references must resolve the exact resource entry. A fallback
        # to the first GXT is useful for a standalone one-texture file, but is dangerous
        # for a linked material because it can silently return another texture.
        if entry_hash is not None:
            for c in self.chunks:
                if c.hash == entry_hash and c.type == 3 and c.size == 16:
                    _, _, off, size = struct.unpack_from("<4I", self.data, self.data_base + c.off)
                    start = self.bulk_base + off
                    if start + size <= len(self.data) and bytes(self.data[start:start + 4]) == b"GXT\x00":
                        return bytes(self.data[start:start + size])
            if not allow_fallback:
                return None
        for b in self.buffers:
            if bytes(self.data[b.off:b.off + 4]) == b"GXT\x00":
                return bytes(self.data[b.off:b.off + b.size])
        return None

    def find_embedded_skel(self):
        """Return an embedded 20SE hierarchy, if this GFX2 has one."""
        for b in self.buffers:
            if b.idx == 19 and bytes(self.data[b.off:b.off + 4]) == b"20SE":
                raw = bytes(self.data[b.off:b.off + b.size])
                try:
                    parse_skel(raw)
                    return raw
                except GfxError:
                    continue
        # A few builds don't tag the hierarchy buffer with role 19 consistently.
        for b in self.buffers:
            if bytes(self.data[b.off:b.off + 4]) == b"20SE":
                raw = bytes(self.data[b.off:b.off + b.size])
                try:
                    parse_skel(raw)
                    return raw
                except GfxError:
                    continue
        return None

    # -- in-place patching ----------------------------------------------------
    def write_vertices(self, m, pos=None, nrm=None, uv=None, tan=None, bit=None, color=None):
        """Patch supported vertex streams in place while preserving unrelated bytes."""
        if m.stride in (16, 8):
            v = np.frombuffer(self.data, VERT16_DTYPE if m.stride == 16 else VERT8_DTYPE,
                              count=m.nverts, offset=m.vb.off)
            if pos is not None:
                p = np.asarray(pos, np.float64)
                if p.shape != (m.nverts, 3) or not np.isfinite(p).all() or np.abs(p).max(initial=0.0) > 65504.0:
                    raise GfxError("positions must be finite (nverts, 3) values within half-float range")
                changed = np.abs(p - v["pos"].astype(np.float64)) > 1.0e-6
                if changed.any():
                    v["pos"][changed] = p.astype("<f2")[changed]
            if m.stride == 16 and uv is not None:
                q = np.clip(np.rint(np.asarray(uv, np.float64) * UV_SCALE), -32768, 32767).astype("<i2")
                rows = (q != v["uv"]).any(1)
                if rows.any():
                    v["uv"][rows] = q[rows]
            if m.stride == 16 and color is not None:
                c = np.asarray(color, np.float64)
                if c.shape != (m.nverts, 4) or not np.isfinite(c).all():
                    raise GfxError("vertex colors must be finite (nverts, 4) values")
                if c.size and c.max() <= 1.0 + 1e-6:
                    c = c * 255.0
                q = np.clip(np.rint(c), 0, 255).astype(np.uint8)
                rows = (q != v["color"]).any(1)
                if rows.any():
                    v["color"][rows] = q[rows]
            return

        if m.stride == 12:
            v = np.frombuffer(self.data, VERT12_DTYPE, count=m.nverts, offset=m.vb.off)
            if pos is not None:
                p = np.asarray(pos, np.float64)
                if p.shape != (m.nverts, 3) or not np.isfinite(p).all() or np.abs(p).max(initial=0.0) > 65504.0:
                    raise GfxError("compact positions must be finite (nverts, 3) values within half-float range")
                # Undoing a rigid node transform requires a matrix inverse. Float32 Blender
                # coordinates can leave ~1e-7 noise around exact zeroes; quantizing those
                # values used to change valid half-float bits on an untouched round trip.
                # Preserve each original component unless the actual edit exceeds this
                # conversion-noise tolerance, and update components individually so noise in
                # neighboring coordinates cannot leak into a changed row.
                old = v["pos"].astype(np.float64)
                changed = np.abs(p - old) > 1.0e-6
                if changed.any():
                    qpos = p.astype("<f2")
                    v["pos"][changed] = qpos[changed]
            if uv is not None:
                q = np.clip(np.rint(np.asarray(uv, np.float64) * UV_SCALE), -32768, 32767).astype("<i2")
                rows = (q != v["uv"]).any(1)
                if rows.any():
                    v["uv"][rows] = q[rows]
            # This compact layout does not store normals, colors, or tangent frames.
            return

        if m.stride == 44:
            v = np.frombuffer(self.data, VERT44_DTYPE, count=m.nverts, offset=m.vb.off)
            if pos is not None:
                p = np.asarray(pos, np.float64)
                if p.shape != (m.nverts, 3) or not np.isfinite(p).all() or np.abs(p).max(initial=0.0) > 65504.0:
                    raise GfxError("44-byte positions must be finite (nverts, 3) values within half-float range")
                changed = np.abs(p - v["pos"].astype(np.float64)) > 1.0e-6
                if changed.any(): v["pos"][changed] = p.astype("<f2")[changed]
            if nrm is not None:
                nn = np.asarray(nrm, np.float64)
                if nn.shape != (m.nverts, 3) or not np.isfinite(nn).all():
                    raise GfxError("44-byte normals must be finite (nverts, 3) values")
                changed = np.abs(nn - v["nrm"].astype(np.float64)) > 2e-3
                if changed.any(): v["nrm"][changed] = nn.astype("<f2")[changed]
            if uv is not None:
                u = np.asarray(uv, np.float64)
                if u.shape != (m.nverts, 2) or not np.isfinite(u).all():
                    raise GfxError("UV values must be finite (nverts, 2) values")
                duplicate_uv_sets = np.array_equal(v["uv1"], v["uv"])
                q = np.clip(np.rint(u * UV_SCALE), -32768, 32767).astype("<i2")
                rows = (q != v["uv"]).any(1)
                if rows.any():
                    v["uv"][rows] = q[rows]
                    if duplicate_uv_sets:
                        v["uv1"][rows] = q[rows]
            if color is not None:
                c = np.asarray(color, np.float64)
                if c.shape != (m.nverts, 4) or not np.isfinite(c).all():
                    raise GfxError("vertex colors must be finite (nverts, 4) values")
                if c.size and c.max() <= 1.0 + 1e-6: c = c * 255.0
                q = np.clip(np.rint(c), 0, 255).astype(np.uint8)
                rows = (q != v["color"]).any(1)
                if rows.any(): v["color"][rows] = q[rows]
            return

        if m.stride in (20, 24):
            v = np.frombuffer(self.data, self._dtype(m), count=m.nverts, offset=m.vb.off)
            duplicate_uv_sets = m.stride == 24 and m.layout24 == "uv2" and np.array_equal(v["uv"], v["uv1"])
            if pos is not None:
                p = np.asarray(pos, np.float64)
                if p.shape != (m.nverts, 3) or not np.isfinite(p).all() or np.abs(p).max(initial=0.0) > 65504.0:
                    raise GfxError("20-byte positions must be finite (nverts, 3) values within half-float range")
                changed = np.abs(p - v["pos"].astype(np.float64)) > 1.0e-6
                if changed.any():
                    v["pos"][changed] = p.astype("<f2")[changed]
            if nrm is not None:
                nn = np.asarray(nrm, np.float64)
                if nn.shape != (m.nverts, 3) or not np.isfinite(nn).all():
                    raise GfxError("20-byte normals must be finite (nverts, 3) values")
                changed = np.abs(nn - v["nrm"].astype(np.float64)) > 2e-3
                if changed.any():
                    v["nrm"][changed] = nn.astype("<f2")[changed]
            if uv is not None:
                u = np.asarray(uv, np.float64)
                if u.shape != (m.nverts, 2) or not np.isfinite(u).all():
                    raise GfxError("UV values must be finite (nverts, 2) values")
                q = np.clip(np.rint(u * UV_SCALE), -32768, 32767).astype("<i2")
                rows = (q != v["uv"]).any(1)
                if rows.any():
                    v["uv"][rows] = q[rows]
                    if duplicate_uv_sets:
                        v["uv1"][rows] = q[rows]
            if color is not None and m.stride == 24 and m.layout24 == "color":
                c = np.asarray(color, np.float64)
                if c.shape != (m.nverts, 4) or not np.isfinite(c).all():
                    raise GfxError("vertex colors must be finite (nverts, 4) values")
                if c.size and c.max() <= 1.0 + 1e-6:
                    c = c * 255.0
                q = np.clip(np.rint(c), 0, 255).astype(np.uint8)
                rows = (q != v["color"]).any(1)
                if rows.any():
                    v["color"][rows] = q[rows]
            return

        if m.stride == 28:
            v = np.frombuffer(self.data, VERT28_DTYPE, count=m.nverts, offset=m.vb.off)
            if pos is not None:
                p = np.asarray(pos, np.float64)
                if p.shape != (m.nverts, 3) or not np.isfinite(p).all() or np.abs(p).max(initial=0.0) > 65504.0:
                    raise GfxError("28-byte positions must be finite (nverts, 3) values within half-float range")
                changed = np.abs(p - v["pos"].astype(np.float64)) > 1.0e-6
                if changed.any():
                    v["pos"][changed] = p.astype("<f2")[changed]
            if nrm is not None:
                nn = np.asarray(nrm, np.float64)
                if nn.shape != (m.nverts, 3) or not np.isfinite(nn).all():
                    raise GfxError("28-byte normals must be finite (nverts, 3) values")
                changed = np.abs(nn - v["nrm"].astype(np.float64)) > 2e-3
                if changed.any():
                    v["nrm"][changed] = nn.astype("<f2")[changed]
            if uv is not None:
                u = np.asarray(uv, np.float64)
                if u.shape != (m.nverts, 2) or not np.isfinite(u).all():
                    raise GfxError("UV values must be finite (nverts, 2) values")
                q = np.clip(np.rint(u * UV_SCALE), -32768, 32767).astype("<i2")
                duplicate_uv_sets = np.array_equal(v["uv"], v["uv1"])
                rows = (q != v["uv"]).any(1)
                if rows.any():
                    v["uv"][rows] = q[rows]
                    if duplicate_uv_sets:
                        v["uv1"][rows] = q[rows]
            if color is not None:
                c = np.asarray(color, np.float64)
                if c.shape != (m.nverts, 4) or not np.isfinite(c).all():
                    raise GfxError("vertex colors must be finite (nverts, 4) values")
                if c.size and c.max() <= 1.0 + 1e-6:
                    c = c * 255.0
                q = np.clip(np.rint(c), 0, 255).astype(np.uint8)
                rows = (q != v["color"]).any(1)
                if rows.any():
                    v["color"][rows] = q[rows]
            # This format has no tangent frame. The second UV set is kept in sync only
            # when it exactly duplicated UV0 in the source data.
            return

        v = np.frombuffer(self.data, VERT_DTYPE, count=m.nverts, offset=m.vb.off)

        def put(field, new, tol):
            new = np.asarray(new, np.float64)
            if new.shape != v[field].shape or not np.isfinite(new).all():
                raise GfxError("%s values have an invalid shape or contain non-finite values" % field)
            # Use per-component masks to preserve original payload bits for values which
            # only differ by float32 / coordinate-conversion noise.
            changed = np.abs(new - v[field].astype(np.float64)) > tol
            if changed.any():
                q = new.astype("<f2")
                v[field][changed] = q[changed]

        if pos is not None:
            if not np.isfinite(pos).all() or np.abs(pos).max(initial=0.0) > 65000:
                raise GfxError("vertex coordinates exceed half-float range or are non-finite")
            put("pos", pos, 1.0e-6)
        if nrm is not None:
            put("nrm", nrm, 2e-3)
        if tan is not None:
            put("tan", tan, 2e-3)
        if bit is not None:
            put("bit", bit, 2e-3)
        if uv is not None:
            q = np.clip(np.rint(np.asarray(uv, np.float64) * UV_SCALE), -32768, 32767).astype("<i2")
            rows = (q != v["uv"]).any(1)
            if rows.any():
                v["uv"][rows] = q[rows]

    def write_skin(self, m, weights, bones):
        if m.skin is None:
            raise GfxError("this mesh has no skin stream")
        s = np.frombuffer(self.data, SKIN_DTYPE, count=m.nverts, offset=m.skin.off)
        s["w"] = weights.astype("<f4")
        s["i"] = bones.astype("<u2")


def _unit(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def _vertex_normals(pos, tris):
    """Area-weighted fallback normals for compact streams that store no normal."""
    pos = np.asarray(pos, np.float64)
    out = np.zeros_like(pos)
    tris = np.asarray(tris, np.int64).reshape(-1, 3) if np.size(tris) else np.zeros((0, 3), np.int64)
    if len(tris):
        p0, p1, p2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
        face = np.cross(p1 - p0, p2 - p0)
        for k in range(3):
            np.add.at(out, tris[:, k], face)
    length = np.linalg.norm(out, axis=1)
    zero = length < 1e-12
    if np.any(zero):
        out[zero] = (0.0, 1.0, 0.0)  # game-space Y-up fallback for unreferenced vertices
    return _unit(out)


def _proper_triangles(tris):
    """Drop zero-area index triangles (repeated vertex), which Blender can't hold."""
    tris = np.asarray(tris)
    if not len(tris):
        return tris
    keep = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])
    return tris if keep.all() else tris[keep]


def compute_tangents(pos, nrm, uv, tris):
    """Per-vertex tangent (dP/du) and bitangent (dP/dv), matching the game's stored convention (VERIFIED)."""
    p0, p1, p2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    d1, d2 = uv[tris[:, 1]] - uv[tris[:, 0]], uv[tris[:, 2]] - uv[tris[:, 0]]
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    ok = np.abs(det) > 1e-12
    r = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)[:, None]
    tu = _unit((e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * r)
    tv = _unit((e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * r)
    area = np.linalg.norm(np.cross(e1, e2), axis=1)[:, None]
    T, B = np.zeros_like(pos), np.zeros_like(pos)
    for k in range(3):
        np.add.at(T, tris[:, k], tu * area)
        np.add.at(B, tris[:, k], tv * area)
    T = _unit(T - nrm * (T * nrm).sum(1, keepdims=True))
    B = _unit(B - nrm * (B * nrm).sum(1, keepdims=True))
    return T, B


# -- skeleton ---------------------------------------------------------------------------
def _skel_rel(data, field):
    """Header offsets in 20SE are relative to the field that stores them (0 = absent)."""
    value = struct.unpack_from("<I", data, field)[0]
    return field + value if value else None


def gfx_node_hashes(gfx):
    """GFX node id (type-2 directory index) -> node name hash, stored at record +0x3C."""
    out = {}
    if gfx is None:
        return out
    for c in gfx.chunks:
        if c.type == 2 and c.size >= 0x40:
            out[c.index] = struct.unpack_from("<I", gfx.data, gfx.data_base + c.off + 0x3C)[0]
    return out


def parse_skel_resource(data, gfx=None):
    """Parse a 20SE (EAF .skel) skeleton; with `gfx`, return it in that model's node IDs.

    Layout (VERIFIED against the EBOOT's skeleton accessors at 0x81043c7a/0x81043d08 and
    on every retail eaf/*.skel); offsets marked rel are relative to their own field:
      0x00 '20SE' | 0x04 file size | 0x10 u16 node count N | 0x12 u16 pair count
      0x18 rel -> N local TRS records, 48 bytes: rotation xyzw | translation xyz,1 | scale xyz,1
      0x1C rel -> N u16 parent indices (0xFFFF = root; parents always precede children)
      0x20 rel -> N u32 node name hashes (FNV-1a)
      0x24/0x28 rel -> pair-count u32 hash pairs (lookup table used by the animation system)
    Record i belongs to skeleton node i. A model refers to nodes by its own directory
    index, so skeleton nodes are mapped to GFX nodes by name hash (GFX node record +0x3C).
    For kit01/kit13/cro01 the mapped skeleton TRS equals the GFX node TRS exactly.
    Without a model, IDs stay skeleton indices and pose_node_mapping_verified is False.
    """
    data = bytes(data)
    if len(data) < 0x40 or data[:4] != b"20SE":
        raise GfxError("not a .skel file (expected '20SE' magic)")
    declared_size = struct.unpack_from("<I", data, 0x04)[0]
    if declared_size not in (0, len(data)):
        raise GfxError(".skel size mismatch: header says %d bytes, file has %d" % (declared_size, len(data)))
    count = struct.unpack_from("<H", data, 0x10)[0]
    trs_off, par_off, hash_off = _skel_rel(data, 0x18), _skel_rel(data, 0x1C), _skel_rel(data, 0x20)
    if not count or None in (trs_off, par_off, hash_off):
        raise GfxError(".skel has no nodes")
    if (trs_off + 48 * count > len(data) or par_off + 2 * count > len(data)
            or hash_off + 4 * count > len(data)):
        raise GfxError(".skel tables run past the end of the file")
    recs = np.frombuffer(data, "<f4", count=12 * count, offset=trs_off).reshape(count, 12).astype(np.float64)
    parent_index = struct.unpack_from("<%dH" % count, data, par_off)
    hashes = struct.unpack_from("<%dI" % count, data, hash_off)
    qnorm = np.linalg.norm(recs[:, 0:4], axis=1)
    if not np.isfinite(recs).all() or np.abs(qnorm - 1.0).max() > 0.02:
        raise GfxError(".skel transform records are not unit quaternions; unknown variant")
    for i, p in enumerate(parent_index):
        if p != 0xFFFF and p >= i:
            raise GfxError(".skel parent table is not in parent-before-child order (node %d -> %d)" % (i, p))

    # Skeleton index -> node ID: the model's node by name hash, else a stable ID above all
    # model nodes so unmatched skeleton-only bones never collide with real model IDs.
    model_hashes = gfx_node_hashes(gfx)
    by_hash = {h: gid for gid, h in model_hashes.items()}
    base_id = max(len(gfx.chunks) if gfx is not None else 0, 0)
    ids, mapped = [], 0
    for i, h in enumerate(hashes):
        if h in by_hash:
            ids.append(by_hash[h])
            mapped += 1
        else:
            ids.append(base_id + i)
    verified = gfx is not None and mapped >= max(1, count // 2)

    # Independent check: mapped skeleton TRS against the model's own node TRS records.
    trs_matches = 0
    if gfx is not None:
        for i, gid in enumerate(ids):
            if gid >= base_id:
                continue
            c = gfx.chunks[gid]
            x = np.frombuffer(gfx.data, "<f4", count=11, offset=gfx.data_base + c.off).astype(np.float64)
            q = recs[i, 0:4]
            if (np.abs(x[0:3] - recs[i, 4:7]).max() < 1e-4 and np.abs(x[8:11] - recs[i, 8:11]).max() < 1e-4
                    and min(np.abs(x[4:8] - q).max(), np.abs(x[4:8] + q).max()) < 1e-4):
                trs_matches += 1

    parents, roots = {}, []
    for i, p in enumerate(parent_index):
        if p == 0xFFFF:
            roots.append(ids[i])
        else:
            parents[ids[i]] = ids[p]
    pose_records = []
    for i in range(count):
        pose_records.append({
            "offset": trs_off + 48 * i,
            "skeleton_index": i,
            "node_id": ids[i],
            "name_hash": hashes[i],
            "parent_id": ids[parent_index[i]] if parent_index[i] != 0xFFFF else 0xFFFF,
            "rotation_xyzw": tuple(float(v) for v in recs[i, 0:4]),
            "translation_xyzw": tuple(float(v) for v in recs[i, 4:8]),
            "scale": tuple(float(v) for v in recs[i, 8:12]),
            "quaternion_norm": float(qnorm[i]),
        })
    return {
        "magic": "20SE",
        "size": len(data),
        "declared_size": declared_size,
        "node_count": count,
        "parents": parents,
        "root_records": roots,
        "parent_conflicts": [],
        "pose_start": trs_off,
        "pose_record_stride": 48,
        "pose_records": pose_records,
        "pose_node_ids": list(ids),
        "pose_quaternion_norm_range": (float(qnorm.min()), float(qnorm.max())),
        "pose_node_mapping_verified": bool(verified),
        "model_nodes_matched": mapped,
        "model_trs_matches": trs_matches,
        "name_hashes": {ids[i]: hashes[i] for i in range(count)},
        "extra_node_ids": [],
        "extra_parent_mapping_verified": False,
        "nodes_without_local_trs": [],
    }


def parse_skel(data, gfx=None):
    """Return child node -> parent node (model node IDs when `gfx` is given)."""
    return parse_skel_resource(data, gfx)["parents"]


def merge_skeleton_hierarchies(primary_resource, fallback_resource):
    """Merge two parsed hierarchies, preserving every edge in the primary resource.

    External EAF .skel edges are primary for shared nodes. A model's embedded hierarchy
    fills node IDs that the shared skeleton doesn't define (notably costume-specific IDs
    above 192). Root records in the primary explicitly remove fallback parents.
    """
    primary_resource = primary_resource or {"parents": {}, "root_records": []}
    fallback_resource = fallback_resource or {"parents": {}, "root_records": []}
    merged = dict(fallback_resource.get("parents", {}))
    for node in primary_resource.get("root_records", []):
        merged.pop(int(node), None)
    merged.update(primary_resource.get("parents", {}))
    return merged


def skeleton_world_matrices_from_trs(resource):
    """Build row-vector world matrices from EAF local TRS records.

    Only records with an independently verified positional node mapping are used.
    This is intentionally separate from GFX inverse-bind matrices: those remain the
    authoritative matrices for weighted bones, while EAF TRS creates missing hierarchy
    bones and provides a frame to align them to the mesh's bind coordinate space.
    """
    if not resource or not resource.get("pose_node_mapping_verified"):
        return {}
    local = {}
    for rec in resource.get("pose_records", []):
        if "node_id" not in rec:
            continue
        q = np.asarray(rec.get("rotation_xyzw", (0, 0, 0, 1)), np.float64)
        sc = np.asarray(rec.get("scale", (1, 1, 1, 1))[:3], np.float64)
        t = np.asarray(rec.get("translation_xyzw", (0, 0, 0, 1))[:3], np.float64)
        if q.shape != (4,) or sc.shape != (3,) or t.shape != (3,):
            continue
        qn = float(np.linalg.norm(q))
        if not np.isfinite(q).all() or not np.isfinite(sc).all() or not np.isfinite(t).all() or qn < 1e-8:
            continue
        x, y, z, w = q / qn
        r_col = np.array([
            [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
            [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
            [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
        ], dtype=np.float64)
        mat = np.eye(4, dtype=np.float64)
        # EAF TRS and the GFX inverse-bind matrices are stored in row-vector form.
        mat[:3, :3] = np.diag(sc) @ r_col.T
        mat[3, :3] = t
        local[int(rec["node_id"])] = mat

    parents = resource.get("parents", {})
    world, visiting = {}, set()
    def resolve(node):
        if node in world:
            return world[node]
        if node not in local or node in visiting:
            return local.get(node, np.eye(4, dtype=np.float64))
        visiting.add(node)
        parent = int(parents.get(node, -1))
        if parent in local:
            value = local[node] @ resolve(parent)
        else:
            value = local[node].copy()
        visiting.discard(node)
        world[node] = value
        return value
    for node in local:
        resolve(node)
    return world


def complete_node_world_from_skeleton(reference_world, resource):
    """Add missing bones from EAF TRS, aligning them to GFX inverse-bind anchors.

    Existing matrices from inverse bind data are never overwritten. This preserves
    skinning while ensuring that all mapped EAF transform nodes are actual armature
    bones instead of merely being written into custom properties.
    """
    base = {int(k): np.asarray(v, np.float64).copy() for k, v in (reference_world or {}).items()}
    skel_world = skeleton_world_matrices_from_trs(resource)
    if not skel_world:
        return base, {"trs_count": 0, "added_bones": 0, "anchor_count": 0, "median_error": None, "aligned": False}
    shared = sorted(set(base) & set(skel_world))
    rot = np.eye(3, dtype=np.float64)
    scale = 1.0
    trans = np.zeros(3, dtype=np.float64)
    median_error = None
    aligned = False
    if len(shared) >= 3:
        P = np.asarray([skel_world[n][3, :3] for n in shared], np.float64)
        Q = np.asarray([base[n][3, :3] for n in shared], np.float64)
        p0, q0 = P.mean(axis=0), Q.mean(axis=0)
        X, Y = P - p0, Q - q0
        # Robustly reject outlier anchors (e.g. an action-pose .skel mistakenly mixed
        # with a base mesh) then estimate the row-vector rigid/similarity transform.
        mask = np.ones(len(shared), dtype=bool)
        for _ in range(4):
            if int(mask.sum()) < 3:
                break
            U, singular, Vt = np.linalg.svd(X[mask].T @ Y[mask])
            D = np.eye(3)
            D[2, 2] = 1.0 if np.linalg.det(U @ Vt) >= 0 else -1.0
            rot = U @ D @ Vt
            denom = float(np.sum(X[mask] ** 2))
            scale = float(np.sum(singular * np.diag(D)) / denom) if denom > 1e-12 else 1.0
            if not (0.25 <= scale <= 4.0):
                scale = 1.0
            trans = q0 - scale * (p0 @ rot)
            err = np.linalg.norm((P @ rot) * scale + trans - Q, axis=1)
            med = float(np.median(err[mask]))
            cutoff = max(0.035, med * 2.5)
            new_mask = err <= cutoff
            if int(new_mask.sum()) < 3 or np.array_equal(new_mask, mask):
                break
            mask = new_mask
        err = np.linalg.norm((P @ rot) * scale + trans - Q, axis=1)
        median_error = float(np.median(err))
        aligned = np.isfinite(rot).all() and np.isfinite(trans).all() and np.isfinite(scale)
    elif len(shared):
        # Not enough points to solve rotation: keep the source axes and only align origin.
        P = np.asarray([skel_world[n][3, :3] for n in shared], np.float64)
        Q = np.asarray([base[n][3, :3] for n in shared], np.float64)
        trans = Q.mean(axis=0) - P.mean(axis=0)
        aligned = True

    added = 0
    for node, M0 in skel_world.items():
        if node in base:
            continue
        M = M0.copy()
        if aligned:
            M[:3, :3] = M[:3, :3] @ rot * scale
            M[3, :3] = M[3, :3] @ rot * scale + trans
        if np.isfinite(M).all():
            base[node] = M
            added += 1
    return base, {"trs_count": len(skel_world), "added_bones": added,
                  "anchor_count": len(shared), "median_error": median_error, "aligned": aligned}


def skeleton_hierarchy_agreement(a_resource, b_resource):
    """Fraction of shared child IDs whose parent edge agrees between two hierarchies."""
    if not a_resource or not b_resource:
        return 0.0
    a = a_resource.get("parents", {})
    b = b_resource.get("parents", {})
    common = set(a) & set(b)
    return (sum(1 for node in common if a[node] == b[node]) / float(len(common))) if common else 0.0


def select_anim_segment(parsed_or_data, frame_index):
    """Select the runtime 40AE segment for an integer frame index.

    At EBOOT VA 0x8133C786..0x8133C82C the engine searches the first u16 of
    the lookup records using a binary search, then stores both u16 fields of the
    selected record and uses its index to select the corresponding 8-byte
    descriptor. This function mirrors that observed selection for ordinary
    non-negative frame indices.
    """
    parsed = parse_anim_header(parsed_or_data) if isinstance(parsed_or_data, (bytes, bytearray, memoryview)) else parsed_or_data
    pairs = parsed["lookup_pairs"]
    if not pairs:
        raise GfxError(".anim has no lookup entries")
    frame = max(0, int(frame_index)) & 0xFFFF
    lo, hi = 0, len(pairs)
    while lo < hi:
        mid = (lo + hi) // 2
        if pairs[mid]["field_u16_a"] <= frame:
            lo = mid + 1
        else:
            hi = mid
    idx = max(0, lo - 1)
    pair = pairs[idx]
    descriptor = parsed["descriptors"][idx]
    return {
        "frame_index": frame,
        "segment_index": idx,
        "lookup_first_u16": pair["field_u16_a"],
        "lookup_second_u16_opaque": pair["field_u16_b"],
        "descriptor_offset": descriptor["payload_offset"],
        "descriptor_length_argument": descriptor["runtime_length_argument"],
    }


def select_anim_segment_at_time(parsed_or_data, time_seconds):
    """Mirror the EBOOT's frame selection: unsigned truncation of max(0,time*fps)."""
    parsed = parse_anim_header(parsed_or_data) if isinstance(parsed_or_data, (bytes, bytearray, memoryview)) else parsed_or_data
    t = float(time_seconds)
    if not np.isfinite(t):
        raise GfxError("animation time must be finite")
    scaled = max(0.0, t * parsed["fps"])
    # EBOOT vcvt.u32.f32 followed by UXTH: truncation and low-16-bit index.
    frame = int(scaled) & 0xFFFF
    return select_anim_segment(parsed, frame)


def extract_anim_segment_candidate(data, segment_index):
    """Return the raw source-range candidate referenced by one 40AE descriptor.

    The EBOOT code at VA 0x8133C830 reads descriptor +2 and +4 and passes them
    to an external helper. This byte slice is useful for analysis, but the exact
    helper semantics and curve payload codec are not yet independently proven.
    The candidate ranges can overlap; callers must not assume separate files.
    """
    raw = bytes(data)
    parsed = parse_anim_header(raw)
    idx = int(segment_index)
    if idx < 0 or idx >= len(parsed["descriptors"]):
        raise GfxError("animation segment index %d is out of range" % idx)
    desc = parsed["descriptors"][idx]
    start = int(desc["payload_offset"])
    length = int(desc["runtime_length_argument"])
    end = start + length
    if start < 0x50 or start > len(raw) or end > len(raw):
        raise GfxError("animation segment %d candidate source range is outside the file" % idx)
    return raw[start:end]


def parse_anim_header(data):
    """Parse verified 40AE header, runtime segment selector and payload descriptors.

    EBOOT at 0x8133C754 verifies the magic. At 0x8133C786..0x8133C82C it
    computes frame=floor(max(0,time*fps)), searches the first u16 of the lookup
    pairs, stores both values from the chosen pair, then selects the descriptor
    of the same index. At 0x8133C830..0x8133C86A it loads the selected
    descriptor's u32 payload offset and u16 field at +2 and passes these as the
    source-offset and third argument to a runtime buffer helper. The exact
    semantics of the second lookup u16 and payload codec remain unresolved.
    """
    data = bytes(data)
    if len(data) < 0x60 or data[:4] != b"40AE":
        raise GfxError("not an EAF animation file (expected '40AE' magic)")
    duration = struct.unpack_from("<f", data, 0x04)[0]
    fps = struct.unpack_from("<f", data, 0x08)[0]
    frame_count = struct.unpack_from("<H", data, 0x10)[0]
    entry_count = struct.unpack_from("<H", data, 0x12)[0]
    payload_size = struct.unpack_from("<I", data, 0x50)[0]
    if not np.isfinite(duration) or not np.isfinite(fps) or not (0 < fps <= 240):
        raise GfxError("invalid .anim timing fields")
    payload_size_matches = (payload_size == len(data) - 0x50)

    descriptor_relative = struct.unpack_from("<I", data, 0x34)[0]
    lookup_relative = struct.unpack_from("<I", data, 0x38)[0]
    descriptor_base = 0x34 + descriptor_relative
    lookup_base = 0x38 + lookup_relative
    if entry_count > 4096:
        raise GfxError("unreasonable .anim descriptor count %d" % entry_count)
    if descriptor_base < 0x50 or descriptor_base + entry_count * 8 > len(data):
        raise GfxError(".anim descriptor table lies outside the file")
    if lookup_base < 0x50 or lookup_base + entry_count * 4 > len(data):
        raise GfxError(".anim lookup table lies outside the file")

    descriptors = []
    for i in range(entry_count):
        off = descriptor_base + i * 8
        field0, field2, data_offset = struct.unpack_from("<HHI", data, off)
        if data_offset and not (0x50 <= data_offset < len(data)):
            raise GfxError(".anim descriptor %d points outside the file (0x%X)" % (i, data_offset))
        copy_end = data_offset + field2 if data_offset and field2 else data_offset
        payload_header = None
        if data_offset and data_offset + 16 <= len(data):
            h0, h1, h2, h3 = struct.unpack_from("<4H", data, data_offset)
            u32_8, u32_12 = struct.unpack_from("<II", data, data_offset + 8)
            payload_header = {"u16_at_0": int(h0), "u16_at_2": int(h1), "u16_at_4": int(h2),
                              "u16_at_6": int(h3), "u32_at_8_opaque": int(u32_8), "u32_at_12_opaque": int(u32_12)}
        descriptors.append({
            "index": i,
            "file_offset": off,
            "field_u16_0": int(field0),
            "field_u16_2": int(field2),
            # Based on call-site register setup; retained as a candidate byte-count argument,
            # not asserted to be the encoded block's independent length.
            "runtime_length_argument": int(field2),
            "payload_offset": int(data_offset),
            "payload_runtime_end_candidate": int(copy_end),
            "payload_range_within_file": bool(data_offset and copy_end <= len(data)),
            "payload_header": payload_header,
            "payload_prefix_hex": data[data_offset:data_offset + 8].hex(" ") if data_offset else "",
            "payload_prefix_u16": list(struct.unpack_from("<4H", data, data_offset)) if data_offset and data_offset + 8 <= len(data) else [],
        })
    lookup_pairs = []
    for i in range(entry_count):
        a, b = struct.unpack_from("<HH", data, lookup_base + i * 4)
        lookup_pairs.append({"index": i, "file_offset": lookup_base + i * 4,
                             "field_u16_a": int(a), "field_u16_b": int(b)})

    # The initial table area is not a single array. On the supplied clip, the first
    # 60 u16s at 0x60 are followed by four u16 values at 0xD8, then a 194-entry
    # identity map at 0xE0 (0..193), followed by two 194 sentinels at 0x264.
    # Header u16 @0x24 is 194 and matches the identity-map length exactly.
    count_24 = struct.unpack_from("<H", data, 0x24)[0]
    node_list_60_end = 0x60 + 60 * 2
    node_list_60 = list(struct.unpack_from("<60H", data, 0x60)) if node_list_60_end <= len(data) else []
    metadata_d8 = list(struct.unpack_from("<4H", data, 0xD8)) if 0xE0 <= len(data) else []
    node_map_e0_end = 0xE0 + count_24 * 2
    node_index_map = list(struct.unpack_from("<%dH" % count_24, data, 0xE0)) if node_map_e0_end <= len(data) else []
    post_map_sentinels = list(struct.unpack_from("<2H", data, node_map_e0_end)) if node_index_map and node_map_e0_end + 4 <= len(data) else []
    node_index_map_identity = node_index_map == list(range(count_24))
    # 0x1E4 is byte offset of element 130 in the identity map, not a new table.
    identity_map_tail = list(struct.unpack_from("<%dH" % ((0x268 - 0x1E4) // 2), data, 0x1E4)) if 0x268 <= len(data) else []
    header_offsets_3c_4c = list(struct.unpack_from("<5I", data, 0x3C))
    header_offset_targets = []
    for header_off, target in zip((0x3C, 0x40, 0x44, 0x48, 0x4C), header_offsets_3c_4c):
        header_offset_targets.append({"header_offset": header_off, "raw_value": int(target),
                                      "target_in_file": bool(0 <= target < len(data)),
                                      "target_preview_hex": data[target:target + 8].hex(" ") if 0 <= target < len(data) else ""})

    # Compare candidate runtime ranges and report overlaps instead of assuming the descriptor
    # sizes delimit non-overlapping compressed blocks. In the sample, descriptor 0 overlaps
    # descriptor 1 by 0x170 bytes, which is itself useful evidence about the representation.
    overlaps = []
    for i, a in enumerate(descriptors):
        if not a["payload_offset"] or not a["runtime_length_argument"]:
            continue
        for b in descriptors[i + 1:]:
            if not b["payload_offset"] or not b["runtime_length_argument"]:
                continue
            begin = max(a["payload_offset"], b["payload_offset"])
            end = min(a["payload_runtime_end_candidate"], b["payload_runtime_end_candidate"])
            if begin < end:
                overlaps.append({"descriptor_a": a["index"], "descriptor_b": b["index"],
                                 "overlap_start": begin, "overlap_end": end, "overlap_bytes": end - begin})
    parsed = {
        "magic": "40AE",
        "size": len(data),
        "duration_last_frame_seconds": float(duration),
        "fps": float(fps),
        "frame_count_candidate": int(frame_count),
        "header_u16_0x12": int(entry_count),
        "header_u16_0x24": int(count_24),
        "header_u16_0x26": int(struct.unpack_from("<H", data, 0x26)[0]),
        "payload_size_field_0x50": payload_size,
        "payload_size_matches_file": payload_size_matches,
        "opaque_header_words_0x34_0x4c": list(struct.unpack_from("<7I", data, 0x34)),
        "descriptor_relative_offset_0x34": descriptor_relative,
        "descriptor_table_offset": descriptor_base,
        "lookup_relative_offset_0x38": lookup_relative,
        "lookup_table_offset": lookup_base,
        "entry_count": int(entry_count),
        "descriptors": descriptors,
        "lookup_pairs": lookup_pairs,
        "u16_node_list_0x60": node_list_60,
        "u16_node_list_0x60_end": node_list_60_end if node_list_60 else None,
        "u16_metadata_0xd8": metadata_d8,
        "u16_node_index_map_0xe0": node_index_map,
        "u16_node_index_map_0xe0_end": node_map_e0_end if node_index_map else None,
        "u16_node_index_map_count_matches_header_0x24": len(node_index_map) == count_24,
        "u16_node_index_map_is_identity": bool(node_index_map_identity),
        "u16_post_map_sentinels": post_map_sentinels,
        "u16_node_index_map_tail_0x1e4_to_0x268": identity_map_tail,
        "header_offset_fields_0x3c_to_0x4c": header_offset_targets,
        "candidate_payload_range_overlaps": overlaps,
        "curve_stream_decoded": False,
    }
    return parsed


def bone_world_matrices(gfx, meshes):
    """node id -> 4x4 world bind matrix (row-vector convention), from inverse(IBM)."""
    out = {}
    for m in meshes:
        ibm = gfx.read_ibm(m)
        if ibm is None or m.palette is None:
            continue
        for k, node in enumerate(m.palette):
            try:
                world = np.linalg.inv(ibm[k])
            except (np.linalg.LinAlgError, ValueError):
                continue
            if not np.isfinite(world).all():
                continue
            # Repeated palette entries across meshes are identical in the supplied files.
            # Keep the first stable source matrix, never average matrices/quaternions.
            if node not in out:
                out[int(node)] = world
    return out


# GXT texture formats, keyed by the 8-bit SceGxm base format (bits 24..31 of the full
# SceGxmTextureFormat). block = bytes per 4x4 texel region (0 = uncompressed RGBA8).
# 0x81 PVRTC 4bpp, 0x83 PVRTC-II 4bpp, 0x85 UBC1/DXT1, 0x86 UBC2/DXT3, 0x87 UBC3/DXT5,
# 0x0C U8U8U8U8. PVRTC(-II) and DXT1 all use 8 bytes per region, so size alone cannot
# tell them apart: always take the format from the header, never decode 0x83 as DXT1.
GXT_FORMATS = {0x81: ("PVRT4", 8), 0x83: ("PVRTCII4", 8), 0x85: ("DXT1", 8),
               0x86: ("DXT3", 16), 0x87: ("DXT5", 16), 0x0C: ("RGBA8", 0)}
GXT_FORMAT_CODES = {name: code for code, (name, _bs) in GXT_FORMATS.items()}
# SceGxmTextureType (top 3 bits): 0 swizzled, 2 cube, 3 linear, 4 tiled, 5 swizzled-arbitrary, 6 linear-strided
GXT_TYPE_NAMES = {0: "swizzled", 2: "cube", 3: "linear", 4: "tiled", 5: "swizzled-arbitrary", 6: "linear-strided"}


def _chain_size(w, h, bs, mips):
    total = 0
    for i in range(mips):
        lw, lh = max(1, w >> i), max(1, h >> i)
        if bs == 0:
            total += lw * lh * 4
        else:
            total += max(1, (lw + 3) // 4) * max(1, (lh + 3) // 4) * bs
    return total


def _mip_size(w, h, bs, level, fmt_name=None):
    lw, lh = max(1, w >> level), max(1, h >> level)
    if bs == 0:
        return lw * lh * 4
    if fmt_name in ("PVRT4", "PVRTCII4"):          # PVRTC needs at least 2x2 words (8x8 texels)
        return max(2, (lw + 3) // 4) * max(2, (lh + 3) // 4) * bs
    return max(1, (lw + 3) // 4) * max(1, (lh + 3) // 4) * bs


def parse_gxt(buf, index=0):
    """Parse texture `index` of a GXT container (versions 1, 2 and 3).

    Header: 'GXT\0' | version | count | data offset | data size | p4/p8 palette counts.
    Texture entries (0x20 bytes each) start at 0x20: data offset, data size, palette index, flags,
    then either the four raw SceGxmTexture control words (v1 = 0x10000001, v2 = 0x10000002)
    or type, format, u16 width, u16 height, u8 mip count (v3 = 0x10000003).
    Control words: word0 bit 31 = format bit 7, bits 17..20 = mip count - 1;
    word1 bits 29..31 = type, 24..28 = format bits 0..4. Swizzled textures store log2 width
    in word1 bits 16..19 and log2 height in bits 0..3; other types store width-1 in bits 12..23
    and height-1 in bits 0..11. Offsets in the result are relative to the GXT start.
    """
    if bytes(buf[:4]) != b"GXT\x00":
        raise GfxError("not a GXT texture")
    version, count = struct.unpack_from("<II", buf, 4)
    if not 0 <= index < count:
        raise GfxError("GXT has %d texture(s), no index %d" % (count, index))
    entry = 0x20 + 0x20 * index
    off, size, _pal, _flags = struct.unpack_from("<IIiI", buf, entry)
    if version == 0x10000003:
        typ_word, fmt_word, w, h, mips = struct.unpack_from("<IIHHB", buf, entry + 0x10)
        typ, code = typ_word >> 29, fmt_word >> 24
        mips = max(1, mips)
    elif version in (0x10000001, 0x10000002):
        w0, w1 = struct.unpack_from("<II", buf, entry + 0x10)
        typ = w1 >> 29
        code = ((w0 >> 31) << 7) | ((w1 >> 24) & 0x1F)
        mips = ((w0 >> 17) & 0xF) + 1
        if typ in (0, 2):
            w, h = 1 << ((w1 >> 16) & 0xF), 1 << (w1 & 0xF)
        else:
            w, h = ((w1 >> 12) & 0xFFF) + 1, (w1 & 0xFFF) + 1
    else:
        raise GfxError("unsupported GXT version 0x%08x" % version)
    if code not in GXT_FORMATS:
        raise GfxError("unsupported GXT format 0x%02x" % code)
    name, bs = GXT_FORMATS[code]
    if off + size > len(buf):
        raise GfxError("GXT texture data runs past the end of the file")
    # Keep only as many mips as the data holds (some files round the chain size up).
    while mips > 1 and sum(_mip_size(w, h, bs, i, name) for i in range(mips)) > size:
        mips -= 1
    return dict(format=name, code=code, block=bs, width=w, height=h, mips=mips, type=typ,
                version=version, entry_offset=entry, data_offset=off, data_size=size,
                data=bytes(buf[off:off + size]))


def gxt_mip_offsets(tex):
    """(offset, size, width, height) of each stored mip level inside tex['data']."""
    out, pos = [], 0
    for i in range(tex["mips"]):
        n = _mip_size(tex["width"], tex["height"], tex["block"], i, tex["format"])
        out.append((pos, n, max(1, tex["width"] >> i), max(1, tex["height"] >> i)))
        pos += n
    return out


def _morton(n_bits, count):
    i = np.arange(count, dtype=np.int64)
    x = np.zeros(count, np.int64)
    y = np.zeros(count, np.int64)
    for b in range(n_bits):
        x |= ((i >> (2 * b)) & 1) << b
        y |= ((i >> (2 * b + 1)) & 1) << b
    return x, y


def swizzle_coords(bw, bh):
    """(x, y) of each element in Vita swizzled (Morton) storage order, for a bw x bh grid.

    Elements are 4x4 blocks for compressed formats and pixels for RGBA8. Non-square grids
    are square Morton tiles laid out along the long axis. VERIFIED on kit01_body: Morton
    bit 0 is Y and bit 1 is X (seam ratio 1.18 vs 3.10 when swapped).
    """
    n = bw * bh
    s = min(bw, bh)
    i = np.arange(n)
    if s == 1:
        z = np.zeros(n, np.int64)
        return (i, z) if bw >= bh else (z, i)
    mx, my = _morton(int(np.log2(s)), s * s)
    tile, j = i // (s * s), i % (s * s)
    bx = np.where(bw >= bh, tile * s + my[j], my[j])
    by = np.where(bw >= bh, mx[j], tile * s + mx[j])
    return bx, by


def _rgb565(c):
    r = ((c >> 11) & 31) * 255 // 31
    g = ((c >> 5) & 63) * 255 // 63
    b = (c & 31) * 255 // 31
    return np.stack([r, g, b], -1).astype(np.int32)


def _dxt_color(blk, dxt1):
    c0 = blk[:, 0].astype(np.int32) | (blk[:, 1].astype(np.int32) << 8)
    c1 = blk[:, 2].astype(np.int32) | (blk[:, 3].astype(np.int32) << 8)
    p0, p1 = _rgb565(c0), _rgb565(c1)
    pal = np.zeros((len(blk), 4, 3), np.int32)
    pal[:, 0], pal[:, 1] = p0, p1
    four = (c0 > c1) | (not dxt1)
    pal[:, 2] = np.where(four[:, None], (2 * p0 + p1) // 3, (p0 + p1) // 2)
    pal[:, 3] = np.where(four[:, None], (p0 + 2 * p1) // 3, 0)
    bits = (blk[:, 4].astype(np.uint32) | (blk[:, 5].astype(np.uint32) << 8)
            | (blk[:, 6].astype(np.uint32) << 16) | (blk[:, 7].astype(np.uint32) << 24))
    idx = np.stack([(bits >> (2 * i)) & 3 for i in range(16)], 1).astype(np.int64)
    rgb = np.take_along_axis(pal, idx[:, :, None].repeat(3, 2), axis=1)
    alpha = np.where((~four)[:, None] & (idx == 3), 0, 255)
    return rgb, alpha


def _dxt5_alpha(blk):
    a0, a1 = blk[:, 0].astype(np.int32), blk[:, 1].astype(np.int32)
    bits = np.zeros(len(blk), np.uint64)
    for i in range(6):
        bits |= blk[:, 2 + i].astype(np.uint64) << np.uint64(8 * i)
    pal = np.zeros((len(blk), 8), np.int32)
    pal[:, 0], pal[:, 1] = a0, a1
    gt = a0 > a1
    for k in range(1, 7):
        pal[:, 1 + k] = np.where(gt, ((7 - k) * a0 + k * a1) // 7, np.where(k <= 4, ((5 - k) * a0 + k * a1) // 5, 0))
    pal[:, 7] = np.where(gt, pal[:, 7], 255)
    sel = np.stack([((bits >> np.uint64(3 * i)) & np.uint64(7)).astype(np.int64) for i in range(16)], 1)
    return np.take_along_axis(pal, sel, axis=1)


def _dxt3_alpha(blk):
    out = np.zeros((len(blk), 16), np.int32)
    for i in range(16):
        out[:, i] = ((blk[:, i // 2] >> (4 * (i % 2))) & 15) * 17
    return out


def _expand5_to8(v):
    v = np.asarray(v, dtype=np.int32)
    return ((v << 3) | (v >> 2)).astype(np.float64)


def _expand4_to5(v):
    v = np.asarray(v, dtype=np.int32)
    return (v << 1) | (v >> 3)


def _expand3_to5(v):
    v = np.asarray(v, dtype=np.int32)
    return (v << 2) | (v >> 1)


def _expand4_to8(v):
    v = np.asarray(v, dtype=np.int32)
    return ((v << 4) | v).astype(np.float64)


def _decode_pvrtc2_4bpp(tex, morton=True):
    """Decode game GXT format 3 (PVRTC-II 4bpp) to RGBA8.

    PVRTC-II words contain 32 bits of 2-bit modulation followed by a 32-bit
    endpoint field. Unlike UBC1/DXT1, neighboring words contribute interpolated
    endpoint colors. This game's PVRTC-II words are stored in the same Morton
    addressing pattern measured from its GXT samples, so unswizzle words before
    endpoint interpolation. The two uploaded *_nml samples use opaque endpoints
    and standard (M=0) or hard-transition (H=1,M=0) modes.
    """
    w, h = int(tex["width"]), int(tex["height"])
    if w < 4 or h < 4 or w % 4 or h % 4:
        raise GfxError("PVRTC-II 4bpp requires dimensions divisible by 4")
    bw, bh = w // 4, h // 4
    n = bw * bh
    raw = np.frombuffer(tex["data"], np.uint8, count=n * 8)
    if raw.size != n * 8:
        raise GfxError("truncated PVRTC-II 4bpp payload")
    raw = raw.reshape(n, 8)
    grid = _pvrtc_grid(raw, bw, bh, morton)
    mod = np.frombuffer(grid[:, :, :4].tobytes(), "<u4").reshape(bh, bw)
    color = np.frombuffer(grid[:, :, 4:].tobytes(), "<u4").reshape(bh, bw)
    opaque = ((color >> 31) & 1).astype(bool)
    hard = ((color >> 15) & 1).astype(bool)
    mod_flag = (color & 1).astype(bool)
    # Color A (bits 1..14): opaque R5 G5 B4 (14..10, 9..5, 4..1), translucent A3 R4 G4 B3
    # (14..12, 11..8, 7..4, 3..1); bit 15 = H, bit 0 = M. Earlier versions read R5 G4 B5,
    # which mixed green and blue bits: 48/48 PVRTC-II normal maps decoded to non-unit
    # vectors. With this layout they are unit length like the DXT/PVRTC1 ones.
    ar5 = ((color >> 10) & 31).astype(np.int32)
    ag5 = ((color >> 5) & 31).astype(np.int32)
    ab4 = ((color >> 1) & 15).astype(np.int32)
    aa3 = ((color >> 12) & 7).astype(np.int32)
    ar4t = ((color >> 8) & 15).astype(np.int32)
    ag4t = ((color >> 4) & 15).astype(np.int32)
    ab3t = ((color >> 1) & 7).astype(np.int32)
    a_r = _expand5_to8(np.where(opaque, ar5, _expand4_to5(ar4t)))
    a_g = _expand5_to8(np.where(opaque, ag5, _expand4_to5(ag4t)))
    a_b = _expand5_to8(np.where(opaque, _expand4_to5(ab4), _expand3_to5(ab3t)))
    a_a = np.where(opaque, 255.0, _expand4_to8(aa3 << 1))
    A = np.stack([a_r, a_g, a_b, a_a], axis=-1)

    # Color B (high half): Op | (RGB 5:5:5 opaque, or A3:R4:G4:B4 translucent).
    br5 = ((color >> 26) & 31).astype(np.int32)
    bg5 = ((color >> 21) & 31).astype(np.int32)
    bb5 = ((color >> 16) & 31).astype(np.int32)
    ba3 = ((color >> 28) & 7).astype(np.int32)
    br4t = ((color >> 24) & 15).astype(np.int32)
    bg4t = ((color >> 20) & 15).astype(np.int32)
    bb4t = ((color >> 16) & 15).astype(np.int32)
    b_r = _expand5_to8(np.where(opaque, br5, _expand4_to5(br4t)))
    b_g = _expand5_to8(np.where(opaque, bg5, _expand4_to5(bg4t)))
    b_b = _expand5_to8(np.where(opaque, bb5, _expand4_to5(bb4t)))
    b_a = np.where(opaque, 255.0, _expand4_to8(ba3 * 2 + 1))
    B = np.stack([b_r, b_g, b_b, b_a], axis=-1)

    # PVRTC-II 4bpp stores 16 2-bit modulation values per word. In normal mode
    # values map to weights [0,3,5,8] on an 8-step A/B blend. M=1 means punch-
    # through alpha: code 2 is transparent and code 1 is a 4/8 blend.
    codes = np.empty((bh, bw, 4, 4), np.uint8)
    for py in range(4):
        for px in range(4):
            codes[:, :, py, px] = ((mod >> (2 * (py * 4 + px))) & 3).astype(np.uint8)
    normal_weights = np.take(np.array([0, 3, 5, 8], np.float64), codes)
    alpha_weights = np.take(np.array([0, 4, 4, 8], np.float64), codes)

    out = np.zeros((h, w, 4), np.uint8)
    for py in range(4):
        if py < 2:
            Ay0, Ay1 = np.roll(A, 1, axis=0), A
            By0, By1 = np.roll(B, 1, axis=0), B
            ty = (py + 2) / 4.0
        else:
            Ay0, Ay1 = A, np.roll(A, -1, axis=0)
            By0, By1 = B, np.roll(B, -1, axis=0)
            ty = (py - 2) / 4.0
        for px in range(4):
            if px < 2:
                A00, A01 = np.roll(Ay0, 1, axis=1), Ay0
                A10, A11 = np.roll(Ay1, 1, axis=1), Ay1
                B00, B01 = np.roll(By0, 1, axis=1), By0
                B10, B11 = np.roll(By1, 1, axis=1), By1
                tx = (px + 2) / 4.0
            else:
                A00, A01 = Ay0, np.roll(Ay0, -1, axis=1)
                A10, A11 = Ay1, np.roll(Ay1, -1, axis=1)
                B00, B01 = By0, np.roll(By0, -1, axis=1)
                B10, B11 = By1, np.roll(By1, -1, axis=1)
                tx = (px - 2) / 4.0
            base_a = (A00 * (1 - tx) + A01 * tx) * (1 - ty) + (A10 * (1 - tx) + A11 * tx) * ty
            base_b = (B00 * (1 - tx) + B01 * tx) * (1 - ty) + (B10 * (1 - tx) + B11 * tx) * ty
            wt = np.where(mod_flag, alpha_weights[:, :, py, px], normal_weights[:, :, py, px])[:, :, None]
            pix = np.rint((base_a * (8 - wt) + base_b * wt) / 8.0).clip(0, 255).astype(np.uint8)
            # In punch-through mode code 2 means transparent black.
            transparent = mod_flag & (codes[:, :, py, px] == 2)
            if transparent.any():
                pix[transparent, :3] = 0
                pix[transparent, 3] = 0
            out[py::4, px::4] = pix

    # PVRTC-II hard-transition flags do not disable interpolation for the entire
    # word. H/M select a centred 4x4 region that spans parts of four modulation
    # words. For H=1,M=0, keep the endpoint colors from the word containing each
    # texel (the non-interpolated mode) only inside that region.
    # H changes a 4x4 region centered on each endpoint sample (x=4X+2,y=4Y+2),
    # while M is taken from the word that owns each texel's modulation value. These
    # flags are therefore not always in the same 64-bit word. Local-palette mode is
    # deliberately rejected instead of silently decoding it as punch-through alpha.
    yy, xx = np.indices((h, w), dtype=np.int64)
    hard_x = ((xx - 2) // 4) % bw
    hard_y = ((yy - 2) // 4) % bh
    hard_region = hard[hard_y, hard_x]
    wx, wy = xx // 4, yy // 4
    mod_for_texel = mod_flag[wy, wx]
    if np.any(hard_region & mod_for_texel):
        raise GfxError("PVRTC-II local-palette mode (H=1,M=1 in a hard-transition region) is not supported")
    if np.any(hard_region):
        # The modulation word owns the weight; its own A/B endpoints bypass bilinear
        # interpolation only for pixels covered by a hard-transition region.
        lx, ly = xx % 4, yy % 4
        local_code = codes[wy, wx, ly, lx]
        local_a, local_b = A[wy, wx], B[wy, wx]
        local_weight = np.take(np.array([0, 3, 5, 8], np.float64), local_code)[..., None]
        local_pixels = np.rint((local_a * (8 - local_weight) + local_b * local_weight) / 8.0).clip(0, 255).astype(np.uint8)
        hard_noninterp = hard_region & ~mod_for_texel
        out[hard_noninterp] = local_pixels[hard_noninterp]
    return out


def _pvrtc_grid(raw, bw, bh, morton):
    if morton:
        bx, by = swizzle_coords(bw, bh)
        grid = np.zeros((bh, bw, 8), np.uint8)
        grid[by, bx] = raw
        return grid
    return raw.reshape(bh, bw, 8)


def _decode_pvrtc1_4bpp(tex, morton=True):
    """Decode SceGxm PVRT4BPP (0x81, PVRTC1 4bpp, used by the older v1 GXT textures).

    Each 64-bit word is 32 bits of 2-bit modulation and a colour word: bit 0 = punch-through
    mode; colour A in bits 1..15 (bit 15 opaque: R5 G5 B4, else A3 R4 G4 B3) and colour B in
    bits 16..31 (bit 31 opaque: R5 G5 B5, else A3 R4 G4 B4). Endpoint colours are bilinearly
    upscaled from the four neighbouring words, as in PVRTC-II, without hard-transition flags.
    """
    w, h = int(tex["width"]), int(tex["height"])
    bw, bh = max(2, w // 4), max(2, h // 4)
    n = bw * bh
    raw = np.frombuffer(tex["data"], np.uint8, count=n * 8)
    if raw.size != n * 8:
        raise GfxError("truncated PVRTC 4bpp payload")
    grid = _pvrtc_grid(raw.reshape(n, 8), bw, bh, morton)
    mod = np.frombuffer(grid[:, :, :4].tobytes(), "<u4").reshape(bh, bw)
    color = np.frombuffer(grid[:, :, 4:].tobytes(), "<u4").reshape(bh, bw).astype(np.int64)
    mode = (color & 1).astype(bool)
    a_op, b_op = ((color >> 15) & 1).astype(bool), ((color >> 31) & 1).astype(bool)
    a, b = color & 0xFFFF, color >> 16
    A = np.stack([
        _expand5_to8(np.where(a_op, (a >> 10) & 31, _expand4_to5((a >> 8) & 15))),
        _expand5_to8(np.where(a_op, (a >> 5) & 31, _expand4_to5((a >> 4) & 15))),
        _expand5_to8(np.where(a_op, _expand4_to5((a >> 1) & 15), _expand3_to5((a >> 1) & 7))),
        np.where(a_op, 255.0, _expand4_to8(((a >> 12) & 7) << 1)),
    ], axis=-1)
    B = np.stack([
        _expand5_to8(np.where(b_op, (b >> 10) & 31, _expand4_to5((b >> 8) & 15))),
        _expand5_to8(np.where(b_op, (b >> 5) & 31, _expand4_to5((b >> 4) & 15))),
        _expand5_to8(np.where(b_op, b & 31, _expand4_to5(b & 15))),
        np.where(b_op, 255.0, _expand4_to8((((b >> 12) & 7) << 1) | 1)),
    ], axis=-1)
    codes = np.empty((bh, bw, 4, 4), np.uint8)
    for py in range(4):
        for px in range(4):
            codes[:, :, py, px] = ((mod >> (2 * (py * 4 + px))) & 3).astype(np.uint8)
    normal_weights = np.take(np.array([0, 3, 5, 8], np.float64), codes)
    punch_weights = np.take(np.array([0, 4, 4, 8], np.float64), codes)
    out = np.zeros((bh * 4, bw * 4, 4), np.uint8)
    for py in range(4):
        if py < 2:
            A0, A1, B0, B1, ty = np.roll(A, 1, axis=0), A, np.roll(B, 1, axis=0), B, (py + 2) / 4.0
        else:
            A0, A1, B0, B1, ty = A, np.roll(A, -1, axis=0), B, np.roll(B, -1, axis=0), (py - 2) / 4.0
        for px in range(4):
            if px < 2:
                A00, A01, A10, A11 = np.roll(A0, 1, axis=1), A0, np.roll(A1, 1, axis=1), A1
                B00, B01, B10, B11 = np.roll(B0, 1, axis=1), B0, np.roll(B1, 1, axis=1), B1
                tx = (px + 2) / 4.0
            else:
                A00, A01, A10, A11 = A0, np.roll(A0, -1, axis=1), A1, np.roll(A1, -1, axis=1)
                B00, B01, B10, B11 = B0, np.roll(B0, -1, axis=1), B1, np.roll(B1, -1, axis=1)
                tx = (px - 2) / 4.0
            ca = (A00 * (1 - tx) + A01 * tx) * (1 - ty) + (A10 * (1 - tx) + A11 * tx) * ty
            cb = (B00 * (1 - tx) + B01 * tx) * (1 - ty) + (B10 * (1 - tx) + B11 * tx) * ty
            wt = np.where(mode, punch_weights[:, :, py, px], normal_weights[:, :, py, px])[:, :, None]
            pix = np.rint((ca * (8 - wt) + cb * wt) / 8.0).clip(0, 255).astype(np.uint8)
            clear = mode & (codes[:, :, py, px] == 2)
            if clear.any():
                pix[clear, 3] = 0
            out[py::4, px::4] = pix
    return out[:h, :w]


def _decode_rgba8(tex, morton=True):
    w, h = int(tex["width"]), int(tex["height"])
    if tex.get("type", 0) in (0, 2, 5) and morton:
        px = np.frombuffer(tex["data"], np.uint8, count=w * h * 4).reshape(-1, 4)
        x, y = swizzle_coords(w, h)
        img = np.zeros((h, w, 4), np.uint8)
        img[y, x] = px
        return img
    # linear: rows may be padded; a single level's stride follows from its data size
    stride = len(tex["data"]) // h if tex.get("mips", 1) == 1 else w * 4
    rows = np.frombuffer(tex["data"], np.uint8, count=stride * h).reshape(h, stride)
    return rows[:, :w * 4].reshape(h, w, 4).copy()


def gxt_level(tex, level):
    """A tex dict for one stored mip level (same keys as parse_gxt)."""
    off, size, w, h = gxt_mip_offsets(tex)[level]
    out = dict(tex)
    out.update(width=w, height=h, mips=1, data=tex["data"][off:off + size])
    return out


def decode_gxt(tex, morton=True):
    """Decode the top mip level to an (h, w, 4) uint8 RGBA array (row 0 = top)."""
    if tex.get("format") == "PVRTCII4":
        return _decode_pvrtc2_4bpp(tex, morton=morton)
    if tex.get("format") == "PVRT4":
        return _decode_pvrtc1_4bpp(tex, morton=morton)
    if tex.get("format") == "RGBA8":
        return _decode_rgba8(tex, morton=morton)
    w, h, bs = tex["width"], tex["height"], tex["block"]
    if w < 4 or h < 4:
        raise GfxError("texture too small")
    bw, bh = w // 4, h // 4
    blocks = np.frombuffer(tex["data"], np.uint8, count=bw * bh * bs).reshape(-1, bs)
    if bs == 8:
        rgb, alpha = _dxt_color(blocks, True)
    else:
        rgb, _ = _dxt_color(blocks[:, 8:16], False)
        alpha = _dxt3_alpha(blocks[:, 0:8]) if tex["format"] == "DXT3" else _dxt5_alpha(blocks[:, 0:8])
    n = bw * bh
    if morton:
        bx, by = swizzle_coords(bw, bh)
    else:
        bx, by = np.arange(n) % bw, np.arange(n) // bw
    img = np.zeros((h, w, 4), np.uint8)
    for p in range(16):
        img[by * 4 + p // 4, bx * 4 + p % 4, :3] = rgb[:, p]
        img[by * 4 + p // 4, bx * 4 + p % 4, 3] = alpha[:, p]
    return img


def _skeleton_name_variants(name):
    """Return likely shared rig names for files such as kit13_base.gfx / kit13.skel."""
    value = os.path.splitext(os.path.basename(name))[0].lower()
    variants = {value} if value else set()
    suffixes = ("_base", "_body", "_body_nml", "_nml", "_normal", "_mesh", "_skin", "_skinned", "_rig")
    changed = True
    while changed:
        changed = False
        for suffix in suffixes:
            for current in tuple(variants):
                if current.endswith(suffix) and len(current) > len(suffix):
                    shortened = current[:-len(suffix)]
                    if shortened not in variants:
                        variants.add(shortened)
                        changed = True
    # Costume-part models frequently carry extra middle tokens (for example
    # kit15_head_high.gfx) while their reusable rig is kit15_base.skel. Match the
    # canonical character family, not just suffix-only variants.
    for current in tuple(variants):
        m = re.match(r"^(kit\d+)(?:[_-].*)?$", current)
        if m:
            variants.add(m.group(1))
        # Action-specific .skel files share the same character family but should rank
        # below the reusable base rig when importing a static model.
        m = re.match(r"^(.+?)_(?:backflip|attack|run|jump|idle|walk|dash|dodge|hit|land|fall|damage|death|combo)(?:[_-].*)?$", current)
        if m:
            variants.add(m.group(1))
    # EAF dumps occasionally drop separators (for example kit15base.skel or
    # Kit15Base.skel). Add punctuation-free variants without changing the source name.
    for current in tuple(variants):
        compact = re.sub(r"[^a-z0-9]", "", current.lower())
        if compact:
            variants.add(compact)
    return variants


def _is_skeleton_dirname(name):
    """This game's skeleton and animation resources live under the EAF directory."""
    return os.path.basename(str(name).rstrip("\\/")).lower() == "eaf"


def _skeleton_search_roots(folder):
    """Discover the model folder and nearby EAF directories automatically.

    Older builds only looked for ``eaf`` as a direct child of the model folder, an
    ancestor, or one of a few hard-coded asset directories. Real dumps also use
    paths such as ``Game/characters/rigs/eaf`` and ``data/characters/shared/eaf``.
    Search outward from the model directory, stopping at the nearest ancestor tree
    containing EAF. Walks are depth- and count-bounded and skip common large/unrelated
    folders, so importing one model doesn't recursively search the user's whole PC.
    """
    roots, seen = [], set()

    def add(path):
        if not path:
            return
        path = os.path.abspath(os.path.expanduser(path))
        key = os.path.normcase(path)
        if os.path.isdir(path) and key not in seen:
            seen.add(key)
            roots.append(path)

    folder = os.path.abspath(folder or os.curdir)
    if os.path.isfile(folder):
        folder = os.path.dirname(folder)
    add(folder)

    home = os.path.abspath(os.path.expanduser("~"))
    skip_dirs = {
        ".git", ".svn", "__pycache__", "tex", "textures", "texture", "cache",
        "shadercache", "node_modules", "library", "appdata", "windows",
        "$recycle.bin", "system volume information", "downloads_cache"
    }

    def find_eaf_below(start, max_depth, max_dirs=30000):
        """Return EAF roots below start (but do not recurse inside an EAF root)."""
        found = []
        start = os.path.abspath(start)
        if not os.path.isdir(start):
            return found
        if os.path.basename(start).lower() == "eaf":
            return [start]
        start_depth = start.rstrip(os.sep).count(os.sep)
        visited = 0
        for current, dirs, _files in os.walk(start, topdown=True, followlinks=False):
            visited += 1
            depth = current.rstrip(os.sep).count(os.sep) - start_depth
            if visited > max_dirs or depth >= max_depth:
                dirs[:] = []
                continue
            # Keep direct EAF directory itself but avoid traversing its contents during
            # the discovery walk; candidate enumeration handles that once a root is found.
            keep = []
            for d in sorted(dirs, key=str.lower):
                full = os.path.join(current, d)
                if d.lower() == "eaf":
                    found.append(full)
                elif (d.lower() not in skip_dirs and not d.startswith(".")
                      and not os.path.islink(full)):
                    keep.append(d)
            dirs[:] = keep
        return found

    # Search from the model folder upward. The first ancestor containing an EAF tree is
    # normally the game/data root; use all EAFs under that tree and don't walk into higher,
    # unrelated user directories after that.
    ancestor = folder
    for depth, _ in enumerate(range(16)):
        if not ancestor or ancestor == os.path.dirname(ancestor):
            break
        max_depth = 7 if depth == 0 else 5
        found = find_eaf_below(ancestor, max_depth=max_depth)
        for path in found:
            add(path)
        if found:
            break
        parent = os.path.dirname(ancestor)
        if not parent or parent == ancestor or os.path.normcase(parent) == os.path.normcase(home):
            # The model may be under Downloads or a project folder inside the user's home;
            # we've already examined that subtree but must not search the rest of the home.
            break
        ancestor = parent
    return roots


def _iter_skeleton_candidates(folder, exclude_path=None):
    """Yield local model siblings and .skel resources found below the game's eaf folder."""
    files, seen = [], set()
    roots = _skeleton_search_roots(folder)
    skip_dirs = {".git", "__pycache__", "tex", "textures", "texture", "cache", "shadercache", "node_modules"}
    excluded = os.path.normcase(os.path.abspath(exclude_path)) if exclude_path else None

    def add_file(full):
        key = os.path.normcase(os.path.abspath(full))
        if key in seen or key == excluded:
            return
        if os.path.isfile(full) and full.lower().endswith((".skel", ".gfx")):
            seen.add(key)
            files.append(full)

    for root in roots:
        # The model folder itself is only checked directly: unrelated trees are never
        # recursively searched for candidate rigs. The EAF directory is recursive.
        if not _is_skeleton_dirname(os.path.basename(root)):
            try:
                for name in sorted(os.listdir(root), key=str.lower):
                    add_file(os.path.join(root, name))
            except OSError:
                pass
            continue
        root_depth = root.rstrip(os.sep).count(os.sep)
        count = 0
        for current, dirs, names in os.walk(root, topdown=True, followlinks=False):
            depth = current.rstrip(os.sep).count(os.sep) - root_depth
            dirs[:] = sorted([d for d in dirs if d.lower() not in skip_dirs and not d.startswith(".")
                              and not os.path.islink(os.path.join(current, d))], key=str.lower)
            if depth >= 12:
                dirs[:] = []
            for name in sorted(names, key=str.lower):
                if name.lower().endswith(".skel"):
                    add_file(os.path.join(current, name))
                    count += 1
                    if count >= 10000:
                        dirs[:] = []
                        break
    return files


def sibling_skeleton(folder, target_nodes, exclude_path=None, preferred_stem=None):
    """Resolve an external .skel as the primary hierarchy and merge model hierarchy
    only for node IDs absent from it.

    Earlier builds ranked candidates by number of parent records after coverage. That
    allowed an embedded GFX hierarchy with hundreds of extra scene nodes to outrank the
    real EAF .skel, so the .skel transforms/hierarchy were effectively ignored. Here the
    best compatible .skel is selected first; an embedded hierarchy only fills missing
    nodes, while .skel parent edges override embedded edges for shared IDs.
    """
    target_nodes = set(int(n) for n in target_nodes)
    preferred_names = _skeleton_name_variants(preferred_stem or "")
    reference_resource = None
    reference_gfx = None
    if exclude_path and str(exclude_path).lower().endswith(".gfx"):
        try:
            with open(exclude_path, "rb") as rf:
                reference_gfx = GfxFile(rf.read(), exclude_path)
            raw_ref = reference_gfx.find_embedded_skel()
            if raw_ref:
                reference_resource = parse_skel_resource(raw_ref, reference_gfx)
        except (OSError, GfxError, struct.error, ValueError):
            reference_resource = None
    candidate_paths = _iter_skeleton_candidates(folder, exclude_path)
    all_skel_paths = [p for p in candidate_paths if p.lower().endswith(".skel")]
    skel_candidates, embedded_candidates = [], []
    for path in candidate_paths:
        try:
            if path.lower().endswith(".skel"):
                with open(path, "rb") as f:
                    resource = parse_skel_resource(f.read(), reference_gfx)
                kind = "skel"
            else:
                with open(path, "rb") as f:
                    other = GfxFile(f.read(), path)
                raw = other.find_embedded_skel()
                if not raw:
                    continue
                resource = parse_skel_resource(raw, reference_gfx)
                kind = "embedded"
        except (OSError, GfxError, struct.error, ValueError):
            continue
        parents = resource["parents"]
        nodes = set(parents) | set(resource.get("root_records", []))
        nodes.update(int(p) for p in parents.values() if int(p) >= 0)
        nodes.update(resource.get("pose_node_ids", []))
        nodes.update(resource.get("extra_node_ids", []))
        if not nodes:
            continue
        coverage = (len(target_nodes & nodes) / float(len(target_nodes))) if target_nodes else 0.0
        name_match = bool(preferred_names & _skeleton_name_variants(path))
        hierarchy_agreement = skeleton_hierarchy_agreement(resource, reference_resource) if reference_resource else 0.0
        # All characters share many small node IDs. Palette coverage alone therefore
        # isn't enough to choose a rig: it was causing kit01_base.skel to be used on
        # unrelated kit13/kit15 models. Require a family-name match, or a strong match
        # against the model's own embedded hierarchy.
        # Name hashes are exact: a skeleton whose nodes are mostly the model's own nodes fits.
        hash_compatible = bool(resource.get("pose_node_mapping_verified"))
        structurally_compatible = bool(hash_compatible or (reference_resource and hierarchy_agreement >= 0.80))
        if not name_match and not structurally_compatible:
            continue
        low_name = os.path.basename(path).lower()
        base_rig = low_name.endswith(("_base.skel", "_base.gfx"))
        action_specific = any(token in low_name for token in ("_backflip", "_attack", "_run", "_jump", "_idle", "_walk"))
        item = {
            "path": path, "parents": dict(parents), "resource": resource,
            "nodes": nodes, "coverage": coverage, "name_match": name_match,
            "hierarchy_agreement": hierarchy_agreement,
            "in_eaf": "eaf" in [part.lower() for part in os.path.abspath(path).split(os.sep)],
            "base_rig": base_rig, "action_specific": action_specific,
        }
        # Retain partially compatible EAFs. Kit costumes can add node IDs above 192;
        # the shared EAF skeleton still supplies the base hierarchy for common IDs.
        if name_match or structurally_compatible:
            (skel_candidates if kind == "skel" else embedded_candidates).append(item)

    def rank_skel(x):
        # A same-character EAF file wins over generic overlap; within that family choose
        # a reusable base rig before action-specific pose resources.
        return (int(x["name_match"]), int(x["in_eaf"]), x["hierarchy_agreement"],
                x["coverage"], int(x["base_rig"]), -int(x["action_specific"]), len(x["nodes"]))

    def rank_embedded(x):
        return (int(x["name_match"]), x["hierarchy_agreement"], x["coverage"], int(x["base_rig"]), len(x["nodes"]))

    best_skel = max(skel_candidates, key=rank_skel) if skel_candidates else None
    best_embedded = max(embedded_candidates, key=rank_embedded) if embedded_candidates else None
    # Never merge a random sibling GFX into the chosen skeleton here. The importer knows
    # the selected model's own embedded hierarchy and must use that as the fill source.
    # Otherwise another character's larger hierarchy can introduce incorrect parent links.
    source = best_skel if best_skel is not None else best_embedded
    # Extra tuple fields are diagnostic only; the first two fields keep the old caller
    # contract (selected path, node coverage). They let Blender explain why no EAF rig
    # was selected instead of silently falling back to a model's embedded node tree.
    diagnostics = (len(all_skel_paths), len(skel_candidates), tuple(all_skel_paths[:12]))
    if source is None:
        return None, ("", 0.0) + diagnostics
    return dict(source["parents"]), (source["path"], source["coverage"]) + diagnostics

def _texture_search_dirs(folder):
    """Find local GFX siblings and textures below the game's standard ``tex`` folder.

    The folder layout is fixed, so the importer climbs the model's ancestor tree looking
    for a directory named ``tex`` (case-insensitive), then searches that texture tree
    recursively. No folder picker or arbitrary-folder fallback is used.
    """
    folder = os.path.abspath(folder or os.curdir)
    if os.path.isfile(folder):
        folder = os.path.dirname(folder)
    out, seen = [], set()
    tex_roots = []

    def add(path):
        if not path:
            return
        path = os.path.abspath(os.path.expanduser(path))
        key = os.path.normcase(path)
        if key not in seen and os.path.isdir(path):
            seen.add(key)
            out.append(path)

    add(folder)
    ancestor = folder
    home = os.path.abspath(os.path.expanduser("~"))
    for _ in range(16):
        if not ancestor or ancestor == os.path.dirname(ancestor):
            break
        if os.path.basename(ancestor).lower() == "tex":
            add(ancestor)
            tex_roots.append(ancestor)
        try:
            entries = sorted(os.scandir(ancestor), key=lambda e: e.name.lower())
        except OSError:
            entries = []
        container_names = {"data", "resource", "resources", "asset", "assets", "game", "content"}
        for entry in entries:
            try:
                if not entry.is_dir(follow_symlinks=False):
                    continue
                if entry.name.lower() == "tex":
                    add(entry.path)
                    tex_roots.append(entry.path)
                elif entry.name.lower() in container_names:
                    # Also cover layouts such as assets/resources/tex.
                    try:
                        nested_entries = os.scandir(entry.path)
                    except OSError:
                        nested_entries = ()
                    for child in nested_entries:
                        try:
                            if child.is_dir(follow_symlinks=False) and child.name.lower() == "tex":
                                add(child.path)
                                tex_roots.append(child.path)
                        except OSError:
                            pass
            except OSError:
                pass
        ancestor = os.path.dirname(ancestor)
        if ancestor == home or ancestor == os.path.abspath(os.sep):
            break

    for tex_root in dict.fromkeys(tex_roots):
        for root, dirs, _files in os.walk(tex_root, topdown=True, followlinks=False):
            dirs[:] = [d for d in dirs if not d.startswith(".") and not os.path.islink(os.path.join(root, d))]
            add(root)
    return out

def sibling_textures(gfx, folder):
    """Resolve external texture links against exact container and entry hashes.

    Prefer an exact file-hash + entry-hash pair. If a build changed the container hash,
    accept an exact entry-hash match only when it is unique among discovered GFX files.
    Never substitute an unrelated first/default GXT.
    """
    by_hash = {}
    all_gfx_paths = []
    for search_dir in _texture_search_dirs(folder):
        try:
            filenames = os.listdir(search_dir)
        except OSError:
            continue
        for fn in filenames:
            if not fn.lower().endswith(".gfx"):
                continue
            path = os.path.join(search_dir, fn)
            all_gfx_paths.append(path)
            try:
                with open(path, "rb") as f:
                    head = f.read(12)
                if head[:4] != b"GFX2" or len(head) < 12:
                    continue
                file_hash = struct.unpack_from("<I", head, 8)[0]
                by_hash.setdefault(file_hash, []).append(path)
            except OSError:
                continue

    # Cache parsed files only. Whether a resource entry matches depends on the current
    # external reference's entry hash and must not be cached per path across references.
    parsed_cache = {}
    def load_other(path):
        if path not in parsed_cache:
            try:
                with open(path, "rb") as f:
                    parsed_cache[path] = GfxFile(f.read(), path)
            except (OSError, GfxError, struct.error):
                parsed_cache[path] = None
        return parsed_cache[path]

    def has_valid_entry(other, entry_hash):
        if other is None:
            return False
        for c in other.chunks:
            if c.hash == entry_hash and c.type == 3 and c.size == 16:
                raw = other.find_gxt(entry_hash, allow_fallback=False)
                return bool(raw and raw[:4] == b"GXT\x00")
        return False

    out = {}
    for ref_index, (fh, eh) in gfx.ext_ref_entries.items():
        candidates = []
        for path in by_hash.get(fh, []):
            other = load_other(path)
            if has_valid_entry(other, eh):
                is_tex = "tex" in [part.lower() for part in os.path.abspath(os.path.dirname(path)).split(os.sep)]
                candidates.append((1 if is_tex else 0, path, other))
        if not candidates:
            # Some builds rewrite the container hash but preserve a stable entry hash.
            # Fall back only if exactly one discovered GFX contains the requested GXT.
            entry_matches = []
            for path in all_gfx_paths:
                other = load_other(path)
                if has_valid_entry(other, eh):
                    entry_matches.append((0, path, other))
            unique_paths = {item[1] for item in entry_matches}
            if len(unique_paths) == 1:
                candidates = entry_matches
        if not candidates:
            out[ref_index] = ("missing_%08x_%08x" % (fh, eh), None)
            continue
        candidates.sort(key=lambda x: (x[0], x[1].lower()), reverse=True)
        _score, path, other = candidates[0]
        try:
            raw = other.find_gxt(eh, allow_fallback=False)
            tex = parse_gxt(raw) if raw else None
            out[ref_index] = (os.path.splitext(os.path.basename(path))[0], tex)
        except (GfxError, OSError, struct.error):
            out[ref_index] = (os.path.splitext(os.path.basename(path))[0], None)
    return out


def _nearest(src, dst, k=3, chunk=2048):
    """Indices and distances of the k nearest src points for each dst point (brute force)."""
    idx = np.empty((len(dst), k), np.int64)
    dist = np.empty((len(dst), k), np.float64)
    s2 = (src ** 2).sum(1)
    for a in range(0, len(dst), chunk):
        d = dst[a:a + chunk]
        d2 = s2[None, :] - 2.0 * d @ src.T + (d ** 2).sum(1)[:, None]
        part = np.argpartition(d2, min(k, len(src) - 1), axis=1)[:, :k]
        pd = np.take_along_axis(d2, part, 1)
        order = np.argsort(pd, 1)
        idx[a:a + chunk] = np.take_along_axis(part, order, 1)
        dist[a:a + chunk] = np.sqrt(np.maximum(np.take_along_axis(pd, order, 1), 0.0))
    return idx, dist


def _derive_lower_lods(gfx, meshes, edited, with_weights=True):
    """Carry edits of the most detailed LOD onto the lower LODs that weren't exported.

    Each lower-LOD vertex follows the displacement of its 3 nearest source vertices on the
    edited LOD (inverse-distance weighted, measured on the original shapes) and takes the
    normal of the nearest one. With weights, it also takes the nearest vertex's influences,
    keeping only bones that exist in its own palette. Polygon counts stay the game's own.
    Returns the number of meshes updated.
    """
    lods = sorted({m.lod for m in meshes if m.lod})
    if len(lods) < 2:
        return 0
    base_level = lods[0]
    src_ids = [i for i in edited if meshes[i].lod == base_level]
    if not src_ids:
        return 0
    src_old = np.concatenate([edited[i][0] for i in src_ids])
    src_new = np.concatenate([edited[i][1] for i in src_ids])
    src_nrm = np.concatenate([edited[i][2] for i in src_ids])
    disp = src_new - src_old
    src_w = []
    for i in src_ids:
        w = edited[i][3] if with_weights else None
        src_w += [w.get(v) if w else None for v in range(meshes[i].nverts)]
    # Nothing moved and no skinning changed: the lower LODs keep the game's own data.
    if not np.abs(disp).max(initial=0.0) > 1e-6 and not any(x is not None for x in src_w):
        return 0
    done = 0
    for mi, m in enumerate(meshes):
        if mi in edited or not m.lod or m.lod == base_level:
            continue
        v = gfx.read_vertices(m)
        idx, dist = _nearest(src_old, v["pos"])
        wts = 1.0 / np.maximum(dist, 1e-5)
        wts /= wts.sum(1, keepdims=True)
        new_pos = v["pos"] + (disp[idx] * wts[..., None]).sum(1)
        new_nrm = None
        if v.get("nrm") is not None and m.stride not in (8, 12, 16):
            moved = np.linalg.norm(disp[idx[:, 0]], axis=1) > 1e-6
            new_nrm = v["nrm"].copy()
            new_nrm[moved] = src_nrm[idx[moved, 0]]
        gfx.write_vertices(m, pos=new_pos, nrm=new_nrm)
        if with_weights and m.skin is not None and m.palette and any(x is not None for x in src_w):
            node_to_k = {n: k for k, n in enumerate(m.palette)}
            skin = gfx.read_skin(m)
            W = skin["w"].astype(np.float64).copy()
            B = skin["i"].astype(np.int64).copy()
            for vi in range(m.nverts):
                infl = src_w[int(idx[vi, 0])]
                if not infl:
                    continue
                keep = sorted(((w, node_to_k[n]) for w, n in infl if n in node_to_k), reverse=True)[:4]
                tot = sum(w for w, _ in keep)
                if tot <= 0:
                    continue
                W[vi], B[vi] = 0.0, 0
                for j, (w, k) in enumerate(keep):
                    W[vi, j], B[vi, j] = w / tot, k
            gfx.write_skin(m, W, B)
        done += 1
    return done


# --------------------------------------------------------------------------------------
# replacing whole meshes (new vertex count and topology)
# --------------------------------------------------------------------------------------
# A mesh slot is a type-4 record and the records it links (all links 1-based, VERIFIED):
#   type 4: nsub | 1 | node | flags | type-5 link | 7 x 0 | nsub type-6 links (padded to 4)
#           | bounds: centre xyz, 1, half extents xyz, 0 (always the record's last 32 bytes)
#   type 5: vertex count | attribute count | vertex-buffer link | 0 | formats | ...
#   type 6: material link | index-buffer link | 0x50000 | triangle count | 1 | index count << 16
#   type 16 (skinned): bone count | vertex count | ... | node links
# Buffers (type 3) live in the bulk section at 0x80-aligned offsets in directory order of
# their offsets; rebuilding it from the buffer list reproduces all 3,747 retail models
# byte for byte, so buffers can change size freely.
MESH_MAX_VERTICES = 65535            # u16 indices
MESH_MAX_TRIANGLES = 65535 // 3      # the draw record stores the index count in 16 bits


def _rebuild_bulk(gfx, new_buffers, align=0x80):
    d = gfx.data
    out = bytearray(d[:gfx.bulk_base])
    bufs = sorted((c for c in gfx.chunks if c.type == 3 and c.size == 16),
                  key=lambda c: struct.unpack_from("<I", d, gfx.data_base + c.off + 8)[0])
    pos = 0
    for c in bufs:
        rec = gfx.data_base + c.off
        _, _, off, size = struct.unpack_from("<4I", d, rec)
        content = new_buffers.get(c.index)
        if content is None:
            content = bytes(d[gfx.bulk_base + off:gfx.bulk_base + off + size])
        pos = (pos + align - 1) & ~(align - 1)
        out += bytes(gfx.bulk_base + pos - len(out))
        out += content
        struct.pack_into("<II", out, rec + 8, pos, len(content))
        pos += len(content)
    out += bytes(-len(out) % align)
    struct.pack_into("<I", out, 0xC, len(out))
    return out


def encode_vertices(gfx, m, pos, nrm=None, uv=None, tan=None, bit=None, color=None):
    """New vertex stream in mesh m's own layout. uv is in file space (V down), 0..1 units."""
    n = len(pos)
    raw = np.zeros(n, gfx._dtype(m))
    names = raw.dtype.names
    raw["pos"] = np.asarray(pos, np.float64).astype("<f2")
    if "nrm" in names and nrm is not None:
        raw["nrm"] = np.asarray(nrm, np.float64).astype("<f2")
    if "uv" in names and uv is not None:
        raw["uv"] = np.clip(np.rint(np.asarray(uv, np.float64) * UV_SCALE), -32768, 32767).astype("<i2")
        if "uv1" in names:
            raw["uv1"] = raw["uv"]
    if "tan" in names and tan is not None:
        raw["tan"] = np.asarray(tan, np.float64).astype("<f2")
    if "bit" in names and bit is not None:
        raw["bit"] = np.asarray(bit, np.float64).astype("<f2")
    if "color" in names:
        c = np.full((n, 4), 255, np.uint8) if color is None else np.asarray(color)
        if c.dtype.kind == "f":
            c = np.clip(np.rint(c * (255.0 if c.size and c.max() <= 1.0 + 1e-6 else 1.0)), 0, 255)
        raw["color"] = c.astype(np.uint8)
    return raw.tobytes()


def _link(gfx, chunk, word):
    v = struct.unpack_from("<I", gfx.data, gfx.data_base + chunk.off + 4 * word)[0]
    return v - 1 if 0 < v <= len(gfx.chunks) else None


def replace_meshes(gfx, replacements):
    """Return new file bytes with whole meshes replaced.

    replacements: {mesh index: {"vertices": bytes (encode_vertices), "triangles": [(n, 3) int
    arrays, one per existing submesh - an empty one becomes a single degenerate triangle],
    "skin": bytes of SKIN_DTYPE rows or None, "bounds": (min xyz, max xyz) in file space}}.
    The submesh count, materials, skin palette and inverse-bind matrices stay the mesh's own.
    """
    meshes = gfx.find_meshes()
    new_buffers = {}
    patches = []                        # (absolute offset, struct format, values)
    for mi, rep in replacements.items():
        m = meshes[mi]
        if m.node_chunk_index is None:
            raise GfxError("mesh %d has no mesh record; it can't be replaced" % mi)
        nverts = len(rep["vertices"]) // m.stride
        if len(rep["vertices"]) != nverts * m.stride or not 0 < nverts <= MESH_MAX_VERTICES:
            raise GfxError("mesh %d: %d vertices (the format allows 1..%d)" % (mi, nverts, MESH_MAX_VERTICES))
        tris_list = list(rep["triangles"])
        if len(tris_list) != len(m.ibs):
            raise GfxError("mesh %d has %d submeshes, got %d triangle lists" % (mi, len(m.ibs), len(tris_list)))
        rec = gfx.chunks[m.node_chunk_index]
        vdecl = gfx.chunks[_link(gfx, rec, 4)]
        if vdecl.type != 5 or _link(gfx, vdecl, 2) != m.vb.dir_index:
            raise GfxError("mesh %d: unexpected vertex declaration layout" % mi)
        patches.append((gfx.data_base + vdecl.off, "<I", (nverts,)))
        new_buffers[m.vb.dir_index] = bytes(rep["vertices"])
        for si, (ib, tris) in enumerate(zip(m.ibs, tris_list)):
            tris = np.asarray(tris, np.int64).reshape(-1, 3)
            if not len(tris):
                tris = np.zeros((1, 3), np.int64)            # nothing drawn, valid draw call
            if len(tris) > MESH_MAX_TRIANGLES:
                raise GfxError("mesh %d submesh %d: %d triangles (max %d per submesh)" % (mi, si, len(tris), MESH_MAX_TRIANGLES))
            if tris.min() < 0 or tris.max() >= nverts:
                raise GfxError("mesh %d submesh %d: triangle index out of range" % (mi, si))
            new_buffers[ib.dir_index] = tris.astype("<u2").tobytes()
            draw = gfx.chunks[_link(gfx, rec, 12 + si)]
            if draw.type != 6 or _link(gfx, draw, 1) != ib.dir_index:
                raise GfxError("mesh %d submesh %d: draw record doesn't match its index buffer" % (mi, si))
            w2, w4 = struct.unpack_from("<I4xI", gfx.data, gfx.data_base + draw.off + 8)
            patches.append((gfx.data_base + draw.off + 8, "<I", ((w2 & 0xFFFF0000) | len(tris),)))
            patches.append((gfx.data_base + draw.off + 16, "<I", ((3 * len(tris)) << 16 | (w4 & 0xFFFF),)))
        if m.skin is not None:
            skin = rep.get("skin")
            if skin is None or len(skin) != nverts * SKIN_DTYPE.itemsize:
                raise GfxError("mesh %d is skinned: give %d skin rows" % (mi, nverts))
            new_buffers[m.skin.dir_index] = bytes(skin)
            if m.palette_chunk_index is not None:
                patches.append((gfx.data_base + gfx.chunks[m.palette_chunk_index].off + 4, "<I", (nverts,)))
        lo, hi = (np.asarray(x, np.float64) for x in rep["bounds"])
        centre, half = (lo + hi) / 2, (hi - lo) / 2
        patches.append((gfx.data_base + rec.off + rec.size - 32, "<8f", tuple(centre) + (1.0,) + tuple(half) + (0.0,)))
    for off, fmt, vals in patches:
        struct.pack_into(fmt, gfx.data, off, *vals)
    return _rebuild_bulk(gfx, new_buffers)


# --------------------------------------------------------------------------------------
# adding records (more materials, submeshes and texture links than the source model has)
# --------------------------------------------------------------------------------------
# The header's record count includes one entry past the real ones: the object area starts
# at 0x30 + 16 * (count - 1), aligned to 0x80, so that entry reads padding or the first
# object's bytes (VERIFIED on all 5,180 retail .gfx). Every retail model keeps its type-3
# buffer records as one block at the end of the real ones (4,348 / 4,348 with buffers). New
# records go in front of that block and new buffers after it, so only links into the
# buffer block change. These are all of them (1-based, VERIFIED on the same 4,348 models:
# every non-zero value of these words names a type-3 record, nothing else does):
#   type 5 word 2 (vertex buffer), type 6 word 1 (index buffer), type 16 words 3-4 (skin
#   rows, inverse-bind matrices), type 42 words 0-3.
# Mesh records (type 4) hold their draw links padded to a multiple of 4; flags byte 2's
# high nibble is 3 + that multiple (VERIFIED on 15,800 records, 1..31 submeshes).
_BUFFER_LINKS = {5: (2,), 6: (1,), 16: (3, 4), 42: (0, 1, 2, 3)}


def _directory_layout(gfx):
    """(number of real records, index of the first buffer record)."""
    c = gfx.chunks
    body = max(len(c) - 1, 0)
    bufs = [x.index for x in c[:body] if x.type == 3]
    first = bufs[0] if bufs else body
    if bufs and bufs != list(range(first, body)):
        raise GfxError("this model's buffer records aren't one block at the end of the directory")
    return body, first


def insert_records(gfx, records, buffers=(), resize=None):
    """New file bytes with more records.

    records: [(hash, flag, bytes)] placed in front of the buffer records, at indices
    first_buffer, first_buffer + 1, ... (see _directory_layout); buffers: [(hash, buffer word,
    content)] new type-3 records after the existing ones, at body + len(records) + j. New
    records must already use these final indices; existing links are renumbered.
    resize: {chunk index: new bytes} replaces existing records."""
    body, first = _directory_layout(gfx)
    k = len(records)
    resize = resize or {}
    entries = []
    for c in gfx.chunks[:first]:
        raw = bytearray(resize.get(c.index, gfx.chunk_data(c)))
        for word in _BUFFER_LINKS.get(c.type, ()):
            if 4 * word + 4 <= len(raw):
                v = struct.unpack_from("<I", raw, 4 * word)[0]
                if v - 1 >= first:
                    struct.pack_into("<I", raw, 4 * word, v + k)
        entries.append((c.hash, c.flag, bytes(raw)))
    entries += [(h, fl, bytes(raw)) for h, fl, raw in records]
    old_bufs = gfx.chunks[first:body]
    entries += [(c.hash, c.flag, gfx.chunk_data(c)) for c in old_bufs]
    owner_hash = (struct.unpack_from("<I", gfx.data, gfx.data_base + old_bufs[0].off)[0]
                  if old_bufs else gfx.file_hash)
    new_at = len(entries)
    for h, word, content in buffers:
        entries.append((h, (word & 0xFFFF0000) | 3, struct.pack("<4I", owner_hash, word, 0, len(content))))
    count = len(entries) + 1
    data_base = (0x30 + 16 * len(entries) + 0x7F) & ~0x7F
    directory, blob = bytearray(), bytearray()
    for h, fl, raw in entries:
        directory += struct.pack("<4I", h, fl, len(blob), len(raw))
        blob += raw + bytes(-len(raw) % 16)
    bulk_base = (data_base + len(blob) + 0x7F) & ~0x7F
    end = max([gfx.bulk_base] + [b.off + b.size for b in gfx.buffers])
    bulk = bytearray(gfx.data[gfx.bulk_base:end])
    for j, (_h, _w, content) in enumerate(buffers):
        bulk += bytes(-len(bulk) % 0x80)
        rec_off = data_base + struct.unpack_from("<I", directory, 16 * (new_at + j) + 8)[0] - data_base
        struct.pack_into("<II", blob, rec_off + 8, len(bulk), len(content))
        bulk += content
    out = bytearray(gfx.data[:0x30])
    out += directory
    out += bytes(data_base - len(out))
    out += blob
    out += bytes(bulk_base - len(out))
    out += bulk
    out += bytes(-len(out) % 0x80)
    nbuf = sum(1 for _h, fl, _r in entries if fl & 0xFF == 3)
    struct.pack_into("<I", out, 0xC, len(out))
    struct.pack_into("<IIII", out, 0x10, count, data_base, bulk_base, nbuf)
    return bytes(out)


def extend_model(gfx, materials=(), draws=(), links=0, tag="gravmod"):
    """gfx with more materials, submeshes and texture links. Returns (new GfxFile, indices of
    the new materials, indices of the new texture links).

    materials: [(template material, flags word)] -> copies of the template with samplers of
        their own (no texture bound yet; the template's colour constants are kept), so they
        draw like the template but take their own textures. Their record hashes are new, so
        no material animation (Kat's face expressions) drives them.
    draws: [(mesh index, material)] -> a submesh drawing that material is added to the mesh
        (one degenerate triangle until replace_meshes fills it); material is an existing
        material index or ("new", j) for the j-th of `materials`.
    links: number of extra type-17 texture links (copies of the first one, to be repointed)."""
    meshes = gfx.find_meshes()
    chunks = gfx.chunks
    body, first = _directory_layout(gfx)
    taken = {c.hash for c in chunks}

    def new_hash(text):
        h = fnv1a(text)
        while h in taken or h == 0:
            h = (h * 0x01000193 + 0x9E37) & 0xFFFFFFFF
        taken.add(h)
        return h

    records, made, made_links = [], [], []
    samplers = gfx.material_samplers()
    for j, (tmpl, flags) in enumerate(materials):
        c = chunks[tmpl]
        if c.type != 8:
            raise GfxError("record %d is not a material" % tmpl)
        raw = bytearray(gfx.chunk_data(c))
        struct.pack_into("<I", raw, 0, flags)
        made.append(first + len(records))
        records.append((new_hash("%s/material/%d/%d" % (tag, tmpl, j)), c.flag, raw))
        for off, samp, _tex, _const in samplers.get(tmpl, []):
            sraw = bytearray(gfx.chunk_data(chunks[samp]))
            struct.pack_into("<I", sraw, 0, 0)
            struct.pack_into("<I", raw, off, first + len(records) + 1)
            records.append((new_hash("%s/sampler/%d/%d/%d" % (tag, tmpl, j, off)), chunks[samp].flag, sraw))
    if links:
        t17 = next((c for c in chunks if c.type == 17 and c.size == 16), None)
        if t17 is None:
            raise GfxError("the model has no texture link to copy")
        for j in range(links):
            made_links.append(first + len(records))
            records.append((new_hash("%s/texture/%d" % (tag, j)), t17.flag, gfx.chunk_data(t17)))
    k_total = len(records) + len(draws)
    added, buffers = {}, []
    for j, (mi, mat) in enumerate(draws):
        m = meshes[mi]
        if m.node_chunk_index is None or not m.ibs:
            raise GfxError("mesh %d has no mesh record" % mi)
        rec = chunks[m.node_chunk_index]
        tmpl = chunks[_link(gfx, rec, 12)]
        mat = made[mat[1]] if isinstance(mat, tuple) else int(mat)
        raw = bytearray(gfx.chunk_data(tmpl))
        w2, w4 = struct.unpack_from("<I4xI", raw, 8)
        ib_index = body + k_total + j
        struct.pack_into("<II", raw, 0, mat + 1, ib_index + 1)
        struct.pack_into("<I", raw, 8, (w2 & 0xFFFF0000) | 1)
        struct.pack_into("<I", raw, 16, (3 << 16) | (w4 & 0xFFFF))
        added.setdefault(mi, []).append(first + len(records))
        records.append((new_hash("%s/draw/%d/%d" % (tag, mi, j)), tmpl.flag, raw))
        ib_word = struct.unpack_from("<I", gfx.data, gfx.data_base + chunks[m.ibs[0].dir_index].off + 4)[0]
        buffers.append((new_hash("%s/indices/%d/%d" % (tag, mi, j)), ib_word, bytes(6)))
    resize = {}
    for mi, new_draws in added.items():
        rec = chunks[meshes[mi].node_chunk_index]
        w = list(struct.unpack_from("<%dI" % (rec.size // 4), gfx.data, gfx.data_base + rec.off))
        nsub = w[0]
        pad = -(-nsub // 4) * 4
        dl = w[12:12 + nsub] + [d + 1 for d in new_draws]
        new_pad = -(-len(dl) // 4) * 4
        out = w[:12] + dl + [0] * (new_pad - len(dl)) + w[12 + pad:]
        out[0] = len(dl)
        out[3] = (out[3] & ~0x00F00000) | ((3 + new_pad // 4) << 20)
        resize[rec.index] = struct.pack("<%dI" % len(out), *out)
    data = insert_records(gfx, records, buffers, resize)
    return GfxFile(data, gfx.path), made, made_links


# Node records (type 2) hold the hierarchy themselves (VERIFIED on every kit09 node):
#   0x00 position xyz, 1 | quaternion xyzw | scale xyz   (11 floats, local to the parent)
#   0x2C 0 | 0x30 parent link | 0x34 child count << 16 | flags | 0x38 0 | 0x3C name hash
#   0x40 child links, padded to a multiple of 4 (record size 0x40 + 16 * ceil(count / 4))
def gfx_node_tree(gfx):
    """node -> (parent node or None, [child links]) for every type-2 record. Children are nodes
    or, for rigid parts, the mesh records (type 4) that hang from the node."""
    n = len(gfx.chunks)
    out = {}
    for c in gfx.chunks:
        if c.type != 2 or c.size < 0x40 or gfx.data_base + c.off + c.size > len(gfx.data):
            continue
        w = struct.unpack_from("<%dI" % (c.size // 4), gfx.data, gfx.data_base + c.off)
        cnt = w[13] >> 16
        if 16 + cnt > len(w):
            continue
        out[c.index] = (w[12] - 1 if 0 < w[12] <= n else None, [x - 1 for x in w[16:16 + cnt] if 0 < x <= n])
    return out


def node_trs_record(skel_rec):
    """.skel TRS record (rotation, translation, scale) -> the 11 floats of a node record."""
    r = list(skel_rec)
    return [r[4], r[5], r[6], 1.0, r[0], r[1], r[2], r[3], r[8], r[9], r[10]]


def rewrite_nodes(gfx, parents=None, hashes=None, trs=None):
    """gfx with nodes re-parented / renamed / re-posed. parents: {node: new parent node or None};
    child lists of every affected node are rebuilt (original order kept, new children last).
    hashes: {node: name hash}; trs: {node: 11 floats}. Returns a new GfxFile (or gfx itself)."""
    parents, hashes, trs = dict(parents or {}), dict(hashes or {}), dict(trs or {})
    tree = gfx_node_tree(gfx)
    par = {k: p for k, (p, _c) in tree.items()}
    par.update(parents)
    resize = {}
    for node, (_p, kids) in tree.items():
        new_kids = [k for k in kids if k not in tree or par.get(k) == node]   # mesh records stay
        new_kids += [k for k in sorted(parents) if par[k] == node and k not in kids]
        if node not in parents and node not in hashes and node not in trs and new_kids == kids:
            continue
        raw = bytearray(gfx.chunk_data(gfx.chunks[node])[:0x40])
        if node in trs:
            struct.pack_into("<11f", raw, 0, *[float(x) for x in trs[node]])
        p = par[node]
        struct.pack_into("<I", raw, 0x30, p + 1 if p is not None else 0)
        flags = struct.unpack_from("<I", raw, 0x34)[0] & 0xFFFF
        struct.pack_into("<I", raw, 0x34, (len(new_kids) << 16) | flags)
        if node in hashes:
            struct.pack_into("<I", raw, 0x3C, hashes[node])
        links = [k + 1 for k in new_kids]
        links += [0] * (-len(links) % 4)
        resize[node] = bytes(raw) + struct.pack("<%dI" % len(links), *links)
    return GfxFile(insert_records(gfx, [], [], resize), gfx.path) if resize else gfx


def patch_inverse_binds(gfx, worlds):
    """worlds: {node: row-vector game world matrix}; every skin palette slot of those nodes gets
    the inverse as its bind matrix (in place). Returns the number of slots written."""
    done = 0
    for m in gfx.find_meshes():
        if m.ibm is None or not m.palette:
            continue
        for k, node in enumerate(m.palette[:m.ibm.size // 64]):
            if node in worlds:
                inv = np.linalg.inv(np.asarray(worlds[node], np.float64)).astype("<f4")
                gfx.data[m.ibm.off + 64 * k:m.ibm.off + 64 * (k + 1)] = inv.tobytes()
                done += 1
    return done


# --------------------------------------------------------------------------------------
# CLI (works without Blender)
# --------------------------------------------------------------------------------------

# --------------------------------------------------------------------------------------
# .skel writer
# --------------------------------------------------------------------------------------
# 20SE layout (VERIFIED: rebuilding all 1,883 retail eaf/*.skel from their own tables gives
# byte-identical files for 1,881; the other two carry a stray 0x30 offset with no channels):
#   0x00 '20SE' | 0x04 file size | 0x08 0 | 0x0C runtime buffer size
#   0x10 u16 N nodes | 0x12 u16 M channels | 0x14 G schedule groups
#   0x18..0x30 self-relative offsets: TRS, parents, hashes, channel attrs, channel nodes,
#   channel bytes, channel hashes (= hash table, 0 when M = 0)
#   0x40 G groups of 4 (child u16, parent u16 | 0x8000 flag); roots use parent 0xFFFF. A
#        group only holds nodes whose parent is in an earlier group; nodes made ready by the
#        newest group come first, then older ones, in index order; short groups repeat the
#        last pair.
#   then N x 48-byte TRS, N u16 parents, M bytes (0), pad to 16, N u32 name hashes,
#   M u32 channel attribute hashes, M u32 channel node hashes, pad to 16.
# Channels bind animation tracks to nodes: 0x5E7279EE = transform, 0x7F37F5E5 =
# FNV("visibility"); a node may have both. The runtime buffer size is
# 16*ceil(N/4) + 16*floor or ceil(M/2) (the choice isn't derivable); the larger is used
# for new skeletons, a template's own value is kept when its channel count is unchanged.
SKEL_CHANNEL_TRANSFORM = 0x5E7279EE
SKEL_CHANNEL_VISIBILITY = 0x7F37F5E5


def read_skel_tables(data):
    """All tables of a 20SE skeleton, in a form build_skel() writes back unchanged."""
    d = bytes(data)
    if len(d) < 0x40 or d[:4] != b"20SE":
        raise GfxError("not a .skel file (expected '20SE' magic)")
    w = struct.unpack_from("<16I", d, 0)
    n, m, groups = w[4] & 0xFFFF, w[4] >> 16, w[5]

    def rel(field):
        v = struct.unpack_from("<I", d, field)[0]
        return field + v if v else None

    trs, par, hsh, attr, chan, cb = (rel(f) for f in (0x18, 0x1C, 0x20, 0x24, 0x28, 0x2C))
    flags = {}
    for g in range(groups):
        v = struct.unpack_from("<8H", d, 0x40 + 16 * g)
        for c, p in zip(v[0::2], v[1::2]):
            if p != 0xFFFF:
                flags[c] = bool(p & 0x8000)
    return {
        "trs": [list(struct.unpack_from("<12f", d, trs + 48 * i)) for i in range(n)],
        "parents": list(struct.unpack_from("<%dH" % n, d, par)) if n else [],
        "hashes": list(struct.unpack_from("<%dI" % n, d, hsh)) if n else [],
        "flags": [flags.get(i, False) for i in range(n)],
        "chan_attr": list(struct.unpack_from("<%dI" % m, d, attr)) if m else [],
        "chan_node": list(struct.unpack_from("<%dI" % m, d, chan)) if m else [],
        "chan_bytes": d[cb:cb + m] if m else b"",
        "runtime_size": w[3],
    }


def build_skel(sk):
    """Write a 20SE skeleton from read_skel_tables()-style tables (parents before children)."""
    par = [int(p) for p in sk["parents"]]
    n, m = len(par), len(sk["chan_node"])
    for i, p in enumerate(par):
        if p != 0xFFFF and not 0 <= p < i:
            raise GfxError("skeleton node %d: parent %d must come before it" % (i, p))
    flags = list(sk.get("flags") or [False] * n)
    children = [[] for _ in range(n)]
    for i, p in enumerate(par):
        if p != 0xFFFF:
            children[p].append(i)
    groups = []

    def emit(items):
        items = [(i, 0xFFFF if par[i] == 0xFFFF else par[i] | (0x8000 if flags[i] else 0)) for i in items]
        while len(items) % 4:
            items.append(items[-1])
        groups.extend(items[k:k + 4] for k in range(0, len(items), 4))

    roots = [i for i in range(n) if par[i] == 0xFFFF]
    if roots:
        emit(roots)
        gens = [sorted(c for r in roots for c in children[r])]
        while any(gens):
            take = []
            for g in reversed(gens):
                while g and len(take) < 4:
                    take.append(g.pop(0))
            emit(take)
            gens = [g for g in gens if g]
            gens.append(sorted(c for t in take for c in children[t]))

    a16 = lambda x: (x + 15) & ~15
    trs_off = 0x40 + 16 * len(groups)
    par_off = trs_off + 48 * n
    cb_off = par_off + 2 * n
    hash_off = a16(cb_off + m)
    attr_off = hash_off + 4 * n
    chan_off = attr_off + 4 * m
    end = a16(chan_off + 4 * m)
    runtime = sk.get("runtime_size")
    if runtime is None or sk.get("runtime_channels") not in (None, m):
        runtime = 16 * ((n + 3) // 4) + 16 * ((m + 1) // 2)
    out = bytearray(end)
    struct.pack_into("<4sIII", out, 0, b"20SE", end, 0, runtime)
    struct.pack_into("<HHI", out, 0x10, n, m, len(groups))
    for field, target in ((0x18, trs_off), (0x1C, par_off), (0x20, hash_off), (0x24, attr_off),
                          (0x28, chan_off), (0x2C, cb_off), (0x30, hash_off if m else None)):
        struct.pack_into("<I", out, field, target - field if target is not None else 0)
    for g, items in enumerate(groups):
        for k, (c, p) in enumerate(items):
            struct.pack_into("<HH", out, 0x40 + 16 * g + 4 * k, c, p)
    for i, t in enumerate(sk["trs"]):
        struct.pack_into("<12f", out, trs_off + 48 * i, *[float(x) for x in t])
    if n:
        struct.pack_into("<%dH" % n, out, par_off, *par)
        struct.pack_into("<%dI" % n, out, hash_off, *[int(h) & 0xFFFFFFFF for h in sk["hashes"]])
    out[cb_off:cb_off + m] = bytes(sk.get("chan_bytes") or b"\0" * m)[:m].ljust(m, b"\0")
    if m:
        struct.pack_into("<%dI" % m, out, attr_off, *sk["chan_attr"])
        struct.pack_into("<%dI" % m, out, chan_off, *sk["chan_node"])
    return bytes(out)


def trs_record(rotation_xyzw, translation, scale):
    """48-byte .skel TRS record values: rotation xyzw | translation xyz,1 | scale xyz,1."""
    return list(rotation_xyzw) + list(translation)[:3] + [1.0] + list(scale)[:3] + [1.0]


def quat_from_matrix(r):
    """Unit quaternion (x, y, z, w) of a 3x3 rotation matrix in column-vector form."""
    r = np.asarray(r, np.float64)
    t = np.trace(r)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [(r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, 0.25 * s]
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
        q = [0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s, (r[2, 1] - r[1, 2]) / s]
    elif r[1, 1] > r[2, 2]:
        s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
        q = [(r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s, (r[0, 2] - r[2, 0]) / s]
    else:
        s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
        q = [(r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s, (r[1, 0] - r[0, 1]) / s]
    q = np.asarray(q)
    q /= np.linalg.norm(q)
    return q * (1 if q[3] >= 0 else -1)


def trs_matrix(rec):
    """Row-vector 4x4 matrix of a .skel TRS record (inverse of local_trs_from_matrix)."""
    x, y, z, w = np.asarray(rec[0:4], np.float64) / max(np.linalg.norm(rec[0:4]), 1e-12)
    r_col = np.array([[1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
                      [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
                      [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]])
    m = np.eye(4)
    m[:3, :3] = np.diag(np.asarray(rec[8:11], np.float64)) @ r_col.T
    m[3, :3] = rec[4:7]
    return m


def local_trs_from_matrix(local):
    m3 = np.asarray(local, np.float64)[:3, :3]
    scale = np.linalg.norm(m3, axis=1)
    rot_row = m3 / np.maximum(scale[:, None], 1e-12)
    return trs_record(quat_from_matrix(rot_row.T), np.asarray(local)[3, :3], scale)


def local_trs_from_worlds(world, parent_world):
    """Local TRS record from two row-vector game world matrices (parent None for roots)."""
    world = np.asarray(world, np.float64)
    local = world if parent_world is None else world @ np.linalg.inv(np.asarray(parent_world, np.float64))
    return local_trs_from_matrix(local)


# --------------------------------------------------------------------------------------
# texture encoding and new texture files
# --------------------------------------------------------------------------------------
def _enc_dxt_blocks(rgba):
    """(h, w, 4) -> (by, bx, 16, 4) float, padding edges by replication."""
    h, w = rgba.shape[:2]
    ph, pw = (h + 3) // 4 * 4, (w + 3) // 4 * 4
    if (ph, pw) != (h, w):
        rgba = np.pad(rgba, ((0, ph - h), (0, pw - w), (0, 0)), mode="edge")
    b = rgba.reshape(ph // 4, 4, pw // 4, 4, 4).transpose(0, 2, 1, 3, 4)
    return b.reshape(ph // 4, pw // 4, 16, 4).astype(np.float64)


def _enc_to565(c):
    c = np.clip(np.rint(c), 0, 255).astype(np.int64)
    return ((c[..., 0] * 31 + 127) // 255 << 11) | ((c[..., 1] * 63 + 127) // 255 << 5) | ((c[..., 2] * 31 + 127) // 255)


def _enc_from565(v):
    return np.stack([((v >> 11) & 31) * 255 // 31, ((v >> 5) & 63) * 255 // 63, (v & 31) * 255 // 31], -1).astype(np.float64)


def _enc_dxt_fit(rgb, opaque, wts, punch, e0, e1):
    """Quantise endpoints e0/e1 and pick indices. Returns (c0, c1, idx, error per block)."""
    c0, c1 = _enc_to565(e0), _enc_to565(e1)
    # four-colour blocks need c0 > c1, three-colour (punch-through) blocks need c0 <= c1
    swap = np.where(punch, c0 > c1, c0 < c1)
    c0, c1 = np.where(swap, c1, c0), np.where(swap, c0, c1)
    equal = (c0 == c1) & ~punch
    c1 = np.where(equal & (c0 > 0), c0 - 1, c1)
    c0 = np.where(equal & (c0 == 0), 1, c0)
    p0, p1 = _enc_from565(c0), _enc_from565(c1)
    four = np.stack([p0, p1, (2 * p0 + p1) / 3, (p0 + 2 * p1) / 3], -2)
    three = np.stack([p0, p1, (p0 + p1) / 2, np.zeros_like(p0)], -2)
    pal = np.where(punch[..., None, None], three, four)
    dist = ((rgb[..., :, None, :] - pal[..., None, :, :]) ** 2).sum(-1)
    dist[..., 3] = np.where(punch[..., None], 1e18, dist[..., 3])   # index 3 = transparent
    idx = dist.argmin(-1)
    err = (np.take_along_axis(dist, idx[..., None], -1)[..., 0] * wts).sum(-1)
    idx = np.where(punch[..., None] & ~opaque, 3, idx)
    return c0, c1, idx, err


def _enc_dxt_color(px, punch):
    """DXT colour half for blocks px (..., 16, 4). punch: blocks that need 1-bit alpha.

    Principal-axis endpoints, then two rounds of least-squares endpoint refinement for the
    chosen indices (keeping whichever is better per block): about +1.5 dB over the axis fit."""
    rgb = px[..., :3]
    opaque = px[..., 3] >= 128
    wts = np.where(punch[..., None], opaque, True).astype(np.float64)
    cnt = np.maximum(wts.sum(-1, keepdims=True), 1)
    mean = (rgb * wts[..., None]).sum(-2) / cnt
    d = (rgb - mean[..., None, :]) * wts[..., None]
    cov = np.einsum("...ki,...kj->...ij", d, d)
    axis = np.ones(cov.shape[:-1]) / np.sqrt(3)
    for _ in range(8):                                   # power iteration for the main axis
        axis = np.einsum("...ij,...j->...i", cov, axis)
        axis /= np.maximum(np.linalg.norm(axis, axis=-1, keepdims=True), 1e-9)
    proj = np.einsum("...ki,...i->...k", rgb - mean[..., None, :], axis)
    big = np.where(wts > 0, proj, -1e9).max(-1)
    small = np.where(wts > 0, proj, 1e9).min(-1)
    inset = (big - small) / 16.0
    e0 = mean + axis * (big - inset)[..., None]
    e1 = mean + axis * (small + inset)[..., None]
    c0, c1, idx, err = _enc_dxt_fit(rgb, opaque, wts, punch, e0, e1)
    for _ in range(2):
        # colour = w * c0 + (1 - w) * c1 with w = 1, 0, 2/3, 1/3 (four-colour) or 1, 0, 1/2 (three)
        w4 = np.array([1.0, 0.0, 2.0 / 3.0, 1.0 / 3.0])
        w3 = np.array([1.0, 0.0, 0.5, 0.0])
        w = np.where(punch[..., None], w3[idx], w4[idx]) * wts
        v = np.where(punch[..., None], np.where(idx == 3, 0.0, 1.0 - w3[idx]), 1.0 - w4[idx]) * wts
        A, B, C = (w * w).sum(-1), (w * v).sum(-1), (v * v).sum(-1)
        X = (w[..., None] * rgb).sum(-2)
        Y = (v[..., None] * rgb).sum(-2)
        det = A * C - B * B
        ok = np.abs(det) > 1e-6
        safe = np.where(ok, det, 1.0)[..., None]
        n0 = np.clip((C[..., None] * X - B[..., None] * Y) / safe, 0, 255)
        n1 = np.clip((A[..., None] * Y - B[..., None] * X) / safe, 0, 255)
        r0, r1, ridx, rerr = _enc_dxt_fit(rgb, opaque, wts, punch, n0, n1)
        better = ok & (rerr < err)
        c0, c1 = np.where(better, r0, c0), np.where(better, r1, c1)
        idx = np.where(better[..., None], ridx, idx)
        err = np.where(better, rerr, err)
    bits = np.zeros(idx.shape[:-1], np.uint64)
    for p in range(16):
        bits |= idx[..., p].astype(np.uint64) << np.uint64(2 * p)
    return c0.astype(np.uint16), c1.astype(np.uint16), bits.astype(np.uint32)


def _enc_dxt5_alpha(a):
    lo, hi = a.min(-1), a.max(-1)
    a0 = np.rint(hi).astype(np.int64)
    a1 = np.rint(lo).astype(np.int64)
    a1 = np.where(a0 == a1, np.maximum(a0 - 1, 0), a1)
    a0 = np.where(a0 == a1, a1 + 1, a0)
    pal = np.stack([a0, a1] + [((7 - k) * a0 + k * a1) // 7 for k in range(1, 7)], -1).astype(np.float64)
    idx = np.abs(a[..., :, None] - pal[..., None, :]).argmin(-1)
    bits = np.zeros(idx.shape[:-1], np.uint64)
    for p in range(16):
        bits |= idx[..., p].astype(np.uint64) << np.uint64(3 * p)
    out = np.zeros(idx.shape[:-1] + (8,), np.uint8)
    out[..., 0], out[..., 1] = a0, a1
    for k in range(6):
        out[..., 2 + k] = ((bits >> np.uint64(8 * k)) & np.uint64(0xFF)).astype(np.uint8)
    return out


def _enc_dxt_color_bytes(c0, c1, bits):
    out = np.zeros(c0.shape + (8,), np.uint8)
    out[..., 0], out[..., 1] = c0 & 0xFF, c0 >> 8
    out[..., 2], out[..., 3] = c1 & 0xFF, c1 >> 8
    for k in range(4):
        out[..., 4 + k] = (bits >> (8 * k)) & 0xFF
    return out


def encode_texture_level(rgba, fmt, typ=0):
    """One mip level in GXT storage order (swizzled unless the texture type is linear)."""
    rgba = np.ascontiguousarray(rgba, np.uint8)
    h, w = rgba.shape[:2]
    swz = typ in (0, 2, 5)
    if fmt == "RGBA8":
        if not swz:
            return rgba.tobytes()
        x, y = swizzle_coords(w, h)
        return rgba[y, x].tobytes()
    px = _enc_dxt_blocks(rgba)
    bh, bw = px.shape[:2]
    if fmt == "DXT1":
        punch = (px[..., 3] < 128).any(-1)
        blk = _enc_dxt_color_bytes(*_enc_dxt_color(px, punch))
    else:
        c = _enc_dxt_color_bytes(*_enc_dxt_color(px, np.zeros((bh, bw), bool)))
        if fmt == "DXT5":
            a = _enc_dxt5_alpha(px[..., 3])
        elif fmt == "DXT3":
            q = np.clip(np.rint(px[..., 3] / 17), 0, 15).astype(np.uint8)
            a = (q[..., 0::2] | (q[..., 1::2] << 4)).astype(np.uint8)
        else:
            raise GfxError("can't encode %s" % fmt)
        blk = np.concatenate([a, c], -1)
    if swz:
        bx, by = swizzle_coords(bw, bh)
        blk = blk[by, bx]
    else:
        blk = blk.reshape(-1, blk.shape[-1])
    return blk.tobytes()


def downsample_half(rgba):
    """2x2 box filter (odd edges keep their last row/column)."""
    a = np.asarray(rgba, np.float64)
    h, w = a.shape[:2]
    if h > 1:
        a = (a[0:h - h % 2:2] + a[1:h - h % 2 + 1:2]) / 2 if h >= 2 else a
    if w > 1:
        a = (a[:, 0:w - w % 2:2] + a[:, 1:w - w % 2 + 1:2]) / 2 if w >= 2 else a
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


def resize_rgba(rgba, w, h):
    """Bilinear resize without external libraries (used to reach power-of-two sizes)."""
    a = np.asarray(rgba, np.float64)
    sh, sw = a.shape[:2]
    if (sw, sh) == (w, h):
        return np.asarray(rgba, np.uint8)
    ys = np.clip((np.arange(h) + 0.5) * sh / h - 0.5, 0, sh - 1)
    xs = np.clip((np.arange(w) + 0.5) * sw / w - 0.5, 0, sw - 1)
    y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
    y1, x1 = np.minimum(y0 + 1, sh - 1), np.minimum(x0 + 1, sw - 1)
    fy, fx = (ys - y0)[:, None, None], (xs - x0)[None, :, None]
    top = a[y0][:, x0] * (1 - fx) + a[y0][:, x1] * fx
    bot = a[y1][:, x0] * (1 - fx) + a[y1][:, x1] * fx
    return np.clip(np.rint(top * (1 - fy) + bot * fy), 0, 255).astype(np.uint8)


def _pow2_floor(x):
    return 1 << max(0, int(x).bit_length() - 1)


def choose_texture_format(rgba, fmt="AUTO"):
    if fmt != "AUTO":
        return fmt
    alpha = np.asarray(rgba)[..., 3]
    if alpha.min() >= 250:
        return "DXT1"
    return "DXT1" if np.isin(alpha, (0, 255)).all() else "DXT5"


# GXT v2 control word 0 without format bit 7 and mip count, as in retail tex/*.gfx (filters etc.)
_GXT_WORD0_BASE = 0x03E00090


def build_gxt(rgba, fmt="AUTO", mipmaps=True):
    """A one-texture swizzled GXT v2 (the layout of the retail tex/ files). rgba: (h, w, 4) uint8,
    power-of-two sizes. Returns (bytes, format)."""
    rgba = np.ascontiguousarray(rgba, np.uint8)
    h, w = rgba.shape[:2]
    if w & (w - 1) or h & (h - 1) or w > 4096 or h > 4096:
        raise GfxError("texture size must be a power of two up to 4096 (got %dx%d)" % (w, h))
    fmt = choose_texture_format(rgba, fmt)
    code = GXT_FORMAT_CODES[fmt]
    levels, img = [], rgba
    while True:
        levels.append(encode_texture_level(img, fmt, 0))
        lw, lh = img.shape[1], img.shape[0]
        if not mipmaps or (lw == 1 and lh == 1) or len(levels) == 13:
            break                              # retail chains go down to 1x1
        img = downsample_half(img)
    payload = b"".join(levels)
    payload += bytes(-len(payload) % 16)       # data size is a multiple of 16 in retail files
    mips = len(levels)
    w0 = _GXT_WORD0_BASE | ((code >> 7) << 31) | ((mips - 1) << 17)
    w1 = (0 << 29) | ((code & 0x1F) << 24) | ((w.bit_length() - 1) << 16) | (h.bit_length() - 1)
    head = struct.pack("<4sIIIIIII", b"GXT\0", 0x10000002, 1, 0x40, len(payload), 0, 0, 0)
    entry = struct.pack("<IIiIIIII", 0x40, len(payload), 0, 0, w0, w1, 0, 0x80000000)
    return head + entry + payload, fmt


def texture_entry_hash(name):
    """Entry hash used for new texture files (retail files use an unknown asset hash; any value
    works as long as the model's type-17 reference carries the same one)."""
    return fnv1a(name.lower() + "#gxt")


def build_texture_gfx(name, gxt, entry_hash=None, build_date=0x20110828):
    """Wrap a GXT in a tex/<name>.gfx container (layout of the retail texture files):
    0x00 'GFX2' | date | FNV(name) | size | 2 chunks | 0x80 object base | 0x100 bulk base | 1 buffer
    0x30 directory: entry hash, type 3 | 0x00070103 ... buffer at 0x100 holding the GXT."""
    name = os.path.splitext(os.path.basename(name))[0]
    entry_hash = texture_entry_hash(name) if entry_hash is None else entry_hash
    size = (0x100 + len(gxt) + 0xFF) & ~0xFF
    out = bytearray(size)
    file_hash = fnv1a(name.lower())
    struct.pack_into("<4sIIIIIII", out, 0, b"GFX2", build_date, file_hash, size, 2, 0x80, 0x100, 1)
    struct.pack_into("<IIII", out, 0x30, entry_hash, 0x01070003, 0, 0x10)
    struct.pack_into("<IIII", out, 0x80, file_hash, 0x01070000, 0, len(gxt))
    out[0x100:0x100 + len(gxt)] = gxt
    return bytes(out), file_hash, entry_hash


def texture_gfx_hashes(data):
    """(file hash, entry hash) of a tex/*.gfx container, as a model's type-17 record stores them."""
    data = bytes(data[:0x40])
    if data[:4] != b"GFX2":
        raise GfxError("not a GFX2 texture file")
    return struct.unpack_from("<I", data, 8)[0], struct.unpack_from("<I", data, 0x30)[0]


def make_texture_file(name, rgba, fmt="AUTO", mipmaps=True, fit_pow2=True, entry_hash=None):
    """Image -> complete tex/<name>.gfx. Returns (bytes, info dict)."""
    rgba = np.ascontiguousarray(rgba, np.uint8)
    h, w = rgba.shape[:2]
    if w & (w - 1) or h & (h - 1):
        if not fit_pow2:
            raise GfxError("texture size must be a power of two (got %dx%d)" % (w, h))
        rgba = resize_rgba(rgba, min(4096, _pow2_floor(w * 1.42)), min(4096, _pow2_floor(h * 1.42)))
    gxt, used = build_gxt(rgba, fmt, mipmaps)
    data, fh, eh = build_texture_gfx(name, gxt, entry_hash)
    return data, {"format": used, "width": rgba.shape[1], "height": rgba.shape[0],
                  "file_hash": fh, "entry_hash": eh, "size": len(data)}


def patch_texture_ref(gfx, chunk_index, file_hash, entry_hash):
    """Point a model's type-17 texture reference at another texture file."""
    c = gfx.chunks[chunk_index]
    if c.type != 17 or c.size < 8:
        raise GfxError("chunk %d is not a texture reference" % chunk_index)
    struct.pack_into("<II", gfx.data, gfx.data_base + c.off, file_hash, entry_hash)


def set_gfx_name(data, name):
    """Make a .gfx header's name hash match `name` (the game checks it against the file name)."""
    struct.pack_into("<I", data, 8, fnv1a(os.path.splitext(os.path.basename(name))[0].lower()))


# A model that links textures with new names carries their list after its last buffer:
# "GRMODTEX" + "tex/<name>.gfx" lines + NUL, padded to 0x80, inside the size the header
# declares. The game never reads past its buffers; gravmod reads the list to add those
# textures to the game's file index when it can't list ux0 folders (probe mode).
GRMOD_TEXLIST = b"GRMODTEX"


def with_texture_list(data, tex_names):
    """data (bytes/bytearray of a .gfx) with its texture list replaced by tex_names."""
    gfx = GfxFile(bytes(data))
    end = max([gfx.bulk_base] + [b.off + b.size for b in gfx.buffers])
    out = bytearray(data[:end])
    names = sorted(set(n for n in tex_names if n))
    if names:
        out += GRMOD_TEXLIST + "".join("tex/%s.gfx\n" % n for n in names).encode("ascii") + bytes(1)
    out += bytes(-len(out) % 0x80)
    struct.pack_into("<I", out, 0xC, len(out))
    return out


def texture_list_of(data):
    i = bytes(data).rfind(GRMOD_TEXLIST)
    if i < 0:
        return []
    raw = bytes(data[i + len(GRMOD_TEXLIST):]).split(bytes(1), 1)[0].decode("ascii", "replace")
    return [line for line in raw.split("\n") if line]


# --------------------------------------------------------------------------------------
# Lua data scripts (lua/Game/Param/YureMono)
# --------------------------------------------------------------------------------------
LUA_HEADER = b"\x1bLua\x51\x00\x01\x04\x04\x04\x04\x00"
LUA_OPS = ("MOVE LOADK LOADBOOL LOADNIL GETUPVAL GETGLOBAL GETTABLE SETGLOBAL SETUPVAL SETTABLE NEWTABLE "
           "SELF ADD SUB MUL DIV MOD POW UNM NOT LEN CONCAT JMP EQ LT LE TEST TESTSET CALL TAILCALL RETURN "
           "FORLOOP FORPREP TFORLOOP SETLIST CLOSE CLOSURE VARARG").split()
_OP = {n: i for i, n in enumerate(LUA_OPS)}
_FIELDS_PER_FLUSH = 50
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_KEYWORDS = set("and break do else elseif end false for function if in local nil not or repeat "
                "return then true until while".split())


class LuaError(Exception):
    pass


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


class LuaTable:
    """Lua table that keeps constructor order (array part, then fields in order)."""
    def __init__(self):
        self.array = []
        self.fields = []          # [(key, value)]

    def _is_index(self, k):
        return isinstance(k, float) and k == int(k) and 1 <= k <= len(self.array) + 1

    def set(self, k, v):
        if self._is_index(k):
            i = int(k)
            if i == len(self.array) + 1:
                self.array.append(v)
            else:
                self.array[i - 1] = v
            return
        for j, (kk, _) in enumerate(self.fields):
            if kk == k and type(kk) is type(k):
                self.fields[j] = (k, v)
                return
        self.fields.append((k, v))

    def get(self, k, default=None):
        if isinstance(k, float) and k == int(k) and 1 <= k <= len(self.array):
            return self.array[int(k) - 1]
        for kk, v in self.fields:
            if kk == k and type(kk) is type(k):
                return v
        return default


class LuaGlobal:
    """A global read in an expression (kYm_* constants, a collision table defined earlier)."""
    def __init__(self, name, value=None):
        self.name, self.value = name, value


class LuaNeg:
    def __init__(self, v):
        self.v = v


# ---- bytecode ---------------------------------------------------------------------------
class _Reader:
    def __init__(self, d):
        self.d, self.p = d, 0

    def u8(self):
        self.p += 1
        return self.d[self.p - 1]

    def u32(self):
        self.p += 4
        return struct.unpack_from("<I", self.d, self.p - 4)[0]

    def string(self):
        n = self.u32()
        if not n:
            return None
        s = self.d[self.p:self.p + n - 1]
        self.p += n
        return s.decode("latin-1")


def _read_function(r):
    f = {"source": r.string(), "line": r.u32(), "lastline": r.u32()}
    f["nups"], f["nparams"], f["vararg"], f["stack"] = r.u8(), r.u8(), r.u8(), r.u8()
    f["code"] = [r.u32() for _ in range(r.u32())]
    k = []
    for _ in range(r.u32()):
        t = r.u8()
        if t == 0:
            k.append(None)
        elif t == 1:
            k.append(bool(r.u8()))
        elif t == 3:
            r.p += 4
            k.append(struct.unpack_from("<f", r.d, r.p - 4)[0])
        elif t == 4:
            k.append(r.string())
        else:
            raise LuaError("unknown constant type %d" % t)
    f["k"] = k
    f["protos"] = [_read_function(r) for _ in range(r.u32())]
    f["lineinfo"] = [r.u32() for _ in range(r.u32())]
    f["locals"] = [(r.string(), r.u32(), r.u32()) for _ in range(r.u32())]
    f["upvalues"] = [r.string() for _ in range(r.u32())]
    return f


def is_lua_bytecode(data):
    return bytes(data[:12]) == LUA_HEADER


def lua_run(data, env=None):
    """Run a data chunk symbolically; returns [(global name, value)] in assignment order."""
    data = bytes(data)
    if not is_lua_bytecode(data):
        raise LuaError("not a Gravity Rush Lua 5.1 chunk (expected float-number bytecode)")
    r = _Reader(data)
    r.p = 12
    f = _read_function(r)
    if f["protos"]:
        raise LuaError("this chunk defines functions; only data scripts are supported")
    k, reg, env, out = f["k"], [None] * 256, dict(env or {}), []
    defined = set()

    def rk(x):
        return k[x - 256] if x >= 256 else reg[x]

    for ins in f["code"]:
        op = LUA_OPS[ins & 63]
        a, c, b, bx = (ins >> 6) & 255, (ins >> 14) & 511, (ins >> 23) & 511, ins >> 14
        if op == "MOVE":
            reg[a] = reg[b]
        elif op == "LOADK":
            reg[a] = k[bx]
        elif op == "LOADBOOL":
            if c:
                raise LuaError("conditional code is not supported")
            reg[a] = bool(b)
        elif op == "LOADNIL":
            for j in range(a, b + 1):
                reg[j] = None
        elif op == "GETGLOBAL":
            reg[a] = LuaGlobal(k[bx], env.get(k[bx]))
        elif op == "SETGLOBAL":
            v = reg[a]
            env[k[bx]] = v.value if isinstance(v, LuaGlobal) else v
            out = [(n, x) for n, x in out if n != k[bx]] + [(k[bx], v)]
            defined.add(k[bx])
        elif op == "GETTABLE":
            t = reg[b]
            t = t.value if isinstance(t, LuaGlobal) else t
            if not isinstance(t, LuaTable):
                raise LuaError("indexing a value that is not a table")
            reg[a] = t.get(rk(c))
        elif op == "SETTABLE":
            reg[a].set(rk(b), rk(c))
        elif op == "NEWTABLE":
            reg[a] = LuaTable()
        elif op == "SETLIST":
            if b == 0 or c == 0:
                raise LuaError("open SETLIST is not supported")
            for j in range(1, b + 1):
                reg[a].set(float((c - 1) * _FIELDS_PER_FLUSH + j), reg[a + j])
        elif op == "UNM":
            v = reg[b]
            v = v.value if isinstance(v, LuaGlobal) and isinstance(v.value, float) else v
            reg[a] = -v if isinstance(v, float) else LuaNeg(v)
        elif op == "RETURN":
            break
        else:
            raise LuaError("opcode %s is not supported in a data script" % op)
    return out


# ---- source writer -----------------------------------------------------------------------
def lua_number(x):
    x = f32(float(x))
    if x == int(x) and abs(x) < 1e9:
        return "%d" % x
    for p in range(1, 10):
        s = "%.*g" % (p, x)
        if f32(float(s)) == x:
            return s
    return repr(x)


def lua_string(s):
    return '"' + "".join(
        "\\\\" if ch == "\\" else '\\"' if ch == '"' else "\\n" if ch == "\n" else
        ch if 32 <= ord(ch) < 127 else "\\%d" % ord(ch) for ch in s) + '"'


def lua_key(k):
    if isinstance(k, str) and _IDENT.match(k) and k not in _KEYWORDS:
        return k
    return "[%s]" % lua_value(k)


def lua_value(v, ind="", names=None):
    names = names or {}
    if v is None:
        return "nil"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return lua_number(v)
    if isinstance(v, str):
        return lua_string(v)
    if isinstance(v, LuaGlobal):
        return v.name
    if isinstance(v, LuaNeg):
        return "-" + lua_value(v.v, ind, names)
    if isinstance(v, LuaTable):
        if id(v) in names:
            return names[id(v)]
        items = [lua_value(x, ind + "  ", names) for x in v.array]
        items += ["%s = %s" % (lua_key(kk), lua_value(x, ind + "  ", names)) for kk, x in v.fields]
        flat = "{ " + ", ".join(items) + " }" if items else "{}"
        if len(flat) + len(ind) <= 100 and "\n" not in flat:
            return flat
        return "{\n" + "".join("%s  %s,\n" % (ind, it) for it in items) + ind + "}"
    raise LuaError("cannot write %r" % (v,))


def lua_decompile(data, env=None):
    names, lines = {}, ["-- Gravity Rush data script (Lua 5.1, float numbers). Edit and compile with the",
                        "-- gravity_rush_gfx add-on; only 'Name = value' statements are supported.", ""]
    for name, v in lua_run(data, env):
        lines += ["%s = %s" % (name, lua_value(v, "", names)), ""]
        if isinstance(v, LuaTable):
            names[id(v)] = name
    return "\n".join(lines)


# ---- source parser -----------------------------------------------------------------------
_TOKEN = re.compile(r"""\s+|--\[(=*)\[.*?\]\1\]|--[^\n]*
    |(?P<num>0[xX][0-9a-fA-F]+|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)
    |(?P<str>"(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*')
    |(?P<name>[A-Za-z_][A-Za-z0-9_]*)
    |(?P<op>[{}\[\]=,;.\-()])""", re.S | re.X)
_ESC = {"n": "\n", "t": "\t", "r": "\r", "a": "\a", "b": "\b", "f": "\f", "v": "\v"}


def _unescape(s):
    out, i, s = [], 0, s[1:-1]
    while i < len(s):
        if s[i] != "\\":
            out.append(s[i])
            i += 1
            continue
        i += 1
        j = i
        while j < len(s) and j - i < 3 and s[j].isdigit():
            j += 1
        if j > i:
            out.append(chr(int(s[i:j])))
            i = j
        else:
            out.append(_ESC.get(s[i], s[i]))
            i += 1
    return "".join(out)


def _tokenize(src):
    pos, line, toks = 0, 1, []
    while pos < len(src):
        m = _TOKEN.match(src, pos)
        if not m:
            raise LuaError("line %d: unexpected %r" % (line, src[pos:pos + 12]))
        if m.group("num"):
            t = m.group("num")
            toks.append(("num", float(int(t, 16)) if t[:2].lower() == "0x" else float(t), line))
        elif m.group("str"):
            toks.append(("str", _unescape(m.group("str")), line))
        elif m.group("name"):
            toks.append(("name", m.group("name"), line))
        elif m.group("op"):
            toks.append(("op", m.group("op"), line))
        line += src.count("\n", pos, m.end())
        pos = m.end()
    toks.append(("eof", None, line))
    return toks


class _Parser:
    def __init__(self, src):
        self.t, self.i = _tokenize(src), 0

    def peek(self, o=0):
        return self.t[self.i + o]

    def take(self):
        self.i += 1
        return self.t[self.i - 1]

    def expect(self, kind, val=None):
        t = self.take()
        if t[0] != kind or (val is not None and t[1] != val):
            raise LuaError("line %d: expected %s, found %r" % (t[2], val or kind, t[1]))
        return t

    def is_op(self, v, o=0):
        return self.peek(o)[:2] == ("op", v)

    def chunk(self):
        stmts = []
        while self.peek()[0] != "eof":
            if self.is_op(";"):
                self.take()
                continue
            t = self.expect("name")
            if t[1] == "return":
                break
            if t[1] in _KEYWORDS:
                raise LuaError("line %d: only 'Name = value' statements are supported" % t[2])
            self.expect("op", "=")
            stmts.append((t[1], self.expr()))
        return stmts

    def expr(self):
        t = self.take()
        if t[:2] == ("op", "-"):
            v = self.expr()
            return ("const", -v[1]) if v[0] == "const" and isinstance(v[1], float) else ("neg", v)
        if t[:2] == ("op", "("):
            v = self.expr()
            self.expect("op", ")")
            return v
        if t[0] in ("num", "str"):
            return ("const", t[1])
        if t[0] == "name":
            if t[1] in ("true", "false"):
                return ("const", t[1] == "true")
            if t[1] == "nil":
                return ("const", None)
            if t[1] in _KEYWORDS:
                raise LuaError("line %d: unexpected '%s'" % (t[2], t[1]))
            node = ("global", t[1])
            while self.is_op(".") or self.is_op("["):
                if self.take()[1] == ".":
                    node = ("index", node, ("const", self.expect("name")[1]))
                else:
                    key = self.expr()
                    self.expect("op", "]")
                    node = ("index", node, key)
            return node
        if t[:2] == ("op", "{"):
            items = []      # ("item", value) | ("field", key, value), in source order
            while not self.is_op("}"):
                if self.is_op("["):
                    self.take()
                    key = self.expr()
                    self.expect("op", "]")
                    self.expect("op", "=")
                    items.append(("field", key, self.expr()))
                elif self.peek()[0] == "name" and self.is_op("=", 1) and self.peek()[1] not in _KEYWORDS:
                    key = ("const", self.take()[1])
                    self.take()
                    items.append(("field", key, self.expr()))
                else:
                    items.append(("item", self.expr()))
                if self.is_op(",") or self.is_op(";"):
                    self.take()
                elif not self.is_op("}"):
                    raise LuaError("line %d: expected ',' or '}' in a table" % self.peek()[2])
            self.take()
            return ("table", items)
        raise LuaError("line %d: unexpected %r" % (t[2], t[1]))


# ---- compiler (same instruction patterns as luac 5.1) -----------------------------------
def _int2fb(x):
    e = 0
    while x >= 16:
        x = (x + 1) >> 1
        e += 1
    return x if x < 8 else ((e + 1) << 3) | (x - 8)


class _Compiler:
    def __init__(self):
        self.code, self.k, self.kmap, self.maxstack = [], [], {}, 2

    def const(self, v):
        v = f32(v) if isinstance(v, float) else v
        key = (type(v).__name__, v)
        if key not in self.kmap:
            self.kmap[key] = len(self.k)
            self.k.append(v)
        return self.kmap[key]

    def emit(self, op, a=0, b=0, c=0, bx=None):
        self.code.append(_OP[op] | a << 6 | (bx << 14 if bx is not None else c << 14 | b << 23))

    def use(self, r):
        if r >= 250:
            raise LuaError("tables are nested too deeply")
        self.maxstack = max(self.maxstack, r + 1)

    def rk(self, node, free):
        if node[0] == "const" and node[1] is not None:
            idx = self.const(node[1])
            if idx < 256:
                return idx + 256, free
        self.expr(node, free)
        return free, free + 1

    def expr(self, node, r):
        self.use(r)
        kind = node[0]
        if kind == "const":
            v = node[1]
            if v is None:
                self.emit("LOADNIL", r, r, 0)
            elif isinstance(v, bool):
                self.emit("LOADBOOL", r, int(v), 0)
            else:
                self.emit("LOADK", r, bx=self.const(v))
        elif kind == "global":
            self.emit("GETGLOBAL", r, bx=self.const(node[1]))
        elif kind == "neg":
            self.expr(node[1], r)
            self.emit("UNM", r, r, 0)
        elif kind == "index":
            self.expr(node[1], r)
            key, _ = self.rk(node[2], r + 1)
            self.emit("GETTABLE", r, r, key)
        elif kind == "table":
            items = node[1]
            n_arr = sum(1 for it in items if it[0] == "item")
            self.emit("NEWTABLE", r, _int2fb(n_arr), _int2fb(len(items) - n_arr))
            pending, batch = 0, 1
            for it in items:
                if it[0] == "item":
                    self.expr(it[1], r + 1 + pending)
                    pending += 1
                    if pending == _FIELDS_PER_FLUSH:
                        self.emit("SETLIST", r, pending, batch)
                        pending, batch = 0, batch + 1
                else:
                    free = r + 1 + pending
                    kr, free = self.rk(it[1], free)
                    vr, free = self.rk(it[2], free)
                    self.emit("SETTABLE", r, kr, vr)
            if pending:
                self.emit("SETLIST", r, pending, batch)
        else:
            raise LuaError("cannot compile %r" % (kind,))


def _dump_string(s):
    if s is None:
        return struct.pack("<I", 0)
    b = s.encode("latin-1") + b"\0"
    return struct.pack("<I", len(b)) + b


def lua_compile(src, chunkname="=gravmod"):
    """Compile a data script to Gravity Rush Lua 5.1 bytecode (float numbers, stripped)."""
    c = _Compiler()
    for name, node in _Parser(src).chunk():
        c.expr(node, 0)
        c.emit("SETGLOBAL", 0, bx=c.const(name))
    c.emit("RETURN", 0, 1, 0)
    if len(c.k) >= (1 << 18):
        raise LuaError("too many constants")
    out = bytearray(LUA_HEADER)
    out += _dump_string(chunkname) + struct.pack("<II", 0, 0) + bytes([0, 0, 2, c.maxstack])
    out += struct.pack("<I", len(c.code)) + b"".join(struct.pack("<I", i) for i in c.code)
    out += struct.pack("<I", len(c.k))
    for v in c.k:
        if isinstance(v, bool):
            out += bytes([1, int(v)])
        elif isinstance(v, float):
            out += b"\3" + struct.pack("<f", v)
        else:
            out += b"\4" + _dump_string(v)
    out += struct.pack("<IIII", 0, 0, 0, 0)  # no functions, line info, locals or upvalue names
    return bytes(out)


def lua_plain(v):
    """LuaTable/LuaGlobal tree -> plain Python (lists, dicts, {'$global': name})."""
    if isinstance(v, LuaTable):
        if not v.fields:
            return [lua_plain(x) for x in v.array]
        d = {float(i + 1): lua_plain(x) for i, x in enumerate(v.array)}
        d.update((k, lua_plain(x)) for k, x in v.fields)
        return d
    if isinstance(v, LuaGlobal):
        return {"$global": v.name}
    if isinstance(v, LuaNeg):
        return {"$neg": lua_plain(v.v)}
    return v


# --------------------------------------------------------------------------------------
# YureMono (swaying-parts physics) scripts
# --------------------------------------------------------------------------------------
# Ym_Common.lua maps a model name to {global, script}: Ym_AssociateFile["kit01_base"] =
# {"Ym_Kit01", "/Game/Param/YureMono/Ym_Kit01.lua"}. The script defines collision sets
# (lists of spheres / capsules attached to nodes) and the chain list named by the global:
# each chain is a table of parameters plus an array of nodes ({"bone", overrides...}, root
# to tip); a Cloth chain's array holds strips instead, each an array of nodes. The engine reads these from C: names below are the game's
# own; descriptions are interpretations (Japanese romaji: bane = spring, chijimi = shrink,
# nobi = stretch, yure = sway).
YM_SCRIPT_DIR = "lua/Game/Param/YureMono"
YM_COMMON = YM_SCRIPT_DIR + "/Ym_Common.lua"
YM_CHAIN_TYPES = ("kYm_Type_KitHair", "kYm_Type_KitScarf", "kYm_Type_Himo", "kYm_Type_Obi", "kYm_Type_Cloth")
YM_COL_TYPES = ("kYm_ColType_Sphere", "kYm_ColType_Cupsle", "kYm_ColType_Surface")
YM_PARAM_DOCS = {
    # chain parameters (n = number of retail chains using it)
    "Type": "Chain solver: KitHair (hair strands), KitScarf (Kat's scarf, uses Width), Himo (strings), Obi (sash), Cloth (skirts, 3 bones per node)",
    "Collision": "Collision set the chain collides with",
    "GrvRate": "Gravity multiplier (0 = weightless, 1 = full gravity)",
    "AirReg": "Air resistance / damping (0 = none, 0.5 = heavy)",
    "AirRegV": "Scarf: damping of velocity",
    "AirRegP": "Scarf: damping of position",
    "AirBottom": "Minimum air resistance",
    "AnimRate": "How strongly the animation pose pulls the bone back (0 = free physics, 1 = follows the animation)",
    "ColRad": "Collision radius of the chain bones",
    "BeneChijimi": "Spring stiffness against compression",
    "BeneNobi": "Spring stiffness against stretching",
    "BeneChijimiX": "Cloth: compression stiffness across the cloth (X)",
    "BeneChijimiZ": "Cloth: compression stiffness along the cloth (Z)",
    "BeneNobiX": "Cloth: stretch stiffness across the cloth (X)",
    "BeneNobiZ": "Cloth: stretch stiffness along the cloth (Z)",
    "IsFitLen": "Keep every bone at its rest length",
    "CalLoopNum": "Solver iterations per frame (3-6 in the game)",
    "Width": "Scarf ribbon width",
    "StraightPow": "Force pulling the chain straight",
    "StraightPowZ": "Force pulling the chain straight along Z",
    "ColPowXHalf": "Cloth: collision push across the cloth",
    "IsLastCol": "Also collide the last node",
    "IsTube": "Cloth wraps around (closed tube, e.g. a full skirt)",
    "PressAxis": "Axis the collision push is limited to",
    "NoAirRegRate": "Scarf: rates where air resistance is ignored",
    "VibParam": "Flutter / wind response: list of {Spd, SpdAir, Pow, PowAir}",
    "VibParamL": "Scarf left side flutter: list of {Spd, SpdAir, Pow, PowAir}, TrgNode",
    "VibParamR": "Scarf right side flutter: list of {Spd, SpdAir, Pow, PowAir}, TrgNode",
    # chain list fields
    "Gravity": "Gravity vector override for this model",
    "Dbg_DispNode": "Debug display only (ignored in retail)",
    "Dbg_DispNodeA": "Debug display only (ignored in retail)",
    "Dbg_IsDispBody": "Debug display only (ignored in retail)",
    "Dbg_IsDispMyCol": "Debug display only (ignored in retail)",
    # collision shapes
    "Node": "Bone the sphere is attached to",
    "Pos": "Sphere centre in the bone's space (game units)",
    "Rad": "Radius (game units)",
    "Node0": "Bone at the first end of the capsule",
    "Pos0": "First end in Node0's space",
    "Node1": "Bone at the second end of the capsule",
    "Pos1": "Second end in Node1's space",
    "Vec": "Surface normal",
    "Dbg_IsDisp": "Debug display only (ignored in retail)",
}
YM_CHAIN_KEYS = ("Type", "Collision", "GrvRate", "AirReg", "AirRegV", "AirRegP", "AirBottom", "AnimRate",
                 "ColRad", "BeneChijimi", "BeneNobi", "BeneChijimiX", "BeneChijimiZ", "BeneNobiX",
                 "BeneNobiZ", "IsFitLen", "CalLoopNum", "Width", "StraightPow", "StraightPowZ",
                 "ColPowXHalf", "IsLastCol", "IsTube", "PressAxis", "NoAirRegRate", "VibParam",
                 "VibParamL", "VibParamR")
YM_NODE_KEYS = ("AnimRate", "ColRad", "AirReg", "GrvRate", "StraightPowZ")
YM_SHAPE_KEYS = ("Type", "Node", "Pos", "Rad", "Node0", "Pos0", "Node1", "Pos1", "Vec")
YM_LIST_KEYS = ("Gravity",)


def _ym_param(key, v, names):
    """(key, kind, value) with kind NUM, BOOL, STR, GLOBAL, VEC or LUA (Lua source text)."""
    if isinstance(v, bool):
        return (key, "BOOL", v)
    if isinstance(v, float):
        return (key, "NUM", v)
    if isinstance(v, str):
        return (key, "STR", v)
    if isinstance(v, LuaGlobal):
        return (key, "GLOBAL", v.name)
    if (isinstance(v, LuaTable) and id(v) not in names and not v.fields and 1 <= len(v.array) <= 4
            and all(isinstance(x, float) for x in v.array)):
        return (key, "VEC", [float(x) for x in v.array])
    return (key, "LUA", lua_value(v, "", names))


def ym_param_source(p):
    key, kind, v = p
    if kind == "NUM":
        return lua_number(v)
    if kind == "BOOL":
        return "true" if v else "false"
    if kind == "STR":
        return lua_string(v)
    if kind == "GLOBAL":
        if not _IDENT.match(v or ""):
            raise LuaError("parameter %s: %r is not a valid global name" % (key, v))
        return v
    if kind == "VEC":
        return "{ " + ", ".join(lua_number(x) for x in v) + " }"
    return v.strip() or "nil"


def _ym_params(t, names, skip_array=True):
    return [_ym_param(k, v, names) for k, v in t.fields if isinstance(k, str)]


def ym_parse(data, env=None):
    """YureMono script -> editable description (see ym_source)."""
    globs = lua_run(data, env)
    names, order, colsets, main = {}, [], {}, None
    # the chain list is the last table whose array holds chain tables with nodes
    def is_chain_list(v):
        return (isinstance(v, LuaTable) and v.array and all(isinstance(c, LuaTable) for c in v.array)
                and any(isinstance(c.get("Type"), LuaGlobal) and c.get("Type").name.startswith("kYm_Type_")
                        for c in v.array))

    def is_colset(v):
        return (isinstance(v, LuaTable) and v.array and not v.fields
                and all(isinstance(s, LuaTable) and isinstance(s.get("Type"), LuaGlobal)
                        and s.get("Type").name.startswith("kYm_ColType_") for s in v.array))

    main_name = next((n for n, v in reversed(globs) if is_chain_list(v)), None)
    desc = {"name": main_name, "order": [], "colsets": {}, "chains": [], "fields": []}
    for name, v in globs:
        if name == main_name:
            desc["order"].append(["MAIN", name, ""])
            desc["fields"] = _ym_params(v, names)
            for ch in v.array:
                nodes = []

                def node(nd, strip):
                    if isinstance(nd, LuaTable) and nd.array and all(isinstance(b, str) for b in nd.array):
                        return {"bones": list(nd.array), "params": _ym_params(nd, names), "strip": strip}
                    raise LuaError("%s: unsupported node entry" % name)

                strip_params = {}
                for k, nd in enumerate(ch.array):
                    if isinstance(nd, LuaTable) and nd.array and all(isinstance(x, LuaTable) for x in nd.array):
                        nodes += [node(x, k) for x in nd.array]          # cloth strip
                        if nd.fields:
                            strip_params[k] = _ym_params(nd, names)
                    else:
                        nodes.append(node(nd, -1))
                desc["chains"].append({"params": _ym_params(ch, names), "nodes": nodes, "strip_params": strip_params})
        elif is_colset(v) and id(v) not in names:
            desc["order"].append(["COL", name, ""])
            desc["colsets"][name] = [_ym_params(s, names) for s in v.array]
        elif isinstance(v, LuaGlobal):
            desc["order"].append(["LUA", name, v.name])
        else:
            desc["order"].append(["LUA", name, lua_value(v, "", names)])
        if isinstance(v, LuaTable):
            names[id(v)] = name
    if main_name is None:
        raise LuaError("no chain list found in this script")
    return desc


def _ym_table(params, array_items=(), ind="  "):
    items = list(array_items) + ["%s = %s" % (lua_key(k), ym_param_source((k, kind, v))) for k, kind, v in params]
    flat = "{ " + ", ".join(items) + " }"
    if len(flat) + len(ind) <= 100 and "\n" not in flat:
        return flat
    return "{\n" + "".join("%s  %s,\n" % (ind, it.replace("\n", "\n" + ind + "  ")) for it in items) + ind + "}"


def ym_source(desc):
    """Editable description -> Lua source (compile with lua_compile)."""
    lines = ["-- YureMono physics: %s (written by gravity_rush_gfx)" % desc["name"], ""]
    for kind, name, text in desc["order"]:
        if kind == "LUA":
            lines.append("%s = %s" % (name, text))
        elif kind == "COL":
            shapes = [_ym_table(s, (), "").replace("\n", "\n  ") for s in desc["colsets"].get(name, [])]
            lines.append("%s = {\n%s}" % (name, "".join("  %s,\n" % s for s in shapes)))
        elif kind == "MAIN":
            chains = []
            for ch in desc["chains"]:
                items, strips = [], {}          # node text, or a strip number (cloth)
                for nd in ch["nodes"]:
                    text = _ym_table(nd["params"], [lua_string(b) for b in nd["bones"]], "")
                    k = nd.get("strip", -1)
                    if k >= 0:
                        if k not in strips:
                            strips[k] = []
                            items.append(k)
                        strips[k].append(text)
                    else:
                        items.append(text)
                sp = ch.get("strip_params", {})
                nodes = [_ym_table(sp.get(it, []), strips[it], "") if isinstance(it, int) else it for it in items]
                chains.append(_ym_table(ch["params"], nodes, ""))
            body = "".join("  %s,\n" % c.replace("\n", "\n  ") for c in chains)
            body += "".join("  %s = %s,\n" % (lua_key(k), ym_param_source((k, kd, v))) for k, kd, v in desc["fields"])
            lines.append("%s = {\n%s}" % (name, body))
        lines.append("")
    return "\n".join(lines)


def ym_common_env(common_bytes):
    """Globals of Ym_Common.lua (the kYm_* constants every script uses)."""
    return dict(lua_run(common_bytes))


def ym_associations(common_bytes):
    """model name -> (global name, script path) from Ym_Common.lua."""
    t = ym_common_env(common_bytes).get("Ym_AssociateFile")
    out = {}
    if isinstance(t, LuaTable):
        for k, v in t.fields:
            if isinstance(v, LuaTable) and len(v.array) >= 2:
                out[k] = (v.array[0], v.array[1])
    return out


def ym_common_with(common_bytes, updates):
    """Ym_Common.lua bytecode with association entries added or replaced:
    updates = {model name: (global name, '/Game/Param/YureMono/<script>.lua')}."""
    globs = lua_run(common_bytes)
    for name, v in globs:
        if name == "Ym_AssociateFile" and isinstance(v, LuaTable):
            for model, (glob, path) in updates.items():
                entry = LuaTable()
                entry.set(1.0, glob)
                entry.set(2.0, path)
                v.set(model, entry)
    src = "\n".join("%s = %s" % (n, lua_value(v)) for n, v in globs)
    return lua_compile(src), src


def write_obj(gfx, path):
    meshes = gfx.find_meshes()
    base = 1
    with open(path, "w") as f:
        for mi, m in enumerate(meshes):
            v = gfx.read_vertices(m)
            P, N = v["pos"].astype(np.float64), v["nrm"].astype(np.float64)
            UV = v["uv"].astype(np.float64) / UV_SCALE
            f.write("o mesh%d\n" % mi)
            for p in P:
                f.write("v %.6f %.6f %.6f\n" % tuple(p))
            for t in UV:
                f.write("vt %.6f %.6f\n" % (t[0], 1.0 - t[1]))
            for n in N:
                f.write("vn %.5f %.5f %.5f\n" % tuple(n))
            for si, tris in enumerate(gfx.read_submeshes(m)):
                f.write("g mesh%d_sub%d\n" % (mi, si))
                for a, b, c in tris + base:
                    f.write("f %d/%d/%d %d/%d/%d %d/%d/%d\n" % (a, a, a, b, b, b, c, c, c))
            base += m.nverts


def _info(path):
    g = GfxFile(open(path, "rb").read(), path)
    print("GFX2 hash %08x  size %d (header says %d)  chunks %d" % (g.file_hash, len(g.data), g.file_size, g.count))
    for i, m in enumerate(g.find_meshes()):
        print(" mesh %d: %d verts, stride=%d, tail=%d, node=%s, %d submeshes (%s tris), skin=%s, bones=%s, materials=%s" % (
            i, m.nverts, m.stride, m.vertex_tail, m.node_id, len(m.ibs), "+".join(str(b.size // 6) for b in m.ibs),
            m.skin is not None, len(m.palette) if m.palette else None, m.submesh_materials))
    t = g.find_gxt()
    if t:
        x = parse_gxt(t)
        print(" texture: %s %dx%d, %d mips" % (x["format"], x["width"], x["height"], x["mips"]))
    print(" external texture refs:", ["%08x" % h for h, _ in g.ext_refs])


def main(argv):
    if len(argv) >= 2 and argv[0] == "info":
        _info(argv[1])
    elif len(argv) >= 3 and argv[0] == "obj":
        write_obj(GfxFile(open(argv[1], "rb").read()), argv[2])
    elif len(argv) >= 3 and argv[0] == "tex":
        from PIL import Image
        g = GfxFile(open(argv[1], "rb").read())
        Image.fromarray(decode_gxt(parse_gxt(g.find_gxt()))).save(argv[2])
    else:
        print("usage: gravity_rush_gfx.py info FILE.gfx | obj FILE.gfx OUT.obj | tex FILE.gfx OUT.png")


# --------------------------------------------------------------------------------------
# Blender layer
# --------------------------------------------------------------------------------------
if bpy is not None:

    def _to_blender(P, scale, z_up):
        P = np.asarray(P, np.float64)
        return (P @ AXIS.T if z_up else P) * scale

    def _from_blender(P, scale, z_up):
        P = np.asarray(P, np.float64) / scale
        return P @ AXIS if z_up else P

    def _world_matrix_to_blender(W, scale, z_up):
        """Convert a row-vector GFX bind matrix to Blender column-vector coordinates."""
        W = np.asarray(W, np.float64)
        game_col = W.T
        basis = AXIS @ game_col[:3, :3] @ AXIS.T if z_up else game_col[:3, :3]
        location = _to_blender(W[3, :3], scale, z_up)
        out = np.eye(4, dtype=np.float64)
        out[:3, :3] = basis
        out[:3, 3] = location
        return mathutils.Matrix(out.tolist())

    def _build_armature(context, name, node_world, parents, scale, z_up, collection=None,
                        skeleton_resource=None, skeleton_source=None, bone_names=None, node_hashes=None):
        """Build a clean rig with bone local axes aligned to the GFX inverse-bind matrices.

        The GFX inverse-bind palette provides the bind/rest matrices needed for correct
        skinning. A compatible EAF .skel supplies the authoritative parent hierarchy and
        its local TRS is retained on the corresponding Blender bones for inspection and
        later animation decoding. The .skel TRS is not blindly substituted for the bind
        matrices: in the supplied samples it has a separate root/pose convention and doing
        so would move skinned vertices away from their original bind pose.
        """
        if not node_world:
            return None
        arm = bpy.data.armatures.new(name + "_armature")
        obj = bpy.data.objects.new(name + "_armature", arm)
        (collection if collection is not None else context.collection).objects.link(obj)
        arm.display_type = "STICK"
        if hasattr(arm, "show_names"):
            arm.show_names = False
        obj.show_in_front = True
        if skeleton_source:
            obj["gr_skeleton_source"] = str(skeleton_source)
            arm["gr_skeleton_source"] = str(skeleton_source)
        if skeleton_resource:
            arm["gr_skeleton_node_count"] = len(skeleton_resource.get("parents", {}))
            arm["gr_skeleton_local_trs_count"] = len(skeleton_resource.get("pose_records", []))

        heads, bases, rests = {}, {}, {}
        for node, W in node_world.items():
            try:
                full = _world_matrix_to_blender(W, scale, z_up)
                loc, quat, _scl = full.decompose()
                rot = quat.to_matrix()
                head = np.array(loc[:], dtype=np.float64)
                basis = np.array([[rot[r][c] for c in range(3)] for r in range(3)], dtype=np.float64)
                if not np.isfinite(head).all() or not np.isfinite(basis).all():
                    continue
                if not np.isfinite(np.linalg.norm(basis[:, 1])) or np.linalg.norm(basis[:, 1]) < 1e-8:
                    continue
                heads[int(node)] = head
                bases[int(node)] = basis
                rests[int(node)] = full
            except Exception:
                continue
        nodes = set(heads)
        if not nodes:
            bpy.data.objects.remove(obj, do_unlink=True)
            bpy.data.armatures.remove(arm)
            return None

        def nearest_present_ancestor(node):
            p = int(parents.get(node, -1))
            seen = {int(node)}
            while p not in nodes and p >= 0 and p not in seen:
                seen.add(p)
                p = int(parents.get(p, -1))
            return p if p in nodes and p != node else None

        parent_of = {n: nearest_present_ancestor(n) for n in nodes}
        children = {n: [] for n in nodes}
        for n, par in parent_of.items():
            if par is not None:
                dist = float(np.linalg.norm(heads[n] - heads[par]))
                if dist > 1e-6:
                    children[par].append((n, dist))

        # To preserve Pose Mode rotation axes, local +Y is aligned to the source bind
        # matrix's +Y axis. Old versions aimed the bone at a selected child joint, making
        # its local axes depend on branch geometry and causing visibly wrong rotations.
        min_len = max(0.018 * float(scale), 0.001)
        context.view_layer.objects.active = obj
        for selected in list(context.selected_objects):
            selected.select_set(False)
        obj.select_set(True)
        bpy.ops.object.mode_set(mode="EDIT")
        edit_bones = {}
        for node in sorted(nodes):
            head = heads[node]
            src_y = bases[node][:, 1].copy()
            src_y /= max(float(np.linalg.norm(src_y)), 1e-12)
            child_dists = sorted(d for _child, d in children[node])
            if child_dists:
                # Compact lengths avoid long intersecting sticks across branching rigs.
                length = max(min(child_dists) * 0.55, min_len)
            else:
                parent = parent_of.get(node)
                parent_dist = float(np.linalg.norm(heads[node] - heads[parent])) if parent is not None else 0.0
                length = max(parent_dist * 0.35, min_len)
            tail = head + src_y * length
            eb = arm.edit_bones.new((bone_names or {}).get(node, "n%03d" % node))
            eb.head = mathutils.Vector(head.tolist())
            eb.tail = mathutils.Vector(tail.tolist())
            eb.use_deform = True
            # Source +Z fixes roll once local +Y has been aligned with source +Y.
            source_z = bases[node][:, 2].copy()
            source_z -= src_y * float(np.dot(source_z, src_y))
            nz = float(np.linalg.norm(source_z))
            if nz > 1e-7:
                source_z /= nz
                try:
                    eb.align_roll(mathutils.Vector(source_z.tolist()))
                except Exception:
                    pass
            edit_bones[node] = eb

        for node, eb in edit_bones.items():
            parent = parent_of.get(node)
            if parent in edit_bones:
                eb.parent = edit_bones[parent]
                eb.use_connect = False

        bpy.ops.object.mode_set(mode="OBJECT")
        trs_by_node = {}
        if skeleton_resource:
            for rec in skeleton_resource.get("pose_records", []):
                if "node_id" in rec:
                    trs_by_node[int(rec["node_id"])] = rec
        for node in nodes:
            bone = arm.bones.get((bone_names or {}).get(node, "n%03d" % node))
            if bone is not None:
                bone["gr_node"] = int(node)
                bone["gr_rest_matrix"] = [float(x) for row in bone.matrix_local for x in row]
                if node_hashes and node in node_hashes:
                    bone["gr_name_hash"] = "%08x" % (int(node_hashes[node]) & 0xFFFFFFFF)
                bone["gr_source_bind_matrix"] = [float(x) for x in np.asarray(node_world[node]).ravel()]
                rec = trs_by_node.get(int(node))
                if rec:
                    bone["gr_skel_local_scale"] = list(rec["scale"])
                    bone["gr_skel_local_rotation_xyzw"] = list(rec["rotation_xyzw"])
                    bone["gr_skel_local_translation_xyzw"] = list(rec["translation_xyzw"])
                    bone["gr_skel_parent_id"] = int(rec.get("parent_id", parents.get(node, -1)))
        obj.select_set(False)
        context.view_layer.objects.active = None
        return obj

    def _create_vertex_colors(mesh, colors):
        """Attach RGBA8 source colors as a point-domain Blender color attribute."""
        rgba = np.asarray(colors, dtype=np.float32) / 255.0
        if rgba.shape != (len(mesh.vertices), 4):
            raise GfxError("vertex-color count does not match mesh vertices")
        if hasattr(mesh, "color_attributes"):
            attr = mesh.color_attributes.new(name="GR_VertexColor", type="BYTE_COLOR", domain="POINT")
            attr.data.foreach_set("color", rgba.ravel())
        else:
            layer = mesh.vertex_colors.new(name="GR_VertexColor")
            for loop in mesh.loops:
                layer.data[loop.index].color = rgba[loop.vertex_index].tolist()

    def _read_vertex_colors(mesh, nverts):
        """Read the imported RGBA color attribute for round-trip export."""
        if hasattr(mesh, "color_attributes"):
            attr = mesh.color_attributes.get("GR_VertexColor")
            if attr is not None and attr.domain == "POINT":
                out = np.empty(len(attr.data) * 4, dtype=np.float32)
                attr.data.foreach_get("color", out)
                out = out.reshape(-1, 4).astype(np.float64)
                return out if len(out) == nverts else None
            if attr is not None and attr.domain == "CORNER":
                raw = np.empty(len(attr.data) * 4, dtype=np.float32)
                attr.data.foreach_get("color", raw)
                raw = raw.reshape(-1, 4)
                loops = np.empty(len(mesh.loops), dtype=np.int32)
                mesh.loops.foreach_get("vertex_index", loops)
                out = np.zeros((nverts, 4), np.float64)
                seen = np.zeros(nverts, bool)
                for li, vi in enumerate(loops):
                    if not seen[vi]: out[vi] = raw[li]; seen[vi] = True
                    elif not np.allclose(out[vi], raw[li], atol=1.0/255.0):
                        raise GfxError("split corner colors cannot be written to per-vertex GFX color data")
                return out
        if hasattr(mesh, "vertex_colors") and mesh.vertex_colors:
            layer = mesh.vertex_colors.get("GR_VertexColor") or mesh.vertex_colors.active
            if layer is not None:
                loops = np.empty(len(mesh.loops), dtype=np.int32)
                mesh.loops.foreach_get("vertex_index", loops)
                out = np.zeros((nverts, 4), np.float64); seen = np.zeros(nverts, bool)
                for loop in mesh.loops:
                    vi = int(loop.vertex_index); col = np.asarray(layer.data[loop.index].color, np.float64)
                    if not seen[vi]: out[vi] = col; seen[vi] = True
                    elif not np.allclose(out[vi], col, atol=1.0/255.0):
                        raise GfxError("split corner colors cannot be written to per-vertex GFX color data")
                return out
        return None

    def _dir_rot(N, z_up):
        N = np.asarray(N, np.float64)
        return N @ AXIS.T if z_up else N

    def _texture_role(name):
        """Infer a map's semantic from the texture resource name, not compression type."""
        base = os.path.splitext(os.path.basename(str(name)))[0].lower()
        tokens = [t for t in re.split(r"[^a-z0-9]+", base) if t]
        joined = "_" + "_".join(tokens) + "_"
        if any(t in tokens for t in ("nml", "normal", "norm", "nrm", "nor")):
            return "NORMAL"
        if any(t in tokens for t in ("reflection", "reflect", "refl", "env", "envmap", "cube", "matcap")):
            return "REFLECTION"
        if any(t in tokens for t in ("spec", "specular", "spc", "sph", "specmap")) or any(x in joined for x in ("_spec_", "_spc_", "_smap_")):
            return "SPECULAR"
        if any(t in tokens for t in ("gloss", "glossiness", "smooth", "shininess")):
            return "GLOSS"
        if any(t in tokens for t in ("rough", "roughness")):
            return "ROUGHNESS"
        if any(t in tokens for t in ("metal", "metallic", "mtl")):
            return "METALLIC"
        if any(t in tokens for t in ("ao", "occlusion", "ambientocclusion")):
            return "AO"
        if any(t in tokens for t in ("emissive", "emission", "emit", "em")):
            return "EMISSION"
        if any(t in tokens for t in ("alpha", "opacity", "mask", "opac")):
            return "MASK"
        if any(t in tokens for t in ("diff", "diffuse", "albedo", "basecolor", "color", "colour")):
            return "BASE_COLOR"
        return "UNKNOWN"


    def _write_rgba_png(filename, rgba):
        """Write a small RGBA PNG using only Python stdlib.

        Loading the decoded texture from a real image file gives Blender a file-backed
        ImBuf. This avoids version-specific black/empty results that can occur when a
        generated image is packed or copied immediately after writing image.pixels.
        Decoder output is top-left-origin, which is the PNG convention; Blender handles
        converting the loaded image to its internal pixel order.
        """
        rgba = np.asarray(rgba, dtype=np.uint8)
        if rgba.ndim != 3 or rgba.shape[2] != 4:
            raise GfxError("decoded GXT did not produce an RGBA image")
        height, width = rgba.shape[:2]
        raw = b"".join(b"\x00" + rgba[y].tobytes() for y in range(height))
        def chunk(kind, payload):
            return (struct.pack(">I", len(payload)) + kind + payload +
                    struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF))
        png = (b"\x89PNG\r\n\x1a\n" +
               chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)) +
               chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
        with open(filename, "wb") as f:
            f.write(png)

    def _make_image(name, tex, source_name=None):
        rgba = decode_gxt(tex)
        # Avoid generated-image ImBuf edge cases: decode -> PNG -> Blender file-backed
        # image -> pack. This ensures the pixels shown by Image Texture nodes are exactly
        # the bytes emitted by the GXT decoder, not an empty/default generated buffer.
        temp_path = None
        img = None
        try:
            with tempfile.NamedTemporaryFile(prefix="gravity_rush_gxt_", suffix=".png", delete=False) as tf:
                temp_path = tf.name
            _write_rgba_png(temp_path, rgba)
            img = bpy.data.images.load(temp_path, check_existing=False)
            img.name = name
            img.alpha_mode = "CHANNEL_PACKED"
            # Infer semantics from the real source resource/file name, not the generated
            # node name (a name such as kit17_base must not imply albedo for every map).
            source_name = str(source_name if source_name is not None else name)
            role = _texture_role(source_name)
            img["gr_texture_role"] = role
            img["gr_texture_intrinsic_role"] = role
            img["gr_texture_source_name"] = source_name
            try:
                img.colorspace_settings.name = "Non-Color" if role not in ("BASE_COLOR", "UNKNOWN", "EMISSION", "REFLECTION") else "sRGB"
            except Exception:
                pass
            img.pack()
            # Mark imported maps for diagnostics and guard against a silent all-black
            # decode. This does not alter alpha or color values.
            pix = np.empty(len(img.pixels), dtype=np.float32)
            img.pixels.foreach_get(pix)
            rgb = pix.reshape(-1, 4)[:, :3]
            img["gr_pixel_rgb_min"] = float(rgb.min()) if rgb.size else 0.0
            img["gr_pixel_rgb_max"] = float(rgb.max()) if rgb.size else 0.0
            img["gr_pixel_rgb_nonzero_fraction"] = float(np.mean(np.any(rgb > 1e-5, axis=1))) if len(rgb) else 0.0
            if img["gr_pixel_rgb_max"] <= 1e-5:
                raise GfxError("decoded image loaded into Blender with all-black RGB pixels")
            return img
        except Exception:
            if img is not None:
                try:
                    bpy.data.images.remove(img)
                except Exception:
                    pass
            raise
        finally:
            if temp_path and os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except OSError:
                    pass


    def _make_material(name, images, role_hints=None, use_vertex_color=False, refs=None):
        """Build a material from exact source links and per-material slot semantics.
        refs: image -> (type-17 chunk index, texture name) for the texture panel and export."""
        images = list(images or [])
        refs = refs or {}
        role_hints = list(role_hints or [])
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        mat["gr_texture_count"] = len(images)
        nt = mat.node_tree
        bsdf = nt.nodes.get("Principled BSDF")
        if bsdf is None:
            return mat

        roles = {
            img: img.get("gr_texture_intrinsic_role", _texture_role(img.get("gr_texture_source_name", img.name)))
            for img in images
        }
        # Apply the GFX2 slot hint only when the actual texture basename did not
        # identify a semantic map. Explicit *_nml, *_spec, *_gloss, etc. names win.
        # The role is intentionally local to this material, never written back to a
        # shared Image datablock.
        for img, hint in zip(images, role_hints):
            # The slot decides for verified layouts; a texture name only fills unknown slots.
            if hint in ("BASE_COLOR", "NORMAL", "REFLECTION") and roles[img] in ("UNKNOWN", "BASE_COLOR", "SPECULAR"):
                roles[img] = hint
            elif roles[img] == "UNKNOWN" and hint != "UNKNOWN":
                roles[img] = hint
        # Last-resort inference for descriptors with an unknown layout.
        unknown = [img for img in images if roles[img] == "UNKNOWN"]
        if not any(roles[img] == "BASE_COLOR" for img in images) and unknown:
            roles[unknown[0]] = "BASE_COLOR"
            unknown = unknown[1:]
        if not any(roles[img] == "SPECULAR" for img in images) and unknown:
            roles[unknown[0]] = "SPECULAR"
            unknown = unknown[1:]
        mat["gr_texture_roles"] = ",".join(roles[img] for img in images)
        mat["gr_texture_source_names"] = "|".join(str(img.get("gr_texture_source_name", img.name)) for img in images)

        # Blender stores color space on the Image datablock, not on the image node.
        # Make a role-specific image copy when a shared/unknown resource is used both as
        # color and data. This prevents one material's Non-Color setup changing another's.
        role_image_cache = {}
        def image_for_role(img, non_color):
            desired = "Non-Color" if non_color else "sRGB"
            try:
                current = img.colorspace_settings.name
            except Exception:
                current = desired
            if current == desired:
                return img
            key = (img.name, desired)
            if key in role_image_cache:
                return role_image_cache[key]
            # Source images are now file-backed PNGs loaded by Blender and packed.
            # Copying such an image preserves the decoded ImBuf; only the color-space
            # interpretation differs for normal/specular data maps.
            suffix = "_NonColor" if non_color else "_sRGB"
            duplicate = img.copy()
            duplicate.name = img.name + suffix
            try:
                duplicate.colorspace_settings.name = desired
            except Exception:
                pass
            duplicate.alpha_mode = img.alpha_mode
            # Preserve useful diagnostics on the role-specific datablock.
            for prop in ("gr_texture_role", "gr_texture_intrinsic_role", "gr_texture_source_name"):
                try:
                    if prop in img:
                        duplicate[prop] = img[prop]
                except Exception:
                    pass
            duplicate.pack()
            role_image_cache[key] = duplicate
            return duplicate

        def image_node(img, label, y, non_color=False):
            node = nt.nodes.new("ShaderNodeTexImage")
            node.image = image_for_role(img, non_color)
            node.name = label
            if img in refs:
                node["gr_ref"], node["gr_ref_name"] = int(refs[img][0]), str(refs[img][1])
            node.label = "%s | %s" % (label, img.name)
            node.location = (-820, y)
            return node

        def to_gray(source_node, label, y):
            gray = nt.nodes.new("ShaderNodeRGBToBW")
            gray.label = label
            gray.location = (-560, y)
            nt.links.new(source_node.outputs["Color"], gray.inputs["Color"])
            return gray.outputs["Val"]

        y = 460
        base_img = next((img for img in images if roles[img] == "BASE_COLOR"), None)
        base_node = None
        base_color_out = None
        if base_img is not None:
            base_node = image_node(base_img, "Base Color", y)
            base_color_out = base_node.outputs["Color"]
            y -= 240
        if use_vertex_color:
            vc = nt.nodes.new("ShaderNodeVertexColor")
            vc.layer_name = "GR_VertexColor"
            vc.label = "Source vertex color"
            vc.location = (-820, y - 40)
            if base_color_out is not None:
                mul = nt.nodes.new("ShaderNodeMixRGB")
                mul.blend_type = "MULTIPLY"
                mul.inputs[0].default_value = 1.0
                mul.label = "Albedo x vertex color"
                mul.location = (-300, y)
                nt.links.new(base_color_out, mul.inputs[1])
                nt.links.new(vc.outputs["Color"], mul.inputs[2])
                base_color_out = mul.outputs["Color"]
                y -= 220
            else:
                base_color_out = vc.outputs["Color"]
        if base_color_out is not None:
            nt.links.new(base_color_out, bsdf.inputs["Base Color"])

        # Reflection maps (eye_reflection, *_reflection) are sphere maps: sampled with the
        # view-space normal (u, v = n.xy / 2 + 1/2) and added on top of the base colour.
        for img in [i for i in images if roles[i] == "REFLECTION"]:
            node = image_node(img, "Reflection Map", y)
            node.label = "Reflection (sphere map) | %s" % img.name
            geo = nt.nodes.new("ShaderNodeNewGeometry")
            to_view = nt.nodes.new("ShaderNodeVectorTransform")
            to_view.vector_type, to_view.convert_from, to_view.convert_to = "NORMAL", "WORLD", "CAMERA"
            sphere = nt.nodes.new("ShaderNodeMapping")
            sphere.label = "Sphere map UV"
            if "Scale" in sphere.inputs:
                sphere.inputs["Scale"].default_value = (0.5, 0.5, 1.0)
                sphere.inputs["Location"].default_value = (0.5, 0.5, 0.0)
            else:
                sphere.scale, sphere.translation = (0.5, 0.5, 1.0), (0.5, 0.5, 0.0)
            geo.location, to_view.location, sphere.location = (-1500, y), (-1300, y), (-1080, y)
            nt.links.new(geo.outputs["Normal"], to_view.inputs[0])
            nt.links.new(to_view.outputs[0], sphere.inputs[0])
            nt.links.new(sphere.outputs[0], node.inputs["Vector"])
            if base_color_out is not None:
                add = nt.nodes.new("ShaderNodeMixRGB")
                add.blend_type = "ADD"
                add.inputs[0].default_value = 1.0
                add.use_clamp = True
                add.label = "Base Color + reflection"
                add.location = (-300, y)
                nt.links.new(base_color_out, add.inputs[1])
                nt.links.new(node.outputs["Color"], add.inputs[2])
                base_color_out = add.outputs["Color"]
                nt.links.new(base_color_out, bsdf.inputs["Base Color"])
            else:
                emission = bsdf.inputs.get("Emission Color") or bsdf.inputs.get("Emission")
                if emission is not None:
                    nt.links.new(node.outputs["Color"], emission)
            y -= 240

        for img in [i for i in images if roles[i] == "NORMAL"]:
            tex_node = image_node(img, "Normal Map", y, True)
            normal_node = nt.nodes.new("ShaderNodeNormalMap")
            normal_node.location = (-300, y)
            normal_node.label = "Tangent-space normal"
            # The game's bitangent follows +V in file space, which runs down the image
            # (VERIFIED on kit01/kit13/cro01 TBN streams, cos 0.96): DirectX-style green.
            # The importer flips V for Blender, so green is inverted here (OpenGL style).
            try:
                if hasattr(bpy.types, "ShaderNodeSeparateColor"):
                    sep, comb = nt.nodes.new("ShaderNodeSeparateColor"), nt.nodes.new("ShaderNodeCombineColor")
                    outs, ins = ("Red", "Green", "Blue"), ("Red", "Green", "Blue")
                else:
                    sep, comb = nt.nodes.new("ShaderNodeSeparateRGB"), nt.nodes.new("ShaderNodeCombineRGB")
                    outs, ins = ("R", "G", "B"), ("R", "G", "B")
                inv = nt.nodes.new("ShaderNodeMath")
                inv.operation = "SUBTRACT"
                inv.inputs[0].default_value = 1.0
                inv.label = "Flip green (DirectX -> OpenGL)"
                sep.location, inv.location, comb.location = (-560, y), (-430, y - 60), (-430, y + 60)
                nt.links.new(tex_node.outputs["Color"], sep.inputs[0])
                nt.links.new(sep.outputs[outs[0]], comb.inputs[ins[0]])
                nt.links.new(sep.outputs[outs[1]], inv.inputs[1])
                nt.links.new(inv.outputs[0], comb.inputs[ins[1]])
                nt.links.new(sep.outputs[outs[2]], comb.inputs[ins[2]])
                nt.links.new(comb.outputs[0], normal_node.inputs["Color"])
            except Exception:
                nt.links.new(tex_node.outputs["Color"], normal_node.inputs["Color"])
            if "Normal" in bsdf.inputs:
                nt.links.new(normal_node.outputs["Normal"], bsdf.inputs["Normal"])
            y -= 240

        # EBOOT shader variants expose a dedicated u_txSpecular sampler. Preserve
        # both its intensity and, in Blender versions with Specular Tint, any RGB tint.
        # Older Principled BSDF versions only have a scalar Specular input.
        spec_socket = bsdf.inputs.get("Specular IOR Level") or bsdf.inputs.get("Specular")
        tint_socket = bsdf.inputs.get("Specular Tint")
        for spec_i, img in enumerate(i for i in images if roles[i] == "SPECULAR"):
            tex_node = image_node(img, "Specular Map" if spec_i == 0 else "Additional Specular Map", y, True)
            value = to_gray(tex_node, "Specular intensity", y)
            if spec_i == 0:
                # Connect intensity on all supported Blender Principled versions. The old
                # implementation only connected tint when that socket existed, leaving
                # Specular IOR Level disconnected. Tint is an independent RGB channel.
                if spec_socket is not None:
                    nt.links.new(value, spec_socket)
                if tint_socket is not None and getattr(tint_socket, "type", "") in {"RGBA", "VECTOR"}:
                    nt.links.new(tex_node.outputs["Color"], tint_socket)
            y -= 240

        rough_socket = bsdf.inputs.get("Roughness")
        for img in [i for i in images if roles[i] in ("ROUGHNESS", "GLOSS")]:
            tex_node = image_node(img, "Gloss Map" if roles[img] == "GLOSS" else "Roughness Map", y, True)
            value = to_gray(tex_node, "Gloss / roughness", y)
            if roles[img] == "GLOSS":
                invert = nt.nodes.new("ShaderNodeMath")
                invert.operation = "SUBTRACT"
                invert.inputs[0].default_value = 1.0
                invert.label = "Gloss to roughness"
                invert.location = (-320, y)
                nt.links.new(value, invert.inputs[1])
                value = invert.outputs[0]
            if rough_socket is not None:
                nt.links.new(value, rough_socket)
            y -= 240

        metal_socket = bsdf.inputs.get("Metallic")
        for img in [i for i in images if roles[i] == "METALLIC"]:
            tex_node = image_node(img, "Metallic Map", y, True)
            value = to_gray(tex_node, "Metallic value", y)
            if metal_socket is not None:
                nt.links.new(value, metal_socket)
            y -= 240

        emission_socket = bsdf.inputs.get("Emission Color") or bsdf.inputs.get("Emission")
        for img in [i for i in images if roles[i] == "EMISSION"]:
            tex_node = image_node(img, "Emission Map", y)
            if emission_socket is not None:
                nt.links.new(tex_node.outputs["Color"], emission_socket)
            y -= 240

        # Combine AO with base color when both exist. Keep AO and mask images available
        # as explicitly-labelled nodes even if this shader version has no matching socket.
        ao_imgs = [i for i in images if roles[i] == "AO"]
        if ao_imgs:
            ao_node = image_node(ao_imgs[0], "Ambient Occlusion", y, True)
            ao_value = to_gray(ao_node, "AO factor", y)
            if base_color_out is not None:
                multiply = nt.nodes.new("ShaderNodeMixRGB")
                multiply.blend_type = "MULTIPLY"
                multiply.inputs[0].default_value = 1.0
                multiply.label = "Base Color x AO"
                multiply.location = (-300, y)
                nt.links.new(base_color_out, multiply.inputs[1])
                nt.links.new(ao_node.outputs["Color"], multiply.inputs[2])
                for link in list(bsdf.inputs["Base Color"].links):
                    nt.links.remove(link)
                base_color_out = multiply.outputs["Color"]
                nt.links.new(base_color_out, bsdf.inputs["Base Color"])
            y -= 240

        # Do not hide extra source maps merely because their naming isn't understood yet.
        for img in [i for i in images if roles[i] in ("MASK", "UNKNOWN")]:
            label = "Opacity / Mask" if roles[img] == "MASK" else "Unclassified Source Map"
            image_node(img, label, y, True)
            y -= 240
        return mat

    class IMPORT_OT_gr_gfx(bpy.types.Operator, ImportHelper):
        """Import a Gravity Rush (Vita) .gfx model"""
        bl_idname = "import_scene.gravity_rush_gfx"
        bl_label = "Import Gravity Rush GFX (.gfx)"
        bl_options = {"UNDO", "PRESET"}
        filename_ext = ".gfx"
        filter_glob: StringProperty(default="*.gfx", options={"HIDDEN"})
        scale: FloatProperty(name="Scale", default=1.0, min=0.0001)
        z_up: BoolProperty(name="Convert Y-up to Z-up", default=True)
        import_skeleton: BoolProperty(name="Import skeleton + weights", default=True)
        import_textures: BoolProperty(name="Import textures", default=True)
        smooth: BoolProperty(name="Smooth shading", default=True,
                             description="Shade smooth with the game's vertex normals")
        load_physics: BoolProperty(name="Load physics", default=True,
                                   description="Load the model's YureMono physics script onto the armature")

        def invoke(self, context, event):
            s = context.scene.gr_settings
            for k in ("scale", "z_up", "import_skeleton", "import_textures", "smooth", "load_physics"):
                if not self.properties.is_property_set(k):
                    setattr(self, k, getattr(s, k))
            if s.game_root and not self.filepath:
                self.filepath = os.path.join(bpy.path.abspath(s.game_root), "gfx") + os.sep
            context.window_manager.fileselect_add(self)
            return {"RUNNING_MODAL"}

        def execute(self, context):
            path = self.filepath
            try:
                with open(path, "rb") as f:
                    gfx = GfxFile(f.read(), path)
                meshes = gfx.find_meshes()
            except (GfxError, OSError) as e:
                self.report({"ERROR"}, str(e))
                return {"CANCELLED"}
            stem = os.path.splitext(os.path.basename(path))[0]
            folder = os.path.dirname(path)

            images_by_ref = {}
            own_image = None
            if self.import_textures:
                own = gfx.find_gxt()
                if own:
                    try:
                        own_image = _make_image(stem + "_embedded", parse_gxt(own), source_name=stem + "_embedded")
                    except Exception as e:
                        self.report({"WARNING"}, "embedded texture could not be loaded: %s" % e)
                resolved = sibling_textures(gfx, folder)
                unresolved_links = []
                for ref_index, (source_name, tex) in resolved.items():
                    if tex is None:
                        unresolved_links.append((ref_index, source_name))
                    if tex is None:
                        self.report({"WARNING"}, "texture link %d not resolved: %s" % (ref_index, source_name))
                        continue
                    try:
                        images_by_ref[ref_index] = _make_image(
                            "%s_%s_ref%03d" % (stem, source_name, ref_index), tex,
                            source_name=source_name)
                    except Exception as e:  # a bad texture should not prevent geometry import
                        self.report({"WARNING"}, "could not decode texture link %d (%s): %s" %
                                    (ref_index, source_name, e))
                if unresolved_links:
                    self.report({"WARNING"}, "%d/%d external texture links were not found under the game tex folder; missing links are not replaced with unrelated images." %
                                (len(unresolved_links), len(resolved)))
            all_images = list(images_by_ref.values()) + ([own_image] if own_image is not None else [])
            if not meshes:
                if all_images:
                    self.report({"INFO"}, "texture-only file: imported %d image(s)" % len(all_images))
                    return {"FINISHED"}
                self.report({"ERROR"}, "no meshes found in this file")
                return {"CANCELLED"}

            # Keep each import tidy: every mesh object and its armature share one
            # dedicated collection named after the source file. Link it to the scene
            # root so it is visible even when the active collection is nested elsewhere.
            import_collection = bpy.data.collections.new(stem + "_Import")
            context.scene.collection.children.link(import_collection)
            names_by_node = node_names(gfx)
            # One collection per LOD level; only the most detailed one is shown.
            lod_collections = {}

            def collection_for(m):
                if not m.lod:
                    return import_collection
                if m.lod not in lod_collections:
                    col = bpy.data.collections.new("%s_LOD%d" % (stem, m.lod - 1))
                    import_collection.children.link(col)
                    lod_collections[m.lod] = col
                    if m.lod > min(x.lod for x in meshes if x.lod):
                        col.hide_viewport = True
                return lod_collections[m.lod]

            # Build a distinct Blender material for every GFX2 type-8 material descriptor.
            # The descriptor's embedded indices point to its own type-17 texture links.
            material_by_chunk = {}
            material_slots = gfx.material_texture_slots()
            material_chunks = [c for c in gfx.chunks if c.type == 8]
            color_materials = {mat for m in meshes if (m.stride in (16, 28, 44) or m.layout24 == "color") for mat in m.submesh_materials if mat is not None}
            noncolor_materials = {mat for m in meshes if m.stride not in (28, 44) for mat in m.submesh_materials if mat is not None}
            for ordinal, c in enumerate(material_chunks):
                linked = [(r, role) for r, role in material_slots.get(c.index, [])
                          if r in images_by_ref]
                linked_images = [images_by_ref[r] for r, _role in linked]
                role_hints = [role for _r, role in linked]
                # Some GFX resources carry their own GXT texture instead of an external
                # type-17 link. The older code decoded own_image but never assigned it to
                # any material, guaranteeing black/untextured surfaces in that case. Use
                # the embedded image only for materials with no resolved external image;
                # never override a valid exact external material link.
                has_base_color = any(
                    (img.get("gr_texture_intrinsic_role", _texture_role(img.get("gr_texture_source_name", img.name))) == "BASE_COLOR")
                    or (hint == "BASE_COLOR")
                    for img, hint in zip(linked_images, role_hints)
                )
                if own_image is not None and not has_base_color:
                    # Fill an absent albedo sampler from the model's own embedded GXT.
                    # Keep every valid linked source map in its original slot; never swap
                    # a normal/specular map into the base-color slot.
                    linked_images = [own_image] + linked_images
                    role_hints = ["BASE_COLOR"] + role_hints
                # Use exact links and enable source vertex-color modulation only when all
                # consumers of this material have the 28-byte color-bearing stream.
                use_vertex_color = c.index in color_materials and c.index not in noncolor_materials
                material_by_chunk[c.index] = _make_material(
                    "%s_mat_%02d" % (stem, ordinal), linked_images, role_hints,
                    use_vertex_color=use_vertex_color,
                    refs={images_by_ref[r]: (r, images_by_ref[r].get("gr_texture_source_name", "")) for r, _role in linked})
            fallback_uses_vertex_color = bool(meshes) and all((m.stride in (16, 28, 44) or m.layout24 == "color") for m in meshes)
            fallback_images = [own_image] if own_image is not None else []
            fallback_roles = ["BASE_COLOR"] if own_image is not None else []
            fallback_mat = _make_material(stem + "_unmapped_material", fallback_images,
                                          fallback_roles,
                                          use_vertex_color=fallback_uses_vertex_color)

            arm_obj, parents = None, {}
            # Recover palette node matrices even if armature creation is unchecked; these
            # IDs let us find an external skeleton and can also support rigid-mesh transforms.
            node_world = bone_world_matrices(gfx, meshes)
            mesh_nodes = {int(m.node_id) for m in meshes if m.node_id is not None}
            search_nodes = set(node_world) if node_world else mesh_nodes

            # Skeletons live under the game's standard eaf tree. Discovery is automatic,
            # even when armature creation is disabled, because rigid meshes can depend on
            # parent relationships from their .skel hierarchy.
            ext_parents, source_info = sibling_skeleton(
                folder, search_nodes, path, preferred_stem=stem)
            selected_resource = None
            selected_path = (source_info[0] or "") if source_info else ""
            if not selected_path and self.import_skeleton:
                found_count = int(source_info[2]) if source_info and len(source_info) > 2 else 0
                eligible_count = int(source_info[3]) if source_info and len(source_info) > 3 else 0
                sample_paths = source_info[4] if source_info and len(source_info) > 4 else ()
                if found_count:
                    sample = "; ".join(os.path.basename(x) for x in sample_paths[:5])
                    self.report({"WARNING"}, "searched nearby EAF folders: found %d .skel file(s), but none safely matched this model (eligible=%d; examples: %s)" %
                                (found_count, eligible_count, sample or "none"))
                else:
                    roots = _skeleton_search_roots(folder)
                    self.report({"WARNING"}, "no .skel found in nearby EAF folders. Searched roots: %s" %
                                (", ".join(roots[:4]) if roots else "none discovered"))
            if selected_path.lower().endswith(".skel"):
                try:
                    with open(selected_path, "rb") as f:
                        selected_resource = parse_skel_resource(f.read(), gfx)
                except (OSError, GfxError) as e:
                    self.report({"WARNING"}, "could not decode selected EAF skeleton: %s" % e)
            elif selected_path.lower().endswith(".gfx") and os.path.normcase(os.path.abspath(selected_path)) != os.path.normcase(os.path.abspath(path)):
                try:
                    with open(selected_path, "rb") as f:
                        candidate_gfx = GfxFile(f.read(), selected_path)
                    raw_embedded = candidate_gfx.find_embedded_skel()
                    if raw_embedded:
                        selected_resource = parse_skel_resource(raw_embedded, gfx)
                except (OSError, GfxError) as e:
                    self.report({"WARNING"}, "could not decode fallback embedded hierarchy: %s" % e)

            own_resource = None
            try:
                own_embedded = gfx.find_embedded_skel()
                if own_embedded:
                    own_resource = parse_skel_resource(own_embedded, gfx)
            except GfxError as e:
                self.report({"WARNING"}, "embedded skeleton hierarchy: %s" % e)

            # Select the actual model hierarchy first. If an external EAF skeleton is
            # available, use it when it matches the model name or agrees with the embedded
            # hierarchy. A generic skeleton that conflicts with this model's known edges
            # must not be forced onto the rig: that was a major source of scrambled parents.
            skeleton_source_used = None
            if selected_resource and selected_path.lower().endswith(".skel"):
                name_match = bool(_skeleton_name_variants(stem) & _skeleton_name_variants(selected_path))
                agreement = skeleton_hierarchy_agreement(selected_resource, own_resource) if own_resource else 1.0
                if own_resource and not name_match and agreement < 0.80:
                    parents = own_resource["parents"]
                    skeleton_resource = own_resource
                    skeleton_source_used = path + " [embedded hierarchy]"
                    self.report({"WARNING"}, "found %s, but its hierarchy conflicts with this model (%d%% parent agreement); using the model's embedded hierarchy instead" %
                                (os.path.basename(selected_path), int(agreement * 100.0)))
                else:
                    parents = merge_skeleton_hierarchies(selected_resource, own_resource)
                    skeleton_resource = selected_resource
                    skeleton_source_used = selected_path
                    self.report({"INFO"}, "using EAF skeleton %s (%.0f%% palette-node coverage)%s" %
                                (os.path.basename(selected_path), source_info[1] * 100.0,
                                 "; model hierarchy merged for extra nodes" if own_resource else ""))
            elif own_resource:
                parents = merge_skeleton_hierarchies(own_resource, selected_resource)
                skeleton_resource = own_resource
                skeleton_source_used = path + " [embedded hierarchy]"
                if selected_resource and source_info:
                    self.report({"INFO"}, "using this model's embedded hierarchy; nearby %s only fills missing nodes" % os.path.basename(selected_path))
            elif selected_resource:
                parents = selected_resource["parents"]
                skeleton_resource = selected_resource
                skeleton_source_used = selected_path
                self.report({"INFO"}, "using compatible hierarchy from %s (%.0f%% palette-node coverage)" %
                            (os.path.basename(selected_path), source_info[1] * 100.0))
            else:
                parents, skeleton_resource = {}, None

            trs_stats = {"trs_count": 0, "added_bones": 0, "anchor_count": 0, "median_error": None, "aligned": False}
            if self.import_skeleton and skeleton_resource:
                node_world, trs_stats = complete_node_world_from_skeleton(node_world, skeleton_resource)
                if not skeleton_resource.get("pose_node_mapping_verified"):
                    self.report({"WARNING"}, "%s shares too few node names with this model (%d of %d); its transforms were not applied"
                                % (os.path.basename(skeleton_source_used or selected_path or "skeleton"),
                                   int(skeleton_resource.get("model_nodes_matched", 0)),
                                   int(skeleton_resource.get("node_count", 0))))
                elif trs_stats["added_bones"]:
                    self.report({"INFO"}, "used %s local TRS records from %s; added %d hierarchy bones missing from the GFX skin palette" %
                                (trs_stats["trs_count"], os.path.basename(skeleton_source_used or selected_path), trs_stats["added_bones"]))
            if self.import_skeleton and node_world:
                if not parents:
                    self.report({"WARNING"}, "no compatible external, embedded, or nearby skeleton hierarchy found; source bind matrices will be used without parent links")
                arm_obj = _build_armature(context, stem, node_world, parents, self.scale, self.z_up,
                                          import_collection, skeleton_resource=skeleton_resource,
                                          skeleton_source=skeleton_source_used,
                                          bone_names=names_by_node,
                                          node_hashes={**gfx_node_hashes(gfx), **(skeleton_resource or {}).get("name_hashes", {})})
                if arm_obj:
                    arm_obj["gr_model_source"] = path
                    arm_obj["gr_scale"] = float(self.scale)
                    arm_obj["gr_zup"] = bool(self.z_up)
                    arm_obj["gr_skeleton_trs_used_count"] = int(trs_stats.get("trs_count", 0))
                    arm_obj["gr_skeleton_trs_added_bones"] = int(trs_stats.get("added_bones", 0))
                    arm_obj["gr_skeleton_alignment_anchor_count"] = int(trs_stats.get("anchor_count", 0))
                    if trs_stats.get("median_error") is not None:
                        arm_obj["gr_skeleton_alignment_median_error"] = float(trs_stats["median_error"])
                    arm_obj["gr_skeleton_source_path"] = str(skeleton_source_used or "")

            for mi, m in enumerate(meshes):
                v = gfx.read_vertices(m)
                subs = [_proper_triangles(t) for t in gfx.read_submeshes(m)]
                tris = np.concatenate(subs) if subs else np.zeros((0, 3), np.int64)
                if not len(tris):
                    continue                    # emptied mesh (e.g. hidden by a custom-model export)
                source_pos = v["pos"].astype(np.float64)
                source_nrm = v["nrm"].astype(np.float64)
                node_matrix = np.eye(4, dtype=np.float64)
                # Skinned vertex streams are already in the IBM/bind coordinate frame;
                # applying the type-4 node transform to them would double-transform the
                # character. Rigid pieces instead use their scene-node TRS (kit17 mesh 4).
                if m.skin is None and m.node_id is not None:
                    candidate = gfx.mesh_node_matrix(m.node_id, parents)
                    if not np.allclose(candidate, np.eye(4), atol=1e-7):
                        node_matrix = candidate
                        A = node_matrix[:3, :3]
                        source_pos = source_pos @ A + node_matrix[3, :3]
                        if m.stride in (12, 16, 8):
                            source_nrm = _vertex_normals(source_pos, tris)
                        else:
                            try:
                                source_nrm = source_nrm @ np.linalg.inv(A).T
                                source_nrm /= np.maximum(np.linalg.norm(source_nrm, axis=1, keepdims=True), 1e-12)
                            except np.linalg.LinAlgError:
                                self.report({"WARNING"}, "mesh %d node normal transform was singular; using source normals" % mi)
                                source_nrm = v["nrm"].astype(np.float64)
                P = _to_blender(source_pos, self.scale, self.z_up)
                N = _dir_rot(source_nrm, self.z_up)
                UV = v["uv"].astype(np.float64) / UV_SCALE
                sub_id = np.concatenate([np.full(len(t), i) for i, t in enumerate(subs)]) if subs else np.zeros(0, int)
                mesh = bpy.data.meshes.new("%s_mesh%d" % (stem, mi))
                mesh.from_pydata(P.tolist(), [], tris.tolist())
                mesh.update()
                if v.get("color") is not None:
                    try:
                        _create_vertex_colors(mesh, v["color"])
                    except Exception as e:
                        self.report({"WARNING"}, "mesh %d vertex colors could not be attached: %s" % (mi, e))
                uvl = mesh.uv_layers.new(name="UVMap")
                loop_uv = UV[tris.ravel()]
                loop_uv[:, 1] = 1.0 - loop_uv[:, 1]  # file V runs top-down, Blender bottom-up
                uvl.data.foreach_set("uv", loop_uv.astype(np.float32).ravel())
                if self.smooth:
                    # Shade smooth with the file's own normals: the game splits vertices at UV
                    # seams, so flat or auto-smooth shading shows every seam and facet.
                    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
                if hasattr(mesh, "use_auto_smooth"):
                    mesh.use_auto_smooth = True
                    if self.smooth:
                        mesh.auto_smooth_angle = np.pi
                try:
                    nn = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
                    mesh.normals_split_custom_set_from_vertices(nn.tolist())
                except Exception as e:
                    self.report({"WARNING"}, "custom normals skipped: %s" % e)
                for si, _ in enumerate(subs):
                    material_chunk = (m.submesh_materials[si]
                                      if si < len(m.submesh_materials) else None)
                    mesh.materials.append(material_by_chunk.get(material_chunk, fallback_mat))
                if len(sub_id) == len(mesh.polygons):
                    mesh.polygons.foreach_set("material_index", sub_id.astype(np.int32))
                obj_name = ("%s_LOD%d_mesh%d" % (stem, m.lod - 1, mi)) if m.lod else ("%s_mesh%d" % (stem, mi))
                obj = bpy.data.objects.new(obj_name, mesh)
                collection_for(m).objects.link(obj)
                obj["gr_lod"] = int(m.lod - 1) if m.lod else -1
                obj["gr_source"] = path
                obj["gr_mesh_index"] = mi
                obj["gr_nverts"] = int(m.nverts)
                obj["gr_scale"] = float(self.scale)
                obj["gr_zup"] = bool(self.z_up)
                obj["gr_node_id"] = int(m.node_id) if m.node_id is not None else -1
                if not np.allclose(node_matrix, np.eye(4), atol=1e-7):
                    obj["gr_node_transform"] = [float(x) for x in node_matrix.ravel()]
                if m.palette:
                    obj["gr_palette"] = [int(x) for x in m.palette]
                skin = gfx.read_skin(m)
                if self.import_skeleton and skin is not None and m.palette:
                    w = skin["w"].astype(np.float64)
                    bi = skin["i"].astype(np.int64)
                    # Runtime skin indices are palette-local, not global node IDs.
                    # Reject malformed influences and normalize only the Blender-side copy;
                    # the original binary stream remains untouched for lossless export.
                    valid = np.isfinite(w) & (w > 0.0) & (bi >= 0) & (bi < len(m.palette))
                    bad_influences = int(np.count_nonzero((w > 0.0) & ~valid))
                    w = np.where(valid, w, 0.0)
                    sums = w.sum(axis=1, keepdims=True)
                    w = np.divide(w, sums, out=np.zeros_like(w), where=sums > 1e-12)
                    groups = {}
                    for k in np.unique(bi[valid]):
                        node = int(m.palette[int(k)])
                        groups[int(k)] = obj.vertex_groups.new(name=names_by_node.get(node, "n%03d" % node))
                    for vi in range(m.nverts):
                        for j in range(4):
                            k = int(bi[vi, j])
                            if w[vi, j] > 0.0 and k in groups:
                                groups[k].add([vi], float(w[vi, j]), "REPLACE")
                    obj["gr_skin_palette_count"] = len(m.palette)
                    obj["gr_skin_invalid_influences_dropped"] = bad_influences
                    if bad_influences:
                        self.report({"WARNING"}, "%s: dropped %d invalid bone influences (bone index outside this mesh palette or invalid weight)" % (obj.name, bad_influences))
                    if arm_obj is not None:
                        obj.parent = arm_obj
                        mod = obj.modifiers.new("Armature", "ARMATURE")
                        mod.object = arm_obj
            linked_texture_refs = {r for links in material_slots.values() for r, _role in links}
            resolved_texture_refs = linked_texture_refs.intersection(images_by_ref)
            if not self.import_textures:
                pass
            elif linked_texture_refs and not resolved_texture_refs and own_image is None:
                self.report({"ERROR"}, "no material textures resolved. The tex folder must contain the GFX files whose file/resource hashes are referenced by this model; imported materials will otherwise be untextured")
            elif linked_texture_refs and not resolved_texture_refs and own_image is not None:
                self.report({"WARNING"}, "external material links were not resolved; materials without a resolved link use this file's embedded GXT as a fallback")
            elif linked_texture_refs and len(resolved_texture_refs) < len(linked_texture_refs):
                self.report({"WARNING"}, "only %d of %d referenced material textures resolved under tex; affected materials will remain untextured" %
                            (len(resolved_texture_refs), len(linked_texture_refs)))
            if arm_obj is not None and self.load_physics:
                try:
                    script = load_physics(context, arm_obj)
                    self.report({"INFO"}, "physics: %s (%d chains)" % (os.path.basename(script), len(arm_obj.gr_physics.chains)))
                except (GfxError, LuaError, OSError) as e:
                    self.report({"INFO"}, "no physics loaded: %s" % e)
            self.report({"INFO"}, "imported %d mesh(es), %d texture(s), %d material(s)" %
                        (len(meshes), len(all_images), len(material_by_chunk)))
            return {"FINISHED"}

    def _corner_normals(mesh):
        if hasattr(mesh, "corner_normals"):
            return np.array([c.vector for c in mesh.corner_normals], np.float64)
        mesh.calc_normals_split()
        return np.array([l.normal for l in mesh.loops], np.float64)

    class EXPORT_OT_gr_gfx(bpy.types.Operator, ExportHelper):
        """Patch vertex data and skin weights into a copy of the original .gfx.

        Supports vertex position/normal/UV/color edits and skin weights where those fields exist.
        Does not export changed topology, material graphs/textures, skeleton hierarchy/rest
        transforms, object transforms, or Pose Mode deformations. Topology and vertex order
        must remain identical to the imported source."""
        bl_idname = "export_scene.gravity_rush_gfx"
        bl_label = "Export Gravity Rush GFX (vertex data / weights only)"
        filename_ext = ".gfx"
        filter_glob: StringProperty(default="*.gfx", options={"HIDDEN"})
        export_weights: BoolProperty(name="Export skin weights", default=True)
        recompute_tangents: BoolProperty(
            name="Recompute tangents", default=False,
            description="Approximate (about 77%% of vertices match the originals closely); leave off unless you changed UVs or shape a lot")
        update_lods: BoolProperty(
            name="Update lower LODs from LOD0", default=True,
            description="Carry the shape (and weights) of the edited most-detailed LOD onto every lower LOD that "
                        "wasn't exported itself. Lower LODs keep their own polygon count")

        def invoke(self, context, event):
            ob = context.active_object
            if ob and "gr_source" in ob and not self.filepath:
                self.filepath = os.path.splitext(os.path.basename(ob["gr_source"]))[0] + ".gfx"
            return super().invoke(context, event)

        def execute(self, context):
            objs = [o for o in context.selected_objects if o.type == "MESH" and "gr_source" in o]
            if not objs:
                self.report({"ERROR"}, "select mesh object(s) imported with this add-on")
                return {"CANCELLED"}
            sources = {o["gr_source"] for o in objs}
            if len(sources) != 1:
                self.report({"ERROR"}, "selected objects come from different .gfx files")
                return {"CANCELLED"}
            src = sources.pop()
            try:
                with open(src, "rb") as f:
                    gfx = GfxFile(f.read(), src)
                meshes = gfx.find_meshes()
            except (GfxError, OSError) as e:
                self.report({"ERROR"}, "cannot reopen source file: %s" % e)
                return {"CANCELLED"}
            names_by_node = node_names(gfx)
            node_by_name = {v: k for k, v in names_by_node.items()}
            hash_to_node = {h: n for n, h in gfx_node_hashes(gfx).items()}

            arms = {o.find_armature() for o in objs} - {None}
            bone_node = {b.name: int(b["gr_node"]) for a in arms for b in a.data.bones if "gr_node" in b}

            def node_of_group(nm):
                if nm in bone_node:
                    return bone_node[nm]
                if nm in node_by_name:
                    return node_by_name[nm]
                if nm.startswith("n") and nm[1:].isdigit():
                    return int(nm[1:])
                return hash_to_node.get(fnv1a(nm))

            edited = {}  # mesh index -> (source positions, new positions, new normals, {vertex: [(w, node)]})
            for ob in objs:
                m = meshes[int(ob["gr_mesh_index"])]
                me = ob.data
                if len(me.vertices) != m.nverts or int(ob["gr_nverts"]) != m.nverts:
                    self.report({"ERROR"}, "%s: vertex count changed (%d, file has %d). Only in-place vertex edits are supported."
                                % (ob.name, len(me.vertices), m.nverts))
                    return {"CANCELLED"}

                # This format patcher only writes the per-vertex streams and weights. The
                # type-2 node transforms and index buffers are separate GFX resources; do not
                # silently discard Object Mode transforms or topology edits.
                basis = np.asarray([list(row) for row in ob.matrix_basis], dtype=np.float64)
                if basis.shape != (4, 4) or not np.allclose(basis, np.eye(4), atol=1e-6):
                    self.report({"ERROR"}, "%s: Object Mode transform is not exported. Apply the transform in Edit Mode or reset object location/rotation/scale before exporting."
                                % ob.name)
                    return {"CANCELLED"}

                expected_tris = np.concatenate([_proper_triangles(t) for t in gfx.read_submeshes(m)]) if m.ibs else np.zeros((0, 3), np.int64)
                actual_faces = [tuple(int(vx) for vx in poly.vertices) for poly in me.polygons]
                if any(len(face) != 3 for face in actual_faces):
                    self.report({"ERROR"}, "%s: topology contains non-triangle faces; this exporter cannot write topology changes."
                                % ob.name)
                    return {"CANCELLED"}
                actual_tris = np.asarray(actual_faces, dtype=np.int64).reshape((-1, 3))
                if actual_tris.shape != expected_tris.shape or not np.array_equal(actual_tris, expected_tris):
                    self.report({"ERROR"}, "%s: triangle topology or vertex order changed. This exporter writes vertex data only; restore the original faces before exporting."
                                % ob.name)
                    return {"CANCELLED"}

                expected_submesh_ids = np.concatenate([
                    np.full(len(_proper_triangles(t)), si, dtype=np.int32) for si, t in enumerate(gfx.read_submeshes(m))
                ]) if m.ibs else np.zeros(0, dtype=np.int32)
                current_material_ids = np.fromiter((int(poly.material_index) for poly in me.polygons),
                                                   dtype=np.int32, count=len(me.polygons))
                if (len(me.materials) != len(m.ibs) or current_material_ids.shape != expected_submesh_ids.shape
                        or not np.array_equal(current_material_ids, expected_submesh_ids)):
                    self.report({"ERROR"}, "%s: material slots or polygon material assignments changed. This exporter cannot write GFX2 material edits."
                                % ob.name)
                    return {"CANCELLED"}

                scale, z_up = float(ob.get("gr_scale", 1.0)), bool(ob.get("gr_zup", True))
                co = np.empty(m.nverts * 3, np.float32)
                me.vertices.foreach_get("co", co)
                pos = _from_blender(co.reshape(-1, 3).astype(np.float64), scale, z_up)
                node_transform = ob.get("gr_node_transform")
                node_matrix = None
                if node_transform is not None and len(node_transform) == 16:
                    node_matrix = np.asarray(node_transform, np.float64).reshape(4, 4)
                    try:
                        pos = (pos - node_matrix[3, :3]) @ np.linalg.inv(node_matrix[:3, :3])
                    except np.linalg.LinAlgError:
                        self.report({"ERROR"}, "%s: stored node transform is singular" % ob.name)
                        return {"CANCELLED"}
                nl = len(me.loops)
                lv = np.empty(nl, np.int32)
                me.loops.foreach_get("vertex_index", lv)
                _, first = np.unique(lv, return_index=True)
                nrm = np.zeros((m.nverts, 3))
                cn = _corner_normals(me)
                nrm[lv[first]] = cn[first]
                nrm = _from_blender(nrm, 1.0, z_up)
                if node_matrix is not None:
                    nrm = nrm @ node_matrix[:3, :3].T
                nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
                uv = None
                if me.uv_layers:
                    luv = np.empty(nl * 2, np.float32)
                    me.uv_layers[0].data.foreach_get("uv", luv)
                    luv = luv.reshape(-1, 2).astype(np.float64)
                    # GFX2 stores UVs per vertex, not per polygon corner. Refuse seams
                    # which cannot be represented by the source stream instead of silently
                    # exporting whichever loop happened to appear first. Vectorized to stay
                    # linear-time on full character meshes.
                    if len(lv):
                        first_loop_for_vertex = np.zeros(m.nverts, dtype=np.int64)
                        first_loop_for_vertex[lv[first]] = first
                        delta_uv = np.abs(luv - luv[first_loop_for_vertex[lv]])
                        bad_loops = np.flatnonzero(np.any(delta_uv > 1e-5, axis=1))
                        if len(bad_loops):
                            vi = int(lv[int(bad_loops[0])])
                            self.report({"ERROR"}, "%s: vertex %d has split UVs across loops; GFX2 stores one UV per vertex. Split the vertex before export."
                                        % (ob.name, vi))
                            return {"CANCELLED"}
                    uv = gfx.read_vertices(m)["uv"].astype(np.float64) / UV_SCALE
                    if len(lv):
                        uv[lv[first]] = luv[first]
                    uv[:, 1] = 1.0 - uv[:, 1]
                tan = bit = None
                if self.recompute_tangents and uv is not None and m.stride == 36:
                    tris = np.concatenate(gfx.read_submeshes(m))
                    tan, bit = compute_tangents(pos, nrm, uv, tris)
                color = _read_vertex_colors(me, m.nverts) if (m.stride in (16, 28, 44) or (m.stride == 24 and m.layout24 == "color")) else None
                source_pos = gfx.read_vertices(m)["pos"].copy()
                gfx.write_vertices(m, pos=pos, nrm=nrm, uv=uv, tan=tan, bit=bit, color=color)
                edited[int(ob["gr_mesh_index"])] = [source_pos, pos.copy(), nrm.copy(), None]

                if self.export_weights and m.skin is not None and m.palette and len(ob.vertex_groups):
                    node_to_k = {n: k for k, n in enumerate(m.palette)}
                    gname = {g.index: g.name for g in ob.vertex_groups}
                    orig = gfx.read_skin(m)
                    W = orig["w"].astype(np.float64).copy()
                    B = orig["i"].astype(np.int64).copy()
                    skipped = 0
                    by_node = {}
                    for v in me.vertices:
                        infl, nodes_w = [], []
                        for g in v.groups:
                            node = node_of_group(gname.get(g.group, ""))
                            if node in node_to_k and g.weight > 0:
                                infl.append((g.weight, node_to_k[node]))
                                nodes_w.append((g.weight, node))
                            elif g.weight > 0:
                                skipped += 1
                        infl.sort(reverse=True)
                        infl = infl[:4]
                        tot = sum(w for w, _ in infl)
                        if tot <= 0:
                            continue  # no usable weights: keep the original row
                        new = {k: w / tot for w, k in infl}
                        ow = W[v.index]
                        otot = ow.sum()
                        old = {int(b): float(x) / otot for x, b in zip(ow, B[v.index]) if x > 0} if otot > 0 else {}
                        if set(new) == set(old) and all(abs(new[k] - old[k]) < 1e-4 for k in new):
                            continue  # equivalent skinning: leave the file's bytes alone
                        by_node[v.index] = nodes_w    # only changed vertices reach lower LODs
                        W[v.index], B[v.index] = 0.0, 0
                        for j, (w, k) in enumerate(infl):
                            W[v.index, j], B[v.index, j] = w / tot, k
                    if skipped:
                        self.report({"WARNING"}, "%s: %d weight(s) on groups outside this mesh's bone palette were dropped" % (ob.name, skipped))
                    gfx.write_skin(m, W, B)
                    edited[int(ob["gr_mesh_index"])][3] = by_node
            relinked = 0
            for ob in objs:
                for mat, node in _texture_nodes(ob):
                    img, new = node.image, node.get("gr_new_texture")
                    if not new or img is None or img.get("gr_game_texture") != new:
                        continue
                    fh, eh = (int(x, 16) for x in img.get("gr_game_texture_hashes", ("0", "0")))
                    try:
                        patch_texture_ref(gfx, int(node["gr_ref"]), int(fh), int(eh))
                        relinked += 1
                    except (GfxError, IndexError) as e:
                        self.report({"WARNING"}, "%s: texture link not updated: %s" % (mat.name, e))
            if relinked:
                self.report({"INFO"}, "%d texture link(s) now point at new game textures" % relinked)
            renamed_nodes = 0
            for a in arms:
                for b in a.data.bones:
                    orig, now = bone_hashes(b)
                    node = int(b.get("gr_node", -1))
                    if orig != now and 0 <= node < len(gfx.chunks) and gfx.chunks[node].type == 2 and gfx.chunks[node].size >= 0x40:
                        struct.pack_into("<I", gfx.data, gfx.data_base + gfx.chunks[node].off + 0x3C, now)
                        renamed_nodes += 1
            if renamed_nodes:
                self.report({"INFO"}, "%d renamed bone(s) written to the model" % renamed_nodes)
            set_gfx_name(gfx.data, self.filepath)
            new_textures = [n.get("gr_new_texture") for ob in objs for _m, n in _texture_nodes(ob) if n.get("gr_new_texture")]
            derived = 0
            if self.update_lods and edited:
                derived = _derive_lower_lods(gfx, meshes, edited, self.export_weights)
                if derived:
                    self.report({"INFO"}, "updated %d lower-LOD mesh(es) from the edited LOD" % derived)
            out = with_texture_list(gfx.data, new_textures) if new_textures else gfx.data
            try:
                with open(self.filepath, "wb") as f:
                    f.write(out)
            except OSError as e:
                self.report({"ERROR"}, str(e))
                return {"CANCELLED"}
            self.report({"INFO"}, "wrote %s (%d bytes)" % (self.filepath, len(out)))
            return {"FINISHED"}

    # ----------------------------------------------------------------------------------
    # mod workspace: game folder (extracted PSARC) and mod folder (ux0:data/gravmod/files)
    # ----------------------------------------------------------------------------------
    def _settings(context):
        return context.scene.gr_settings

    def _game_root(context, near_path=None):
        """Extracted PSARC root: the panel setting, else found upward from a model's path."""
        root = bpy.path.abspath(_settings(context).game_root or "")
        if root and os.path.isdir(os.path.join(root, "lua")):
            return root
        p = os.path.dirname(os.path.abspath(near_path)) if near_path else ""
        for _ in range(4):
            if p and os.path.isdir(os.path.join(p, "lua")) and os.path.isdir(os.path.join(p, "eaf")):
                return p
            p = os.path.dirname(p)
        return root

    def _mod_path(context, rel):
        root = bpy.path.abspath(_settings(context).mod_root or "")
        if not root:
            raise GfxError("set the Mod folder in the Gravity Rush panel first (it mirrors ux0:data/gravmod/files)")
        path = os.path.join(root, *rel.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if rel.startswith(("gfx/", "tex/")):
            _note_new_file(context, root, rel)
        return path

    def _note_new_file(context, root, rel):
        """List names the game doesn't have in files/new_files.txt: gravmod adds them to the game's
        model/texture index even where it can't list folders (probe mode)."""
        game = _game_root(context)
        if game and os.path.isfile(os.path.join(game, *rel.split("/"))):
            return                                   # replaces a retail file: found without help
        manifest = os.path.join(root, "new_files.txt")
        try:
            with open(manifest, encoding="utf-8") as f:
                have = set(line.strip() for line in f)
        except OSError:
            have = set()
        if rel not in have:
            with open(manifest, "a", encoding="utf-8", newline="\n") as f:
                f.write(rel + "\n")

    def _write_file(path, data):
        with open(path, "wb") as f:
            f.write(data)
        return path

    def _model_key(obj):
        """Model name for Ym_AssociateFile (kit01_base) from an imported object."""
        if obj is None:
            return ""
        src = obj.get("gr_source") or obj.get("gr_model_source") or ""
        if src:
            return os.path.splitext(os.path.basename(src))[0]
        return obj.name.replace("_armature", "")

    def _active_armature(context):
        ob = context.active_object
        if ob is None:
            return None
        if ob.type == "ARMATURE":
            return ob
        if ob.parent is not None and ob.parent.type == "ARMATURE":
            return ob.parent
        for m in getattr(ob, "modifiers", []):
            if m.type == "ARMATURE" and m.object is not None:
                return m.object
        return None

    # ----------------------------------------------------------------------------------
    # physics (YureMono) data on the armature
    # ----------------------------------------------------------------------------------
    _PARAM_KINDS = [("NUM", "Number", ""), ("BOOL", "On/Off", ""), ("STR", "Text", ""),
                    ("GLOBAL", "Name", "A global (kYm_* constant or collision set)"),
                    ("VEC", "Vector", ""), ("LUA", "Lua", "Any Lua value, written as source text")]

    def _param_doc(self):
        return YM_PARAM_DOCS.get(self.key, "")

    class GRPhysParam(bpy.types.PropertyGroup):
        key: StringProperty(name="Key")
        kind: EnumProperty(name="Kind", items=_PARAM_KINDS, default="NUM")
        num: FloatProperty(name="Value", precision=4, step=1)
        flag: BoolProperty(name="Value")
        text: StringProperty(name="Value")
        vec: FloatVectorProperty(name="Value", size=4, precision=4, step=1)
        vec_len: IntProperty(name="Length", default=3, min=1, max=4)

    class GRPhysNode(bpy.types.PropertyGroup):
        bone0: StringProperty(name="Bone")
        strip: IntProperty(name="Strip", default=-1, min=-1,
                           description="Cloth chains: which strip (column of bones) this node belongs to; -1 for other chains")
        params: CollectionProperty(type=GRPhysParam)

    class GRPhysStrip(bpy.types.PropertyGroup):
        params: CollectionProperty(type=GRPhysParam)

    class GRPhysChain(bpy.types.PropertyGroup):
        name: StringProperty(name="Name")
        params: CollectionProperty(type=GRPhysParam)
        strips: CollectionProperty(type=GRPhysStrip, description="Per-strip parameters of cloth chains (index = strip)")
        nodes: CollectionProperty(type=GRPhysNode)
        active_node: IntProperty()

    class GRPhysShape(bpy.types.PropertyGroup):
        name: StringProperty(name="Name")
        params: CollectionProperty(type=GRPhysParam)

    class GRPhysColSet(bpy.types.PropertyGroup):
        name: StringProperty(name="Name")
        shapes: CollectionProperty(type=GRPhysShape)
        active_shape: IntProperty()

    class GRPhysOrder(bpy.types.PropertyGroup):
        kind: StringProperty()
        name: StringProperty()
        text: StringProperty()

    class GRPhysics(bpy.types.PropertyGroup):
        script_name: StringProperty(name="Global", description="Lua global holding the chain list (Ym_Kit01)")
        file_name: StringProperty(name="Script", description="File written to lua/Game/Param/YureMono")
        model_key: StringProperty(name="Model", description="Model name registered in Ym_Common.lua (kit01_base)")
        extra_models: StringProperty(name="Also for", description="Comma-separated extra model names that use this script (kit01_base_d, ...)")
        chains: CollectionProperty(type=GRPhysChain)
        colsets: CollectionProperty(type=GRPhysColSet)
        fields: CollectionProperty(type=GRPhysParam)
        order: CollectionProperty(type=GRPhysOrder)
        active_chain: IntProperty()
        active_colset: IntProperty()
        loaded: BoolProperty()

    def _params_to_props(coll, params):
        coll.clear()
        for key, kind, v in params:
            p = coll.add()
            p.key, p.kind = key, kind
            if kind == "NUM":
                p.num = v
            elif kind == "BOOL":
                p.flag = v
            elif kind == "VEC":
                p.vec_len = len(v)
                p.vec = list(v) + [0.0] * (4 - len(v))
            else:
                p.text = v

    def _props_to_params(coll):
        out = []
        for p in coll:
            if not p.key:
                continue
            if p.kind == "NUM":
                out.append((p.key, "NUM", float(p.num)))
            elif p.kind == "BOOL":
                out.append((p.key, "BOOL", bool(p.flag)))
            elif p.kind == "VEC":
                out.append((p.key, "VEC", [float(x) for x in p.vec[:p.vec_len]]))
            else:
                out.append((p.key, p.kind, p.text))
        return out

    def _chain_label(params, i):
        for key, kind, v in params:
            if key == "Type" and kind == "GLOBAL":
                return "%d %s" % (i, v.replace("kYm_Type_", ""))
        return "chain %d" % i

    def _desc_to_props(ph, desc):
        ph.script_name = desc["name"] or ""
        ph.chains.clear()
        for i, ch in enumerate(desc["chains"]):
            c = ph.chains.add()
            _params_to_props(c.params, ch["params"])
            first = ch["nodes"][0]["bones"][0] if ch["nodes"] else ""
            c.name = "%s (%s)" % (_chain_label(ch["params"], i), first)
            for nd in ch["nodes"]:
                n = c.nodes.add()
                n.bone0, n.strip = nd["bones"][0], nd.get("strip", -1)
                _params_to_props(n.params, nd["params"])
            c.strips.clear()
            for k in range(max([nd.get("strip", -1) for nd in ch["nodes"]] + [-1]) + 1):
                _params_to_props(c.strips.add().params, ch.get("strip_params", {}).get(k, []))
        ph.colsets.clear()
        for name, shapes in desc["colsets"].items():
            cs = ph.colsets.add()
            cs.name = name
            for i, s in enumerate(shapes):
                sh = cs.shapes.add()
                sh.name = "shape %d" % i
                _params_to_props(sh.params, s)
        _params_to_props(ph.fields, desc["fields"])
        ph.order.clear()
        for kind, name, text in desc["order"]:
            o = ph.order.add()
            o.kind, o.name, o.text = kind, name, text
        ph.loaded = True

    def _props_to_desc(ph):
        desc = {"name": ph.script_name, "chains": [], "colsets": {}, "fields": _props_to_params(ph.fields), "order": []}
        for c in ph.chains:
            nodes = []
            for n in c.nodes:
                if n.bone0:
                    nodes.append({"bones": [n.bone0], "params": _props_to_params(n.params), "strip": n.strip})
            strip_params = {k: _props_to_params(st.params) for k, st in enumerate(c.strips) if len(st.params)}
            desc["chains"].append({"params": _props_to_params(c.params), "nodes": nodes, "strip_params": strip_params})
        for cs in ph.colsets:
            desc["colsets"][cs.name] = [_props_to_params(s.params) for s in cs.shapes]
        seen = set()
        for o in ph.order:
            if o.kind == "COL" and o.name not in desc["colsets"]:
                continue                     # removed set
            if o.kind == "MAIN":
                o_name = ph.script_name
            else:
                o_name = o.name
            desc["order"].append([o.kind, o_name, o.text])
            seen.add((o.kind, o_name))
        # sets added in Blender go before the chain list
        main_at = next((i for i, o in enumerate(desc["order"]) if o[0] == "MAIN"), len(desc["order"]))
        for name in desc["colsets"]:
            if ("COL", name) not in seen:
                desc["order"].insert(main_at, ["COL", name, ""])
                main_at += 1
        if not any(o[0] == "MAIN" for o in desc["order"]):
            desc["order"].append(["MAIN", ph.script_name, ""])
        return desc

    def _ym_env(context, near_path=None):
        root = _game_root(context, near_path)
        p = os.path.join(root, *YM_COMMON.split("/")) if root else ""
        mod_common = os.path.join(bpy.path.abspath(_settings(context).mod_root or ""), *YM_COMMON.split("/"))
        for cand in (mod_common, p):
            if cand and os.path.isfile(cand):
                with open(cand, "rb") as f:
                    return f.read(), cand
        raise GfxError("Ym_Common.lua not found: set the Game folder (extracted PSARC) in the Gravity Rush panel")

    def load_physics(context, arm, script_path=None, model_key=None):
        """Fill arm.gr_physics from a YureMono script (found through Ym_Common.lua by default)."""
        common, common_path = _ym_env(context, arm.get("gr_model_source"))
        ph = arm.gr_physics
        model_key = model_key or ph.model_key or _model_key(arm)
        if script_path is None:
            assoc = ym_associations(common)
            if model_key not in assoc:
                raise GfxError("%s has no physics script in Ym_Common.lua" % model_key)
            rel = assoc[model_key][1].lstrip("/")
            root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(common_path))))
            mod_root = bpy.path.abspath(_settings(context).mod_root or "")
            candidates = [os.path.join(mod_root, "lua", *rel.split("/"))] if mod_root else []
            candidates.append(os.path.join(root, "lua", *rel.split("/")))
            candidates.append(os.path.join(_game_root(context, arm.get("gr_model_source")), "lua", *rel.split("/")))
            script_path = next((c for c in candidates if os.path.isfile(c)), None)
            if script_path is None:
                raise GfxError("script %s not found" % rel)
        with open(script_path, "rb") as f:
            data = f.read()
        if is_lua_bytecode(data):
            desc = ym_parse(data, ym_common_env(common))
        else:
            desc = ym_parse(lua_compile(data.decode("utf-8", "replace")), ym_common_env(common))
        _desc_to_props(ph, desc)
        ph.model_key = model_key
        ph.file_name = os.path.basename(script_path)
        return script_path

    # ----------------------------------------------------------------------------------
    # collision shape preview (empties parented to bones)
    # ----------------------------------------------------------------------------------
    def _param(coll, key):
        return next((p for p in coll if p.key == key), None)

    def _bone_frame(arm, bone_name):
        b = arm.data.bones.get(bone_name)
        if b is None:
            return None
        return arm.matrix_world @ b.matrix_local

    def _game_offset_to_bone(arm, vec):
        scale, z_up = float(arm.get("gr_scale", 1.0)), bool(arm.get("gr_zup", True))
        v = np.asarray(vec[:3], np.float64)
        return mathutils.Vector(((AXIS @ v) if z_up else v) * scale)

    def _bone_offset_to_game(arm, vec):
        scale, z_up = float(arm.get("gr_scale", 1.0)), bool(arm.get("gr_zup", True))
        v = np.asarray(vec[:3], np.float64) / scale
        return (AXIS.T @ v) if z_up else v

    def _preview_collection(arm):
        name = arm.name + "_physics_preview"
        col = bpy.data.collections.get(name)
        if col is None:
            col = bpy.data.collections.new(name)
            (arm.users_collection[0] if arm.users_collection else bpy.context.scene.collection).children.link(col)
        return col

    def clear_collision_preview(arm):
        col = bpy.data.collections.get(arm.name + "_physics_preview")
        if col is None:
            return
        for o in list(col.objects):
            bpy.data.objects.remove(o, do_unlink=True)
        bpy.data.collections.remove(col)

    def build_collision_preview(arm):
        clear_collision_preview(arm)
        col = _preview_collection(arm)
        scale = float(arm.get("gr_scale", 1.0))
        made, missing = 0, set()
        for si, cs in enumerate(arm.gr_physics.colsets):
            for hi, sh in enumerate(cs.shapes):
                rad = _param(sh.params, "Rad")
                r = float(rad.num) if rad is not None and rad.kind == "NUM" else 0.05
                ends = [("Node", "Pos")] if _param(sh.params, "Node") else [("Node0", "Pos0"), ("Node1", "Pos1")]
                for ei, (nk, pk) in enumerate(ends):
                    node, pos = _param(sh.params, nk), _param(sh.params, pk)
                    if node is None or node.kind != "STR":
                        continue
                    frame = _bone_frame(arm, node.text)
                    if frame is None:
                        missing.add(node.text)
                        continue
                    off = _game_offset_to_bone(arm, pos.vec if pos is not None and pos.kind == "VEC" else (0, 0, 0))
                    e = bpy.data.objects.new("%s.%d.%s" % (cs.name, hi, pk), None)
                    e.empty_display_type = "SPHERE"
                    e.empty_display_size = r * scale
                    e.show_in_front = True
                    col.objects.link(e)
                    e.parent = arm
                    e.parent_type = "BONE"
                    e.parent_bone = node.text
                    e.matrix_world = frame @ mathutils.Matrix.Translation(off)
                    e["gr_colset"], e["gr_shape"], e["gr_pos_key"] = si, hi, pk
                    made += 1
        return made, missing

    def apply_collision_preview(arm):
        col = bpy.data.collections.get(arm.name + "_physics_preview")
        if col is None:
            return 0
        scale = float(arm.get("gr_scale", 1.0))
        done = 0
        for e in col.objects:
            try:
                cs = arm.gr_physics.colsets[int(e["gr_colset"])]
                sh = cs.shapes[int(e["gr_shape"])]
            except (KeyError, IndexError):
                continue
            frame = _bone_frame(arm, e.parent_bone)
            if frame is None:
                continue
            local = (frame.inverted() @ e.matrix_world).to_translation()
            pos = _param(sh.params, e["gr_pos_key"])
            if pos is None:
                pos = sh.params.add()
                pos.key, pos.kind = e["gr_pos_key"], "VEC"
            pos.kind, pos.vec_len = "VEC", 3
            pos.vec = [float(x) for x in _bone_offset_to_game(arm, local)] + [0.0]
            rad = _param(sh.params, "Rad")
            ws = max(e.matrix_world.to_scale())
            if rad is not None and rad.kind == "NUM":
                rad.num = e.empty_display_size * ws / scale
            done += 1
        return done

    # ----------------------------------------------------------------------------------
    # new bones (a ported model's own skirt, apron or hair bones) and their physics
    # ----------------------------------------------------------------------------------
    _LEG_SEGMENTS = [("bn_%s_thigh", "bn_%s_leg"), ("bn_%s_leg", "bn_%s_foot"), ("bn_%s_foot", "bn_%s_toe")]

    def _used_groups(objs, threshold=1e-4):
        """Vertex groups that carry weight in any of the meshes."""
        used = set()
        for ob in objs:
            names = {vg.index: vg.name for vg in ob.vertex_groups}
            for v in ob.data.vertices:
                for g in v.groups:
                    if g.weight > threshold and g.group in names:
                        used.add(names[g.group])
        return used

    def _source_chain_bones(context, arm):
        """Bone names of each chain in the retail physics script of the model (and of the physics
        panel's Model, e.g. kit09_base for kit10, which shares kit09's skeleton). Retail files
        only: what the game model's nodes were made for, not your edited script."""
        out = []
        try:
            game = _game_root(context, arm.get("gr_model_source"))
            path = os.path.join(game, *YM_COMMON.split("/"))
            with open(path, "rb") as f:
                common = f.read()
            assoc = ym_associations(common)
            seen = set()
            for key in (_model_key(arm), arm.gr_physics.model_key):
                if not key or key not in assoc or assoc[key][1] in seen:
                    continue
                seen.add(assoc[key][1])
                script = os.path.join(game, "lua", *assoc[key][1].lstrip("/").split("/"))
                if not os.path.isfile(script):
                    continue
                with open(script, "rb") as f:
                    data = f.read()
                code = data if is_lua_bytecode(data) else lua_compile(data.decode("utf-8", "replace"))
                desc = ym_parse(code, ym_common_env(common))
                out += [[nd["bones"][0] for nd in ch["nodes"] if nd["bones"]] for ch in desc["chains"]]
        except (GfxError, LuaError, OSError):
            pass
        return out

    def spare_chains(context, arm, used):
        """[(chain index, bone names)] of the physics chains your mesh doesn't use at all. In the
        game their bones become your new bones (a model has no free bone records, and a skin
        palette can't grow without moving the vertex shader's bone limit), so these chains go."""
        bones = arm.data.bones
        out = []
        for i, names in enumerate(_source_chain_bones(context, arm)):
            if not names or any(n not in bones or "gr_node" not in bones[n] for n in names):
                continue
            group = set(names)
            if any(n in used for n in names):
                continue
            if any(c.name in used and c.name not in group for n in names for c in bones[n].children_recursive):
                continue                            # a used bone hangs below it
            out.append((i, names))
        return out

    def _bone_depth(b):
        d = 0
        while b.parent is not None:
            d, b = d + 1, b.parent
        return d

    def _template_skel_index(arm):
        """name hash -> index in the .skel the armature was imported with (None without one)."""
        src = (arm.get("gr_skeleton_source_path") or arm.get("gr_skeleton_source") or "").split(" [")[0]
        if not (src.lower().endswith(".skel") and os.path.isfile(src)):
            return None
        with open(src, "rb") as f:
            t = read_skel_tables(f.read())
        return {h: k for k, h in enumerate(t["hashes"])}

    def assign_new_bones(context, arm, used, palette):
        """Bones made in Blender (no game node) take the place of bones of spare physics chains:
        the same slot in the model (node record) and in the skeleton, so both keep the game's
        bone count and order (animations such as kit10_base.anim store them). Parents come
        first in both, weighted bones get slots in the skin palette.
        Returns ({new bone: donor bone}, [spare chain index], [weighted bones without a palette slot])."""
        bones = arm.data.bones
        new = [b for b in bones if "gr_node" not in b]
        if not new:
            return {}, [], []
        chains = spare_chains(context, arm, used)
        tidx = _template_skel_index(arm) or {}
        big = 1 << 30

        def skel_i(b):
            return tidx.get(bone_hashes(b)[0], big)

        donors = sorted({n for _i, names in chains for n in names}, key=lambda n: (skel_i(bones[n]), int(bones[n]["gr_node"])))
        pal = set(palette or [])
        order = {b.name: k for k, b in enumerate(bones)}
        alias, unskinned, slot = {}, [], {}            # slot: new bone -> (skel index, node)
        for b in sorted(new, key=lambda b: (_bone_depth(b), order[b.name])):
            par = b.parent
            if par is None:
                lo = (-1, -1)
            elif par.name in alias:
                lo = slot[par.name]
            else:
                lo = (skel_i(par), int(par["gr_node"]) if "gr_node" in par else -1)
            fits = [d for d in donors if skel_i(bones[d]) > lo[0] and int(bones[d]["gr_node"]) > lo[1]]
            if not fits:
                raise GfxError("%d new bone(s) but the model's unused physics chains only have %d free slot(s) in the "
                               "right order: weight fewer new bones, or start from a model with more physics bones"
                               % (len(new), len(alias)))
            want_pal = b.name in used
            pick = next((d for d in fits if (int(bones[d]["gr_node"]) in pal) == want_pal), fits[0])
            donors.remove(pick)
            alias[b.name] = pick
            slot[b.name] = (skel_i(bones[pick]), int(bones[pick]["gr_node"]))
            if want_pal and int(bones[pick]["gr_node"]) not in pal:
                unskinned.append(b.name)
        return alias, [k for k, _n in chains], unskinned

    def write_new_bones(gfx, arm, alias):
        """Turn the donor bones' node records into the new bones: name hash, parent, child lists,
        local rest pose (from the armature) and skin bind matrices. Donor bones left over keep
        their records. Returns (new GfxFile, {new bone: node})."""
        bones = arm.data.bones
        nodes = {new: int(bones[d]["gr_node"]) for new, d in alias.items()}

        def node_of(b):
            if b is None:
                return None
            return nodes.get(b.name, int(b["gr_node"]) if "gr_node" in b else None)

        parents, hashes, trs, worlds = {}, {}, {}, {}
        for name, node in nodes.items():
            b = bones[name]
            W = _bone_game_world(arm, b)
            PW = _bone_game_world(arm, b.parent) if b.parent is not None else None
            parents[node] = node_of(b.parent)
            hashes[node] = fnv1a(name)
            trs[node] = node_trs_record(local_trs_from_worlds(W, PW))
            worlds[node] = W
        gfx = rewrite_nodes(gfx, parents, hashes, trs)
        patch_inverse_binds(gfx, worlds)
        return gfx, nodes

    def _chain_strips(chain):
        """Bone names of each strip (column) of a cloth chain, root first."""
        strips = {}
        for n in chain.nodes:
            if n.bone0:
                strips.setdefault(max(n.strip, 0), []).append(n.bone0)
        return [strips[k] for k in sorted(strips)]

    def _colset_for(ph, name):
        """Collision set a chain names, following aliases (Ym_Kit09_Col_Skirt = Ym_Kit09_Col_Skirt2)."""
        sets = {cs.name: cs for cs in ph.colsets}
        seen = set()
        while name and name not in sets and name not in seen:
            seen.add(name)
            name = next((o.text.strip() for o in ph.order if o.kind == "LUA" and o.name == name), "")
        return sets.get(name)

    def _segment_distance(P, a, b):
        ab = b - a
        t = np.clip(((P - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
        return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)

    def _smoothstep(e0, e1, x):
        t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
        return t * t * (3 - 2 * t)

    # ----------------------------------------------------------------------------------
    # skeleton (.skel) export
    # ----------------------------------------------------------------------------------
    def _bone_game_world(arm, bone):
        """Row-vector game-space world matrix of a bone's rest frame."""
        scale, z_up = float(arm.get("gr_scale", 1.0)), bool(arm.get("gr_zup", True))
        m = np.array(bone.matrix_local, np.float64)
        rot = m[:3, :3]
        rot = rot / np.maximum(np.linalg.norm(rot, axis=0, keepdims=True), 1e-12)
        if z_up:
            rot = AXIS.T @ rot @ AXIS
        W = np.eye(4)
        W[:3, :3] = rot.T
        W[3, :3] = _from_blender(m[:3, 3][None], scale, z_up)[0]
        return W

    def _bone_import_world(arm, bone):
        """Game-space rest frame of a bone as imported (None for bones made in Blender)."""
        m = bone.get("gr_rest_matrix")
        if m is None or len(m) != 16:
            return None
        class _B:
            matrix_local = mathutils.Matrix(np.asarray(m, np.float64).reshape(4, 4).tolist())
        return _bone_game_world(arm, _B)

    def bone_hashes(bone):
        """(hash in the game files, hash to write). They differ once a bone was renamed, e.g. by
        Keep Edited Bone Lengths; unnamed bones (n###) always keep their stored hash."""
        name_hash = fnv1a(bone.name)
        if "gr_name_hash" not in bone:
            return name_hash, name_hash
        orig = int(bone["gr_name_hash"], 16)
        if re.match(r"^n\d+$", bone.name) or name_hash == orig:
            return orig, orig
        return orig, name_hash

    def length_changed_bones(arm, tol=1e-3):
        """Bones (still under their game name) whose rest length differs from the import."""
        out = []
        for b in arm.data.bones:
            orig, now = bone_hashes(b)
            if orig != now or b.parent is None:
                continue
            W0, PW0 = _bone_import_world(arm, b), _bone_import_world(arm, b.parent)
            if W0 is None or PW0 is None:
                continue
            t_imp = local_trs_from_worlds(W0, PW0)[4:7]
            t_now = local_trs_from_worlds(_bone_game_world(arm, b), _bone_game_world(arm, b.parent))[4:7]
            if np.abs(np.asarray(t_now) - t_imp).max() > tol:
                out.append(b.name)
        return out

    def skeleton_from_armature(arm, template_bytes=None, alias=None):
        """Build .skel tables from the armature. Bones that kept their imported rest pose keep
        the template's exact TRS record; moved or new bones get TRS from their rest matrices.
        alias: {new bone: game bone} puts each new bone in that bone's slot (same index, its
        channels renamed) instead of adding it, so the bone count and order stay the game's."""
        tpl = read_skel_tables(template_bytes) if template_bytes else None
        alias = alias or {}
        replaced = {d: n for n, d in alias.items()}
        bones = [b for b in arm.data.bones if b.name not in replaced]
        hash_of, out_hash = {}, {}
        for b in arm.data.bones:
            hash_of[b.name], out_hash[b.name] = bone_hashes(b)
        for n, d in alias.items():
            hash_of[n] = hash_of[d]

        def parent_name(b):
            if b.parent is None:
                return None
            return replaced.get(b.parent.name, b.parent.name)
        tpl_index = {h: i for i, h in enumerate(tpl["hashes"])} if tpl else {}
        # order: template order first, then new bones parents-first
        order = []
        if tpl:
            by_hash = {hash_of[b.name]: b for b in bones}
            order = [by_hash[h] for h in tpl["hashes"] if h in by_hash]
        placed = {b.name for b in order}
        rest = [b for b in bones if b.name not in placed]
        while rest:
            progress = False
            for b in list(rest):
                if b.parent is None or parent_name(b) in placed:
                    order.append(b)
                    placed.add(b.name)
                    rest.remove(b)
                    progress = True
            if not progress:
                raise GfxError("bone hierarchy has a cycle")
        index = {b.name: i for i, b in enumerate(order)}
        parents, trs, hashes, flags, orig_hashes = [], [], [], [], []
        changed, added, lengths = 0, 0, []
        for b in order:
            p = index.get(parent_name(b), 0xFFFF) if b.parent is not None else 0xFFFF
            if p != 0xFFFF and p >= index[b.name]:
                raise GfxError("bone %s comes before its parent; template order conflicts with the hierarchy" % b.name)
            h = hash_of[b.name]
            ti = tpl_index.get(h)
            W = _bone_game_world(arm, b)
            PW = _bone_game_world(arm, b.parent) if b.parent is not None else None
            rec = local_trs_from_worlds(W, PW)
            if ti is not None:
                old = tpl["trs"][ti]
                same_parent = (tpl["parents"][ti] == 0xFFFF) == (p == 0xFFFF) and (
                    p == 0xFFFF or tpl["hashes"][tpl["parents"][ti]] == orig_hashes[p])
                # A model's bind pose can differ from its .skel rest pose (kit03: 29 bones), so
                # "unchanged" means: same local frame as when the armature was imported.
                W0 = _bone_import_world(arm, b)
                PW0 = _bone_import_world(arm, b.parent) if b.parent is not None else None
                if same_parent and W0 is not None and (b.parent is None or PW0 is not None):
                    L_new = trs_matrix(rec)
                    L_imp = trs_matrix(local_trs_from_worlds(W0, PW0))
                    delta = L_new @ np.linalg.inv(L_imp)
                    if np.abs(delta - np.eye(4)).max() < 1e-4:
                        rec = list(old)
                    else:
                        rec = local_trs_from_matrix(delta @ trs_matrix(old))   # same edit, skel frame
                        changed += 1
                        if np.abs(np.asarray(rec[4:7]) - old[4:7]).max() > 1e-3 and out_hash[b.name] == h:
                            lengths.append(b.name)
                elif same_parent and np.allclose(trs_matrix(rec), trs_matrix(old), atol=1e-4):
                    rec = list(old)
                else:
                    changed += 1
                flags.append(tpl["flags"][ti])
            else:
                added += 1
                flags.append(False)
            parents.append(p)
            trs.append(rec)
            hashes.append(out_hash[b.name])
            orig_hashes.append(h)
        if tpl:
            rename = dict(zip(orig_hashes, hashes))
            chan_attr = [a for a, n in zip(tpl["chan_attr"], tpl["chan_node"]) if n in rename]
            chan_node = [rename[n] for n in tpl["chan_node"] if n in rename]
            have = set(chan_node)
            for h in hashes:
                if h not in have:
                    chan_attr.append(SKEL_CHANNEL_TRANSFORM)
                    chan_node.append(h)
            runtime = tpl["runtime_size"] if len(chan_node) == len(tpl["chan_node"]) and len(hashes) == len(tpl["hashes"]) else None
        else:
            chan_attr = [SKEL_CHANNEL_TRANSFORM] * len(hashes)
            chan_node = list(hashes)
            runtime = None
        sk = {"trs": trs, "parents": parents, "hashes": hashes, "flags": flags, "chan_attr": chan_attr,
              "chan_node": chan_node, "chan_bytes": b"\0" * len(chan_node), "runtime_size": runtime}
        return sk, {"changed": changed, "added": added, "bones": len(order), "lengths": lengths,
                    "renamed": sum(1 for a, b in zip(orig_hashes, hashes) if a != b)}

    # ----------------------------------------------------------------------------------
    # operators
    # ----------------------------------------------------------------------------------
    class GR_OT_physics_load(bpy.types.Operator):
        """Load the model's swaying-parts physics (YureMono script) from the game or mod folder"""
        bl_idname = "gravity_rush.physics_load"
        bl_label = "Load Physics"
        bl_options = {"UNDO"}
        filepath: StringProperty(subtype="FILE_PATH", options={"SKIP_SAVE"})
        from_file: BoolProperty(options={"SKIP_SAVE", "HIDDEN"})
        filter_glob: StringProperty(default="*.lua", options={"HIDDEN"})

        def invoke(self, context, event):
            if self.from_file:
                context.window_manager.fileselect_add(self)
                return {"RUNNING_MODAL"}
            return self.execute(context)

        def execute(self, context):
            arm = _active_armature(context)
            if arm is None:
                self.report({"ERROR"}, "select the model's armature")
                return {"CANCELLED"}
            try:
                path = load_physics(context, arm, self.filepath if self.from_file else None)
            except (GfxError, LuaError, OSError) as e:
                self.report({"ERROR"}, str(e))
                return {"CANCELLED"}
            ph = arm.gr_physics
            self.report({"INFO"}, "loaded %s: %d chains, %d collision sets" % (os.path.basename(path), len(ph.chains), len(ph.colsets)))
            return {"FINISHED"}

    def physics_bone_problems(context, arm, models):
        """model name -> chain/collision bones missing from that model's .skel (mod folder first,
        then the game). The game resolves every name by hash and skips physics on a miss."""
        ph = arm.gr_physics
        names = {n.bone0 for c in ph.chains for n in c.nodes if n.bone0}
        names |= {p.text for cs in ph.colsets for sh in cs.shapes for p in sh.params if p.kind == "STR" and p.key.startswith("Node")}
        out = {}
        mod_root = bpy.path.abspath(_settings(context).mod_root or "")
        game_root = _game_root(context, arm.get("gr_model_source"))
        for m in models:
            for root in (mod_root, game_root):
                path = os.path.join(root, "eaf", m + ".skel") if root else ""
                if path and os.path.isfile(path):
                    with open(path, "rb") as f:
                        have = set(read_skel_tables(f.read())["hashes"])
                    missing = sorted(n for n in names if fnv1a(n) not in have)
                    if missing:
                        out[m] = missing
                    break
        return out

    class GR_OT_physics_save(bpy.types.Operator):
        """Write the physics script (compiled Lua) and an updated Ym_Common.lua into the mod folder"""
        bl_idname = "gravity_rush.physics_save"
        bl_label = "Save Physics to Mod Folder"

        def execute(self, context):
            arm = _active_armature(context)
            if arm is None or not arm.gr_physics.loaded:
                self.report({"ERROR"}, "load or create physics on the armature first")
                return {"CANCELLED"}
            ph = arm.gr_physics
            try:
                common, _ = _ym_env(context, arm.get("gr_model_source"))
                src = ym_source(_props_to_desc(ph))
                code = lua_compile(src)
                ym_parse(code, ym_common_env(common))          # must load back
                fname = ph.file_name or (ph.script_name + ".lua")
                if not fname.lower().endswith(".lua"):
                    fname += ".lua"
                out = _write_file(_mod_path(context, YM_SCRIPT_DIR + "/" + fname), code)
                game_path = "/Game/Param/YureMono/" + fname
                models = [m.strip() for m in ([ph.model_key] + ph.extra_models.split(",")) if m.strip()]
                updates = {m: (ph.script_name, game_path) for m in models}
                for m, missing in physics_bone_problems(context, arm, models).items():
                    self.report({"WARNING"}, "%s has no %s: the game skips physics for it. Remove it from "
                                "'Also for', or export that model's skeleton too" % (m, ", ".join(missing[:3])))
                common_code, _src = ym_common_with(common, updates)
                common_out = _write_file(_mod_path(context, YM_COMMON), common_code)
                if _settings(context).write_lua_source:
                    _write_file(out[:-4] + ".source.txt", src.encode("utf-8"))
            except (GfxError, LuaError, OSError) as e:
                self.report({"ERROR"}, str(e))
                return {"CANCELLED"}
            self.report({"INFO"}, "wrote %s and %s (%s)" % (out, os.path.basename(common_out), ", ".join(models)))
            return {"FINISHED"}

    def _custom_meshes_of(context, arm):
        return [o for o in context.scene.objects if _is_custom_mesh(o) and o.find_armature() == arm]

    class GR_OT_bones_from_mesh(bpy.types.Operator):
        """Copy the bones your mesh is weighted to but the game armature lacks (a ported model's
        skirt, apron or hair bones) from another armature in the scene, with their tips. In the
        game they take over the bones of physics chains your mesh doesn't use"""
        bl_idname = "gravity_rush.bones_from_mesh"
        bl_label = "Add Missing Bones"
        bl_options = {"REGISTER", "UNDO"}

        parent_bone: StringProperty(name="Parent for new roots", default="",
                                    description="Game bone the copied bones hang from when their own parent "
                                    "isn't in the game armature (empty: the nearest game bone)")

        def execute(self, context):
            ob = context.active_object
            arm = ob.find_armature() if _is_custom_mesh(ob) else _active_armature(context)
            if arm is None:
                self.report({"ERROR"}, "select your mesh (with an Armature modifier using the game armature)")
                return {"CANCELLED"}
            objs = _custom_meshes_of(context, arm)
            used = _used_groups(objs)
            missing = sorted(g for g in used if g not in arm.data.bones)
            if not missing:
                self.report({"INFO"}, "every weighted vertex group already has a bone")
                return {"CANCELLED"}
            sources = [o for o in context.scene.objects if o.type == "ARMATURE" and o != arm]
            copy, src_of = [], {}
            for name in missing:
                src = next((a for a in sources if name in a.data.bones), None)
                if src is None:
                    continue
                for b in [src.data.bones[name]] + list(src.data.bones[name].children_recursive):
                    if b.name not in src_of and b.name not in arm.data.bones:
                        src_of[b.name] = src
                        copy.append(b)
            if not copy:
                self.report({"ERROR"}, "no other armature in the scene has %s" % ", ".join(missing[:4]))
                return {"CANCELLED"}
            copy.sort(key=_bone_depth)
            game_heads = {b.name: arm.matrix_world @ b.head_local for b in arm.data.bones if "gr_node" in b}
            prev = context.view_layer.objects.active
            if context.mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
            context.view_layer.objects.active = arm
            arm.hide_set(False)
            bpy.ops.object.mode_set(mode="EDIT")
            ebs = arm.data.edit_bones
            inv = arm.matrix_world.inverted()
            for b in copy:
                src = src_of[b.name]
                eb = ebs.new(b.name)
                M = inv @ src.matrix_world @ b.matrix_local
                eb.head = M.to_translation()
                eb.tail = inv @ src.matrix_world @ b.tail_local
                if (eb.tail - eb.head).length < 1e-4:
                    eb.tail = eb.head + mathutils.Vector((0, 0, 0.02))
                eb.matrix = mathutils.Matrix.LocRotScale(eb.head, M.to_quaternion(), None)
                eb.use_deform = True
                par = b.parent.name if b.parent is not None else None
                if par is not None and (par in src_of or par in arm.data.bones):
                    eb.parent = ebs[par]                     # copied just before (parents first) or a game bone
                elif self.parent_bone and self.parent_bone in ebs:
                    eb.parent = ebs[self.parent_bone]
                elif game_heads:
                    head = src.matrix_world @ b.head_local
                    eb.parent = ebs[min(game_heads, key=lambda n: (game_heads[n] - head).length)]
            bpy.ops.object.mode_set(mode="OBJECT")
            if prev is not None:
                context.view_layer.objects.active = prev
            spare = sum(len(n) for _i, n in spare_chains(context, arm, used))
            self.report({"INFO"}, "added %d bone(s) (%s ...); the game model has %d spare bone(s) for them in unused "
                        "physics chains" % (len(copy), ", ".join(b.name for b in copy[:3]), spare))
            return {"FINISHED"}

    _CHAIN_COLLISION_LEGS = [("bn_pelvis_end", "bn_%s_thigh", 0.07), ("bn_%s_thigh", "bn_%s_leg", 0.065),
                             ("bn_%s_leg", "bn_%s_foot", 0.055)]

    class GR_OT_physics_new_bones(bpy.types.Operator):
        """Physics chains for the bones you added: rings of strips (a skirt) become one cloth chain,
        single strands (apron, hair, ribbons) hair chains, with leg collision. The model's chains
        your mesh no longer uses are removed (in the game their bones become the new ones). Tips
        that sit next to their parent are moved to the end of the cloth they carry"""
        bl_idname = "gravity_rush.physics_new_bones"
        bl_label = "Physics for New Bones"
        bl_options = {"REGISTER", "UNDO"}

        def execute(self, context):
            arm = _active_armature(context)
            if arm is None:
                self.report({"ERROR"}, "select the armature")
                return {"CANCELLED"}
            ph = arm.gr_physics
            if not ph.loaded:
                try:
                    load_physics(context, arm)
                except (GfxError, LuaError, OSError) as e:
                    self.report({"ERROR"}, "load the model's physics first: %s" % e)
                    return {"CANCELLED"}
            objs = _custom_meshes_of(context, arm)
            used = _used_groups(objs)
            bones = arm.data.bones
            new = [b for b in bones if "gr_node" not in b]
            if not new:
                self.report({"ERROR"}, "the armature has no new bones (Add Missing Bones first)")
                return {"CANCELLED"}
            # templates from the model's own chains, before unused ones go
            def template(kind):
                c = next((c for c in ph.chains if any(p.key == "Type" and kind in p.text for p in c.params)), None)
                return _props_to_params(c.params) if c is not None else None
            cloth_t = template("Cloth") or [("Type", "GLOBAL", "kYm_Type_Cloth"), ("IsFitLen", "BOOL", True),
                                            ("CalLoopNum", "NUM", 6.0), ("GrvRate", "NUM", 0.3), ("AirReg", "NUM", 0.32)]
            hair_t = template("Hair") or [("Type", "GLOBAL", "kYm_Type_KitHair"), ("GrvRate", "NUM", 1.0),
                                          ("ColRad", "NUM", 0.01)]
            new_names = {b.name for b in new}
            dropped = 0
            for i in reversed(range(len(ph.chains))):
                names = [n.bone0 for n in ph.chains[i].nodes if n.bone0]
                if any(n in new_names for n in names):
                    ph.chains.remove(i)                      # made by an earlier run: rebuilt below
                elif names and not any(n in used for n in names):
                    ph.chains.remove(i)                      # unused: its bones become the new ones
                    dropped += 1
            # strands: from each root (a new bone under a game bone) down its longest branch
            paths = []
            for r in new:
                if r.parent is not None and "gr_node" not in r.parent:
                    continue
                path, cur = [r], r
                while cur.children:
                    nxt = max(cur.children, key=lambda c: len(c.children_recursive))
                    if "gr_node" in nxt:
                        break
                    path.append(nxt)
                    cur = nxt
                if len(path) >= 2:
                    paths.append([b.name for b in path])
            new = None                                   # edit mode below invalidates Bone objects
            moved = self.extend_tips(context, arm, objs, paths)
            bones = arm.data.bones
            paths = [[bones[n] for n in path] for path in paths]
            # leg collision set
            cs_name = (ph.script_name or "Ym_Custom") + "_Col_NewBones"
            cs = next((c for c in ph.colsets if c.name == cs_name), None)
            if cs is None:
                cs = ph.colsets.add()
                cs.name = cs_name
                for side in ("l", "r"):
                    for a, b, rad in _CHAIN_COLLISION_LEGS:
                        a, b = (a % side if "%" in a else a), b % side
                        if a in bones and b in bones:
                            sh = cs.shapes.add()
                            sh.name = "shape %d" % (len(cs.shapes) - 1)
                            _params_to_props(sh.params, [("Type", "GLOBAL", "kYm_ColType_Cupsle"), ("Node0", "STR", a),
                                                         ("Pos0", "VEC", [0.0, 0.0, 0.0]), ("Node1", "STR", b),
                                                         ("Pos1", "VEC", [0.0, 0.0, 0.0]), ("Rad", "NUM", rad)])
            groups = {}
            for path in paths:
                groups.setdefault((path[0].parent.name if path[0].parent else "", len(path)), []).append(path)
            CLOTH_NODES = 3      # every retail skirt (kit03, kit09, cid02) uses strips of 3 nodes
            made = []
            for (parent, n), ps in groups.items():
                if len(ps) >= 3 and n >= 3:
                    # weighted bones only, the lowest three: the solver is only made for
                    # root / middle / tip; bones above the root stay with the parent
                    weighted = [[b for b in p if b.name in used][-CLOTH_NODES:] for p in ps]
                    ps = weighted if all(len(p) == CLOTH_NODES for p in weighted) else [p[-CLOTH_NODES:] for p in ps]
                    heads = np.array([p[0].head_local for p in ps], np.float64)
                    c = heads[:, :2].mean(0)
                    az = np.arctan2(heads[:, 1] - c[1], heads[:, 0] - c[0])
                    order = np.argsort(az)
                    gaps = np.diff(np.concatenate([az[order], [az[order][0] + 2 * np.pi]]))
                    ch = ph.chains.add()
                    params = [(k, kind, v) for k, kind, v in cloth_t if k not in ("Collision", "IsTube")]
                    params.append(("Collision", "GLOBAL", cs.name))
                    params.append(("IsTube", "BOOL", bool(gaps.max() < np.radians(120))))
                    _params_to_props(ch.params, params)
                    for si, k in enumerate(order):
                        for j, b in enumerate(ps[k]):
                            nd = ch.nodes.add()
                            nd.bone0, nd.strip = b.name, si
                            last = j == len(ps[k]) - 1   # node settings of kit09's skirt
                            _params_to_props(nd.params, [("AnimRate", "NUM", 0.1), ("ColRad", "NUM", 0.01)] if last else
                                             ([("AnimRate", "NUM", 0.3)] if j else []))
                    for _k in range(len(ps)):
                        ch.strips.add()
                    ch.name = "%d Cloth (%s)" % (len(ph.chains) - 1, ps[order[0]][0].name)
                    made.append(ch.name)
                else:
                    for path in ps:
                        ch = ph.chains.add()
                        params = [(k, kind, v) for k, kind, v in hair_t if k != "Collision"]
                        params.append(("Collision", "GLOBAL", cs.name))
                        _params_to_props(ch.params, params)
                        for j, b in enumerate(path):
                            nd = ch.nodes.add()
                            nd.bone0 = b.name
                        ch.name = "%d KitHair (%s)" % (len(ph.chains) - 1, path[0].name)
                        made.append(ch.name)
            ph.active_chain = len(ph.chains) - 1
            self.report({"INFO"}, "%d chain(s) for the new bones (%s), %d unused chain(s) removed, %d tip(s) moved. "
                        "Save the physics and export the model again" % (len(made), ", ".join(made[:3]), dropped, moved))
            return {"FINISHED"}

        @staticmethod
        def extend_tips(context, arm, objs, paths):
            """Leaf bones without weights only mark a bone's end; when one sits next to its parent,
            put it where the parent's cloth ends (along the strand), so the last segment swings."""
            plans = []
            inv = arm.matrix_world.inverted()
            bones = arm.data.bones
            for path in paths:
                if len(path) < 3:
                    continue
                tip, last, prev = bones[path[-1]], bones[path[-2]], bones[path[-3]]
                a, b = np.array(prev.head_local), np.array(last.head_local)
                seg = b - a
                L = float(np.linalg.norm(seg))
                if L < 1e-5 or np.linalg.norm(np.array(tip.head_local) - b) > 0.4 * L:
                    continue
                d = seg / L
                reach = 0.0
                for ob in objs:
                    vg = ob.vertex_groups.get(last.name)
                    if vg is None:
                        continue
                    M = np.array(inv @ ob.matrix_world, np.float64)
                    for v in ob.data.vertices:
                        w = next((g.weight for g in v.groups if g.group == vg.index), 0.0)
                        if w > 0.3:
                            q = np.array(v.co, np.float64) @ M[:3, :3].T + M[:3, 3]
                            reach = max(reach, float((q - b) @ d))
                plans.append((tip.name, b + d * max(reach, 0.5 * L)))
            if not plans:
                return 0
            prev_active = context.view_layer.objects.active
            if context.mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
            context.view_layer.objects.active = arm
            bpy.ops.object.mode_set(mode="EDIT")
            for name, pos in plans:
                eb = arm.data.edit_bones[name]
                eb.use_connect = False
                d = mathutils.Vector(pos) - eb.head
                eb.head += d
                eb.tail += d
            bpy.ops.object.mode_set(mode="OBJECT")
            if prev_active is not None:
                context.view_layer.objects.active = prev_active
            return len(plans)

    class GR_OT_physics_edit_text(bpy.types.Operator):
        """Open the physics script as Lua text in a Text Editor datablock (edit, then Apply Text)"""
        bl_idname = "gravity_rush.physics_edit_text"
        bl_label = "Edit as Lua Text"

        def execute(self, context):
            arm = _active_armature(context)
            if arm is None or not arm.gr_physics.loaded:
                self.report({"ERROR"}, "load physics first")
                return {"CANCELLED"}
            name = "%s.lua" % (arm.gr_physics.script_name or "physics")
            txt = bpy.data.texts.get(name) or bpy.data.texts.new(name)
            txt.from_string(ym_source(_props_to_desc(arm.gr_physics)))
            arm["gr_physics_text"] = txt.name
            for area in context.screen.areas:
                if area.type == "TEXT_EDITOR":
                    area.spaces.active.text = txt
                    break
            else:
                self.report({"INFO"}, "opened text '%s' - show it in a Text Editor" % txt.name)
            return {"FINISHED"}

    class GR_OT_physics_apply_text(bpy.types.Operator):
        """Read the edited Lua text back into the physics settings"""
        bl_idname = "gravity_rush.physics_apply_text"
        bl_label = "Apply Text"
        bl_options = {"UNDO"}

        def execute(self, context):
            arm = _active_armature(context)
            txt = bpy.data.texts.get(arm.get("gr_physics_text", "")) if arm else None
            if txt is None:
                self.report({"ERROR"}, "no physics text opened for this armature")
                return {"CANCELLED"}
            try:
                common, _ = _ym_env(context, arm.get("gr_model_source"))
                desc = ym_parse(lua_compile(txt.as_string()), ym_common_env(common))
            except (GfxError, LuaError) as e:
                self.report({"ERROR"}, str(e))
                return {"CANCELLED"}
            keep = (arm.gr_physics.model_key, arm.gr_physics.file_name, arm.gr_physics.extra_models)
            _desc_to_props(arm.gr_physics, desc)
            arm.gr_physics.model_key, arm.gr_physics.file_name, arm.gr_physics.extra_models = keep
            self.report({"INFO"}, "applied: %d chains" % len(arm.gr_physics.chains))
            return {"FINISHED"}

    class GR_OT_physics_new(bpy.types.Operator):
        """Start empty physics for a custom model (one hair chain from the selected bones)"""
        bl_idname = "gravity_rush.physics_new"
        bl_label = "New Physics"
        bl_options = {"UNDO"}

        def execute(self, context):
            arm = _active_armature(context)
            if arm is None:
                self.report({"ERROR"}, "select an armature")
                return {"CANCELLED"}
            key = _model_key(arm)
            glob = "Ym_" + re.sub(r"[^A-Za-z0-9_]", "_", key.replace("_base", "")).capitalize()
            desc = {"name": glob, "fields": [], "chains": [], "order": [["COL", glob + "_Col", ""], ["MAIN", glob, ""]],
                    "colsets": {glob + "_Col": [[("Type", "GLOBAL", "kYm_ColType_Sphere"), ("Node", "STR", "bn_head"),
                                                  ("Pos", "VEC", [0.0, 0.0, 0.0]), ("Rad", "NUM", 0.1)]]}}
            _desc_to_props(arm.gr_physics, desc)
            arm.gr_physics.model_key, arm.gr_physics.file_name = key, glob + ".lua"
            bpy.ops.gravity_rush.physics_chain_add()
            return {"FINISHED"}

    _DEFAULT_CHAIN = [("Type", "GLOBAL", "kYm_Type_KitHair"), ("Collision", "GLOBAL", ""), ("GrvRate", "NUM", 1.0),
                      ("AirReg", "NUM", 0.3), ("AnimRate", "NUM", 0.0), ("ColRad", "NUM", 0.01),
                      ("AirBottom", "NUM", 0.02)]

    class GR_OT_physics_chain_add(bpy.types.Operator):
        """Add a chain; selected pose bones (in hierarchy order) become its nodes"""
        bl_idname = "gravity_rush.physics_chain_add"
        bl_label = "Add Chain"
        bl_options = {"UNDO"}

        def execute(self, context):
            arm = _active_armature(context)
            ph = arm.gr_physics
            c = ph.chains.add()
            params = list(_DEFAULT_CHAIN)
            if ph.colsets:
                params[1] = ("Collision", "GLOBAL", ph.colsets[0].name)
            else:
                params.pop(1)
            _params_to_props(c.params, params)
            sel = [b for b in arm.data.bones if b.select] if arm.mode == "POSE" or context.mode == "POSE" else []
            sel.sort(key=lambda b: len(b.parent_recursive))
            for b in sel:
                n = c.nodes.add()
                n.bone0 = b.name
            c.name = "%d KitHair (%s)" % (len(ph.chains) - 1, sel[0].name if sel else "no bones")
            ph.active_chain = len(ph.chains) - 1
            return {"FINISHED"}

    class GR_OT_physics_remove(bpy.types.Operator):
        """Remove the active item"""
        bl_idname = "gravity_rush.physics_remove"
        bl_label = "Remove"
        bl_options = {"UNDO"}
        what: StringProperty()

        def execute(self, context):
            ph = _active_armature(context).gr_physics
            if self.what == "chain" and ph.chains:
                ph.chains.remove(ph.active_chain)
                ph.active_chain = max(0, ph.active_chain - 1)
            elif self.what == "node" and ph.chains:
                c = ph.chains[ph.active_chain]
                if c.nodes:
                    c.nodes.remove(c.active_node)
                    c.active_node = max(0, c.active_node - 1)
            elif self.what == "colset" and ph.colsets:
                ph.colsets.remove(ph.active_colset)
                ph.active_colset = max(0, ph.active_colset - 1)
            elif self.what == "shape" and ph.colsets:
                cs = ph.colsets[ph.active_colset]
                if cs.shapes:
                    cs.shapes.remove(cs.active_shape)
                    cs.active_shape = max(0, cs.active_shape - 1)
            return {"FINISHED"}

    class GR_OT_physics_add_item(bpy.types.Operator):
        """Add a node, collision set or shape"""
        bl_idname = "gravity_rush.physics_add_item"
        bl_label = "Add"
        bl_options = {"UNDO"}
        what: StringProperty()
        shape: EnumProperty(items=[("SPHERE", "Sphere", ""), ("CAPSULE", "Capsule", "")], default="SPHERE")

        def execute(self, context):
            arm = _active_armature(context)
            ph = arm.gr_physics
            bone = context.active_pose_bone.name if context.active_pose_bone else (
                arm.data.bones.active.name if arm.data.bones.active else "bn_head")
            if self.what == "node" and ph.chains:
                c = ph.chains[ph.active_chain]
                n = c.nodes.add()
                n.bone0 = bone
                if c.nodes and len(c.nodes) > 1:
                    n.strip = c.nodes[len(c.nodes) - 2].strip
                c.active_node = len(c.nodes) - 1
            elif self.what == "colset":
                cs = ph.colsets.add()
                cs.name = "%s_Col%d" % (ph.script_name or "Ym", len(ph.colsets))
                ph.active_colset = len(ph.colsets) - 1
            elif self.what == "shape" and ph.colsets:
                cs = ph.colsets[ph.active_colset]
                sh = cs.shapes.add()
                sh.name = "shape %d" % (len(cs.shapes) - 1)
                if self.shape == "SPHERE":
                    params = [("Type", "GLOBAL", "kYm_ColType_Sphere"), ("Node", "STR", bone),
                              ("Pos", "VEC", [0.0, 0.0, 0.0]), ("Rad", "NUM", 0.05)]
                else:
                    params = [("Type", "GLOBAL", "kYm_ColType_Cupsle"), ("Node0", "STR", bone), ("Pos0", "VEC", [0.0, 0.0, 0.0]),
                              ("Node1", "STR", bone), ("Pos1", "VEC", [0.0, 0.1, 0.0]), ("Rad", "NUM", 0.05)]
                _params_to_props(sh.params, params)
                cs.active_shape = len(cs.shapes) - 1
            return {"FINISHED"}

    def _param_owner(context, owner):
        ph = _active_armature(context).gr_physics
        if owner == "chain":
            return ph.chains[ph.active_chain].params
        if owner == "node":
            c = ph.chains[ph.active_chain]
            return c.nodes[c.active_node].params
        if owner == "strip":
            c = ph.chains[ph.active_chain]
            k = c.nodes[c.active_node].strip
            while len(c.strips) <= k:
                c.strips.add()
            return c.strips[k].params
        if owner == "shape":
            cs = ph.colsets[ph.active_colset]
            return cs.shapes[cs.active_shape].params
        return ph.fields

    def _known_param_items(self, context):
        keys = {"chain": YM_CHAIN_KEYS, "node": YM_NODE_KEYS, "strip": YM_NODE_KEYS,
                "shape": YM_SHAPE_KEYS}.get(self.owner, YM_LIST_KEYS)
        return [(k, k, YM_PARAM_DOCS.get(k, "")) for k in keys] + [("__custom__", "Custom...", "Any key")]

    _VEC_KEYS = {"Pos", "Pos0", "Pos1", "Vec", "PressAxis", "Gravity"}
    _BOOL_KEYS = {"IsFitLen", "IsLastCol", "IsTube", "Dbg_IsDispBody", "Dbg_IsDispMyCol", "Dbg_IsDisp"}
    _GLOBAL_KEYS = {"Type", "Collision"}
    _STR_KEYS = {"Node", "Node0", "Node1"}
    _LUA_DEFAULTS = {"VibParam": "{ { Spd = 0, SpdAir = -1, Pow = 0, PowAir = 1 }, { Spd = 0, SpdAir = 2.1, Pow = 0, PowAir = 1 } }",
                     "VibParamL": "{ { Spd = 0, SpdAir = 0.11, Pow = 0, PowAir = 0.02 }, { Spd = 0, SpdAir = 0.1, Pow = 0, PowAir = 0.02 }, TrgNode = 2 }",
                     "VibParamR": "{ { Spd = 0, SpdAir = 0.11, Pow = 0, PowAir = 0.02 }, { Spd = 0, SpdAir = 0.1, Pow = 0, PowAir = 0.02 }, TrgNode = 2 }",
                     "NoAirRegRate": "{ 0.06, 0.06 }"}

    class GR_OT_physics_param_add(bpy.types.Operator):
        """Add a parameter"""
        bl_idname = "gravity_rush.physics_param_add"
        bl_label = "Add Parameter"
        bl_options = {"UNDO"}
        bl_property = "key"
        owner: StringProperty()
        key: EnumProperty(items=_known_param_items)

        def invoke(self, context, event):
            context.window_manager.invoke_search_popup(self)
            return {"RUNNING_MODAL"}

        def execute(self, context):
            coll = _param_owner(context, self.owner)
            key = "NewKey" if self.key == "__custom__" else self.key
            p = coll.add()
            p.key = key
            if key in _VEC_KEYS:
                p.kind, p.vec_len = "VEC", 3
            elif key in _BOOL_KEYS:
                p.kind = "BOOL"
            elif key in _GLOBAL_KEYS:
                p.kind, p.text = "GLOBAL", ("kYm_Type_KitHair" if key == "Type" else "")
            elif key in _STR_KEYS:
                p.kind = "STR"
            elif key in _LUA_DEFAULTS:
                p.kind, p.text = "LUA", _LUA_DEFAULTS[key]
            elif key == "CalLoopNum":
                p.num = 3
            return {"FINISHED"}

    class GR_OT_physics_param_remove(bpy.types.Operator):
        """Remove this parameter"""
        bl_idname = "gravity_rush.physics_param_remove"
        bl_label = "Remove Parameter"
        bl_options = {"UNDO"}
        owner: StringProperty()
        index: IntProperty()

        def execute(self, context):
            _param_owner(context, self.owner).remove(self.index)
            return {"FINISHED"}

    class GR_OT_physics_preview(bpy.types.Operator):
        """Show the collision shapes as spheres on the bones (move/scale them, then Apply)"""
        bl_idname = "gravity_rush.physics_preview"
        bl_label = "Show Collision Shapes"
        bl_options = {"UNDO"}
        action: EnumProperty(items=[("BUILD", "Show", ""), ("APPLY", "Apply", ""), ("CLEAR", "Hide", "")])

        def execute(self, context):
            arm = _active_armature(context)
            if arm is None:
                return {"CANCELLED"}
            if self.action == "BUILD":
                made, missing = build_collision_preview(arm)
                if missing:
                    self.report({"WARNING"}, "bones not in this armature: %s" % ", ".join(sorted(missing)[:6]))
                self.report({"INFO"}, "%d collision spheres" % made)
            elif self.action == "APPLY":
                self.report({"INFO"}, "updated %d shape ends from the spheres" % apply_collision_preview(arm))
            else:
                clear_collision_preview(arm)
            return {"FINISHED"}

    def _image_rgba(img):
        w, h = img.size
        if not w or not h:
            raise GfxError("image %s has no pixels (is the file missing?)" % img.name)
        px = np.empty(w * h * 4, np.float32)
        img.pixels.foreach_get(px)
        px = px.reshape(h, w, 4)[::-1]        # Blender stores rows bottom-up
        if img.colorspace_settings.name not in ("Non-Color", "Raw", "Linear", "Linear Rec.709") and img.is_float:
            px[..., :3] = np.where(px[..., :3] <= 0.0031308, px[..., :3] * 12.92,
                                   1.055 * np.power(np.maximum(px[..., :3], 0), 1 / 2.4) - 0.055)
        return np.clip(np.rint(px * 255.0), 0, 255).astype(np.uint8)

    def cutout_alpha(alpha):
        """Alpha as a clean cut-out mask. PS2-era textures use 0..128 (128 = opaque): scale first."""
        a = np.asarray(alpha, np.float64)
        if a.max(initial=0) <= 128:
            a = a * 2.0
        return np.where(a >= 128, 255, 0).astype(np.uint8)

    def bleed_colors(rgba, visible, rounds=64):
        """Give hidden texels the colour of the nearest visible ones. Texture filtering and mip
        levels mix neighbouring texels, so black under transparent hair (common in PS2-era
        textures) would show as dark fringes along every strand."""
        rgb = rgba[..., :3].astype(np.float64)
        known = visible.copy()
        for _ in range(rounds):
            if known.all():
                break
            acc = np.zeros_like(rgb)
            cnt = np.zeros(known.shape)
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                k = np.roll(known, (dy, dx), (0, 1))
                acc += np.roll(rgb, (dy, dx), (0, 1)) * k[..., None]
                cnt += k
            grow = ~known & (cnt > 0)
            rgb[grow] = acc[grow] / cnt[grow][:, None]
            known |= grow
        out = rgba.copy()
        out[..., :3] = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
        return out

    def uv_region(shape, uv, tris, grow=2):
        """Texels covered by the triangles (Blender UVs), grown by a few texels."""
        h, w = shape
        mask = np.zeros((h, w), bool)
        P = np.stack([np.mod(uv[:, 0], 1.0) * w, (1.0 - np.mod(uv[:, 1], 1.0)) * h], 1)
        for t in tris:
            a, b, c = P[t[0]], P[t[1]], P[t[2]]
            x0, x1 = int(max(0, np.floor(min(a[0], b[0], c[0])))), int(min(w - 1, np.ceil(max(a[0], b[0], c[0]))))
            y0, y1 = int(max(0, np.floor(min(a[1], b[1], c[1])))), int(min(h - 1, np.ceil(max(a[1], b[1], c[1]))))
            if x1 < x0 or y1 < y0:
                continue
            ys, xs = np.mgrid[y0:y1 + 1, x0:x1 + 1]
            px, py = xs + 0.5, ys + 0.5
            d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
            if abs(d) < 1e-9:
                continue
            l1 = ((b[1] - c[1]) * (px - c[0]) + (c[0] - b[0]) * (py - c[1])) / d
            l2 = ((c[1] - a[1]) * (px - c[0]) + (a[0] - c[0]) * (py - c[1])) / d
            inside = (l1 >= -0.02) & (l2 >= -0.02) & (1 - l1 - l2 >= -0.02)
            mask[y0:y1 + 1, x0:x1 + 1] |= inside
        for _ in range(grow):
            mask = mask | np.roll(mask, 1, 0) | np.roll(mask, -1, 0) | np.roll(mask, 1, 1) | np.roll(mask, -1, 1)
        return mask

    def triangle_cutout(img, uv, tris):
        """Triangles that touch see-through texels (sampled at corners, edge midpoints, centre)."""
        a = cutout_alpha(_image_rgba(img)[..., 3])
        h, w = a.shape
        t = uv[tris]                                        # (T, 3, 2), Blender UV (V up)
        pts = [t[:, 0], t[:, 1], t[:, 2], (t[:, 0] + t[:, 1]) / 2, (t[:, 1] + t[:, 2]) / 2,
               (t[:, 0] + t[:, 2]) / 2, t.mean(1)]
        hole = np.zeros(len(tris), bool)
        for q in pts:
            x = np.floor(np.mod(q[:, 0], 1.0) * w).astype(int) % w
            y = np.floor(np.mod(1.0 - q[:, 1], 1.0) * h).astype(int) % h
            hole |= a[y, x] == 0
        return hole

    def image_has_cutout(img):
        """True when an image has see-through parts (hair cards, eyelashes): 0.5-95% of pixels."""
        try:
            a = _image_rgba(img)[..., 3]
        except GfxError:
            return False
        holes = float((cutout_alpha(a) == 0).mean())
        return 0.005 <= holes <= 0.95

    def write_game_texture(context, img, name, fmt="AUTO", mipmaps=True, normal_map=False, matte=False, cutout=False,
                           cutout_region=None):
        """matte: the game reads a base colour's alpha as a shine / reflection mask (Kat's face
        has it only on the eyes, her suit on buttons and metal), not as transparency. Images
        from other games often carry alpha 128 or 255 everywhere, which makes the whole model
        grey and metallic, so matte writes alpha 0 (DXT5 keeps it; DXT1 can't)."""
        rgba = _image_rgba(img)
        if normal_map:
            rgba = rgba.copy()
            rgba[..., 1] = 255 - rgba[..., 1]  # Blender (OpenGL) green -> game (DirectX) green
        if cutout:
            rgba = rgba.copy()
            rgba[..., 3] = cutout_alpha(rgba[..., 3])
            rgba = bleed_colors(rgba, rgba[..., 3] > 0)
            if cutout_region is not None:
                # Only the alpha-tested material reads these texels as a mask; everywhere else the
                # game reads alpha as a shine / gravity-effect mask, so it must be 0 (matte).
                rgba[..., 3] = np.where(cutout_region, rgba[..., 3], 0)
            if fmt in ("AUTO", "DXT1"):
                fmt = "DXT5"
        elif matte:
            rgba = rgba.copy()
            rgba[..., 3] = 0
            if fmt in ("AUTO", "DXT1"):
                fmt = "DXT5"
        entry_hash = None
        retail = os.path.join(_game_root(context), "tex", name + ".gfx")
        if os.path.isfile(retail):
            with open(retail, "rb") as f:
                entry_hash = texture_gfx_hashes(f.read(0x40))[1]   # same name: models keep working
        data, info = make_texture_file(name, rgba, fmt, mipmaps, entry_hash=entry_hash)
        path = _write_file(_mod_path(context, "tex/%s.gfx" % name), data)
        img["gr_game_texture"] = name
        img["gr_game_texture_hashes"] = ["%08x" % info["file_hash"], "%08x" % info["entry_hash"]]
        return path, info

    def _texture_nodes(obj):
        """(material, image node) pairs of an imported mesh that are linked to a game texture slot."""
        out = []
        for slot in getattr(obj, "material_slots", []):
            mat = slot.material
            if mat is None or not mat.use_nodes:
                continue
            for node in mat.node_tree.nodes:
                if node.type == "TEX_IMAGE" and "gr_ref" in node:
                    out.append((mat, node))
        return out

    class GR_OT_texture_create(bpy.types.Operator):
        """Convert an image to a game texture file (tex/<name>.gfx in the mod folder)"""
        bl_idname = "gravity_rush.texture_create"
        bl_label = "Make Game Texture"
        image: StringProperty(name="Image")
        tex_name: StringProperty(name="Texture name", description="File name in tex/ (no extension). Keep the original name to replace it everywhere; a new name affects only models you export")
        format: EnumProperty(name="Format", items=[("AUTO", "Auto", "DXT1, or DXT5 when the image has soft alpha"),
                                                    ("DXT1", "DXT1", "4 bpp, 1-bit alpha"),
                                                    ("DXT5", "DXT5", "8 bpp, smooth alpha"),
                                                    ("RGBA8", "RGBA8", "32 bpp, uncompressed")], default="AUTO")
        mipmaps: BoolProperty(name="Mipmaps", default=True)
        normal_map: BoolProperty(name="Normal map", description="Flip green back to the game's DirectX convention")
        material: StringProperty(options={"HIDDEN"})
        node: StringProperty(options={"HIDDEN"})

        def invoke(self, context, event):
            s = _settings(context)
            self.format = s.texture_format
            self.mipmaps = s.texture_mipmaps
            return context.window_manager.invoke_props_dialog(self)

        def draw(self, context):
            col = self.layout.column()
            col.prop_search(self, "image", bpy.data, "images")
            col.prop(self, "tex_name")
            col.prop(self, "format")
            col.prop(self, "mipmaps")
            col.prop(self, "normal_map")

        def execute(self, context):
            img = bpy.data.images.get(self.image)
            name = re.sub(r"[^A-Za-z0-9_\-]", "_", self.tex_name.strip())
            if img is None or not name:
                self.report({"ERROR"}, "choose an image and a texture name")
                return {"CANCELLED"}
            try:
                path, info = write_game_texture(context, img, name, self.format, self.mipmaps, self.normal_map)
            except (GfxError, OSError) as e:
                self.report({"ERROR"}, str(e))
                return {"CANCELLED"}
            mat = bpy.data.materials.get(self.material)
            if mat is not None and self.node in mat.node_tree.nodes:
                node = mat.node_tree.nodes[self.node]
                node.image = img
                node["gr_new_texture"] = name
            self.report({"INFO"}, "wrote %s (%s %dx%d, %d KB)" % (path, info["format"], info["width"], info["height"], info["size"] // 1024))
            return {"FINISHED"}

    class GR_OT_keep_bone_lengths(bpy.types.Operator):
        """Rename bones whose length you changed (bn_l_scarf5 to bn_l_scarf5_x) so Kat's animations,
        which store the original bone lengths, stop resetting them. Then export the model, the
        skeleton and the physics again"""
        bl_idname = "gravity_rush.keep_bone_lengths"
        bl_label = "Keep Edited Bone Lengths"
        bl_options = {"UNDO"}

        def execute(self, context):
            arm = _active_armature(context)
            if arm is None:
                self.report({"ERROR"}, "select the armature")
                return {"CANCELLED"}
            if context.mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
            names = length_changed_bones(arm)
            if not names:
                self.report({"INFO"}, "no bone lengths differ from the imported model")
                return {"CANCELLED"}
            renamed = {}
            for old in names:
                new = old + "_x"
                while new in arm.data.bones:
                    new += "x"
                arm.data.bones[old].name = new
                renamed[old] = new
            # Blender renames the vertex groups of deformed meshes; make sure of it
            for ob in bpy.data.objects:
                if ob.type == "MESH" and any(m.type == "ARMATURE" and m.object == arm for m in ob.modifiers):
                    for vg in ob.vertex_groups:
                        if vg.name in renamed:
                            vg.name = renamed[vg.name]
            ph = arm.gr_physics
            for c in ph.chains:
                for n in c.nodes:
                    n.bone0 = renamed.get(n.bone0, n.bone0)
            for cs in ph.colsets:
                for sh in cs.shapes:
                    for prm in sh.params:
                        if prm.kind == "STR" and prm.text in renamed:
                            prm.text = renamed[prm.text]
            self.report({"INFO"}, "renamed %s - now export the model, skeleton and physics again"
                        % ", ".join("%s -> %s" % kv for kv in renamed.items()))
            return {"FINISHED"}

    def write_skeleton(context, arm, name=None, alias=None):
        """eaf/<name>.skel from the armature (template: the .skel it was imported with)."""
        src = (arm.get("gr_skeleton_source_path") or arm.get("gr_skeleton_source") or "").split(" [")[0]
        template = None
        if src.lower().endswith(".skel") and os.path.isfile(src):
            with open(src, "rb") as f:
                template = f.read()
        name = name or (os.path.splitext(os.path.basename(src))[0] if template else _model_key(arm))
        sk, stats = skeleton_from_armature(arm, template, alias)
        data = build_skel(sk)
        parse_skel_resource(data)                        # must parse back
        return _write_file(_mod_path(context, "eaf/%s.skel" % name), data), stats

    class GR_OT_skeleton_export(bpy.types.Operator):
        """Write the armature as an EAF skeleton (eaf/<model>.skel) into the mod folder"""
        bl_idname = "gravity_rush.skeleton_export"
        bl_label = "Export Skeleton (.skel)"

        def execute(self, context):
            arm = _active_armature(context)
            if arm is None:
                self.report({"ERROR"}, "select an armature")
                return {"CANCELLED"}
            s = _settings(context)
            src = arm.get("gr_skeleton_source_path") or arm.get("gr_skeleton_source") or ""
            src = src.split(" [")[0]
            template = None
            if src.lower().endswith(".skel") and os.path.isfile(src):
                with open(src, "rb") as f:
                    template = f.read()
            name = s.skel_name.strip() or (os.path.splitext(os.path.basename(src))[0] if template else _model_key(arm))
            try:
                sk, stats = skeleton_from_armature(arm, template)
                data = build_skel(sk)
                parse_skel_resource(data)                        # must parse back
                out = _write_file(_mod_path(context, "eaf/%s.skel" % name), data)
                written = 1
                # Animation skeletons (eaf/kit01_run_00.skel, ...) are left alone: every .anim
                # stores its skeleton's bone and channel counts (193/194 for Kat), so a copy
                # with extra bones would no longer match its animation. Bones an animation
                # doesn't have keep the model's own rest pose.
            except (GfxError, OSError) as e:
                self.report({"ERROR"}, str(e))
                return {"CANCELLED"}
            if stats["lengths"]:
                self.report({"WARNING"}, "%d bone(s) changed length (%s). Kat's animations store the original lengths "
                            "and will reset them: use Keep Edited Bone Lengths, then export again"
                            % (len(stats["lengths"]), ", ".join(stats["lengths"][:4])))
            self.report({"INFO"}, "wrote %s: %d bones (%d moved, %d new)%s" % (
                out, stats["bones"], stats["changed"], stats["added"],
                ", plus %d animation skeletons" % (written - 1) if written > 1 else ""))
            return {"FINISHED"}

    class GR_OT_open_import(bpy.types.Operator):
        """Import a .gfx model with the panel settings"""
        bl_idname = "gravity_rush.open_import"
        bl_label = "Import Model"

        def execute(self, context):
            s = _settings(context)
            folder = os.path.join(bpy.path.abspath(s.game_root), "gfx") if s.game_root else ""
            bpy.ops.import_scene.gravity_rush_gfx("INVOKE_DEFAULT", filepath=folder + os.sep if folder else "",
                                                  scale=s.scale, z_up=s.z_up, import_skeleton=s.import_skeleton,
                                                  import_textures=s.import_textures, smooth=s.smooth,
                                                  load_physics=s.load_physics)
            return {"FINISHED"}

    class GR_OT_open_export(bpy.types.Operator):
        """Export the selected meshes with the panel settings (to the mod folder's gfx/)"""
        bl_idname = "gravity_rush.open_export"
        bl_label = "Export Model"

        def execute(self, context):
            s = _settings(context)
            ob = context.active_object
            stem = os.path.splitext(os.path.basename(ob["gr_source"]))[0] if ob and "gr_source" in ob else "model"
            path = ""
            if s.mod_root:
                try:
                    path = _mod_path(context, "gfx/%s.gfx" % stem)
                except GfxError:
                    path = ""
            bpy.ops.export_scene.gravity_rush_gfx("INVOKE_DEFAULT", filepath=path, export_weights=s.export_weights,
                                                  recompute_tangents=s.recompute_tangents, update_lods=s.update_lods)
            return {"FINISHED"}

    # ----------------------------------------------------------------------------------
    # side panel (View3D > N > Gravity Rush)
    # ----------------------------------------------------------------------------------
    class GRExpression(bpy.types.PropertyGroup):
        name: StringProperty(name="Texture", description="The game's expression texture this image replaces")
        image: PointerProperty(name="Image", type=bpy.types.Image,
                               description="Your face image for this expression (empty = the material's base colour image)")

    class GR_OT_face_expressions(bpy.types.Operator):
        """List the expression textures the game's animations swap into the face material, so each
        can get an image of your own (empty slots use the material's base colour image)"""
        bl_idname = "gravity_rush.face_expressions"
        bl_label = "List Expression Textures"
        bl_options = {"REGISTER", "UNDO"}

        load_game: BoolProperty(name="Load the game's images into empty slots", default=False,
                                description="Decode the game's own expression textures, as a reference "
                                "for painting yours (they're laid out for Kat's face)")

        def execute(self, context):
            ob = context.active_object
            mat = ob.active_material if ob is not None else None
            _arm, src = _custom_source(ob)
            if mat is None or not src:
                self.report({"ERROR"}, "select your mesh (parented to an imported armature) and its face material")
                return {"CANCELLED"}
            names = face_expression_textures(context, src)
            if not names:
                self.report({"ERROR"}, "the animations of %s swap no face textures" % os.path.basename(src))
                return {"CANCELLED"}
            for k in reversed(range(len(mat.gr_expressions))):    # duplicates from older lists
                e = mat.gr_expressions[k]
                twin = next((x for j, x in enumerate(mat.gr_expressions) if x.name == e.name and j != k), None)
                if twin is not None and (e.image is None or twin.image is not None):
                    mat.gr_expressions.remove(k)
            have = {e.name: e for e in mat.gr_expressions}
            loaded = 0
            for n in names:
                e = have.get(n)
                if e is None:
                    e = mat.gr_expressions.add()
                    e.name = n
                if self.load_game and e.image is None:
                    img = bpy.data.images.get(n)
                    if img is None:
                        try:
                            with open(os.path.join(_game_root(context), "tex", n + ".gfx"), "rb") as f:
                                img = _make_image(n, parse_gxt(GfxFile(f.read()).find_gxt()), source_name=n)
                        except (OSError, GfxError, TypeError) as err:
                            self.report({"WARNING"}, "%s: %s" % (n, err))
                            continue
                    e.image = img
                    loaded += 1
            mat.gr_face_anim = True
            self.report({"INFO"}, "%d expression textures%s" % (len(names), ", %d game images loaded" % loaded if loaded else ""))
            return {"FINISHED"}

    class GRSettings(bpy.types.PropertyGroup):
        game_root: StringProperty(name="Game folder", subtype="DIR_PATH",
                                  description="Extracted PSARC folder (contains gfx, tex, eaf, lua)")
        mod_root: StringProperty(name="Mod folder", subtype="DIR_PATH",
                                 description="Folder that mirrors ux0:data/gravmod/files: copy its contents there")
        scale: FloatProperty(name="Scale", default=1.0, min=0.0001)
        z_up: BoolProperty(name="Y-up to Z-up", default=True)
        import_skeleton: BoolProperty(name="Skeleton + weights", default=True)
        import_textures: BoolProperty(name="Textures", default=True)
        smooth: BoolProperty(name="Smooth shading", default=True,
                             description="Shade smooth with the game's own vertex normals (seams stay invisible)")
        load_physics: BoolProperty(name="Physics", default=True, description="Load the YureMono physics script of the model")
        export_weights: BoolProperty(name="Skin weights", default=True)
        recompute_tangents: BoolProperty(name="Recompute tangents", default=False)
        update_lods: BoolProperty(name="Update lower LODs", default=True)
        texture_format: EnumProperty(name="Format", items=[("AUTO", "Auto", ""), ("DXT1", "DXT1", ""), ("DXT5", "DXT5", ""), ("RGBA8", "RGBA8", "")], default="AUTO")
        texture_mipmaps: BoolProperty(name="Mipmaps", default=True)
        skel_name: StringProperty(name="Name", description="eaf/<name>.skel; empty = the skeleton the model was imported with")
        custom_name: StringProperty(name="Model name", description="New model family, e.g. kit50: writes gfx/kit50_base.gfx "
                                    "(pick it as Kat model in gravmod), or an existing one such as kit07 to replace it")
        custom_lods: EnumProperty(name="LODs", items=[("ALL", "Every LOD", "Your mesh is used at every distance"),
                                                      ("LOD0", "Closest only", "Keep the game's lower-detail meshes")], default="ALL")
        custom_hide_others: BoolProperty(name="Hide the game's other meshes", default=True,
                                         description="Empty every source mesh your mesh doesn't replace (accessories, lower LODs you keep off)")
        custom_textures: BoolProperty(name="Convert textures", default=True,
                                      description="Your materials' base colour and normal images become game textures for the chosen game materials")
        custom_write_skel: BoolProperty(name="Write skeleton (eaf/<name>_base.skel)", default=True)
        custom_replace_source: BoolProperty(name="Also replace the source model everywhere", default=True,
                                            description="Also write it as the source model's own file (e.g. gfx/kit07_base.gfx), "
                                            "so it shows at home and in events too, which load that model directly")
        custom_inner: BoolProperty(name="Build gravity-shift inner shell", default=True,
                                   description="Models with an inner body for gravity shifting (kit08) get one made from your mesh")
        custom_quality: EnumProperty(name="Texture quality", items=[
            ("HIGH", "High (uncompressed)", "Base colours stored exactly (RGBA8, 4 bytes per texel: 1.4 MB for 512x512 with mipmaps)"),
            ("COMPRESSED", "Compressed (DXT)", "Like the game's own textures: 4x smaller, some loss of fine detail")], default="COMPRESSED")
        custom_gravity_look: BoolProperty(name="Gravity-form look", default=True,
                                          description="Gravity-form models (kit08, kit10...) draw with the game's "
                                          "gravity-shift effect (see-through body over the inner shell). Off: they look "
                                          "like the normal form")
        custom_cutout: BoolProperty(name="Cut-out transparency (hair, eyelashes)", default=True,
                                    description="Materials whose image has see-through parts become alpha-tested game materials")
        custom_matte: BoolProperty(name="Matte textures (no shine mask)", default=True,
                                   description="The game reads base-colour alpha as a shine/reflection mask; write alpha 0. "
                                   "Turn off only if you painted a mask into the alpha channel")
        write_lua_source: BoolProperty(name="Also write Lua source (.source.txt)", default=True)
        show_chain: BoolProperty(default=True)
        show_collision: BoolProperty(default=False)
        show_fields: BoolProperty(default=False)

    class GR_UL_chains(bpy.types.UIList):
        def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index=0):
            layout.label(text=item.name or "chain %d" % index, icon="CON_SPLINEIK")
            layout.label(text="%d nodes" % len(item.nodes))

    class GR_UL_nodes(bpy.types.UIList):
        def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index=0):
            arm = _active_armature(context)
            ok = arm is not None and item.bone0 in arm.data.bones
            text = ("strip %d: " % item.strip if item.strip >= 0 else "") + (item.bone0 or "(no bone)")
            layout.label(text=text, icon="BONE_DATA" if ok else "ERROR")
            if len(item.params):
                layout.label(text=", ".join(p.key for p in item.params))

    class GR_UL_colsets(bpy.types.UIList):
        def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index=0):
            layout.prop(item, "name", text="", emboss=False, icon="MESH_UVSPHERE")
            layout.label(text="%d shapes" % len(item.shapes))

    class GR_UL_shapes(bpy.types.UIList):
        def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index=0):
            t = _param(item.params, "Type")
            kind = t.text.replace("kYm_ColType_", "") if t is not None else "?"
            n = _param(item.params, "Node") or _param(item.params, "Node0")
            layout.label(text="%s  %s" % (kind, n.text if n is not None else ""), icon="SPHERE" if kind == "Sphere" else "MESH_CAPSULE")

    def _draw_params(layout, coll, owner, arm):
        col = layout.column(align=True)
        for i, p in enumerate(coll):
            row = col.row(align=True)
            sp = row.split(factor=0.38, align=True)
            sp.label(text=p.key)
            if p.kind == "NUM":
                sp.prop(p, "num", text="")
            elif p.kind == "BOOL":
                sp.prop(p, "flag", text="On" if p.flag else "Off", toggle=True)
            elif p.kind == "VEC":
                r = sp.row(align=True)
                for k in range(p.vec_len):
                    r.prop(p, "vec", index=k, text="")
            elif p.kind == "STR" and p.key.startswith("Node") and arm is not None:
                sp.prop_search(p, "text", arm.data, "bones", text="")
            elif p.kind == "GLOBAL" and p.key == "Collision" and arm is not None:
                sp.prop_search(p, "text", arm.gr_physics, "colsets", text="")
            else:
                sp.prop(p, "text", text="")
            op = row.operator("gravity_rush.physics_param_remove", text="", icon="X", emboss=False)
            op.owner, op.index = owner, i
        col.operator("gravity_rush.physics_param_add", text="Add Parameter", icon="ADD").owner = owner
        doc = [YM_PARAM_DOCS[p.key] for p in coll if p.key in YM_PARAM_DOCS and p.key in ("Type",)]
        if doc:
            layout.label(text=doc[0][:70], icon="INFO")

    class GR_PT_main(bpy.types.Panel):
        bl_space_type = "VIEW_3D"
        bl_region_type = "UI"
        bl_category = "Gravity Rush"
        bl_label = "Gravity Rush Mod"

        def draw(self, context):
            s = _settings(context)
            col = self.layout.column()
            col.prop(s, "game_root")
            col.prop(s, "mod_root")
            if not s.mod_root:
                col.label(text="Mod folder = copy of ux0:data/gravmod/files", icon="INFO")

    class GR_PT_model(bpy.types.Panel):
        bl_space_type = "VIEW_3D"
        bl_region_type = "UI"
        bl_category = "Gravity Rush"
        bl_label = "Model"
        bl_parent_id = "GR_PT_main"

        def draw(self, context):
            s = _settings(context)
            lay = self.layout
            box = lay.box()
            box.label(text="Import", icon="IMPORT")
            g = box.grid_flow(columns=2, align=True)
            for k in ("z_up", "import_skeleton", "import_textures", "smooth", "load_physics"):
                g.prop(s, k)
            box.prop(s, "scale")
            box.operator("gravity_rush.open_import", icon="FILEBROWSER")
            box = lay.box()
            box.label(text="Export (vertex data, weights, texture links)", icon="EXPORT")
            g = box.grid_flow(columns=2, align=True)
            for k in ("export_weights", "update_lods", "recompute_tangents"):
                g.prop(s, k)
            ob = context.active_object
            imported = ob is not None and "gr_source" in ob
            row = box.row()
            row.enabled = imported
            row.operator("gravity_rush.open_export", icon="FILE_TICK")
            if not imported:
                box.label(text="Select a mesh imported from a .gfx", icon="INFO")

            arm, src = _custom_source(ob)
            box = lay.box()
            box.label(text="Custom model (your own meshes)", icon="OUTLINER_OB_MESH")
            if not _is_custom_mesh(ob):
                box.label(text="Select your mesh, parented to an imported armature")
                return
            if not src:
                box.label(text="Give the mesh an Armature modifier using an imported armature", icon="ERROR")
                return
            box.label(text="Source: %s" % os.path.basename(src))
            missing = sorted(g for g in _used_groups([ob]) if g not in arm.data.bones)
            if missing:
                r = box.row()
                r.label(text="%d weighted group(s) without a bone (%s)" % (len(missing), missing[0]), icon="ERROR")
                r.operator("gravity_rush.bones_from_mesh", text="Add Missing Bones")
            box.prop(s, "custom_name")
            box.prop(s, "custom_lods")
            box.prop(s, "custom_hide_others")
            box.prop(s, "custom_textures")
            box.prop(s, "custom_write_skel")
            box.prop(s, "custom_replace_source")
            box.prop(s, "custom_inner")
            box.prop(s, "custom_quality")
            box.prop(s, "custom_gravity_look")
            box.prop(s, "custom_cutout")
            box.prop(s, "custom_matte")
            box.label(text="Game material look for each of your materials:")
            loaded = _source_gfx(src)
            info = _material_info(loaded[0], animated_samplers(context, src)) if loaded else {}
            seen = set()
            for slot in ob.material_slots:
                mat = slot.material
                if mat is None or mat in seen:
                    continue
                seen.add(mat)
                r = box.row(align=True)
                r.label(text=mat.name, icon="MATERIAL")
                r.prop(mat, "gr_target_material", text="")
                r.prop(mat, "gr_face_anim", text="", icon="MONKEY")
                t = material_target(mat)
                if t != "AUTO" and info.get(int(t), {}).get("animated") and not mat.gr_face_anim:
                    box.label(text="material %s plays Kat's expressions: %s gets a copy without them" % (t, mat.name),
                              icon="INFO")
            box.label(text="Each material gets a game material of its own (copies are added as needed)", icon="INFO")
            mat = ob.active_material
            if mat is not None and mat.gr_face_anim:
                fb = box.box()
                fb.label(text="Face expressions: %s" % mat.name, icon="MONKEY")
                names = face_expression_textures(context, src)
                if not names:
                    fb.label(text="The animations of this model swap no face textures", icon="ERROR")
                else:
                    fb.label(text="The game swaps %d textures in (%s ... %s)" % (len(names), names[0], names[-1]))
                    fb.label(text="Files with these names change every model playing them", icon="ERROR")
                    row = fb.row(align=True)
                    row.operator("gravity_rush.face_expressions", icon="FILE_REFRESH")
                    row.operator("gravity_rush.face_expressions", text="+ Game Images", icon="IMAGE_DATA").load_game = True
                    col = fb.column(align=True)
                    for e in mat.gr_expressions:
                        col.prop(e, "image", text=e.name)
                    if not len(mat.gr_expressions):
                        fb.label(text="Empty slots use the base colour image")
            r = box.row()
            r.enabled = bool(s.custom_name.strip())
            r.operator("gravity_rush.export_custom", icon="EXPORT")

    class GR_PT_textures(bpy.types.Panel):
        bl_space_type = "VIEW_3D"
        bl_region_type = "UI"
        bl_category = "Gravity Rush"
        bl_label = "Textures"
        bl_parent_id = "GR_PT_main"
        bl_options = {"DEFAULT_CLOSED"}

        def draw(self, context):
            s = _settings(context)
            lay = self.layout
            row = lay.row(align=True)
            row.prop(s, "texture_format")
            row.prop(s, "texture_mipmaps")
            ob = context.active_object
            nodes = _texture_nodes(ob) if ob is not None and ob.type == "MESH" else []
            if not nodes:
                lay.label(text="Select an imported mesh to see its texture slots")
            for mat, node in nodes:
                box = lay.box()
                role = node.name
                new = node.get("gr_new_texture")
                box.label(text="%s - %s" % (mat.name, role), icon="MATERIAL")
                box.template_ID(node, "image", open="image.open")
                row = box.row(align=True)
                row.label(text="game: %s" % (new or node.get("gr_ref_name", "?")), icon="CHECKMARK" if new else "TEXTURE")
                op = row.operator("gravity_rush.texture_create", text="Make Game Texture", icon="EXPORT")
                op.image = node.image.name if node.image else ""
                op.tex_name = new or node.get("gr_ref_name", "")
                op.material, op.node = mat.name, node.name
                op.normal_map = role.startswith("Normal")
            lay.operator("gravity_rush.texture_create", text="Convert Any Image...", icon="IMAGE_DATA")

    class GR_PT_physics(bpy.types.Panel):
        bl_space_type = "VIEW_3D"
        bl_region_type = "UI"
        bl_category = "Gravity Rush"
        bl_label = "Physics (YureMono)"
        bl_parent_id = "GR_PT_main"
        bl_options = {"DEFAULT_CLOSED"}

        def draw(self, context):
            s = _settings(context)
            lay = self.layout
            arm = _active_armature(context)
            if arm is None:
                lay.label(text="Select the model's armature")
                return
            ph = arm.gr_physics
            row = lay.row(align=True)
            row.operator("gravity_rush.physics_load", text="Load from Game", icon="IMPORT")
            op = row.operator("gravity_rush.physics_load", text="", icon="FILEBROWSER")
            op.from_file = True
            row.operator("gravity_rush.physics_new", text="", icon="FILE_NEW")
            if any("gr_node" not in b for b in arm.data.bones):
                lay.operator("gravity_rush.physics_new_bones", icon="BONE_DATA")
            if not ph.loaded:
                return
            col = lay.column(align=True)
            col.prop(ph, "model_key")
            col.prop(ph, "extra_models")
            col.prop(ph, "script_name")
            col.prop(ph, "file_name")

            box = lay.box()
            box.prop(s, "show_chain", text="Chains (%d)" % len(ph.chains), icon="TRIA_DOWN" if s.show_chain else "TRIA_RIGHT", emboss=False)
            if s.show_chain:
                row = box.row()
                row.template_list("GR_UL_chains", "", ph, "chains", ph, "active_chain", rows=4)
                c = row.column(align=True)
                c.operator("gravity_rush.physics_chain_add", text="", icon="ADD")
                c.operator("gravity_rush.physics_remove", text="", icon="REMOVE").what = "chain"
                if ph.chains and ph.active_chain < len(ph.chains):
                    ch = ph.chains[ph.active_chain]
                    box.prop(ch, "name")
                    _draw_params(box, ch.params, "chain", arm)
                    box.label(text="Nodes (root to tip)", icon="BONE_DATA")
                    row = box.row()
                    row.template_list("GR_UL_nodes", "", ch, "nodes", ch, "active_node", rows=4)
                    c = row.column(align=True)
                    c.operator("gravity_rush.physics_add_item", text="", icon="ADD").what = "node"
                    c.operator("gravity_rush.physics_remove", text="", icon="REMOVE").what = "node"
                    if ch.nodes and ch.active_node < len(ch.nodes):
                        nd = ch.nodes[ch.active_node]
                        sub = box.box()
                        sub.prop_search(nd, "bone0", arm.data, "bones")
                        if nd.strip >= 0 or any(p.key == "Type" and "Cloth" in p.text for p in ch.params):
                            sub.prop(nd, "strip")
                            if nd.strip >= 0:
                                sub.label(text="Overrides for strip %d:" % nd.strip)
                                _draw_params(sub, ch.strips[nd.strip].params if nd.strip < len(ch.strips) else [], "strip", arm)
                        sub.label(text="Overrides for this node:")
                        _draw_params(sub, nd.params, "node", arm)

            box = lay.box()
            box.prop(s, "show_collision", text="Collision sets (%d)" % len(ph.colsets), icon="TRIA_DOWN" if s.show_collision else "TRIA_RIGHT", emboss=False)
            if s.show_collision:
                row = box.row()
                row.template_list("GR_UL_colsets", "", ph, "colsets", ph, "active_colset", rows=3)
                c = row.column(align=True)
                c.operator("gravity_rush.physics_add_item", text="", icon="ADD").what = "colset"
                c.operator("gravity_rush.physics_remove", text="", icon="REMOVE").what = "colset"
                if ph.colsets and ph.active_colset < len(ph.colsets):
                    cs = ph.colsets[ph.active_colset]
                    row = box.row()
                    row.template_list("GR_UL_shapes", "", cs, "shapes", cs, "active_shape", rows=3)
                    c = row.column(align=True)
                    op = c.operator("gravity_rush.physics_add_item", text="", icon="MESH_UVSPHERE")
                    op.what, op.shape = "shape", "SPHERE"
                    op = c.operator("gravity_rush.physics_add_item", text="", icon="MESH_CAPSULE")
                    op.what, op.shape = "shape", "CAPSULE"
                    c.operator("gravity_rush.physics_remove", text="", icon="REMOVE").what = "shape"
                    if cs.shapes and cs.active_shape < len(cs.shapes):
                        _draw_params(box, cs.shapes[cs.active_shape].params, "shape", arm)
                row = box.row(align=True)
                row.operator("gravity_rush.physics_preview", text="Show", icon="HIDE_OFF").action = "BUILD"
                row.operator("gravity_rush.physics_preview", text="Apply", icon="CHECKMARK").action = "APPLY"
                row.operator("gravity_rush.physics_preview", text="Hide", icon="HIDE_ON").action = "CLEAR"

            box = lay.box()
            box.prop(s, "show_fields", text="Model fields (%d)" % len(ph.fields), icon="TRIA_DOWN" if s.show_fields else "TRIA_RIGHT", emboss=False)
            if s.show_fields:
                _draw_params(box, ph.fields, "fields", arm)

            row = lay.row(align=True)
            row.operator("gravity_rush.physics_edit_text", icon="TEXT")
            row.operator("gravity_rush.physics_apply_text", icon="FILE_REFRESH")
            lay.prop(s, "write_lua_source")
            lay.operator("gravity_rush.physics_save", icon="FILE_TICK")

    class GR_PT_skeleton(bpy.types.Panel):
        bl_space_type = "VIEW_3D"
        bl_region_type = "UI"
        bl_category = "Gravity Rush"
        bl_label = "Skeleton (EAF)"
        bl_parent_id = "GR_PT_main"
        bl_options = {"DEFAULT_CLOSED"}

        def draw(self, context):
            s = _settings(context)
            lay = self.layout
            arm = _active_armature(context)
            if arm is None:
                lay.label(text="Select the model's armature")
                return
            src = (arm.get("gr_skeleton_source_path") or "").split(" [")[0]
            lay.label(text="Template: %s" % (os.path.basename(src) if src.endswith(".skel") else "none (new skeleton)"))
            lay.prop(s, "skel_name")
            changed = length_changed_bones(arm)
            if changed:
                box = lay.box()
                box.label(text="%d bone(s) changed length:" % len(changed), icon="ERROR")
                box.label(text=", ".join(changed[:3]) + (" ..." if len(changed) > 3 else ""))
                box.label(text="Kat's animations would reset them.")
                box.operator("gravity_rush.keep_bone_lengths", icon="BONE_DATA")
            lay.operator("gravity_rush.skeleton_export", icon="ARMATURE_DATA")
            lay.label(text="Missing .mskel/.manim requests are normal", icon="INFO")
            lay.label(text="(optional material animations)")

    # ----------------------------------------------------------------------------------
    # custom meshes (made or imported in Blender) -> whole-mesh replacement
    # ----------------------------------------------------------------------------------
    _gfx_cache = {}

    def _source_gfx(path):
        """Parsed source model, cached per path and file time."""
        try:
            key = (path, os.path.getmtime(path))
        except OSError:
            return None
        if key not in _gfx_cache:
            with open(path, "rb") as f:
                gfx = GfxFile(f.read(), path)
            names = {}
            try:
                resolved = sibling_textures(gfx, os.path.dirname(path))
                for mat, links in gfx.material_texture_slots().items():
                    names[mat] = ", ".join("%s%s" % (resolved.get(r, ("?",))[0], "" if role == "BASE_COLOR" else " (%s)" % role.lower())
                                           for r, role in links) or "no texture"
            except Exception:
                pass
            _gfx_cache.clear()
            _gfx_cache[key] = (gfx, names)
        return _gfx_cache[key]

    def _is_custom_mesh(ob):
        return ob is not None and ob.type == "MESH" and "gr_source" not in ob

    def _custom_source(ob):
        arm = ob.find_armature() if ob is not None and ob.type == "MESH" else None
        return arm, (arm.get("gr_model_source") if arm is not None else None)

    _target_items_cache = []

    def _target_material_items(self, context):
        ob = context.active_object
        arm, src = _custom_source(ob)
        items = [("AUTO", "Auto (slot order)", "Use the game's materials in order")]
        loaded = _source_gfx(src) if src else None
        if loaded:
            gfx, names = loaded
            seen = []
            for m in gfx.find_meshes():
                for mat in m.submesh_materials:
                    if mat is not None and mat not in seen:
                        seen.append(mat)
            for mat in seen:
                items.append((str(mat), "material %d: %s" % (mat, names.get(mat, "")), "Game material record %d" % mat))
        _target_items_cache[:] = items              # Blender needs the strings kept alive
        return _target_items_cache

    def _target_get(self):
        """Game material dropdown: the choice is stored as the material number (gr_target_id), so
        it means the same material whatever list the dropdown shows. Older files stored the
        position in the list, which pointed at another material once the list changed (kit01 ->
        kit02); that position is still read when no number was stored yet."""
        items = _target_material_items(self, bpy.context)
        want = self.get("gr_target_id")
        if want is None:
            old = self.get("gr_target_material")
            return old if isinstance(old, int) and 0 <= old < len(items) else 0
        return next((i for i, it in enumerate(items) if it[0] == want), 0)

    def _target_set(self, value):
        items = _target_material_items(self, bpy.context)
        self["gr_target_id"] = items[value][0] if 0 <= value < len(items) else "AUTO"

    def material_target(mat):
        """'AUTO' or the game material number a Blender material is set to."""
        if mat is None:
            return "AUTO"
        want = mat.get("gr_target_id")
        return str(want) if want is not None else mat.gr_target_material

    def _main_meshes(meshes):
        """LOD level -> index of its main (largest skinned) mesh."""
        best = {}
        for i, m in enumerate(meshes):
            if m.node_chunk_index is None:
                continue
            if m.lod not in best or (m.skin is not None, m.nverts) > (meshes[best[m.lod]].skin is not None, meshes[best[m.lod]].nverts):
                best[m.lod] = i
        return best

    def _image_into(socket, depth=0):
        """Image node feeding a socket (through mix / normal-map / separate nodes)."""
        if socket is None or depth > 6:
            return None
        for link in socket.links:
            node = link.from_node
            if node.type == "TEX_IMAGE" and node.image is not None:
                return node
            for inp in node.inputs:
                found = _image_into(inp, depth + 1)
                if found is not None:
                    return found
        return None

    def _material_images(mat):
        """(base colour image, normal map image) of a Blender material."""
        if mat is None or not mat.use_nodes:
            return None, None
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        base = _image_into(bsdf.inputs.get("Base Color")) if bsdf else None
        normal = None
        for n in nt.nodes:
            if n.type == "NORMAL_MAP":
                normal = _image_into(n.inputs.get("Color"))
                if normal is not None:
                    break
        imgs = [n for n in nt.nodes if n.type == "TEX_IMAGE" and n.image is not None]
        if base is None:
            base = next((n for n in imgs if n is not normal and "nml" not in n.image.name.lower()
                         and "norm" not in n.image.name.lower()), None)
        if normal is None:
            normal = next((n for n in imgs if n is not base and ("nml" in n.image.name.lower() or "norm" in n.image.name.lower())), None)
        return (base.image if base else None), (normal.image if normal else None)

    def _normal_mapped(socket, depth=0):
        """Does this vector input come from normals / reflection (a sphere or environment map)?"""
        if socket is None or depth > 6:
            return False
        for link in socket.links:
            node, out = link.from_node, link.from_socket.name
            if node.type in ("NEW_GEOMETRY", "TEX_COORD") and out in ("Normal", "Reflection", "Incoming", "True Normal"):
                return True
            if any(_normal_mapped(inp, depth + 1) for inp in node.inputs):
                return True
        return False

    def _material_reflection(mat):
        """Reflection image of a Blender material: an image (not the base colour or normal map)
        looked up by normal or reflection coordinates, e.g. a sphere map mixed over the base
        colour. It goes into the game material's reflection slot (Kat's eyes have one)."""
        if mat is None or not mat.use_nodes:
            return None
        base, nrm = _material_images(mat)
        for n in mat.node_tree.nodes:
            if n.type == "TEX_IMAGE" and n.image is not None and n.image not in (base, nrm) \
                    and _normal_mapped(n.inputs.get("Vector")):
                return n.image
        return None

    def gather_custom_mesh(objs, arm):
        """Selected Blender meshes -> one triangle soup in armature space with split vertices.

        Returns dict(pos, nrm, uv (Blender V-up), color or None, groups: per vertex [(name, w)],
        tris (T, 3), tri_slot (T,) material slot, slot_materials [Material])."""
        inv_arm = arm.matrix_world.inverted()
        all_pos, all_nrm, all_uv, all_col, all_groups, all_tris, all_slot = [], [], [], [], [], [], []
        slot_materials, base = [], 0
        for ob in objs:
            me = ob.data
            me.calc_loop_triangles()
            nt = len(me.loop_triangles)
            if not nt:
                continue
            M = inv_arm @ ob.matrix_world
            M3 = np.array(M.to_3x3(), np.float64)
            co = np.empty(len(me.vertices) * 3, np.float32)
            me.vertices.foreach_get("co", co)
            vpos = co.reshape(-1, 3).astype(np.float64) @ M3.T + np.array(M.translation)
            tl = np.empty(nt * 3, np.int32)
            me.loop_triangles.foreach_get("loops", tl)
            tp = np.empty(nt, np.int32)
            me.loop_triangles.foreach_get("polygon_index", tp)
            lv = np.empty(len(me.loops), np.int32)
            me.loops.foreach_get("vertex_index", lv)
            cn = _corner_normals(me) @ np.linalg.inv(M3)
            cn /= np.maximum(np.linalg.norm(cn, axis=1, keepdims=True), 1e-12)
            if me.uv_layers:
                layer = me.uv_layers.active or me.uv_layers[0]
                uv = np.empty(len(me.loops) * 2, np.float32)
                layer.data.foreach_get("uv", uv)
                uv = uv.reshape(-1, 2).astype(np.float64)
            else:
                uv = np.zeros((len(me.loops), 2))
            col = None
            attrs = getattr(me, "color_attributes", None)
            if attrs:
                a = attrs.active_color or attrs[0]
                raw = np.empty(len(a.data) * 4, np.float32)
                a.data.foreach_get("color", raw)
                raw = raw.reshape(-1, 4)
                col = raw[lv] if a.domain == "POINT" else raw
            pmat = np.empty(len(me.polygons), np.int32)
            me.polygons.foreach_get("material_index", pmat)
            # material slots of this object -> shared slot list
            slot_map = []
            for s in ob.material_slots:
                if s.material not in slot_materials:
                    slot_materials.append(s.material)
                slot_map.append(slot_materials.index(s.material))
            if not slot_map:
                slot_materials.append(None)
                slot_map = [len(slot_materials) - 1]
            # split vertices by (vertex, uv, normal): the game stores one of each per vertex
            loops = tl
            key = np.column_stack([lv[loops], np.rint(uv[loops] * 1e5), np.rint(cn[loops] * 1e3)])
            uniq, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
            corner = loops[first]
            names = {vg.index: vg.name for vg in ob.vertex_groups}
            vgroups = [[(names[gr.group], gr.weight) for gr in v.groups if gr.weight > 0 and gr.group in names] for v in me.vertices]
            all_pos.append(vpos[lv[corner]])
            all_nrm.append(cn[corner])
            all_uv.append(uv[corner])
            all_col.append(col[corner] if col is not None else np.ones((len(corner), 4)))
            all_groups += [vgroups[v] for v in lv[corner]]
            all_tris.append(inverse.reshape(-1, 3) + base)
            all_slot.append(np.array([slot_map[min(int(pmat[p]), len(slot_map) - 1)] for p in tp], np.int32))
            base += len(corner)
        if not all_pos:
            raise GfxError("the selected meshes have no faces")
        return {"pos": np.concatenate(all_pos), "nrm": np.concatenate(all_nrm), "uv": np.concatenate(all_uv),
                "color": np.concatenate(all_col), "groups": all_groups, "tris": np.concatenate(all_tris),
                "tri_slot": np.concatenate(all_slot), "slot_materials": slot_materials}

    def _skin_rows(arm, groups, palette, new_nodes=None):
        """SKIN_DTYPE rows for a palette; bones outside it fall back to their nearest ancestor in it.
        new_nodes: {bone name: node} for bones made in Blender (assign_new_bones)."""
        node_to_k = {n: k for k, n in enumerate(palette)}
        new_nodes = new_nodes or {}
        bone_k, missing = {}, set()
        for b in arm.data.bones:
            cur, k = b, None
            while cur is not None and k is None:
                node = new_nodes.get(cur.name, int(cur["gr_node"]) if "gr_node" in cur else None)
                k = node_to_k.get(node) if node is not None else None
                cur = cur.parent
            bone_k[b.name] = k
        fallback = 0
        root = arm.data.bones.get("bn_root") or arm.data.bones.get("bn_pelvis")
        if root is not None and bone_k.get(root.name) is not None:
            fallback = bone_k[root.name]
        rows = np.zeros(len(groups), SKIN_DTYPE)
        unweighted = 0
        for i, infl in enumerate(groups):
            acc = {}
            for name, w in infl:
                k = bone_k.get(name)
                if k is None:
                    missing.add(name)
                    continue
                acc[k] = acc.get(k, 0.0) + w
            top = sorted(acc.items(), key=lambda kv: -kv[1])[:4]
            tot = sum(w for _, w in top)
            if tot <= 0:
                top, tot = [(fallback, 1.0)], 1.0
                unweighted += 1
            for j, (k, w) in enumerate(top):
                rows["w"][i, j] = w / tot
                rows["i"][i, j] = k
        return rows, missing, unweighted

    _animated_cache = {}

    def animated_samplers(context, source):
        """Hashes of the sampler records that material animations (eaf/*.mskel) drive. Kat's
        face samplers get her expression sheets (kit01_face_02..21) written into them at run
        time, so nothing custom may sit on a material that uses one. Only the animations of
        the model's own family count (plus kit01's for Kat's outfits, which play her
        animations): sampler hashes repeat across characters (hyo01's animations name a
        kit08 body sampler)."""
        eaf = os.path.join(_game_root(context), "eaf")
        family = os.path.basename(source).split("_")[0].lower()
        prefixes = (family + "_",) + (("kit01_",) if family.startswith("kit") else ())
        key = (eaf, prefixes)
        if key in _animated_cache:
            return _animated_cache[key]
        out = set()
        try:
            names = [n for n in os.listdir(eaf) if n.endswith(".mskel") and n.lower().startswith(prefixes)]
        except OSError:
            names = []
        for n in names:
            try:
                with open(os.path.join(eaf, n), "rb") as f:
                    d = f.read()
            except OSError:
                continue
            i = d.find(b"10TG")
            if i >= 0:
                out.update(struct.unpack_from("<%dI" % ((len(d) - i) // 4), d, i))
        out.discard(0)
        _animated_cache[key] = out
        return out

    _expr_cache = {}

    def face_expression_textures(context, source):
        """Texture names (kit01_face_01 ... kit01_face_21) that the model family's material
        animations put into its face material: the game's expression sheets. The animations
        name them by file hash, so files with these names change every model that plays them."""
        root = _game_root(context)
        family = os.path.basename(source).split("_")[0].lower()
        prefixes = (family,) + (("kit01",) if family.startswith("kit") else ())
        key = (root, prefixes)
        if key not in _expr_cache:
            hashes = animated_samplers(context, source)        # every word of the 10TG sections
            pattern = re.compile(r"^(%s)_face_\d+$" % "|".join(prefixes))
            try:
                names = os.listdir(os.path.join(root, "tex"))
            except OSError:
                names = []
            _expr_cache[key] = sorted(b for b in (os.path.splitext(n)[0].lower() for n in names)
                                      if pattern.match(b) and fnv1a(b) in hashes)
        return _expr_cache[key]

    def _material_info(gfx, animated):
        """material -> {"base": (sampler, ref), "normal": (sampler, ref) or None,
        "reflection": (sampler, ref) or None, "animated": bool}"""
        info = {}
        for mat, slots in gfx.material_samplers().items():
            roles = gfx.SLOT_ROLES.get(gfx.chunks[mat].size, ("BASE_COLOR",))
            entry = {"base": None, "normal": None, "reflection": None, "animated": False}
            for i, (_off, samp, ref, _const) in enumerate(slots):
                role = roles[i] if i < len(roles) else None
                key = {"BASE_COLOR": "base", "NORMAL": "normal", "REFLECTION": "reflection"}.get(role)
                if key:
                    entry[key] = (samp, ref)
                if role == "BASE_COLOR" and gfx.chunks[samp].hash in animated:
                    entry["animated"] = True
            info[mat] = entry
        return info

    _MATERIAL_WORDS = ("face", "body", "hair", "eye", "head", "skin", "cloth", "inner", "scarf", "hand", "leg", "arm", "shoe")

    def auto_material_targets(gfx, src, order, materials, info, report=None):
        """Game material whose look each Blender material takes: its own setting, else a free,
        non-animated game material - one with a normal-map slot when the material has a normal
        map and one without otherwise, preferring shared texture-name words (body -> body).
        Materials set to play face expressions get an animated face material. A game material
        may come up more than once: build_custom_model gives each repeat a copy of its own."""
        report = report or (lambda level, msg: None)
        names = (_source_gfx(src) or (None, {}))[1]
        usable = [g for g in order if not info.get(g, {}).get("animated")]
        faces = [g for g in order if info.get(g, {}).get("animated")]
        out, used = [], set()
        for k, mat in enumerate(materials):
            t = material_target(mat)
            if t != "AUTO" and int(t) not in order:
                report("WARNING", "%s is set to game material %s, which %s doesn't have; picked automatically"
                       % (mat.name, t, os.path.basename(src)))
                t = "AUTO"
            if mat is not None and mat.gr_face_anim:
                pick = int(t) if t != "AUTO" and int(t) in faces and int(t) not in used else \
                    next((g for g in faces if g not in used), faces[0] if faces else None)
                if pick is not None:
                    out.append(pick)
                    used.add(pick)
                    continue
                report("WARNING", "the source model has no animated face material; %s won't play expressions" % mat.name)
            if t != "AUTO":
                out.append(int(t))
                used.add(int(t))
                continue
            base, nrm = _material_images(mat) if mat is not None else (None, None)
            words = set()
            for text in ((mat.name if mat else ""), base.name if base else ""):
                words |= {w for w in _MATERIAL_WORDS if w in text.lower()}

            def score(g):
                has_n = info.get(g, {}).get("normal") is not None
                return ((nrm is not None) == has_n,
                        bool(words & {w for w in _MATERIAL_WORDS if w in names.get(g, "").lower()}),
                        -order.index(g))
            free = [g for g in usable if g not in used] or usable or order
            pick = max(free, key=score)
            used.add(pick)
            out.append(pick)
        return out

    def _set_sampler(gfx, samp, ref, const=None):
        """Point a type-9 sampler at a type-17 texture link (None = no texture, use const)."""
        base = gfx.data_base + gfx.chunks[samp].off
        struct.pack_into("<I", gfx.data, base, (ref + 1) if ref is not None else 0)
        if const is not None:
            struct.pack_into("<I", gfx.data, base + 4, const)

    def build_custom_model(context, objs, arm, out_name, lods="ALL", hide_others=True, textures=True,
                           fmt="AUTO", report=None, inner=True, matte=True, cutout=True, quality="COMPRESSED",
                           gravity_look=True):
        """Build <mod>/gfx/<out_name>.gfx (+ textures). Returns (bytes, stats); the caller writes
        it under one or more names."""
        report = report or (lambda level, msg: None)
        src = arm.get("gr_model_source")
        if not src or not os.path.isfile(src):
            raise GfxError("the armature has no source model (import a game model and parent your mesh to its armature)")
        with open(src, "rb") as f:
            gfx = GfxFile(f.read(), src)
        meshes = gfx.find_meshes()
        main = _main_meshes(meshes)
        if not main:
            raise GfxError("%s has no replaceable meshes" % os.path.basename(src))
        levels = sorted(main)
        targets = [main[l] for l in (levels if lods == "ALL" else levels[:1])]
        scale, z_up = float(arm.get("gr_scale", 1.0)), bool(arm.get("gr_zup", True))
        data = gather_custom_mesh(objs, arm)
        sheet = face_sheet(context, data, src, out_name, report) if textures else None
        sheet_mats = {data["slot_materials"][k].name for k in sheet["slots"]} if sheet else set()

        def mat_images(mat):
            if mat is not None and mat.name in sheet_mats:
                return sheet["base"], None
            return _material_images(mat)
        P = _from_blender(data["pos"], scale, z_up)
        N = _from_blender(data["nrm"], 1.0, z_up)
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
        UV = data["uv"].copy()
        UV[:, 1] = 1.0 - UV[:, 1]
        tris = data["tris"]
        if len(P) > MESH_MAX_VERTICES:
            raise GfxError("%d vertices after splitting UV seams; the game allows %d per mesh - decimate or split the mesh"
                           % (len(P), MESH_MAX_VERTICES))
        animated = animated_samplers(context, src)
        info = _material_info(gfx, animated)
        order = [g for g in meshes[targets[0]].submesh_materials if g is not None]
        slot_target = auto_material_targets(gfx, src, order, data["slot_materials"], info, report)

        if not gravity_look:
            # gravity-form models (kit08, kit10...) draw every material with the gravity-shift
            # look (flag 4); without it they draw like the normal-form model
            for g in set(slot_target):
                off = gfx.data_base + gfx.chunks[g].off
                struct.pack_into("<I", gfx.data, off, struct.unpack_from("<I", gfx.data, off)[0] & ~4)

        def flags_of(g):
            return struct.unpack_from("<I", gfx.data, gfx.data_base + gfx.chunks[g].off)[0]

        def label(k):
            mat = data["slot_materials"][k]
            return mat.name if mat is not None else "slot %d" % k

        # Every Blender material draws with a game material of its own. One the source model
        # has is used as is the first time; a repeat (or a material landing on Kat's animated
        # face without asking for expressions) gets a new copy of it, with its own samplers
        # and texture links, added to every mesh it's drawn in (extend_model).
        new_mats, copy_of_slot, seen = [], {}, set()
        for k, g in enumerate(slot_target):
            mat = data["slot_materials"][k]
            face = mat is not None and mat.gr_face_anim and info.get(g, {}).get("animated")
            if g in seen or (info.get(g, {}).get("animated") and not face):
                copy_of_slot[k] = len(new_mats)
                new_mats.append((g, flags_of(g)))
                report("INFO", "%s gets its own copy of game material %d" % (label(k), g))
            seen.add(g)
        # Gravity-form materials (flag 4, kit08) ignore alpha test: every retail one is opaque.
        # Triangles with see-through texels (hair cards, eyelashes) move to a copy with alpha
        # test and no gravity flag; the rest keeps the gravity look.
        split_flags = {}                                    # slot -> flags its material ends up with
        cutout_regions = {}                                 # image -> triangles that alpha-test it
        if cutout and textures:
            for k in range(len(slot_target)):
                mat = data["slot_materials"][k]
                base_img, _n = mat_images(mat) if mat is not None else (None, None)
                flags = flags_of(slot_target[k])
                if base_img is None or not (flags & 4) or not image_has_cutout(base_img):
                    continue
                sel = np.flatnonzero(data["tri_slot"] == k)
                holes = triangle_cutout(base_img, data["uv"], data["tris"][sel])
                if not holes.any():
                    continue
                extra = len(slot_target)
                slot_target.append(slot_target[k])
                data["slot_materials"].append(mat)
                data["tri_slot"] = data["tri_slot"].copy()
                data["tri_slot"][sel[holes]] = extra
                copy_of_slot[extra] = len(new_mats)
                new_mats.append((slot_target[k], (flags & ~4) | 1))
                split_flags[extra] = (flags & ~4) | 1
                split_flags[k] = flags                      # stays opaque, keeps the gravity look
                cutout_regions.setdefault(base_img.name, []).append(data["tris"][sel[holes]])
                report("INFO", "%d see-through triangles of %s use a copy of material %d (alpha test, no gravity flag)"
                       % (int(holes.sum()), mat.name, slot_target[k]))
        # texture links: one per image, whatever the source model has spare
        need_links = 0
        if textures:
            keys = set()
            for mat in data["slot_materials"]:
                base_img, nrm_img = mat_images(mat)
                keys |= {(i.name, r) for i, r in ((base_img, 0), (nrm_img, 1), (_material_reflection(mat), 2))
                         if i is not None}
            need_links = len(keys)
        draws = []
        for mi in targets:
            have = set(meshes[mi].submesh_materials)
            refs = []
            for k in range(len(slot_target)):
                ref = ("new", copy_of_slot[k]) if k in copy_of_slot else slot_target[k]
                if ref not in refs and (isinstance(ref, tuple) or ref not in have):
                    refs.append(ref)
            draws += [(mi, ref) for ref in refs]
        if new_mats or draws or need_links:
            gfx, made, _links = extend_model(gfx, new_mats, draws, need_links)
            for k, j in copy_of_slot.items():
                slot_target[k] = made[j]
            meshes = gfx.find_meshes()
            info = _material_info(gfx, animated)
        used_bones = {name for infl in data["groups"] for name, w in infl if w > 0}
        bone_alias, spare_idx, unskinned = assign_new_bones(context, arm, used_bones, meshes[targets[0]].palette)
        new_nodes = {}
        if bone_alias:
            gfx, new_nodes = write_new_bones(gfx, arm, bone_alias)
            meshes = gfx.find_meshes()
            report("INFO", "%d new bone(s) take the places of bones in %d unused physics chain(s)" % (len(bone_alias), len(spare_idx)))
            if unskinned:
                report("WARNING", "no skin slot left for %s: their vertices follow the parent bone" % ", ".join(unskinned[:4]))
        stats = {"vertices": len(P), "triangles": len(tris), "meshes": [], "hidden": 0, "textures": 0,
                 "inner": 0, "materials": list(slot_target), "new_materials": len(new_mats)}
        reps = {}

        def skin_for(m):
            if m.skin is None:
                return None
            rows, missing, unweighted = _skin_rows(arm, data["groups"], m.palette or [], new_nodes)
            if missing:
                report("WARNING", "vertex groups without a matching bone were ignored: %s" % ", ".join(sorted(missing)[:5]))
            if unweighted:
                report("WARNING", "%d vertices had no weights; they follow the root bone" % unweighted)
            return rows.tobytes()

        for mi in targets:
            m = meshes[mi]
            subs = [[] for _ in m.ibs]
            for k, target in enumerate(slot_target):
                sel = tris[data["tri_slot"] == k]
                if not len(sel):
                    continue
                if target in m.submesh_materials:
                    subs[m.submesh_materials.index(target)].append(sel)
                else:
                    subs[0].append(sel)
                    report("WARNING", "mesh %d has no material %d; slot %d uses its first material" % (mi, target, k))
            subs = [np.concatenate(s) if s else np.zeros((0, 3), np.int64) for s in subs]
            tan = bit = None
            if "tan" in gfx._dtype(m).names:
                tan, bit = compute_tangents(P, N, UV, tris)
            vb = encode_vertices(gfx, m, P, N, UV, tan, bit, data["color"])
            reps[mi] = {"vertices": vb, "triangles": subs, "skin": skin_for(m), "bounds": (P.min(0), P.max(0))}
            stats["meshes"].append(mi)

        # the source's other meshes: an inner shell (kit08's gravity-shift "inner" body) is
        # rebuilt from your mesh, 5 mm inside it like Kat's; anything else is emptied
        names = (_source_gfx(src) or (None, {}))[1]
        inner_meshes = []
        for mi, m in enumerate(meshes):
            if mi in reps or m.node_chunk_index is None:
                continue
            is_inner = any("inner" in names.get(g, "") for g in m.submesh_materials if g is not None)
            if inner and is_inner and (lods == "ALL" or m.lod == levels[0]):
                shell = P - N * 0.005          # game units (metres)
                subs = [tris] + [np.zeros((0, 3), np.int64)] * (len(m.ibs) - 1)
                vb = encode_vertices(gfx, m, shell, N, UV)
                reps[mi] = {"vertices": vb, "triangles": subs, "skin": skin_for(m), "bounds": (shell.min(0), shell.max(0))}
                stats["inner"] += 1
                inner_meshes.append(mi)
            elif hide_others:
                one = encode_vertices(gfx, m, np.zeros((1, 3)), np.array([[0.0, 1.0, 0.0]]), np.zeros((1, 2)),
                                      np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 0.0, 1.0]]))
                skin = None
                if m.skin is not None:
                    row = np.zeros(1, SKIN_DTYPE)
                    row["w"][0, 0] = 1.0
                    skin = row.tobytes()
                reps[mi] = {"vertices": one, "triangles": [np.zeros((0, 3), np.int64)] * len(m.ibs), "skin": skin,
                            "bounds": (np.zeros(3), np.zeros(3))}
                stats["hidden"] += 1

        if textures:
            # Each used game material gets texture links of its own: links shared with another
            # used material, or with Kat's animated face, are swapped for free links (old face /
            # reflection links nothing draws any more), so no two of your materials fight over one.
            used = set(slot_target)
            kept = {g for mi in inner_meshes for g in meshes[mi].submesh_materials if g is not None}
            taken = set()
            for g in kept:
                for key in ("base", "normal", "reflection"):
                    if info.get(g, {}).get(key) and info[g][key][1] is not None:
                        taken.add(info[g][key][1])
            free = [r for r in sorted(gfx.ext_ref_entries) if r not in taken and
                    not any(info.get(g, {}).get(key) and info[g][key][1] == r
                            for g in used for key in ("base", "normal"))]
            # links of materials nothing draws are free too, animated face links first
            free.sort(key=lambda r: not any(info[g]["animated"] and info[g]["base"] and info[g]["base"][1] == r for g in info))
            owner, written = {}, {}

            def bind(samp, ref, img, role):
                key = (img.name, role)
                have = next((r for r, k in owner.items() if k == key), None)
                if have is not None and ref != have:
                    _set_sampler(gfx, samp, have)           # same image already has a link: share it
                    return
                if ref is None or (ref in owner and owner[ref] != key):
                    if not free:
                        if role == "NORMAL":                 # someone else's normal map would be worse
                            _set_sampler(gfx, samp, None, FLAT_NORMAL_CONST)
                            report("INFO", "no free texture link for %s; that material uses a flat normal" % img.name)
                        else:
                            report("WARNING", "no free texture link for %s; it shares one with another material" % img.name)
                        return
                    ref = free.pop(0)
                    _set_sampler(gfx, samp, ref)
                owner[ref] = key
                if key not in written:
                    tex_name = "%s_%s" % (out_name, re.sub(r"[^a-z0-9]+", "_", os.path.splitext(img.name)[0].lower()).strip("_"))
                    cut = role == "BASE_COLOR" and img.name in cutout_images
                    use_fmt = fmt
                    if role == "BASE_COLOR" and quality == "HIGH":
                        use_fmt = "RGBA8"                    # exact colours, 4 bytes per texel
                    region = None
                    if cut and img.name in cutout_regions:
                        region = uv_region(_image_rgba(img).shape[:2], data["uv"], np.concatenate(cutout_regions[img.name]))
                    _path, tinfo = write_game_texture(context, img, tex_name, use_fmt, True, normal_map=(role == "NORMAL"),
                                                      matte=matte and role == "BASE_COLOR" and not cut, cutout=cut,
                                                      cutout_region=region)
                    written[key] = (tinfo["file_hash"], tinfo["entry_hash"], tex_name)
                    stats["textures"] += 1
                    stats.setdefault("texture_names", []).append(tex_name)
                fh, eh, _n = written[key]
                patch_texture_ref(gfx, ref, fh, eh)

            # materials whose base image has holes (hair cards, eyelashes) become cut-out materials
            cutout_images = set()
            if cutout:
                for k, (mat, target) in enumerate(zip(data["slot_materials"], slot_target)):
                    base_img, _n = mat_images(mat)
                    if base_img is not None and image_has_cutout(base_img):
                        cutout_images.add(base_img.name)
                        if k in split_flags:
                            if split_flags[k] & 1:
                                stats.setdefault("cutout", []).append(target)
                        else:
                            make_cutout_material(gfx, target)
                            stats.setdefault("cutout", []).append(target)
            for mat, target in zip(data["slot_materials"], slot_target):
                ti = info.get(target)
                if ti is None:
                    continue
                base_img, nrm_img = mat_images(mat)
                if base_img is not None and ti["base"]:
                    bind(ti["base"][0], ti["base"][1], base_img, "BASE_COLOR")
                elif base_img is None:
                    report("WARNING", "%s has no base colour image" % (mat.name if mat else "a material"))
                if ti["normal"]:
                    if nrm_img is not None:
                        bind(ti["normal"][0], ti["normal"][1], nrm_img, "NORMAL")
                    else:
                        _set_sampler(gfx, ti["normal"][0], None, FLAT_NORMAL_CONST)   # flat, not Kat's map
                ref_img = _material_reflection(mat)
                if ti["reflection"]:
                    if ref_img is not None:
                        bind(ti["reflection"][0], ti["reflection"][1], ref_img, "REFLECTION")
                    else:
                        _set_sampler(gfx, ti["reflection"][0], None, 0)              # not Kat's eye shine
                elif ref_img is not None:
                    report("WARNING", "%s has a reflection image (%s) but game material %d has no reflection slot; "
                           "pick one that has (Kat's eyes, 220)" % (mat.name, ref_img.name, target))
            sheet_done = False
            for mat, target in zip(data["slot_materials"], slot_target):
                if mat is not None and mat.gr_face_anim and info.get(target, {}).get("animated"):
                    base_img, _n = mat_images(mat)
                    if base_img is None or (mat.name in sheet_mats and sheet_done):
                        continue
                    written_names = write_expression_textures(context, mat, src, base_img, fmt, quality, matte,
                                                              base_img.name in cutout_images,
                                                              cutout_regions.get(base_img.name), data["uv"], report,
                                                              images=sheet["expr"] if mat.name in sheet_mats else None)
                    sheet_done = sheet_done or mat.name in sheet_mats
                    stats["textures"] += len(written_names)
                    stats.setdefault("texture_names", []).extend(written_names)
        stats["moved_bones"] = sync_moved_bones(gfx, arm, skip=set(new_nodes.values()))
        stats["new_bones"] = len(new_nodes)
        stats["bone_alias"] = bone_alias
        if stats["moved_bones"]:
            report("INFO", "%d moved bone(s): new rest pose written into the model" % stats["moved_bones"])
        data_out = with_texture_list(replace_meshes(gfx, reps), stats.get("texture_names", []))
        GfxFile(bytes(data_out)).find_meshes()                 # must read back
        return data_out, stats

    FLAT_NORMAL_CONST = 0xFF7F7F00

    def sync_moved_bones(gfx, arm, tol=1e-4, skip=()):
        """Bones whose rest pose you changed in Blender (skirt bones fitted to a long dress...)
        get it in the model too: their node TRS records and their inverse-bind matrices in every
        skin palette, so your mesh (written in that rest pose) skins without offsets. The .skel
        written next to the model carries the same pose. Returns the number of bones."""
        moved = {}
        for b in arm.data.bones:
            if "gr_node" not in b:
                continue
            W0 = _bone_import_world(arm, b)
            if W0 is not None and int(b["gr_node"]) not in skip and np.abs(_bone_game_world(arm, b) - W0).max() > tol:
                moved[int(b["gr_node"])] = b
        for node, b in moved.items():
            c = gfx.chunks[node] if 0 <= node < len(gfx.chunks) else None
            if c is None or c.type != 2 or c.size < 44:
                continue
            rec = local_trs_from_worlds(_bone_game_world(arm, b),
                                        _bone_game_world(arm, b.parent) if b.parent is not None else None)
            struct.pack_into("<11f", gfx.data, gfx.data_base + c.off, rec[4], rec[5], rec[6], 1.0,
                             rec[0], rec[1], rec[2], rec[3], rec[8], rec[9], rec[10])
        if moved:
            for m in gfx.find_meshes():
                if m.ibm is None or not m.palette:
                    continue
                for k, node in enumerate(m.palette[:m.ibm.size // 64]):
                    if node in moved:
                        inv = np.linalg.inv(_bone_game_world(arm, moved[node])).astype("<f4")
                        gfx.data[m.ibm.off + 64 * k:m.ibm.off + 64 * (k + 1)] = inv.tobytes()
        return len(moved)

    def _image_from_rgba(name, rgba):
        """A Blender image holding these 8-bit RGBA pixels (top row first)."""
        h, w = rgba.shape[:2]
        img = bpy.data.images.get(name)
        if img is not None and tuple(img.size) != (w, h):
            bpy.data.images.remove(img)
            img = None
        if img is None:
            img = bpy.data.images.new(name, w, h, alpha=True)
        img.alpha_mode = "STRAIGHT"
        img.pixels.foreach_set((np.flipud(rgba).astype(np.float32) / 255.0).ravel())
        return img

    def _pow2_ceil(n):
        p = 1
        while p < n:
            p *= 2
        return p

    def face_sheet(context, data, src, out_name, report):
        """Kat's eyes and mouth are two animated materials that both take their texture from the
        same expression files (kit01_face_01..21): her eyes and mouth share one sheet. Your face
        materials with separate images get one too: their images side by side (a few texels of
        edge padding between them), their UVs moved into their part, one sheet per expression
        built from each material's image for it. Changes data in place and returns
        {"base": image, "expr": {texture name: image}, "slots": [slot]} or None."""
        mats = data["slot_materials"]
        slots = [k for k, m in enumerate(mats) if m is not None and m.gr_face_anim and _material_images(m)[0] is not None]
        if len(slots) < 2:
            return None
        names = face_expression_textures(context, src)
        gap = 4
        bases = {k: _image_rgba(_material_images(mats[k])[0]) for k in slots}
        x, regions = 0, {}
        for k in slots:
            h, w = bases[k].shape[:2]
            regions[k] = (x, 0, w, h)
            x += w + gap
        W, H = _pow2_ceil(x - gap), _pow2_ceil(max(r[3] for r in regions.values()))

        def compose(pick):
            sheet = np.zeros((H, W, 4), np.uint8)
            for k in slots:
                x0, y0, w, h = regions[k]
                px = pick(k)
                if px.shape[:2] != (h, w):
                    px = resize_rgba(px, w, h)
                sheet[y0:y0 + h, x0:x0 + w] = px
                sheet[y0 + h:, x0:x0 + w] = px[-1:]                    # pad down
                right = min(W, x0 + w + gap // 2)
                sheet[:, x0 + w:right] = sheet[:, x0 + w - 1:x0 + w]   # pad right
                if x0:
                    sheet[:, max(0, x0 - gap // 2):x0] = sheet[:, x0:x0 + 1]
            last = max(r[0] + r[2] for r in regions.values()) + gap // 2
            if last < W:
                sheet[:, last:] = sheet[:, last - 1:last]
            return sheet

        base = _image_from_rgba("%s_face_sheet" % out_name, compose(lambda k: bases[k]))
        chosen = {k: {e.name: e.image for e in mats[k].gr_expressions if e.image is not None} for k in slots}
        expr, cache = {}, {}
        for n in names:
            key = tuple(chosen[k][n].name if n in chosen[k] else None for k in slots)
            if not any(key):
                expr[n] = base
                continue
            if key not in cache:
                cache[key] = _image_from_rgba("%s_face_sheet_%d" % (out_name, len(cache) + 1),
                                              compose(lambda k: _image_rgba(chosen[k][n]) if n in chosen[k] else bases[k]))
            expr[n] = cache[key]
        # UVs into each part; vertices shared with other materials get their own copy first
        tris, tri_slot = data["tris"], data["tri_slot"]
        for k in slots:
            mine = tri_slot == k
            used_here = np.unique(tris[mine])
            used_else = np.unique(tris[~mine])
            shared = np.intersect1d(used_here, used_else)
            if len(shared):
                base_n = len(data["pos"])
                remap = np.arange(base_n + 0)
                remap = {int(v): base_n + i for i, v in enumerate(shared)}
                for key in ("pos", "nrm", "uv", "color"):
                    data[key] = np.concatenate([data[key], data[key][shared]])
                data["groups"] = data["groups"] + [data["groups"][int(v)] for v in shared]
                sub = tris[mine]
                tris[mine] = np.vectorize(lambda v: remap.get(int(v), v))(sub) if sub.size else sub
                used_here = np.unique(tris[mine])
            x0, y0, w, h = regions[k]
            uv = data["uv"][used_here]
            u = np.clip(uv[:, 0], 0.0, 1.0)
            v = np.clip(uv[:, 1], 0.0, 1.0)                           # Blender: V up
            data["uv"][used_here, 0] = (x0 + u * w) / W
            data["uv"][used_here, 1] = 1.0 - (y0 + (1.0 - v) * h) / H
        data["tris"] = tris
        report("INFO", "%d face materials share one %dx%d expression sheet (%s)" % (
            len(slots), W, H, ", ".join(mats[k].name for k in slots)))
        return {"base": base, "expr": expr, "slots": slots}

    def write_expression_textures(context, mat, src, base_img, fmt, quality, matte, cut, region_tris, uv, report,
                                  images=None):
        """tex/<family>_face_NN.gfx for every expression sheet the game's animations swap into
        the face material: the image set for it on the material, else the base colour image (so
        the face never shows pieces of Kat's). Returns the names written."""
        names = face_expression_textures(context, src)
        if not names:
            report("WARNING", "%s plays face expressions, but the model's animations swap no face textures" % mat.name)
            return []
        chosen = images if images is not None else {e.name: e.image for e in mat.gr_expressions if e.image is not None}
        use_fmt = "RGBA8" if quality == "HIGH" else fmt
        done = {}                                           # image name -> GXT already encoded
        for n in names:
            img = chosen.get(n, base_img)
            if img.name in done:
                entry_hash = None
                retail = os.path.join(_game_root(context), "tex", n + ".gfx")
                if os.path.isfile(retail):
                    with open(retail, "rb") as f:
                        entry_hash = texture_gfx_hashes(f.read(0x40))[1]
                data, _fh, _eh = build_texture_gfx(n, done[img.name], entry_hash)
                _write_file(_mod_path(context, "tex/%s.gfx" % n), data)
                continue
            region = uv_region(_image_rgba(img).shape[:2], uv, np.concatenate(region_tris)) if (cut and region_tris) else None
            path, _info = write_game_texture(context, img, n, use_fmt, True, matte=matte and not cut, cutout=cut,
                                             cutout_region=region)
            with open(path, "rb") as f:
                done[img.name] = GfxFile(f.read()).find_gxt()
        report("INFO", "wrote %d expression textures (%s ... %s); they replace the game's for every model "
               "that plays these animations" % (len(names), names[0], names[-1]))
        return names

    def make_cutout_material(gfx, mat):
        """Switch on alpha test in a material. Word 0 of a material record is a set of flags:
        bit 0 = alpha test (cya01 body: opaque with 2.7% fully transparent pixels; class 0x9 fences,
        flags and leaf cards), bit 2 = gravity-shift look (set in every gravity-form model: kit02,
        kit04, kit08, kit10, kit12, kit15, kit99, cro02). Only bit 0 is added, so the material
        keeps its own shader, shading and gravity-mode behaviour."""
        c = gfx.chunks[mat]
        base = gfx.data_base + c.off
        flags = struct.unpack_from("<I", gfx.data, base)[0]
        struct.pack_into("<I", gfx.data, base, flags | 1)

    def write_custom_model(context, data_out, out_name):
        out = bytearray(data_out)
        set_gfx_name(out, out_name)
        return _write_file(_mod_path(context, "gfx/%s.gfx" % out_name), bytes(out))

    class GR_OT_export_custom(bpy.types.Operator):
        """Build a game model from your own meshes: they replace the source model's meshes
        (every LOD), keep its skeleton, materials and bone palette, and their images become
        game textures"""
        bl_idname = "gravity_rush.export_custom"
        bl_label = "Export Custom Model"

        def execute(self, context):
            s = _settings(context)
            objs = [o for o in context.selected_objects if _is_custom_mesh(o)]
            if not objs and _is_custom_mesh(context.active_object):
                objs = [context.active_object]
            if not objs:
                self.report({"ERROR"}, "select your mesh (parented to an imported armature)")
                return {"CANCELLED"}
            arms = {o.find_armature() for o in objs}
            if None in arms or len(arms) != 1:
                self.report({"ERROR"}, "every selected mesh needs an Armature modifier using the same imported armature")
                return {"CANCELLED"}
            arm = arms.pop()
            name = re.sub(r"[^a-z0-9_]", "", (s.custom_name or "").strip().lower())
            if not name:
                self.report({"ERROR"}, "set a model name, e.g. kit50 (written as gfx/kit50_base.gfx)")
                return {"CANCELLED"}
            out_name = name if name.endswith("_base") else name + "_base"
            msgs = []
            try:
                data_out, stats = build_custom_model(context, objs, arm, out_name, s.custom_lods, s.custom_hide_others,
                                                     s.custom_textures, s.texture_format,
                                                     report=lambda lvl, m: msgs.append((lvl, m)),
                                                     inner=s.custom_inner, matte=s.custom_matte,
                                                     cutout=s.custom_cutout, quality=s.custom_quality,
                                                     gravity_look=s.custom_gravity_look)
                path = write_custom_model(context, data_out, out_name)
                source = os.path.splitext(os.path.basename(arm.get("gr_model_source", "")))[0]
                if s.custom_replace_source and source and source != out_name:
                    write_custom_model(context, data_out, source)
                    path += " and gfx/%s.gfx" % source
            except (GfxError, OSError) as e:
                self.report({"ERROR"}, str(e))
                return {"CANCELLED"}
            for lvl, m in msgs[:6]:
                self.report({lvl}, m)
            extra = ""
            if s.custom_write_skel:
                try:
                    write_skeleton(context, arm, out_name, stats.get("bone_alias"))
                    extra = " + eaf/%s.skel" % out_name
                except (GfxError, OSError) as e:
                    self.report({"WARNING"}, "skeleton not written: %s" % e)
            self.report({"INFO"}, "wrote %s%s: %d vertices, %d triangles into %d mesh(es), %d inner shell(s), %d hidden, "
                        "%d texture(s), game materials %s, cut-out %s"
                        % (path, extra, stats["vertices"], stats["triangles"], len(stats["meshes"]), stats["inner"],
                           stats["hidden"], stats["textures"], stats["materials"], stats.get("cutout", [])))
            return {"FINISHED"}

    def _menu_import(self, context):
        self.layout.operator(IMPORT_OT_gr_gfx.bl_idname, text="Gravity Rush GFX (.gfx)")

    def _menu_export(self, context):
        self.layout.operator(EXPORT_OT_gr_gfx.bl_idname, text="Gravity Rush GFX (vertex data / weights only)")

    _classes = (GRPhysParam, GRPhysNode, GRPhysStrip, GRPhysChain, GRPhysShape, GRPhysColSet, GRPhysOrder, GRPhysics,
                GRExpression, GR_OT_face_expressions,
                GRSettings, GR_UL_chains, GR_UL_nodes, GR_UL_colsets, GR_UL_shapes,
                IMPORT_OT_gr_gfx, EXPORT_OT_gr_gfx, GR_OT_physics_load, GR_OT_physics_save,
                GR_OT_physics_edit_text, GR_OT_physics_apply_text, GR_OT_physics_new, GR_OT_physics_chain_add,
                GR_OT_physics_remove, GR_OT_physics_add_item, GR_OT_physics_param_add, GR_OT_physics_param_remove,
                GR_OT_physics_preview, GR_OT_physics_new_bones, GR_OT_bones_from_mesh, GR_OT_texture_create, GR_OT_keep_bone_lengths, GR_OT_skeleton_export, GR_OT_export_custom, GR_OT_open_import,
                GR_OT_open_export, GR_PT_main, GR_PT_model, GR_PT_textures, GR_PT_physics, GR_PT_skeleton)

    def register():
        for c in _classes:
            bpy.utils.register_class(c)
        bpy.types.Object.gr_physics = PointerProperty(type=GRPhysics)
        bpy.types.Scene.gr_settings = PointerProperty(type=GRSettings)
        bpy.types.Material.gr_target_material = EnumProperty(
            name="Game material", items=_target_material_items, get=_target_get, set=_target_set,
            description="Which material of the source model this material looks like (shader, shine, gravity-form look). "
            "Its textures become yours; several of your materials may pick the same one, each gets a copy")
        bpy.types.Material.gr_face_anim = BoolProperty(
            name="Face expressions", default=False,
            description="Draw with the game's animated face material: the expression animations swap its texture "
            "for <family>_face_NN textures, written from your images (List Expression Textures)")
        bpy.types.Material.gr_expressions = CollectionProperty(type=GRExpression)
        bpy.types.TOPBAR_MT_file_import.append(_menu_import)
        bpy.types.TOPBAR_MT_file_export.append(_menu_export)

    def unregister():
        bpy.types.TOPBAR_MT_file_import.remove(_menu_import)
        bpy.types.TOPBAR_MT_file_export.remove(_menu_export)
        del bpy.types.Object.gr_physics
        del bpy.types.Scene.gr_settings
        del bpy.types.Material.gr_target_material
        del bpy.types.Material.gr_face_anim
        del bpy.types.Material.gr_expressions
        for c in reversed(_classes):
            bpy.utils.unregister_class(c)


if __name__ == "__main__" and bpy is None:
    main(sys.argv[1:])
