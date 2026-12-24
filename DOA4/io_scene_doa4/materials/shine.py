"""The shine the game gives each material, from the file, the .cat and the game's lists."""

import math
import os
import struct

from .game_values import _material_shine
from ..motion.pose import MOT_CHAR_IDS


# The game's material lists (xex 821F0C48 all characters, 821F3108 per character id):
# {shine colour key: (r, g, b, power, diffuse x 4, ambient x 4)}
GAME_SHINE_ALL = {0xFFAFAFAF: (0.69, 0.69, 0.69, 50, 1, 1, 1, 1, 0.6, 0.5, 0.4, 1), 0xFF26267F: (0.5, 0.15, 0.15, 50, 1, 1, 1, 1, 0.6, 0.5, 0.4, 1), 0xFF080B11: (0.067, 0.045, 0.033, 50, 1, 1, 1, 1, 0.2, 0.2, 0.2, 1), 0xFF3030AF: (0.69, 0.19, 0.19, 50, 1, 1, 1, 1, 0.2, 0.2, 0.2, 1), 0xFF19194C: (0.3, 0.1, 0.1, 50, 1, 1, 1, 1, 0.2, 0.2, 0.2, 1), 0xFF30308C: (0.55, 0.19, 0.19, 50, 1, 1, 1, 1, 0.2, 0.2, 0.2, 1)}
GAME_SHINE_CHAR = {
    0: {0x33334D: (0.3, 0.3, 0.3, 3, 0.6, 0.6, 0.6, 1, 0.6, 0.7, 0.7, 1), 0x4D5966: (0.4, 0.35, 0.3, 50, 0.6, 0.6, 0.6, 1, 0.2, 0.2, 0.2, 1), 0x6B6B6B: (0.42, 0.42, 0.42, 50, 1, 1, 1, 1, 0.4, 0.3, 0.2, 1), 0x7A8292: (0.374, 0.31, 0.277, 17.742, 1, 1, 1, 1, 0.4, 0.4, 0.4, 1), 0xFCFAF7: (2.968, 2.981, 2.99, 5, 0.6, 0.6, 0.6, 1, 0.5, 0.5, 0.5, 1), 0x3F4453: (1.325, 1.168, 1.149, 23, 0.4, 0.4, 0.4, 1, 0.5, 0.5, 0.5, 1), 0x3F4A55: (0.732, 0.79, 0.748, 3, 1, 1, 1, 1, 0.5, 0.5, 0.5, 1), 0x8C92A1: (0.632, 0.574, 0.548, 3, 1, 1, 1, 1, 0.5, 0.5, 0.5, 1)},
    1: {0x33334D: (0.23, 0.19, 0.19, 3, 1, 1, 1, 1, 0.5, 0.53, 0.54, 1), 0x1A1A4D: (0.3, 0.1, 0.1, 50, 0.8, 0.8, 0.8, 1, 0.2, 0.2, 0.2, 1), 0xB0B0B0: (0.09, 0.09, 0.09, 50, 0.8, 0.8, 0.8, 1, 0.4, 0.3, 0.2, 1), 0x262680: (0.1, 0.1, 0.1, 50, 0.8, 0.8, 0.8, 1, 0.4, 0.3, 0.2, 1), 0x30308C: (0.55, 0.19, 0.19, 50, 0.8, 0.8, 0.8, 1, 0.2, 0.2, 0.2, 1), 0xA1A1A1: (0.23, 0.23, 0.23, 5, 1, 1, 1, 1, 0.9, 1, 0.9, 1), 0x7A8292: (0.574, 0.51, 0.477, 17.742, 1, 1, 1, 1, 0.6, 0.5, 0.4, 1)},
    2: {0x4D: (0.3, 0, 0, 20, 0.9, 0.9, 0.9, 1, 0.1, 0.5, 0.5, 1), 0x33334D: (0.3, 0.3, 0.3, 3, 0.7, 0.7, 0.7, 1, 0.76, 0.66, 0.56, 1), 0x4D5966: (0.4, 0.35, 0.3, 50, 0.6, 0.6, 0.6, 1, 0.2, 0.2, 0.2, 1), 0x6B6B6B: (0.42, 0.42, 0.42, 50, 1, 1, 1, 1, 0.4, 0.3, 0.2, 1), 0x7A8292: (0.374, 0.31, 0.277, 17.742, 0.8, 0.8, 0.8, 1, 0.6, 0.5, 0.4, 1), 0x948E8E: (0.557, 0.557, 0.58, 10, 0.4, 0.4, 0.4, 1, 0.5, 0.5, 0.5, 1), 0xFCFAF7: (2.968, 2.981, 2.99, 7, 0.2, 0.2, 0.2, 1, 0.5, 0.5, 0.5, 1)},
    3: {0xA1A1A1: (0.43, 0.43, 0.43, 3, 0.8, 0.8, 0.8, 1, 0.5, 0.5, 0.5, 1), 0x33334D: (0.2, 0.2, 0.2, 3, 0.8, 0.8, 0.8, 1, 0.62, 0.69, 0.77, 1), 0x4D5966: (0.4, 0.35, 0.3, 50, 0.6, 0.6, 0.6, 1, 0.2, 0.2, 0.2, 1), 0x6B6B6B: (0.42, 0.42, 0.42, 50, 1, 1, 1, 1, 0.4, 0.3, 0.2, 1), 0x7A8292: (0.574, 0.51, 0.477, 17.742, 1, 1, 1, 1, 0.6, 0.7, 0.7, 1)},
    4: {0x33334D: (0.2, 0.2, 0.2, 3, 0.6, 0.6, 0.6, 1, 0.65, 0.7, 0.7, 1), 0x4D5966: (0.4, 0.35, 0.3, 50, 0.6, 0.6, 0.6, 1, 0.2, 0.2, 0.2, 1), 0x6B6B6B: (0.42, 0.42, 0.42, 50, 1, 1, 1, 1, 0.4, 0.3, 0.2, 1), 0x7A8292: (0.574, 0.51, 0.477, 17.742, 1, 1, 1, 1, 0.6, 0.6, 0.6, 1), 0x948E8E: (0.557, 0.557, 0.58, 10, 0.4, 0.4, 0.4, 1, 0.5, 0.5, 0.5, 1), 0xFCFAF7: (2.968, 2.981, 2.99, 7, 0.2, 0.2, 0.2, 1, 0.5, 0.5, 0.5, 1)},
    5: {0x33334D: (0.2, 0.15, 0.15, 3, 1, 1, 1, 1, 0.5, 0.5, 0.5, 1), 0x1A1A4D: (0.3, 0.1, 0.1, 50, 0.8, 0.8, 0.8, 1, 0.2, 0.2, 0.2, 1), 0xB0B0B0: (0.09, 0.09, 0.09, 50, 0.8, 0.8, 0.8, 1, 0.4, 0.3, 0.2, 1), 0x262680: (0.1, 0.1, 0.1, 50, 0.8, 0.8, 0.8, 1, 0.4, 0.3, 0.2, 1), 0x30308C: (0.55, 0.19, 0.19, 50, 0.8, 0.8, 0.8, 1, 0.2, 0.2, 0.2, 1), 0xA1A1A1: (0.63, 0.63, 0.63, 3, 1, 1, 1, 1, 0.5, 0.5, 0.5, 1), 0x7A8292: (0.574, 0.51, 0.477, 17.742, 1, 1, 1, 1, 0.6, 0.5, 0.4, 1)},
    6: {0x98939B: (0.207, 0.177, 0.198, 4, 1, 1, 1, 1, 0.5, 0.5, 0.5, 1), 0x33334D: (0.2, 0.2, 0.2, 3, 0.6, 0.6, 0.6, 1, 0.73, 0.75, 0.65, 1), 0x4D5966: (0.4, 0.35, 0.3, 50, 0.6, 0.6, 0.6, 1, 0.2, 0.2, 0.2, 1), 0x6B6B6B: (0.42, 0.42, 0.42, 50, 1, 1, 1, 1, 0.4, 0.3, 0.2, 1), 0x7A8292: (0.574, 0.51, 0.477, 17.742, 0.9, 0.9, 0.9, 1, 0.5, 0.4, 0.3, 1)},
    7: {0x33334D: (0.22, 0.16, 0.16, 2, 1, 1, 1, 1, 0.5, 0.55, 0.54, 1), 0x1A1A4D: (0.3, 0.1, 0.1, 50, 0.8, 0.8, 0.8, 1, 0.2, 0.2, 0.2, 1), 0xB0B0B0: (0.09, 0.09, 0.09, 50, 0.8, 0.8, 0.8, 1, 0.4, 0.3, 0.2, 1), 0x262680: (0.1, 0.1, 0.1, 50, 0.8, 0.8, 0.8, 1, 0.4, 0.3, 0.2, 1), 0x30308C: (0.55, 0.19, 0.19, 50, 0.8, 0.8, 0.8, 1, 0.2, 0.2, 0.2, 1), 0xA1A1A1: (0.63, 0.53, 0.43, 3, 1.2, 1.2, 1.2, 1, 0.6, 0.65, 0.6, 1), 0x7A8292: (0.574, 0.51, 0.477, 17.742, 1, 1, 1, 1, 0.6, 0.5, 0.4, 1)},
    8: {0x777D87: (0.229, 0.29, 0.265, 2, 0.7, 0.7, 0.7, 1, 0.5, 0.5, 0.5, 1), 0x33334D: (0.3, 0.3, 0.3, 3, 0.6, 0.6, 0.6, 1, 0.7, 0.7, 0.7, 1), 0x4D5966: (0.4, 0.35, 0.3, 50, 0.6, 0.6, 0.6, 1, 0.2, 0.2, 0.2, 1), 0x6B6B6B: (0.42, 0.42, 0.42, 50, 1, 1, 1, 1, 0.4, 0.3, 0.2, 1), 0x7A8292: (0.574, 0.51, 0.477, 17.742, 0.8, 0.8, 0.8, 1, 0.5, 0.45, 0.4, 1)},
    9: {0x777D87: (0.829, 0.79, 0.465, 3, 0.7, 0.7, 0.7, 1, 0.5, 0.5, 0.5, 1), 0x4F5463: (0.587, 0.429, 0.31, 3, 0.4, 0.4, 0.4, 1, 0.5, 0.5, 0.5, 1), 0x33334D: (0.3, 0.3, 0.3, 3, 0.6, 0.6, 0.6, 1, 0.7, 0.7, 0.7, 1), 0x4D5966: (0.4, 0.35, 0.3, 50, 0.6, 0.6, 0.6, 1, 0.2, 0.2, 0.2, 1), 0x6B6B6B: (0.42, 0.42, 0.42, 50, 1, 1, 1, 1, 0.4, 0.3, 0.2, 1), 0x7A8292: (0.574, 0.51, 0.477, 17.742, 0.8, 0.8, 0.8, 1, 0.6, 0.5, 0.4, 1)},
    10: {0x33334D: (0.15, 0.13, 0.11, 3, 1, 1, 1, 1, 0.52, 0.53, 0.53, 1), 0x1A1A4D: (0.3, 0.1, 0.1, 50, 0.8, 0.8, 0.8, 1, 0.2, 0.2, 0.2, 1), 0xB0B0B0: (0.09, 0.09, 0.09, 50, 0.8, 0.8, 0.8, 1, 0.4, 0.3, 0.2, 1), 0x262680: (0.1, 0.1, 0.1, 50, 0.8, 0.8, 0.8, 1, 0.4, 0.3, 0.2, 1), 0x30308C: (0.55, 0.19, 0.19, 50, 0.8, 0.8, 0.8, 1, 0.2, 0.2, 0.2, 1), 0xA1A1A1: (0.63, 0.53, 0.53, 5.5, 0.8, 0.8, 0.8, 1, 0.5, 0.4, 0.4, 1), 0x7A8292: (0.574, 0.51, 0.477, 17.742, 1, 1, 1, 1, 0.6, 0.5, 0.4, 1)},
    11: {0xA1A1A1: (0.43, 0.43, 0.43, 3, 0.8, 0.8, 0.8, 1, 0.5, 0.5, 0.5, 1), 0x33334D: (0.2, 0.2, 0.2, 3, 0.8, 0.8, 0.8, 1, 0.62, 0.69, 0.77, 1), 0x4D5966: (0.4, 0.35, 0.3, 50, 0.6, 0.6, 0.6, 1, 0.2, 0.2, 0.2, 1), 0x6B6B6B: (0.42, 0.42, 0.42, 50, 1, 1, 1, 1, 0.4, 0.3, 0.2, 1), 0x7A8292: (0.574, 0.51, 0.477, 17.742, 1, 1, 1, 1, 0.6, 0.7, 0.7, 1)},
    12: {0x33334D: (0.2, 0.15, 0.15, 3, 1, 1, 1, 1, 0.5, 0.5, 0.5, 1), 0x1A1A4D: (0.3, 0.1, 0.1, 50, 0.8, 0.8, 0.8, 1, 0.2, 0.2, 0.2, 1), 0xB0B0B0: (0.09, 0.09, 0.09, 50, 0.8, 0.8, 0.8, 1, 0.4, 0.3, 0.2, 1), 0x262680: (0.1, 0.1, 0.1, 50, 0.8, 0.8, 0.8, 1, 0.4, 0.3, 0.2, 1), 0x30308C: (0.55, 0.19, 0.19, 50, 0.8, 0.8, 0.8, 1, 0.2, 0.2, 0.2, 1), 0xA1A1A1: (0.63, 0.63, 0.63, 6, 0.8, 0.8, 0.8, 1, 1, 0.8, 0.5, 1), 0x7A8292: (0.574, 0.51, 0.477, 17.742, 1, 1, 1, 1, 0.6, 0.5, 0.4, 1)},
    13: {0x33334D: (0.2, 0.15, 0.15, 3, 1, 1, 1, 1, 0.53, 0.47, 0.42, 1), 0x1A1A4D: (0.3, 0.1, 0.1, 50, 0.8, 0.8, 0.8, 1, 0.2, 0.2, 0.2, 1), 0xB0B0B0: (0.09, 0.09, 0.09, 50, 0.8, 0.8, 0.8, 1, 0.4, 0.3, 0.2, 1), 0x262680: (0.1, 0.1, 0.1, 50, 0.8, 0.8, 0.8, 1, 0.4, 0.3, 0.2, 1), 0x30308C: (0.55, 0.19, 0.19, 50, 0.8, 0.8, 0.8, 1, 0.2, 0.2, 0.2, 1), 0xA1A1A1: (0.43, 0.43, 0.53, 3, 1, 1, 1, 1, 0.5, 0.5, 0.5, 1), 0x7A8292: (0.574, 0.51, 0.477, 17.742, 1, 1, 1, 1, 0.7, 0.6, 0.5, 1)},
    14: {0xDBFFFF: (0.9, 0.9, 0.76, 4, 0.7, 0.7, 0.7, 1, 0.6, 0.6, 0.6, 1), 0x26334D: (0.3, 0.2, 0.15, 3, 1.02, 0.9, 0.9, 1, 0.5, 0.49, 0.48, 1), 0x4D5966: (0.4, 0.35, 0.3, 50, 0.8, 0.8, 0.8, 1, 0.2, 0.2, 0.2, 1), 0x6B6B6B: (0.42, 0.42, 0.42, 50, 1, 1, 1, 1, 0.4, 0.3, 0.2, 1), 0x7A8292: (0.574, 0.51, 0.477, 17.742, 1, 1, 1, 1, 0.6, 0.5, 0.5, 1)},
    15: {0x33334D: (0.15, 0.15, 0.15, 8, 1, 1, 1, 1, 0.5, 0.5, 0.5, 1), 0x1A1A4D: (0.3, 0.1, 0.1, 50, 0.8, 0.8, 0.8, 1, 0.2, 0.2, 0.2, 1), 0xB0B0B0: (0.09, 0.09, 0.09, 50, 0.8, 0.8, 0.8, 1, 0.4, 0.3, 0.2, 1), 0x262680: (0.1, 0.1, 0.1, 50, 0.8, 0.8, 0.8, 1, 0.4, 0.3, 0.2, 1), 0x30308C: (0.55, 0.19, 0.19, 50, 0.8, 0.8, 0.8, 1, 0.2, 0.2, 0.2, 1), 0xA1A1A1: (0.1, 0.1, 0.1, 5, 0.8, 0.8, 0.8, 1, 0.5, 0.5, 0.5, 1), 0x7A8292: (0.574, 0.51, 0.477, 17.742, 1, 1, 1, 1, 0.3, 0.2, 0.1, 1)},
    19: {0xF2E699: (0.9, 0.9, 0.75, 7, 1, 1, 1, 1, 0.8, 0.8, 0.8, 1), 0x33334D: (0.2, 0.2, 0.2, 3, 0.8, 0.8, 0.8, 1, 0.75, 0.7, 0.65, 1), 0x4D5966: (0.4, 0.35, 0.3, 50, 0.6, 0.6, 0.6, 1, 0.2, 0.2, 0.2, 1), 0x6B6B6B: (0.42, 0.42, 0.42, 50, 1, 1, 1, 1, 0.4, 0.3, 0.2, 1), 0x7A8292: (0.574, 0.51, 0.477, 7.742, 0.8, 0.7, 0.6, 1, 0.6, 0.5, 0.45, 1)},
    20: {0x33334D: (0.15, 0.15, 0.15, 3, 1.03, 1.03, 1.03, 1, 0.55, 0.55, 0.52, 1), 0x1A1A4D: (0.3, 0.1, 0.1, 50, 0.8, 0.8, 0.8, 1, 0.2, 0.2, 0.2, 1), 0xB0B0B0: (0.09, 0.09, 0.09, 50, 0.8, 0.8, 0.8, 1, 0.4, 0.3, 0.2, 1), 0x262680: (0.1, 0.1, 0.1, 50, 0.8, 0.8, 0.8, 1, 0.4, 0.3, 0.2, 1), 0x30308C: (0.55, 0.19, 0.19, 50, 0.8, 0.8, 0.8, 1, 0.2, 0.2, 0.2, 1), 0xA1A1A1: (0.2, 0.2, 0.2, 2, 1.1, 1.1, 1.1, 1.1, 0.53, 0.53, 0.53, 1), 0x7A8292: (0.574, 0.51, 0.477, 17.742, 1, 1, 1, 1, 0.7, 0.6, 0.5, 1)},
    21: {0x33334D: (0.2, 0.1, 0.1, 3, 1, 1, 1, 1, 0.53, 0.53, 0.5, 1)},
    24: {0x777D87: (0.429, 0.49, 0.465, 3, 0.8, 0.8, 0.8, 1, 0.5, 0.5, 0.5, 1), 0x33334D: (0.25, 0.2, 0.2, 3, 0.6, 0.6, 0.6, 1, 0.65, 0.7, 0.7, 1), 0x4D5966: (0.4, 0.35, 0.3, 50, 0.6, 0.6, 0.6, 1, 0.2, 0.2, 0.2, 1), 0x6B6B6B: (0.42, 0.42, 0.42, 50, 1, 1, 1, 1, 0.4, 0.3, 0.2, 1), 0x7A8292: (0.574, 0.51, 0.477, 17.742, 0.9, 0.9, 0.9, 1, 0.4, 0.4, 0.4, 1), 0xFEFEFF: (0.1, 0.097, 0.098, 3, 1, 1, 1, 1, 0.5, 0.5, 0.5, 1)},
}


def _shine_key(spec):
    """82370C30: the key of a material's shine colour (4 floats) in the game's lists."""
    c = [int(v * 255.0 + 0.5) for v in spec[:4]]
    return ((((c[3] & 0xFFFF) << 8 | (c[2] & 0xFF)) << 8 | (c[1] & 0xFF)) << 8 | (c[0] & 0xFF)) & 0xFFFFFFFF


def cat_shine_list(catfile):
    """{key: (r, g, b, power, diffuse x 4, ambient x 4)} of a .cat's material list (command 0x400)."""
    out = {}
    try:
        with open(catfile, "rb") as f:
            c = f.read()
        if c[:4] != b"CAT\0":
            return out
        p = struct.unpack_from('>L', c, 4)[0]
        while True:
            w = struct.unpack_from('>L', c, p)[0]
            if not w:
                return out
            if w & 0xFFFF == 0x400:
                break
            p += 4 * (1 + (w >> 24 & 3))
        a = struct.unpack_from('>L', c, p + 4)[0]
        while a and struct.unpack_from('>H', c, a)[0] != 0xFFFF:
            if struct.unpack_from('>H', c, a)[0] in (2, 3):
                out[struct.unpack_from('>L', c, a + 4)[0]] = (struct.unpack_from('>3f', c, a + 0x2C)
                    + struct.unpack_from('>f', c, a + 0x3C) + struct.unpack_from('>4f', c, a + 0x1C)
                    + struct.unpack_from('>4f', c, a + 0x0C))
            a += 0x40
    except (OSError, TypeError, struct.error):
        pass
    return out


def game_shine_table(tprfile, catfile):
    """The lists the game applies to this costume, the later ones win."""
    t = dict(GAME_SHINE_ALL)
    t.update(GAME_SHINE_CHAR.get(MOT_CHAR_IDS.get(os.path.basename(str(tprfile))[:3].lower()), {}))
    t.update(cat_shine_list(catfile))
    return t


def _set_ingame_shine(mat, spec, power, table):
    """Panel values = what the game draws: the list's entry, else the file's."""
    e = table.get(_shine_key(spec))
    v = e or tuple(spec[:3]) + (power,)
    if e:
        mat["DOA_GAME_RECORD"] = [float(x) for x in e]
        if not mat.doa_color_custom:
            mat.doa_diffuse_color = [max(0.0, min(4.0, x)) for x in e[4:8]]
            mat.doa_ambient_color = [max(0.0, min(4.0, x)) for x in e[8:12]]
    mat.doa_shine_color = v[:3]
    mat.doa_shine_power = v[3]


_LISTED_SHINE = set()       # keys of every list; set at export
_MAT_RECORD = {}            # material name -> its entry in the game's lists; set at export


def _keep_own_shine(buf, off, mat):
    """The game's lists would replace a block with the user's own Game shine or
    Game colour when its shine colour is still in them. The block then gets all
    the values the game uses (what the user did not set comes from the list)
    and its green moves by 1/255 until no list has it."""
    shine, colour = _material_shine(mat), bool(getattr(mat, "doa_color_custom", False))
    if shine is None and not colour:
        return
    e = _MAT_RECORD.get(mat.name)
    if e is not None:
        if shine is None:
            struct.pack_into('>3f', buf, off + 0x20, *e[:3])
            struct.pack_into('>f', buf, off + 0x30, e[3])
        if not colour:
            struct.pack_into('>8f', buf, off, *e[4:12])
    spec = list(struct.unpack_from('>4f', buf, off + 0x20))
    while _shine_key(spec) in _LISTED_SHINE:
        spec[1] += 1.0 / 255.0
    struct.pack_into('>4f', buf, off + 0x20, *spec)


def _show_game_shine(mat):
    """The game's shine on the Principled BSDF. The game adds
    colour * (R.V) ^ power to the lit texture; a GGX highlight with
    alpha^2 = 1 / (2 power) has that width, and F0 = 2 colour / power that
    peak under a light that shows white as white. A mask (shader 0x28) scales
    it. Only for game materials; nothing of it is exported."""
    if mat is None or "DOA_CULL" not in mat or not mat.use_nodes or "doa_shine_color" not in mat.keys():
        return False
    bsdf = next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    level = bsdf.inputs.get("Specular IOR Level") if bsdf else None
    if level is None:
        return False
    col = [max(0.0, float(c)) for c in mat.doa_shine_color]     # below 0 the game darkens: no highlight here
    power = max(1.0, float(mat.doa_shine_power))
    top = max(col)
    f = math.sqrt(min(0.9, 2.0 * top / power))
    bsdf.inputs["IOR"].default_value = max(1.0, (1.0 + f) / (1.0 - f))
    bsdf.inputs["Roughness"].default_value = min(1.0, (0.5 / power) ** 0.25)
    bsdf.inputs["Specular Tint"].default_value = tuple(c / top for c in col) + (1.0,) if top > 0 else (1, 1, 1, 1)
    level.default_value = 0.5
    if level.is_linked and level.links[0].from_node.get("DOA_SHINE") is None:
        nt, src = mat.node_tree, level.links[0].from_socket
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = 'MULTIPLY'
        mul.label = "Game shine mask"
        mul["DOA_SHINE"] = True
        mul.location = (bsdf.location.x - 200, bsdf.location.y - 120)
        mul.inputs[1].default_value = 0.5
        nt.links.new(src, mul.inputs[0])
        nt.links.new(mul.outputs[0], level)
    return True


def _shine_changed(self, context):
    _show_game_shine(self)
