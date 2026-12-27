"""The pose the game makes of a motion."""

import math
import os
import struct

import bpy
import numpy as np

from ..exporting.originals import _source_tpr_bytes
from ..exporting.scene import _file_pieces
from .mot_file import MOT_DISTANCE, MOT_TIME_PER_FRAME
from ..physics.chain_settings import _model_col_of_armature
from ..physics.model_cat import _model_cat


# ---------------------------------------------------------------------------
# The game's own motion pose, ported from doa4.xex and checked against
# it (the skeleton builder 82416780 / 824172E8 / 8241AEA8 run in the PPC
# emulator on 12 frames of 3 ayane.mot motions: every body bone within 2 mm /
# 0.03 deg - the game's integer angle rounding).
#  * keys (82410AD8): value = signed 20 bits x 0.0001 (metres, and RADIANS for
#    angles - not 2 pi / 65536); key type 1 linear, 2 quadratic (tangent x
#    2^-15), 3 cubic (two 16-bit tangents x 2^-17 per frame), 0 cubic (two
#    24-bit tangents x 1e-6); Hermite c1 = m0, c2 = (3s - 2m0 - m1) / d,
#    c3 = (m0 + m1 - 2s) / d^2 (82410C00..82410E38).
#  * channels (824141F8 hooks the file's tracks to the game's slots): 0-2
#    root x / height / z, 3-5 HIPS, 6-8 CHEST (relative to the hips), 9-11
#    HEAD; then per limb (file order 12 / 20 / 28 / 36 when the fighter is not
#    mirrored; 82C54778 swaps left / right when it is) target x / y / z (x, z
#    from the root, y above the ground), end rotation x / y / z (root frame),
#    pole elevation, pole azimuth.
#  * bones (column vectors, game axes y up; R = Rz Ry Rx): hips = base R(3-5);
#    chest = hips T(chest offset) R(6-8); head = chest T(head offset) R(9-11);
#    the offsets, limb roots and bone lengths come from the character's
#    skeleton definition in the xex (MOT_SKELETONS). Limbs: frame rows d, p_perp,
#    d x p (p = (cos A sin B, -sin A, cos A cos B)), x the limb's fixed matrix,
#    turned by the angle at the root / -(both angles) about the limb's axis.
#  * forearm twist (fighter bones 24 / 25): the forearm turned about its own
#    axis by the hand's full twist.
# ---------------------------------------------------------------------------
MOT_SKELETONS = {  # costume prefix: the character's skeleton definition (doa4.xex 82C577A0[char id], 72 floats)
    'zac': (0, 0.18, 0, 0, 0, 0.345, -0.025, 0, 0, 0, 0, 0, 0, -0.45, 0, 0, 0.265, 0, 0, 0, 0.265, 0, 0, 0, 0.09, -0.015, -0.01, 0, 0, -0.425, 0, 0, 0.185, 0.28, -0.03, 0, 0, -0.45, 0, 0, -0.265, 0, 0, 0, -0.265, 0, 0, 0, -0.09, -0.015, -0.01, 0, 0, -0.425, 0, 0, -0.185, 0.28, -0.03, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0305, 0.1261, 0.0849, 0),
    'tin': (0, 0.2, -0.0105, 0, 0, 0.2769, -0.0305, 0, 0, 0, 0, 0, 0, -0.443, 0, 0, 0.254, 0, 0, 0, 0.2429, 0, 0, 0, 0.0732, -0.0155, -0.0247, 0, 0, -0.386, 0, 0, 0.13, 0.2254, -0.0288, 0, 0, -0.443, 0, 0, -0.254, 0, 0, 0, -0.2429, 0, 0, 0, -0.0732, -0.0155, -0.0247, 0, 0, -0.386, 0, 0, -0.13, 0.2254, -0.0288, 0, 0, 0, 0, 0, 0, 0, -0, 0, 0.0291, 0.1195, 0.0718, 0),
    'jan': (0, 0.18, 0, 0, 0, 0.345, -0.025, 0, 0, 0, 0, 0, 0, -0.45, 0, 0, 0.265, 0, 0, 0, 0.265, 0, 0, 0, 0.09, -0.015, -0.01, 0, 0, -0.425, 0, 0, 0.185, 0.28, -0.03, 0, 0, -0.45, 0, 0, -0.265, 0, 0, 0, -0.265, 0, 0, 0, -0.09, -0.015, -0.01, 0, 0, -0.425, 0, 0, -0.185, 0.28, -0.03, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.03, 0.1185, 0.085, 0),
    'ein': (0, 0.18, 0, 0, 0, 0.345, -0.025, 0, 0, 0, 0, 0, 0, -0.45, 0, 0, 0.265, 0, 0, 0, 0.265, 0, 0, 0, 0.09, -0.015, -0.01, 0, 0, -0.425, 0, 0, 0.185, 0.28, -0.03, 0, 0, -0.45, 0, 0, -0.265, 0, 0, 0, -0.265, 0, 0, 0, -0.09, -0.015, -0.01, 0, 0, -0.425, 0, 0, -0.185, 0.28, -0.03, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0323, 0.1209, 0.0825, 0),
    'ryu': (0, 0.18, 0, 0, 0, 0.345, -0.025, 0, 0, 0, 0, 0, 0, -0.45, 0, 0, 0.265, 0, 0, 0, 0.265, 0, 0, 0, 0.09, -0.015, -0.01, 0, 0, -0.425, 0, 0, 0.185, 0.28, -0.03, 0, 0, -0.45, 0, 0, -0.265, 0, 0, 0, -0.265, 0, 0, 0, -0.09, -0.015, -0.01, 0, 0, -0.425, 0, 0, -0.185, 0.28, -0.03, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0305, 0.11858, 0.0874, 0),
    'kas': (0, 0.18, 0.0049, 0, 0, 0.2875, -0.03, 0, 0, 0, 0, 0, 0, -0.4199, 0, 0, 0.2397, 0, 0, 0, 0.2397, 0, 0, 0, 0.0761, -0.0205, -0.0257, 0, 0, -0.4033, 0, 0, 0.1206, 0.221, -0.0235, 0, 0, -0.4199, 0, 0, -0.2397, 0, 0, 0, -0.2397, 0, 0, 0, -0.0761, -0.0205, -0.0257, 0, 0, -0.4033, 0, 0, -0.1206, 0.221, -0.0235, 0, 0, 0, 0, 0, 0, 0, -0, 0, 0.0302, 0.1113, 0.0775, 0),
    'gen': (0, 0.16, 0, 0, 0, 0.3178, -0.0237, 0, 0, 0, 0, 0, 0, -0.41, 0, 0, 0.2354, 0, 0, 0, 0.2354, 0, 0, 0, 0.08, -0.0143, -0.0095, 0, 0, -0.4, 0, 0, 0.1462, 0.256, -0.0285, 0, 0, -0.41, 0, 0, -0.2354, 0, 0, 0, -0.2354, 0, 0, 0, -0.08, -0.0143, -0.0095, 0, 0, -0.4, 0, 0, -0.1462, 0.256, -0.0285, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0302, 0.1347, 0.0772, 0),
    'hel': (0, 0.2, -0.0105, 0, 0, 0.2769, -0.0305, 0, 0, 0, 0, 0, 0, -0.443, 0, 0, 0.2484, 0, 0, 0, 0.2484, 0, 0, 0, 0.0732, -0.0155, -0.0247, 0, 0, -0.386, 0, 0, 0.13, 0.2254, -0.0288, 0, 0, -0.443, 0, 0, -0.2484, 0, 0, 0, -0.2484, 0, 0, 0, -0.0732, -0.0155, -0.0247, 0, 0, -0.386, 0, 0, -0.13, 0.2254, -0.0288, 0, 0, 0, 0, 0, 0, 0, -0, 0, 0.0287, 0.1188, 0.0767, 0),
    'leo': (0, 0.189, 0, 0, 0, 0.3622, -0.0262, 0, 0, 0, 0, 0, 0, -0.4725, 0, 0, 0.2782, 0, 0, 0, 0.2782, 0, 0, 0, 0.0945, -0.0157, -0.0105, 0, 0, -0.4462, 0, 0, 0.1943, 0.294, -0.0315, 0, 0, -0.4725, 0, 0, -0.2782, 0, 0, 0, -0.2782, 0, 0, 0, -0.0945, -0.0157, -0.0105, 0, 0, -0.4462, 0, 0, -0.1943, 0.294, -0.0315, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0333, 0.135, 0.0918, 0),
    'bas': (0, 0.1984, 0, 0, 0, 0.3804, -0.0276, 0, 0, 0, 0, 0, 0, -0.4961, 0, 0, 0.2922, 0, 0, 0, 0.2922, 0, 0, 0, 0.0992, -0.0165, -0.011, 0, 0, -0.4686, 0, 0, 0.204, 0.3087, -0.0331, 0, 0, -0.4961, 0, 0, -0.2922, 0, 0, 0, -0.2922, 0, 0, 0, -0.0992, -0.0165, -0.011, 0, 0, -0.4686, 0, 0, -0.204, 0.3087, -0.0331, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0326, 0.1471, 0.1033, 0),
    'hak': (0, 0.185, 0.0052, 0, 0, 0.3015, -0.0262, 0, 0, 0, 0, 0, 0, -0.4164, 0, 0, 0.247, 0, 0, 0, 0.247, 0, 0, 0, 0.0784, -0.0283, -0.0264, 0, 0, -0.4, 0, 0, 0.1242, 0.2209, -0.0244, 0, 0, -0.4164, 0, 0, -0.247, 0, 0, 0, -0.247, 0, 0, 0, -0.0784, -0.0283, -0.0264, 0, 0, -0.4, 0, 0, -0.1242, 0.2209, -0.0244, 0, 0, 0, 0, 0, 0, 0, -0, 0, 0.029, 0.103, 0.0803, 0),
    'hyt': (0, 0.18, 0, 0, 0, 0.345, -0.025, 0, 0, 0, 0, 0, 0, -0.45, 0, 0, 0.265, 0, 0, 0, 0.265, 0, 0, 0, 0.09, -0.015, -0.01, 0, 0, -0.425, 0, 0, 0.185, 0.28, -0.03, 0, 0, -0.45, 0, 0, -0.265, 0, 0, 0, -0.265, 0, 0, 0, -0.09, -0.015, -0.01, 0, 0, -0.425, 0, 0, -0.185, 0.28, -0.03, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0323, 0.1209, 0.0828, 0),
    'lei': (0, 0.1959, -0.01, 0, 0, 0.2825, -0.01, 0, 0, 0, 0, 0, 0, -0.415, 0, 0, 0.2156, 0, 0, 0, 0.2156, 0, 0, 0, 0.0712, -0.0098, -0.024, 0, 0, -0.415, 0, 0, 0.1172, 0.225, -0.0249, 0, 0, -0.415, 0, 0, -0.2156, 0, 0, 0, -0.2156, 0, 0, 0, -0.0712, -0.0098, -0.024, 0, 0, -0.415, 0, 0, -0.1172, 0.225, -0.0249, 0, 0, 0, 0, 0, 0, 0, -0, 0, 0.0308, 0.1178, 0.0619, 0),
    'aya': (0, 0.18, 0.0049, 0, 0, 0.2875, -0.03, 0, 0, 0, 0, 0, 0, -0.4199, 0, 0, 0.2397, 0, 0, 0, 0.2397, 0, 0, 0, 0.0761, -0.0205, -0.0257, 0, 0, -0.4033, 0, 0, 0.1206, 0.221, -0.0235, 0, 0, -0.4199, 0, 0, -0.2397, 0, 0, 0, -0.2397, 0, 0, 0, -0.0761, -0.0205, -0.0257, 0, 0, -0.4033, 0, 0, -0.1206, 0.221, -0.0235, 0, 0, 0, 0, 0, 0, 0, -0, 0, 0.0295, 0.1093, 0.0759, 0),
    'boy': (0, 0.16, 0, 0, 0, 0.3178, -0.0237, 0, 0, 0, 0, 0, 0, -0.41, 0, 0, 0.2354, 0, 0, 0, 0.2354, 0, 0, 0, 0.08, -0.0143, -0.0095, 0, 0, -0.4, 0, 0, 0.1462, 0.256, -0.0285, 0, 0, -0.41, 0, 0, -0.2354, 0, 0, 0, -0.2354, 0, 0, 0, -0.08, -0.0143, -0.0095, 0, 0, -0.4, 0, 0, -0.1462, 0.256, -0.0285, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0294, 0.1092, 0.0806, 0),
    'lis': (0, 0.2, -0.0105, 0, 0, 0.2769, -0.0305, 0, 0, 0, 0, 0, 0, -0.443, 0, 0, 0.254, 0, 0, 0, 0.2429, 0, 0, 0, 0.0732, -0.0155, -0.0247, 0, 0, -0.386, 0, 0, 0.13, 0.2254, -0.0288, 0, 0, -0.443, 0, 0, -0.254, 0, 0, 0, -0.2429, 0, 0, 0, -0.0732, -0.0155, -0.0247, 0, 0, -0.386, 0, 0, -0.13, 0.2254, -0.0288, 0, 0, 0, 0, 0, 0, 0, -0, 0, 0.0289, 0.1318, 0.0749, 0),
    'alp': (0, 0.18, 0.0049, 0, 0, 0.2875, -0.03, 0, 0, 0, 0, 0, 0, -0.4199, 0, 0, 0.2397, 0, 0, 0, 0.2397, 0, 0, 0, 0.0761, -0.0205, -0.0257, 0, 0, -0.4033, 0, 0, 0.1206, 0.221, -0.0235, 0, 0, -0.4199, 0, 0, -0.2397, 0, 0, 0, -0.2397, 0, 0, 0, -0.0761, -0.0205, -0.0257, 0, 0, -0.4033, 0, 0, -0.1206, 0.221, -0.0235, 0, 0, 0, 0, 0, 0, 0, -0, 0, 0.0302, 0.1113, 0.0775, 0),
    'tng': (0, 0.2051, -0.0061, 0, 0, 0.2977, -0.0337, 0, 0, 0, 0, 0, 0, -0.4334, 0, 0, 0.2543, 0, 0, 0, 0.2743, 0, 0, 0, 0.0899, -0.0169, -0.0271, 0, 0, -0.4338, -0, 0, 0.2832, 0.2787, -0.0599, 0, 0, -0.4334, 0, 0, -0.2543, 0, 0, 0, -0.2743, 0, 0, 0, -0.0899, -0.0169, -0.0271, 0, 0, -0.4338, -0, 0, -0.2832, 0.2787, -0.0599, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.036, 0.1885, 0.0992, 0),
    'spa': (0, 0.1984, 0, 0, 0, 0.3804, -0.0276, 0, 0, 0, 0, 0, 0, -0.4961, 0, 0, 0.2922, 0, 0, 0, 0.2922, 0, 0, 0, 0.0992, -0.0165, -0.011, 0, 0, -0.4686, 0, 0, 0.224, 0.3087, -0.0331, 0, 0, -0.4961, 0, 0, -0.2922, 0, 0, 0, -0.2922, 0, 0, 0, -0.0992, -0.0165, -0.011, 0, 0, -0.4686, 0, 0, -0.224, 0.3087, -0.0331, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0326, 0.1471, 0.1033, 0),
    'bra': (0, 0.18, 0, 0, 0, 0.345, -0.025, 0, 0, 0, 0, 0, 0, -0.45, 0, 0, 0.265, 0, 0, 0, 0.265, 0, 0, 0, 0.09, -0.015, -0.01, 0, 0, -0.425, 0, 0, 0.185, 0.28, -0.03, 0, 0, -0.45, 0, 0, -0.265, 0, 0, 0, -0.265, 0, 0, 0, -0.09, -0.015, -0.01, 0, 0, -0.425, 0, 0, -0.185, 0.28, -0.03, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0299, 0.1251, 0.0802, 0),
    'cri': (0, 0.22, 0, 0, 0, 0.31, -0.0415, 0, 0, 0, 0, 0, 0, -0.4358, 0, 0, 0.2625, 0, 0, 0, 0.2625, 0, 0, 0, 0.0769, -0.0095, -0.0259, 0, 0, -0.43, 0, 0, 0.145, 0.2367, -0.0413, 0, 0, -0.4358, 0, 0, -0.2625, 0, 0, 0, -0.2625, 0, 0, 0, -0.0769, -0.0095, -0.0259, 0, 0, -0.43, 0, 0, -0.145, 0.2367, -0.0413, 0, 0, 0, 0, 0, 0, 0, -0, 0, 0.0286, 0.0984, 0.0749, 0),
    'kor': (0, 0.185, 0.0052, 0, 0, 0.3015, -0.0262, 0, 0, 0, 0, 0, 0, -0.4164, 0, 0, 0.247, 0, 0, 0, 0.247, 0, 0, 0, 0.0784, -0.0283, -0.0264, 0, 0, -0.4, 0, 0, 0.1242, 0.2209, -0.0244, 0, 0, -0.4164, 0, 0, -0.247, 0, 0, 0, -0.247, 0, 0, 0, -0.0784, -0.0283, -0.0264, 0, 0, -0.4, 0, 0, -0.1242, 0.2209, -0.0244, 0, 0, 0, 0, 0, 0, 0, -0, 0, 0.029, 0.103, 0.0803, 0),
    'rtm': (0, 0.18, 0, 0, 0, 0.345, -0.025, 0, 0, 0, 0, 0, 0, -0.45, 0, 0, 0.265, 0, 0, 0, 0.265, 0, 0, 0, 0.09, -0.015, -0.01, 0, 0, -0.425, 0, 0, 0.185, 0.28, -0.03, 0, 0, -0.45, 0, 0, -0.265, 0, 0, 0, -0.265, 0, 0, 0, -0.09, -0.015, -0.01, 0, 0, -0.425, 0, 0, -0.185, 0.28, -0.03, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.03, 0.1185, 0.085, 0),
    'bay': (0, 0.189, 0, 0, 0, 0.3622, -0.0262, 0, 0, 0, 0, 0, 0, -0.4725, 0, 0, 0.2782, 0, 0, 0, 0.2782, 0, 0, 0, 0.0945, -0.0157, -0.0105, 0, 0, -0.4462, 0, 0, 0.1943, 0.294, -0.0315, 0, 0, -0.4725, 0, 0, -0.2782, 0, 0, 0, -0.2782, 0, 0, 0, -0.0945, -0.0157, -0.0105, 0, 0, -0.4462, 0, 0, -0.1943, 0.294, -0.0315, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0314, 0.1297, 0.0884, 0),
}
_MOT_LIMB_FIXED = (  # per limb (right arm, left arm, right leg, left leg): 82C535F0 3x3 rows, hinge axis (82C53530 row 1)
    (((-1.0, 0, 0), (0, 1.0, 0), (0, 0, -1.0)), (0, -1.0, 0)),
    (((1.0, 0, 0), (0, 1.0, 0), (0, 0, 1.0)), (0, 1.0, 0)),
    (((0, 1.0, 0), (-1.0, 0, 0), (0, 0, 1.0)), (-1.0, 0, 0)),
    (((0, -1.0, 0), (-1.0, 0, 0), (0, 0, -1.0)), (-1.0, 0, 0)),
)


# (first channel, root offset (float index), parent, upper, lower, end, upper vector, lower vector) - fighter bones
_MOT_GAME_LIMBS = ((12, 56, "chest", 14, 10, 11, 40, 44), (20, 32, "chest", 8, 4, 5, 16, 20),
                   (28, 48, "hips", 12, 13, 9, 36, 52), (36, 24, "hips", 6, 7, 3, 12, 28))
MOT_FIGHTER_BONES = {"Chest": 0, "Head": 1, "Hips": 2, "LeftFoot": 3, "LeftForeArm": 4, "LeftHand": 5,
                     "LeftUpLeg": 6, "LeftLeg": 7, "LeftArm": 8, "RightFoot": 9, "RightForeArm": 10,
                     "RightHand": 11, "RightUpLeg": 12, "RightLeg": 13, "RightArm": 14,
                     "LeftForeArmTwist": 24, "RightForeArmTwist": 25}


def _mot_sample_game(keys, frame):
    """A track's value at `frame` (60 fps), as the game interpolates it, x 0.0001."""
    t = frame * MOT_TIME_PER_FRAME
    nxt = None
    t0, v0, ex, typ = keys[0]
    for i, k in enumerate(keys):
        t0, v0, ex, typ = k
        nxt = keys[i + 1] if i + 1 < len(keys) else None
        if nxt is None or t < nxt[0]:
            break
    if nxt is None:
        return v0 * MOT_DISTANCE
    d = (nxt[0] - t0) / MOT_TIME_PER_FRAME
    dt = (t - t0) / MOT_TIME_PER_FRAME
    a0, a1 = v0 * MOT_DISTANCE, nxt[1] * MOT_DISTANCE
    dv = a1 - a0
    s16 = lambda h: h - 0x10000 if h & 0x8000 else h
    if typ == 1 or d <= 0:
        c1, c2, c3 = (dv / d if d > 0 else 0.0), 0.0, 0.0
    elif typ == 2:
        q = s16(ex[0]) * 3.0517578125e-05
        c1, c2, c3 = dv / d + q * d, -q, 0.0
    else:
        if typ == 3:
            m0, m1 = s16(ex[0]) * 7.62939453125e-06, s16(ex[1]) * 7.62939453125e-06
        else:
            sb = lambda b: b - 256 if b & 0x80 else b
            m0 = ((sb(ex[1] & 0xFF) << 16) | ex[0]) * 1e-6
            m1 = ((sb(ex[1] >> 8) << 16) | ex[2]) * 1e-6
        sl = dv / d
        c1, c2, c3 = m0, (3.0 * sl - 2.0 * m0 - m1) / d, (m0 + m1 - 2.0 * sl) / (d * d)
    return a0 + dt * (c1 + dt * (c2 + dt * c3))


def _mot_rot(axis, a):
    c, s_ = math.cos(a), math.sin(a)
    m = np.eye(4)
    i, j = ((1, 2), (2, 0), (0, 1))[axis]
    m[i, i], m[i, j], m[j, i], m[j, j] = c, -s_, s_, c
    return m


def _mot_T(v):
    m = np.eye(4)
    m[:3, 3] = v
    return m


def _mot_Rzyx(x, y, z):
    return _mot_rot(2, z) @ _mot_rot(1, y) @ _mot_rot(0, x)


# character ids (doa4.xex 82C5E738) by costume prefix, for the .cat value300
# default (82355340: chr_cat.c default300)
MOT_CHAR_IDS = {"zac": 0, "tin": 1, "jan": 2, "ein": 3, "ryu": 4, "kas": 5, "gen": 6, "hel": 7, "leo": 8,
                "bas": 9, "hak": 10, "hyt": 11, "lei": 12, "aya": 13, "boy": 14, "lis": 15, "alp": 16,
                "tng": 17, "spa": 18, "bra": 19, "cri": 20, "kor": 21, "rtm": 22, "bay": 24}


def mot_twist_factors(cat_path, prefix):
    """(forearm, upper arm) twist factors: the costume's value300 (.cat
    command 0x300, else the character's default) - low byte x 0.1 turns the
    forearm by that share of the hand's twist (830318E8), the next byte x 0.1
    the upper arm by that share of the chest's twist against it (830369EC;
    8241AEA8 / 8241B620..). Emulator-checked: 0x404 -> 0.4 / 0.4."""
    v300 = None
    try:
        d = open(cat_path, "rb").read() if cat_path and os.path.isfile(cat_path) else b""
        if d[:4] == b"CAT\0":
            c = struct.unpack_from(">L", d, 4)[0]
            while 0 < c and c + 8 <= len(d):
                w = struct.unpack_from(">L", d, c)[0]
                if not w:
                    break
                if (w & 0xFFFF) == 0x300:
                    v300 = struct.unpack_from(">L", d, c + 4)[0]
                c += 4 * ((d[c] & 3) + 1)
    except Exception:
        v300 = None
    if v300 is None:
        cid = MOT_CHAR_IDS.get(prefix[:3].lower(), -1)
        v300 = (0x406 if cid == 1 else 0x400 if cid in (3, 4, 6, 8, 9, 0xE, 0x13, 0x15, 0x18) else
                0x405 if cid == 0xF else 0 if cid in (0x11, 0x12) else 0x404)
    return (v300 & 0xFF) * 0.1, ((v300 >> 8) & 0xFF) * 0.1


def _mot_twist_x(R):
    """Angle of a rotation about its local x axis (swing-twist split)."""
    w = math.sqrt(max(1.0 + np.trace(R), 1e-12)) / 2.0
    return 2.0 * math.atan2((R[2, 1] - R[1, 2]) / (4.0 * w), w)


def mot_game_pose(v, skel, bind=None, twist=(0.4, 0.4)):
    """{fighter bone: 4x4 world matrix (column vectors, game axes, ground y = 0)}
    for one frame; v(channel) -> value in metres / radians. bind: {fighter
    bone: 3x3 bind rotation (game axes)} for the upper-arm twist; twist: the
    (forearm, upper arm) factors (mot_twist_factors)."""
    sk = lambda i: np.array(skel[i:i + 3], dtype=np.float64)
    root = np.array((v(0), 0.0, v(2)))
    base = _mot_T((v(0), v(1), v(2)))
    # the motion start (824141F8) hooks file tracks 3-5 to the hips' slot,
    # 6-8 to the chest's, 9-11 to the head's
    hips = base @ _mot_Rzyx(v(3), v(4), v(5))
    chest = hips @ _mot_T(sk(0)) @ _mot_Rzyx(v(6), v(7), v(8))
    head = chest @ _mot_T(sk(4)) @ _mot_Rzyx(v(9), v(10), v(11))
    out = {2: hips, 0: chest, 1: head}
    for L, (c0, ro, par, up, lo, end, o1, o2) in enumerate(_MOT_GAME_LIMBS):
        P = chest if par == "chest" else hips
        r0 = (P @ np.append(sk(ro), 1.0))[:3]
        tgt = np.array((v(c0), v(c0 + 1), v(c0 + 2))) + root
        A, Bz = v(c0 + 6), v(c0 + 7)
        pol = np.array((math.cos(A) * math.sin(Bz), -math.sin(A), math.cos(A) * math.cos(Bz)))
        dvec = tgt - r0
        dist2 = float(dvec @ dvec) + 1e-6
        dist = math.sqrt(dist2)
        dn = dvec / max(np.linalg.norm(dvec), 1e-9)
        ax3 = np.cross(dn, pol)
        r1 = np.cross(ax3, dn)
        F = np.array((dn, r1 / max(np.linalg.norm(r1), 1e-9), ax3 / max(np.linalg.norm(ax3), 1e-9)))   # rows
        L1, L2 = float(np.linalg.norm(sk(o1))), float(np.linalg.norm(sk(o2)))
        ca = (L1 * L1 + dist2 - L2 * L2) / (2 * L1 * dist)
        cb = (L2 * L2 + dist2 - L1 * L1) / (2 * L2 * dist)
        al = 0.0 if ca >= 1 else (math.pi if ca <= -1 else math.acos(ca))
        be = 0.0 if cb >= 1 else (math.pi if cb <= -1 else math.acos(cb))
        fixed, hax = _MOT_LIMB_FIXED[L]
        M0 = np.array(fixed) @ F                         # row-vector rotation (rows = local axes)

        def qrow(a, hax=hax):
            x, y, z = hax
            c, s_ = math.cos(a), math.sin(a)
            t = 1 - c
            return np.array(((t * x * x + c, t * x * y + z * s_, t * x * z - y * s_),
                             (t * y * x - z * s_, t * y * y + c, t * y * z + x * s_),
                             (t * z * x + y * s_, t * z * y - x * s_, t * z * z + c)))
        Mu = qrow(al) @ M0
        knee = r0 + sk(o1) @ Mu
        Ml = qrow(-(al + be)) @ Mu
        endp = knee + sk(o2) @ Ml
        for b_, pos, Mr in ((up, r0, Mu), (lo, knee, Ml)):
            m = np.eye(4)
            m[:3, :3] = Mr.T                              # row-vector -> column
            m[:3, 3] = pos
            out[b_] = m
        out[end] = _mot_T(endp) @ _mot_Rzyx(v(c0 + 3), v(c0 + 4), v(c0 + 5))
    for tw, fa, hd in ((24, 4, 5), (25, 10, 11)):
        # fighter bones 24 / 25: the forearm turned by the hand's full twist
        out[tw] = out[fa] @ _mot_rot(0, _mot_twist_x(out[fa][:3, :3].T @ out[hd][:3, :3]))
    for up, fa, hd in ((8, 4, 5), (14, 10, 11)):
        # the arms share the twist (emulator: forearm = factor x the hand's
        # twist about it, upper arm = factor x the chest's twist against it
        # measured from the bind pose)
        if twist[0]:
            out[fa] = out[fa] @ _mot_rot(0, twist[0] * _mot_twist_x(out[fa][:3, :3].T @ out[hd][:3, :3]))
        if twist[1] and bind is not None and up in bind and 0 in bind:
            K = bind[up].T @ bind[0]
            out[up] = out[up] @ _mot_rot(0, twist[1] * _mot_twist_x(out[up][:3, :3].T @ out[0][:3, :3] @ K.T))
    return out


def _mot_placements(arm_obj, prefix):
    """{fighter bone: placement (4x4, Blender world at rest)} from the model's
    pieces (rigid ones first)."""
    col = _model_col_of_armature(arm_obj)
    if col is None:
        return {}
    src = str(col.get('DOA_TPR_FILE', ""))
    cat = _model_cat(col)
    try:
        raw, _b = _source_tpr_bytes(col, src)
        clean = str(col.get("DOA_MODEL_NAME", os.path.splitext(os.path.basename(src))[0]))
        pieces = _file_pieces(raw, 0x0C, cat, clean, arm_obj)
    except Exception as exc:
        print("DOA4 motion: no piece placements (%s)" % exc)
        return {}
    out = {}
    for pass_ in (0, 1):
        for k, pc in sorted(pieces.items()):
            j = str(pc.get('joint') or "")
            if pc['tier'] != 'high' or not j.startswith(prefix + "-") or (pass_ == 0 and pc.get('blends')):
                continue
            n = j[len(prefix) + 1:]
            if n in MOT_FIGHTER_BONES and MOT_FIGHTER_BONES[n] not in out:
                out[MOT_FIGHTER_BONES[n]] = np.array(pc['placement'], dtype=np.float64)
    for tw, fa in ((24, 4), (25, 10)):
        if fa in out:
            out.setdefault(tw, out[fa])
    return out


def _mot_ground(arm_obj):
    """Distance from the armature origin (the Hips) down to the soles."""
    zs = []
    for ob in bpy.data.objects:
        if ob.type == "MESH" and ob.find_armature() == arm_obj and ob.get("DOA_CAT_MODEL") == 0:
            co = np.empty(len(ob.data.vertices) * 3)
            ob.data.vertices.foreach_get("co", co)
            if len(co):
                zs.append((co.reshape(-1, 3)[:, 2] + ob.matrix_world.translation.z).min())
    return -min(zs) if zs else 0.954
