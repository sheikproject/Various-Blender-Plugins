"""Bone names of a fighter and how they connect."""

import bpy
from mathutils import Vector


# ---------------------------------------------------------------------------
# CAT parsing
# ---------------------------------------------------------------------------

BONES_NAMES = [
    "Chest", "Head", "Hips", "LeftFoot", "LeftForeArm", "LeftHand",
    "LeftUpLeg", "LeftLeg", "LeftArm", "RightFoot", "RightForeArm",
    "RightHand", "RightUpLeg", "RightLeg", "RightArm", "Unknown0",
    "LeftShoulder", "LeftEyeBall", "LeftToe", "Neck", "RightShoulder",
    "RightEyeBall", "RightToe", "Waist", "LeftForeArm", "RightForeArm",
    "unk1a", "unk1b", "unk1c", "unk1d", "unk1e", "unk1f",
    "LeftForeArm", "RightForeArm",
]
BONES_UNCONNECTED = {6, 0xC, 8, 0xE, 0x11, 0x15}


# Forearm meshes and wrist pieces blend toward a wrist-end influence that is
# not in the HieLay skeleton (seam-verified on aya00: forearm w1 and Hand* w1
# coincide at the wrist) - a forearm twist. v3.22.1 adds it as a bone.
TWIST_OF = {"LeftForeArm": "LeftForeArmTwist", "RightForeArm": "RightForeArmTwist",
            "LeftHand": "LeftForeArmTwist", "RightHand": "RightForeArmTwist"}


def _add_twist_bones(arm_obj, prefix):
    names = [(prefix + "-" + fa, prefix + "-" + fa + "Twist", prefix + "-" + hd)
             for fa, hd in (("LeftForeArm", "LeftHand"), ("RightForeArm", "RightHand"))]
    names = [n for n in names if n[0] in arm_obj.data.bones and n[2] in arm_obj.data.bones
             and n[1] not in arm_obj.data.bones]
    if not names:
        return
    prev = bpy.context.view_layer.objects.active
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_obj.data.edit_bones
    for fa, tw, hd in names:
        b = eb.new(tw)
        b.head = eb[hd].head.copy()
        axis = eb[hd].head - eb[fa].head
        b.tail = b.head + (axis.normalized() * 0.03 if axis.length > 1e-6 else Vector((0, 0, 0.03)))
        b.parent = eb[fa]
        b["DOA_TWIST_BONE"] = True
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.objects.active = prev


# Body hierarchy used by joint-piece blend weights (seam-verified).
BODY_PARENT = {
    "Chest": "Hips", "Head": "Chest",
    "LeftArm": "Chest", "LeftForeArm": "LeftArm", "LeftHand": "LeftForeArm",
    "RightArm": "Chest", "RightForeArm": "RightArm", "RightHand": "RightForeArm",
    "LeftUpLeg": "Hips", "LeftLeg": "LeftUpLeg", "LeftFoot": "LeftLeg",
    "RightUpLeg": "Hips", "RightLeg": "RightUpLeg", "RightFoot": "RightLeg",
}
END_BONES = {
    3: (0, -0.1, 0.25),
    9: (0, -0.1, 0.25),
    0x11: (0, 0, 0.035),
    0x15: (0, 0, 0.035),
    0xB: (-0.2, 0, 0),
    5: (0.2, 0, 0),
    1: (0, 0.1, 0),
}
FORCED_PARENT = {
    0: 2, 6: 2, 0xC: 2, 0x11: 1, 0x15: 1,
    1: 0, 7: 6, 0xD: 0xC, 3: 7, 9: 0xD,
}
