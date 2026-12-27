"""Putting a motion on the armature."""

import os

import bpy
import numpy as np
from mathutils import Matrix

from .mot_file import MOT_BODY_BONES, MOT_TIME_PER_FRAME, _mot_sample, mot_solve_pose, parse_mot
from .pose import (
    MOT_FIGHTER_BONES, MOT_SKELETONS, _mot_T, _mot_ground, _mot_placements, _mot_sample_game, mot_game_pose,
    mot_twist_factors)
from .shape_keys import _bake_shape_key_tracks, mot_shape_key_tracks
from ..physics.chain_settings import _model_col_of_armature
from ..physics.model_cat import _model_cat
from ..physics.preview import _G_C


def import_mot(filename, arm_obj, slot, start_frame=1):
    """Bake .mot motion `slot` onto arm_obj as an Action (60 fps)."""
    motions = parse_mot(filename)
    if slot not in motions:
        raise ValueError("slot %d is empty in %s (used slots: %s)" % (slot, os.path.basename(filename),
                         ", ".join(str(s) for s in sorted(motions)[:40])))
    ch = motions[slot]
    if len(ch) < 44:
        raise ValueError("motion %d has %d tracks; body motions have 44" % (slot, len(ch)))
    bones = arm_obj.data.bones
    prefix = next((b.name[:-len("-Hips")] for b in bones if b.name.endswith("-Hips") and not b.name.startswith(("lo-", "sh-"))), None)
    if prefix is None:
        raise ValueError("%s has no '<model>-Hips' bone; import a body .tpr (e.g. aya00) first" % arm_obj.name)
    # A connected bone ignores its location keys (its head stays on
    # the parent's tail); the game moves every joint freely - aya04's
    # RightLeg / feet are connected and stayed up to 0.5 m off the game pose
    conn = [b.name for b in bones if b.use_connect and any(
        b.name.startswith(pre) and b.name[len(pre):] in MOT_BODY_BONES for pre in (prefix + "-", "lo-", "sh-"))]
    if conn:
        prev = bpy.context.view_layer.objects.active
        bpy.context.view_layer.objects.active = arm_obj
        if arm_obj.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        bpy.ops.object.mode_set(mode='EDIT')
        for n in conn:
            arm_obj.data.edit_bones[n].use_connect = False
        bpy.ops.object.mode_set(mode='OBJECT')
        bpy.context.view_layer.objects.active = prev
        bones = arm_obj.data.bones
    rest = {n: np.array(bones[prefix + "-" + n].head_local) for n in MOT_BODY_BONES if prefix + "-" + n in bones}
    missing = [n for n in ("Hips", "Chest") if n not in rest]
    if missing:
        raise ValueError("armature is missing body bones: %s" % missing)
    ground = _mot_ground(arm_obj)
    rest_inv = {b.name: np.linalg.inv(np.array(b.matrix_local)) for b in bones}
    order = sorted(bones, key=lambda b: len(b.parent_recursive))
    head_z = rest["Head"][2] if "Head" in rest else None
    def body_key(name):
        for pre in (prefix + "-", "lo-", "sh-"):
            if name.startswith(pre) and name[len(pre):] in MOT_BODY_BONES:
                return name[len(pre):]
        # unclassified bones parented to Chest but sitting inside the head
        # (aya00's eye objects OBJ07/OBJ21) move with the head
        b = bones[name]
        if (head_z is not None and b.parent is not None and b.parent.name == prefix + "-Chest"
                and "DOA_HIELAY_INDEX" in b and b.head_local.z > head_z + 0.05
                and b.get("DOA_SWING_JOINT") is None):
            return "Head"
        return None
    driven_names = {b.name for b in bones if body_key(b.name)}
    length = max(k[-1][0] for k in ch[:44])
    nframes = length // MOT_TIME_PER_FRAME + 1
    loc = {n: np.zeros((nframes, 3)) for n in driven_names if n in bones}
    quat = {n: np.zeros((nframes, 4)) for n in loc}
    skel = MOT_SKELETONS.get(prefix[:3].lower())
    places = _mot_placements(arm_obj, prefix) if skel is not None else {}
    use_game = skel is not None and all(i in places for i in (0, 1, 2))
    if not use_game:
        print("DOA4 import: motion - no game skeleton / pieces for '%s', approximate solver" % prefix)
    C4 = np.array(_G_C)
    C4i = np.linalg.inv(C4)
    bind = {k: (C4 @ m @ C4i)[:3, :3] for k, m in places.items()}
    col_ = _model_col_of_armature(arm_obj)
    twist = mot_twist_factors(_model_cat(col_), prefix)
    Wm = np.array(arm_obj.matrix_world)
    Wmi = np.linalg.inv(Wm)
    lift = _mot_T((0.0, -ground, 0.0))
    for f in range(nframes):
        t = f * MOT_TIME_PER_FRAME
        if use_game:
            G = mot_game_pose(lambda i: _mot_sample_game(ch[i], f), skel, bind, twist)
            deltas = {}
            for n, gi in MOT_FIGHTER_BONES.items():
                if gi in G and gi in places:
                    D = C4i @ lift @ G[gi] @ C4 @ np.linalg.inv(places[gi])
                    deltas[n] = Wmi @ D @ Wm
        else:
            deltas = mot_solve_pose(lambda i: _mot_sample(ch[i], t), lambda n: rest.get(n), ground)
        pm = {}
        for b in order:
            R = np.array(b.matrix_local)
            key = body_key(b.name)
            if key in deltas:
                M = deltas[key] @ R
            elif b.parent is not None:
                M = pm[b.parent.name] @ rest_inv[b.parent.name] @ R
            else:
                M = R
            pm[b.name] = M
            if b.name in loc:
                basis = (rest_inv[b.name] @ M if b.parent is None else
                         np.linalg.inv(rest_inv[b.parent.name] @ R) @ np.linalg.inv(pm[b.parent.name]) @ M)
                mb = Matrix(basis.tolist())
                q = mb.to_quaternion()
                if f and np.dot(quat[b.name][f - 1], q) < 0:
                    q.negate()
                loc[b.name][f] = mb.translation
                quat[b.name][f] = q
    old = arm_obj.animation_data.action if arm_obj.animation_data else None
    if old is not None and "DOA_MOT_SLOT" in old and not old.use_fake_user:
        arm_obj.animation_data.action = None
        if old.users == 0:
            bpy.data.actions.remove(old)   # browsing slots must not pile up actions
    action = bpy.data.actions.new("%s_%03d" % (os.path.splitext(os.path.basename(filename))[0], slot))
    action["DOA_MOT_FILE"] = filename
    action["DOA_MOT_SLOT"] = slot
    arm_obj.animation_data_create()
    arm_obj.animation_data.action = action
    frames = np.arange(nframes, dtype=np.float32) + start_frame
    for name in loc:
        pb = arm_obj.pose.bones[name]
        pb.rotation_mode = "QUATERNION"
        for path, arr in (("location", loc[name]), ("rotation_quaternion", quat[name])):
            for i in range(arr.shape[1]):
                fc = None
                try:
                    fc = action.fcurves.new('pose.bones["%s"].%s' % (name, path), index=i, action_group=name)
                except AttributeError:   # Blender 5 layered actions
                    fc = action.fcurve_ensure_for_datablock(arm_obj, 'pose.bones["%s"].%s' % (name, path),
                                                            index=i, group_name=name)
                fc.keyframe_points.add(nframes)
                co = np.empty(nframes * 2, dtype=np.float32)
                co[0::2] = frames
                co[1::2] = arr[:, i]
                fc.keyframe_points.foreach_set("co", co)
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"
                fc.update()
    _mot_link_followers(arm_obj, prefix)
    try:
        n_sk = _bake_shape_key_tracks(mot_shape_key_tracks(filename, slot, nframes, prefix, _model_cat(col_) or None),
                                      arm_obj, start_frame, action.name)
        if n_sk:
            print("DOA4 import: motion %d -> %d finger / face shape-key curve(s)" % (slot, n_sk))
    except Exception as exc:
        print("DOA4 import: motion %d finger / face keys skipped (%s)" % (slot, exc))
    scene = bpy.context.scene
    scene.render.fps = 60
    scene.frame_start, scene.frame_end = start_frame, start_frame + nframes - 1
    print("DOA4 import: motion %s slot %d -> %d frames on '%s' (ground %.3f m)" %
          (os.path.basename(filename), slot, nframes, arm_obj.name, ground))
    return action


def _mot_follow(owner_arm, pb, target_arm, target_bone):
    """Child Of the target bone, inverse taken at rest, so the follower gets
    the target's motion delta only (the two bones' rest orientations can
    differ - copying the full matrix turned the ayaAA head into the body)."""
    if any(c.type == "CHILD_OF" and c.subtarget == target_bone for c in pb.constraints):
        return
    c = pb.constraints.new("CHILD_OF")
    c.name = "DOA4 motion follow"
    c.target, c.subtarget = target_arm, target_bone
    c.inverse_matrix = (target_arm.matrix_world @ target_arm.data.bones[target_bone].matrix_local).inverted()


def _mot_link_followers(arm_obj, prefix):
    """Separately imported head armatures (ayaAA) follow the animated body
    Head. (LOD bones lo-/sh- are baked directly with the body deltas.)"""
    head = prefix + "-Head"
    if head not in arm_obj.data.bones:
        return
    for ob in bpy.data.objects:
        if ob.type != "ARMATURE" or ob == arm_obj or any(b.name.endswith("-Hips") for b in ob.data.bones):
            continue
        for pb in ob.pose.bones:
            if pb.parent is None and pb.name.endswith("-Head"):
                _mot_follow(ob, pb, arm_obj, head)
