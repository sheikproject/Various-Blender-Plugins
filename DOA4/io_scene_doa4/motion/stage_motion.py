"""Motions of a stage: people, animals, vehicles."""

import math
import os
import struct

import bpy
import numpy as np
from mathutils import Matrix

from ..formats.stage_dat import stage_dat_tracks


# ---------------------------------------------------------------------------
# Stage motions: skeletons in stage models (CP / RAY pedestrians,
# PRO crowd, DS / SAF animals, MK villagers and roosters, HEL helicopter ...)
# and their motion tracks in sXX_dat.bin. DOA4 Decomp stg_skel.c: a bone's
# matrix is RotX * RotY * RotZ * T(offset) * parent (row vectors), the root
# RotX * RotY * RotZ * T(track position); bones in depth-first Hie order;
# one track frame per game frame (60 fps).
# ---------------------------------------------------------------------------

def _read_hie_nodes(tpr_path):
    """Hie nodes of an XPR2 model: [(object id, parent node, [children], 4x4 row-vector matrix)]."""
    raw = open(tpr_path, "rb").read()
    if raw[:4] != b"XPR2":
        return []
    u32 = lambda o: struct.unpack_from(">L", raw, o)[0]
    for i in range(u32(0xC)):
        e = 0x10 + 16 * i
        if raw[e:e + 4] != b"USER":
            continue
        r = 0xC + u32(e + 4)
        if raw[r:r + 4] != b"Hie\0":
            continue
        tab = r + u32(r + 0x20)
        nodes = []
        for k in range(u32(r + 0x14)):
            c = r + u32(tab + 4 * k)
            m = struct.unpack_from(">16f", raw, c)
            oid, parent, cc = struct.unpack_from(">HhH", raw, c + 0x40)
            kids = list(struct.unpack_from(">%dH" % cc, raw, c + 0x46)) if cc else []
            nodes.append((oid, parent, kids, m))
        return nodes
    return []


def stage_skeletons(tpr_path):
    """[(root node, [nodes depth first])] for Hie roots with children."""
    nodes = _read_hie_nodes(tpr_path)
    out = []
    for i, (_oid, parent, kids, _m) in enumerate(nodes):
        if parent != -1 or not kids:
            continue
        order, stack = [], [i]
        while stack:
            n = stack.pop()
            order.append(n)
            stack.extend(reversed(nodes[n][2]))
        out.append((i, order))
    return out


def _stg_euler_row(rx, ry, rz, pos):
    """RotX * RotY * RotZ * T(pos) as a 4x4 row-vector matrix (82312288 / 82312358 / 82312428)."""
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    x = np.array([[1, 0, 0, 0], [0, cx, sx, 0], [0, -sx, cx, 0], [0, 0, 0, 1]])
    y = np.array([[cy, 0, -sy, 0], [0, 1, 0, 0], [sy, 0, cy, 0], [0, 0, 0, 1]])
    z = np.array([[cz, sz, 0, 0], [-sz, cz, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    m = x @ y @ z
    m[3, :3] = pos
    return m


def _fcurve(action, owner, path, index, group):
    try:
        fc = action.fcurves.find(path, index=index)
        if fc is None:
            fc = action.fcurves.new(path, index=index, action_group=group)
    except AttributeError:   # Blender 5 layered actions
        fc = action.fcurve_ensure_for_datablock(owner, path, index=index, group_name=group)
    fc.keyframe_points.clear()
    return fc


def import_stage_motion(arm_obj, dat_path, section, root_node=None, start_frame=1):
    """Bake motion track `section` of a sXX_dat.bin onto one stage skeleton
    of arm_obj (the root node given, else the first skeleton the track fits).
    Keys go into the armature's "<stage> motions" action, so every skeleton
    can play its own track. Returns (root node, frames)."""
    raw = open(dat_path, "rb").read()
    track = next((tr for tr in stage_dat_tracks(raw) if tr[0] == section), None)
    if track is None:
        raise ValueError("section %d of %s is not a motion track" % (section, os.path.basename(dat_path)))
    _sec, frames, nbones, off = track
    tpr = arm_obj.get("DOA_TPR_FILE")
    if not tpr or not os.path.isfile(tpr):
        raise ValueError("the armature's model file is missing")
    nodes = _read_hie_nodes(tpr)
    skels = stage_skeletons(tpr)
    if root_node is None:
        fit = [s for s in skels if len(s[1]) == nbones] or [s for s in skels if len(s[1]) >= nbones]
        if not fit:
            raise ValueError("no skeleton in %s has %d bones" % (os.path.basename(tpr), nbones))
        root_node, order = fit[0]
    else:
        order = next((o for r, o in skels if r == root_node), None)
        if order is None:
            raise ValueError("node %d is not a skeleton root" % root_node)
    bone_of = {int(b["DOA_HIELAY_INDEX"]): b.name for b in arm_obj.data.bones if "DOA_HIELAY_INDEX" in b}
    data = np.frombuffer(raw, dtype=">f4", count=frames * (nbones + 1) * 3, offset=off).reshape(frames, nbones + 1, 3)
    A = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)   # game -> Blender
    Ai = A.T
    # bind pose, column convention: world = parent_world @ local
    bind = {}
    for n in order:
        local = np.array(nodes[n][3], dtype=np.float64).reshape(4, 4).T
        par = nodes[n][1]
        bind[n] = (bind[par] @ local) if par in bind else local
    bind_inv = {n: np.linalg.inv(m) for n, m in bind.items()}
    pos_of = {n: np.array(nodes[n][3][12:15]) for n in order}
    rest = {n: np.array(arm_obj.data.bones[bone_of[n]].matrix_local) for n in order if n in bone_of}
    loc = {n: np.zeros((frames, 3)) for n in rest}
    quat = {n: np.zeros((frames, 4)) for n in rest}
    for f in range(frames):
        world, D = {}, {}
        for b, n in enumerate(order):
            rot = data[f, 1 + b] if b < nbones else (0.0, 0.0, 0.0)
            par = nodes[n][1]
            if n == root_node or par not in world:
                local = _stg_euler_row(rot[0], rot[1], rot[2], data[f, 0]).T
                world[n] = local
            else:
                world[n] = world[par] @ _stg_euler_row(rot[0], rot[1], rot[2], pos_of[n]).T
            D[n] = A @ world[n] @ bind_inv[n] @ Ai
            if n not in rest:
                continue
            R = rest[n]
            Dp = D.get(par) if par in D and par in rest else None
            basis = np.linalg.inv(R) @ (np.linalg.inv(Dp) if Dp is not None else np.eye(4)) @ D[n] @ R
            mb = Matrix(basis.tolist())
            l, q, _s = mb.decompose()
            loc[n][f] = l
            if f and np.dot(quat[n][f - 1], q) < 0:
                q = -q
            quat[n][f] = q
    stage = os.path.splitext(os.path.basename(tpr))[0]
    arm_obj.animation_data_create()
    action = arm_obj.animation_data.action
    if action is None or action.get("DOA_STAGE_MOTIONS") is None:
        action = bpy.data.actions.new("%s motions" % stage)
        action["DOA_STAGE_MOTIONS"] = True
        arm_obj.animation_data.action = action
    action["DOA_STAGE_SKEL_%d" % root_node] = int(section)
    fr = np.arange(frames, dtype=np.float32) + start_frame
    for n in rest:
        name = bone_of[n]
        pb = arm_obj.pose.bones[name]
        pb.rotation_mode = "QUATERNION"
        for path, arr in (("location", loc[n]), ("rotation_quaternion", quat[n])):
            for i in range(arr.shape[1]):
                fc = _fcurve(action, arm_obj, 'pose.bones["%s"].%s' % (name, path), i, name)
                fc.keyframe_points.add(frames)
                co = np.empty(frames * 2, dtype=np.float32)
                co[0::2] = fr
                co[1::2] = arr[:, i]
                fc.keyframe_points.foreach_set("co", co)
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"
                fc.update()
    action["DOA_STAGE_LEN"] = max(int(action.get("DOA_STAGE_LEN", 0)), frames)
    scene = bpy.context.scene
    scene.render.fps = 60
    scene.frame_start = start_frame
    scene.frame_end = start_frame + int(action["DOA_STAGE_LEN"]) - 1
    print("DOA4 import: stage motion %s section %d (%d frames, %d bones) on skeleton node %d" %
          (os.path.basename(dat_path), section, frames, nbones, root_node))
    return root_node, frames
