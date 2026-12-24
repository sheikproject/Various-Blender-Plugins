"""The bones of a chain and their frames."""

import numpy as np

from .chain_presets import NEWCHAIN_MAX_JOINTS


def _newchain_frames(root, dirs):
    """The frame the game gives each segment of a vertex chain (8233B068,
    DOA4 Decomp CHR_ChainOutputVertices): segment i ends at root + l0 + ..
    + li; y = -(li + li+1) normalised, z = (1, 0, 0) x y normalised, x =
    y x z. Returns [(3x3 columns x y z, end point, |(1,0,0) x y|)]."""
    out, pos = [], np.array(root, dtype=np.float64)
    n = len(dirs)
    for i in range(n):
        pos = pos + dirs[i]
        t = dirs[i] + (dirs[i + 1] if i + 1 < n else 0.0)
        tl = np.linalg.norm(t)
        y = -t / tl if tl > 0 else -t
        z = np.cross(np.array((1.0, 0.0, 0.0)), y)
        zl = float(np.linalg.norm(z))
        z = z / zl if zl > 0 else z
        x = np.cross(y, z)
        out.append((np.column_stack([x, y, z]), pos.copy(), zl))
    return out


def _is_game_bone(b):
    return ("DOA_HIELAY_INDEX" in b or b.get("DOA_SWING_JOINT") is not None or b.get("DOA_PHYSICS_NODE")
            or b.get("DOA_SWING15_JOINT") is not None or b.get("DOA_RING_NODE") is not None
            or b.get("DOA_SHEET_NODE") is not None or b.get("DOA_TWIST_BONE"))


def _newchain_tail(b, taken=()):
    """The bones that continue a chain below b - its only child,
    that child's only child, ... - stopping at a fork, a game bone or a bone
    already in a chain."""
    out = []
    while True:
        kids = [c for c in b.children if not _is_game_bone(c) and c.name not in taken
                and c.get("DOA_NEWCHAIN") is None]
        if len(kids) != 1 or len(b.children) != 1:
            return out
        b = kids[0]
        out.append(b)


def _newchain_bones(arm_obj):
    """{chain number: [bones in joint order]} of the chains made in Blender
    (bones with DOA_NEWCHAIN / DOA_NEWCHAIN_JOINT). v3.47.0: a chain goes on
    down its last bone's line of single children - aya00_customphysics had
    only each chain's first bone tagged (1-joint chains; vertices weighted to
    the rest were left out)."""
    out = {}
    if arm_obj is None:
        return out
    for b in arm_obj.data.bones:
        if b.get("DOA_NEWCHAIN") is not None:
            out.setdefault(int(b["DOA_NEWCHAIN"]), []).append(b)
    taken = {b.name for lst in out.values() for b in lst}
    for k in out:
        out[k].sort(key=lambda b: int(b.get("DOA_NEWCHAIN_JOINT", 0)))
        more = _newchain_tail(out[k][-1], taken)
        out[k] += more[:max(0, NEWCHAIN_MAX_JOINTS - len(out[k]))]
        taken.update(b.name for b in more)
    return out


def _newchain_joint_map(arm_obj):
    """{bone name: (chain number, joint)} for every bone of a Blender chain."""
    return {b.name: (cid, j) for cid, lst in _newchain_bones(arm_obj).items() for j, b in enumerate(lst)}


def _swing_chain_bones(arm_obj):
    """v3.69.0: {file chain number: [bones in joint order]} of the imported
    swing chains (type 1, "<model>_swingCC_JJ")."""
    out = {}
    if arm_obj is None:
        return out
    for b in arm_obj.data.bones:
        if b.get("DOA_SWING_CHAIN") is not None and b.get("DOA_SWING_JOINT") is not None \
                and b.get("DOA_SWING_CAT_RECORD") is not None:
            out.setdefault(int(b["DOA_SWING_CHAIN"]), []).append(b)
    for k in out:
        out[k].sort(key=lambda b: int(b["DOA_SWING_JOINT"]))
    return out
