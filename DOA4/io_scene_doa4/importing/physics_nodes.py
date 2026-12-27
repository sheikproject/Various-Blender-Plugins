"""Weights for meshes the game moves with physics points."""

import bpy
import numpy as np
from mathutils import Vector

from ..exporting.scene import _iter_model_objects
from ..formats.bones import BONES_NAMES
from .armature import _assign_bone_collections, attach_armature


def _phys_mesh_slots(model_collection):
    """(TPR object, decl) -> imported mesh object."""
    out = {}
    for ob in _iter_model_objects(model_collection):
        if ob.type == "MESH" and "DOA_OBJECT_INDEX" in ob and "DOA_DECL_INDEX" in ob:
            out.setdefault((int(ob["DOA_OBJECT_INDEX"]), int(ob["DOA_DECL_INDEX"])), ob)
    return out


def _phys_world(ob, cache):
    if ob.name not in cache:
        flat = np.empty(len(ob.data.vertices) * 3)
        ob.data.vertices.foreach_get("co", flat)
        M = np.array(ob.matrix_world)
        cache[ob.name] = flat.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    return cache[ob.name]


def _phys_group_verts(mesh_by_slot, obj, grp, cache):
    """A .cat vertex word group (decl << 24 | byte offset) of TPR object
    `obj` -> ([(mesh object, vertex index)], world position of the first),
    or None when a word does not land on an imported vertex."""
    pairs = []
    for w in grp:
        ob = mesh_by_slot.get((obj, (w >> 24) & 0x7F))
        vs = int(ob.get("DOA_VSIZE", 0)) if ob is not None else 0
        off = w & 0xFFFFFE
        if not vs or off % vs or off // vs >= len(ob.data.vertices):
            return None
        pairs.append((ob, off // vs))
    if not pairs:
        return None
    return pairs, _phys_world(pairs[0][0], cache)[pairs[0][1]]


def _phys_weight_rigid(arm_obj, assign):
    """assign {mesh object: {bone name: [vertex index]}}: those vertices lose
    their other groups and get weight 1.0 on the bone (the game writes them
    from that physics node); every other vertex keeps its skinning."""
    for ob, per_bone in assign.items():
        allv = sorted({i for v in per_bone.values() for i in v})
        for vg in ob.vertex_groups:
            vg.remove(allv)
        for bname, vids in per_bone.items():
            vg = ob.vertex_groups.get(bname) or ob.vertex_groups.new(name=bname)
            vg.add(sorted(set(vids)), 1.0, "REPLACE")
        if not any(m.type == "ARMATURE" for m in ob.modifiers):
            attach_armature(ob, arm_obj)


def _phys_node_import(arm_obj, cleanname, label, recs, mesh_by_slot, hieidx_to_bonename, HieLays):
    """Bones for node physics (type 2 sheets, type 5 rings; v3.39.0): one
    bone per node at its vertices (the game writes the node's position, or
    node + frame * offset, into them), each listed vertex weighted 1.0 to it.
    recs: [{record, bone, object, nodes, chain_cols (0 = every node hangs
    from the fighter bone, else nodes in rows of that many, each row hanging
    from the one before), tag}]."""
    cache, plans = {}, []
    for si, rc in enumerate(recs):
        fighter = "%s-%s" % (cleanname, BONES_NAMES[rc["bone"]]) if rc["bone"] < len(BONES_NAMES) else None
        if fighter is None or fighter not in arm_obj.data.bones:
            fighter = next((hieidx_to_bonename.get(_hi) for _hi, _h in enumerate(HieLays)
                            if _h[0] == rc["object"]), None)
        nodes, bad, total = [], 0, 0
        for lst in rc["nodes"]:
            pairs, pos = [], []
            for _e, grp in lst:
                total += 1
                hit = _phys_group_verts(mesh_by_slot, rc["object"], grp, cache)
                if hit is None:
                    bad += 1
                    continue
                pairs += hit[0]
                pos += [_phys_world(o, cache)[i] for o, i in hit[0]]
            nodes.append((pairs, np.mean(pos, axis=0) if pos else None))
        if not total or bad > 0.02 * total or fighter is None or fighter not in arm_obj.data.bones:
            print("DOA4 import: %s %d (CAT @0x%X, object %d) - %s" % (
                label, si, rc["record"], rc["object"],
                "no vertices" if not total else "%d of %d vertex groups not in the object" % (bad, total)
                if bad > 0.02 * total else "bone not found"))
            continue
        plans.append((si, rc, fighter, nodes))
    if not plans:
        return 0
    bpy.context.view_layer.objects.active = arm_obj
    arm_obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_obj.data.edit_bones
    Minv = arm_obj.matrix_world.inverted()
    names = {}
    for si, rc, fighter, nodes in plans:
        C = rc["chain_cols"]
        fb = eb[fighter]
        down = (fb.tail - fb.head).normalized() if (fb.tail - fb.head).length > 1e-6 else Vector((0, 0, -1))
        heads = [Minv @ Vector(p) if p is not None else None for _pairs, p in nodes]
        for k in range(len(nodes)):            # nodes without vertices: next to their neighbours
            if heads[k] is None:
                near = [j for j in range(len(nodes)) if heads[j] is not None and (not C or j % C == k % C)]
                near = near or [j for j in range(len(nodes)) if heads[j] is not None]
                heads[k] = heads[min(near, key=lambda j: abs(j - k))].copy() if near else fb.head.copy()
        # A sheet's strands (the way it hangs) are the runs of
        # `cols` consecutive nodes (jan00: k -> k+1 steps 4.7 cm down the
        # leg, k -> k+cols 0.4 cm: round it); the other way round when the
        # data says so. Before, rows hung from the row beside them.
        along_k = True
        if C and len(nodes) > C:
            st1 = [abs((heads[k + 1] - heads[k]).normalized().dot(down)) for k in range(len(nodes) - 1)
                   if (k + 1) % C and (heads[k + 1] - heads[k]).length > 1e-6]
            stC = [abs((heads[k + C] - heads[k]).normalized().dot(down)) for k in range(len(nodes) - C)
                   if (heads[k + C] - heads[k]).length > 1e-6]
            along_k = not st1 or not stC or np.mean(st1) >= np.mean(stC)
        for k in range(len(nodes)):
            if C:
                if along_k:
                    strand, j = divmod(k, C)
                    prev_k = k - 1 if j else None
                    next_k = k + 1 if j + 1 < C and k + 1 < len(nodes) else None
                else:
                    j, strand = divmod(k, C)
                    prev_k = k - C if k >= C else None
                    next_k = k + C if k + C < len(nodes) else None
                bname = "%s_%s%02d_s%02d_%02d" % (cleanname, label, si, strand, j)
                tail = heads[next_k] if next_k is not None else None
                if tail is None or (tail - heads[k]).length < 1e-4:
                    step = (heads[k] - heads[prev_k]) if prev_k is not None else down * 0.03
                    tail = heads[k] + (step if step.length > 1e-4 else down * 0.03)
            else:
                prev_k = None
                bname = "%s_%s%02d_%02d" % (cleanname, label, si, k)
                tail = heads[k] + down * 0.03
            b = eb.get(bname) or eb.new(bname)
            b.head, b.tail = heads[k], tail
            if not C:
                b.align_roll(fb.z_axis)              # rings turn with their bone
            b.parent = eb[names[(si, prev_k)]] if prev_k is not None else fb
            b["DOA_%s_RECORD" % label.upper()] = int(rc["record"])
            b["DOA_%s_NODE" % label.upper()] = k
            names[(si, k)] = bname
    bpy.ops.object.mode_set(mode="OBJECT")
    _assign_bone_collections(arm_obj)
    made = 0
    for si, rc, fighter, nodes in plans:
        assign = {}
        for k, (pairs, _p) in enumerate(nodes):
            for ob, vi in pairs:
                assign.setdefault(ob, {}).setdefault(names[(si, k)], []).append(vi)
        _phys_weight_rigid(arm_obj, assign)
        nv = sum(len(set(v)) for d in assign.values() for v in d.values())
        made += len(nodes)
        print("DOA4 import: %s %d (CAT @0x%X) on %s -> %s: %d node bones, %d vertices bound exactly" % (
            label, si, rc["record"], fighter, ", ".join("'%s'" % o.name for o in assign), len(nodes), nv))
    return made


def _rigid_fit(src, dst):
    """Best rotation R and translation t with dst ~ R @ src + t (Kabsch).
    Returns (R, t, max_residual)."""
    pc, qc = src.mean(axis=0), dst.mean(axis=0)
    U, _S, Vt = np.linalg.svd((src - pc).T @ (dst - qc))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    t = qc - R @ pc
    return R, t, float(np.abs(src @ R.T + t - dst).max())


def _rigid_icp(source_xyz, target_xyz, iters=25):
    """Iterative Closest Point: find the rigid rotation+translation that
    best aligns source_xyz onto target_xyz (both Nx3/Mx3 numpy arrays,
    N need not equal M), returning the ALIGNED source points plus the
    (R, t) found (aligned = source @ R.T + t).

    NOT currently called by the MPV/MPP shape-key pipeline below (see
    the v3.17.5 changelog) - the "glitched"/"really wrong" shape key
    this was written to fix turned out to be caused by matching against
    the wrong object entirely; once the right object was found, zero
    rotation was needed on this file's data. Left in place, still
    tested and working, since a genuinely rotated morph target on some
    other file remains plausible and this is the tool for that case if
    one turns up - not dead code, just not currently on the hot path.

    Written from scratch with plain numpy (broadcasting for the nearest-
    neighbor step, SVD/Kabsch for the rotation fit) rather than
    scipy.spatial.cKDTree - scipy is not reliably bundled with Blender's
    Python the way numpy has been since 2.80, and these point counts
    (low thousands at most) are small enough that an O(N*M) distance
    matrix per iteration is fine.
    """
    src = source_xyz.astype(np.float64).copy()
    R_total = np.eye(3)
    t_total = np.zeros(3)
    for _ in range(iters):
        # nearest target point for every source point, via a full
        # distance matrix - fine at these sizes, no spatial index needed
        d2 = ((src[:, None, :] - target_xyz[None, :, :]) ** 2).sum(axis=2)
        nearest_idx = d2.argmin(axis=1)
        matched = target_xyz[nearest_idx]

        src_c = src.mean(axis=0)
        mt_c = matched.mean(axis=0)
        H = (src - src_c).T @ (matched - mt_c)
        U, S, Vt = np.linalg.svd(H)
        d = np.sign(np.linalg.det(Vt.T @ U.T))
        D = np.diag([1.0, 1.0, d])
        R = Vt.T @ D @ U.T
        t = mt_c - R @ src_c

        src = (R @ src.T).T + t
        R_total = R @ R_total
        t_total = R @ t_total + t
    return src, R_total, t_total
