"""Blending the weights where two body parts meet."""

import bpy
import mathutils.kdtree
from bpy.props import FloatProperty

from ..formats.bones import BODY_PARENT


# ---------------------------------------------------------------------------
# Weights - blend the rigid seams of ported meshes
# ---------------------------------------------------------------------------
def blend_waist_weights(ob, arm_obj, band):
    """Chest / Hips by height around the waist joint (the Chest bone's
    head, along its axis): Hips below head - band, Chest above head + band,
    a smoothstep between. Only vertices weighted to nothing but Chest and
    Hips. Rigid models whose upper and lower body overlap without touching
    (AODLARA: jacket hem on Chest down to 10 cm below the joint, the band
    under it on Hips up to 3 cm above it) get no seam from
    blend_joint_weights; this is how the game's own waist pieces (Chest*)
    are weighted. Returns the vertices changed."""
    changed = 0
    for pf in {b.name.split('-', 1)[0] for b in arm_obj.data.bones if "DOA_HIELAY_INDEX" in b}:
        c, h = arm_obj.data.bones.get(pf + "-Chest"), arm_obj.data.bones.get(pf + "-Hips")
        if c is None or h is None:
            continue
        gc, gh = ob.vertex_groups.get(c.name), ob.vertex_groups.get(h.name)
        if gc is None and gh is None:
            continue
        Wa = arm_obj.matrix_world
        head = Wa @ c.head_local
        axis = (Wa.to_3x3() @ (c.tail_local - c.head_local)).normalized()
        W = ob.matrix_world
        ids = {g.index for g in (gc, gh) if g is not None}
        todo = []
        for v in ob.data.vertices:
            gs = [g for g in v.groups if g.weight > 1e-4]
            if not gs or any(g.group not in ids for g in gs):
                continue
            t = (W @ v.co - head).dot(axis)
            if abs(t) >= band:
                continue
            f = (t + band) / (2.0 * band)
            todo.append((v.index, f * f * (3.0 - 2.0 * f)))
        if not todo:
            continue
        gc = gc or ob.vertex_groups.new(name=c.name)
        gh = gh or ob.vertex_groups.new(name=h.name)
        for vi, wc in todo:
            gc.add([vi], wc, 'REPLACE')
            gh.add([vi], 1.0 - wc, 'REPLACE')
        changed += len(todo)
    if changed:
        ob.data.update()
    return changed


def blend_joint_weights(ob, arm_obj, radius):
    """Blend every seam where a vertex 100% on one game joint bone meets one
    100% on its parent joint (BODY_PARENT: Chest/Hips, Head/Chest, Arm/Chest,
    ForeArm/Arm, Hand/ForeArm, UpLeg/Hips, Leg/UpLeg, Foot/Leg). Rigid
    meshes from other games (AODLARA: Lara's body, 367 vertices only on
    Chest, 167 only on Hips) tear open there when the joint bends; the game
    draws a two-bone blend of exactly these pairs (the "*" joint pieces), so
    the exporter keeps blended faces whole. The weight runs from 50/50 on
    the seam to the vertex's own bone at `radius` along the surface
    (smoothstep). Vertices on other bones, already blended ones and
    vertices further away are left alone. Returns the vertices changed."""
    me = ob.data
    prefix = {b.name.split('-', 1)[0] for b in arm_obj.data.bones if "DOA_HIELAY_INDEX" in b}
    pairs = []
    for child, parent in BODY_PARENT.items():
        for pf in prefix:
            c, p_ = "%s-%s" % (pf, child), "%s-%s" % (pf, parent)
            if c in arm_obj.data.bones and p_ in arm_obj.data.bones:
                pairs.append((c, p_))
    names = {vg.index: vg.name for vg in ob.vertex_groups}
    n = len(me.vertices)
    # each vertex: its single bone (weight ~1, nothing else), else None
    single = [None] * n
    for v in me.vertices:
        gs = [(names.get(g.group), g.weight) for g in v.groups if g.weight > 1e-4]
        if len(gs) == 1 and gs[0][1] > 0.99:
            single[v.index] = gs[0][0]
    co = [v.co.copy() for v in me.vertices]
    adj = [[] for _ in range(n)]
    for e in me.edges:
        a, b = e.vertices
        L = (co[a] - co[b]).length
        adj[a].append((b, L))
        adj[b].append((a, L))
    import heapq
    new_w = {}
    for c, p_ in pairs:
        side = [single[i] if single[i] in (c, p_) else None for i in range(n)]
        dist = [float('inf')] * n
        heap = []
        for a in range(n):
            if side[a] is None:
                continue
            for b, L in adj[a]:
                if side[b] is not None and side[b] != side[a] and L * 0.5 < dist[a]:
                    dist[a] = L * 0.5
        # separate islands that touch (a jacket in two parts): vertices of
        # the two bones within a few millimetres count as the seam too
        cs = [i for i in range(n) if side[i] == c]
        ps = [i for i in range(n) if side[i] == p_]
        if cs and ps:
            kd = mathutils.kdtree.KDTree(len(ps))
            for i in ps:
                kd.insert(co[i], i)
            kd.balance()
            gap = max(0.003, radius * 0.1)
            for a in cs:
                _q, b, d_ = kd.find(co[a])
                if b is not None and d_ <= gap:
                    dist[a] = min(dist[a], d_ * 0.5)
                    dist[b] = min(dist[b], d_ * 0.5)
        for a in range(n):
            if dist[a] < float('inf'):
                heapq.heappush(heap, (dist[a], a))
        while heap:
            d0, a = heapq.heappop(heap)
            if d0 > dist[a] or d0 >= radius:
                continue
            for b, L in adj[a]:
                if side[b] == side[a] and d0 + L < dist[b]:
                    dist[b] = d0 + L
                    heapq.heappush(heap, (dist[b], b))
        for a in range(n):
            if side[a] is None or dist[a] >= radius or a in new_w:
                continue
            f = dist[a] / radius
            own = 0.5 + 0.5 * (f * f * (3.0 - 2.0 * f))
            other = p_ if side[a] == c else c
            new_w[a] = ((side[a], own), (other, 1.0 - own))
    if not new_w:
        return 0
    groups = {vg.name: vg for vg in ob.vertex_groups}
    for a, ws in new_w.items():
        for name, w in ws:
            vg = groups.get(name) or ob.vertex_groups.new(name=name)
            groups[name] = vg
            vg.add([a], w, 'REPLACE')
    me.update()
    return len(new_w)


class DOA_OT_blend_joints(bpy.types.Operator):
    bl_idname = "doa.blend_joints"
    bl_label = "Blend Joint Weights"
    bl_description = ("Smooth the weights where two body parts meet (waist, neck, arms, legs), so the joint "
                      "bends and does not tear open. For models from other games whose parts are weighted to one "
                      "bone only")
    bl_options = {'REGISTER', 'UNDO'}

    radius: FloatProperty(name="Blend Width", default=0.04, min=0.002, soft_max=0.2, unit='LENGTH',
                          description="How far from the seam, along the surface, the blend reaches on each side")
    waist: FloatProperty(name="Waist Band", default=0.08, min=0.0, soft_max=0.25, unit='LENGTH',
                         description="Chest / Hips blend by height: how far above and below the waist joint "
                                     "(Chest bone's head). 0: off")

    @classmethod
    def poll(cls, context):
        return any(o.type == 'MESH' for o in context.selected_objects)

    def execute(self, context):
        total, used = 0, []
        for ob in context.selected_objects:
            if ob.type != 'MESH':
                continue
            arm = ob.find_armature() or (ob.parent if ob.parent and ob.parent.type == 'ARMATURE' else None)
            if arm is None:
                continue
            k = blend_waist_weights(ob, arm, self.waist) if self.waist > 0 else 0
            k += blend_joint_weights(ob, arm, self.radius)
            if k:
                total += k
                used.append(ob.name)
        if not total:
            self.report({'WARNING'}, "No rigid seam between two game joints found on the selected meshes")
            return {'CANCELLED'}
        self.report({'INFO'}, "Blended %d vertices on %s" % (total, ", ".join(used)))
        return {'FINISHED'}
