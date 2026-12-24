"""Buttons for cloth."""

import bpy
from bpy.props import BoolProperty, EnumProperty

from .cat_edit import _cloth_twins
from .chain_settings import CLOTH_PRESET_ITEMS
from .cloth import _cloth_pin_segments, _seg_dist
from .cloth_format import CLOTH_PART_GROUP, CLOTH_PIN_GROUP
from .model_cat import _doa_body_armature


def _cloth_auto_pins(ob, arm_obj, part=None):
    """Pins for each separate piece of the cloth (part: vertex
    indices that are cloth, None = the whole mesh): its vertices joined by
    an edge to the rigid rest of the mesh, else the ones nearest the
    cloth's body bone (the edge it hangs from)."""
    me = ob.data
    part = set(range(len(me.vertices))) if part is None else set(part)
    adj = {i: set() for i in part}
    touch = set()
    for e in me.edges:
        a, b_ = e.vertices
        if a in part and b_ in part:
            adj[a].add(b_)
            adj[b_].add(a)
        elif a in part:
            touch.add(a)
        elif b_ in part:
            touch.add(b_)
    # Next to the cloth's bone or its parent (a sleeve along the
    # whole arm hangs on both)
    segs = _cloth_pin_segments(ob, arm_obj) if arm_obj is not None else []
    # A sleeve on the forearm hangs from the shoulder (hak08)
    sleeve = len(segs) > 1 and segs[0][0].endswith("ForeArm")

    def dist(i):
        p = ob.matrix_world @ me.vertices[i].co
        if not segs:
            return -p.z
        return min(_seg_dist(p, A, B) for _n, A, B in segs)
    # pieces that touch (closer than a third of a typical edge - TR2 Lara's
    # ponytail segments, 2-3 mm apart) count as one, as the export welds them
    from mathutils import kdtree
    co = {i: me.vertices[i].co for i in part}
    el = sorted((co[a] - co[b_]).length for a in adj for b_ in adj[a] if a < b_)
    tol = min(0.02, 0.35 * el[len(el) // 2]) if el else 0.0
    if tol > 0:
        kd = kdtree.KDTree(len(part))
        for i in part:
            kd.insert(co[i], i)
        kd.balance()
        for i in part:
            for _c, j, _d in kd.find_range(co[i], tol):
                if j != i:
                    adj[i].add(j)
    pins, seen = [], set()
    for s0 in sorted(part):
        if s0 in seen:
            continue
        isl, st = [], [s0]
        seen.add(s0)
        while st:
            x = st.pop()
            isl.append(x)
            for y in adj[x]:
                if y not in seen:
                    seen.add(y)
                    st.append(y)
        edge = [i for i in isl if i in touch]
        if edge:
            pins += edge
            continue
        if sleeve:
            # The sleeve's edge along the arm
            dv = {i: dist(i) for i in isl}
            d0_ = min(dv.values())
            # Hung from the upper arm (hak08): its edge along the upper arm
            ring = [i for i in isl if dv[i] <= d0_ + 0.06 and _seg_dist(ob.matrix_world @ me.vertices[i].co,
                                                                       segs[1][1], segs[1][2])
                    <= _seg_dist(ob.matrix_world @ me.vertices[i].co, segs[0][1], segs[0][2])]
            if len(ring) >= 2:
                pins += ring
                continue
        ds = {i: dist(i) for i in isl}
        lo, hi = min(ds.values()), max(ds.values())
        cut = lo + max(0.005, 0.1 * (hi - lo))
        pins += [i for i, d in ds.items() if d <= cut]
    return pins


class DOA_OT_make_cloth(bpy.types.Operator):
    """The selected meshes move as MULTI_CLOTH (the game's cloth for
    long hair, sleeves, skirts, capes): every vertex becomes a cloth node,
    the mesh's edges its springs; the vertices in the DOA_CLOTH_PIN group
    hang on the body bone. In Edit Mode the selected vertices are the pins,
    else the ones nearest the body bone."""
    bl_idname = "doa.make_cloth"
    bl_label = "Make Cloth"
    bl_description = ("Make the selected meshes move like cloth in game. In Edit Mode only the selected vertices "
                      "become cloth. The edge that touches the body is held in place (pinned) by itself")
    bl_options = {'REGISTER', 'UNDO'}
    clear: BoolProperty(name="Clear", default=False)

    @classmethod
    def poll(cls, context):
        return any(o.type == 'MESH' for o in context.selected_objects) or (
            context.active_object is not None and context.active_object.type == 'MESH')

    def execute(self, context):
        obs = [o for o in context.selected_objects if o.type == 'MESH']
        act = context.active_object
        if act is not None and act.type == 'MESH' and act not in obs:
            obs.append(act)
        if self.clear:
            was_edit_ = act is not None and act.mode == 'EDIT'
            if was_edit_:
                bpy.ops.object.mode_set(mode='OBJECT')
            for o in obs:
                for k in ("DOA_CLOTH", "DOA_CLOTH_PRESET", "DOA_CLOTH_GRAVITY", "DOA_CLOTH_DAMPING", "DOA_CLOTH_WIND"):
                    if k in o:
                        del o[k]
                for gname in (CLOTH_PIN_GROUP, CLOTH_PART_GROUP):
                    if o.vertex_groups.get(gname) is not None:
                        o.vertex_groups.remove(o.vertex_groups[gname])
            if was_edit_:
                bpy.ops.object.mode_set(mode='EDIT')
            self.report({'INFO'}, "%d mesh(es) no longer cloth" % len(obs))
            return {'FINISHED'}
        edit_sel = {}
        was_edit = act is not None and act.mode == 'EDIT'
        if was_edit:
            bpy.ops.object.mode_set(mode='OBJECT')
            for o in obs:
                edit_sel[o.name] = [v.index for v in o.data.vertices if v.select]
        arm = _doa_body_armature(context)
        used = {int(o["DOA_CLOTH"]) for o in bpy.data.objects if o.get("DOA_CLOTH") is not None}
        msgs = []
        for o in obs:
            if o.get("DOA_CLOTH") is None:
                n = 1
                while n in used:
                    n += 1
                used.add(n)
                o["DOA_CLOTH"] = n
                o["DOA_CLOTH_PRESET"] = "auto"
                o["DOA_CLOTH_GRAVITY"] = -1.0
                o["DOA_CLOTH_DAMPING"] = -1.0
                o["DOA_CLOTH_WIND"] = -1.0
            # An Edit Mode selection is the cloth part (it used to be
            # the pins: aya01's sleeves were pinned still and the forearm
            # skin simulated)
            part = edit_sel.get(o.name) or None
            pg_ = o.vertex_groups.get(CLOTH_PART_GROUP)
            if part is not None:
                if pg_ is None:
                    pg_ = o.vertex_groups.new(name=CLOTH_PART_GROUP)
                pg_.remove(list(range(len(o.data.vertices))))
                pg_.add(part, 1.0, 'REPLACE')
            elif pg_ is not None and o.name in edit_sel:
                o.vertex_groups.remove(pg_)      # Edit Mode, nothing selected: the whole mesh
            elif pg_ is not None:
                part = [v.index for v in o.data.vertices if any(g.group == pg_.index and g.weight >= 0.5
                                                                for g in v.groups)]
            if part:        # The inside layer of double-sided cloth too
                tw_ = sorted(_cloth_twins(o.data, part))
                if tw_:
                    part = sorted(set(part) | set(tw_))
                    pg_.add(tw_, 1.0, 'REPLACE')
            pins = _cloth_auto_pins(o, arm, part)
            vg = o.vertex_groups.get(CLOTH_PIN_GROUP)
            if vg is None:
                vg = o.vertex_groups.new(name=CLOTH_PIN_GROUP)
            vg.remove(list(range(len(o.data.vertices))))
            vg.add(pins, 1.0, 'REPLACE')
            msgs.append("%s: %d cloth vertices, %d pinned" % (o.name, len(part) if part else len(o.data.vertices),
                                                               len(pins)))
        if was_edit:
            bpy.ops.object.mode_set(mode='EDIT')
        self.report({'INFO'}, "; ".join(msgs))
        return {'FINISHED'}


class DOA_OT_cloth_pin(bpy.types.Operator):
    """The selected vertices (Edit Mode) are the cloth's pins"""
    bl_idname = "doa.cloth_pin"
    bl_label = "Pin Selected"
    bl_description = "The selected vertices stay fixed to the body, and the rest of the cloth hangs from them"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        o = context.active_object
        return o is not None and o.type == 'MESH' and o.mode == 'EDIT' and o.get("DOA_CLOTH") is not None

    def execute(self, context):
        o = context.active_object
        bpy.ops.object.mode_set(mode='OBJECT')
        sel = [v.index for v in o.data.vertices if v.select]
        vg = o.vertex_groups.get(CLOTH_PIN_GROUP) or o.vertex_groups.new(name=CLOTH_PIN_GROUP)
        vg.remove(list(range(len(o.data.vertices))))
        vg.add(sel, 1.0, 'REPLACE')
        bpy.ops.object.mode_set(mode='EDIT')
        self.report({'INFO'}, "%d pinned" % len(sel))
        return {'FINISHED'}


class DOA_OT_cloth_wind_add(bpy.types.Operator):
    """Cloth made before the Wind setting existed gets it (-1 = the preset's)"""
    bl_idname = "doa.cloth_wind_add"
    bl_label = "Add Wind Setting"
    bl_description = "This cloth was made with an older version of the plugin: add the Wind slider to it"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        for o in set(context.selected_objects) | {context.active_object}:
            if o is not None and o.get("DOA_CLOTH") is not None and "DOA_CLOTH_WIND" not in o:
                o["DOA_CLOTH_WIND"] = -1.0
        return {'FINISHED'}


class DOA_OT_cloth_preset(bpy.types.Operator):
    """Which shipped cloth the settings and collision shapes come from"""
    bl_idname = "doa.cloth_preset"
    bl_label = "Cloth Preset"
    bl_description = "Which cloth of the game this one moves and collides like"
    bl_options = {'REGISTER', 'UNDO'}
    preset: EnumProperty(name="Preset", items=CLOTH_PRESET_ITEMS)

    def execute(self, context):
        for o in set(context.selected_objects) | {context.active_object}:
            if o is not None and o.get("DOA_CLOTH") is not None:
                o["DOA_CLOTH_PRESET"] = self.preset
                if "DOA_CLOTH_WIND" not in o:
                    o["DOA_CLOTH_WIND"] = -1.0
        return {'FINISHED'}
