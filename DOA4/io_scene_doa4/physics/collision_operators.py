"""Buttons for those collision shapes."""

from collections import Counter
import os

import bpy
import numpy as np
from bpy.props import EnumProperty

from ..exporting.scene import _body_bone, _iter_collection_tree, _iter_model_objects, _mesh_tier
from ..formats.bones import BONES_NAMES
from ..formats.cat_physics import parse_cat_pendulums
from .chain_bones import _newchain_bones, _newchain_joint_map
from .chain_settings import _model_col_of_armature
from .collision_shapes import (
    COLL_SHAPE_NAMES, COLL_VIRTUAL_BONES, _coll_bone_frame, _coll_clean_name, _coll_shape_points,
    _newchain_coll_plan, parse_cat_collision_lists)
from .model_cat import _doa_part_armature, _model_cat


# Physics collision shapes - which ones a chain uses, new ones
COLL_LIMB_VIRTUAL = {v[0]: k for k, v in COLL_VIRTUAL_BONES.items()}      # fighter bone -> virtual limb bone
COLL_SHAPE_ITEMS = [("2", "Capsule", "Keeps points out of a capsule (limbs, neck)"),
                    ("4", "Ellipsoid", "Keeps points out of an ellipsoid (torso, head, hips)"),
                    ("3", "Sphere", "Keeps points out of a sphere"),
                    ("7", "Cone", "Keeps points out of a tapered capsule along the limb"),
                    ("1", "Rounded box", "Keeps points out of a box with rounded edges"),
                    ("0", "Box", "Keeps points out of a box"),
                    ("6", "Inside capsule", "Keeps points INSIDE a capsule"),
                    ("5", "Keep-inside box", "Keeps points INSIDE a box (clamp)")]
_COLL_MARK = {}
_COLL_TARGET_ITEMS = []


def _coll_model_info(arm_obj):
    """(model collection, clean name, objects, .cat bytes the import read)."""
    col = _model_col_of_armature(arm_obj)
    if col is None:
        return None, "", [], b''
    cat = _model_cat(col)
    try:
        catb = open(cat, 'rb').read() if cat and os.path.isfile(cat) else b''
    except OSError:
        catb = b''
    clean = str(col.get("DOA_CLEAN_NAME", "")) or _coll_clean_name(arm_obj)
    return col, clean, list(_iter_model_objects(col)), catb


def _coll_list_names(arm_obj, catb):
    """{list offset: (number as the import named it, users text)}."""
    lists = parse_cat_collision_lists(catb) if catb else {}
    try:
        fch = parse_cat_pendulums(None, data=catb) if catb else []
    except Exception:
        fch = []
    rec_ci = {int(c['record']): i for i, c in enumerate(fch)}
    out = {}
    for li, (lo, ent) in enumerate(sorted(lists.items())):
        ch = sorted({rec_ci[r] for k, r, _f in ent['owners'] if k == 1 and r in rec_ci})
        ns = sum(1 for k, _r, _f in ent['owners'] if k == 2)
        txt = ", ".join(([("swing chain%s " % ("s" if len(ch) > 1 else "")) + " ".join(str(c) for c in ch)]
                         if ch else []) + (["%d sheet%s" % (ns, "s" if ns > 1 else "")] if ns else []))
        out[lo] = (li, txt or "unused")
    return out


def _coll_target_items(self, context):
    arm = _doa_part_armature(context)
    items = []
    if arm is not None:
        # Only targets that exist; the active bone's chain first
        _c, _n, _o, catb = _coll_model_info(arm)
        names = _coll_list_names(arm, catb)
        act = arm.data.bones.active
        first = []
        if act is not None:
            jm = _newchain_joint_map(arm)
            if act.name in jm:
                first.append('C%d' % jm[act.name][0])
            rec = None
            b_ = act
            while b_ is not None and rec is None:
                rec = b_.get("DOA_SWING_CAT_RECORD", b_.get("DOA_SHEET_RECORD"))
                b_ = b_.parent
            if rec is not None:
                for lo, ent in (parse_cat_collision_lists(catb) if catb else {}).items():
                    if any(r == int(rec) for _k, r, _f in ent['owners']):
                        first.append('L%d' % lo)
        nc = _newchain_bones(arm)
        if nc:
            items.append(('NEW', "All chains made in Blender", "The chains made in Blender (now and later) "
                                                               "collide with it; they get a list of their own"))
            for cid in sorted(nc):
                items.append(('C%d' % cid, "Chain %d (made in Blender)" % cid, "Only this chain collides with it"))
        for lo, (li, txt) in sorted(names.items(), key=lambda kv: kv[1][0]):
            items.append(('L%d' % lo, "File list %02d (%s)" % (li, txt),
                          "Added to the file's list %02d: everything using it collides with it" % li))
        items.sort(key=lambda it: (it[0] not in first, ))
        items = [(k, ("Active chain: " + l) if k in first else l, d) for k, l, d in items]
    if not items:
        items = [('NEW', "All chains made in Blender", "")]
    _COLL_TARGET_ITEMS[:] = items
    return _COLL_TARGET_ITEMS


def _coll_fit_points(stype, P):
    """Shape parameters (bone space) enclosing points P (n x 3) the way the
    costume files' shapes sit on the body: 95 % of them inside, + 1 cm."""
    lo, hi = P.min(0), P.max(0)
    c = (lo + hi) / 2.0
    m = 0.01
    pct = lambda a: float(np.percentile(a, 95)) if len(a) else 0.05
    if stype in (0, 1):
        return tuple(float(x) for x in (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]))
    if stype == 5:
        return tuple(float(x) for x in (lo[0] - m, hi[0] + m, lo[1] - m, hi[1] + m, lo[2] - m, hi[2] + m))
    if stype == 3:
        return (float(c[0]), float(c[1]), float(c[2]), pct(np.linalg.norm(P - c, axis=1)) + m, 0.0, 0.0)
    if stype == 4:
        r = np.maximum((hi - lo) / 2.0, 0.02)
        k = pct(np.sqrt((((P - c) / r) ** 2).sum(1)))
        r = r * max(k, 0.5) + m
        return tuple(float(x) for x in (c[0], c[1], c[2], r[0], r[1], r[2]))
    if stype in (2, 6):
        k = int(np.argmax(hi - lo))
        ax, u, w = ((0, 2, 1), (1, 0, 2), (2, 0, 1))[k]
        cu, cw = float(np.median(P[:, u])), float(np.median(P[:, w]))
        rad = np.hypot(P[:, u] - cu, P[:, w] - cw)
        r = (pct(rad) if stype == 2 else float(rad.max())) + m
        mid = float((lo[ax] + hi[ax]) / 2.0)
        return (float(k), cu, cw, r, min(float(lo[ax]) + r, mid), max(float(hi[ax]) - r, mid))
    if stype == 7:
        cx, cy = float(np.median(P[:, 0])), float(np.median(P[:, 1]))
        z0, z1 = float(lo[2]), float(hi[2])
        q = (z1 - z0) * 0.25
        rad = np.hypot(P[:, 0] - cx, P[:, 1] - cy)
        r0 = pct(rad[P[:, 2] <= z0 + q]) + m
        r1 = pct(rad[P[:, 2] >= z1 - q]) + m
        return (cx, cy, r0, r1, z0, z1)
    return (0.0,) * 6


def _coll_shapes_for_bone(arm_obj, bone):
    """v3.68.0: (lines, objects, generated count) - the collision shapes the
    physics of bone's chain collides with in game."""
    col, clean, objs, catb = _coll_model_info(arm_obj)
    names = _coll_list_names(arm_obj, catb)
    by_list = {}
    for o in objs:
        if o.type == 'MESH' and "DOA_COLL_LIST" in o:
            by_list.setdefault(int(o["DOA_COLL_LIST"]), []).append(o)
    lines, used = [], []
    jm = _newchain_joint_map(arm_obj)
    if bone is not None and bone.name in jm:
        cid = jm[bone.name][0]
        bones = _newchain_bones(arm_obj)[cid]
        body = _body_bone(arm_obj, bones[0].parent.name) if bones[0].parent else None
        bname = str(body or "").split('-', 1)[-1]
        if bname not in BONES_NAMES:
            return ["Chain %d: not on a body bone" % cid], [], 0
        L = sum(b.length for b in bones) / len(bones)
        plan = _newchain_coll_plan(arm_obj, clean, catb, objs, cid, bones, BONES_NAMES.index(bname), L, {})
        lines.append("Chain %d (made in Blender) collides with %d shapes:" % (cid, len(plan)))
        seen = []
        for _e, src in plan:
            if src not in seen:
                seen.append(src)
        for src in seen:
            n = sum(1 for _e, s_ in plan if s_ == src)
            if isinstance(src, int):
                lines.append("  file list %02d: %d (%s)" % (names.get(src, (-1, ""))[0], n,
                                                          names.get(src, (0, "?"))[1]))
                used += by_list.get(src, [])
            elif src == 'user':
                lines.append("  added shapes: %d" % n)
                used += [o for o in by_list.get(-1, []) if str(o.get("DOA_COLL_CHAINS", "all")).replace(" ", "")
                         in ("all",) or str(cid) in str(o.get("DOA_COLL_CHAINS", "")).replace(" ", "").split(",")]
            else:
                lines.append("  " + {'torso': "torso ellipsoid: fitted to the body on export",
                                     'panel': "%d leg capsules: fitted to the legs on export" % n,
                                     'hips': "%d hips / leg shapes: built in" % n}[src])
        gen = sum(1 for _e, s_ in plan if not isinstance(s_, int) and s_ != 'user')
        return lines, used, gen
    rec = None
    for b in ([bone] if bone is not None else []):
        while b is not None and rec is None:
            rec = b.get("DOA_SWING_CAT_RECORD", b.get("DOA_SHEET_RECORD"))
            b = b.parent if rec is None and (b.get("DOA_SWING_JOINT") is not None or b.get("DOA_SHEET_NODE")
                                              is not None) else None
    if rec is None:
        return ["Select a physics bone (a chain, swing or sheet bone)"], [], 0
    lists = parse_cat_collision_lists(catb) if catb else {}
    for lo, ent in sorted(lists.items()):
        if any(r == int(rec) for _k, r, _f in ent['owners']):
            lines.append("File list %02d: %d shapes (%s)" % (names[lo][0], len(by_list.get(lo) or ent['shapes']),
                                                             names[lo][1]))
            used += by_list.get(lo, [])
    if not lines:
        lines.append("This chain has no collision list")
    return lines, used, 0


class DOA_OT_coll_show(bpy.types.Operator):
    """Select the collision shapes the active bone's physics chain collides
    with in game (orange); the others are drawn grey"""
    bl_idname = "doa.coll_show"
    bl_label = "Show Chain's Collisions"
    bl_description = "Show in orange which collision shapes the selected bone's chain bumps into"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        arm = _doa_part_armature(context)
        if arm is None:
            self.report({'ERROR'}, "No DOA4 armature")
            return {'CANCELLED'}
        bone = arm.data.bones.active
        lines, used, gen = _coll_shapes_for_bone(arm, bone)
        _COLL_MARK.clear()
        _COLL_MARK.update({'arm': arm.name, 'bone': bone.name if bone is not None else "", 'lines': lines})
        _c, _n, objs, _b = _coll_model_info(arm)
        ids = {o.as_pointer() for o in used}
        for o in objs:
            if o.type == 'MESH' and "DOA_COLL_LIST" in o:
                mine = o.as_pointer() in ids
                o.color = (1.0, 0.35, 0.0, 1.0) if mine else (0.4, 0.4, 0.4, 1.0)
                if mine and o.hide_get():
                    o.hide_set(False)
                try:
                    o.select_set(mine)
                except RuntimeError:
                    pass
        try:
            for w in context.window_manager.windows:
                for a in w.screen.areas:
                    if a.type == 'VIEW_3D':
                        for sp in a.spaces:
                            if sp.type == 'VIEW_3D':
                                sp.shading.wireframe_color_type = 'OBJECT'
                        a.tag_redraw()
        except Exception:
            pass
        self.report({'INFO'}, "; ".join(l.strip() for l in lines) +
                    (" (%d built / fitted on export, no object)" % gen if gen else ""))
        return {'FINISHED'}


class DOA_OT_coll_add_shape(bpy.types.Operator):
    """Add a physics collision shape of the chosen type, fitted like the
    costume files' ones to the selected vertices (Edit Mode) or to the
    active body bone's vertices (Pose Mode)"""
    bl_idname = "doa.coll_add_shape"
    bl_label = "Add Collision Shape"
    bl_description = ("Add a shape that hair and cloth cannot go through. It is fitted to the selected vertices, "
                      "or to the selected body bone in Pose Mode")
    bl_options = {'REGISTER', 'UNDO'}

    target: EnumProperty(name="Collides with", items=_coll_target_items)

    def execute(self, context):
        arm = _doa_part_armature(context)
        if arm is None:
            self.report({'ERROR'}, "No DOA4 armature")
            return {'CANCELLED'}
        stype = int(context.scene.doa_settings.phys_coll_shape)
        col, clean, objs, catb = _coll_model_info(arm)
        if col is None:
            self.report({'ERROR'}, "%s is not an imported DOA4 model" % arm.name)
            return {'CANCELLED'}
        ob = context.active_object
        pts, bone = [], None
        prefix = clean + "-"
        fighter = {"%s%s" % (prefix, n): i for i, n in enumerate(BONES_NAMES[:15])}
        if ob is not None and ob.type == 'MESH' and ob.mode == 'EDIT':
            ob.update_from_editmode()
            gn = {g.index: g.name for g in ob.vertex_groups}
            tot = Counter()
            for v in ob.data.vertices:
                if v.select:
                    pts.append(ob.matrix_world @ v.co)
                    for g in v.groups:
                        if gn.get(g.group) in fighter:
                            tot[fighter[gn[g.group]]] += g.weight
            if not pts:
                self.report({'ERROR'}, "Select the vertices the shape should enclose")
                return {'CANCELLED'}
            if not tot:
                self.report({'ERROR'}, "The selected vertices are not weighted to a body bone")
                return {'CANCELLED'}
            bone = tot.most_common(1)[0][0]
        elif ob is not None and ob.type == 'MESH' and "DOA_COLL_LIST" not in ob and ob.mode == 'OBJECT' \
                and ob.find_armature() is arm:
            # A selected mesh in Object Mode: fitted whole
            gn = {g.index: g.name for g in ob.vertex_groups}
            tot = Counter()
            for v in ob.data.vertices:
                pts.append(ob.matrix_world @ v.co)
                for g in v.groups:
                    if gn.get(g.group) in fighter:
                        tot[fighter[gn[g.group]]] += g.weight
            if not tot:
                self.report({'ERROR'}, "%s is not weighted to a body bone" % ob.name)
                return {'CANCELLED'}
            bone = tot.most_common(1)[0][0]
        else:
            ab = arm.data.bones.active
            # A chain / swing / cloth / piece bone: up its parents to
            # the fighter bone it hangs from (swing joints hang on piece bones
            # like "Chest*_01", which are not fighter bones)
            while ab is not None and ab.name not in fighter:
                ab = ab.parent
            if ab is None or ab.name not in fighter:
                self.report({'ERROR'}, "The active bone hangs from no body bone - select a body or chain bone (Pose Mode), "
                                       "a mesh (Object Mode) or vertices (Edit Mode)")
                return {'CANCELLED'}
            bone = fighter[ab.name]
            for o in objs:
                if o.type != 'MESH' or _mesh_tier(o) != 'high' or "DOA_COLL_LIST" in o:
                    continue
                g = o.vertex_groups.get(ab.name)
                if g is None:
                    continue
                for v in o.data.vertices:
                    if any(x.group == g.index and x.weight >= 0.6 for x in v.groups):
                        pts.append(o.matrix_world @ v.co)
        if stype in (2, 6, 7) and bone in COLL_LIMB_VIRTUAL:
            bone = COLL_LIMB_VIRTUAL[bone]          # limb space: z along the limb, as the files have it
        bn, M = _coll_bone_frame(arm, clean, bone)
        if bn is None:
            self.report({'ERROR'}, "The model has no bone for collision bone 0x%02X" % bone)
            return {'CANCELLED'}
        Mi = M.inverted()
        P = np.array([tuple(Mi @ p) for p in pts], dtype=np.float64) if len(pts) >= 4 else \
            np.array([(x, y, z) for x in (-0.05, 0.05) for y in (-0.05, 0.05) for z in (-0.05, 0.05)])
        params = _coll_fit_points(stype, P)
        tgt = self.target or 'NEW'
        if tgt == 'NEW' and not _newchain_bones(arm):
            self.report({'ERROR'}, "This model has no chains made in Blender: pick a file list in Add Shape's menu")
            return {'CANCELLED'}
        if tgt.startswith('L'):
            lst, chains, li = int(tgt[1:]), "", _coll_list_names(arm, catb).get(int(tgt[1:]), (0, ""))[0]
            nm = "%s_coll%02d_new_%s" % (clean, li, COLL_SHAPE_NAMES[stype])
            used = "file list %02d" % li
        else:
            lst, chains = -1, ("all" if tgt == 'NEW' else tgt[1:])
            nm = "%s_coll_chains_%s_%s" % (clean, chains, COLL_SHAPE_NAMES[stype])
            used = "chains made in Blender: %s" % chains
        ccol = next((c for c in _iter_collection_tree(col) if c.name.startswith("%s Collisions" % clean)), None)
        if ccol is None:
            ccol = bpy.data.collections.new("%s Collisions" % clean)
            col.children.link(ccol)
        verts, edges = _coll_shape_points(stype, params)
        me = bpy.data.meshes.new("doa_coll")
        me.from_pydata(verts, edges, [])
        new = bpy.data.objects.new(nm, me)
        ccol.objects.link(new)
        new.display_type = 'WIRE'
        new.hide_render = True
        new.show_in_front = True
        new.matrix_world = M
        mw = new.matrix_world.copy()
        new.parent = arm
        new.parent_type = 'BONE'
        new.parent_bone = bn
        new.matrix_world = mw
        new["DOA_COLL_LIST"] = lst
        new["DOA_COLL_INDEX"] = 999
        new["DOA_COLL_TYPE"] = stype
        new["DOA_COLL_BONE"] = int(bone)
        new["DOA_COLL_PAD"] = 0
        new["DOA_COLL_PARAMS"] = [float(x) for x in params]
        new["DOA_COLL_USED_BY"] = used
        if lst == -1:
            new["DOA_COLL_CHAINS"] = chains
        new.color = (1.0, 0.35, 0.0, 1.0)
        self.report({'INFO'}, "%s on %s (%d vertices fitted) -> %s; move / scale / edit it to adjust"
                    % (COLL_SHAPE_NAMES[stype], bn, len(pts), used))
        return {'FINISHED'}
