"""Bust bones and bust weights."""

import os

import bpy
import numpy as np
from bpy.props import FloatProperty
from mathutils import Matrix, Vector

from ..exporting.originals import _source_tpr_bytes
from ..exporting.scene import _body_bone, _file_pieces, _iter_model_objects
from ..formats.cat_morphs import mpp_decode_entry, parse_cat_mpv_mpp
from ..formats.resources import _decl_info, _find_model_bases, _read_resource_data_offsets
from ..formats.vertex import _blender_to_game_axes
from ..importing.armature import _assign_bone_collections
from .chain_settings import _model_col_of_armature
from .model_cat import _model_cat


def _make_bust_bones(arm_obj, jobs):
    """The bust jiggle (the chest's 3-target MPP morph: rest, about
    1.5 cm down, about 1.5 cm up in all 63 costumes that have one; the game's
    physics blends them) as two bones on Chest, <model>_bust_L / _R, at the
    middle of each side's moving vertices, and vertex groups of the same
    names: how far each vertex moves, 1 = as far as the side's furthest.
    The bones do not deform (use_deform off) and are no skin bone in game.
    Each bone keeps its side's movement per target (game axes, the piece's
    space) in DOA_BUST_AMPS; the export builds the morph of new or replaced
    chest geometry weighted to them from it (_bust_points)."""
    # the Chest bone the chest mesh is weighted to (an armature can hold
    # "lo-Chest" etc. of the other tiers too)
    named = {vg.name for j in jobs if j[1] is not None for vg in j[1].vertex_groups}
    chest = next((b for b in arm_obj.data.bones if b.name.endswith("-Chest") and b.name in named
                  and "DOA_HIELAY_INDEX" in b), None) or next(
        (b for b in arm_obj.data.bones if b.name.endswith("-Chest") and "DOA_HIELAY_INDEX" in b
         and not b.name.startswith(("lo-", "sh-"))), None)
    if chest is None:
        return
    prefix = chest.name[:-len("-Chest")]
    Ainv = arm_obj.matrix_world.inverted()
    sides = {}
    for tag, ob, vidx, deltas, co, W in jobs:
        if not len(vidx):
            continue
        mag = np.linalg.norm(np.stack(deltas, axis=0), axis=2).max(axis=0)   # per point, over targets
        co = np.asarray(co, dtype=np.float64)
        for side, sel in (("L", co[:, 0] > 0), ("R", co[:, 0] <= 0)):
            sel = sel & (mag > 1e-5)
            if not sel.any():
                continue
            ent = sides.setdefault((tag, side), {'pts': [], 'w': [], 'amps': None, 'peak': 0.0, 'groups': []})
            k = int(np.argmax(np.where(sel, mag, -1.0)))
            if mag[k] > ent['peak']:
                ent['peak'] = float(mag[k])
                ent['amps'] = [tuple(_blender_to_game_axes(*d[k])) for d in deltas]
            for v, c, m in zip(vidx[sel], co[sel], mag[sel]):
                ent['pts'].append(Ainv @ (W @ Vector(c)))
                ent['w'].append(float(m))
            if ob is not None:
                ent['groups'].append((ob, vidx[sel], mag[sel]))
    if not sides:
        return
    bpy.context.view_layer.objects.active = arm_obj
    arm_obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    names = {}
    for (tag, side), ent in sorted(sides.items()):
        name = "%s_bust_%s" % (prefix, side) if len({t for t, _s in sides}) == 1 else "%s_bust%X_%s" % (prefix, tag, side)
        eb = arm_obj.data.edit_bones.get(name) or arm_obj.data.edit_bones.new(name)
        w = np.array(ent['w'])
        c = sum((p * float(x) for p, x in zip(ent['pts'], w)), Vector()) / max(float(w.sum()), 1e-9)
        eb.head = c
        eb.tail = c + Vector((0.0, -0.06, 0.0))
        eb.parent = arm_obj.data.edit_bones[chest.name]
        eb.use_deform = False
        names[(tag, side)] = name
    bpy.ops.object.mode_set(mode="OBJECT")
    for (tag, side), ent in sides.items():
        b = arm_obj.data.bones[names[(tag, side)]]
        b["DOA_BUST"] = True
        b["DOA_BUST_TAG"] = int(tag)
        b["DOA_BUST_SIDE"] = side
        b["DOA_BUST_AMPS"] = [list(a) for a in ent['amps']]
        for ob, vidx, mag in ent['groups']:
            vg = ob.vertex_groups.get(names[(tag, side)]) or ob.vertex_groups.new(name=names[(tag, side)])
            for v, m in zip(vidx, mag):
                vg.add([int(v)], float(min(1.0, m / max(ent['peak'], 1e-9))), 'REPLACE')
    try:
        _assign_bone_collections(arm_obj)
    except Exception:
        pass
    print("DOA4 import: bust jiggle -> bones %s" % ", ".join(sorted(names.values())))
    return sorted(names.values())


def _doax2_bust_from_template(arm_obj, col, clean, cat_now):
    """Bust bones of a DOAX2 model from its template costume's .cat
    and .tpr (same skeleton: the template's chest piece placement), tagged
    with the converted .cat's chest morph, and the model's chest weighted to
    them. Returns the bones."""
    tcat = str(col["DOA_BUST_TEMPLATE"])
    ttpr = os.path.splitext(tcat)[0] + ".tpr"
    traw = open(ttpr, "rb").read()
    pieces = _file_pieces(traw, 0x0C, tcat, clean, arm_obj)
    mdl, tm = _find_model_bases(traw, 0x0C)
    jobs = []
    new_tag = {int(e['header']['C']): int(e['tag_offset']) for e in parse_cat_mpv_mpp(cat_now)}
    for e in parse_cat_mpv_mpp(tcat):
        dec = mpp_decode_entry(e)
        if not dec or len(dec['targets']) not in (2, 3):
            continue
        obj = int(dec['obj'])
        if not any(k[0] == obj and str(pieces[k].get('joint') or '').endswith("-Chest") for k in pieces):
            continue
        if obj not in new_tag:
            continue
        per = {}
        for k, g in enumerate(dec['groups']):
            for d, off in g:
                per.setdefault(d, []).append((off, k))
        conv = [np.stack([t[:, 0], -t[:, 2], t[:, 1]], axis=1) for t in dec['targets']]
        for d, lst in per.items():
            key = (obj, d)
            if key not in pieces:
                continue
            vs = int(_decl_info(traw, 0x0C, mdl, obj, d)['vsize'])
            vidx = np.array([off // vs for off, _k in lst])
            kidx = np.array([k for _o, k in lst])
            jobs.append((new_tag[obj], None, vidx, [c[kidx] - conv[0][kidx] for c in conv[1:]], conv[0][kidx],
                         Matrix(pieces[key]['placement'])))
    if not jobs:
        return []
    names = _make_bust_bones(arm_obj, jobs) or []
    # the radius the template's own bust moves: 90th percentile distance of
    # its moving vertices (> 2 mm) from the middle of their side
    P = np.concatenate([j[4] for j in jobs])
    M_ = np.concatenate([np.max([np.linalg.norm(dd, axis=1) for dd in j[3]], axis=0) for j in jobs])
    P = P[M_ > 0.002]
    radius = 0.07
    if len(P) > 8:
        dists = []
        for side in (P[P[:, 0] < 0], P[P[:, 0] >= 0]):
            if len(side):
                dists.append(np.linalg.norm(side - side.mean(0), axis=1))
        radius = float(np.clip(np.percentile(np.concatenate(dists), 90), 0.04, 0.09))
    n = 0
    for o in col.all_objects:
        if (o.type == 'MESH' and 'DOA_OBJECT_INDEX' in o and not o.name.startswith(("lo-", "sh-"))
                and o.name.split('-', 1)[-1].startswith("Chest")):
            n += weight_to_bust(o, arm_obj, radius)
    print("DOA4 import: bust radius %.3f m (the template's moving area)" % radius)
    print("DOA4 import: DOAX2 bust jiggle from %s - bones %s, %d chest vertices weighted"
          % (os.path.basename(tcat), ", ".join(names) if isinstance(names, (list, tuple)) else names, n))
    return names


def add_bust_bones(arm_obj):
    """The bust bones for a model imported without them (or whose
    chest mesh was deleted): from the costume's .cat bust morph, placed with
    the chest piece's placement. Returns the bone names."""
    col = _model_col_of_armature(arm_obj)
    if col is None:
        raise ValueError("the armature is not in an imported model's collection")
    cat = _model_cat(col)
    if not cat or not os.path.isfile(cat):
        raise ValueError("the model's .cat was not found")
    src = str(col['DOA_TPR_FILE'])
    raw, _b = _source_tpr_bytes(col, src)
    clean = str(col.get("DOA_MODEL_NAME", os.path.splitext(os.path.basename(src))[0]))
    pieces = _file_pieces(raw, 0x0C, cat, clean, arm_obj)
    meshes = {(int(o['DOA_OBJECT_INDEX']), int(o['DOA_DECL_INDEX'])): o for o in _iter_model_objects(col)
              if o.type == 'MESH' and 'DOA_OBJECT_INDEX' in o}
    mdl, tm = _find_model_bases(raw, 0x0C)
    vt = _read_resource_data_offsets(raw, 0x0C)[0]
    jobs = []
    for e in parse_cat_mpv_mpp(cat):
        dec = mpp_decode_entry(e)
        if not dec or len(dec['targets']) not in (2, 3):
            continue
        obj = int(dec['obj'])
        chest = [k for k in pieces if k[0] == obj and str(pieces[k].get('joint') or '').endswith("-Chest")]
        if not chest:
            continue
        per = {}
        for k, g in enumerate(dec['groups']):
            for d, off in g:
                per.setdefault(d, []).append((off, k))
        conv = [np.stack([t[:, 0], -t[:, 2], t[:, 1]], axis=1) for t in dec['targets']]
        for d, lst in per.items():
            key = (obj, d)
            if key not in pieces:
                continue
            di = _decl_info(raw, 0x0C, mdl, obj, d)
            vs = int(di['vsize'])
            vidx = np.array([off // vs for off, _k in lst])
            kidx = np.array([k for _o, k in lst])
            ob = meshes.get(key)
            if ob is not None and (len(ob.data.vertices) <= vidx.max()):
                ob = None
            W = ob.matrix_world.copy() if ob is not None else Matrix(pieces[key]['placement'])
            jobs.append((e['tag_offset'], ob, vidx, [c[kidx] - conv[0][kidx] for c in conv[1:]], conv[0][kidx], W))
    if not jobs:
        raise ValueError("this costume's .cat has no bust morph")
    return _make_bust_bones(arm_obj, jobs) or []


def weight_to_bust(ob, arm_obj, radius):
    """Bust weights for a new chest mesh: each vertex within
    `radius` of a bust bone's head gets its group, 1 at the head fading to 0
    at the radius (smoothstep). Vertices on other body bones than Chest are
    left alone. Returns the vertices weighted."""
    bones = [b for b in arm_obj.data.bones if b.get("DOA_BUST")]
    if not bones:
        return 0
    M = arm_obj.matrix_world
    heads = [(b.name, M @ b.head_local, b.parent.name if b.parent else None) for b in bones]
    W = ob.matrix_world
    names = [vg.name for vg in ob.vertex_groups]
    n = 0
    groups = {}
    for v in ob.data.vertices:
        on = {names[g.group] for g in v.groups if g.weight > 1e-4 and g.group < len(names)}
        body = {_body_bone(arm_obj, x) for x in on} - {None}
        if body and not body <= {h[2] for h in heads}:
            continue
        p = W @ v.co
        name, dist = min(((nm, (p - h).length) for nm, h, _p in heads), key=lambda x: x[1])
        if dist >= radius:
            continue
        f = 1.0 - dist / radius
        w = f * f * (3.0 - 2.0 * f)
        if w < 0.01:
            continue
        vg = groups.get(name) or ob.vertex_groups.get(name) or ob.vertex_groups.new(name=name)
        groups[name] = vg
        vg.add([v.index], w, 'REPLACE')
        n += 1
    return n


class DOA_OT_bust_bones(bpy.types.Operator):
    bl_idname = "doa.bust_bones"
    bl_label = "Add Bust Bones"
    bl_description = ("Add two bust bones to the chest, taken from the costume's .cat. Use it when the chest "
                      "mesh was replaced. Then use Weight to Bust so the new chest bounces in game")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        ob = context.active_object
        return ob is not None and ob.type == 'ARMATURE'

    def execute(self, context):
        arm = context.active_object
        try:
            names = add_bust_bones(arm)
        except Exception as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        self.report({'INFO'}, "Bust bones: %s" % ", ".join(names))
        return {'FINISHED'}


class DOA_OT_weight_bust(bpy.types.Operator):
    bl_idname = "doa.weight_bust"
    bl_label = "Weight to Bust"
    bl_description = ("Weight the chest of the selected meshes to the two bust bones, strongest at the bone and "
                      "fading outwards, so it bounces in game. You can correct it afterwards with weight "
                      "painting")
    bl_options = {'REGISTER', 'UNDO'}

    radius: FloatProperty(name="Radius", default=0.08, min=0.01, soft_max=0.2, unit='LENGTH')

    @classmethod
    def poll(cls, context):
        return any(o.type == 'MESH' for o in context.selected_objects)

    def execute(self, context):
        n = 0
        for ob in context.selected_objects:
            if ob.type != 'MESH':
                continue
            arm = ob.find_armature()
            if arm is not None:
                n += weight_to_bust(ob, arm, self.radius)
        if not n:
            self.report({'WARNING'}, "No vertex near a bust bone (Add Bust Bones first?)")
            return {'CANCELLED'}
        self.report({'INFO'}, "%d vertices weighted to the bust" % n)
        return {'FINISHED'}


def _bust_bones(arm_obj):
    """{vertex group name: (tag, [game-space movement per target 1..])}."""
    out = {}
    if arm_obj is None:
        return out
    for b in arm_obj.data.bones:
        if b.get("DOA_BUST") and b.get("DOA_BUST_AMPS") is not None:
            out[b.name] = (int(b["DOA_BUST_TAG"]), [tuple(float(x) for x in a) for a in b["DOA_BUST_AMPS"]])
    return out


def _bust_weight(ob, vi, bust, cache):
    """(group name, weight) of the bust group a vertex is weighted to most."""
    if ob.name not in cache:
        idx = {vg.index: vg.name for vg in ob.vertex_groups if vg.name in bust}
        cache[ob.name] = idx
    idx = cache[ob.name]
    if not idx or vi >= len(ob.data.vertices):
        return None
    best = None
    for g in ob.data.vertices[vi].groups:
        if g.group in idx and g.weight > 1e-4 and (best is None or g.weight > best[1]):
            best = (idx[g.group], g.weight)
    return best
