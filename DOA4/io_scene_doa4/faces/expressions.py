"""Face expressions made of pictures, for faces without face bones or shapes."""

import json
import os
import re as _re_face

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, PointerProperty, StringProperty
from mathutils import Vector

from .morphs import _mpp_key, _mpp_name_collection, _mpp_of_key
from ..formats.bones import BONES_NAMES
from ..formats.cat import cat_slot_table
from ..formats.cat_morphs import _cat_pose_maps, parse_cat_mpv_mpp
from ..materials.sources import _material_images
from ..physics.model_cat import _doa_body_armature, _model_cat


def _face_model_info(ob):
    """(model name, .cat path) of the DOA model collection holding ob."""
    for c in bpy.data.collections:
        if c.get('DOA_TPR_FILE') and ob.name in c.all_objects:
            return str(c.get('DOA_MODEL_NAME', '')), _model_cat(c)
    return "", ""


def _face_key_labels(ob):
    """{shape key name: 'Eyes - closed (blink)' ...} for the MPP keys of ob."""
    sk = ob.data.shape_keys if ob is not None and ob.type == 'MESH' else None
    if sk is None:
        return {}
    model, cat = _face_model_info(ob)
    order, pmaps = [], {}
    if cat and os.path.isfile(cat):
        try:
            order = [int(e['tag_offset']) for e in parse_cat_mpv_mpp(cat)]
        except Exception:
            order = []
        try:
            pmaps = _cat_pose_maps(cat)
        except Exception:
            pmaps = {}
    head = len(model) >= 5 and model[3:5].isalpha() and model[3:5].isupper()
    out = {}
    for kb in sk.key_blocks:
        m = _re_face.match(r"MPP_0x([0-9A-Fa-f]+)_b(\d+)$", kb.name)
        if not m:
            continue
        tag, b = int(m.group(1), 16), int(m.group(2))
        idx = order.index(tag) if tag in order else -1
        part = ({0: "eyes", 1: "mouth"} if head else {0: "hand L", 1: "hand R"}).get(idx)
        key = b - 1
        poses = sorted(p for p, k in (pmaps.get(part, {}) if part in ("eyes", "mouth") else {}).items() if k == key)
        if part == "eyes":
            names = {0: "open", 1: "closed (blink)"}
        elif part == "mouth":
            names = {0: "closed", 2: "open"}
        else:
            names = {}
        what = ", ".join(names.get(p, ("lip-sync %d" % (p - 3)) if part == "mouth" and p >= 3 else "pose %d" % p)
                         for p in poses)
        if b == 1:
            what = "rest" + (" / " + what if what else "")
        out[kb.name] = "%s - %s" % ((part or "morph 0x%X" % tag).capitalize(), what or "target %d" % (b - 1))
    return out


def _face_apply_cards(ob):
    """Puts every card of ob (mesh property DOA_FACE_CARDS) in its place in
    each shape key: full size in the keys it shows in, shrunk to its middle
    in the other keys of its morph; every other key follows the Basis."""
    me = ob.data
    sk = me.shape_keys
    try:
        cards = json.loads(me.get("DOA_FACE_CARDS", "[]"))
    except Exception:
        cards = []
    if sk is None or not cards:
        return
    ref = sk.reference_key
    for c in cards:
        vs = [int(v) for v in c['verts'] if int(v) < len(me.vertices)]
        full = {int(v): Vector(p) for v, p in zip(c['verts'], c['full'])}
        mid = sum((full[v] for v in vs), Vector()) / max(1, len(vs))
        # Hidden = full size, sunk behind the face along its normals
        # (the face covers it); it slides out when shown. Shrinking it to the
        # middle of the area made it grow out of the head (between the eyes)
        # during every fade (Kat K10). Older cards without normals: 0.1 %.
        nr = {int(v): Vector(n) for v, n in zip(c['verts'], c.get('nrm') or [])}
        tiny = {v: (full[v] - nr[v].normalized() * 0.003 if v in nr and nr[v].length > 1e-9
                    else mid + (full[v] - mid) * 0.001) for v in vs}
        tag_ = int(c['tag'])
        shown = set(c['shown'])           # game ids MPP_0x<tag>_b<n>
        rest_pos = {v: (full[v] if ("MPP_0x%X_b1" % tag_) in shown else tiny[v]) for v in vs}
        for kb in sk.key_blocks:
            t_ = _mpp_of_key(me, kb.name)
            if kb == ref:
                for v in vs:
                    kb.data[v].co = rest_pos[v]
                    me.vertices[v].co = rest_pos[v]
            elif t_ and t_[0] == tag_:
                for v in vs:
                    kb.data[v].co = full[v] if ("MPP_0x%X_b%d" % t_) in shown else tiny[v]
            else:
                for v in vs:
                    kb.data[v].co = rest_pos[v]
    me.update()


def _face_morphs(ob):
    """v3.55.0: {'eyes': (tag, targets, object, piece name), 'mouth': ...} of
    the model holding ob: the .cat's MPP morphs on a Head piece in MPV
    order (head files <char>AA: the first two; costumes with their own face,
    tin00: after the two hands) - eyes first, mouth second."""
    model, cat = _face_model_info(ob)
    out = {}
    if not cat or not os.path.isfile(cat):
        return out
    try:
        ents = parse_cat_mpv_mpp(cat)
        st = cat_slot_table(cat)
    except Exception:
        return out
    slot = {}
    for ents_t in (st["tiers"] if st else []):
        for code, s_, o_, _set in ents_t:
            slot.setdefault(o_, (s_, code))
    clean = model
    for c in bpy.data.collections:
        if c.get('DOA_TPR_FILE') and ob.name in c.all_objects:
            clean = str(c.get('DOA_CLEAN_NAME', '') or c.get('DOA_MODEL_NAME', ''))
    heads = []
    for e in ents:
        o_ = int(e['header']['C'])
        s_, code = slot.get(o_, (None, None))
        if s_ is not None and s_ < len(BONES_NAMES) and BONES_NAMES[s_] == "Head":
            heads.append((int(e['tag_offset']), int(e['header']['E']), o_,
                          "%s-Head%s" % (clean, {0x90: "", 0x91: "*"}.get(code, "#"))))
    for part, h in zip(("eyes", "mouth"), heads):
        out[part] = h
    return out


def _face_shape_rows(ob):
    """[(part, key name, label)] of the face shapes, rest first."""
    fm = _face_morphs(ob)
    _m, cat = _face_model_info(ob)
    try:
        pm = _cat_pose_maps(cat) if cat else {}
    except Exception:
        pm = {}
    rows = []
    for part in ("eyes", "mouth"):
        if part not in fm:
            continue
        tag, E, _o, _pn = fm[part]
        for b in range(2, E + 1):
            key = b - 1
            poses = sorted(p for p, k in pm.get(part, {}).items() if k == key)
            if part == "eyes":
                names = {1: "Blink (closed)"}
            else:
                names = {2: "Open"}
            words = []
            for p_ in poses:
                if p_ in names:
                    words.append(names[p_])
                elif part == "mouth" and 3 <= p_ < 100:
                    words.append("talk %d" % (p_ - 2))
                else:
                    words.append("expression %d" % p_)
            rows.append((part, "MPP_0x%X_b%d" % (tag, b), ", ".join(words) or "shape %d" % key))
    return rows


FACE_COPY_NORMALS = True      # give the expression copies the normals of the face under them


class DOA_PG_face_shape(bpy.types.PropertyGroup):
    part: StringProperty()
    key: StringProperty()
    label: StringProperty()
    image: PointerProperty(type=bpy.types.Image, name="Texture",
                           description="The face texture shown in this shape (empty: the face's own)")


def _face_fill_rows(ob):
    rows = _face_shape_rows(ob)
    old = {it.key: it.image for it in ob.doa_face_shapes}
    ob.doa_face_shapes.clear()
    for part, key, label in rows:
        it = ob.doa_face_shapes.add()
        it.part, it.key, it.label = part, key, label
        it.image = old.get(key)
    return len(rows)


class DOA_OT_face_area(bpy.types.Operator):
    """The selected faces of the face mesh are its eyes / mouth"""
    bl_idname = "doa.face_area"
    bl_label = "Set Face Area"
    bl_description = "Store the selected faces as the part of the face that changes"
    bl_options = {'REGISTER', 'UNDO'}
    part: EnumProperty(items=(('eyes', "Eyes", ""), ('mouth', "Mouth", "")))

    @classmethod
    def poll(cls, context):
        o = context.active_object
        return o is not None and o.type == 'MESH' and o.mode == 'EDIT'

    def execute(self, context):
        ob = context.active_object
        bpy.ops.object.mode_set(mode='OBJECT')
        sel = [p.index for p in ob.data.polygons if p.select]
        bpy.ops.object.mode_set(mode='EDIT')
        if not sel:
            self.report({'WARNING'}, "Select the %s faces first" % self.part)
            return {'CANCELLED'}
        ob["DOA_FACE_" + self.part.upper()] = json.dumps(sel)
        n = _face_fill_rows(ob)
        if not n:
            self.report({'WARNING'}, "%d faces set, but this model's .cat has no face morphs on a Head piece"
                        % len(sel))
        else:
            self.report({'INFO'}, "%s: %d faces" % (self.part.capitalize(), len(sel)))
        return {'FINISHED'}


class DOA_OT_face_load(bpy.types.Operator):
    """Load every image of a folder (e.g. a set of face textures) into Blender"""
    bl_idname = "doa.face_load"
    bl_label = "Load Face Textures"
    bl_description = "Load all pictures of a folder, so you can pick them in the list below"
    directory: StringProperty(subtype='DIR_PATH')
    filter_image: BoolProperty(default=True, options={'HIDDEN'})
    filter_folder: BoolProperty(default=True, options={'HIDDEN'})

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        n = 0
        for f in sorted(os.listdir(self.directory)):
            if f.lower().endswith((".png", ".tga", ".dds", ".jpg", ".bmp")):
                bpy.data.images.load(os.path.join(self.directory, f), check_existing=True)
                n += 1
        self.report({'INFO'}, "%d textures loaded" % n)
        return {'FINISHED'}


def _face_auto_areas(src):
    """v3.59.0: {'eyes': [poly], 'mouth': [poly]} - the polygons of the face
    mesh whose texture area the picked expression textures change (compared
    with the face's own texture). Every changed pixel goes to the selected
    eyes or mouth area nearest to it (within 0.15 UV); a part keeps its
    selection when nothing could be compared (other sizes, no face texture)."""
    me = src.data
    uv = me.uv_layers.active
    out = {}
    if uv is None:
        return out
    sel = {}
    for part in ("eyes", "mouth"):
        try:
            sel[part] = [p for p in json.loads(src.get("DOA_FACE_" + part.upper(), "[]")) if p < len(me.polygons)]
        except Exception:
            sel[part] = []
    first = next((v[0] for v in sel.values() if v), None)
    if first is None:
        return out
    mat = me.materials[me.polygons[first].material_index] if me.materials else None
    base = _material_images(mat).get('diffuse') if mat is not None else None
    if base is None or not base.size[0]:
        return out

    def arr(im):
        w, h = im.size
        a = np.empty(w * h * 4, np.float32)
        im.pixels.foreach_get(a)
        return a.reshape(h, w, 4)[..., :3]
    try:
        B = arr(base)
    except Exception:
        return out
    H, W = B.shape[:2]
    puv = np.empty(len(me.loops) * 2, np.float64)
    uv.data.foreach_get("uv", puv)
    puv = puv.reshape(-1, 2)

    def centres(polys):
        return np.array([puv[list(me.polygons[pi].loop_indices)].mean(0) % 1.0 for pi in polys]).reshape(-1, 2)
    anchors = {part: centres(v) for part, v in sel.items() if v}
    mi0 = me.polygons[first].material_index
    for part in anchors:
        imgs = {it.image.name: it.image for it in src.doa_face_shapes if it.part == part and it.image is not None}
        changed = np.zeros((H, W), bool)
        ok = False
        for im in imgs.values():
            if tuple(im.size) != (W, H):
                continue
            try:
                changed |= np.abs(arr(im) - B).max(-1) > 0.12
                ok = True
            except Exception:
                pass
        if not ok or not changed.any():
            continue
        c2 = changed.copy()          # one pixel of margin
        c2[1:] |= changed[:-1]
        c2[:-1] |= changed[1:]
        c2[:, 1:] |= changed[:, :-1]
        c2[:, :-1] |= changed[:, 1:]
        py, px = np.nonzero(c2)
        P = np.stack([(px + 0.5) / W, (py + 0.5) / H], 1)

        def near(a):
            d = np.abs(P[:, None, :] - a[None, :, :])
            d = np.minimum(d, 1.0 - d)
            return np.sqrt((d ** 2).sum(-1)).min(1)
        mine = near(anchors[part])
        keep = mine < 0.15
        for other, a in anchors.items():
            if other != part:
                keep &= mine <= near(a)
        mask = np.zeros((H, W), bool)
        mask[py[keep], px[keep]] = True
        if not mask.any():
            continue
        polys = []
        for p in me.polygons:
            if p.material_index != mi0:
                continue
            q = puv[list(p.loop_indices)]
            q = q - np.floor(q.min(0))
            hit = False
            for k in range(1, len(q) - 1):
                tri = np.array([q[0], q[k], q[k + 1]]) * (W, H)
                x0, y0 = np.floor(tri.min(0)).astype(int)
                x1, y1 = np.ceil(tri.max(0)).astype(int)
                if x1 - x0 > W or y1 - y0 > H:
                    continue
                gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
                (ax, ay), (bx, by), (cx, cy) = tri
                den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
                if abs(den) < 1e-12:
                    continue
                l1 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) / den
                l2 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) / den
                ins = (l1 >= -0.02) & (l2 >= -0.02) & (1 - l1 - l2 >= -0.02)
                if ins.any() and mask[gy[ins].astype(int) % H, gx[ins].astype(int) % W].any():
                    hit = True
                    break
            if hit:
                polys.append(p.index)
        if polys:
            out[part] = polys
    return out


def _face_remove_built(tgt, tags=None):
    """Deletes the cards an earlier build put in tgt (only those of the
    given morph tags when tags is set)."""
    me = tgt.data
    vg = tgt.vertex_groups.get("DOA_FACE_BUILT")
    try:
        cards = json.loads(me.get("DOA_FACE_CARDS", "[]"))
    except Exception:
        cards = []
    if vg is None:
        return 0
    import bmesh
    gone = {v.index for v in me.vertices if any(g.group == vg.index for g in v.groups)}
    if tags is not None:
        gone = {i for c in cards if c.get('tag') in tags for i in c['verts'] if i in gone}
    if not gone:
        return 0
    if me.shape_keys is not None:
        for k in me.shape_keys.key_blocks:
            pass
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.verts[i] for i in sorted(gone)], context='VERTS')
    bm.to_mesh(me)
    bm.free()
    order = sorted(gone)
    import bisect
    keep = [c for c in cards if not set(c['verts']) & gone]
    for c in keep:          # indices shift down past the deleted vertices
        c['verts'] = [i - bisect.bisect_left(order, i) for i in c['verts']]
    me["DOA_FACE_CARDS"] = json.dumps(keep)
    me.update()
    return len(gone)


def _face_material(src_mat, img):
    """A copy of the face material showing img instead of its face texture."""
    name = "%s @ %s" % (src_mat.name if src_mat else "face", img.name)
    m = bpy.data.materials.get(name)
    imgs = _material_images(src_mat) if src_mat is not None else {}
    face_img = imgs.get('diffuse')
    if m is not None:
        # An older card material may still show the face texture
        for n in m.node_tree.nodes if m.node_tree else ():
            if n.type == 'TEX_IMAGE' and face_img is not None and n.image is face_img:
                n.image = img
        m["DOA_FACE_IMAGE"] = img.name
        return m
    m = src_mat.copy() if src_mat is not None else bpy.data.materials.new(name)
    m.name = name
    if not m.use_nodes:
        m.use_nodes = True
    done = False
    for n in m.node_tree.nodes:
        # Every node showing the face texture (Emi's eye material
        # has two: only the first was switched)
        if n.type == 'TEX_IMAGE' and (n.image is face_img or (face_img is None and not done)):
            n.image = img
            done = True
    if not done:
        bsdf = next((n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
        tex = m.node_tree.nodes.new('ShaderNodeTexImage')
        tex.image = img
        if bsdf is not None:
            m.node_tree.links.new(tex.outputs['Color'], bsdf.inputs['Base Color'])
    for k in [k for k in m.keys() if k.startswith("DOA")]:
        del m[k]
    m["DOA_FACE_IMAGE"] = img.name
    return m


class DOA_OT_face_build(bpy.types.Operator):
    """Builds the face expressions: for every texture picked for a
    shape, a copy of the eye / mouth area with that texture, laid on the
    face, in the morphed Head piece, shown only in the shapes that use it -
    the game's blink / talk / expression timing then swaps the textures"""
    bl_idname = "doa.face_build"
    bl_label = "Build Face Expressions"
    bl_description = ("Make the face change to the chosen pictures when the game blinks, talks or shows an "
                      "expression")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        o = context.active_object
        return o is not None and o.type == 'MESH' and len(o.doa_face_shapes) > 0

    def execute(self, context):
        import bmesh
        src = context.active_object
        if src.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        fm = _face_morphs(src)
        if not fm:
            self.report({'ERROR'}, "This model's .cat has no face morphs on a Head piece")
            return {'CANCELLED'}
        pname = next(iter(fm.values()))[3]
        tgt = bpy.data.objects.get(pname)
        arm = src.find_armature() or _doa_body_armature(context)
        if tgt is None or tgt.type != 'MESH':
            me_t = bpy.data.meshes.new(pname)
            tgt = bpy.data.objects.new(pname, me_t)
            for c in src.users_collection:
                c.objects.link(tgt)
            tgt.matrix_world = src.matrix_world.copy()
            if arm is not None:
                md = tgt.modifiers.new("Armature", 'ARMATURE')
                md.object = arm
        if "DOA_OBJECT_INDEX" in tgt:
            self.report({'ERROR'}, "%s is still the game's own head mesh: delete it (the expressions replace "
                        "it) or rename it" % tgt.name)
            return {'CANCELLED'}
        # Only this mesh's parts are rebuilt - Emi's eyes (set on
        # Head_01) were deleted when the mouth (Head_02) was built
        _parts = {it.part for it in src.doa_face_shapes if it.image is not None and src.get("DOA_FACE_" + it.part.upper())}
        _face_remove_built(tgt, {fm[p_][0] for p_ in _parts if p_ in fm})
        me = tgt.data
        if me.shape_keys is None:
            tgt.shape_key_add(name="Basis", from_mix=False)
        for part, (tag, E, _o, _pn) in fm.items():
            for b in range(2, E + 1):
                if _mpp_key(me, tag, b) is None:
                    tgt.shape_key_add(name="MPP_0x%X_b%d" % (tag, b), from_mix=False).value = 0.0
        head_group = None
        if arm is not None:
            head_group = next((b.name for b in arm.data.bones if b.name.endswith("-Head") and "DOA_HIELAY_INDEX" in b
                               and not b.name.startswith(("lo-", "sh-"))), None)
        uvs = src.data.uv_layers.active
        built, cards = 0, []
        try:
            old_cards = json.loads(me.get("DOA_FACE_CARDS", "[]"))
        except Exception:
            old_cards = []
        to_tgt = tgt.matrix_world.inverted() @ src.matrix_world
        nrm_m = to_tgt.to_3x3().inverted().transposed()
        areas = _face_auto_areas(src)
        base_cn, all_new_cn = None, []
        for part in ("eyes", "mouth"):
            if part not in fm:
                continue
            try:
                polys = json.loads(src.get("DOA_FACE_" + part.upper(), "[]"))
            except Exception:
                polys = []
            polys = [p for p in polys if p < len(src.data.polygons)]
            if not polys:
                continue
            if areas.get(part):
                polys = areas[part]
            by_img = {}
            for it in src.doa_face_shapes:
                if it.part == part and it.image is not None:
                    by_img.setdefault(it.image.name, (it.image, []))[1].append(it.key)
            tag = fm[part][0]
            for _nm, (img, keys) in by_img.items():
                mat = _face_material(src.data.materials[src.data.polygons[polys[0]].material_index]
                                     if src.data.materials else None, img)
                if mat.name not in me.materials:
                    me.materials.append(mat)
                mi = list(me.materials).index(mat)
                # The copies keep the face's own normals (Blender's
                # flat-face normals lit them differently: blocky patches over
                # the eyes in game whenever an expression texture showed)
                try:
                    src_cn = [tuple(nrm_m @ Vector(c.vector)) for c in src.data.corner_normals]
                except AttributeError:
                    src.data.calc_normals_split()
                    src_cn = [tuple(nrm_m @ Vector(l.normal)) for l in src.data.loops]
                try:
                    old_cn = [tuple(c.vector) for c in me.corner_normals]
                except AttributeError:
                    me.calc_normals_split()
                    old_cn = [tuple(l.normal) for l in me.loops]
                n_loops0 = len(me.loops)
                new_cn = []
                bm = bmesh.new()
                bm.from_mesh(me)
                n0 = len(bm.verts)
                uvl = bm.loops.layers.uv.active or bm.loops.layers.uv.new("UV0")
                vmap, new_pos = {}, []
                for pi in polys:
                    p = src.data.polygons[pi]
                    vs = []
                    for vi in p.vertices:
                        if vi not in vmap:
                            v = src.data.vertices[vi]
                            co = to_tgt @ (v.co + v.normal * 0.0025)     # in front of the face (2.5 mm)
                            vmap[vi] = bm.verts.new(co)
                            new_pos.append(tuple(co))
                        vs.append(vmap[vi])
                    try:
                        f = bm.faces.new(vs)
                    except ValueError:
                        continue
                    f.material_index = mi
                    if uvs is not None:
                        for loop, li in zip(f.loops, p.loop_indices):
                            loop[uvl].uv = uvs.data[li].uv
                    new_cn.extend(src_cn[li] for li in p.loop_indices)
                bm.to_mesh(me)
                bm.free()
                new_ids = list(range(n0, n0 + len(new_pos)))
                new_nrm = [tuple((nrm_m @ src.data.vertices[vi].normal).normalized()) for vi in vmap]
                for i, co in zip(new_ids, new_pos):
                    me.vertices[i].co = co
                    for k in me.shape_keys.key_blocks:
                        k.data[i].co = co
                if base_cn is None:
                    base_cn = old_cn if len(old_cn) == n_loops0 else []
                all_new_cn.extend(new_cn)
                vg = tgt.vertex_groups.get("DOA_FACE_BUILT") or tgt.vertex_groups.new(name="DOA_FACE_BUILT")
                vg.add(new_ids, 1.0, 'REPLACE')
                if head_group:
                    hg = tgt.vertex_groups.get(head_group) or tgt.vertex_groups.new(name=head_group)
                    hg.add(new_ids, 1.0, 'REPLACE')
                cards.append({'tag': tag, 'verts': new_ids, 'full': [list(c) for c in new_pos], 'shown': keys,
                              'nrm': [list(n) for n in new_nrm]})
                built += 1
        me["DOA_FACE_CARDS"] = json.dumps(old_cards + cards)
        try:        # Readable shape key names
            col_ = next((c for c in bpy.data.collections if c.get('DOA_TPR_FILE') and src.name in c.all_objects), None)
            if col_ is not None:
                _mpp_name_collection(col_)
        except Exception:
            pass
        _face_apply_cards(tgt)
        # The face's own normals on the copies, set on the final
        # (hidden = shrunk) shape the export reads - set before the shrink
        # they came out flipped / random (Kat K10 check: -0.07 agreement)
        if FACE_COPY_NORMALS and base_cn is not None and len(me.loops) == len(base_cn) + len(all_new_cn):
            try:
                me.normals_split_custom_set([Vector(c).normalized() for c in base_cn + all_new_cn])
            except Exception:
                pass
        self.report({'INFO'}, "%d expression textures built into %s (eyes %d / mouth %d faces)" % (
            built, tgt.name, len(areas.get('eyes') or []), len(areas.get('mouth') or [])))
        return {'FINISHED'}


class DOA_OT_face_clear(bpy.types.Operator):
    """Removes the built face expressions (the face mesh is kept)"""
    bl_idname = "doa.face_clear"
    bl_label = "Remove Face Expressions"
    bl_description = "Remove the expressions made here. The face itself stays"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        src = context.active_object
        fm = _face_morphs(src) if src is not None else {}
        tgt = bpy.data.objects.get(next(iter(fm.values()))[3]) if fm else None
        n = _face_remove_built(tgt) if tgt is not None and tgt.type == 'MESH' else 0
        self.report({'INFO'}, "%d vertices removed" % n)
        return {'FINISHED'}
