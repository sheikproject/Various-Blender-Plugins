"""
ui_stage_params.py — stage cameras (CAM) and stage parameters (_Prm ZAR)
=======================================================================

Import (called from zmb_bin_import for stage .bin files):
  * every CAM clip becomes a Blender camera (position, rotation, FOV and
    near/far clip keyframed at the clip's own key times) plus a "target"
    empty for the look-at track;
  * _Prm.bin member 0 (monitor movie mode + name) and member 1 (effect per
    EFF_03_* locator) become editable settings on the stage collection.

Everything is shown in 3D View > Sidebar > DDR Wii > Stage Settings and is
written back by "Save into .bin".
"""

from __future__ import annotations

import math
import os

import bpy
import mathutils
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty,
                       IntProperty, PointerProperty, StringProperty)
from bpy.types import Operator, Panel, PropertyGroup, UIList

from . import zmb_stage_params as sp
from . import zmb_wii

# Game (Y-up) <-> Blender (Z-up): (x, y, z) -> (x, -z, y)
_A = mathutils.Matrix(((1, 0, 0), (0, 0, -1), (0, 1, 0)))
_A_INV = _A.transposed()
SENSOR = 24.0   # vertical sensor size used to express the vertical FOV


def _g2b(v):
    return _A @ mathutils.Vector(v)


def _b2g(v):
    return _A_INV @ mathutils.Vector(v)


def _quat_g2b(x, y, z, w):
    # The clip's quaternion is the camera frame in game space with the same
    # local convention as a Blender camera once the axes are converted.
    r = mathutils.Quaternion((w, x, y, z)).to_matrix()
    return (_A @ r @ _A_INV).to_quaternion()


def _quat_b2g(q):
    r = _A_INV @ q.to_matrix() @ _A
    g = r.to_quaternion()
    return (g.x, g.y, g.z, g.w)


def _fov_to_lens(fov):
    fov = max(0.1, min(179.0, fov))
    return (SENSOR / 2.0) / math.tan(math.radians(fov) / 2.0)


def _lens_to_fov(lens):
    return math.degrees(2.0 * math.atan((SENSOR / 2.0) / max(lens, 1e-4)))


def _fps(context):
    r = context.scene.render
    return r.fps / r.fps_base


# ─────────────────────────────────────────────────────────────────────────────
# Property groups
# ─────────────────────────────────────────────────────────────────────────────

class DDRWII_EffectRecord(PropertyGroup):
    locator: StringProperty(name="Locator")
    effect: IntProperty(name="Effect", min=-1, max=127, default=0,
                        description="Stage effect played at this EFF_03_ locator "
                                    "(index into the stage's effect list, -1 = none)")
    flag_a: IntProperty(name="B1", min=0, max=255, default=255,
                        description="Byte 1 (the game overwrites it when the effect starts)")
    flag_b: IntProperty(name="B2", min=0, max=255, default=1,
                        description="Byte 2 (purpose not identified; kept as stored)")


class DDRWII_StageSettings(PropertyGroup):
    bin_path: StringProperty()
    movie_member: StringProperty()
    movie_mode: EnumProperty(name="Monitor Movie", items=sp.MOVIE_MODES, default="0")
    movie_name: StringProperty(name="Movie Name", maxlen=200,
                               description="bgvNN for movie/bgv/<name>.thp, or the part used "
                                           "in the stage movie file name")
    effect_member: StringProperty()
    effects: CollectionProperty(type=DDRWII_EffectRecord)
    effect_index: IntProperty()


# ─────────────────────────────────────────────────────────────────────────────
# Import
# ─────────────────────────────────────────────────────────────────────────────

def _keyframe(datablock, path, index, frames_values, interpolation="LINEAR"):
    if datablock.animation_data is None:
        datablock.animation_data_create()
    action = datablock.animation_data.action
    if action is None:
        action = bpy.data.actions.new(f"{datablock.name}_Action")
        datablock.animation_data.action = action
    fc = action.fcurves.find(path, index=index) or action.fcurves.new(path, index=index)
    fc.keyframe_points.add(len(frames_values))
    flat = []
    for f, v in frames_values:
        flat += [f, v]
    fc.keyframe_points.foreach_set("co", flat)
    for kp in fc.keyframe_points:
        kp.interpolation = interpolation
    fc.update()
    return fc


def _import_camera(context, clip, name, coll, bin_path, member):
    fps = _fps(context)
    start = context.scene.frame_start

    def fr(t):
        return start + t * fps

    cam_data = bpy.data.cameras.new(name)
    cam_data.sensor_fit = "VERTICAL"
    cam_data.sensor_height = SENSOR
    cam = bpy.data.objects.new(name, cam_data)
    cam.rotation_mode = "QUATERNION"
    coll.objects.link(cam)
    target = bpy.data.objects.new(name + "_target", None)
    target.empty_display_type = "SPHERE"
    target.empty_display_size = 1.0
    coll.objects.link(target)

    pos, rot, fov, tgt, near, far = clip.tracks
    if pos:
        p0 = _g2b(pos[0][1:4])
        cam.location = p0
        for axis in range(3):
            _keyframe(cam, "location", axis, [(fr(k[0]), _g2b(k[1:4])[axis]) for k in pos])
    if rot:
        quats, prev = [], None
        for k in rot:
            q = _quat_g2b(*k[1:5])
            if prev is not None and prev.dot(q) < 0:
                q.negate()
            quats.append((fr(k[0]), q))
            prev = q
        cam.rotation_quaternion = quats[0][1]
        for axis in range(4):
            _keyframe(cam, "rotation_quaternion", axis, [(f, q[axis]) for f, q in quats])
    if fov:
        cam_data.lens = _fov_to_lens(fov[0][1])
        _keyframe(cam_data, "lens", 0, [(fr(k[0]), _fov_to_lens(k[1])) for k in fov])
    if tgt:
        target.location = _g2b(tgt[0][1:4])
        for axis in range(3):
            _keyframe(target, "location", axis, [(fr(k[0]), _g2b(k[1:4])[axis]) for k in tgt])
    if near:
        cam_data.clip_start = max(1e-4, near[0][1])
        _keyframe(cam_data, "clip_start", 0, [(fr(k[0]), max(1e-4, k[1])) for k in near])
    if far:
        cam_data.clip_end = far[0][1]
        _keyframe(cam_data, "clip_end", 0, [(fr(k[0]), k[1]) for k in far])

    cam.ddrwii_cam.bin_path = bin_path
    cam.ddrwii_cam.member = member
    cam.ddrwii_cam.duration = clip.duration
    cam.ddrwii_cam.target = target
    cam.ddrwii_cam.empty_tracks = ",".join(str(i) for i, t in enumerate(clip.tracks) if not t)
    cam["ddrwii_cam_tail"] = clip.tail.hex()
    cam["ddrwii_cam_padding"] = clip.padding.hex()
    return cam


def import_stage_extras(context, bin_path, files, root, col_zmb, stem, report):
    """Cameras and _Prm settings of an extracted stage .bin."""
    cams = []
    movie = effects = None
    for member, path in files.items():
        with open(path, "rb") as fh:
            data = fh.read()
        if sp.is_cam(data):
            cams.append((member, data))
        elif sp.is_zar(data):
            try:
                zar = sp.parse_zar(data)
            except Exception:
                continue
            if movie is None and sp.is_movie_param(zar):
                movie = (member, zar)
            elif effects is None and sp.is_effect_param(zar):
                effects = (member, zar)

    if cams:
        coll = bpy.data.collections.new(f"{stem}_cameras")
        root.children.link(coll)
        for member, data in cams:
            label = member.replace(".bin", "").replace("/", " ")
            _import_camera(context, sp.parse_cam(data), label, coll, bin_path, member)

    st = root.ddrwii_stage
    st.bin_path = bin_path
    if movie is not None:
        mode, name = sp.get_movie(movie[1])
        st.movie_member = movie[0]
        valid = {i[0] for i in sp.MOVIE_MODES}
        st.movie_mode = str(mode) if str(mode) in valid else "0"
        st.movie_name = name
    if effects is not None:
        st.effect_member = effects[0]
        locators = []
        if col_zmb is not None:
            nodes = sorted(list(col_zmb.bones) + list(col_zmb.mesh_nodes), key=lambda n: n.node_idx)
            locators = [n.name for n in nodes if n.name.startswith("EFF_") and n.name[4:7] == "03_"]
        st.effects.clear()
        for i, (eff, b1, b2) in enumerate(sp.get_effects(effects[1])):
            rec = st.effects.add()
            rec.locator = locators[i] if i < len(locators) else f"(no EFF_03 locator #{i})"
            rec.effect = eff - 256 if eff > 127 else eff
            rec.flag_a, rec.flag_b = b1, b2
        # Locators that exist but have no record yet (the game reads none for them)
        for name in locators[len(st.effects):]:
            rec = st.effects.add()
            rec.locator = name
            rec.effect = -1
            rec["ddrwii_unused"] = True
    return len(cams)


# ─────────────────────────────────────────────────────────────────────────────
# Export
# ─────────────────────────────────────────────────────────────────────────────

def _fcurves(idblock, path):
    ad = idblock.animation_data if idblock is not None else None
    if ad is None or ad.action is None:
        return []
    return [fc for fc in ad.action.fcurves if fc.data_path == path]


def _key_frames(*fcurve_lists):
    frames = set()
    for fcs in fcurve_lists:
        for fc in fcs:
            frames.update(round(kp.co[0], 4) for kp in fc.keyframe_points)
    return sorted(frames)


def _eval(fcs, index, frame, default):
    for fc in fcs:
        if fc.array_index == index:
            return fc.evaluate(frame)
    return default


def clip_from_camera(context, cam):
    fps = _fps(context)
    start = context.scene.frame_start
    props = cam.ddrwii_cam
    dur = props.duration
    empty = {int(x) for x in props.empty_tracks.split(",") if x != ""}

    def times(frames):
        if not frames:
            return [0.0, dur]
        return [(f - start) / fps for f in frames]

    def fr(t):
        return start + t * fps

    tracks = []
    # position
    loc = _fcurves(cam, "location")
    tracks.append([(t,) + tuple(_b2g([_eval(loc, i, fr(t), cam.location[i]) for i in range(3)]))
                   for t in times(_key_frames(loc))])
    # rotation
    if cam.rotation_mode == "QUATERNION":
        rq = _fcurves(cam, "rotation_quaternion")
        keys = []
        for t in times(_key_frames(rq)):
            q = mathutils.Quaternion([_eval(rq, i, fr(t), cam.rotation_quaternion[i])
                                      for i in range(4)]).normalized()
            keys.append((t,) + _quat_b2g(q))
    else:
        re_ = _fcurves(cam, "rotation_euler")
        keys = []
        for t in times(_key_frames(re_)):
            e = mathutils.Euler([_eval(re_, i, fr(t), cam.rotation_euler[i]) for i in range(3)],
                                cam.rotation_mode)
            keys.append((t,) + _quat_b2g(e.to_quaternion()))
    tracks.append(keys)
    data = cam.data
    lens = _fcurves(data, "lens")
    tracks.append([(t, _lens_to_fov(_eval(lens, 0, fr(t), data.lens)))
                   for t in times(_key_frames(lens))])
    target = props.target
    if target is not None:
        tl = _fcurves(target, "location")
        tracks.append([(t,) + tuple(_b2g([_eval(tl, i, fr(t), target.location[i])
                                          for i in range(3)]))
                       for t in times(_key_frames(tl))])
    else:
        tracks.append([])
    cs = _fcurves(data, "clip_start")
    tracks.append([(t, _eval(cs, 0, fr(t), data.clip_start)) for t in times(_key_frames(cs))])
    ce = _fcurves(data, "clip_end")
    tracks.append([(t, _eval(ce, 0, fr(t), data.clip_end)) for t in times(_key_frames(ce))])
    rot_fcs = _fcurves(cam, "rotation_quaternion") + _fcurves(cam, "rotation_euler")
    tgt_fcs = _fcurves(target, "location") if target is not None else []
    animated = {1: rot_fcs, 2: lens, 3: tgt_fcs, 4: cs, 5: ce}
    # Tracks the original clip left empty stay empty unless you animated them.
    for k in empty:
        if k in animated and not animated[k]:
            tracks[k] = []
    if target is None:
        tracks[3] = []
    tail = bytes.fromhex(cam.get("ddrwii_cam_tail", "")) or b"\x00" * 12
    padding = bytes.fromhex(cam.get("ddrwii_cam_padding", ""))
    return sp.CamClip(dur, tracks, tail, padding)


def _same_clip(a, b, tol=2e-3):
    if abs(a.duration - b.duration) > 1e-5:
        return False
    for k, (ta, tb) in enumerate(zip(a.tracks, b.tracks)):
        if len(ta) != len(tb):
            return False
        for ka, kb in zip(ta, tb):
            if k == 1 and sum(x * y for x, y in zip(ka[1:], kb[1:])) < 0:
                kb = (kb[0],) + tuple(-v for v in kb[1:])   # q and -q are the same rotation
            for x, y in zip(ka, kb):
                if abs(x - y) > tol * max(1.0, abs(x)):
                    return False
    return True


def stage_changes(context):
    """{bin path: {member: bytes}} for every changed camera / _Prm setting."""
    changes = {}
    archives = {}

    def current(bin_path, member):
        if bin_path not in archives:
            archives[bin_path] = zmb_wii.parse_file(bin_path)
        entry = zmb_wii.find(archives[bin_path], member)
        return entry.data if entry is not None else None

    for cam in bpy.data.objects:
        if cam.type != "CAMERA" or not cam.ddrwii_cam.member:
            continue
        p = cam.ddrwii_cam
        if not os.path.isfile(p.bin_path):
            continue
        clip = clip_from_camera(context, cam)
        old = current(p.bin_path, p.member)
        if old is None or (sp.is_cam(old) and _same_clip(sp.parse_cam(old), clip)):
            continue   # untouched: keep the original bytes (no float round-off)
        changes.setdefault(p.bin_path, {})[p.member] = sp.build_cam(clip)
    for coll in bpy.data.collections:
        st = coll.ddrwii_stage
        if not st.bin_path or not os.path.isfile(st.bin_path):
            continue
        if st.movie_member:
            old = current(st.bin_path, st.movie_member)
            if old is not None:
                zar = sp.parse_zar(old)
                sp.set_movie(zar, int(st.movie_mode), st.movie_name)
                new = sp.build_zar(zar)
                if new != old:
                    changes.setdefault(st.bin_path, {})[st.movie_member] = new
        if st.effect_member:
            old = current(st.bin_path, st.effect_member)
            if old is not None:
                zar = sp.parse_zar(old)
                records = [(r.effect & 0xFF, r.flag_a, r.flag_b) for r in st.effects
                           if not r.get("ddrwii_unused") or r.effect >= 0]
                sp.set_effects(zar, records)
                new = sp.build_zar(zar)
                if new != old:
                    changes.setdefault(st.bin_path, {})[st.effect_member] = new
    return changes


# ─────────────────────────────────────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────────────────────────────────────

class DDRWII_CamSettings(PropertyGroup):
    bin_path: StringProperty()
    member: StringProperty()
    duration: FloatProperty(name="Clip Length (s)", min=0.0, default=3.0,
                            description="Stored in the CAM header; the game plays the "
                                        "keys up to this time")
    target: PointerProperty(name="Target", type=bpy.types.Object,
                            description="Empty that holds the look-at target track")
    empty_tracks: StringProperty()


def _stage_collection(context):
    obj = context.active_object
    candidates = []
    if obj is not None:
        candidates += list(obj.users_collection)
    candidates += [context.collection] if context.collection else []
    seen = set()
    while candidates:
        coll = candidates.pop(0)
        if coll is None or coll.name in seen:
            continue
        seen.add(coll.name)
        if coll.ddrwii_stage.bin_path:
            return coll
        for parent in bpy.data.collections:
            if coll.name in parent.children:
                candidates.append(parent)
    stages = [c for c in bpy.data.collections if c.ddrwii_stage.bin_path]
    return stages[0] if len(stages) == 1 else None


class DDRWII_UL_Effects(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.label(text=item.locator, icon="EMPTY_AXIS")
        row.prop(item, "effect", text="Effect")


class DDRWII_OT_StageCamView(Operator):
    """Make this stage camera the scene camera and look through it"""
    bl_idname = "ddrwii.stage_cam_view"
    bl_label = "Look Through"
    name: StringProperty()

    def execute(self, context):
        cam = bpy.data.objects.get(self.name)
        if cam is None:
            return {"CANCELLED"}
        context.scene.camera = cam
        for o in context.selected_objects:
            o.select_set(False)
        cam.select_set(True)
        context.view_layer.objects.active = cam
        p = cam.ddrwii_cam
        context.scene.frame_end = max(context.scene.frame_end,
                                      int(context.scene.frame_start + p.duration * _fps(context)))
        for area in context.screen.areas if context.screen else []:
            if area.type == "VIEW_3D":
                area.spaces.active.region_3d.view_perspective = "CAMERA"
        return {"FINISHED"}


class DDRWII_PT_StagePanelParams(Panel):
    bl_label = "Stage Settings (.bin)"
    bl_idname = "DDRWII_PT_stage_params"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "DDR Wii"

    def draw(self, context):
        layout = self.layout
        coll = _stage_collection(context)
        if coll is None:
            layout.label(text="Import a stage .bin, then select one of its objects",
                         icon="INFO")
            return
        st = coll.ddrwii_stage
        layout.label(text=os.path.basename(st.bin_path), icon="PACKAGE")

        box = layout.box()
        box.label(text="Monitor Movie (_Prm 0)", icon="FILE_MOVIE")
        if st.movie_member:
            box.prop(st, "movie_mode", text="Mode")
            row = box.row()
            row.enabled = st.movie_mode != "0"
            row.prop(st, "movie_name", text="Name")
            if st.movie_mode == "1":
                box.label(text=f"movie/bgv/{st.movie_name}.thp")
            elif st.movie_mode == "3":
                box.label(text=f"movie/stage/{st.movie_name}.thp")
        else:
            box.label(text="This stage has no movie parameter block")

        box = layout.box()
        box.label(text="Effects at EFF_03_ locators (_Prm 1)", icon="SHADERFX")
        if st.effect_member:
            box.template_list("DDRWII_UL_Effects", "", st, "effects", st, "effect_index", rows=3)
            if st.effects:
                rec = st.effects[st.effect_index]
                row = box.row(align=True)
                row.prop(rec, "flag_a")
                row.prop(rec, "flag_b")
        else:
            box.label(text="This stage has no effect parameter block")

        box = layout.box()
        box.label(text="Cameras (_CAM)", icon="CAMERA_DATA")
        cams = [o for o in bpy.data.objects
                if o.type == "CAMERA" and o.ddrwii_cam.bin_path == st.bin_path]
        if not cams:
            box.label(text="No camera clips")
        for cam in sorted(cams, key=lambda o: o.name):
            row = box.row(align=True)
            op = row.operator(DDRWII_OT_StageCamView.bl_idname, text="",
                              icon="VIEW_CAMERA" if context.scene.camera == cam else "CAMERA_DATA")
            op.name = cam.name
            row.label(text=cam.name)
            row.prop(cam.ddrwii_cam, "duration", text="s")
        box.label(text="Edit by moving the camera / target and keyframing", icon="INFO")
        layout.operator("ddrwii.save_into_bin", icon="FILE_TICK")


classes = (
    DDRWII_EffectRecord,
    DDRWII_StageSettings,
    DDRWII_CamSettings,
    DDRWII_UL_Effects,
    DDRWII_OT_StageCamView,
    DDRWII_PT_StagePanelParams,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Collection.ddrwii_stage = PointerProperty(type=DDRWII_StageSettings)
    bpy.types.Object.ddrwii_cam = PointerProperty(type=DDRWII_CamSettings)


def unregister():
    del bpy.types.Object.ddrwii_cam
    del bpy.types.Collection.ddrwii_stage
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
