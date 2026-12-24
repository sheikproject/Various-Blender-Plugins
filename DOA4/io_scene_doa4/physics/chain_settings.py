"""Settings of new and original chains, straps and cloth, as shown in the panel."""

import math
import os
import struct

import bpy
from mathutils import Vector

from ..exporting.scene import _body_bone, _iter_collection_tree
from ..formats.bones import BONES_NAMES
from ..formats.cat_physics import _cat_records, parse_cat_pendulums
from .chain_bones import _newchain_bones, _swing_chain_bones
from .chain_presets import (
    CHAIN_PRESETS, NEWCHAIN_AUTO, NEWCHAIN_FIELDS, NEWCHAIN_SETTINGS, NEWCHAIN_SETTING_NAMES,
    NEWCHAIN_SHORT_PANEL, _chain_auto_settings)
from .cloth import CLOTH_PRESETS
from .collision_shapes import _coll_bone_frame, _coll_clean_name, _nearest_chain
from .model_cat import _arm_cat, _model_cat


# ---------------------------------------------------------------------------
# Physics panel - swing chains made from bones
# ---------------------------------------------------------------------------
_NEWCHAIN_ITEMS = []


def _model_col_of_armature(arm):
    """The model collection (DOA_TPR_FILE) whose tree holds the armature."""
    for col in bpy.data.collections:
        if col.get('DOA_TPR_FILE') and any(arm.name in c.objects for c in _iter_collection_tree(col)):
            return col
    return None


def _newchain_like_items(self, context):
    items = [("-1", "Auto", "Copy the settings and collision shapes of a chain on the same body bone "
                            "(else the costume's first hair chain, else the shipped median)")]
    arm = context.active_object
    col = _model_col_of_armature(arm) if arm is not None and arm.type == 'ARMATURE' else None
    cat = _model_cat(col)
    if cat and os.path.isfile(cat):
        for ci, c in enumerate(parse_cat_pendulums(cat)):
            if c['target_classified']:
                b = BONES_NAMES[c['bone_type']] if c['bone_type'] < len(BONES_NAMES) else "bone %d" % c['bone_type']
                items.append((str(ci), "Chain %d (%s, %d joints)" % (ci, b, c['joint_count']),
                              "Copy chain %d's settings and collision shapes" % ci))
    _NEWCHAIN_ITEMS[:] = items       # Blender needs the strings kept alive
    return _NEWCHAIN_ITEMS


def _gravity_ui(bone):
    """Every chain setting on the chain's first bone, with its slider
    range (-1 = automatic: the copied chain's, or the shipped medians)."""
    for n_, label, desc, lo, hi, slo, shi in NEWCHAIN_SETTINGS:
        key = "DOA_NEWCHAIN_" + n_.upper()
        if key not in bone:
            bone[key] = -1.0
        try:
            bone.id_properties_ui(key).update(min=lo, max=hi, soft_min=slo, soft_max=shi, precision=4, step=0.1,
                                              description=desc + ". -1 = automatic")
        except Exception:
            pass


def _orig_chains(arm_obj):
    """v3.90.32: {.cat record: (kind 'swing' / 'object', number, bones)} of the
    file's own type 1 chains that have bones in Blender."""
    out = {}
    if arm_obj is None:
        return out
    for ci, bones in _swing_chain_bones(arm_obj).items():
        out[int(bones[0]["DOA_SWING_CAT_RECORD"])] = ('swing', ci, bones)
    objs = {}
    for b in arm_obj.data.bones:
        if b.get("DOA_OBJ_CHAIN_RECORD") is not None:
            objs.setdefault(int(b["DOA_OBJ_CHAIN_RECORD"]), []).append(b)
    for n_, (rec, bones) in enumerate(sorted(objs.items())):
        if rec not in out:
            out[rec] = ('object', n_, sorted(bones, key=lambda b: int(b.get("DOA_OBJ_CHAIN_SEGMENT", 0))))
    straps, cloth = {}, {}
    for b in arm_obj.data.bones:
        if b.get("DOA_SWING15_RECORD") is not None:
            straps.setdefault(int(b["DOA_SWING15_RECORD"]), []).append(b)
        elif b.get("DOA_CLOTH_PIECE") is not None and b.get("DOA_CLOTH_NODE") is not None:
            cloth.setdefault(str(b["DOA_CLOTH_PIECE"]), []).append(b)
    for n_, (rec, bones) in enumerate(sorted(straps.items())):
        out[rec] = ('strap', n_, sorted(bones, key=lambda b: int(b.get("DOA_SWING15_JOINT", 0))))
    if cloth:
        # pieces brought over from another model are not in this model's .cat
        for name, rec in _cloth_property_offsets(_arm_cat(arm_obj)[0]).items():
            if name in cloth:
                out[rec] = ('cloth', name, sorted(cloth[name], key=lambda b: int(b["DOA_CLOTH_NODE"])))
    return out


# The game's cloths that Make Cloth and Original Physics can copy.
CLOTH_PRESET_ITEMS = (
    ('auto', "Auto", "From the cloth's body bone: Head hair, Chest cape, Hips / legs skirt, arms sleeve"),
    ('hair', "Hair", "aya05's inner hair lock (head collision only)"),
    ('cape', "Cape", "hel03's cape (chest and upper-arm collision)"),
    ('skirt', "Skirt", "rtm01's skirt (hips and leg collision)"),
    ('sleeve_l', "Sleeve (left)", "hak08's left furisode sleeve (arm and body collision)"),
    ('sleeve_r', "Sleeve (right)", "hak08's right furisode sleeve (arm and body collision)"),
    # More shipped pieces (PROPERTY +0x64 = the wind value they carry)
    ('flap_front', "Dress Flap (front)", "lei06's front dress flap (wind 0.8)"),
    ('flap_back', "Dress Flap (back)", "lei06's back dress flap (wind 0.8)"),
    ('kimono_skirt', "Kimono Skirt", "hak08's long kimono skirt (wind 0.75)"),
    ('obi', "Obi Tails", "hak08's obi bow tails (wind 0.5)"),
    ('sword_cloth', "Sword Cloth", "boy00's sword cloth (wind 0.75)"),
    ('arm_cloth', "Arm Cloth", "hak10's arm cloth (wind 0)"),
    ('long_hair', "Long Hair (Kasumi)", "kasAA's long hair (wind 0)"),
    ('long_hair_lei', "Long Hair (Lei Fang)", "leiAA's long hair (wind 0)"),
)


# Straps (.cat type 15) hang between two fixed points. The game's step
# (82344DE0) reads only these four settings; there is no shape hold.
STRAP_FIELDS = (("gravity", 0x30), ("follow", 0x34), ("damping", 0x38), ("wind", 0x40))


# The file's own cloth: offsets in the piece's PROPERTY block. Stiffness is
# five springs (edges, diagonals, bends) that keep their proportions.
CLOTH_FIELDS = (("gravity", 0x34), ("damping", 0x40), ("wind", 0x64), ("stiffness", 0x4C), ("max_move", 0x44))
CLOTH_SPRINGS = (0x4C, 0x50, 0x54, 0x58, 0x5C)
CLOTH_SETTINGS = (
    ("gravity", "Gravity", "How strongly the cloth is pulled down. The game uses 0.0125 to 0.03", 0.0, 0.1, 0.0, 0.05),
    ("damping", "Damping", "Low = it comes to rest quickly, high = it keeps swinging. The game uses 0.15 to 0.5, mostly 0.2", 0.0, 1.0, 0.0, 1.0),
    ("wind", "Wind", "How much the stage's wind moves the cloth. 0 = not at all (most hair), 0.8 = Lei Fang's dress",
     0.0, 1.0, 0.0, 1.0),
    ("stiffness", "Stiffness", "How firmly the cloth keeps its size and shape. Higher = less stretching. "
                               "The game uses 0.2 to 0.3; far above that it starts to shake", 0.0, 0.6, 0.05, 0.5),
    ("max_move", "Max speed", "The furthest a point of the cloth can move in one frame, in metres. "
                              "The game always uses 0.1", 0.0, 0.5, 0.01, 0.2),
)


def _cloth_property_offsets(catb):
    """{cloth piece name: file offset of its PROPERTY block} of a .cat."""
    out = {}
    if len(catb) < 0x20:
        return out
    u = lambda o: struct.unpack_from(">L", catb, o)[0]
    try:
        mc = u(0x14)
        if not mc or bytes(catb[mc:mc + 11]) != b"MULTI_CLOTH":
            return out
        for i in range(min(u(mc + 0x18), 64)):
            c0 = mc + u(mc + u(mc + 0x1C) + 4 * i)
            name = bytes(catb[c0 + u(c0 + 0x14):][:33]).split(b"\0")[0].decode("ascii", "replace")
            p = c0 + u(c0 + 0x20)
            if bytes(catb[p:p + 8]) == b"PROPERTY" and p + 0xA0 <= len(catb):
                out.setdefault(name if name.strip() else "cloth%d" % i, p)
    except struct.error:
        pass
    return out


def _orig_kind(catb, rec):
    """'cloth', 'strap' (type 15) or 'chain' (type 1): what the .cat has at `rec`."""
    if bytes(catb[rec:rec + 8]) == b"PROPERTY":
        return 'cloth'
    return 'strap' if any(r == rec for _k, _b, r in _cat_records(catb, (15,))) else 'chain'


def _orig_rows(catb, rec):
    """The slider rows (name, label, tooltip, limits) for the record at `rec`."""
    kind = _orig_kind(catb, rec)
    if kind == 'cloth':
        return CLOTH_SETTINGS
    if kind == 'strap':
        names = {n for n, _o in STRAP_FIELDS}
        return tuple(r for r in NEWCHAIN_SETTINGS if r[0] in names)
    return NEWCHAIN_SETTINGS


def _orig_file_settings(catb, rec):
    """{setting: the .cat record's value}; no 'rest' for mode 0 records (their
    +0x24 holds angles, not a pull). {} when the record is not in the file."""
    if not catb or rec + 0x68 > len(catb):
        return {}
    kind = _orig_kind(catb, rec)
    if kind != 'chain':
        out = {n_: struct.unpack_from('>f', catb, rec + o_)[0]
               for n_, o_ in (CLOTH_FIELDS if kind == 'cloth' else STRAP_FIELDS)}
        if kind == 'cloth':
            out['gravity'] = -out['gravity']       # stored as a downward (negative) value
        return out
    out = {n_: struct.unpack_from('>f', catb, rec + o_)[0] for n_, o_ in NEWCHAIN_FIELDS}
    if catb[rec + 3] != 0:
        out['rest'] = math.sqrt(sum(x * x for x in struct.unpack_from('>3f', catb, rec + 0x24)))
    return out


def _orig_settings(catb, rec, b0):
    """The record's settings with the edits made in Blender over them."""
    out = _orig_file_settings(catb, rec)
    for n_ in out:
        v = b0.get("DOA_ORIGCHAIN_" + n_.upper())
        if v is not None:
            out[n_] = float(v)
    return out


def _same_setting(a, b):
    return abs(float(a) - float(b)) <= 1e-6


def _orig_chain_ui(arm_obj, bones, rec, reset=False):
    """The file's values as editable sliders on the chain's first bone."""
    catb = _arm_cat(arm_obj)[0]
    vals = _orig_file_settings(catb, rec)
    for n_, _label, desc, _lo, hi, slo, shi in (_orig_rows(catb, rec) if vals else ()):
        if n_ not in vals:
            continue
        key = "DOA_ORIGCHAIN_" + n_.upper()
        if reset or key not in bones[0]:
            bones[0][key] = float(vals[n_])
        try:
            bones[0].id_properties_ui(key).update(
                min=min(-1.0 if n_ == "gravity" else 0.0, vals[n_]), max=max(hi, vals[n_]), soft_min=min(slo, vals[n_]),
                soft_max=max(shi, vals[n_]), precision=4, step=0.1, description=desc)
        except Exception:
            pass
    return bool(vals)


def _orig_chains_ui_all(arm_obj):
    for rec, (_k, _n, bones) in _orig_chains(arm_obj).items():
        _orig_chain_ui(arm_obj, bones, rec)


def _orig_chain_edits(arm_obj, catb):
    """{record: {setting: new value}} of the chains whose settings differ from the file's."""
    out = {}
    for rec, (_k, _n, bones) in _orig_chains(arm_obj).items():
        f_ = _orig_file_settings(catb, rec)
        ch = {n_: v for n_, v in _orig_settings(catb, rec, bones[0]).items() if not _same_setting(v, f_[n_])}
        if ch:
            out[rec] = ch
    return out


def _write_orig_chain_edits(catb, arm_obj, cleanname, report):
    """The edited settings into the file's own records, in place
    (record +8 .. +0x40; shape hold = the length of the rest pull +0x24)."""
    edits = _orig_chain_edits(arm_obj, catb) if arm_obj is not None else {}
    if not edits:
        return catb
    d = bytearray(catb)
    chains = _orig_chains(arm_obj)
    for rec, ch in edits.items():
        kind = _orig_kind(catb, rec)
        if kind == 'strap':
            for n_, o_ in STRAP_FIELDS:
                if n_ in ch:
                    struct.pack_into('>f', d, rec + o_, ch[n_])
            continue
        if kind == 'cloth':
            for n_, o_ in CLOTH_FIELDS:
                if n_ in ch and n_ != 'stiffness':
                    struct.pack_into('>f', d, rec + o_, -ch[n_] if n_ == 'gravity' else ch[n_])
            if 'stiffness' in ch:
                old = struct.unpack_from('>f', catb, rec + CLOTH_SPRINGS[0])[0]
                for o_ in CLOTH_SPRINGS:
                    v = struct.unpack_from('>f', catb, rec + o_)[0]
                    struct.pack_into('>f', d, rec + o_, min(1.0, v * ch['stiffness'] / old) if old > 0
                                     else ch['stiffness'])
            continue
        for n_, o_ in NEWCHAIN_FIELDS:
            if n_ in ch:
                struct.pack_into('>f', d, rec + o_, ch[n_])
        if 'rest' in ch:
            v = struct.unpack_from('>3f', d, rec + 0x24)
            L = math.sqrt(sum(x * x for x in v))
            if L < 1e-9:
                # no pull in the file: toward the modelled first segment
                v = _orig_rest_dir(arm_obj, cleanname, d, rec, chains[rec][2])
                L = 1.0
            struct.pack_into('>3f', d, rec + 0x24, *(x / L * max(ch['rest'], 0.0) for x in v))
    report['cat_chains_edited'] = len(edits)
    report['warnings'].append("physics: settings of %d original parts changed (%s)" % (
        len(edits), ", ".join("%s %s" % (chains[r][0], chains[r][1]) for r in sorted(edits))))
    return bytes(d)


def _orig_rest_dir(arm_obj, cleanname, catb, rec, bones):
    """Unit direction of a file chain's first segment in its body bone's game frame."""
    _bn, M = _coll_bone_frame(arm_obj, cleanname, catb[rec + 1])
    if M is None:
        return (0.0, -1.0, 0.0)
    W = arm_obj.matrix_world
    # an imported vertex chain's bone j starts at the END of segment j
    # (8233B068); an object chain's bones are the segments themselves
    if bones[0].get("DOA_SWING_JOINT") is not None:
        v = (M.inverted() @ (W @ bones[0].head_local)) - Vector(struct.unpack_from('>3f', catb, rec + 0x14))
    else:
        v = M.inverted().to_3x3() @ (W @ bones[0].tail_local - W @ bones[0].head_local)
    return tuple(v.normalized()) if v.length > 1e-6 else (0.0, -1.0, 0.0)


def _cloth_preset_vals(key):
    """{setting: value} of one of the game's cloths in CLOTH_PRESETS."""
    p = CLOTH_PRESETS[key]['prop']
    out = {n_: struct.unpack_from('>f', p, o_)[0] for n_, o_ in CLOTH_FIELDS}
    out['gravity'] = -out['gravity']
    return out


def _cloth_preset_name(vals):
    for key, label, _d in CLOTH_PRESET_ITEMS[1:]:
        if all(abs(vals[n_] - v) <= 6e-5 for n_, v in _cloth_preset_vals(key).items()):
            return label
    return None


def _chain_preset_name(vals):
    """The name of the game preset with these settings, or None."""
    for _k, label, v in CHAIN_PRESETS:
        if all(n_ not in vals or abs(vals[n_] - p) <= 6e-5 for n_, p in zip(NEWCHAIN_SETTING_NAMES, v)):
            return label
    return None


def _orig_preset_label(arm_obj, rec, b0):
    catb = _arm_cat(arm_obj)[0]
    f_, now = _orig_file_settings(catb, rec), _orig_settings(catb, rec, b0)
    if all(_same_setting(now[n_], f_[n_]) for n_ in f_):
        return "Original"
    if _orig_kind(catb, rec) == 'cloth':
        return _cloth_preset_name(now) or "Custom"
    return _chain_preset_name(now) or "Custom"


def _new_preset_label(b0):
    vals = {n_: float(b0.get("DOA_NEWCHAIN_" + n_.upper(), -1.0)) for n_ in NEWCHAIN_SETTING_NAMES}
    if all(v <= NEWCHAIN_AUTO for v in vals.values()):
        like = int(b0.get("DOA_NEWCHAIN_LIKE", -1))
        return "Automatic" if like < 0 else "As original chain %d" % like
    return _chain_preset_name(vals) or "Custom"


def _chain_auto_from_file(arm_obj, bones, bone_name, total):
    """The settings _add_new_chains copies when they are left
    automatic: the chain it was made from, else the nearest vertex chain on
    the same body bone (else the file's first); None: the shipped medians."""
    catb, chains = _arm_cat(arm_obj)
    if not chains:
        return None
    like = int(bones[0].get("DOA_NEWCHAIN_LIKE", -1))
    if 0 <= like < len(chains):
        c = chains[like]
    elif like >= 0 or bone_name not in BONES_NAMES:
        return None
    else:
        # the exporter's own length: joints x mean segment
        if bone_name == "Hips" and total < NEWCHAIN_SHORT_PANEL:
            return None
        bi = BONES_NAMES.index(bone_name)
        vch = [c for c in chains if c['target_classified']]
        same = [c for c in vch if c['bone_type'] == bi]
        _bn, M = _coll_bone_frame(arm_obj, _coll_clean_name(arm_obj), bi)
        root = tuple(M.inverted() @ (arm_obj.matrix_world @ bones[0].head_local)) if M is not None else None
        c = (_nearest_chain(catb, same, root) if root is not None else None) or (same or vch or [None])[0]
    if c is None:
        return None
    rec = int(c['record'])
    own = _orig_chains(arm_obj).get(rec)
    out = _orig_settings(catb, rec, own[2][0]) if own else _orig_file_settings(catb, rec)
    if 'rest' not in out:
        out['rest'] = math.sqrt(sum(x * x for x in struct.unpack_from('>3f', catb, rec + 0x24)))
    return out


def _chain_settings(arm_obj, bones):
    """{setting: value} a chain is exported (and previewed) with."""
    b0 = bones[0]
    body = _body_bone(arm_obj, b0.parent.name) if b0.parent else None
    total = sum((bones[i + 1].head_local - bones[i].head_local).length for i in range(len(bones) - 1))
    total += bones[-1].length
    bone_ = str(body or "").split('-', 1)[-1]
    out = _chain_auto_from_file(arm_obj, bones, bone_, total) or _chain_auto_settings(bone_, total)
    for n_ in NEWCHAIN_SETTING_NAMES:
        v = b0.get("DOA_NEWCHAIN_" + n_.upper())
        if v is not None and float(v) > NEWCHAIN_AUTO:
            out[n_] = float(v)
    return out


def _chain_preset_items(self, context):
    return [('AUTO', "Automatic / Original", "New chain: automatic settings. Original chain: the file's own")] + [
        (k, label, "gravity %.3f, follow %.2f, damping %.2f, shape hold %.4f, falloff %.2f, bend %.2f, "
                   "wind %.2f, max speed %.3f" % v) for k, label, v in CHAIN_PRESETS]


def _active_chain(arm, kind, chain):
    """(kind, record or None, bones) of the chain an operator works on: the given one, else the active bone's."""
    if arm is None:
        return None
    act = arm.data.bones.active
    if kind != 'orig':
        for cid, bones in _newchain_bones(arm).items():
            if cid == chain or (chain < 0 and act is not None and act.name in {b.name for b in bones}):
                return 'new', None, bones
    if kind != 'new':
        for rec, (_k, _n, bones) in _orig_chains(arm).items():
            if rec == chain or (chain < 0 and act is not None and act.name in {b.name for b in bones}):
                return 'orig', rec, bones
    return None
