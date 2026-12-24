"""The .cat and the armature of a model in the scene."""

import os
import time

import bpy

from ..exporting.originals import _file_crc, _kept_originals
from ..exporting.scene import _find_doa_model_collection
from ..formats.cat_physics import parse_cat_pendulums


def _model_cat(col):
    """The .cat a model was imported with: the file itself or the
    copy an export kept of it. A .orig beside it can be another model's (a
    finished kas02.cat put over the game's, whose .orig stayed): taking that
    one lost the prop, chains, cloth and bust of the imported model."""
    cat = str(col.get("DOA_CAT_FILE", "") or "") if col is not None else ""
    if not cat:
        return ""
    base = str(col.get("DOA_CAT_BASE", "") or "")
    kept = _kept_originals(cat)
    want = str(col.get("DOA_CAT_CRC", "") or "")
    if want:
        for c in [base, cat] + kept:
            if c and _file_crc(c) == want:
                return c
    else:
        # imported by an older version: the .tpr's size tells which pair it was
        src, size = str(col.get("DOA_TPR_FILE", "") or ""), col.get("DOA_TPR_SIZE")
        o = src + ".orig"
        if (size is not None and os.path.isfile(src) and os.path.isfile(o)
                and os.path.getsize(src) == int(size) != os.path.getsize(o)):
            return cat
    if base and os.path.isfile(base):
        return base
    return kept[0] if kept else cat


def _doa_part_armature(context):
    """The armature of the model being worked on - also a head /
    hair part (kasAA), which has no Hips. The Physics panel showed the
    body's chains (kas00: "None yet") for chains just made on the head."""
    def is_doa(o):
        return o is not None and o.type == "ARMATURE" and any("DOA_HIELAY_INDEX" in b for b in o.data.bones)
    ob = context.active_object
    for o in [ob] + [x for x in context.selected_objects if x != ob]:
        if o is None:
            continue
        if is_doa(o):
            return o
        if o.type == 'MESH':
            for c in bpy.data.collections:
                if c.get("DOA_TPR_FILE") and o.name in c.all_objects:
                    a = next((x for x in c.all_objects if is_doa(x)), None)
                    if a is not None:
                        return a
            if o.parent is not None and is_doa(o.parent):
                return o.parent
    return _doa_body_armature(context)


def _doa_body_armature(context):
    ob = context.active_object
    cands = [ob] if ob is not None and ob.type == "ARMATURE" else []
    cands += [o for o in context.selected_objects if o.type == "ARMATURE"]
    cands += [o for o in bpy.data.objects if o.type == "ARMATURE"]
    return next((o for o in cands if any(b.name.endswith("-Hips") and not b.name.startswith(("lo-", "sh-"))
                                         for b in o.data.bones)), None)


_ARM_CAT = {}


def _arm_cat(arm_obj):
    """v3.90.32: (bytes of the .cat arm_obj's model was imported with, its
    vertex / object chains), read again only when the file changes."""
    col = _find_doa_model_collection(arm_obj) if arm_obj is not None else None
    src = str(col.get("DOA_CAT_FILE", "") or "") if col is not None else ""
    if not src:
        return b'', []
    now = time.perf_counter()
    hit = _ARM_CAT.get(src)
    if hit is not None and now - hit[0] < 2.0:
        return hit[2], hit[3]
    try:
        cat = _model_cat(col)
        st_ = os.stat(cat)
        sig = (cat, st_.st_mtime_ns, st_.st_size)
        if hit is not None and hit[1] == sig:
            _ARM_CAT[src] = (now,) + hit[1:]
            return hit[2], hit[3]
        with open(cat, "rb") as f:
            d = f.read()
        ch = parse_cat_pendulums(None, data=d)
    except Exception:
        sig, d, ch = None, b'', []
    _ARM_CAT[src] = (now, sig, d, ch)
    return d, ch
