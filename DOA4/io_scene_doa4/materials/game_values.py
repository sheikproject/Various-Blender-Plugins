"""Shine, transparency, culling and scroll a material is exported with."""

import struct

import numpy as np

from ..exporting import options as export_options
from ..exporting.options import SOFT_REF
from ..exporting.textures import _image_rgba, _normal_alpha_mask
from ..exporting.vertex_layouts import _material_wants_tangents
from .animated import _ANIM_SCROLL
from .sources import _image_has_alpha, _material_images


# Median specular level (mean of r, g, b) and power of the character blocks
# per shader, over all 163 costumes: 0x34 colour + lightmap + normal map
# (mask in the normal map's alpha; 5398 blocks), 0x28 colour + mask texture
# (630), 0x20 colour, no mask (11406).
SHIPPED_SHINE = {0x34: (0.44, 12.0), 0x28: (0.63, 21.0), 0x20: (0.40, 15.0)}


def _default_shine(mat, shader, template_shine, cache):
    """Shine of a new material block when "Game shine" is off: the shipped
    median of the block's family (SHIPPED_SHINE). Masked families (0x34,
    0x28) take it as is - the map sets where it shines; the unmasked 0x20
    scales it by the material's Specular level (0.5 = the median). Other
    families keep the template's own. v3.28.1 used 0.5 / power 30 for all."""
    key = (mat.name if mat else None, shader)
    if key in cache:
        return cache[key]
    if shader in SHIPPED_SHINE:
        level, power = SHIPPED_SHINE[shader]
        im_ = _material_images(mat) if mat is not None else {}
        sp_ = im_.get('specular')
        if (shader == 0x28 and sp_ is not None and tuple(sp_.size) != (0, 0)
                and not sp_.get("DOA_TEX_INDEX") and sp_.get("DOA_SPEC_OF") is None):
            # The material's own specular map is the mask - full
            # shine colour, the map alone sets how much shines where. With
            # the shipped median (0.44) a typical map (aya00 test: mean
            # 0.19) gave ~0.08: no visible shine in game.
            level = 1.0
        if (shader == 0x20 and mat is not None and "DOA_CULL" not in mat
                and _material_wants_tangents(mat)):
            # A material that is normal-mapped on other pieces
            # shines there 0.44 x its mask (the normal map's alpha, power 12);
            # on a plain piece the same on average - AYA02's skin was matte on
            # the arms and shone 0.40 all over the forearms / thighs, the
            # highlight switching at every piece border
            try:
                mean = float(np.mean(_normal_alpha_mask(_material_images(mat), 32, 32)))
            except Exception:
                mean = 0.0
            lv34, pw34 = SHIPPED_SHINE[0x34]
            shine = (lv34 * mean,) * 3 + (pw34,)
            cache[key] = shine
            return shine
        if shader == 0x20:
            # no mask: the specular map's mean brightness scales it (0.25,
            # about a shipped mask's mean, gives the median), else the
            # material's Specular level (0.5 = the median)
            img = _material_images(mat).get('specular')
            if img is not None and tuple(img.size) != (0, 0):
                try:
                    mean = float(_image_rgba(img, 32, 32, color=False)[..., :3].mean())
                except Exception:
                    mean = 0.25
                level *= max(0.1, min(2.0, mean / 0.25))
            else:
                level *= max(0.0, min(2.0, 2.0 * float(_material_images(mat).get('spec', 0.5))))
        shine = (level, level, level, power)
    else:
        shine = tuple(template_shine)
    cache[key] = shine
    return shine


def _scroll_values(mat):
    """v3.53.0: (u, v per frame, mask) for layer 0 when the material's
    "Texture scroll" is on (82783400: offset = speed * (frame & mask)); the
    speed is rounded so that mask + 1 frames move a whole number of texture
    repeats - the wrap at the end of the cycle is then seamless."""
    if mat is not None and mat.name in _ANIM_SCROLL:
        return _ANIM_SCROLL[mat.name]
    if mat is None or not getattr(mat, "doa_scroll_custom", False):
        return None
    cyc = 4096
    u = round(float(mat.doa_scroll_u) / 60.0 * cyc) / cyc
    v = round(float(mat.doa_scroll_v) / 60.0 * cyc) / cyc
    return (u, v, cyc - 1 if (u or v) else 0)


def _material_shine(mat):
    """(r, g, b, power) when the material's "Game shine" is switched on in
    the DOA4 Material panel, else None (keep the file's)."""
    if mat is None or not getattr(mat, "doa_shine_custom", False):
        return None
    if "doa_shine_color" not in mat.keys() and "doa_shine_power" not in mat.keys():
        # Game shine on but no colour ever set - the panel's default
        # 0.3 grey is nobody's choice (SYD's Goth waist shone, only the belts
        # had a colour)
        return None
    if (any(k.startswith("zmb_") for k in mat.keys())
            and all(abs(float(c) - 0.3) < 1e-3 for c in mat.doa_shine_color)):
        # ZMB imports arrive with Game shine on and their source
        # game's values (Emi's face 0.3 / sharpness 3 shone all over in game).
        # That untouched 0.3 grey only counts together with a specular or
        # reflection image. Any other colour was chosen on purpose and is kept.
        imgs = _material_images(mat)
        if not any(imgs.get(r) is not None and tuple(imgs[r].size) != (0, 0) for r in ('specular', 'env')):
            return None
    return tuple(mat.doa_shine_color) + (float(mat.doa_shine_power),)


# Material Transparency -> block render states (+0x50 blend on,
# +0x54 / +0x58 source / destination blend, +0x60 alpha test, +0x64 its
# reference, +0x68 z write). The four sets the shipped stages use (7.6k
# blocks surveyed): opaque 0,6,7 / blended 1,6,7 / additive 1,6,1 /
# cut-out 1,6,7 + alpha test at 0xC0, all with z write.
DOA_TRANSPARENCY_ITEMS = (
    ('AUTO', "Auto", "Original materials stay as they are. New ones are blended when their texture's alpha is linked in the material, else opaque"),
    ('OPAQUE', "Opaque", "No transparency"),
    ('CUTOUT', "Cut-out", "A pixel is drawn or it is not, with no half see-through ones. For leaves, fences and grass"),
    ('BLEND', "Blended", "Really see-through, by the texture's alpha. For glass, water and soft hair"),
    ('ADDITIVE', "Additive", "Only makes what is behind it brighter. For glows and light beams"),
)
DOA_TRANSPARENCY_STATES = {
    'OPAQUE': (0, 6, 7, 0, 0, 1), 'CUTOUT': (1, 6, 7, 1, 0xC0, 1),
    'BLEND': (1, 6, 7, 0, 0, 1), 'ADDITIVE': (1, 6, 1, 0, 0, 1),
}


def _file_alpha_ref(mat):
    """The alpha test a game material came with, 0 without one."""
    if not mat.get("DOA_ALPHA_TEST"):
        return 0
    if "DOA_ALPHA_REF" in mat:
        return int(mat["DOA_ALPHA_REF"])
    # imported by an older version: its preview node has the number
    node = mat.node_tree.nodes.get("DoA alpha test") if mat.node_tree else None
    return round(node.inputs[1].default_value * 255) if node is not None else 0xC0


def _file_transparency(mat):
    if mat.get("DOA_ADDITIVE"):
        return 'ADDITIVE'
    if mat.get("DOA_ALPHA_TEST") and not (mat.get("DOA_BLEND") and _file_alpha_ref(mat) < SOFT_REF):
        return 'CUTOUT_FILE'
    if mat.get("DOA_ALPHA_TEST"):
        return 'BLEND'
    return 'BLEND_FILE' if mat.get("DOA_BLEND") else 'OPAQUE'


def _transparency_auto_label(mat):
    if "DOA_BLEND" in mat:
        return ("additive" if mat.get("DOA_ADDITIVE") else "cut-out" if _file_transparency(mat) == 'CUTOUT_FILE'
                else "blended" if mat.get("DOA_BLEND") else "opaque") + " (from the file)"
    images = _material_images(mat)
    img = images.get('diffuse')
    return "blended" if images.get('alpha_used') and img is not None and _image_has_alpha(img) else "opaque"


def _material_transparency(mat, new_block):
    """Render-state set for a material's block, or None to keep the block's
    own (imported materials on Auto)."""
    mode = getattr(mat, "doa_transparency", 'AUTO') if mat is not None else 'AUTO'
    if mode != 'AUTO':
        return mode
    if not new_block or mat is None:
        return None
    if mat.get("DOA2U_ADDITIVE"):
        return 'ADDITIVE'                  # DOA2U glows (stage colour op 3)
    if "DOA_BLEND" in mat:
        # a game material copied / reused: its own states
        return _file_transparency(mat)
    # As the scene draws it - the texture's alpha only when it is
    # wired into the BSDF's Alpha (kat: face / body alpha unused in the scene
    # were made cut-out)
    im_ = _material_images(mat)
    img = im_.get('diffuse')
    if not im_.get('alpha_used'):
        return 'OPAQUE'
    # Alpha wired in the scene = blended, as every shipped costume
    # block with alpha is (1218 blocks of aya00 / tin00 / hel05 / kas00 /
    # ryu01 / zac02: blend 6/7, alpha test OFF, z-write on - none cut out).
    # The old cut-out (alpha test, reference 192) erased soft alpha: hel00
    # DOA2's green skirt (alpha mostly 0.5) was gone in game.
    if img is None or not _image_has_alpha(img):
        return 'OPAQUE'
    # Stages too: bushes are often blended on purpose and break as a cut-out
    return 'BLEND'


def _image_alpha_binary(img):
    """95 % of the texture's alpha is under 0.1 or over 0.9."""
    px = np.empty(img.size[0] * img.size[1] * img.channels, dtype=np.float32)
    img.pixels.foreach_get(px)
    a = px[3::img.channels]
    return bool(np.mean((a < 0.1) | (a > 0.9)) >= 0.95)


def _apply_transparency(buf, at, mode):
    blend, src, dst, atest, aref, zw = DOA_TRANSPARENCY_STATES[mode.replace('_FILE', '')]
    if mode == 'CUTOUT' and not export_options.is_stage:
        aref = 0x80              # 0xC0 is for leaves and fences: it eats the ends of soft hair
    if mode.startswith('BLEND') and not export_options.is_stage:
        # The clear pixels of a card must not write depth, else the hair behind them is gone
        if mode == 'BLEND':
            atest, aref = 1, 16
    elif mode.startswith('BLEND'):
        # Stages draw objects in list order, not alpha last, so a
        # blended card that writes depth kept the empty (black) screen behind
        # its clear part (ZMB port: gate / pole cards = black boxes and black
        # triangles in the sky). NY's own cards are blend + alpha test; a
        # reference of 8 drops only the clear pixels, soft edges stay blended.
        atest, aref = 1, 8
    struct.pack_into('>3L', buf, at + 0x50, blend, src, dst)
    struct.pack_into('>3L', buf, at + 0x60, atest, aref, zw)


def _material_cull(mat, one_sided_value=2):
    """Game cull mode (material block +0x70, D3DRS_CULLMODE) for a Blender
    material: Backface Culling on -> one-sided (the file's own non-zero
    value, else 2), off -> 0, double-sided. v3.90.16: stage exports' Culling
    option overrides it for new meshes (no DOA_CULL): NONE double-sided,
    FLIP the other side (2 <-> 3)."""
    if export_options.is_stage and export_options.stage_cull != 'MATERIAL' and (mat is None or "DOA_CULL" not in mat):
        if export_options.stage_cull == 'NONE':
            return 0
        v = _material_cull_base(mat, one_sided_value)
        return {2: 3, 3: 2}.get(v, v)
    return _material_cull_base(mat, one_sided_value)


def _material_cull_base(mat, one_sided_value=2):
    if mat is not None and "DOA_CULL" not in mat:
        # not from the game: double-sided unless "One-sided in game" is on.
        # Blender's own Backface Culling is a viewport setting and was on in
        # aya00_modded's body: 522 of its faces point inwards, and one-sided
        # they were holes in game (BODY5-7 upper legs)
        # Blender's own Backface Culling counts too - the user set
        # it on hel00 DOA2's skirt (red outside, green inside: the same
        # faces turned opposite ways); only the green had "One-sided in
        # game", so the red drew from inside over the green
        one = mat.use_backface_culling          # The only setting (no separate one-sided box)
        return (one_sided_value or 2) if one else 0
    if mat is None or mat.use_backface_culling:
        imported = int(mat.get("DOA_CULL", 0)) if mat is not None else 0
        return imported or one_sided_value or 2
    return 0
