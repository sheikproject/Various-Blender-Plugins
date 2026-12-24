"""Which vertex layout each of the game's shaders needs."""

import struct

from .buffers import _decl_material_blocks
from ..formats.resources import _decl_info, _find_model_bases
from ..materials.sources import _blank_lightmap, _material_images


# The vertex layout each shader reads - every shipped character tpr
# (all blocks of all declarations) uses exactly one layout per shader, blend
# weights optionally after it. The vertex shaders fetch at fixed offsets with
# a fixed stride: a block in a declaration of another layout draws exploded.
#   'uv1': position, normal, UV0 (32 bytes)
#   'uv2': position, normal, UV0, UV1 (40)
#   'tan': position, normal, UV0-2, tangent (60)
SHADER_LAYOUT = {0x01: 'uv1', 0x02: 'uv1', 0x20: 'uv1',
                 0x0C: 'uv2', 0x17: 'uv2', 0x22: 'uv2', 0x28: 'uv2',
                 0x34: 'tan', 0x38: 'tan', 0x3C: 'tan', 0x40: 'tan'}


def _decl_layout(di):
    """'uv1' / 'uv2' / 'tan' (see SHADER_LAYOUT) of a declaration, or None (other layouts)."""
    us = [(u, i) for _o, _d, u, i, _p in di['layers']]
    if (0, 0) not in us or (3, 0) not in us:
        return None
    nuv = sum(1 for u, _i in us if u == 5)
    if (6, 0) in us:
        return 'tan' if nuv == 3 else None
    return {1: 'uv1', 2: 'uv2'}.get(nuv)


def _material_layout_need(mat):
    """The layout the material's shader reads (_material_layer_plan):
    'tan' with a normal map, 'uv2' with a specular map of its own or an
    environment map and no normal map (0x28 / 0x0C), else None (the
    block's own shader). Switched-off maps do not count."""
    if mat is None:
        return None
    imgs = _material_images(mat)

    def has(r):
        im = imgs.get(r)
        return im is not None and hasattr(im, "size") and tuple(im.size) != (0, 0)
    if has('env'):
        return 'uv2'             # 0x0C, with or without a normal map (as shipped)
    if has('normal'):
        return 'tan'
    if has('env') or (has('specular') and imgs['specular'].get("DOA_SPEC_OF") is None):
        return 'uv2'
    return None


def _layout_mismatches(raw, xprbase):
    """v3.80.0: [(object, decl, shader, decl layout)] of blocks whose shader reads another layout."""
    out = []
    mdl = _find_model_bases(raw, xprbase)[0]
    num = struct.unpack_from('>L', raw, mdl + 0x14)[0]
    for k in range(num):
        for d in range(16):
            try:
                di = _decl_info(raw, xprbase, mdl, k, d)
            except Exception:
                break
            lay = _decl_layout(di)
            if lay is None:
                continue
            for mb in _decl_material_blocks(raw, di['objbase'], d):
                sh = struct.unpack_from('>L', raw, mb + 0x30)[0]
                if SHADER_LAYOUT.get(sh, lay) != lay:
                    out.append((k, d, sh, lay))
    return out


def _material_wants_tangents(mat):
    """A material the game can only draw with the normal-mapped
    shader (0x34: colour + lightmap + normal map, specular in the normal's
    alpha) - one with a normal map, a lightmap or a specular map of its own.
    AYA02_DOAD's cloth landed in Chest / Hips' plain decl (0x20: colour only)
    while its arms got all layers."""
    if mat is None:
        return False
    imgs = _material_images(mat)
    # By the shader the material gets (_material_layer_plan). A
    # specular map or an environment map without a normal map is drawn with
    # 0x28 / 0x0C, which read the 2-UV layout (40 bytes) - never a declaration
    # with tangents (AODLARA's skin, 0x28 in the 60-byte head / hips /
    # chest declarations - its vertices exploded in game)
    need = _material_layout_need(mat)
    if need is not None:
        return need == 'tan'
    for role in ('normal', 'light'):
        im = imgs.get(role)
        if im is not None and tuple(im.size) != (0, 0) and not (role == 'light' and _blank_lightmap(im)):
            return True
    if mat.use_nodes and mat.node_tree is not None:
        for n in mat.node_tree.nodes:
            if (n.type == 'TEX_IMAGE' and n.image is not None and tuple(n.image.size) != (0, 0)
                    and (n.get('DOA_ROLE') == 'light' or 'lightmap' in (n.label or n.name).lower())
                    and not _blank_lightmap(n.image)):
                return True
    return False
