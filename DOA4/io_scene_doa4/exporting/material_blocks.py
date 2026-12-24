"""Writing material blocks and their texture layers."""

import struct

from .buffers import _decl_material_blocks
from .material_match import _block_texture_list
from ..formats.resources import _align, _find_model_bases, _header_insert, _mdl_resource_index
from ..materials.nodes import doa_layer_roles
from ..materials.sources import _blank_lightmap, _material_images


def _block_texture_roles(raw, mb):
    """{role: texglobidx} for one material block, with the importer's role
    rules (texture_material_nodes())."""
    roles = {}
    for slot, maptype, texid, role in _block_texture_list(raw, mb):
        if texid == 0xFFFFFFFF:
            continue
        if role != "other":
            roles.setdefault(role, texid)
    return roles


def _add_material_blocks(raw, xprbase, object_index, blocks):
    """Append material blocks to an object (inside its ObjGeo chunk) and
    give it a new, longer material table. Returns the new block indices
    (positions in the object's material table)."""
    mdlbase = _find_model_bases(raw, xprbase)[0]
    num = struct.unpack_from('>L', raw, mdlbase + 0x14)[0]
    tab = struct.unpack_from('>L', raw, mdlbase + 0x20)[0]
    objoffs = list(struct.unpack_from('>%dL' % num, raw, mdlbase + tab))
    objbase = mdlbase + objoffs[object_index]
    objsize, mc = struct.unpack_from('>2L', raw, objbase + 0x10)
    mat_tab = struct.unpack_from('>L', raw, objbase + 0x20)[0]
    old = list(struct.unpack_from('>%dL' % mc, raw, objbase + mat_tab))
    blob = bytearray()
    new_offs = []
    for b in blocks:
        new_offs.append(objsize + len(blob))
        blob += b + b'\0' * (_align(len(b), 16) - len(b))
    table_off = objsize + len(blob)
    table = struct.pack('>%dL' % (mc + len(blocks)), *(old + new_offs))
    blob += table + b'\0' * (_align(len(table), 16) - len(table))
    _header_insert(raw, xprbase, objbase + objsize, bytes(blob),
                   grow_entry=_mdl_resource_index(raw, xprbase))
    n = len(blob)
    struct.pack_into('>3L', raw, objbase + 0x10, objsize + n, mc + len(blocks), mc + len(blocks))
    struct.pack_into('>L', raw, objbase + 0x20, table_off)
    struct.pack_into('>L', raw, mdlbase + 0x10, struct.unpack_from('>L', raw, mdlbase + 0x10)[0] + n)
    # Every object stored after this one moves (by position: a
    # rebuilt object sits at the chunk's end, out of index order)
    for k in range(num):
        if objoffs[k] > objoffs[object_index]:
            struct.pack_into('>L', raw, mdlbase + tab + 4 * k, objoffs[k] + n)
    return list(range(mc, mc + len(blocks)))


# Texture layer combinations by the game's own shader types (default.xex
# model shader table, 65 types; DOA4 Decomp xenos_shaders.h): layer n is sampler n.
#   0x0C colour + environment (TextureSampler2 = reflection, RefProj; UV0 + normals) - aya05 gold
#   0x34 colour + modulate (lightmap) + normal map (BumpFactor)       UV0-2 + tangents - shipped
#   0x38 colour + environment + normal map (BumpFactor, RefProj)     UV0-1 + tangents
#   0x3C colour + modulate + normal map + specular mask (MaskSampler) UV0-2 + tangents
#   0x40 colour + environment + normal map + specular mask           UV0-1 + tangents
# (the even types are the specular ones, SpeqObjCol, as 0x34 / 0x0C / 0x20 / 0x28).
# Normal-mapped pieces have UV0-2 + tangents, so 0x38 / 0x3C / 0x40 read their vertices as
# they are. A material gets one of these when its maps need it (an Environment map, or
# normal + specular map on a normal-mapped piece); otherwise its block is left as it is.
def _lightmap_off(mat):
    """The material has a lightmap node the user switched off (the node,
    or its 'Apply Lightmap' mix, muted) - the game's lightmap layer is then
    written switched off (layer mode 3, colour off) instead of modulating."""
    if mat is None or not mat.use_nodes or mat.node_tree is None:
        return False
    for n in mat.node_tree.nodes:
        if n.type == 'TEX_IMAGE' and (n.get('DOA_ROLE') == 'light' or 'lightmap' in (n.label or n.name).lower()):
            if n.mute:
                return True
            mix = next((l.to_node for l in n.outputs["Color"].links if l.to_node.type in ("MIX", "MIX_RGB", "VECT_MATH")), None)
            if mix is not None and mix.mute:
                return True
    return False


_PLANNED_SHADERS = (0x01, 0x02, 0x04, 0x0C, 0x14, 0x20, 0x22, 0x28, 0x34, 0x38, 0x3C, 0x40)


def _material_layer_plan(mat, base_shader, tangents, uv_sets=3, report=None):
    """None (the block's own layers) or (shader, [(kind, role, address mode)])."""
    if mat is None:
        return None
    if base_shader not in _PLANNED_SHADERS:
        # A game material on a shader this plan cannot write (KYO's river bed 0x2A
        # with 4 UV sets, 0x1F, 0x29, effect shaders) keeps its own block - its layers
        # were read as a specular map and the water became shader 0x28
        return None
    imgs = _material_images(mat)

    def has(r):
        im = imgs.get(r)
        return im is not None and hasattr(im, "size") and tuple(im.size) != (0, 0)
    env = has('env')
    nrm = tangents and has('normal')
    msk = has('specular') and imgs['specular'].get("DOA_SPEC_OF") is None
    loff = _lightmap_off(mat) or not has('light')
    real_light = has('light') and not _blank_lightmap(imgs['light'])

    def note(t):
        if report is not None and t not in report['warnings']:
            report['warnings'].append(t)
    if env and has('normal'):
        # Every shipped reflection is 0x0C, none has a normal map
        note("%s: reflection + normal map - written as the game's own reflections (colour + reflection, 0x0C), "
             "the normal map is not used" % mat.name)
        nrm = False
    if not nrm:
        # No normal map (none, or switched off): never a made-up one
        if env:
            if msk:
                note("%s: colour + environment map + specular map without a normal map - the game has no shader "
                     "for that; written as colour + environment map (0x0C), the specular map is not used" % mat.name)
            return (0x0C, [(1, 'diffuse', 0), (5, 'env', 0)])
        if msk:
            if uv_sets < 2:
                note("%s: its specular map needs a piece with 2 UV sets; this piece has 1 - written without it"
                     % mat.name)
                return None
            if real_light:
                note("%s: colour + lightmap + specular map without a normal map - the game has no shader for "
                     "that; written as colour + specular map (0x28), the lightmap is not used" % mat.name)
            return (0x28, [(0, 'diffuse', 0), (1, 'specular', 0)])
        if base_shader in (0x34, 0x3C, 0x38, 0x40) and loff:
            return None
        return None
    if not env and not msk:
        if loff and base_shader == 0x34:
            return (0x34, [(1, 'diffuse', 0), (1, 'light', 3), (6, 'normal', 0)])
        return None
    if nrm and env and msk:
        plan = (0x40, [(1, 'diffuse', 0), (5, 'env', 0), (6, 'normal', 0), (1, 'specular', 0)])
    elif nrm and env:
        plan = (0x38, [(1, 'diffuse', 0), (5, 'env', 0), (6, 'normal', 0)])
    elif nrm and msk:
        # (no normal map of its own: a flat one - the specular mask needs the normal-mapped shader)
        plan = (0x3C, [(1, 'diffuse', 0), (1, 'light', 3 if loff else 6), (6, 'normal', 0), (1, 'specular', 0)])
    elif env:
        plan = (0x0C, [(1, 'diffuse', 0), (5, 'env', 0)])
    else:
        return None
    return plan


def _block_roles_bytes(b):
    tex_count, tex_offs = struct.unpack_from('>2L', b, 0x18)
    kinds = [struct.unpack_from('>L', b, tex_offs + t * 0x40 + 4)[0] for t in range(tex_count)]
    addr = [struct.unpack_from('>L', b, tex_offs + t * 0x40 + 0x10)[0] for t in range(tex_count)]
    return doa_layer_roles(kinds, addr, struct.unpack_from('>L', b, 0x30)[0])


def _rebuild_block_layers(b, plan):
    """The block with the plan's shader and layers: each layer copied from the
    block's layer of the same role when it has one (its texture and settings),
    else from its first layer with the new kind, no texture yet and wrap.
    Returns (bytes, [(slot, kind, texid, role)]) or (None, reason)."""
    shader, layers = plan
    b = bytearray(b)
    tex_count, tex_offs = struct.unpack_from('>2L', b, 0x18)
    if shader in (0x38, 0x3C, 0x40) and struct.unpack_from('>L', b, 0x24)[0] == 0:
        return None, "its block has no normal-map parameters (not a normal-mapped piece)"
    old = [bytes(b[tex_offs + t * 0x40:tex_offs + (t + 1) * 0x40]) for t in range(tex_count)]
    roles = _block_roles_bytes(b)
    out, tl = [], []
    for i, (kind, role, mode) in enumerate(layers):
        src = next((old[k] for k, r in enumerate(roles) if r == role), None)
        rec = bytearray(src if src is not None else (old[0] if old else bytes(0x40)))
        struct.pack_into('>3L', rec, 0, i, kind, struct.unpack_from('>L', rec, 8)[0] if src is not None else 0xFFFFFFFF)
        if src is None:
            struct.pack_into('>L', rec, 0x10, mode)
            struct.pack_into('>f', rec, 0x24, -1.0)
        elif role == 'light' and mode == 3:
            struct.pack_into('>L', rec, 0x10, 3)              # lightmap switched off in the material
        out.append(bytes(rec))
        tl.append((i, kind, struct.unpack_from('>L', rec, 8)[0], role))
    nb = bytearray(b[:tex_offs]) + b''.join(out)
    struct.pack_into('>L', nb, 0x18, len(out))
    struct.pack_into('>L', nb, 0x30, shader)
    if any(r == 'env' for _k, r, _m in layers):
        struct.pack_into('>L', nb, 0x3C, 1)          # as aya05's gold + reflection blocks
    return bytes(nb), tl


def _src_block_addr(raw, xprbase, mat):
    """Absolute offset of the block a game material was imported from (DOA_SRC_BLOCK), or None."""
    src = mat.get("DOA_SRC_BLOCK") if mat is not None else None
    if src is None or len(src) != 3:
        return None
    try:
        mdlbase = _find_model_bases(raw, xprbase)[0]
        num = struct.unpack_from('>L', raw, mdlbase + 0x14)[0]
        if not 0 <= int(src[0]) < num:
            return None
        tab = struct.unpack_from('>L', raw, mdlbase + 0x20)[0]
        ob = mdlbase + struct.unpack_from('>L', raw, mdlbase + tab + 4 * int(src[0]))[0]
        for mb in _decl_material_blocks(raw, ob, int(src[1])):
            if struct.unpack_from('>L', raw, mb)[0] == int(src[2]):
                return mb
    except Exception:
        return None
    return None


def _plain_template(raw, mbs):
    """The block a new material block of the user's is copied from:
    the decl's plain family block - shader 0x20 / 0x28 / 0x34, colour as
    the first layer (kind 0), no reflection / unknown layer. Before, the
    first textured block was taken: a gold or metal block (kind 1 + a
    reflection map, own shine) gave the user's plain material a reflection
    texture and specular it never had."""
    best = None
    for i, mb in enumerate(mbs):
        tl = _block_texture_list(raw, mb)
        if not tl:
            continue
        shader = struct.unpack_from('>L', raw, mb + 0x30)[0]
        roles = [t[3] for t in tl]
        rank = (0 if shader in (0x20, 0x28, 0x34) else 1,
                1 if any(r not in ('diffuse', 'specular', 'normal', 'light') for r in roles) else 0,
                0 if tl[0][1] == 0 else 1,
                i)
        if best is None or rank < best[0]:
            best = (rank, mb)
    return best[1] if best else (mbs[0] if mbs else None)
