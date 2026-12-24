"""Finding the original material block a Blender material came from."""

import struct

from ..materials.nodes import doa_layer_roles


# --- material / image helpers ---------------------------------------------------

_ROLE_MAPTYPE = {'diffuse': (0, 0), 'specular': (1, 1), 'normal': (2, 6), 'env': (3, 5)}


def _block_texture_list(raw, mb):
    tex_count, tex_offs = struct.unpack_from('>2L', raw, mb + 0x18)
    layers = [struct.unpack_from('>3L', raw, mb + tex_offs + t * 0x40) for t in range(tex_count)]
    addresses = [struct.unpack_from('>L', raw, mb + tex_offs + t * 0x40 + 0x10)[0] for t in range(tex_count)]
    roles = doa_layer_roles([mt for _s, mt, _t in layers], addresses,
                            struct.unpack_from('>L', raw, mb + 0x30)[0])   # The game's rule
    return [(slot, maptype, texid, roles[k]) for k, (slot, maptype, texid) in enumerate(layers)]


def _block_bytes(raw, mb):
    tex_count, tex_offs = struct.unpack_from('>2L', raw, mb + 0x18)
    return bytes(raw[mb:mb + tex_offs + tex_count * 0x40])


def _material_tex_ids(mat):
    if mat is None or not mat.use_nodes or mat.node_tree is None:
        return set()
    return {int(n['DOA_TEX_GLOBAL_INDEX']) for n in mat.node_tree.nodes
            if n.type == 'TEX_IMAGE' and 'DOA_TEX_GLOBAL_INDEX' in n}


def _match_original_block(mat, blocks_info, piece_name=None, src_key=None):
    """Index of the source declaration block a material came from, or None.
    blocks_info: [(matindex, {texids})]. By the game texture numbers on the
    material's image nodes first, then by the importer's name
    '<object>_<matindex>'."""
    ids = _material_tex_ids(mat)
    # The importer's record of the block itself
    src = mat.get("DOA_SRC_BLOCK") if mat is not None else None
    if src is not None and src_key is not None and len(src) == 3 and (int(src[0]), int(src[1])) == tuple(src_key):
        hits = [bi for bi, (mi, _t) in enumerate(blocks_info) if mi == int(src[2])]
        if len(hits) == 1:
            return hits[0]
    # the material name '<piece>_<material index>' (the importer's): also for
    # pieces named without a '-' (kas00's OBJ30 bracelets: 'OBJ30_0' / 'OBJ30_3')
    _tail_idx = None
    if mat is not None and any(k.startswith("DOA_") for k in mat.keys()):
        _base = mat.name.rsplit('.', 1)[0] if mat.name[-4:-3] == '.' and mat.name[-3:].isdigit() else mat.name
        _h, _s, _t = _base.rpartition('_')
        if _t.isdigit() and piece_name is not None and _h.split('-', 1)[-1] == piece_name.split('-', 1)[-1]:
            _tail_idx = int(_t)
    if ids:
        hits = [bi for bi, (_mi, tids) in enumerate(blocks_info) if ids <= tids]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1 and _tail_idx is not None:
            # two blocks with the same textures: the one the name says
            named = [bi for bi in hits if blocks_info[bi][0] == _tail_idx]
            if len(named) == 1:
                return named[0]
    if _tail_idx is not None:
        hits = [bi for bi, (mi, _t) in enumerate(blocks_info) if mi == _tail_idx]
        if len(hits) == 1 and (not ids or ids <= blocks_info[hits[0]][1]):
            return hits[0]
    # Never a material of the user's own (kat_meshes_separated:
    # 'kit01_base_mat_00 / _01 / _03' were taken for tin00's blocks 0 / 1 / 3
    # and their images written into tin00's textures at tin00's sizes)
    if mat is not None and any(k.startswith("DOA_") for k in mat.keys()):
        base = mat.name.rsplit('.', 1)[0] if mat.name[-4:-3] == '.' and mat.name[-3:].isdigit() else mat.name
        head, _sep, tail = base.rpartition('_')
        if '-' not in head:
            return None
        # '<model>-<piece>_<n>'; the model prefix follows the file name, so
        # only the piece part has to agree
        if tail.isdigit() and (piece_name is None
                               or head.split('-', 1)[-1] == piece_name.split('-', 1)[-1]):
            hits = [bi for bi, (mi, _t) in enumerate(blocks_info) if mi == int(tail)]
            if len(hits) == 1 and (not ids or ids <= blocks_info[hits[0]][1]):
                return hits[0]
    return None
