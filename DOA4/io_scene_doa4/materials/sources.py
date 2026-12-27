"""Finding a material's images, their roles and the UV map they use."""

import os
import struct

import bpy
import numpy as np

from ..exporting.textures import _upstream_image
from .nodes import _pixel_sum


def _alpha_drives_transparency(mat):
    """An image's alpha reaches a Mix Shader's factor beside a
    Transparent BSDF, or a BSDF's Alpha (Emi's materials from another game:
    image alpha -> math -> Mix Shader(Transparent, Emission), the Principled
    BSDF unused - Auto made them opaque)."""
    nt = mat.node_tree if mat is not None and mat.use_nodes else None
    if nt is None:
        return False

    def reaches(sock, depth):
        for l in sock.links:
            n, ts = l.to_node, l.to_socket
            if n.mute:
                continue
            if n.type == 'MIX_SHADER' and ts.identifier == n.inputs[0].identifier and any(
                    lk.from_node.type == 'BSDF_TRANSPARENT' for i in n.inputs[1:] for lk in i.links):
                return True
            if n.type == 'BSDF_PRINCIPLED' and ts.name == "Alpha":
                return True
            if depth < 8 and any(reaches(o, depth + 1) for o in n.outputs if o.type in ('VALUE', 'RGBA')):
                return True
        return False
    return any(reaches(n.outputs['Alpha'], 0) for n in nt.nodes
               if n.type == 'TEX_IMAGE' and n.image is not None and not n.mute and 'Alpha' in n.outputs)


def _material_texture_sources(mat):
    """{role: image or None} plus fallback constants for a new-model material.
    Roles match texture_material_nodes(): diffuse, specular, normal."""
    info = {'diffuse': None, 'specular': None, 'normal': None, 'env': None,
            'light': None, 'detail': None, 'color': (0.8, 0.8, 0.8, 1.0), 'spec': 0.5}
    if mat is None:
        return info
    info['color'] = tuple(mat.diffuse_color)
    if not mat.use_nodes or mat.node_tree is None:
        return info
    bsdf = next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf is None:
        info['diffuse'] = next((n.image for n in mat.node_tree.nodes
                                if n.type == 'TEX_IMAGE' and n.image is not None), None)
        return info
    base = bsdf.inputs.get("Base Color")
    if base is not None:
        info['color'] = tuple(base.default_value)
        info['diffuse'] = _upstream_image(base)
    spec = bsdf.inputs.get("Specular IOR Level") or bsdf.inputs.get("Specular")
    if spec is not None:
        info['spec'] = float(spec.default_value)
        info['specular'] = _upstream_image(spec)
    info['normal'] = _upstream_image(bsdf.inputs.get("Normal"))
    info['normal_socket'] = bsdf.inputs.get("Normal")
    # Is the colour texture's alpha used in the scene (wired into
    # the BSDF's Alpha)?
    a_ = bsdf.inputs.get("Alpha")
    info['alpha_used'] = bool(a_ is not None and a_.is_linked) or _alpha_drives_transparency(mat)
    # environment map: not wired into the BSDF; found by its role tag
    info['env'] = next((n.image for n in mat.node_tree.nodes
                        if n.type == 'TEX_IMAGE' and n.image is not None and n.get('DOA_ROLE') == 'env'), None)
    return info


def _material_images(mat):
    """{role: image} for a material, from the BSDF wiring, the DOA4 role tags
    and, for unwired image nodes, the image name (_n / normal, _s / spec)."""
    info = _material_texture_sources(mat)
    if mat is None or not mat.use_nodes or mat.node_tree is None:
        return info
    for n in mat.node_tree.nodes:
        if n.type != 'TEX_IMAGE' or n.image is None:
            continue
        role = n.get('DOA_ROLE')
        if role is None:
            low = n.image.name.lower().rsplit('.', 1)[0]
            role = ('normal' if low.endswith(('_n', '_nrm', '_normal', '_nm')) or 'normal' in low else
                    'specular' if low.endswith(('_s', '_spec', '_specular')) else 'diffuse')
        if info.get(role) is None:
            info[role] = n.image
    # A map the user switched off (its image node muted, or a node on its
    # way to the shader muted: Normal Map node, lightmap mix) is not used - it stays
    # off in the game too (the colour map is never dropped)
    off = _off_images(mat)
    for r in ('specular', 'normal', 'env', 'light', 'detail'):
        if info.get(r) is not None and info[r] in off:
            info[r] = None
    # A face expression card ("<face material> @ <image>") shows its
    # own image - Emi's eye material has two image nodes, only one was
    # switched, and the blink card was exported with the open eye
    fi = _face_card_image(mat)
    if fi is not None:
        info['diffuse'] = fi
    return info


def _face_card_image(mat):
    """The expression image of a Build Face Expressions card material."""
    if mat is None:
        return None
    nm = mat.get("DOA_FACE_IMAGE")
    if nm is None and " @ " in mat.name:
        nm = mat.name.rsplit(" @ ", 1)[1]
        if nm not in bpy.data.images:
            nm = nm.rsplit(".", 1)[0] if nm.rsplit(".", 1)[-1].isdigit() else nm
    return bpy.data.images.get(nm) if nm else None


def _off_images(mat):
    """Images all of whose image nodes are switched off (muted, or every path
    from them to the shader passes a muted node)."""
    nt = mat.node_tree if mat is not None and mat.use_nodes else None
    if nt is None:
        return set()
    memo = {}

    def live(n, depth=0):
        if n.mute:
            return False
        if n.type in ('BSDF_PRINCIPLED', 'OUTPUT_MATERIAL') or depth > 12:
            return True
        key = n.name
        if key in memo:
            return memo[key]
        memo[key] = True
        outs = [l.to_node for o in n.outputs for l in o.links]
        memo[key] = (not outs) or any(live(t, depth + 1) for t in outs)
        return memo[key]
    on, seen = set(), set()
    for n in nt.nodes:
        if n.type == 'TEX_IMAGE' and n.image is not None:
            seen.add(n.image)
            if live(n):
                on.add(n.image)
    return seen - on


_BLANK_LIGHT = {}


def _blank_lightmap(im):
    """A lightmap that is plain white (hel00_046, the 8x8 white
    costume lightmap the game's own materials carry) changes nothing - x1.
    hel00 DOA2 port: every hik00 material multiplied by it, so 1006 faces
    were moved into the normal-mapped pieces (Chest_01, arms_01, feet_01)
    and drawn with the 0x34 shader and a flat normal map instead of as the
    plain colour materials they are."""
    if im is None:
        return False
    key = (im.name, tuple(im.size))
    if key not in _BLANK_LIGHT:
        try:
            a = np.array(im.pixels[:], dtype=np.float32).reshape(-1, max(1, im.channels))[:, :3]
            _BLANK_LIGHT[key] = bool(a.size) and float(a.min()) >= 0.98
        except Exception:
            _BLANK_LIGHT[key] = False
    return _BLANK_LIGHT[key]


def _material_uv_layer(mat, me, poly_indices):
    """UV layer a material's textures use: a UV Map node in its tree, else
    the layer that actually holds UVs for its faces (joined meshes keep
    their UVs in their own layer), else the render layer."""
    if not me.uv_layers:
        return None

    def filled(layer):
        nz = 0
        for pi in poly_indices[:200]:
            for li in me.polygons[pi].loop_indices:
                u, v = layer.data[li].uv
                if abs(u) > 1e-7 or abs(v) > 1e-7:
                    nz += 1
        return nz

    # The node's layer only when it holds UVs for these faces - a
    # mesh joined into an imported piece keeps its UVs in its own layer
    # ("UV Maps 1" for a DOA5 import) and the piece's "UV0" is all zeros
    # there (helAA's ponytail: every vertex on texel 0,0 = alpha 0, invisible)
    if mat is not None and mat.use_nodes and mat.node_tree is not None:
        for n in mat.node_tree.nodes:
            if n.type == 'UVMAP' and n.uv_map and n.uv_map in me.uv_layers:
                if filled(me.uv_layers[n.uv_map]):
                    return me.uv_layers[n.uv_map]
    best, best_n = None, -1
    for layer in me.uv_layers:
        nz = filled(layer)
        if nz > best_n or (nz == best_n and layer.active_render):
            best, best_n = layer, nz
    return best


_TEX_FP_CACHE = {}


def _image_fp(img):
    """A cheap fingerprint of an image's pixels (size + a strided
    sample, rounded to 8 bits) - an image edited outside Blender and
    reloaded keeps its name and is not "dirty", but this changes."""
    import zlib
    key = (img.name, tuple(img.size), img.filepath_raw)
    if key in _TEX_FP_CACHE:
        return _TEX_FP_CACHE[key]
    try:
        w, h = img.size
        if w * h == 0:
            return None
        px = np.empty(w * h * img.channels, dtype=np.float32)
        img.pixels.foreach_get(px)
        step = max(1, px.size // 65536)
        if step % max(1, img.channels) == 0:
            step += 1             # every channel, not one of them
        q = np.clip(np.round(px[::step] * 255.0), 0, 255).astype(np.uint8)
        fp = "%dx%d:%08x" % (w, h, zlib.crc32(q.tobytes()) & 0xFFFFFFFF)
    except Exception:
        fp = None
    _TEX_FP_CACHE[key] = fp
    return fp


def _image_is_original(img, texid, expected_name):
    """True when an image node still shows the texture the importer loaded
    (so nothing needs writing)."""
    if img is None:
        return True
    if img.is_dirty:
        return False
    fp0 = img.get("DOA_TEX_FP")
    if fp0 is not None:
        fp1 = _image_fp(img)
        if fp1 is not None and fp1 != fp0:
            return False
    if "DOA_TEX_INDEX" in img:
        # And from this file - kasAA_022 (kasAA's texture 17) joined
        # into ayaAA was written as ayaAA's texture 17 (ayaAA_022)
        st_ = lambda n_: os.path.splitext(str(n_))[0].rsplit('_', 1)[0].lower()
        if expected_name and st_(img.name) != st_(expected_name):
            return False
        return int(img["DOA_TEX_INDEX"]) == texid
    base = img.name
    if len(base) > 4 and base[-4] == '.' and base[-3:].isdigit():
        base = base[:-4]
    if base != expected_name:
        return False
    # The name alone is no proof - the importer tags the images it
    # makes; with tagged images of this model in the scene (names alike up to
    # the number), an untagged one is the user's own file of that name
    stem = expected_name.rsplit('_', 1)[0] + '_'
    return not any("DOA_TEX_INDEX" in i and i.name.startswith(stem) for i in bpy.data.images)


def _texture_names(raw, xprbase, cleanname):
    """Texture names exactly as parsetextures() gives them."""
    count = struct.unpack_from('>L', raw, xprbase)[0]
    names = []
    for i in range(count):
        t, _o, _s, nm = struct.unpack_from('>4s3L', raw, xprbase + 4 + i * 16)
        if t not in (b'TX2D', b'TX3D', b'TXCM'):
            continue
        p = xprbase + nm
        e = raw.index(b'\0', p) if b'\0' in raw[p:p + 256] else p
        s = os.path.basename(raw[p:e].decode('latin-1', 'replace'))
        names.append(s or "%s_%03d.dds" % (cleanname, i + 1))
    return names


def _image_has_alpha(img):
    if img is None or img.channels < 4 or tuple(img.size) == (0, 0):
        return False
    px = np.empty(img.size[0] * img.size[1] * img.channels, dtype=np.float32)
    img.pixels.foreach_get(px)
    return bool((px[3::img.channels] < 0.99).any())


def _alpha_at_faces(img, meshes_polys):
    """Share of the given faces [(mesh, [polygon index])] whose
    texture alpha at the face's UV centre is over 0.5 (cut-out cards are
    clear at their corners) - None when there is nothing to sample."""
    if img is None or img.channels < 4 or tuple(img.size) == (0, 0):
        return None
    w, h = img.size
    px = np.empty(w * h * img.channels, dtype=np.float32)
    img.pixels.foreach_get(px)
    alpha = px[3::img.channels].reshape(h, w)
    vals = []
    for me, polys in meshes_polys:
        if not polys or not me.uv_layers:
            continue
        uv = np.empty(len(me.loops) * 2, dtype=np.float32)
        layer = _material_uv_layer(None, me, polys) or me.uv_layers[0]
        layer.data.foreach_get("uv", uv)
        uv = uv.reshape(-1, 2)
        cen = np.array([uv[list(me.polygons[pi].loop_indices)].mean(0) for pi in polys]) % 1.0
        # Blended faces show from a little alpha on (DOA2 sleeves: 0.498)
        vals.append(alpha[(cen[:, 1] * (h - 1)).astype(int), (cen[:, 0] * (w - 1)).astype(int)] > 0.1)
    return float(np.concatenate(vals).mean()) if vals else None


def _pow2_size(n, lo=16, hi=1024):
    p = lo
    while p < n and p < hi:
        p *= 2
    return p


def _texture_node_image(mat, texid, role):
    """The image a material shows for one of its block's textures: the node
    tagged with that game texture number, else the material's image for the
    role."""
    if mat is not None and mat.use_nodes and mat.node_tree is not None:
        for n in mat.node_tree.nodes:
            if n.type == 'TEX_IMAGE' and n.get('DOA_TEX_GLOBAL_INDEX') == texid and not n.get('DOA_NORMAL_ALPHA'):
                return n.image
    return _material_images(mat).get(role)


def _own_spec(imgs):
    """The material has a specular map of its own (not the importer's)."""
    sp = imgs.get('specular')
    return (sp is not None and tuple(sp.size) != (0, 0) and sp.get("DOA_SPEC_OF") is None
            and sp is not imgs.get('normal'))


def _spec_changed(imgs):
    """The material's specular map is not the normal map's own
    alpha (another image was put in it) - the normal map must be rewritten
    to carry it."""
    sp, nm = imgs.get('specular'), imgs.get('normal')
    if sp is None or tuple(sp.size) == (0, 0) or sp is nm:
        return False
    if sp.get("DOA_SPEC_OF") is not None and nm is not None:
        # the import's mask image: changed only when its pixels were edited
        # or it belongs to another normal map
        same = nm.get("DOA_TEX_INDEX") is None or int(nm["DOA_TEX_INDEX"]) == int(sp["DOA_SPEC_OF"])
        return not same or _pixel_sum(sp) != sp.get("DOA_SPEC_SUM")
    return True


def _doa_role_node(mat, role):
    if mat is None or not mat.use_nodes or mat.node_tree is None:
        return None
    nodes = [n for n in mat.node_tree.nodes if n.type == "TEX_IMAGE"]
    tagged = next((n for n in nodes if n.get("DOA_ROLE") == role), None)
    if tagged is not None or role in ("env", "light", "detail"):
        return tagged
    # materials not made by the importer: find the node by what it feeds
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return None
    sock = {"diffuse": "Base Color", "specular": ("Specular IOR Level", "Specular"), "normal": "Normal"}[role]
    names = sock if isinstance(sock, tuple) else (sock,)
    inp = next((bsdf.inputs.get(s) for s in names if bsdf.inputs.get(s) is not None), None)
    stack = [inp] if inp is not None else []
    while stack:
        s = stack.pop()
        for link in s.links:
            n = link.from_node
            if n.type == "TEX_IMAGE" and n.get("DOA_ROLE") not in ("light", "detail"):
                return n
            stack.extend(n.inputs)
    return None


def _doa_light_nodes(mat):
    """Light / shadow map image nodes of a material, by UV slot."""
    if mat is None or not mat.use_nodes or mat.node_tree is None:
        return []
    return sorted((n for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.get("DOA_ROLE") in ("light", "detail")),
                  key=lambda n: n.get("DOA_TEX_SLOT", 0))


def _doa_light_mix_of(nt, tex):
    """The node applying a detail / light map: its Mix, or the lightmap's x2 scale."""
    return next((l.to_node for l in tex.outputs["Color"].links if l.to_node.type in ("MIX", "VECT_MATH")), None)
