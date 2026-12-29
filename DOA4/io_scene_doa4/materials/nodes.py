"""Texture roles, texture formats and the Blender nodes of an imported material."""

import zlib

import bpy
import numpy as np


FORMAT_INFO = {
    2: ("L8", 1),
    0x86: ("A8R8G8B8", 4),
    0x4A: ("G8R8", 2),
    0x52: ("DXT1", 8),
    0x53: ("DXT3", 16),
    0x54: ("DXT5", 16),
    0x71: ("DXN", 16),
}


# Texture roles by DOA4 map type (measured on aya00/aya05/stage_AQU):
#   0 = diffuse; 1 on UV slot 0 = diffuse, on other slots = specular mask;
#   6 = normal (plain RGB tangent-space); 5 = environment/reflection map
#   (aya05_040: a blurred surroundings image); 2, 3 = not identified.
# Type 2 = the stages' main colour type (sBAB statue, sky,
#   glow / shadow decals with alpha); on UV slot 0 it is the colour map, on a
#   higher slot an overlay blended by its alpha (sBAB OBJ53 city lights).
#   Type 0 on a higher slot = a light / shadow map multiplied over the colour
#   (sAQU tatami: slot 1 baked shading atlas on UV1, slot 2 cloud shadows on UV2).
# Layer roles as the game's renderer assigns them (DOA4 Decomp
# docs/models.md, gl_stage.c assign_layers): the first layer's kind is the
# mesh's family (0 lit, 1 lit + specular, 2 pre-lit); of the layers of that
# kind the first is the colour map, the last of two or more a lightmap
# (drawn 2x: their median is ~118/255) and any between multiply the colour
# - or, when its texture has alpha (DXT2-5, 8888), are a decal laid over it.
# A kind-1 layer in another family is a specular mask, 5 a reflection map
# (white, intensity in alpha), 6 a tangent-space normal map. Layer i reads
# texcoord set i (the last set when the decl has fewer). Address mode
# (layer +0x10): 0 wrap, 1 mirror, 4 / 6 clamp (lightmaps, effects).
# Characters' (1, 1, 6) layers are colour, lightmap, normal map: their
# "lightmap" is one flat white texture per costume, left unapplied.
DOA_ROLE_LABELS = {"diffuse": "Diffuse map", "specular": "Specular map",
                   "normal": "Normal map", "env": "Environment map",
                   "light": "Lightmap", "detail": "Detail/decal map"}
DOA_PANEL_ROLES = ("diffuse", "light", "specular", "normal", "env")
DOA_LIGHTMAP_SCALE = 2.0 ** 2.2   # the game's 2x in gamma space, in Blender's linear space


# Layer roles of the shader types whose samplers are fixed (xenos_shaders.h:
# layer n = sampler n) - by kinds alone 0x3C's specular mask read as a second lightmap
SHADER_LAYER_ROLES = {
    0x0B: ('diffuse', 'env'), 0x0C: ('diffuse', 'env'), 0x0D: ('diffuse', 'env'),
    0x37: ('diffuse', 'env', 'normal'), 0x38: ('diffuse', 'env', 'normal'),
    0x3B: ('diffuse', 'light', 'normal', 'specular'), 0x3C: ('diffuse', 'light', 'normal', 'specular'),
    0x3F: ('diffuse', 'env', 'normal', 'specular'), 0x40: ('diffuse', 'env', 'normal', 'specular'),
}


def doa_layer_roles(kinds, addresses=None, shader=None):
    if shader is not None and int(shader) in SHADER_LAYER_ROLES and len(kinds) == len(SHADER_LAYER_ROLES[int(shader)]):
        return list(SHADER_LAYER_ROLES[int(shader)])
    """Role per layer for a mesh's layer kinds, in layer order. With the
    layers' address modes, a last colour layer that wraps or mirrors (0, 1)
    is a tiling detail map, not a lightmap: lightmaps are clamped (4620 of
    the 4861 last layers in the 24 stages; KYO's ground overlay repeats its
    'last' texture and came out twice as bright as a lightmap)."""
    kinds = [int(k) for k in kinds]
    family = kinds[0] if kinds else 0
    own = [i for i, k in enumerate(kinds) if k == family]
    roles = []
    for i, k in enumerate(kinds):
        if k == family and family not in (5, 6):
            lightmap = len(own) >= 2 and i == own[-1] and (
                addresses is None or i >= len(addresses) or int(addresses[i]) not in (0, 1))
            roles.append("diffuse" if i == own[0] else "light" if lightmap else "detail")
        elif k == 1:
            roles.append("specular")
        elif k == 5:
            roles.append("env")
        elif k == 6:
            roles.append("normal")
        else:
            roles.append("other")
    return roles


def doa_texture_role(texslot, texmaptype, kinds=None):
    """Role of one layer. With the mesh's full kind list (kinds) this is the
    game's rule (doa_layer_roles); without it, the single-layer guess."""
    if kinds is not None and 0 <= texslot < len(kinds):
        return doa_layer_roles(kinds)[texslot]
    if texmaptype in (0, 2, 3) or (texmaptype == 1 and texslot == 0):
        return "diffuse" if texslot == 0 else "light"
    return {1: "specular", 5: "env", 6: "normal"}.get(texmaptype, "other")


DOA_ADDRESS_EXTENSION = {0: "REPEAT", 1: "MIRROR", 2: "EXTEND", 3: "EXTEND", 4: "EXTEND", 6: "EXTEND"}


def _image_is_flat(image):
    """A single-colour texture (the costumes' white placeholder lightmap)."""
    try:
        w, h = image.size
        if w * h == 0 or w * h > 256 * 256:
            return False
        px = np.empty(w * h * 4, dtype=np.float32)
        image.pixels.foreach_get(px)
        px = px.reshape(-1, 4)[:, :3]
        return float(np.ptp(px, axis=0).max()) < 1.0 / 255
    except Exception:
        return False


def _pixel_sum(img):
    """Checksum of an image's pixels (8-bit), to tell an edited image."""
    w, h = img.size
    if not w or not h:
        return 0
    px = np.empty(w * h * img.channels, dtype=np.float32)
    img.pixels.foreach_get(px)
    return zlib.crc32(np.round(px * 255.0).astype(np.uint8).tobytes()) & 0x7FFFFFFF   # fits an ID property


def _normal_alpha_image(nimg, texid):
    """The shine mask of a normal-mapped block (the normal map's
    alpha) as an image of its own, grey, sRGB - so it can be edited, given
    another colour space or replaced without touching the normal map. The
    export writes it back into the normal map's alpha; unchanged (same
    pixels), the normal map is left as it is."""
    name = (nimg.name.rsplit('.', 1)[0] if nimg.name.lower().endswith('.dds') else nimg.name) + "_spec"
    old = bpy.data.images.get(name)
    if old is not None and old.get("DOA_SPEC_OF") == int(texid):
        return old
    w, h = nimg.size
    img = bpy.data.images.new(name, max(1, w), max(1, h), alpha=False)
    if w and h:
        px = np.empty(w * h * 4, dtype=np.float32)
        nimg.pixels.foreach_get(px)
        px = px.reshape(-1, 4)
        g = px[:, 3:4]
        img.pixels.foreach_set(np.concatenate([g, g, g, np.ones_like(g)], axis=1).ravel())
        img.pack()
    img["DOA_SPEC_OF"] = int(texid)
    img["DOA_SPEC_SUM"] = _pixel_sum(img)
    return img


def texture_material_nodes(mat, image_records, info=None):
    """Build a DOA4 material (the game's layer model).

    image_records: (layer, kind, texid, image[, address]) in layer order.
    info: {"kinds": all layer kinds of the mesh, "uv_sets": decl texcoord
    sets, "prelit": colours and no normals (vertex colours light it),
    "vcol": the mesh has a "Col" attribute, "blend", "src", "dst",
    "atest", "aref"}: the mesh record's render states (+0x50 - +0x64).
    """
    info = info or {}
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (420, 0)
    out.location = (1250, 0)

    base_color = bsdf.inputs.get("Base Color")
    specular = bsdf.inputs.get("Specular IOR Level") or bsdf.inputs.get("Specular")
    kinds = info.get("kinds") or [r[1] for r in image_records]
    roles = doa_layer_roles(kinds, info.get("addresses"), info.get("shader"))
    uv_sets = int(info.get("uv_sets") or 0)

    y = 350
    color_src = alpha_src = None
    details, lights = [], []
    for rec in image_records:
        texslot, texmaptype, texid, image = rec[:4]
        address = rec[4] if len(rec) > 4 else 0
        role = roles[texslot] if 0 <= texslot < len(roles) else doa_texture_role(texslot, texmaptype)

        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = image
        tex.location = (-650, y)
        tex.name = tex.label = DOA_ROLE_LABELS.get(role, "Map type %d" % texmaptype)
        tex['DOA_MAP_TYPE'] = int(texmaptype)
        tex['DOA_TEX_SLOT'] = int(texslot)
        tex['DOA_ROLE'] = role
        tex['DOA_TEX_GLOBAL_INDEX'] = int(texid)
        tex['DOA_ADDRESS'] = int(address)
        try:
            tex.extension = DOA_ADDRESS_EXTENSION.get(int(address), "REPEAT")
        except TypeError:
            tex.extension = "EXTEND" if int(address) not in (0,) else "REPEAT"

        # colour data in gamma space (diffuse, detail, lightmap, env);
        # normal and specular masks are data
        if role in ("normal", "specular"):
            image.colorspace_settings.name = "Non-Color"
        else:
            try:
                image.colorspace_settings.name = "sRGB"
            except Exception:
                pass

        uv = nt.nodes.new("ShaderNodeUVMap")
        uvset = texslot if uv_sets <= 0 else min(texslot, uv_sets - 1)
        uv.uv_map = "UV%d" % uvset
        uv.location = (-900, y)
        nt.links.new(uv.outputs["UV"], tex.inputs["Vector"])

        if role == "diffuse" and color_src is None:
            color_src = tex.outputs["Color"]
            alpha_src = tex.outputs["Alpha"]
        elif role == "detail":
            details.append(tex)
        elif role == "light":
            if int(address) == 3:
                tex.mute = True        # Written switched off (layer mode 3) - comes back off
            lights.append(tex)
        elif role == "specular" and specular is not None:
            nt.links.new(tex.outputs["Color"], specular)
        elif role == "normal":
            nm = nt.nodes.new("ShaderNodeNormalMap")
            nm.location = (80, -230)
            nm.inputs["Strength"].default_value = 0.04
            nt.links.new(tex.outputs["Color"], nm.inputs["Color"])
            nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
            if False:     # off: the game draws no specular on normal-mapped blocks
                # Blocks with a normal map have no specular layer -
                # the game reads the shine mask from the normal map's alpha.
                # Shown as its own Specular map node (same image, alpha);
                # put another image in it and the export writes that image
                # into the normal map's alpha.
                sp = nt.nodes.new("ShaderNodeTexImage")
                sp.image = _normal_alpha_image(image, texid)
                sp.location = (-650, y - 130)
                sp.name = sp.label = "Specular map"
                sp['DOA_ROLE'] = "specular"
                sp['DOA_NORMAL_ALPHA'] = True
                nt.links.new(uv.outputs["UV"], sp.inputs["Vector"])
                nt.links.new(sp.outputs["Color"], specular)
        y -= 260

    # colour: detail layers multiply it, or lie over it by their alpha
    for k, tex in enumerate(details):
        decal = bool(tex.image.get("DOA_TEX_ALPHA", False)) if tex.image else False
        mix = _doa_light_mix(nt, color_src, tex, 2 if decal else 0)
        mix.location = (-250 + 120 * k, 350 - 160 * k)
        color_src = mix.outputs[2]
        if not decal and alpha_src is not None:
            am = nt.nodes.new("ShaderNodeMath")
            am.operation = "MULTIPLY"
            am.location = (-250 + 120 * k, 520)
            nt.links.new(alpha_src, am.inputs[0])
            nt.links.new(tex.outputs["Alpha"], am.inputs[1])
            alpha_src = am.outputs[0]
    if color_src is not None and base_color is not None:
        nt.links.new(color_src, base_color)

    # lighting baked into the mesh: vertex colours (pre-lit) and lightmaps (2x)
    lit = None
    vcol = None
    if info.get("vcol"):
        vcol = nt.nodes.new("ShaderNodeVertexColor")
        vcol.layer_name = "Col"
        vcol.location = (-650, y)
        vcol.name = vcol.label = "Vertex colour"
        if info.get("prelit"):
            lit = vcol.outputs["Color"]
    for tex in lights:
        if tex.image is not None and _image_is_flat(tex.image):
            tex['DOA_FLAT_LIGHTMAP'] = True
            continue
        sc = nt.nodes.new("ShaderNodeVectorMath")
        sc.operation = "SCALE"
        sc.name = sc.label = "Lightmap x2"
        sc.inputs["Scale"].default_value = DOA_LIGHTMAP_SCALE
        sc.location = (-250, tex.location.y)
        nt.links.new(tex.outputs["Color"], sc.inputs[0])
        if lit is None:
            lit = sc.outputs[0]
        else:
            m2 = nt.nodes.new("ShaderNodeMix")
            m2.data_type = "RGBA"
            m2.blend_type = "MULTIPLY"
            m2.inputs[0].default_value = 1.0
            m2.location = (-50, tex.location.y)
            nt.links.new(lit, m2.inputs[6])
            nt.links.new(sc.outputs[0], m2.inputs[7])
            lit = m2.outputs[2]

    surface = bsdf.outputs["BSDF"]
    if lit is not None:
        # in game these meshes are not lit by lamps: emission = colour x lit
        bake = nt.nodes.new("ShaderNodeMix")
        bake.data_type = "RGBA"
        bake.blend_type = "MULTIPLY"
        bake.inputs[0].default_value = 1.0
        bake.name = bake.label = "Colour x baked light"
        bake.location = (420, 380)
        if color_src is not None:
            nt.links.new(color_src, bake.inputs[6])
        else:
            bake.inputs[6].default_value = tuple(bsdf.inputs["Base Color"].default_value)
        nt.links.new(lit, bake.inputs[7])
        em = nt.nodes.new("ShaderNodeEmission")
        em.location = (650, 380)
        nt.links.new(bake.outputs[2], em.inputs["Color"])
        sel = nt.nodes.new("ShaderNodeMixShader")
        sel.name, sel.label = "DoA baked lighting", "DOA4 baked lighting"
        sel.location = (850, 150)
        sel.inputs[0].default_value = 1.0
        nt.links.new(surface, sel.inputs[1])
        nt.links.new(em.outputs[0], sel.inputs[2])
        surface = sel.outputs[0]
        mat["DOA_BAKED"] = True

    # transparency from the mesh's render states (opaque meshes ignore alpha)
    blend, atest = int(info.get("blend", 0)), int(info.get("atest", 0))
    additive = blend and int(info.get("dst", 7)) == 1
    alpha = alpha_src
    if alpha is not None and vcol is not None:
        va = nt.nodes.new("ShaderNodeMath")
        va.operation = "MULTIPLY"
        va.location = (650, 600)
        nt.links.new(alpha, va.inputs[0])
        nt.links.new(vcol.outputs["Alpha"], va.inputs[1])
        alpha = va.outputs[0]
    if additive:
        add_c = nt.nodes.new("ShaderNodeEmission")
        add_c.location = (850, 450)
        src = color_src
        if alpha is not None:
            pre = nt.nodes.new("ShaderNodeVectorMath")
            pre.operation = "SCALE"
            pre.location = (650, 450)
            if src is not None:
                nt.links.new(src, pre.inputs[0])
            nt.links.new(alpha, pre.inputs["Scale"])
            src = pre.outputs[0]
        if src is not None:
            nt.links.new(src, add_c.inputs["Color"])
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        tr.location = (850, 300)
        add = nt.nodes.new("ShaderNodeAddShader")
        add.name, add.label = "DoA additive", "DOA4 additive"
        add.location = (1050, 150)
        nt.links.new(tr.outputs[0], add.inputs[0])
        nt.links.new(add_c.outputs[0], add.inputs[1])
        surface = add.outputs[0]
    elif (blend or atest) and alpha is not None:
        if atest:
            th = nt.nodes.new("ShaderNodeMath")
            th.operation = "GREATER_THAN"
            th.name, th.label = "DoA alpha test", "DOA4 alpha test"
            th.inputs[1].default_value = max(0.0, int(info.get("aref", 0xC0)) / 255.0 - 1e-4)
            th.location = (850, 600)
            nt.links.new(alpha, th.inputs[0])
            alpha = th.outputs[0]
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        tr.location = (850, 300)
        cut = nt.nodes.new("ShaderNodeMixShader")
        cut.name, cut.label = "DoA alpha", "DOA4 alpha"
        cut.location = (1050, 150)
        nt.links.new(alpha, cut.inputs[0])
        nt.links.new(tr.outputs[0], cut.inputs[1])
        nt.links.new(surface, cut.inputs[2])
        surface = cut.outputs[0]
    nt.links.new(surface, out.inputs["Surface"])
    if blend or additive:
        _set_render_method(mat, "BLENDED")
    elif atest:
        _set_render_method(mat, "DITHERED")
    mat["DOA_BLEND"] = int(blend)
    mat["DOA_ADDITIVE"] = bool(additive)
    mat["DOA_ALPHA_TEST"] = int(atest)
    if atest:
        mat["DOA_ALPHA_REF"] = int(info.get("aref", 0xC0))


def _set_render_method(mat, method):
    try:
        mat.surface_render_method = method          # Blender 4.2+
    except (AttributeError, TypeError):
        pass
    try:
        mat.blend_method = {"BLENDED": "BLEND", "DITHERED": "HASHED"}[method]   # legacy EEVEE
    except (AttributeError, TypeError, KeyError):
        pass


def _doa_light_mix(nt, color_src, tex, mtype):
    """Mix node (A = colour so far, B = the map): multiply (mtype 0) or lay
    it over by its alpha (mtype 2, decals)."""
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.name = mix.label = "Apply " + (tex.label or "map")
    if mtype == 2:
        mix.blend_type = "MIX"
        nt.links.new(tex.outputs["Alpha"], mix.inputs[0])
    else:
        mix.blend_type = "MULTIPLY"
        mix.inputs[0].default_value = 1.0
    if color_src is not None:
        nt.links.new(color_src, mix.inputs[6])
    else:
        mix.inputs[6].default_value = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(tex.outputs["Color"], mix.inputs[7])
    return mix


def build_material(name, mtrcol, transparentmat, txrs, textures, uv_count, info=None):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True

    # mesh record +0x80 diffuse, +0x90 ambient, +0xA0 specular colour, +0xB0
    # specular power (DOA4 Decomp MdlMesh); before v3.27.0 the second block
    # was taken as the diffuse colour and +0xB0 as an emission colour
    diffuse, ambient, specular_color, emissive = mtrcol
    image_records = []

    for rec in txrs:
        texslot, texmaptype, texid = rec[:3]
        address = rec[3] if len(rec) > 3 else 0
        if texid == 0xFFFFFFFF:
            continue
        if texid < 0 or texid >= len(textures):
            print("WARNING: invalid texture index", texid, "in", name)
            continue
        image_records.append((texslot, texmaptype, texid, textures[texid], address))

    info = dict(info or {})
    info.setdefault("uv_sets", uv_count)
    texture_material_nodes(mat, image_records, info)

    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        base = bsdf.inputs.get("Base Color")
        if base:
            base.default_value = (*diffuse[:3], 1.0)

        spec_in = bsdf.inputs.get("Specular IOR Level") or bsdf.inputs.get("Specular")
        if spec_in:
            spec_in.default_value = max(0.0, min(1.0, specular_color[0]))

    # the file's shine (+0xA0 specular colour, +0xB0 x = power) as the
    # starting value of the panel's "Game shine" (off: the file keeps it)
    if hasattr(mat, "doa_shine_color"):
        try:
            mat.doa_shine_color = specular_color[:3]
            mat.doa_shine_power = emissive[0]
        except Exception:
            pass

    mat["DOA_DIFFUSE"] = [float(c) for c in diffuse[:4]]
    mat["DOA_AMBIENT"] = [float(c) for c in ambient[:4]]
    if hasattr(mat, "doa_diffuse_color"):
        try:
            mat.doa_diffuse_color = [max(0.0, min(4.0, float(c))) for c in diffuse[:4]]
            mat.doa_ambient_color = [max(0.0, min(4.0, float(c))) for c in ambient[:4]]
        except Exception:
            pass
    if transparentmat:
        mat.diffuse_color = (*diffuse[:3], max(0.0, min(1.0, diffuse[3])))

    return mat
