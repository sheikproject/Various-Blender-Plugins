"""Playable previews of the game's own animated pieces."""

import bpy

from ..exporting.scene import _iter_model_objects


def _anim_texture_frames(ob):
    """Material slots of an animated-texture frame set: a piece
    whose 4+ material blocks each draw one quad of the same size with a
    texture of its own - RAY's frame strips (OBJ107: 75 one-metre quads in a
    row, textures 72-146, and the 225 / 450-frame sets after them), zac02's
    12-sided chest ring. The game shows them one frame at a time from its
    stage / costume code. Returns the slot count or 0."""
    me = ob.data
    n = len(me.materials)
    if n < 4 or len(me.polygons) > 2 * n:
        return 0
    by_slot = {}
    for p in me.polygons:
        by_slot.setdefault(p.material_index, []).append(p)
    if len(by_slot) != n or any(not 1 <= len(v) <= 2 for v in by_slot.values()):
        return 0
    areas = [sum(p.area for p in v) for v in by_slot.values()]
    if min(areas) <= 0 or max(areas) > 1.05 * min(areas):
        return 0
    imgs = set()
    for m in me.materials:
        if m is None or m.node_tree is None:
            return 0
        im = next((nd.image for nd in m.node_tree.nodes if nd.type == 'TEX_IMAGE' and nd.image), None)
        if im is None:
            return 0
        imgs.add(im.name)
    return n if len(imgs) >= n - 1 else 0


def _anim_texture_node_group():
    """Geometry nodes: every face shows the frame `Hold` scene frames on from
    its own (material index + frame / Hold, wrapping at Frames), pushed 0.5 mm
    off the surface so it draws over the still frames."""
    ng = bpy.data.node_groups.get("DoA Animated Texture")
    if ng is not None:
        return ng
    ng = bpy.data.node_groups.new("DoA Animated Texture", "GeometryNodeTree")
    it = ng.interface
    it.new_socket("Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
    s_n = it.new_socket("Frames", in_out='INPUT', socket_type='NodeSocketInt')
    s_n.default_value, s_n.min_value = 4, 1
    s_h = it.new_socket("Hold", in_out='INPUT', socket_type='NodeSocketInt')
    s_h.default_value, s_h.min_value = 2, 1
    s_h.description = "Scene frames each picture stays"
    it.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
    N = ng.nodes
    L = ng.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    t = N.new("GeometryNodeInputSceneTime")
    div = N.new("ShaderNodeMath"); div.operation = 'DIVIDE'
    flo = N.new("ShaderNodeMath"); flo.operation = 'FLOOR'
    mi = N.new("GeometryNodeInputMaterialIndex")
    add = N.new("ShaderNodeMath"); add.operation = 'ADD'
    mod = N.new("ShaderNodeMath"); mod.operation = 'FLOORED_MODULO'
    smi = N.new("GeometryNodeSetMaterialIndex")
    nrm = N.new("GeometryNodeInputNormal")
    sc = N.new("ShaderNodeVectorMath"); sc.operation = 'SCALE'
    sc.inputs[3].default_value = 0.0005
    sp = N.new("GeometryNodeSetPosition")
    L.new(t.outputs["Frame"], div.inputs[0])
    L.new(gi.outputs["Hold"], div.inputs[1])
    L.new(div.outputs[0], flo.inputs[0])
    L.new(mi.outputs[0], add.inputs[0])
    L.new(flo.outputs[0], add.inputs[1])
    L.new(add.outputs[0], mod.inputs[0])
    L.new(gi.outputs["Frames"], mod.inputs[1])
    L.new(gi.outputs["Geometry"], smi.inputs["Geometry"])
    L.new(mod.outputs[0], smi.inputs["Material Index"])
    L.new(nrm.outputs[0], sc.inputs[0])
    L.new(smi.outputs["Geometry"], sp.inputs["Geometry"])
    L.new(sc.outputs[0], sp.inputs["Offset"])
    L.new(sp.outputs["Geometry"], go.inputs[0])
    return ng


def _make_anim_texture_previews(model_collection):
    """A playing preview beside each animated-texture frame set: a linked
    copy of the piece (same mesh and materials - replace a frame by changing
    its image as for any texture) that cycles the frames; never exported."""
    made = 0
    for ob in list(_iter_model_objects(model_collection)):
        if ob.type != 'MESH' or ob.get("DOA_ANIM_PREVIEW") or "DOA_OBJECT_INDEX" not in ob:
            continue
        n = _anim_texture_frames(ob)
        if not n:
            continue
        pv = ob.copy()                                  # shares the mesh data
        for k in [k for k in pv.keys() if k.startswith("DOA_")]:
            del pv[k]
        pv["DOA_ANIM_PREVIEW"] = True
        pv.name = ob.name + " (animated)"
        pv.hide_render = False
        for c in ob.users_collection:
            c.objects.link(pv)
        md = pv.modifiers.new("Animated texture", 'NODES')
        md.node_group = _anim_texture_node_group()
        for item in md.node_group.interface.items_tree:
            if getattr(item, "in_out", None) == 'INPUT' and item.name == "Frames":
                md[item.identifier] = n
        ob["DOA_ANIM_FRAMES"] = n
        made += 1
        print("DOA4 import: animated texture - '%s': %d frames (preview '%s' plays them; the frames stay "
              "in '%s')" % (ob.name, n, pv.name, ob.name))
    return made
