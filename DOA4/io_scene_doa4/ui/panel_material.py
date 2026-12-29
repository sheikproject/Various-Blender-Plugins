"""Panel: Material."""

import bpy

from ..materials.animated import (
    DOA_OT_anim_clear, DOA_OT_anim_load, _anim_cell_size, _anim_frames, _anim_plan, _anim_shared_maps)
from ..exporting.options import SOFT_REF
from ..materials.game_values import _file_alpha_ref, _transparency_auto_label
from ..materials.nodes import DOA_PANEL_ROLES, DOA_ROLE_LABELS
from ..materials.operators import DOA_OT_add_map
from ..materials.sources import (
    _blank_lightmap, _doa_light_mix_of, _doa_light_nodes, _doa_role_node, _material_images, _own_spec)
from .common import DOA_PT_base, _say


class DOA_PT_material(DOA_PT_base, bpy.types.Panel):
    bl_idname = "DOA_PT_material"
    bl_label = "Material"

    def draw_moving(self, context, lay, ob, mat):
        """Animated texture and texture scroll."""
        box = lay.box()
        n = len(mat.doa_anim_frames)
        row = box.row(align=True)
        row.label(text="Animated texture" + (": %d pictures" % n if n else ""), icon="RENDER_ANIMATION")
        row.operator(DOA_OT_anim_load.bl_idname, text="Replace" if n else "Load Pictures")
        if n:
            row.operator(DOA_OT_anim_clear.bl_idname, text="", icon="X")
            frames = _anim_frames(mat)
            col = box.column(align=True)
            col.prop(mat, "doa_anim_fps")
            col.prop(mat, "doa_anim_size")
            if len(frames) > 1:
                plan = _anim_plan(len(frames), mat.doa_anim_fps, _anim_cell_size(mat, frames))
                _say(box, context, "In game: %.1f pictures a second, %d x %d pixels each. Play the timeline to see it."
                     % ((plan["fps"],) + plan["cell"]), "INFO")
                shared = _anim_shared_maps(mat)
                if shared:
                    _say(box, context, "Remove the %s: it uses the same UV map and will look wrong in game."
                         % " and the ".join(shared), "ERROR")
            else:
                _say(box, context, "The pictures were not found. Load them again.", "ERROR")
            return                  # the animation uses the scroll itself
        if ob.get("DOA_ANIM_FRAMES"):
            _say(box, context, "This piece is an animation of the game with %d pictures, one per material. Change a "
                 "material's texture to change that picture. The speed is in the game's code." % ob["DOA_ANIM_FRAMES"],
                 "INFO")
        box = lay.box()
        box.prop(mat, "doa_scroll_custom", text="Moving texture")
        if mat.doa_scroll_custom:
            sub = box.column(align=True)
            sub.prop(mat, "doa_scroll_u", text="Sideways")
            sub.prop(mat, "doa_scroll_v", text="Up / down")

    def draw(self, context):
        lay = self.layout
        ob = context.active_object
        if ob is None or ob.type != "MESH":
            lay.label(text="Select a mesh")
            return
        lay.template_list("MATERIAL_UL_matslots", "", ob, "material_slots", ob, "active_material_index", rows=3)
        mat = ob.active_material
        if mat is None:
            lay.label(text="No material")
            return
        row = lay.row()
        if "DOA_CULL" in mat:
            row.prop(mat, "use_backface_culling", text="Backface culling")
            row.label(text="" if mat.use_backface_culling else "both sides show")
        else:
            row.prop(mat, "use_backface_culling", text="Backface culling")
            row.label(text="front side only" if mat.use_backface_culling else "both sides show")
        lay.prop(mat, "doa_transparency", text="Transparency")
        if mat.doa_transparency == 'AUTO':
            lay.label(text="Auto here: " + _transparency_auto_label(mat))
        box = lay.box()
        box.prop(mat, "doa_color_custom", text="Change the colour in game")
        sub = box.column(align=True)
        sub.enabled = mat.doa_color_custom
        sub.prop(mat, "doa_diffuse_color", text="In light")
        sub.prop(mat, "doa_ambient_color", text="In shadow")
        self.draw_moving(context, lay, ob, mat)
        box = lay.box()
        box.prop(mat, "doa_shine_custom", text="Game shine")
        sub = box.column(align=True)        # Numbers, as in the in-game material editor
        sub.enabled = mat.doa_shine_custom
        sub.prop(mat, "doa_shine_color", text="")       # colour wheel
        row = sub.row(align=True)
        for i_, n_ in enumerate(("Red", "Green", "Blue")):
            row.prop(mat, "doa_shine_color", index=i_, text=n_)
        sub.prop(mat, "doa_shine_power", text="Sharpness")
        if "DOA_CULL" in mat:
            box.operator("doa.show_shine", text="Show Shine as in Game (all)", icon='SHADING_RENDERED')
        if "DOA_CULL" not in mat:
            # What the game will draw for this material - its own
            # maps only; the game's shaders have colour + specular mask
            # (plain pieces) or colour + lightmap + normal map (normal-mapped
            # pieces, shine without mask), never all four
            try:
                im_ = _material_images(mat)
            except Exception:
                im_ = {}
            has = [r_ for r_ in ('diffuse', 'specular', 'light', 'normal')
                   if im_.get(r_) is not None and tuple(im_[r_].size) != (0, 0)
                   and not (r_ == 'specular' and not _own_spec(im_))
                   and not (r_ == 'light' and _blank_lightmap(im_[r_]))]
            box = lay.box()
            if 'normal' in has and 'specular' in has:
                _say(box, context, "The game can use the specular map or the normal map, not both.", "INFO")
                box.prop(mat, "doa_prefer_specular", text="Use the specular map")
                draws = ['colour', 'specular mask'] if mat.doa_prefer_specular else                     ['colour'] + (['lightmap'] if 'light' in has else []) + ['normal map']
            elif 'normal' in has:
                draws = ['colour'] + (['lightmap'] if 'light' in has else []) + ['normal map']
            elif 'specular' in has:
                draws = ['colour', 'specular mask']
            else:
                draws = ['colour']
            _say(box, context, "Textures used in game: " + ", ".join(draws))
        bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if mat.use_nodes else None
        for role in DOA_PANEL_ROLES:
            box = lay.box()
            if role == "light":
                head = box.row()
                head.label(text="Lightmaps / detail maps")
                head.operator(DOA_OT_add_map.bl_idname, text="Add", icon="ADD").role = role
                for node in _doa_light_nodes(mat):
                    sub = box.box()
                    uvn = next((l.from_node.uv_map for l in node.inputs["Vector"].links
                                if l.from_node.type == "UVMAP"), "")
                    sub.label(text="UV slot %d%s" % (node.get("DOA_TEX_SLOT", 0), ("  (%s)" % uvn) if uvn else ""))
                    sub.template_ID(node, "image", new="image.new", open="image.open")
                    if node.image is not None:
                        info = "%dx%d" % tuple(node.image.size)
                        if "DOA_TEX_GLOBAL_INDEX" in node:
                            info += "   game texture %d" % node["DOA_TEX_GLOBAL_INDEX"]
                        sub.label(text=info)
                    mix = _doa_light_mix_of(mat.node_tree, node)
                    if node.get("DOA_FLAT_LIGHTMAP"):
                        sub.label(text="Plain lightmap: changes nothing", icon="INFO")
                    elif mix is not None and mix.type == "VECT_MATH":
                        row = sub.row()
                        row.label(text="Lightmap")
                        row.prop(mix.inputs["Scale"], "default_value", text="Scale")
                        row.prop(mix, "mute", text="Off", toggle=True)
                    elif mix is not None:
                        row = sub.row()
                        row.label(text="Laid over by its alpha" if mix.blend_type == "MIX" else "Darkens the colour")
                        if not mix.inputs[0].is_linked:
                            row.prop(mix.inputs[0], "default_value", text="Strength")
                        row.prop(mix, "mute", text="Off", toggle=True)
                baked = mat.node_tree.nodes.get("DoA baked lighting") if mat.use_nodes else None
                if baked is not None:
                    box.prop(baked.inputs[0], "default_value", text="Light stored in the model")
                continue
            node = _doa_role_node(mat, role)
            head = box.row()
            head.label(text=DOA_ROLE_LABELS[role])
            if node is None:
                head.operator(DOA_OT_add_map.bl_idname, text="Add", icon="ADD").role = role
                continue
            box.template_ID(node, "image", new="image.new", open="image.open")
            if node.image is not None:
                info = "%dx%d" % tuple(node.image.size)
                if "DOA_TEX_GLOBAL_INDEX" in node:
                    info += "   game texture %d" % node["DOA_TEX_GLOBAL_INDEX"]
                box.label(text=info)
                box.prop(node.image.colorspace_settings, "name", text="Color space")
            if role == "diffuse":
                states = []
                if mat.get("DOA_ADDITIVE"):
                    states.append("glows (added to what is behind)")
                elif mat.get("DOA_BLEND"):
                    states.append("see-through")
                if _file_alpha_ref(mat) >= SOFT_REF:
                    states.append("cut out by alpha")
                if states:
                    box.label(text="In the file: " + ", ".join(states), icon="INFO")
            if role == "normal" and bsdf is not None:
                nm = next((l.from_node for l in bsdf.inputs["Normal"].links if l.from_node.type == "NORMAL_MAP"), None)
                if nm is not None:
                    box.prop(nm.inputs["Strength"], "default_value", text="Strength")
            if role == "specular" and bsdf is not None:
                spec = bsdf.inputs.get("Specular IOR Level") or bsdf.inputs.get("Specular")
                if spec is not None and not spec.is_linked:
                    box.prop(spec, "default_value", text="Level")
            if role == "env":
                _say(box, context, "The image's alpha is how strong the reflection is. The game uses 5 to 50%. "
                     "A material with a reflection has no normal map in game.", "INFO")
