"""Buttons that work on materials."""

import struct

import bpy
from bpy.props import StringProperty

from ..exporting.material_blocks import _src_block_addr
from ..exporting.originals import _source_tpr_bytes
from .nodes import DOA_PANEL_ROLES, DOA_ROLE_LABELS, _doa_light_mix
from .shine import _set_ingame_shine, _show_game_shine, game_shine_table
from .sources import _doa_light_nodes
from ..physics.model_cat import _model_cat


class DOA_OT_show_shine(bpy.types.Operator):
    """Read the shine the game uses (file, .cat and game lists) into the panel of every imported material and show it in the viewport. Materials with Game shine on keep yours. Nothing that is exported changes"""
    bl_idname = "doa.show_shine"
    bl_label = "Read in-game shine (all materials)"
    bl_description = ("Show every material's shine in the viewport as the game draws it. Your own Game shine "
                      "values are kept, and the export does not change")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        done = set()
        for col in bpy.data.collections:
            src = str(col.get("DOA_TPR_FILE", ""))
            if not src:
                continue
            try:
                raw = _source_tpr_bytes(col, src)[0]
            except (OSError, ValueError):
                continue
            table = game_shine_table(src, _model_cat(col))
            for ob in col.all_objects:
                for slot in ob.material_slots:
                    m = slot.material
                    if m is None or m.name in done or "DOA_CULL" not in m or m.doa_shine_custom:
                        continue
                    a = _src_block_addr(raw, 0x0C, m)
                    if a is not None:
                        _set_ingame_shine(m, struct.unpack_from('>4f', raw, a + 0xA0),
                                          struct.unpack_from('>f', raw, a + 0xB0)[0], table)
                        done.add(m.name)
        for m in bpy.data.materials:
            _show_game_shine(m)
        self.report({'INFO'}, "In-game shine read for %d materials" % len(done))
        return {'FINISHED'}


class DOA_OT_add_map(bpy.types.Operator):
    bl_idname = "doa.add_map"
    bl_label = "Add Map"
    bl_description = "Add a texture of this kind to the material and connect it"
    bl_options = {"REGISTER", "UNDO"}
    role: StringProperty(default="diffuse", options={"HIDDEN"})

    def execute(self, context):
        ob = context.active_object
        mat = ob.active_material if ob is not None else None
        if mat is None:
            self.report({"ERROR"}, "The active object has no material")
            return {"CANCELLED"}
        mat.use_nodes = True
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.name = tex.label = DOA_ROLE_LABELS[self.role]
        tex["DOA_ROLE"] = self.role
        tex.location = (bsdf.location.x - 650, bsdf.location.y - 260 * DOA_PANEL_ROLES.index(self.role))
        if self.role == "light":
            me = ob.data if ob.type == "MESH" else None
            slot = len(_doa_light_nodes(mat))   # counts the new node too
            uvname = "UV%d" % slot
            if me is not None and uvname not in me.uv_layers:
                uvname = me.uv_layers.active.name if me.uv_layers.active else ""
            tex["DOA_TEX_SLOT"] = slot
            uv = nt.nodes.new("ShaderNodeUVMap")
            uv.uv_map = uvname
            uv.location = (tex.location.x - 250, tex.location.y)
            nt.links.new(uv.outputs["UV"], tex.inputs["Vector"])
            base = bsdf.inputs["Base Color"]
            src = base.links[0].from_socket if base.is_linked else None
            mix = _doa_light_mix(nt, src, tex, 0)
            if src is None:
                mix.inputs[6].default_value = base.default_value
            mix.location = (bsdf.location.x - 250, bsdf.location.y + 200)
            nt.links.new(mix.outputs[2], base)
        elif self.role == "diffuse":
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        elif self.role == "specular":
            spec = bsdf.inputs.get("Specular IOR Level") or bsdf.inputs.get("Specular")
            if spec is not None:
                nt.links.new(tex.outputs["Color"], spec)
        elif self.role == "normal":
            nm = nt.nodes.new("ShaderNodeNormalMap")
            nm.location = (bsdf.location.x - 250, bsdf.location.y - 520)
            nm.inputs["Strength"].default_value = 0.04
            nt.links.new(tex.outputs["Color"], nm.inputs["Color"])
            nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
        return {"FINISHED"}
