"""
zmb_writer.py – DDR Wii .zmb exporter

Strategy:
  Copy geometry from all source .zmb files, merging all data arrays
  (SDs, batches, bone-index arrays, vtx, wt tables, influence records,
  nrm, uv, bw) into ONE unified geometry section in the same layout
  order the game expects:
    SDs | batches | bone_idx_arrays | vtx | wt_tables | influence_records
      | nrm | uv | bw
"""
import struct, os, re
import bpy
from . import zmb_format as zmb
from . import zmb_material

def _w32(v):  return struct.pack(">I", int(v))
def _wf(v):   return struct.pack(">f", float(v))
def _pi(buf, off, v): struct.pack_into(">I", buf, off, int(v))

def _safe_pi(buf, off, v, tag=""):
    if not isinstance(buf, (bytearray, memoryview)) or len(buf) < off+4:
        raise RuntimeError(f"[ZMB] pack_into FAIL tag={tag!r} buflen={len(buf) if hasattr(buf,'__len__') else '?'} off={off}")
    struct.pack_into(">I",buf,off,int(v))


def _cstr32(s):
    b = s.encode("latin1","replace")[:31]
    return b + b"\x00"*(32-len(b))

def _node_base_name(name):
    n = re.sub(r'\.\d+$',   '', name)   # strip .001 first
    n = re.sub(r'_mat\d+_sm\d+$', '', n)
    n = re.sub(r'_mat\d+$', '', n)
    n = re.sub(r'_sm\d+$',  '', n)
    return n

def _node_sm_idx(name):
    """Return the SM index encoded in a mesh name, or None if not found."""
    n = re.sub(r'\.\d+$', '', name)
    m = re.search(r'_sm(\d+)$', n)
    return int(m.group(1)) if m else None

def _mat_idx_from_name(name):
    """Return the mat index encoded in a mesh name (e.g. peetah_body_mat2_sm0 → 2)."""
    n = re.sub(r'\.\d+$', '', name)
    m = re.search(r'_mat(\d+)', n)
    return int(m.group(1)) if m else None

def _mesh_slot_priority(name, flag_2c=0):
    """Sort reusable mesh-node slots so character bodies beat helper nodes."""
    n = (name or "").lower()
    if "body" in n:
        return 0
    if flag_2c == 2:
        return 1
    if n.startswith(("dbbox", "zdraw")) or "kira" in n:
        return 3
    return 2

def _strip_ext(name):
    """Strip ALL extensions from a filename (e.g. tex.png.tga → tex, tex.png → tex)."""
    import os as _os
    n = name
    while _os.path.splitext(n)[1]:
        n = _os.path.splitext(n)[0]
    return n

def _mat_tex(mat):
    if not mat or not mat.use_nodes: return ""
    for nd in mat.node_tree.nodes:
        if nd.type == "TEX_IMAGE":
            if nd.get("zmb_dynamic_texture_slot", None) is not None:
                continue   # runtime/unnamed TPL slot: keep the numeric index
            if nd.image:
                from . import zmb_texnames
                nm = zmb_texnames.image_texture_name(nd.image)
                if "." not in nm: nm += ".tga"
                return nm
            if nd.label and nd.label.strip():
                nm = nd.label.strip()
                if "." not in nm: nm += ".tga"
                return nm
    return mat.get("zmb_texture","")

def _mat_image(mat):
    if not mat or not mat.use_nodes:
        return None
    for nd in mat.node_tree.nodes:
        if nd.type == "TEX_IMAGE" and nd.image:
            return nd.image
    return None

def _mat_tex_source_path(mat):
    if not mat or not mat.use_nodes:
        return ""
    for nd in mat.node_tree.nodes:
        if nd.type == "TEX_IMAGE" and nd.image and nd.image.filepath:
            path = bpy.path.abspath(nd.image.filepath)
            if path and os.path.isfile(path):
                return path
    return ""

def _geom_stride(data):
    """On-disk position/normal stride selected by the node-table version.

    CzanModel compacts 0x10-byte position/normal records to 0x0C when the
    node-table version (+0x04 of the table at header +0x20) is below 2.0.
    """
    try:
        node_off = struct.unpack_from(">I", data, 0x20)[0]
        version = struct.unpack_from(">f", data, node_off + 4)[0]
    except Exception:
        return 12
    return 16 if (version == version and version < 2.0) else 12


def _batch_stride(data, sd):
    """CzanModel batch record size: 0x20 when descriptor +0x04 high u16 is set.

    32-byte records carry a second UV index stream (p5 at +0x14) that the
    executable uses for child passes (HP2/HP3/HP4 eye and mouth overlays).
    """
    try:
        return 32 if (struct.unpack_from(">I", data, sd + 4)[0] >> 16) else 20
    except Exception:
        return 20


def _vec3_pool(data, off, count):
    """Return `count` XYZ float triples as packed 0x0C records."""
    stride = _geom_stride(data)
    if stride == 12:
        return bytes(data[off:off + count * 12])
    out = bytearray()
    for i in range(count):
        out += bytes(data[off + i * stride: off + i * stride + 12])
    return bytes(out)


def _wrap_uv_preserve_edge(v):
    """Wrap UV repeats without turning an exact 1.0 edge into 0.0."""
    import math
    eps = 1e-6
    edge_slop = 0.05
    if -eps <= v <= 1.0 + eps:
        return 0.0 if abs(v) < eps else (1.0 if abs(v - 1.0) < eps else v)
    if -edge_slop <= v < 0.0:
        return v
    if 1.0 < v <= 1.0 + edge_slop:
        return v
    v = v - math.floor(v)
    return 1.0 if abs(v) < eps else v

def _copy_referenced_textures(mesh_objects, out_path):
    import shutil
    out_dir = os.path.dirname(os.path.abspath(out_path))
    copied = []
    seen = set()
    for obj in mesh_objects:
        for slot in obj.material_slots:
            mat = slot.material
            src = _mat_tex_source_path(mat)
            if not src or src in seen:
                continue
            seen.add(src)
            # Sidecar copies use the exported texture name (renames included).
            from . import zmb_texnames
            stem = _strip_ext(zmb_texnames.image_texture_name(_mat_image(mat))
                              or os.path.basename(src))
            base = stem + os.path.splitext(src)[1]
            targets = [os.path.join(out_dir, base)]
            for dst in targets:
                try:
                    if os.path.abspath(src).lower() != os.path.abspath(dst).lower():
                        shutil.copy2(src, dst)
                        copied.append(dst)
                except Exception as ex:
                    print(f"[ZMB Export] texture copy failed: {src} -> {dst}: {ex}")
            # ZMB texture names are conventionally .tga even when the modding
            # workflow source image is PNG. Write a real TGA copy, not a
            # renamed PNG.
            tga_dst = os.path.join(out_dir, stem + ".tga")
            try:
                img = bpy.data.images.load(src, check_existing=True)
                old_path = img.filepath_raw
                old_format = img.file_format
                img.filepath_raw = tga_dst
                img.file_format = 'TARGA'
                img.save()
                img.filepath_raw = old_path
                img.file_format = old_format
                copied.append(tga_dst)
            except Exception as ex:
                print(f"[ZMB Export] TGA texture write failed: {src} -> {tga_dst}: {ex}")
    if copied:
        print(f"[ZMB Export] copied texture files: {copied}")

def _find_mat_entry_size(data, mat_data, node_off, mat_count):
    """Use the material-table version selected by each game's CzanModel."""
    for candidate in range(max(0, mat_data - 0x40), mat_data):
        if candidate + 12 <= len(data) and struct.unpack_from(">I", data, candidate + 8)[0] == mat_data:
            version = struct.unpack_from(">f", data, candidate + 4)[0]
            if abs(version - 1.0) < 0.01:
                return 0x38
            if abs(version - 3.0) < 0.01:
                return 0x50
    starts = []
    for off in range(mat_data, max(mat_data, node_off - 12)):
        if data[off:off+8] == b"\x95\x95\x95\xff\x95\x95\x95\xff":
            starts.append(off)
    return starts[1] - starts[0] if len(starts) >= 2 else (0x38 if mat_count else 0)

# ─────────────────────────────────────────────────────────────────────────────
def save(context, filepath, obj, explicit_src=None):
    print("[ZMB Export] zmb_writer version: 1.6.1-CZAN-STRIDE12")
    arm_obj = None
    if obj.type == "ARMATURE":
        arm_obj = obj
    elif obj.type == "MESH" and obj.parent and obj.parent.type == "ARMATURE":
        arm_obj = obj.parent
    if arm_obj is None:
        for o in bpy.context.scene.objects:
            if o.type == "ARMATURE" and obj in list(o.children):
                arm_obj = o; break
    if arm_obj is None and obj.type == "MESH":
        for mod in obj.modifiers:
            if mod.type == "ARMATURE" and mod.object:
                arm_obj = mod.object; break

    def _is_visible(o):
        try:    return o.visible_get()
        except: return not o.hide_viewport

    if arm_obj:
        mesh_objects = [c for c in arm_obj.children
                        if c.type == "MESH" and _is_visible(c)]
    else:
        mesh_objects = [obj] if obj.type == "MESH" else []
    if not mesh_objects:
        raise RuntimeError("No mesh objects found.")

    from collections import Counter
    votes = Counter(o.get("zmb_source_path","") for o in mesh_objects)
    votes = {p:n for p,n in votes.items() if p and os.path.isfile(p)}
    if not votes and arm_obj is not None:
        sp = arm_obj.get("zmb_source_path","")
        if sp and os.path.isfile(sp):
            votes = {sp: 1}
    if not votes and explicit_src and os.path.isfile(explicit_src):
        votes = {explicit_src: 1}
    if not votes:
        raise RuntimeError(
            "Cannot find the source ZMB file. Either: "
            "(1) Select the imported ZMB armature before exporting, or "
            "(2) set 'Source ZMB' in the export dialog to the original .zmb path.")
    src_path = max(votes, key=votes.get)
    _build(filepath, src_path, arm_obj, mesh_objects)
    _copy_referenced_textures(mesh_objects, filepath)

# ─────────────────────────────────────────────────────────────────────────────
def _bl_obj_to_sm(bl_obj, arm_obj, mat_idx, template=None):
    """Convert a Blender mesh object into an SM dict for all_sms.
    Produces separate vtx/uv/nrm index arrays per batch (bf=0x0002, cnt per tri).
    When replacing an existing static source submesh, mirror its no-normal /
    no-weight layout instead of forcing the skinned character layout.
    Returns None if the mesh has no geometry."""
    import bmesh as _bmesh

    mesh = bl_obj.data
    bm = _bmesh.new()
    bm.from_mesh(mesh)
    _bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.to_mesh(mesh); bm.free()
    mesh.calc_loop_triangles()
    try:    mesh.calc_normals_split()
    except AttributeError: pass

    if not mesh.loop_triangles:
        return None

    use_corner = hasattr(mesh, "corner_normals")
    # UV set 0 is the "UVMap" layer the importer creates (falling back to the
    # render/first layer); "UVMap2" is the optional second set used by child
    # passes on 32-byte batches.
    uv_layer   = (mesh.uv_layers.get("UVMap")
                  or next((l for l in mesh.uv_layers if l.active_render), None)
                  or (mesh.uv_layers[0] if len(mesh.uv_layers) else None))
    uv2_layer  = mesh.uv_layers.get("UVMap2")
    vg_names   = [vg.name for vg in bl_obj.vertex_groups]
    # Influence records store a 1-based bone slot. The original files use
    # Hips=3, Spine=12, Head=29 while Blender's armature collection is
    # zero-based (Hips=2, Spine=11, Head=28).
    bone_idx_map = {b.name:i+1 for i,b in enumerate(arm_obj.data.bones)} if arm_obj else {}
    # Case-insensitive fallback: maps vertex-group name → canonical armature bone name
    _bone_name_map = {}
    if arm_obj:
        _arm_lower = {b.name.lower(): b.name for b in arm_obj.data.bones}
        for vg in bl_obj.vertex_groups:
            if vg.name in bone_idx_map:
                _bone_name_map[vg.name] = vg.name           # exact match
            elif vg.name.lower() in _arm_lower:
                _bone_name_map[vg.name] = _arm_lower[vg.name.lower()]  # case match
            else:
                _bone_name_map[vg.name] = vg.name           # no match, keep as-is
    else:
        for vg in bl_obj.vertex_groups:
            _bone_name_map[vg.name] = vg.name
    print("[ZMB Export] bone index sample:",
          {k: bone_idx_map[k] for k in list(bone_idx_map)[:8]})

    def _to_zmb(x,y,z): return (x, z, -y)   # Blender Z-up → ZMB Y-up

    # Apply the object's world matrix so scale/position in Blender is preserved.
    # This lets the user scale and position their mesh in Blender to match the
    # imported ZMB skeleton, and have it appear the same way in-game.
    import mathutils as _mu
    world_mat     = bl_obj.matrix_world
    # A head imported from a character .bin is bone-parented to the body's
    # mii_head node only for display (the game draws it there); its own
    # file is stored relative to its armature, so undo that placement.
    _attach_arm = bl_obj.parent if (bl_obj.parent and bl_obj.parent.type == "ARMATURE") else None
    if _attach_arm is not None and _attach_arm.get("ddrwii_attached_to"):
        world_mat = _attach_arm.matrix_world.inverted() @ bl_obj.matrix_world
    world_mat_inv_T = world_mat.inverted().transposed().to_3x3()  # for normals

    template = template or {}
    static_layout = bool(template.get('static_layout'))

    # Build deduplicated vtx / uv / nrm pools, each with its own key
    vtx_pool = []; vtx_key  = {}
    uv_pool  = []; uv_key   = {}
    nrm_pool = []; nrm_key  = {}
    wt_map   = {}   # vtx_pool_idx → raw influences [(bone_name, weight)]

    # Each batch = one triangle, with separate index arrays per p-field
    # batch_vtx[i] = list of vtx_pool indices (len 3)
    # batch_uv[i]  = list of uv_pool indices  (len 3)
    # batch_nrm[i] = list of nrm_pool indices (len 3)
    batch_vtx = []; batch_uv = []; batch_nrm = []; batch_uv2 = []

    for tri in mesh.loop_triangles:
        bv=[]; bu=[]; bn=[]; bu2=[]
        for li in tri.loops:
            loop  = mesh.loops[li]
            vi    = loop.vertex_index
            co_local = mesh.vertices[vi].co
            co_world  = world_mat @ co_local          # apply object scale/position
            px,py,pz  = _to_zmb(*co_world)
            nrm_local = mesh.corner_normals[li].vector if use_corner else loop.normal
            nrm_world = (world_mat_inv_T @ _mu.Vector(nrm_local)).normalized()
            nx,ny,nz  = _to_zmb(*nrm_world)
            uv = uv_layer.data[li].uv if uv_layer else (0.0, 0.0)
            u  = uv[0]
            # V flip: Blender V=0 is the image bottom, GX t=0 is the top.
            # The importer stores 1-t, so every mesh (imported or not) is
            # converted back with the same 1-v.  UVs are written unwrapped:
            # GX repeat/mirror addressing handles coordinates outside 0..1,
            # while wrapping single corners would tear faces that cross an
            # integer boundary (common on HP2/HP3/HP4 heads and stages).
            v = 1.0 - uv[1]
            # vtx pool key: position + weights (same vert may have same pos but diff groups)
            vk = (round(px,4), round(py,4), round(pz,4), vi)
            if vk not in vtx_key:
                vtx_key[vk] = len(vtx_pool)
                vtx_pool.append((px,py,pz))
                # Store weights for this vtx_pool entry
                raw_wi = [(vg_names[g.group], g.weight)
                          for g in mesh.vertices[vi].groups
                          if g.group < len(vg_names) and g.weight > 1e-4]
                total_w = sum(w for _,w in raw_wi)
                if total_w > 0:
                    raw_wi = [(n, w/total_w) for n,w in raw_wi]
                wt_map[vtx_key[vk]] = raw_wi
            bv.append(vtx_key[vk])

            # uv pool key
            uk = (round(u,5), round(v,5))
            if uk not in uv_key:
                uv_key[uk] = len(uv_pool)
                uv_pool.append((u, v))
            bu.append(uv_key[uk])

            if uv2_layer is not None:
                # Both UV sets share one pool, exactly like the source files.
                uv2 = uv2_layer.data[li].uv
                uk2 = (round(uv2[0],5), round(1.0 - uv2[1],5))
                if uk2 not in uv_key:
                    uv_key[uk2] = len(uv_pool)
                    uv_pool.append((uv2[0], 1.0 - uv2[1]))
                bu2.append(uv_key[uk2])

            # nrm pool key
            nk = (round(nx,4), round(ny,4), round(nz,4))
            if nk not in nrm_key:
                nrm_key[nk] = len(nrm_pool)
                nrm_pool.append((nx,ny,nz))
            bn.append(nrm_key[nk])

        batch_vtx.append(bv); batch_uv.append(bu); batch_nrm.append(bn); batch_uv2.append(bu2)

    if not vtx_pool:
        return None

    # Pack raw arrays
    raw_vtx = bytearray()
    for x,y,z in vtx_pool: raw_vtx += struct.pack(">fff",x,y,z)
    raw_nrm = bytearray()
    for x,y,z in nrm_pool: raw_nrm += struct.pack(">fff",x,y,z)
    raw_uv  = bytearray()
    for u,v in uv_pool:    raw_uv  += struct.pack(">ff",u,v)

    # Influence records: 64-byte records (name[32] + pad[24] + bone_idx[4] + weight[4])
    raw_infl  = bytearray()
    wt_entries = []   # per vtx_pool entry: list of byte offsets into raw_infl
    if static_layout:
        wt_entries = [[] for _ in range(len(vtx_pool))]
        raw_nrm = bytearray()
        nrm_pool = []
    else:
        for vi_p in range(len(vtx_pool)):
            influences = wt_map.get(vi_p, [])
            recs = []
            for bname_raw, w in influences:
                bname = _bone_name_map.get(bname_raw, bname_raw)
                off = len(raw_infl)
                rec = bytearray(64)
                benc = bname.encode("latin1","replace")[:31]; rec[0:len(benc)]=benc
                bone_idx = bone_idx_map.get(bname, 0)
                struct.pack_into(">f", rec, 60, w)
                struct.pack_into(">I", rec, 56, bone_idx)
                raw_infl += rec; recs.append(off)
            wt_entries.append(recs)
    # Per-batch index arrays: p1=vtx_idxs, p2=uv_idxs,
    # p3=bone/weight-table indices, p4=nrm_idxs.
    # Pack triangles into restartable strips instead of one batch per triangle.
    # A consecutive duplicate index resets the strip in the DDR Wii reader/game.
    bi_groups = []
    bi_groups_uv2 = []
    max_strip_count = int(template.get('max_strip_count', 32) or 32)
    # One generated triangle per batch avoids unintended strip bridge faces.
    # The game accepts many tiny source batches, and correctness matters more
    # than strip compression for imported FBX meshes.
    _MAX_TRIS_PER_BATCH = 1
    for start in range(0, len(batch_vtx), _MAX_TRIS_PER_BATCH):
        arr_v_idx = []
        arr_u_idx = []
        arr_n_idx = []
        arr_u2_idx = []
        chunk = zip(batch_vtx[start:start+_MAX_TRIS_PER_BATCH],
                    batch_uv[start:start+_MAX_TRIS_PER_BATCH],
                    batch_nrm[start:start+_MAX_TRIS_PER_BATCH],
                    batch_uv2[start:start+_MAX_TRIS_PER_BATCH])
        for tri_i, (bv, bu, bn, bu2) in enumerate(chunk):
            def _sub(a, b):
                return (a[0]-b[0], a[1]-b[1], a[2]-b[2])
            def _cross(a, b):
                return (a[1]*b[2]-a[2]*b[1],
                        a[2]*b[0]-a[0]*b[2],
                        a[0]*b[1]-a[1]*b[0])
            def _dot(a, b):
                return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
            def _face_dot(strip_order):
                # The first GX strip face is reconstructed as (p, pp, cur),
                # so a stored order [a,b,c] renders as [b,a,c].
                ri = (strip_order[1], strip_order[0], strip_order[2])
                p0, p1, p2 = (vtx_pool[bv[ri[0]]],
                              vtx_pool[bv[ri[1]]],
                              vtx_pool[bv[ri[2]]])
                fn = _cross(_sub(p1, p0), _sub(p2, p0))
                an = ((nrm_pool[bn[0]][0] + nrm_pool[bn[1]][0] + nrm_pool[bn[2]][0]) / 3.0,
                      (nrm_pool[bn[0]][1] + nrm_pool[bn[1]][1] + nrm_pool[bn[2]][1]) / 3.0,
                      (nrm_pool[bn[0]][2] + nrm_pool[bn[1]][2] + nrm_pool[bn[2]][2]) / 3.0) if nrm_pool else (0.0, 1.0, 0.0)
                return _dot(fn, an)
            order = (1, 0, 2)
            if _face_dot(order) < 0.0:
                order = (0, 1, 2)
            if tri_i:
                arr_v_idx.extend((arr_v_idx[-1], arr_v_idx[-1]))
                arr_u_idx.extend((arr_u_idx[-1], arr_u_idx[-1]))
                arr_n_idx.extend((arr_n_idx[-1], arr_n_idx[-1]))
                if bu2:
                    arr_u2_idx.extend((arr_u2_idx[-1], arr_u2_idx[-1]))
            arr_v_idx.extend(bv[i] for i in order)
            arr_u_idx.extend(bu[i] for i in order)
            arr_n_idx.extend(bn[i] for i in order)
            if bu2:
                arr_u2_idx.extend(bu2[i] for i in order)
        arr_v = struct.pack(">" + "I" * len(arr_v_idx), *arr_v_idx)
        arr_u = struct.pack(">" + "I" * len(arr_u_idx), *arr_u_idx)
        arr_n = struct.pack(">" + "I" * len(arr_n_idx), *arr_n_idx)
        bi_groups.append((arr_v, arr_u, arr_n))
        bi_groups_uv2.append(struct.pack(">" + "I" * len(arr_u2_idx), *arr_u2_idx)
                             if arr_u2_idx else None)

    return {
        'bl': True, 'bl_obj': bl_obj, 'mat_idx': mat_idx,
        'vc': len(vtx_pool), 'nc': len(nrm_pool), 'uc': len(uv_pool),
        'bc': len(bi_groups),
        'raw_vtx': raw_vtx, 'raw_nrm': raw_nrm, 'raw_uv': raw_uv,
        'raw_infl': raw_infl, 'wt_entries': wt_entries,
        'bi_groups': bi_groups,   # per batch: (vtx_bytes, uv_bytes, nrm_bytes)
        'bi_groups_uv2': bi_groups_uv2,
        'uv2': uv2_layer is not None,
        'src': '__blender__',
        'data': b'', 'geom_start': 0,
        'bt':0,'vt':0,'wt':0,'nt':0,'ut':0,'bw':0,
        'node_name': _node_base_name(bl_obj.name), 'node_idx':-1, 'sm_idx':0,
        'sd_abs':0,
        'static_layout': static_layout,
        'sd_template': template.get('sd_bytes', b''),
        'node_flag_2c': template.get('node_flag_2c', 2),
        'batch_bone_flags': int(template.get('batch_bone_flags', 1) or 1),
    }


# ─────────────────────────────────────────────────────────────────────────────
def _read_zmb(path):
    """Read a .zmb and return (data, node_off, first_node, n_nodes,
    geom_start, real_node_count, tex_off, mat_off)."""
    with open(path,"rb") as fh: data = bytearray(fh.read())
    def r32(o): return struct.unpack_from(">I",data,o)[0] if o+4<=len(data) else 0
    tex_off  = r32(0x18)
    mat_off  = r32(0x1c)
    node_off = r32(0x20)
    n_nodes  = r32(node_off)
    first    = node_off + 0xB0
    geom_start = first + n_nodes*0xA0
    for i in range(n_nodes):
        base = first+i*0xA0
        ns = r32(base+0x98); sp = r32(base+0x9c)
        if 1<=ns<=64 and sp>=0x40:
            geom_start = min(geom_start, sp)
    real_nc = (geom_start - first) // 0xA0
    return data, node_off, first, n_nodes, geom_start, real_nc, tex_off, mat_off

def _geom_regions(data, first, real_nc, geom_start):
    """Return dict of region boundaries: {type: (start, end)} for
    'sd','batch','boneIdx','vtx','wt','infl','nrm','uv','bw'.
    Also returns list of (node_idx, sm_idx, sd_abs_off) for all SMs."""
    def r32(o): return struct.unpack_from(">I",data,o)[0] if o+4<=len(data) else 0

    sd_min=0x7fffffff; sd_max=0
    bt_min=0x7fffffff; bt_max=0
    vt_min=0x7fffffff; vt_max=0
    wt_min=0x7fffffff; wt_max=0
    nt_min=0x7fffffff; nt_max=0
    ut_min=0x7fffffff; ut_max=0
    bw_ptrs=[]

    for i in range(real_nc):
        base=first+i*0xA0; ns=r32(base+0x98); sp=r32(base+0x9c)
        if not(1<=ns<=64 and sp>=0x40): continue
        sd_min=min(sd_min,sp); sd_max=max(sd_max,sp+ns*0x40)
        for si in range(ns):
            sd=sp+si*0x40
            bc=r32(sd+0x08); vc=r32(sd+0x0c); nc=r32(sd+0x14); uc=r32(sd+0x18)
            bt=r32(sd+0x20); vt=r32(sd+0x24); wt=r32(sd+0x28)
            nt=r32(sd+0x2c); ut=r32(sd+0x30); bw=r32(sd+0x34)
            if bt: bt_min=min(bt_min,bt); bt_max=max(bt_max,bt+bc*_batch_stride(data, sd))
            _gs=_geom_stride(data)
            if vt: vt_min=min(vt_min,vt); vt_max=max(vt_max,vt+vc*_gs)
            if nt: nt_min=min(nt_min,nt); nt_max=max(nt_max,nt+nc*_gs)
            if ut: ut_min=min(ut_min,ut); ut_max=max(ut_max,ut+uc*8)
            if wt: wt_min=min(wt_min,wt); wt_max=max(wt_max,wt+vc*8)
            if bw: bw_ptrs.append(bw)

    # Bone-index arrays live in the gap between batches and vtx
    boneIdx_start = bt_max if bt_max > 0 else sd_max
    boneIdx_end   = vt_min if vt_min < 0x7fffffff else boneIdx_start

    # Influence records live between wt_tables and nrm
    infl_start = wt_max if wt_max > 0 else vt_max
    infl_end   = nt_min if nt_min < 0x7fffffff else infl_start

    bw_min = min(bw_ptrs) if bw_ptrs else 0
    bw_max = max(bw_ptrs)+4 if bw_ptrs else 0

    def _r(mn,mx): return (mn,mx) if mn<mx and mn<0x7fffffff else (0,0)

    return {
        'sd':      _r(sd_min, sd_max),
        'batch':   _r(bt_min, bt_max),
        'boneIdx': (boneIdx_start, boneIdx_end),
        'vtx':     _r(vt_min, vt_max),
        'wt':      _r(wt_min, wt_max),
        'infl':    (infl_start, infl_end),
        'nrm':     _r(nt_min, nt_max),
        'uv':      _r(ut_min, ut_max),
        'bw':      _r(bw_min, bw_max),
    }

# ─────────────────────────────────────────────────────────────────────────────
def _build(out_path, src_path, arm_obj, mesh_objects):
    orig, orig_node_off, orig_first, orig_n_nodes, geom_orig_start, \
        real_node_count, orig_tex_off, orig_mat_off = _read_zmb(src_path)

    def r32(o): return struct.unpack_from(">I",orig,o)[0] if o+4<=len(orig) else 0
    def r16(o): return struct.unpack_from(">H",orig,o)[0] if o+2<=len(orig) else 0

    _texture_info = zmb_material.parse_texture_table(orig, orig_tex_off, orig_mat_off)
    _material_info = zmb_material.parse_material_table(
        orig, _texture_info.count, orig_mat_off, orig_node_off)
    orig_n0 = _texture_info.raw_count_a
    orig_n1 = _texture_info.raw_count_b
    orig_mat_count = _material_info.root_count

    # ── Collect active nodes from Blender ─────────────────────────────────────
    # node_name → {src: 'primary'|path, src_node_idx}
    from collections import OrderedDict, Counter
    node_groups = OrderedDict()
    for obj in mesh_objects:
        nn = _node_base_name(obj.name)
        node_groups.setdefault(nn, []).append(obj)

    # Map primary source node names → indices
    src_mesh_idx = {}
    for i in range(real_node_count):
        base=orig_first+i*0xA0
        nm=orig[base:base+32].split(b"\x00")[0].decode("latin1","replace")
        if r32(base+0x98)>0 and nm.strip():
            src_mesh_idx[nm]=i

    def _first_primary_sm_template():
        """Return layout metadata from the first primary source submesh."""
        for nidx in src_mesh_idx.values():
            base = orig_first + nidx * 0xA0
            ns = r32(base + 0x98)
            sp = r32(base + 0x9c)
            if not (1 <= ns <= 64 and sp >= 0x40):
                continue
            sd = sp
            wt = r32(sd + 0x28)
            nt = r32(sd + 0x2c)
            bt = r32(sd + 0x20)
            bc = r32(sd + 0x08)
            flags = {}
            max_strip_count = 32
            if bt and bc:
                max_strip_count = 0
                for bi in range(bc):
                    ci = r32(bt + bi * _batch_stride(orig, sd)) or 0
                    bf = (ci >> 16) & 0xffff
                    cnt = ci & 0xffff
                    flags[bf] = flags.get(bf, 0) + 1
                    max_strip_count = max(max_strip_count, cnt)
            batch_bone_flags = max(flags, key=flags.get) if flags else 1
            return {
                'sd_bytes': bytes(orig[sd:sd+0x40]),
                'node_flag_2c': r32(base + 0x2c),
                'static_layout': (wt == 0 and nt == 0),
                'batch_bone_flags': batch_bone_flags,
                'max_strip_count': max_strip_count,
            }
        return None

    _default_sm_template = _first_primary_sm_template()

    def _primary_sm_template(node_name, sm_idx=0):
        """Return source layout metadata for a primary submesh replacement."""
        if node_name not in src_mesh_idx:
            return _default_sm_template
        nidx = src_mesh_idx[node_name]
        base = orig_first + nidx * 0xA0
        ns = r32(base + 0x98)
        sp = r32(base + 0x9c)
        if not (1 <= ns <= 64 and sp >= 0x40):
            return None
        sm_idx = max(0, min(int(sm_idx or 0), ns - 1))
        sd = sp + sm_idx * 0x40
        wt = r32(sd + 0x28)
        nt = r32(sd + 0x2c)
        bt = r32(sd + 0x20)
        bc = r32(sd + 0x08)
        flags = {}
        max_strip_count = 32
        if bt and bc:
            max_strip_count = 0
            for bi in range(bc):
                ci = r32(bt + bi * _batch_stride(orig, sd)) or 0
                bf = (ci >> 16) & 0xffff
                cnt = ci & 0xffff
                flags[bf] = flags.get(bf, 0) + 1
                max_strip_count = max(max_strip_count, cnt)
        batch_bone_flags = max(flags, key=flags.get) if flags else 1
        return {
            'sd_bytes': bytes(orig[sd:sd+0x40]),
            'node_flag_2c': r32(base + 0x2c),
            'static_layout': (wt == 0 and nt == 0),
            'batch_bone_flags': batch_bone_flags,
            'max_strip_count': max_strip_count,
        }

    # Determine which nodes come from secondary sources
    sec_src_for = {}   # node_name → secondary zmb path
    for node_name, objs in node_groups.items():
        if node_name not in src_mesh_idx:
            for obj in objs:
                sp=obj.get("zmb_source_path","")
                if sp and sp!=src_path and os.path.isfile(sp):
                    sec_src_for[node_name]=sp; break

    # ── Textures ──────────────────────────────────────────────────────────────
    _tex_slots_global = getattr(arm_obj, "ddrwii_tex_slots", None) if arm_obj else None
    # Imported FBX meshes need their material/texture slots preserved. The
    # texture data lives in the character BIN/TPL sidecar, but the ZMB still
    # needs matching material/texture slot names and indices.
    _explicit_tex_slots_global = True

    tex_names = list(_texture_info.names)
    _source_tex_names = tex_names[:]
    for obj in mesh_objects:
        for slot in obj.material_slots:
            if slot.material:
                tx=_mat_tex(slot.material)
                if tx and tx not in tex_names: tex_names.append(tx)

    def _build_tex_section(names):
        # Preserve the source game's count encoding. HP3/4/5 paired u16
        # headers still contain only N names, not 2N names.
        cleaned = []
        for name in names:
            if not name:
                cleaned.append("")
            elif any(ord(c) < 32 for c in name):
                cleaned.append(name)
            else:
                cleaned.append(_strip_ext(name) + ".tga")
        return zmb_material.build_texture_section(cleaned, _texture_info)

    orig_tex_size = orig_mat_off - orig_tex_off
    tex_sec = _build_tex_section(tex_names)
    if len(tex_sec)<orig_tex_size: tex_sec += b"\x00"*(orig_tex_size-len(tex_sec))
    tex_delta = len(tex_sec) - orig_tex_size

    # ── Material section ──────────────────────────────────────────────────────
    # When all meshes are Blender-native, strip original textures/materials
    # and build fresh ones from only the textures the BL meshes actually use.
    _all_bl = not any(
        o.get("zmb_source_path","") == src_path for o in mesh_objects)

    # Material root assignment remains tied to the source material graph.  New
    # geometry may replace a mesh, but it does not magically invent valid GX/TEV
    # child records, reflection passes, or animation tables.  Human optimism is
    # not a binary format.
    _obj_mat_idx = {}
    for obj in mesh_objects:
        mi = _mat_idx_from_name(obj.name)
        if mi is None:
            for slot in obj.material_slots:
                mat = slot.material
                if mat and mat.get("zmb_mat_idx", None) is not None:
                    mi = int(mat.get("zmb_mat_idx"))
                    break
        if mi is None:
            mi = 0
        _obj_mat_idx[obj] = mi % orig_mat_count if orig_mat_count else 0
    # Ported materials made into their own game material ("Make Game
    # Material") get new roots after the source ones (zmb_passgraph).
    from . import ui_material_passes as _ump
    _all_mats = [s.material for o in mesh_objects for s in o.material_slots if s.material]
    _new_roots = _ump.new_root_assignments(_all_mats, src_path, orig_mat_count)
    for obj in mesh_objects:
        for slot in obj.material_slots:
            if slot.material is not None and slot.material.name in _new_roots:
                _obj_mat_idx[obj] = _new_roots[slot.material.name]
                break

    # Start with the exact source texture order.  UI slots replace by index;
    # additional Blender textures are appended without disturbing animation
    # sequences whose frames occupy consecutive source slots.
    tex_names = list(_source_tex_names)
    if _tex_slots_global and len(_tex_slots_global) > 0:
        for i, slot in enumerate(_tex_slots_global):
            name = slot.tex_name.strip()
            if not name:
                continue
            name = _strip_ext(name) + '.tga'
            if i < len(tex_names):
                tex_names[i] = name
            else:
                while len(tex_names) < i:
                    tex_names.append("")
                tex_names.append(name)
    for obj in mesh_objects:
        for slot in obj.material_slots:
            mat = slot.material
            if not mat:
                continue
            tx = _mat_tex(mat)
            if tx:
                tx = _strip_ext(tx) + '.tga'
                if tx not in tex_names:
                    tex_names.append(tx)
            # Preserve all declared animated/reflection pass texture names,
            # not merely whichever image happens to be shown on this frame.
            if mat.use_nodes:
                for node in mat.node_tree.nodes:
                    if node.type != 'TEX_IMAGE':
                        continue
                    if node.get("zmb_dynamic_texture_slot", None) is not None:
                        continue
                    try:
                        import json as _json
                        for name in _json.loads(node.get("zmb_texture_anim_names", "[]")):
                            name = _strip_ext(name) + '.tga'
                            if name not in tex_names:
                                tex_names.append(name)
                    except Exception:
                        pass
                    if node.label:
                        name = _strip_ext(node.label.split(" (")[0]) + '.tga'
                        if name and name not in tex_names and not name.startswith('ZMB animated:'):
                            tex_names.append(name)

    tex_sec = _build_tex_section(tex_names)
    tex_delta = len(tex_sec) - (orig_mat_off - orig_tex_off)

    # Preserve and relocate the COMPLETE source material section.  This keeps
    # root and child pass records, reflection kind=4, texture timing arrays,
    # version-3 UV curves, blend state, and every unknown field used by the five
    # supplied CzanModel implementations.
    _new_mat_base = 0x30 + len(tex_sec)
    mat_sec = zmb_material.rebase_section_pointers(
        orig[orig_mat_off:orig_node_off], orig_mat_off, orig_node_off, _new_mat_base)

    def _tex_index(name):
        if not name:
            return None
        wanted = _strip_ext(os.path.basename(name)) + '.tga'
        try:
            return tex_names.index(wanted)
        except ValueError:
            low = wanted.lower()
            for i, candidate in enumerate(tex_names):
                if candidate.lower() == low:
                    return i
        return None

    # Patch only explicitly editable values.  Never clear +0x12/+0x28 or flatten
    # child pointers as older exporters did.
    _root_materials = {}
    for obj in mesh_objects:
        root_idx = _obj_mat_idx.get(obj, 0)
        if root_idx >= orig_mat_count:
            continue                       # new root: written by zmb_passgraph
        for slot in obj.material_slots:
            mat = slot.material
            if mat and root_idx not in _root_materials:
                stored = mat.get("zmb_mat_idx", None)
                if stored is not None:
                    root_idx = int(stored) % orig_mat_count if orig_mat_count else 0
                    _obj_mat_idx[obj] = root_idx
                _root_materials[root_idx] = mat

    for root_idx, mat in _root_materials.items():
        zmb_material.patch_material_root_flags(
            mat_sec, _new_mat_base, _material_info, root_idx,
            shaded=bool(getattr(mat, 'ddrwii_shading', True)),
            backface_culling=bool(getattr(mat, 'ddrwii_backface_culling', False)),
            # Only imported materials carry a blend selector; Blender-native
            # materials keep the mapped source root's blend byte untouched.
            blend_mode=(int(getattr(mat, 'ddrwii_blend_mode', '0'))
                        if mat is not None and "zmb_blend_mode" in mat else None),
            alpha_test_any=(bool(getattr(mat, 'ddrwii_alpha_test_any', False))
                            if mat is not None and "zmb_blend_mode" in mat else None))
        root_pass = _material_info.root(root_idx)
        if root_pass is None:
            continue

        # Imported node graphs retain the exact pass offsets.  Patch their
        # texture slot targets independently, including reflection children.
        patched_offsets = set()
        if mat.use_nodes:
            for node in mat.node_tree.nodes:
                if node.type != 'TEX_IMAGE' or node.get("zmb_pass_offset", None) is None:
                    continue
                pass_off = int(node.get("zmb_pass_offset"))
                texture_name = ""
                try:
                    import json as _json
                    seq = _json.loads(node.get("zmb_texture_anim_names", "[]"))
                    if seq:
                        texture_name = seq[0]
                except Exception:
                    pass
                if not texture_name:
                    if node.image:
                        from . import zmb_texnames
                        texture_name = zmb_texnames.image_texture_name(node.image)
                    elif node.label:
                        texture_name = node.label
                ti = _tex_index(texture_name)
                if ti is not None:
                    zmb_material.patch_texture_index(mat_sec, _material_info, pass_off, ti)
                    patched_offsets.add(pass_off)
        if root_pass.offset not in patched_offsets:
            ti = _tex_index(_mat_tex(mat) or mat.get("zmb_texture", ""))
            if ti is not None:
                zmb_material.patch_texture_index(mat_sec, _material_info, root_pass.offset, ti)

    # Name → root material mapping for later mesh material-index assignment.
    tex_to_mat = {}
    for root_idx, root in enumerate(_material_info.roots):
        if root.texture_index is not None and 0 <= root.texture_index < len(_source_tex_names):
            source_name = _source_tex_names[root.texture_index]
            tex_to_mat.setdefault(source_name, root_idx)
            if root.texture_index < len(tex_names):
                tex_to_mat.setdefault(tex_names[root.texture_index], root_idx)
    # ── Secondary-source material mapping ──────────────────────────────────
    # A secondary file owns a separate material graph and absolute pointer
    # namespace. Appending only its root records (the old behavior) discarded
    # reflection children and animation tables. Until a full graph merge is
    # requested, map secondary roots to an existing primary root by exact
    # texture metadata and never emit a partially copied graph.
    _sec_mat_remap = {}
    _sec_mat_paths = set()
    for _obj in mesh_objects:
        _sp2 = _obj.get("zmb_source_path", "")
        if _sp2 and _sp2 != src_path and os.path.isfile(_sp2):
            _sec_mat_paths.add(_sp2)
    for _scp in sorted(_sec_mat_paths):
        try:
            _scd = open(_scp, "rb").read()
            _sti = zmb_material.parse_texture_table(_scd)
            _smi = zmb_material.parse_material_table(_scd, _sti.count)
            for _mi, _root in enumerate(_smi.roots):
                _mapped = 0
                if _root.texture_index is not None and _root.texture_index < len(_sti.names):
                    _name = _sti.names[_root.texture_index]
                    _mapped = tex_to_mat.get(_name, tex_to_mat.get(_strip_ext(_name) + '.tga', 0))
                _sec_mat_remap[(_scp, _mi)] = _mapped
        except Exception as ex:
            print(f"[ZMB Export] secondary material metadata rejected for {_scp}: {ex}")

    # ── Material index mapping (primary) ─────────────────────────────────────
    bl_mats=[]
    for obj in mesh_objects:
        for slot in obj.material_slots:
            m=slot.material
            if m and m not in bl_mats: bl_mats.append(m)

    zmb_mat_for={}; next_new=orig_mat_count
    for m in bl_mats:
        if m is None: zmb_mat_for[m]=0; continue
        if m.name in _new_roots: zmb_mat_for[m]=_new_roots[m.name]; continue
        stored=m.get("zmb_mat_idx",None)
        m_src=m.get("zmb_source_path","")
        is_primary=(m_src==src_path) if m_src else True
        if is_primary:
            if stored is not None:
                _stored = int(stored)
                zmb_mat_for[m]=_stored % orig_mat_count if orig_mat_count and not _explicit_tex_slots_global else (_stored % orig_mat_count if orig_mat_count else 0)
                continue
            mt=re.search(r'_(\d+)(?:\.\d+)?$',m.name)
            if mt:
                _mi = int(mt.group(1))
                zmb_mat_for[m]=_mi % orig_mat_count if orig_mat_count else 0
                continue
        else:
            tx=_mat_tex(m)
            if tx and tx in tex_to_mat: zmb_mat_for[m]=tex_to_mat[tx]; continue
        # A Blender material without source ZMB metadata cannot safely create
        # a new GX/TEV graph. Reuse root 0 rather than writing an out-of-range
        # material index that the game will later interpret as whatever memory
        # happens to be nearby. A charming old-console tradition.
        zmb_mat_for[m]=0

    # Secondary-source SD mat indices may be out of range for the new mat section
    # (e.g. aigis.zmb SD mat indices 0/8/9/10/12 with only 6 materials in output).
    # Build a (source_path, node_name, sm_idx) → correct output mat_idx table from
    # zmb_mat_for so we can patch those indices during SD writing.
    _sec_sm_mat_override = {}
    for _obj in mesh_objects:
        _sp2 = _obj.get("zmb_source_path","")
        if not _sp2 or _sp2 == src_path: continue
        _node_nm = _node_base_name(_obj.name)
        _sm_i    = _node_sm_idx(_obj.name)
        if _sm_i is None: continue
        for _s in _obj.material_slots:
            if _s.material and _s.material in zmb_mat_for:
                _sec_sm_mat_override[(_sp2, _node_nm, _sm_i)] = zmb_mat_for[_s.material]
                break

    # ── Build merged geometry section ─────────────────────────────────────────
    # We need ONE geometry section containing:
    #   SDs (all nodes) | batches | boneIdx | vtx | wt | infl | nrm | uv | bw
    #
    # For primary source nodes: copy each region verbatim from orig.
    # For secondary source nodes: copy from secondary file.
    # All absolute pointers get rebased to the new positions.

    # First, gather the secondary files we need
    sec_files = {}   # path → (data, node_off, first, n_nodes, geom_start, real_nc)
    for path in set(sec_src_for.values()):
        d,no,fi,nn,gs,rnc,_,_ = _read_zmb(path)
        sec_files[path] = (d, no, fi, nn, gs, rnc)

    # For each source file, find the region boundaries
    orig_regions = _geom_regions(bytes(orig), orig_first, real_node_count, geom_orig_start)

    # Figure out which primary (node_idx, sm_idx) pairs are active.
    # Only objects that explicitly came from the primary ZMB source
    # (zmb_source_path == src_path) count as primary nodes.
    # Blender-native objects (zmb_source_path == "") are treated as replacements
    # even if their node name matches a ZMB node.
    active_primary_sms = {}   # node_idx → set of sm_idx
    bl_override_nodes  = set()  # node names where ALL objs are Blender-native

    for node_name, objs in node_groups.items():
        if node_name not in src_mesh_idx:
            continue
        nidx = src_mesh_idx[node_name]
        zmb_objs = [o for o in objs if o.get("zmb_source_path","") == src_path]
        bl_objs  = [o for o in objs if o.get("zmb_source_path","") != src_path]
        if zmb_objs:
            for obj in zmb_objs:
                si = _node_sm_idx(obj.name)
                if si is None:
                    active_primary_sms.setdefault(nidx, set()).add(-1)
                else:
                    active_primary_sms.setdefault(nidx, set()).add(si)
        elif bl_objs:
            # All objects for this node are Blender-native → treat as BL replacement
            bl_override_nodes.add(node_name)

    # Convenience set of active node indices (for node-level checks)
    active_primary = set(active_primary_sms.keys())

    # ── Console diagnostics ───────────────────────────────────────────────────
    print(f"[ZMB Export] mesh_objects ({len(mesh_objects)}): "
          f"{[o.name for o in mesh_objects]}")
    print(f"[ZMB Export] active_primary_sms: "
          f"{ {k: sorted(v) for k,v in active_primary_sms.items()} }")
    all_src_names = set(src_mesh_idx.keys())
    present_names = set(node_groups.keys()) & all_src_names
    missing_names = all_src_names - present_names
    print(f"[ZMB Export] PRIMARY included nodes: {sorted(present_names)}")
    print(f"[ZMB Export] PRIMARY excluded nodes: {sorted(missing_names)}")
    if sec_src_for:
        print(f"[ZMB Export] SECONDARY nodes: {list(sec_src_for.keys())}")

    # Compute layout
    # Node array layout
    HEADER   = 0x30
    tex_base = HEADER
    mat_base = tex_base + len(tex_sec)
    node_hdr_bytes = bytearray(orig[orig_node_off:orig_node_off+0xB0])
    # All geometry is written with the packed 0x0C stride, so an HP1-era
    # version-1.0 node table must be promoted to 2.0 or the game would read
    # 0x10-byte records.
    if struct.unpack_from(">f", node_hdr_bytes, 4)[0] < 2.0:
        struct.pack_into(">f", node_hdr_bytes, 4, 2.0)
    node_base = mat_base + len(mat_sec)
    _bl_node_count = sum(1 for nn in node_groups
                        if nn not in src_mesh_idx and nn not in sec_src_for)
    # Secondary mesh nodes can REUSE zeroed primary mesh slots so n_nodes
    # stays identical to the base file (no extra nodes appended).
    _primary_mesh_slots = []
    for i in range(real_node_count):
        base = orig_first + i * 0xA0
        if struct.unpack_from(">I", orig, base + 0x98)[0] <= 0:
            continue
        nm = orig[base:base+32].split(b"\x00")[0].decode("latin1","replace")
        if nm not in missing_names:
            continue
        flag_2c = struct.unpack_from(">I", orig, base + 0x2c)[0]
        _primary_mesh_slots.append((_mesh_slot_priority(nm, flag_2c), i))
    _primary_mesh_slots = [i for _, i in sorted(_primary_mesh_slots)]
    _sec_reuse_count = min(len(sec_src_for), len(_primary_mesh_slots))
    # BL-path nodes (zmb_source_path absent/invalid) ALSO reuse primary slots.
    _remaining_primary = len(_primary_mesh_slots) - _sec_reuse_count
    _bl_reuse_count    = min(_bl_node_count, _remaining_primary)
    new_node_count = real_node_count + (len(sec_src_for) - _sec_reuse_count) + (_bl_node_count - _bl_reuse_count)
    # n_total = real_node_count + bl_nodes + extra (the orig_n_nodes remainder)
    # geom must start after ALL n_total node records, not just new_node_count.
    _extra_nodes  = orig_n_nodes - real_node_count  # typically 1
    _n_total_geom = new_node_count + _extra_nodes
    new_geom_base = node_base + 0xB0 + _n_total_geom*0xA0

    # ── Build each geometry region ─────────────────────────────────────────────
    # We'll build regions as bytearrays, tracking where each SM's arrays land.
    # Structure: for each SM we record {sd_off, bt_off, boneIdx_off, vt_off,
    #            wt_off, infl_off, nt_off, ut_off, bw_off} in the OUTPUT file.

    # Pass 1: collect all SMs in order (primary first, then secondary)
    all_sms = []   # list of dicts with source info

    def _collect_sms_from(data, first, real_nc, geom_start, src_label,
                          active_set=None, active_sms=None):
        """active_set: set of node indices to include (or None=all).
           active_sms: dict {node_idx: set of sm_idx} for per-SM filtering.
                       sm_idx=-1 means include all SMs of that node."""
        def r32(o): return struct.unpack_from(">I",data,o)[0] if o+4<=len(data) else 0
        for i in range(real_nc):
            base=first+i*0xA0
            nm=data[base:base+32].split(b"\x00")[0].decode("latin1","replace")
            ns=r32(base+0x98); sp=r32(base+0x9c)
            if not(1<=ns<=64 and sp>=0x40): continue
            if active_set is not None and i not in active_set: continue
            allowed_sms = None
            if active_sms is not None and i in active_sms:
                s = active_sms[i]
                if -1 not in s:    # -1 = include all
                    allowed_sms = s
            for si in range(ns):
                if allowed_sms is not None and si not in allowed_sms: continue
                sd=sp+si*0x40
                bc=r32(sd+0x08); vc=r32(sd+0x0c); nc=r32(sd+0x14); uc=r32(sd+0x18)
                bt=r32(sd+0x20); vt=r32(sd+0x24); wt=r32(sd+0x28)
                nt=r32(sd+0x2c); ut=r32(sd+0x30); bw=r32(sd+0x34)
                all_sms.append({
                    'data':data, 'geom_start':geom_start,
                    'node_name':nm, 'node_idx':i, 'sm_idx':si,
                    'sd_abs':sd, 'mat_idx':r32(sd),
                    'bc':bc,'vc':vc,'uc':uc,'nc':nc,
                    'bt':bt,'vt':vt,'wt':wt,'nt':nt,'ut':ut,'bw':bw,
                    'src':src_label,
                })

    _collect_sms_from(bytes(orig), orig_first, real_node_count, geom_orig_start,
                      src_path, active_set=active_primary,
                      active_sms=active_primary_sms)
    for node_name, sec_path in sec_src_for.items():
        d,no,fi,nn,gs,rnc = sec_files[sec_path]
        # Find this node in the secondary file
        def _find_node(data,first,rnc,name):
            def r32(o): return struct.unpack_from(">I",data,o)[0] if o+4<=len(data) else 0
            for i in range(rnc):
                base=first+i*0xA0
                nm=data[base:base+32].split(b"\x00")[0].decode("latin1","replace")
                if nm==name: return {i}
            return set()
        active_sec = _find_node(bytes(d), fi, rnc, node_name)
        _collect_sms_from(bytes(d), fi, rnc, gs, sec_path, active_set=active_sec)

    # Pass 2: build geometry regions by copying verbatim from source,
    #         then fix up all pointers.

    # We need to track, for each SM, where its arrays landed in the output.
    # Layout order: SDs first (packed), then batch, boneIdx, vtx, wt, infl, nrm, uv, bw.

    region_bt    = bytearray()
    region_bi    = bytearray()   # bone-index arrays
    region_vt    = bytearray()
    region_wt    = bytearray()
    region_infl  = bytearray()
    region_nrm   = bytearray()
    region_uv    = bytearray()
    region_bw    = bytearray()

    # for each SM, record output-file offsets of its arrays
    sm_out = []   # parallel to all_sms

    for sm in all_sms:
        data     = sm['data']
        gs       = sm['geom_start']
        sd       = sm['sd_abs']
        bc,vc,uc,nc = sm['bc'],sm['vc'],sm['uc'],sm['nc']
        bt,vt,wt,nt,ut,bw = sm['bt'],sm['vt'],sm['wt'],sm['nt'],sm['ut'],sm['bw']

        def _copy(ptr, size):
            if ptr>=gs and size>0: return bytes(data[ptr:ptr+size])
            return b"\x00"*size

        # ── SD descriptor ──
        sd_out_off = new_geom_base  # region_sd not yet allocated; sm_out is unused
        # (SD bytes are written by the patcher below; no append needed)

        # ── Batch ──
        bt_out_off = new_geom_base  # region_sd not yet allocated; sm_out is unused

        # Find bone-index arrays referenced by batches (p3 for multi-bone batches)
        # These live between the batch region and vtx in the source.
        # We need to copy them too and remap pointers.
        bi_ptrs = {}   # src_ptr → out_off_in_region_bi
        if bt and bc>0:
            for bi_i in range(bc):
                boff = bt + bi_i*_batch_stride(data, sd)
                ci   = struct.unpack_from(">I",data,boff)[0]
                bf   = (ci>>16)&0xffff
                cnt  = ci&0xffff
                if bf == 0x100:   # multi-bone: p3 is bone-index array
                    p3 = struct.unpack_from(">I",data,boff+12)[0]
                    if p3 and p3 not in bi_ptrs:
                        # size = cnt * 4 bytes
                        bi_size = cnt*4
                        bi_ptrs[p3] = (len(region_bi), bi_size)
                        region_bi += bytes(data[p3:p3+bi_size])

        sm_out.append({
            'sd_out':   new_geom_base + sd_out_off - new_geom_base,  # offset from pass above
            'bt_src':   bt, 'bc':bc,
            'vt_src':   vt, 'vc':vc,
            'wt_src':   wt,
            'nt_src':   nt, 'nc':nc,
            'ut_src':   ut, 'uc':uc,
            'bw_src':   bw,
            'bi_ptrs':  bi_ptrs,
            'data':     data, 'gs': gs,
        })

    # Now build the remaining regions in order
    # We need to know each SM's start offset WITHIN each region before we can
    # fill in the SD descriptor. So: build the regions, record offsets, then patch SDs.

    sm_offsets = []  # per SM: {bt, vt, wt, nt, ut, bw} absolute output offsets

    # sd_base and bt_base are computed after region_sd allocation below

    # ── Collect Blender-native mesh objects (no zmb_source_path) ─────────────
    for node_name, objs in node_groups.items():
        # Skip nodes that came from a ZMB source (already handled above)
        # but allow bl_override_nodes (BL replacements for ZMB node names)
        if node_name in sec_src_for:
            continue
        if node_name in src_mesh_idx and node_name not in bl_override_nodes:
            continue
        for obj in objs:
            si_bl = _node_sm_idx(obj.name) or 0
            # Use the obj→mat_idx mapping built at tex collection time
            # _obj_mat_idx stores the tex list index; add _N_prefix for final mat_idx
            mat_idx_bl = _obj_mat_idx.get(obj, None)
            if mat_idx_bl is None:
                mat_idx_bl = 0
                for _slot in obj.material_slots:
                    if _slot.material and _slot.material in zmb_mat_for:
                        mat_idx_bl = zmb_mat_for[_slot.material]
                        break
            if orig_mat_count and not _explicit_tex_slots_global and mat_idx_bl < orig_mat_count:
                mat_idx_bl %= orig_mat_count
            tmpl = _primary_sm_template(node_name, si_bl)
            sm_dict = _bl_obj_to_sm(obj, arm_obj, mat_idx_bl, template=tmpl)
            if sm_dict:
                sm_dict['sm_idx'] = si_bl
                all_sms.append(sm_dict)
                print(f"[ZMB Export] Blender mesh '{obj.name}' → "
                      f"vc={sm_dict['vc']} nc={sm_dict['nc']} "
                      f"uc={sm_dict['uc']} bc={sm_dict['bc']}")

    # Pre-allocate region_sd AFTER BL SM collection so len(all_sms) is final
    region_sd = bytearray(len(all_sms) * 0x40)

    # Pass A: build region_bt fully first so len(region_bt) is final before bi addresses
    region_bt  = bytearray()
    sm_bt_out  = []
    for smi, sm in enumerate(all_sms):
        if sm.get('bl'):
            bc=sm['bc']
            sm_bt_out.append(new_geom_base + len(region_sd) + len(region_bt))
            bf = int(sm.get('batch_bone_flags', 1)) & 0xffff
            sm['batch_stride'] = 32 if sm.get('uv2') else 20
            for arr_v, _arr_u, _arr_n in sm['bi_groups']:
                cnt = len(arr_v) // 4
                region_bt += struct.pack(">IIIII", (bf << 16) | cnt, 0,0,0,0)
                if sm['batch_stride'] == 32:
                    region_bt += bytes(12)
        else:
            bt=sm['bt']; bc=sm['bc']
            sm['batch_stride'] = _batch_stride(sm['data'], sm['sd_abs'])
            sm_bt_out.append(new_geom_base + len(region_sd) + len(region_bt) if bt else 0)
            if bt and bc>0:
                region_bt += bytearray(sm['data'][bt:bt+bc*sm['batch_stride']])

    # Pass B: build region_bi — ALL 4 pointer fields in every batch entry point into
    # the index-array pool. Copy each unique target array.
    region_bi  = bytearray()
    sm_bi_maps = []
    bt_final   = new_geom_base + len(region_sd) + len(region_bt)

    for smi, sm in enumerate(all_sms):
        if sm.get('bl'):
            # Per batch index arrays. DDR Wii batches use p1=vtx, p2=normal,
            # p3=bone/matrix index, p4=UV. Static marker meshes have no normal
            # table, so p2 remains zero there.
            bi_map_bl = {}  # tri_idx → (p1, p2, p3, p4)
            uv2_groups = sm.get('bi_groups_uv2') or []
            for tri_i, (arr_v, arr_u, arr_n) in enumerate(sm['bi_groups']):
                arr_u2 = uv2_groups[tri_i] if tri_i < len(uv2_groups) else None
                uv2_abs = 0
                if arr_u2:
                    uv2_abs = bt_final + len(region_bi); region_bi += arr_u2
                vtx_abs = bt_final + len(region_bi); region_bi += arr_v
                arr_bi = b'\x00\x00\x00\x00' * (len(arr_v) // 4)
                if sm.get('static_layout'):
                    bi_abs = bt_final + len(region_bi); region_bi += arr_bi
                    uv_abs = bt_final + len(region_bi); region_bi += arr_u
                    bi_map_bl[tri_i] = (vtx_abs, 0, bi_abs, uv_abs, uv2_abs)
                else:
                    nrm_abs = bt_final + len(region_bi); region_bi += arr_n
                    bi_abs  = bt_final + len(region_bi); region_bi += arr_bi
                    uv_abs  = bt_final + len(region_bi); region_bi += arr_u
                    bi_map_bl[tri_i] = (vtx_abs, nrm_abs, bi_abs, uv_abs, uv2_abs)
            sm_bi_maps.append(bi_map_bl)
        else:
            data=sm['data']; gs=sm['geom_start']
            bt=sm['bt']; bc=sm['bc']
            bi_map = {}
            if bt and bc>0:
                stride = sm.get('batch_stride', 20)
                fields = [4,8,12,16] + ([20,24,28] if stride == 32 else [])
                for bi_i in range(bc):
                    boff=bt+bi_i*stride
                    cnt=(struct.unpack_from(">I",data,boff)[0])&0xffff
                    for pr in fields:
                        ptr=struct.unpack_from(">I",data,boff+pr)[0]
                        if ptr and ptr not in bi_map and gs<=ptr<len(data):
                            bi_map[ptr] = bt_final + len(region_bi)
                            region_bi  += bytes(data[ptr:ptr+cnt*4])
            sm_bi_maps.append(bi_map)

    bi_base = bt_final
    vt_base = bi_base + len(region_bi)

    region_vt  = bytearray()
    region_wt  = bytearray()
    region_infl= bytearray()
    region_nrm = bytearray()
    region_uv  = bytearray()
    region_bw  = bytearray()

    sm_vt_out  = []
    sm_wt_out  = []
    sm_infl_maps = []   # per SM: {src_ptr → out_abs} for influence records
    sm_nt_out  = []
    sm_ut_out  = []
    sm_bw_out  = []

    # ── Build each region in a dedicated pass so offsets are always correct ─────

    # Pass: vtx
    for smi, sm in enumerate(all_sms):
        if sm.get('bl'):
            sm_vt_out.append(vt_base+len(region_vt))
            region_vt += sm['raw_vtx']
        else:
            data=sm['data']; vt=sm['vt']; vc=sm['vc']
            sm_vt_out.append(vt_base+len(region_vt) if vt else 0)
            if vt: region_vt += _vec3_pool(data, vt, vc)

    wt_base = vt_base + len(region_vt)

    # Pass: wt tables + collect influence record pointers
    raw_wt_list = []
    for smi, sm in enumerate(all_sms):
        if sm.get('bl'):
            vc = sm['vc']
            if sm.get('static_layout'):
                sm_wt_out.append(0)
                raw_wt_list.append((smi, None, vc, None, True))
            else:
                sm_wt_out.append(wt_base+len(region_wt))
                raw_wt = bytearray(vc*8)   # filled with sentinel 0 ptrs; patched in infl pass
                raw_wt_list.append((smi, raw_wt, vc, None, True))
                region_wt += raw_wt
        else:
            data=sm['data']; wt=sm['wt']; vc=sm['vc']
            sm_wt_out.append(wt_base+len(region_wt) if wt else 0)
            if wt:
                raw_wt = bytearray(data[wt:wt+vc*8])
                raw_wt_list.append((smi, raw_wt, vc, data, False))
                region_wt += raw_wt
            else:
                raw_wt_list.append((smi, None, vc, data, False))

    infl_base = wt_base + len(region_wt)

    # Pass: influence records
    for smi, raw_wt, vc, data, is_bl in raw_wt_list:
        infl_map = {}
        if is_bl:
            sm = all_sms[smi]
            if sm.get('static_layout'):
                sm_infl_maps.append(infl_map)
                continue
            wt_off_in_region = sm_wt_out[smi] - wt_base
            for vi, infl_offs in enumerate(sm['wt_entries']):
                if not infl_offs: continue
                cnt_v = len(infl_offs)
                # first infl record for this vertex → pool key
                pool_key = id(infl_offs)
                infl_abs = infl_base + len(region_infl)
                infl_map[pool_key] = infl_abs
                # copy influence records
                for rec_off in infl_offs:
                    region_infl += sm['raw_infl'][rec_off:rec_off+64]
                # patch wt entry in region_wt
                struct.pack_into(">I",region_wt,wt_off_in_region+vi*8,cnt_v)
                struct.pack_into(">I",region_wt,wt_off_in_region+vi*8+4,infl_abs)
        elif raw_wt is not None:
            for vi in range(vc):
                cnt_v = struct.unpack_from(">I",raw_wt,vi*8)[0]
                ptr_v = struct.unpack_from(">I",raw_wt,vi*8+4)[0]
                if cnt_v==0 or cnt_v>16: continue
                if ptr_v and ptr_v not in infl_map:
                    infl_abs = infl_base + len(region_infl)
                    infl_map[ptr_v] = infl_abs
                    region_infl += bytes(data[ptr_v:ptr_v+cnt_v*64])
        sm_infl_maps.append(infl_map)

    nrm_base = infl_base + len(region_infl)

    # Pass: nrm
    for smi, sm in enumerate(all_sms):
        if sm.get('bl'):
            if sm.get('static_layout'):
                sm_nt_out.append(0)
            else:
                sm_nt_out.append(nrm_base+len(region_nrm))
                region_nrm += sm['raw_nrm']
        else:
            data=sm['data']; nt=sm['nt']; nc=sm['nc']
            sm_nt_out.append(nrm_base+len(region_nrm) if nt else 0)
            if nt: region_nrm += _vec3_pool(data, nt, nc)

    uv_base = nrm_base + len(region_nrm)

    # Pass: uv
    for smi, sm in enumerate(all_sms):
        if sm.get('bl'):
            sm_ut_out.append(uv_base+len(region_uv))
            region_uv += sm['raw_uv']
        else:
            data=sm['data']; ut=sm['ut']; uc=sm['uc']
            sm_ut_out.append(uv_base+len(region_uv) if ut else 0)
            if ut: region_uv += bytes(data[ut:ut+uc*8])

    bw_base = uv_base + len(region_uv)

    # Pass: bw
    for smi, sm in enumerate(all_sms):
        if sm.get('bl'):
            # Every mesh needs a bw entry (0xFFFFFFFF sentinel) or the game
            # cannot set up its matrix palette and will crash.
            sm_bw_out.append(bw_base+len(region_bw))
            region_bw += b'\xff\xff\xff\xff'
        else:
            data=sm['data']; bw=sm['bw']
            sm_bw_out.append(bw_base+len(region_bw) if bw else 0)
            if bw:
                # +0x1C declares the RGBA8 color count; copy the whole pool.
                ncol = struct.unpack_from(">I", data, sm['sd_abs'] + 0x1c)[0]
                ncol = ncol if 0 < ncol <= 0x10000 else 1
                region_bw += bytes(data[bw:bw+4*ncol])

    # ── Now patch region_bt: fix pointer fields in each batch entry ───────────
    off2=0
    for smi, sm in enumerate(all_sms):
        bc=sm['bc']
        if sm.get('bl'):
            bi_map_bl=sm_bi_maps[smi]
            stride = sm.get('batch_stride', 20)
            for tri_i in range(bc):
                entry_off=off2+tri_i*stride
                p1_abs,p2_abs,p3_abs,p4_abs,p5_abs=bi_map_bl.get(tri_i,(0,0,0,0,0))
                struct.pack_into(">I",region_bt,entry_off+4,  p1_abs)
                struct.pack_into(">I",region_bt,entry_off+8,  p2_abs)
                struct.pack_into(">I",region_bt,entry_off+12, p3_abs)
                struct.pack_into(">I",region_bt,entry_off+16, p4_abs)
                if stride == 32:
                    struct.pack_into(">I",region_bt,entry_off+20, p5_abs)
            off2 += bc*stride; continue
        bt=sm['bt']; data=sm['data']; gs=sm['geom_start']
        stride = sm.get('batch_stride', 20)
        if not(bt and bc>0): continue
        bi_map=sm_bi_maps[smi]
        fields = [4,8,12,16] + ([20,24,28] if stride == 32 else [])
        for bi_i in range(bc):
            entry_off=off2+bi_i*stride
            for pr in fields:
                ptr=struct.unpack_from(">I",region_bt,entry_off+pr)[0]
                if ptr and ptr in bi_map:
                    struct.pack_into(">I",region_bt,entry_off+pr,bi_map[ptr])
        off2 += bc*stride

    # ── Patch region_wt: fix influence record pointers ────────────────────────
    off2=0
    for smi, sm in enumerate(all_sms):
        vc=sm['vc']
        if sm.get('bl'):
            if not sm.get('static_layout'):
                off2 += vc*8
            continue  # already patched during infl pass
        wt=sm['wt']
        if not wt or not region_wt: continue
        infl_map=sm_infl_maps[smi]
        for vi in range(vc):
            if off2+vi*8+4 >= len(region_wt): break
            cnt_v=struct.unpack_from(">I",region_wt,off2+vi*8)[0]
            ptr_v=struct.unpack_from(">I",region_wt,off2+vi*8+4)[0]
            if cnt_v==0 or cnt_v>16: continue
            if ptr_v and ptr_v in infl_map:
                struct.pack_into(">I",region_wt,off2+vi*8+4,infl_map[ptr_v])
        off2 += vc*8

    # ── Patch region_sd: fill in correct output pointers ─────────────────────
    for smi, sm in enumerate(all_sms):
        sd_off_in_region = smi*0x40
        bt_out = sm_bt_out[smi]
        vt_out = sm_vt_out[smi]
        wt_out = sm_wt_out[smi]
        nt_out = sm_nt_out[smi]
        ut_out = sm_ut_out[smi]
        bw_out = sm_bw_out[smi]
        bc=sm['bc']; vc=sm['vc']; uc=sm['uc']; nc=sm['nc']
        # mat_idx stays the same for primary; for secondary, need remap
        mat_idx = sm['mat_idx']
        if sm.get('bl'):
            sd_template = (sm.get('sd_template') or b'') if sm.get('static_layout') else b''
            if len(sd_template) >= 0x40:
                for w in [0x04, 0x10, 0x1c, 0x38, 0x3c]:
                    v = struct.unpack_from(">I", sd_template, w)[0]
                    struct.pack_into(">I", region_sd, sd_off_in_region+w, v)
            struct.pack_into(">I",region_sd,sd_off_in_region+0x00,mat_idx)
            if len(sd_template) < 0x40:
                struct.pack_into(">I",region_sd,sd_off_in_region+0x04,1)  # unk04=1 required for wt
            # High u16 of +0x04 selects 32-byte batch records (second UV set).
            _w04 = struct.unpack_from(">I", region_sd, sd_off_in_region+0x04)[0] & 0xFFFF
            if sm.get('batch_stride', 20) == 32:
                _w04 |= 0x10000
            struct.pack_into(">I", region_sd, sd_off_in_region+0x04, _w04)
            struct.pack_into(">I",region_sd,sd_off_in_region+0x08,sm['bc'])
            struct.pack_into(">I",region_sd,sd_off_in_region+0x0c,sm['vc'])
            if len(sd_template) < 0x40:
                struct.pack_into(">I",region_sd,sd_off_in_region+0x10,sm['vc'])  # unk10=vc required for wt
            struct.pack_into(">I",region_sd,sd_off_in_region+0x14,sm['nc'])  # normal count at +0x14
            struct.pack_into(">I",region_sd,sd_off_in_region+0x18,sm['uc'])  # uv count at +0x18
            if len(sd_template) < 0x40:
                struct.pack_into(">I",region_sd,sd_off_in_region+0x1c,1)  # unk1c must be 1
            struct.pack_into(">I",region_sd,sd_off_in_region+0x20,bt_out)
            struct.pack_into(">I",region_sd,sd_off_in_region+0x24,vt_out)
            struct.pack_into(">I",region_sd,sd_off_in_region+0x28,wt_out)
            struct.pack_into(">I",region_sd,sd_off_in_region+0x2c,nt_out)
            struct.pack_into(">I",region_sd,sd_off_in_region+0x30,ut_out)
            struct.pack_into(">I",region_sd,sd_off_in_region+0x34,bw_out)  # required
            if len(sd_template) < 0x40:
                struct.pack_into(">I",region_sd,sd_off_in_region+0x38,0)
                struct.pack_into(">I",region_sd,sd_off_in_region+0x3c,0)
        else:
            if sm['src'] != src_path:
                _key = (sm['src'], sm['node_name'], sm['sm_idx'])
                if _key in _sec_sm_mat_override:
                    mat_idx = _sec_sm_mat_override[_key]
                else:
                    mat_idx = _sec_mat_remap.get((sm['src'], mat_idx), mat_idx)
            struct.pack_into(">I",region_sd,sd_off_in_region+0x00,mat_idx)
            data=sm['data']; sd_src=sm['sd_abs']
            for w in [0x04,0x08,0x0c,0x10,0x14,0x18,0x1c]:
                v=struct.unpack_from(">I",data,sd_src+w)[0]
                struct.pack_into(">I",region_sd,sd_off_in_region+w,v)
            struct.pack_into(">I",region_sd,sd_off_in_region+0x20,bt_out if bt_out else 0)
            struct.pack_into(">I",region_sd,sd_off_in_region+0x24,vt_out if vt_out else 0)
            struct.pack_into(">I",region_sd,sd_off_in_region+0x28,wt_out if wt_out else 0)
            struct.pack_into(">I",region_sd,sd_off_in_region+0x2c,nt_out if nt_out else 0)
            struct.pack_into(">I",region_sd,sd_off_in_region+0x30,ut_out if ut_out else 0)
            struct.pack_into(">I",region_sd,sd_off_in_region+0x34,bw_out if bw_out else 0)
            for w in [0x38,0x3c]:
                v=struct.unpack_from(">I",data,sd_src+w)[0]
                struct.pack_into(">I",region_sd,sd_off_in_region+w,v)

        # ── Build node array ──────────────────────────────────────────────────────
    # Primary nodes: copy full 0xA0 record, update sub_ptr
    # Secondary new nodes: copy full 0xA0 record from sec file, update sub_ptr
    # Removed primary nodes: zero n_sub and sub_ptr

    # Map node_name → SD output offset for active SMs
    node_sd_info = {}   # node_name → (first_sd_out_abs, n_sms)
    smi=0
    for sm in all_sms:
        nn=sm['node_name']
        sd_abs=new_geom_base+smi*0x40
        if nn not in node_sd_info:
            node_sd_info[nn]=(sd_abs, 0)
        cnt=node_sd_info[nn][1]+1
        node_sd_info[nn]=(node_sd_info[nn][0], cnt)
        smi+=1

    all_orig_nodes = bytearray(orig[orig_first:orig_first+real_node_count*0xA0])
    new_node_entries = bytearray()

    for i in range(real_node_count):
        base_off=i*0xA0
        nm=all_orig_nodes[base_off:base_off+32].split(b"\x00")[0].decode("latin1","replace")
        ns=struct.unpack_from(">I",all_orig_nodes,base_off+0x98)[0]
        if nm in node_sd_info:
            sp_out, nsub_out = node_sd_info[nm]
            struct.pack_into(">I",all_orig_nodes,base_off+0x98,nsub_out)
            struct.pack_into(">I",all_orig_nodes,base_off+0x9c,sp_out)
        elif ns>0:
            struct.pack_into(">I",all_orig_nodes,base_off+0x98,0)
            struct.pack_into(">I",all_orig_nodes,base_off+0x9c,0)

    # Reuse slots: secondary mesh nodes go INTO the zeroed primary mesh slots so
    # n_nodes stays identical to the base file.  _primary_mesh_slots was computed
    # near new_node_count above; take the first _sec_reuse_count of them.
    _reuse_slots = list(_primary_mesh_slots[:_sec_reuse_count])

    for node_name, sec_path in sec_src_for.items():
        d,no,fi,nn,gs,rnc = sec_files[sec_path]
        def r32s(o): return struct.unpack_from(">I",d,o)[0] if o+4<=len(d) else 0
        entry = bytearray(0xA0)
        for i in range(rnc):
            base=fi+i*0xA0
            snm=d[base:base+32].split(b"\x00")[0].decode("latin1","replace")
            if snm==node_name:
                entry=bytearray(d[base:base+0xA0])
                break
        if node_name in node_sd_info:
            sp_out, nsub_out = node_sd_info[node_name]
            struct.pack_into(">I",entry,0x98,nsub_out)
            struct.pack_into(">I",entry,0x9c,sp_out)
        if _reuse_slots:
            # Place geometry into the primary mesh node's slot (keeps n_01_body's
            # skeleton transform; only ns and sp are overwritten).
            slot_i   = _reuse_slots.pop(0)
            base_off = slot_i * 0xA0
            struct.pack_into(">I", all_orig_nodes, base_off+0x98,
                             struct.unpack_from(">I",entry,0x98)[0])
            struct.pack_into(">I", all_orig_nodes, base_off+0x9c,
                             struct.unpack_from(">I",entry,0x9c)[0])
            # (transform bytes +0x20..+0x97 already in all_orig_nodes from primary)
        else:
            new_node_entries += entry

    # Blender-native nodes: build a node record matching wd_06_body layout:
    #   +0x2c = 2  → "skinned mesh with weight table" flag (required for animation)
    #   +0x94 = 0  → parent = trans/root node (same as wd_06_body)
    # Without +0x2c=2 the game ignores the weight table and the mesh is static.
    bl_node_names = []
    for node_name in node_groups:
        if node_name not in src_mesh_idx and node_name not in sec_src_for:
            bl_node_names.append(node_name)

    # BL-path nodes that have a primary slot to reuse; take them after sec slots.
    _bl_reuse_slots = list(
        _primary_mesh_slots[_sec_reuse_count : _sec_reuse_count + _bl_reuse_count]
    )

    for node_name in bl_node_names:
        node_flag_2c = 2
        for _sm in all_sms:
            if _sm.get('bl') and _sm.get('node_name') == node_name:
                node_flag_2c = int(_sm.get('node_flag_2c', 2))
                break
        entry = bytearray(0xA0)
        entry[0:32] = _cstr32(node_name)
        struct.pack_into(">I", entry, 0x2c, node_flag_2c)
        # +0x94 = 0: parent node = trans/root (index 0), same as wd_06_body
        struct.pack_into(">I", entry, 0x94, 0)
        # Identity 4x4 local matrix at +0x30 (big-endian f32, row-major)
        import struct as _st
        for row in range(4):
            for col in range(4):
                v = 1.0 if row==col else 0.0
                _st.pack_into(">f", entry, 0x30+row*16+col*4, v)
        if node_name in node_sd_info:
            sp_out, nsub_out = node_sd_info[node_name]
            struct.pack_into(">I",entry,0x98,nsub_out)
            struct.pack_into(">I",entry,0x9c,sp_out)
        if _bl_reuse_slots:
            # Place geometry into the primary mesh node slot, keeping its
            # original skeleton transform (+0x20..+0x97 unchanged) so the
            # mesh is correctly positioned.  Only ns, sp and the mesh flag
            # (+0x2c=2) are written — n_nodes stays identical to base file.
            slot_i   = _bl_reuse_slots.pop(0)
            base_off = slot_i * 0xA0
            struct.pack_into(">I", all_orig_nodes, base_off+0x98,
                             struct.unpack_from(">I",entry,0x98)[0])
            struct.pack_into(">I", all_orig_nodes, base_off+0x9c,
                             struct.unpack_from(">I",entry,0x9c)[0])
            struct.pack_into(">I", all_orig_nodes, base_off+0x2c, node_flag_2c)
        else:
            new_node_entries += entry

    # ── Node header ───────────────────────────────────────────────────────────
    extra_nodes = orig_n_nodes - real_node_count   # typically 1
    n_total = real_node_count + len(new_node_entries)//0xA0 + extra_nodes
    # Append zero-filled null nodes to reach n_total records.
    # DO NOT copy from the original: orig[real_node_count*0xA0...] is the
    # geometry-overlap area (e.g. CHR010's first SD data), which when read as
    # a node entry has ns=133, sp=0x4.  The game checks ns>0 and tries to
    # render 133 SDs from offset 0x4 (header) -> GX errors in Dolphin.
    # Zero bytes -> ns=0, sp=0 -> game safely skips these padding entries.
    _extra_raw = bytearray(extra_nodes * 0xA0)
    new_node_entries += _extra_raw
    struct.pack_into(">I",node_hdr_bytes,0,n_total)
    struct.pack_into(">I",node_hdr_bytes,8,node_base+0x10)

    # ── Assemble geometry section ─────────────────────────────────────────────
    geom_sec = (region_sd + region_bt + region_bi +
                region_vt + region_wt + region_infl +
                region_nrm + region_uv + region_bw)

    # ── Header ────────────────────────────────────────────────────────────────
    header=bytearray(0x30); header[0:8]=b"ZMB GC\x00\x00"
    header[8:0x18]=bytes(orig[8:0x18])
    struct.pack_into(">I",header,0x18,tex_base)
    struct.pack_into(">I",header,0x1c,mat_base)
    struct.pack_into(">I",header,0x20,node_base)

    # ── Write ─────────────────────────────────────────────────────────────────
    out=bytearray()
    out+=header; out+=tex_sec; out+=mat_sec; out+=node_hdr_bytes
    out+=all_orig_nodes; out+=new_node_entries
    out+=geom_sec

    # Texture frame lists, frame timing and UV animation edited in
    # Material Settings > Textures & Animation (untouched passes stay as is).
    from . import ui_material_passes
    out = ui_material_passes.finalize(bytes(out), orig, mesh_objects, src_path)
    with open(out_path,"wb") as fh: fh.write(out)
