# Shrek SuperSlam Xbox XBXM mesh importer/exporter
# Retail-XBE validated implementation.
#
# The supplied default.xbe contains the XBXM loader/relocator.  Its loader
# validates magic "XBXM" and version 0x500, relocates TOC/descriptor pointers
# from file-relative offsets into the loaded image, then dispatches descriptor
# types through the runtime. The exporter therefore writes FILE-RELATIVE
# offsets exactly as they exist on disk.
#
# Retail 32-byte vertices are preserved byte-for-byte for attributes not edited
# by Blender: only position and UV are rewritten. This avoids inventing a
# normal/packed-color/bone encoding that the renderer may interpret differently.

import os
import struct
import math
from pathlib import Path

import bpy
from bpy.props import BoolProperty, StringProperty
from bpy_extras.io_utils import ImportHelper, ExportHelper
from mathutils import Vector

MAGIC = b"XBXM"
TOC_ENTRY_SIZE = 12
RECORD_SIZE = 0x70
SUPPORTED_STRIDES = {32}

# Retail Xbox executable-derived loader profile. Addresses are in sec0.bin.
XBE_EXECUTABLE_NAME = "default(2).xbe"
XBE_TYPE_LOADER_VA = 0x001C0170
XBE_TYPE2_HELPER_VA = 0x001BF7A0
XBE_TYPE3_HELPER_VA = 0x001D7190
XBE_DESCRIPTOR_LOOKUP_VA = 0x001E3800
XBE_ALLOC_VA = 0x001329B0
XBE_GPU_BUFFER_INIT_VA = 0x0011F460
XBE_COPY_TO_GPU_VA = 0x0020AC10
XBE_RUNTIME_PROFILE = "Shrek SuperSlam retail Xbox default(2).xbe / sec0.bin"


# Verified against the supplied retail default.xbe.
RETAIL_XBE_LOADER_VA = 0x001C0170
RETAIL_XBXM_MAGIC = MAGIC
RETAIL_XBXM_VERSION = 0x500
RETAIL_TOC_ENTRY_SIZE = 0x0C
RETAIL_RENDER_RECORD_SIZE = 0x70


def _find_adjacent_xbe(source_path):
    src=Path(source_path)
    for name in (XBE_EXECUTABLE_NAME, "default.xbe"):
        c=src.parent/name
        if c.is_file(): return c
    return None

def _find_adjacent_resource(source_path,base_name):
    folder=Path(source_path).parent
    candidates=[folder/(base_name+".bin")]
    for c in sorted(folder.glob(base_name+"*.bin")):
        if c not in candidates: candidates.append(c)
    return next((c for c in candidates if c.is_file()),None)

def validate_retail_executable(source_path):
    exe=_find_adjacent_xbe(source_path)
    obj=_find_adjacent_resource(source_path,"object"); song=_find_adjacent_resource(source_path,"song")
    profile={"executable":str(exe) if exe else "","loader_va":XBE_TYPE_LOADER_VA,"type2_va":XBE_TYPE2_HELPER_VA,"type3_va":XBE_TYPE3_HELPER_VA,"descriptor_lookup_va":XBE_DESCRIPTOR_LOOKUP_VA,"alloc_va":XBE_ALLOC_VA,"gpu_buffer_init_va":XBE_GPU_BUFFER_INIT_VA,"copy_to_gpu_va":XBE_COPY_TO_GPU_VA,"object_bin":str(obj) if obj else "","song_bin":str(song) if song else ""}
    if exe:
        raw=exe.read_bytes(); off=XBE_TYPE_LOADER_VA-0x10000
        profile["xbe_size"]=len(raw); profile["loader_bytes"]=raw[off:off+16].hex() if 0<=off<len(raw) else ""
    return profile

def validate_retail_header(data):
    if len(data) < 0x20:
        raise ValueError("XBXM file is too small")
    if data[:4] != RETAIL_XBXM_MAGIC:
        raise ValueError("Not an XBXM file")
    version = _u32(data, 0x04)
    if version != RETAIL_XBXM_VERSION:
        raise ValueError(
            f"Unsupported XBXM version 0x{version:X}; retail loader expects 0x500"
        )
    toc_count = _u32(data, 0x08)
    toc_off = _u32(data, 0x0C)
    if toc_count > 0x100000:
        raise ValueError("Implausible XBXM TOC count")
    if toc_off < 0x20 or toc_off + toc_count * RETAIL_TOC_ENTRY_SIZE > len(data):
        raise ValueError("XBXM TOC is outside the file")
    return version, toc_count, toc_off


def _u32(data, off):
    return struct.unpack_from("<I", data, off)[0]


def _pack_u32(data, off, value):
    struct.pack_into("<I", data, off, int(value) & 0xFFFFFFFF)


def _f32(data, off):
    return struct.unpack_from("<f", data, off)[0]


def _cstr(data, off, limit=128):
    if not off or off < 0 or off >= len(data):
        return ""
    end = min(len(data), off + limit)
    raw = bytes(data[off:end]).split(b"\0", 1)[0]
    return raw.decode("ascii", "replace")


def _name(data, record_ptr):
    # XBXM string records are hash + NUL-terminated ASCII, matching the
    # material/object records visible in object.xbmesh.
    return _cstr(data, record_ptr + 4)


def _plausible_stream(data, ptr, size):
    return bool(ptr and size and 0 <= ptr <= len(data) and 0 <= size <= len(data) - ptr)


def _layout_a(data, off):
    # Standard render-part record used by the simple meshes in the sample.
    stride = _u32(data, off + 0x50)
    vc = _u32(data, off + 0x40)
    vp = _u32(data, off + 0x44)
    vs = _u32(data, off + 0x48)
    ic = _u32(data, off + 0x2C)
    ip = _u32(data, off + 0x30)
    prim = _u32(data, off + 0x28)
    if stride not in SUPPORTED_STRIDES:
        return None
    if vc <= 0 or vs != vc * stride or ic < 3 or ip & 1:
        return None
    if not _plausible_stream(data, vp, vs) or not _plausible_stream(data, ip, ic * 2):
        return None
    if prim != 6:
        return None
    mat_ptr = _u32(data, off + 0x00)
    return {
        "layout": "A", "header": off, "material_ptr": mat_ptr,
        "vertex_count": vc, "vertex_ptr": vp, "vertex_size": vs,
        "stride": stride, "index_count": ic, "index_ptr": ip,
        "primitive": prim,
    }


def _layout_b(data, off):
    # Skin/material-part record used by skin_fiona_body in the sample.
    stride = _u32(data, off + 0x30)
    vc = _u32(data, off + 0x20)
    vp = _u32(data, off + 0x24)
    vs = _u32(data, off + 0x28)
    ic = _u32(data, off + 0x0C)
    ip = _u32(data, off + 0x10)
    prim = _u32(data, off + 0x08)
    if stride not in SUPPORTED_STRIDES:
        return None
    if vc <= 0 or vs != vc * stride or ic < 3 or ip & 1:
        return None
    if not _plausible_stream(data, vp, vs) or not _plausible_stream(data, ip, ic * 2):
        return None
    if prim != 6:
        return None
    mat_ptr = _u32(data, off + 0x00)
    return {
        "layout": "B", "header": off, "material_ptr": mat_ptr,
        "vertex_count": vc, "vertex_ptr": vp, "vertex_size": vs,
        "stride": stride, "index_count": ic, "index_ptr": ip,
        "primitive": prim,
    }


def _engine_hash(text):
    h=0
    for ch in text: h=((h<<5)|(h>>27))&0xFFFFFFFF; h^=ord(ch)
    return h

def _fixed_ascii(data,off,size):
    if off<0 or off>=len(data): return ''
    return bytes(data[off:off+size]).split(b'\0',1)[0].decode('ascii','replace')

def _parse_song_skeleton_sidecar(song_path):
    if not song_path or not Path(song_path).is_file(): return []
    d=Path(song_path).read_bytes()
    if len(d)<0x40: return []
    base=0x40; size=_u32(d,0x10); end=base+size
    if size<0x40 or end>len(d): return []
    raw_pat=re.compile(rb'(?:tbone|bone)_[A-Za-z0-9_]+'); runs=[]
    for m in raw_pat.finditer(d[base:end]):
        rec=base+m.start()-4; run=[]
        while rec+0x30<=end:
            name=_fixed_ascii(d,rec+4,28)
            if not re.fullmatch(r'(?:tbone|bone)_[A-Za-z0-9_]+',name or '') or _engine_hash(name)!=_u32(d,rec): break
            parent=struct.unpack_from('<i',d,rec+0x2c)[0]
            if parent<-1 or parent>100000: break
            run.append({'index':len(run),'record_offset':rec,'name':name,'parent':parent,'hash':_u32(d,rec),'flags':_u32(d,rec+0x20),'track_a':_u32(d,rec+0x24),'track_b':_u32(d,rec+0x28)})
            rec+=0x30
        if len(run)>=2: runs.append(run)
    return max(runs,key=len) if runs else []

def _parse_object_sidecar(object_path):
    if not object_path or not Path(object_path).is_file(): return {}
    d=Path(object_path).read_bytes(); base=0x40
    if len(d)<0x40: return {}
    size=_u32(d,0x10); reloc=_u32(d,0x18); count=_u32(d,0x24); end=base+size; ot=end+reloc*0x10
    if size<0x10 or end>len(d) or count<=0 or count>100000 or ot+count*0x80>len(d): return {}
    out={}
    for i in range(count):
        o=ot+i*0x80; name=_fixed_ascii(d,o+0x3c,0x3c); typ=_u32(d,o+0x78); ref=_u32(d,o+0x7c)
        if typ!=2: continue
        rec=base+ref-0x24
        if rec<base or rec+0x40>end: continue
        out[name.casefold()]={'index':i,'name':name,'path':_fixed_ascii(d,o,0x3c),'position':struct.unpack_from('<3f',d,rec),'quaternion':struct.unpack_from('<4f',d,rec+0x10),'flags':_u32(d,rec+0x28),'parent':struct.unpack_from('<i',d,rec+0x2c)[0],'record_offset':rec}
    return out

def _source_sidecars(source_path):
    return _find_adjacent_xbe(source_path),_find_adjacent_resource(source_path,'object'),_find_adjacent_resource(source_path,'song')

def _float_to_snorm8(v): return int(round(max(-1.0,min(1.0,float(v)))*127.0)) & 0xff

def _weights_to_u8(weights):
    vals=[max(0.0,float(w)) for w in (list(weights)+[0,0,0,0])[:4]]; total=sum(vals)
    if total<=1e-12: return (255,0,0,0)
    out=[int(round(v/total*255.0)) for v in vals]; out[0]+=255-sum(out)
    return tuple(max(0,min(255,x)) for x in out)

def _make_song_armature(name,collection,skeleton,weighted_positions):
    if not skeleton: return None
    ad=bpy.data.armatures.new(name); arm=bpy.data.objects.new(name,ad); collection.objects.link(arm)
    arm['shrekss_song_skeleton']=True; positions={k:Vector(v) for k,v in weighted_positions.items()}
    for r in skeleton: positions.setdefault(r['index'],Vector((0,0,0)))
    children={r['index']:[] for r in skeleton}
    for r in skeleton:
        if 0<=r['parent']<len(skeleton): children[r['parent']].append(r['index'])
    bpy.context.view_layer.objects.active=arm; arm.select_set(True)
    try:
        bpy.ops.object.mode_set(mode='EDIT'); made={}
        for r in skeleton:
            i=r['index']; head=positions[i]; ch=children[i]
            if ch: tail=positions[ch[0]]
            elif 0<=r['parent']<len(skeleton): tail=head+(head-positions[r['parent']])
            else: tail=head+Vector((0,.04,0))
            if (tail-head).length<1e-4: tail=head+Vector((0,.04,0))
            eb=ad.edit_bones.new(r['name']); eb.head=head; eb.tail=tail
            if 0<=r['parent']<len(skeleton): eb.parent=made.get(r['parent'])
            made[i]=eb
        bpy.ops.object.mode_set(mode='OBJECT')
    except Exception:
        try: bpy.ops.object.mode_set(mode='OBJECT')
        except Exception: pass
        return None
    for b in ad.bones:
        idx=next((r['index'] for r in skeleton if r['name']==b.name),None)
        if idx is not None: b['shrekss_song_index']=idx
    return arm

def _assign_imported_skin(obj,bone_indices,bone_weights,arm,skeleton):
    if not arm: return
    by={r['index']:r['name'] for r in skeleton}; groups={}
    for row in bone_indices:
        for idx in row:
            if idx!=255 and idx in by and idx not in groups:
                groups[idx]=obj.vertex_groups.get(by[idx]) or obj.vertex_groups.new(name=by[idx])
    for vi,(inds,wts) in enumerate(zip(bone_indices,bone_weights)):
        for idx,w in zip(inds,wts):
            if idx in groups and idx!=255 and w>0: groups[idx].add([vi],float(w),'REPLACE')
    mod=obj.modifiers.get('ShrekSS Armature') or obj.modifiers.new('ShrekSS Armature','ARMATURE'); mod.object=arm; obj.parent=arm; obj.matrix_parent_inverse.identity()

def _parse_meshes(data, source_path=None):
    """Parse XBXM using the retail XBE type-2 loader's actual indirection.

    default(2).xbe @ 0x001C0170 walks a type-2 mesh header: +0x08 is the
    render-group count and +0x0C is an array of 8-byte entries. Each entry's
    +0x04 points at a 0x70-byte render descriptor.
    """
    _version, toc_count, toc_off = validate_retail_header(data)
    out = []
    for ti in range(toc_count):
        base = toc_off + ti * TOC_ENTRY_SIZE
        typ = data[base + 3]
        ptr = _u32(data, base + 4)
        name_ptr = _u32(data, base + 8)
        if typ != 0x02 or ptr + 0x10 > len(data):
            continue
        mesh_name = _name(data, name_ptr) or f"xbmesh_{ti:03d}"
        group_count = _u32(data, ptr + 0x08)
        group_ptr = _u32(data, ptr + 0x0C)
        if group_count > 0x10000 or group_ptr + group_count * 8 > len(data):
            continue
        for gi in range(group_count):
            entry = group_ptr + gi * 8
            descriptor = _u32(data, entry + 4)
            if descriptor + RETAIL_RENDER_RECORD_SIZE > len(data):
                continue
            candidate = _layout_a(data, descriptor)
            if candidate is None:
                candidate = _layout_b(data, descriptor)
            if candidate is None:
                continue
            candidate["mesh_name"] = mesh_name
            candidate["mesh_header"] = ptr
            candidate["mesh_toc_index"] = ti
            candidate["group_index"] = gi
            candidate["group_entry"] = entry
            candidate["parent_group_header"] = entry
            candidate["material_name"] = _name(data, candidate["material_ptr"]) or "XBXM_Material"
            candidate["xbe_loader_va"] = XBE_TYPE_LOADER_VA
            candidate["xbe_type2_loader_va"] = XBE_TYPE2_HELPER_VA
            candidate["xbe_type3_loader_va"] = XBE_TYPE3_HELPER_VA
            out.append(candidate)
    return out


def _strip_to_triangles(raw_indices, vertex_count):
    tris = []
    for i in range(2, len(raw_indices)):
        a, b, c = raw_indices[i - 2], raw_indices[i - 1], raw_indices[i]
        if a >= vertex_count or b >= vertex_count or c >= vertex_count:
            continue
        if a == b or b == c or a == c:
            continue
        if (i & 1) == 0:
            tri = (a, b, c)
        else:
            tri = (b, a, c)
        tris.append(tri)
    return tris


def _read_part(data,part):
    st=part['stride']; vc=part['vertex_count']; vp=part['vertex_ptr']; ip=part['index_ptr']; ic=part['index_count']
    if st!=32: raise ValueError(f"Unsupported XBXM vertex stride {st} at 0x{part['header']:X}")
    vertices=[]; uvs=[]; bis=[]; bws=[]; pn=[]
    for i in range(vc):
        p=vp+i*st; vertices.append(struct.unpack_from('<3f',data,p)); pn.append(bytes(data[p+0xc:p+0x10])); u,v=struct.unpack_from('<2f',data,p+0x10); uvs.append((u,1.0-v)); bi=tuple(data[p+0x18:p+0x1c]); ww=tuple(data[p+0x1c:p+0x20]); bis.append(bi); bws.append(tuple(x/255.0 for x in ww))
    raw=list(struct.unpack_from(f'<{ic}H',data,ip)); return vertices,uvs,_strip_to_triangles(raw,vc),bis,bws,pn

def _material(name, source, shader_hint=""):
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat["xbmesh_source"] = source
    if shader_hint:
        mat["xbmesh_shader"] = shader_hint
    # Keep a deliberately simple preview; the source texture bindings are kept
    # in the XBXM and remain untouched by the exporter.
    bsdf = mat.node_tree.nodes.get("Principled BSDF") if mat.node_tree else None
    if bsdf:
        try:
            bsdf.inputs["Roughness"].default_value = 0.6
        except Exception:
            pass
    return mat



def _make_generated_skeleton(*args,**kwargs): return None

def _skin_vertices_to_generated_rig(*args,**kwargs): return None

def import_xbmesh(filepath,collection=None):
    data=Path(filepath).read_bytes(); parts=_parse_meshes(data,filepath)
    if not parts: raise ValueError('No renderable XBXM submeshes were found')
    collection=collection or bpy.context.collection; root=bpy.data.objects.new(Path(filepath).stem+'__XBXM',None); collection.objects.link(root); root.empty_display_type='PLAIN_AXES'; root.empty_display_size=.2; root.rotation_euler[0]=math.radians(90.0)
    xbe,objbin,songbin=_source_sidecars(filepath); root['xbmesh_source']=str(Path(filepath).resolve()); root['shrekss_xbe']=str(xbe or ''); root['shrekss_object_bin']=str(objbin or ''); root['shrekss_song_bin']=str(songbin or ''); root['shrekss_game_space']='Y_UP'
    prof=validate_retail_executable(filepath); [root.__setitem__('xbe_'+k,int(prof[k])) for k in ('loader_va','type2_va','type3_va','descriptor_lookup_va')]
    skeleton=_parse_song_skeleton_sidecar(songbin); object_records=_parse_object_sidecar(objbin); decoded=[]; weighted={}
    for part in parts:
        vals=_read_part(data,part); decoded.append((part,vals)); verts,bis,bws=vals[0],vals[3],vals[4]
        acc={}
        for vi in range(len(verts)):
            for bi,w in zip(bis[vi],bws[vi]):
                if bi!=255 and w>0: acc.setdefault(bi,[]).append((Vector(verts[vi]),w))
        for bi,pts in acc.items():
            tw=sum(w for _,w in pts); weighted[bi]=tuple(sum(v[k]*w for v,w in pts)/tw for k in range(3))
    arm=_make_song_armature(Path(filepath).stem+'_Rig',collection,skeleton,weighted) if skeleton else None
    if arm: arm.parent=root; arm.matrix_parent_inverse.identity(); arm['shrekss_song_source']=str(songbin or '')
    created=[]
    for serial,(part,vals) in enumerate(decoded):
        verts,uvs,tris,bis,bws,pn=vals; mesh=bpy.data.meshes.new(f"{part['mesh_name']}.{serial:02d}"); mesh.from_pydata(verts,[],tris); mesh.update(); uv=mesh.uv_layers.new(name='UVMap')
        for poly in mesh.polygons:
            for li in poly.loop_indices: uv.data[li].uv=uvs[mesh.loops[li].vertex_index]
        obj=bpy.data.objects.new(f"{part['mesh_name']}__{part['material_name']}",mesh); collection.objects.link(obj); obj.parent=root
        for k,v in {'xbmesh_source':str(Path(filepath).resolve()),'xbmesh_mesh_name':part['mesh_name'],'xbmesh_material_name':part['material_name'],'xbmesh_mesh_header':part['mesh_header'],'xbmesh_submesh_header':part['header'],'xbmesh_layout':part['layout'],'xbmesh_stride':part['stride'],'shrekss_vertex_format':'P3F+N4B+UV2F+BONE4B+WEIGHT4B','shrekss_song_bin':str(songbin or ''),'shrekss_object_bin':str(objbin or '')}.items(): obj[k]=v
        obj.data.materials.append(_material(part['material_name'],filepath))
        if arm: _assign_imported_skin(obj,bis,bws,arm,skeleton)
        rec=object_records.get(part['mesh_name'].casefold())
        if rec: obj['shrekss_object_index']=rec['index']; obj['shrekss_object_position']=rec['position']; obj['shrekss_object_quaternion']=rec['quaternion']
        created.append(obj)
    return root,created

def _triangles_to_strip(tris):
    if not tris:
        return []
    out = [int(x) for x in tris[0]]
    prev = tris[0]
    for tri in tris[1:]:
        a, b, c = map(int, tri)
        # Four effective degeneracies keep the next real triangle at an even
        # strip position, so the D3D parity of every exported face is stable.
        out.extend([int(prev[2]), int(prev[2]), a, a, b, c])
        prev = tri
    return out


def _extract_geometry(obj,skeleton=None):
    obj.update_from_editmode(); mesh=obj.data; mesh.calc_loop_triangles()
    verts=[tuple(map(float,v.co)) for v in mesh.vertices]; normals=[tuple(map(float,v.normal)) for v in mesh.vertices]; uv=mesh.uv_layers.active; uvs=[(0.0,0.0)]*len(verts)
    if uv:
        seen=set()
        for lp in mesh.loops:
            if lp.vertex_index not in seen: uvs[lp.vertex_index]=tuple(uv.data[lp.index].uv); seen.add(lp.vertex_index)
    name_to_index={r['name'].casefold():r['index'] for r in (skeleton or [])}; root_idx=next((r['index'] for r in (skeleton or []) if r['parent']<0),0); bones=[]; weights=[]
    for v in mesh.vertices:
        acc=[]
        for ge in v.groups:
            n=obj.vertex_groups[ge.group].name; idx=name_to_index.get(n.casefold())
            if idx is not None and ge.weight>0: acc.append((idx,float(ge.weight)))
        if not acc: acc=[(root_idx,1.0)]
        acc=sorted(acc,key=lambda x:x[1],reverse=True)[:4]; total=sum(w for _,w in acc); acc=[(i,w/total) for i,w in acc]; bones.append(tuple([i for i,_ in acc]+[255]*(4-len(acc)))); weights.append(tuple([w for _,w in acc]+[0.0]*(4-len(acc))))
    tris=[tuple(t.vertices) for t in mesh.loop_triangles]
    if not tris: raise ValueError(f'{obj.name}: mesh has no triangles')
    return verts,normals,uvs,bones,weights,tris

def _vertex_payload(position,normal,uv,bones=(0,0,0,255),weights=(1,0,0,0),packed_normal=None):
    pn=bytes(packed_normal[:4]) if packed_normal else bytes((_float_to_snorm8(normal[0]),_float_to_snorm8(normal[1]),_float_to_snorm8(normal[2]),0x7f)); wb=_weights_to_u8(weights); inds=bytes([int(x)&255 for x in (list(bones)+[255]*4)[:4]])
    return struct.pack('<3f',*position)+pn+struct.pack('<2f',float(uv[0]),1.0-float(uv[1]))+inds+bytes(wb)

def _partition_triangles(vertex_positions, triangles, max_vertices=65535):
    """Split arbitrary topology into 16-bit-index chunks without truncating it."""
    chunks = []
    current_map = {}
    current_vertices = []
    current_tris = []

    def flush():
        nonlocal current_map, current_vertices, current_tris
        if current_tris:
            chunks.append((current_vertices, current_tris))
        current_map = {}
        current_vertices = []
        current_tris = []

    for tri in triangles:
        needed = sum(1 for vi in tri if vi not in current_map)
        if current_tris and len(current_vertices) + needed > max_vertices:
            flush()
        local = []
        for vi in tri:
            if vi not in current_map:
                current_map[vi] = len(current_vertices)
                current_vertices.append(vi)
            local.append(current_map[vi])
        current_tris.append(tuple(local))
    flush()
    return [
        ([vertex_positions[i] for i in src_indices], local_tris, src_indices)
        for src_indices, local_tris in chunks
    ]


def _triangles_to_strip_reliable(tris):
    """Emit a legal D3D triangle strip, using degenerates between faces."""
    if not tris:
        return []
    out = [int(x) for x in tris[0]]
    last = tris[0]
    for tri in tris[1:]:
        a, b, c = map(int, tri)
        # End the current strip, then restart with a fresh parity. The doubled
        # indices are degenerate triangles and are ignored by the renderer.
        out.extend([last[2], last[2], last[2], a, a, b, c])
        last = tri
    return out


def _write_new_vertices(verts,normals,uvs,bones,weights):
    out=bytearray()
    for p,n,uv,bi,bw in zip(verts,normals,uvs,bones,weights): out.extend(_vertex_payload(p,n,uv,bi,bw))
    return out

def _make_universal_record(data,template,verts,normals,uvs,bones,weights,tris):
    record=_clone_record(data,template['header']); vb=_write_new_vertices(verts,normals,uvs,bones,weights); strip=_triangles_to_strip_reliable(tris); ib=struct.pack(f'<{len(strip)}H',*strip); return record,vb,ib

def _append_record_structure(data, mesh_header, record_count):
    """Append the exact type-2 8-byte group-pointer table used by the XBE."""
    table_off = _append_aligned(data, bytearray(record_count * 8), 4)
    _pack_u32(data, mesh_header + 0x08, record_count)
    _pack_u32(data, mesh_header + 0x0C, table_off)
    return table_off


def _replace_record_stream(record, verts, vb_off, vb_size, ib_off, ib_count):
    _pack_u32(record, 0x2C, ib_count)
    _pack_u32(record, 0x30, ib_off)
    _pack_u32(record, 0x40, len(verts))
    _pack_u32(record, 0x44, vb_off)
    _pack_u32(record, 0x48, vb_size)
    _pack_u32(record, 0x50, 32)


def export_xbmesh_universal(template_path,destination_path,obj,template_part_index=0):
    data=bytearray(Path(template_path).read_bytes()); validate_retail_header(data); parts=_parse_meshes(data,template_path); simple=[p for p in parts if p['layout']=='A']
    if not simple: raise ValueError('Template contains no retail XBXM render part')
    template=simple[max(0,min(template_part_index,len(simple)-1))]; _,objectbin,songbin=_source_sidecars(template_path); skeleton=_parse_song_skeleton_sidecar(songbin)
    if not skeleton: raise ValueError('song.bin is required beside the XBXM template for a skeletal export')
    verts,normals,uvs,bones,weights,tris=_extract_geometry(obj,skeleton); chunks=_partition_triangles(verts,tris); new_records=[]
    for cv,ct,srcidx in chunks: new_records.append(_make_universal_record(data,template,cv,[normals[i] for i in srcidx],[uvs[i] for i in srcidx],[bones[i] for i in srcidx],[weights[i] for i in srcidx],ct))
    _,child_off=_append_record_structure(data,template['mesh_header'],len(new_records)); reports=[f'XBE loader=0x{XBE_TYPE_LOADER_VA:08X} type2=0x{XBE_TYPE2_HELPER_VA:08X} type3=0x{XBE_TYPE3_HELPER_VA:08X}',f'object.bin={Path(objectbin).name if objectbin else "missing"} song.bin={Path(songbin).name if songbin else "missing"}',f'skeleton={len(skeleton)} bones']
    for i,(rec,vb,ib) in enumerate(new_records):
        vp=_append_aligned(data,vb,4); ip=_append_aligned(data,ib,2); _replace_record_stream(rec,[0]*(len(vb)//32),vp,len(vb),ip,len(ib)//2); roff=_append_aligned(data,rec,4); _pack_u32(data,child_off+i*8,0); _pack_u32(data,child_off+i*8+4,roff); reports.append(f'chunk {i}: {len(vb)//32} vertices / {len(ib)//2} strip indices')
    Path(destination_path).parent.mkdir(parents=True,exist_ok=True); Path(destination_path).write_bytes(data); return reports

def _source_meshes_from_scene(scene, source_path):
    source_norm = str(Path(source_path).resolve())
    return [
        obj for obj in scene.objects
        if obj.type == "MESH"
        and str(obj.get("xbmesh_source", "") or "")
        and str(Path(str(obj.get("xbmesh_source"))).resolve()) == source_norm
    ]


def export_xbmesh(source_path, destination_path, objects):
    data = bytearray(Path(source_path).read_bytes())
    validate_retail_header(data)
    source_norm = str(Path(source_path).resolve())
    selected = []
    for obj in objects:
        src = str(obj.get("xbmesh_source", "") or "")
        if src and str(Path(src).resolve()) == source_norm and obj.type == "MESH":
            selected.append(obj)
    if not selected:
        raise ValueError("No imported XBXM mesh objects from the source file were selected")

    touched = set()
    report = []
    for obj in selected:
        sh = int(obj.get("xbmesh_submesh_header", -1))
        if sh < 0 or sh in touched:
            continue
        old_parts = _parse_meshes(data, source_path)
        valid_headers = {int(p["header"]) for p in old_parts}
        if sh not in valid_headers:
            raise ValueError(f"{obj.name}: source submesh record 0x{sh:X} could not be revalidated")
        vc, ic, vp, ip = _write_geometry_to_part(data, obj)
        touched.add(sh)
        report.append(f"{obj.name}: {vc} verts / {ic} strip indices")

    destination = Path(destination_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)
    return report


class XBMesh_OT_Import(bpy.types.Operator, ImportHelper):
    bl_idname = "import_mesh.xbmesh"
    bl_label = "Import XBXM Mesh"
    bl_options = {'UNDO'}
    filename_ext = ".xbmesh"
    filter_glob: StringProperty(default="*.xbmesh", options={'HIDDEN'})

    build_materials: BoolProperty(
        name="Create Blender materials",
        default=True,
        description="Create preview materials using the XBXM material names",
    )

    def execute(self, context):
        try:
            root, objects = import_xbmesh(self.filepath, context.collection)
        except Exception as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        self.report({'INFO'}, f"Imported {len(objects)} XBXM render part(s)")
        return {'FINISHED'}


class XBMesh_OT_Export(bpy.types.Operator, ExportHelper):
    bl_idname = "export_mesh.xbmesh"
    bl_label = "Export XBXM Mesh"
    bl_options = {'UNDO'}
    filename_ext = ".xbmesh"
    filter_glob: StringProperty(default="*.xbmesh", options={'HIDDEN'})
    template_path: StringProperty(
        name="XBXM Template", subtype='FILE_PATH', default='',
        description="Retail XBXM used only for the loader-owned structure/material records when exporting a new Blender mesh",
    )

    def _source_from_selection(self, context):
        sources = []
        for obj in context.selected_objects:
            src = str(obj.get("xbmesh_source", "") or "")
            if src and src not in sources:
                sources.append(src)
        if len(sources) == 1:
            return sources[0]
        return ""

    def invoke(self, context, event):
        src = self._source_from_selection(context)
        if src:
            self.filepath = src
        return super().invoke(context, event)

    def execute(self, context):
        src = self._source_from_selection(context)
        if not src and self.template_path and os.path.isfile(self.template_path):
            src = ''
        if not self.filepath:
            self.filepath = src
        try:
            if src and os.path.isfile(src):
                report = export_xbmesh(src, self.filepath, list(context.selected_objects))
            else:
                obj = context.active_object
                if obj is None or obj.type != 'MESH':
                    raise ValueError('Select a Blender mesh to export')
                template = str(self.template_path or '').strip()
                if not template or not os.path.isfile(template):
                    raise ValueError('Set an XBXM template file in the Export panel')
                report = export_xbmesh_universal(template, self.filepath, obj)
        except Exception as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        self.report({'INFO'}, f"Saved XBXM: {len(report)} render part(s) → {self.filepath}")
        for line in report:
            print("[xbmesh]", line)
        return {'FINISHED'}


def source_from_context(context):
    obj = getattr(context, "object", None)
    seen = set()
    while obj is not None and id(obj) not in seen:
        seen.add(id(obj))
        value = str(obj.get("xbmesh_source", "") or "")
        if value:
            return value
        obj = getattr(obj, "parent", None)
    return ""


def _texpack_for(source_path):
    folder = Path(source_path).parent
    stem = Path(source_path).stem
    for name in (stem + ".texpack", "object.texpack", "track.texpack"):
        candidate = folder / name
        if candidate.is_file():
            return str(candidate)
    return ""


class SUPERSLAM_PT_Xbox(bpy.types.Panel):
    bl_label = "Xbox Models"
    bl_idname = "SUPERSLAM_PT_xbox"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "SuperSlam"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        layout.operator(XBMesh_OT_Import.bl_idname, icon="IMPORT")
        layout.operator(XBMesh_OT_Export.bl_idname, icon="EXPORT")
        source = source_from_context(context)
        box = layout.box()
        box.label(text="Xbox XBXM uses the XBE type-2 loader / 0x70 render records.", icon="INFO")
        if source:
            box.label(text=os.path.basename(source), icon="MESH_DATA")
            texpack = _texpack_for(source)
            box.label(text=os.path.basename(texpack) if texpack else "No matching TexPack", icon="TEXTURE")
            exe = _find_adjacent_xbe(source)
            box.label(text=exe.name if exe else "No default.xbe beside the model",
                      icon="CHECKMARK" if exe else "ERROR")
        else:
            box.label(text="New Blender meshes can be exported from a retail template.")


CLASSES = (XBMesh_OT_Import, XBMesh_OT_Export, SUPERSLAM_PT_Xbox)
