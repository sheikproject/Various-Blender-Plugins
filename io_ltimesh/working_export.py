# ============================================================
#  io_ltimesh – Blender Import / Export  v2.96.0
#
#  Root causes addressed
#  ──────────────────────
#  NORMALS: Now uses normals_split_custom_set_vertex (per-vertex,
#    Blender 3.5+/4.x) as the primary path so stale-after-update()
#    issues on Blender 4.x are avoided.  Falls back to the per-loop
#    normals_split_custom_set path on older builds.
#
#  SPIKES (v2.2): Both underlying bugs are fixed —
#    (1) UV for stride-64 meshes is embedded at byte offset 24 in
#        each vertex, not in a separate block.
#    (2) Per-vertex blend weights are at byte offset 48–63 (4 floats,
#        always summing to 1.0). Old code used hardcoded 1.0/0.5.
#
#  BONES (v2.2): Local → global remap table applied correctly.
#    Now (v2.3): weighted centroid (by blend weight) is used so
#    bone head positions land much closer to the actual joint.
#
#  PARENTING (v2.3): Skinned meshes are now properly parented to
#    the armature object. The mesh no longer carries its own 90°
#    X rotation – it inherits it from the armature parent instead,
#    preventing the previous double-rotation.
#
#  TEXTURE SLOTS (v2.3): Material descriptors now read 8 texture
#    slots (instead of 4) to support the "fiona.ltimesh" format.
#
#  Stride table:  24 / 32 / 36 / 64  (all confirmed)
# ============================================================

bl_info = {
    "name":        "LTIM Mesh (.ltimesh)",
    "author":      "RE from Model Researcher v2.8",
    "version":     (2, 96, 0),
    "blender":     (3, 0, 0),
    "location":    "View3D > Sidebar > LTIM",
    "description": "Import/export .ltimesh – correct normals + skeleton",
    "category":    "Import-Export",
}

import bpy, bmesh, struct, os, math, re, json
from collections import defaultdict
from bpy.props import StringProperty, BoolProperty
from bpy_extras.io_utils import ImportHelper, ExportHelper


# ════════════════════════════════════════════════════════════════════
_STRIDE = {24:(16,None), 32:(24,12), 36:(28,12), 56:(None,12), 64:(24,12)}
_TEX_SLOT_COUNT = 8
_TEX_SLOT_LABELS = tuple(f"slot {i}" for i in range(_TEX_SLOT_COUNT))
_BONE_IDX_OFFS = [32, 36, 40, 44]
_SKIN_STRIDES = {56, 64}
_ROT = math.radians(90.0)   # game Y-up → Blender Z-up
_BONE_NAME_RE = re.compile(r'(?:^bone_|_b)(\d+)$')

def _bone_idx_offs_for_stride(st):
    return [24, 28, 32, 36] if st == 56 else _BONE_IDX_OFFS

def _bone_weight_off_for_stride(st):
    return 40 if st == 56 else 48

def _tex_slot_label(shader_name, slot):
    shader=str(shader_name or '').lower()
    if shader == 'shrekskin':
        if slot == 0:
            return 'diffuse'
        if 1 <= slot <= 3:
            return f'recolor {slot}'
        if 4 <= slot <= 7:
            return f'reflection {slot-4}'
    if shader == 'shrek_specular':
        return 'diffuse' if slot == 0 else 'specular' if slot == 1 else f'slot {slot}'
    return f'slot {slot}'


# ════════════════════════════════════════════════════════════════════
#  BINARY
# ════════════════════════════════════════════════════════════════════

def _u32(d,o): return struct.unpack_from('<I',d,o)[0]
def _f32(d,o): return struct.unpack_from('<f',d,o)[0]

def _cstr(d,o,lim=128):
    try:
        b=bytes(d) if isinstance(d,bytearray) else d
        e=b.index(b'\x00',o,o+lim)
        return b[o:e].decode('ascii',errors='replace')
    except: return ''

def _name(d,o): return _cstr(d,o+4)

def _sentinel(d,o):
    for i in range(4,0x100,4):
        if _u32(d,o+i)==0x00080000: return o+i
    return None


# ════════════════════════════════════════════════════════════════════
#  STRIP DECODER  (spike filter built-in)
# ════════════════════════════════════════════════════════════════════

def _strip(raw, vc, verts, th, normals=None):
    """TStrip → tris with auto-detected parity convention.

    Two bugs in the original decoder caused ~50–70% of triangles to have
    inverted face normals (appearing dark in Blender):

      1. After a restart (a == b), parity must be set to 1, not 0.
         The game's exporter emits an odd number of degenerate vertices
         at each sub-strip boundary so the first real triangle of the new
         sub-strip needs the SWAP (b,a,c) convention, not the no-swap one.

      2. Degenerate windows (b == c or a == c) still advance the parity
         counter in the game's strip pipeline; the old code left it frozen.

    Both settings are auto-detected per submesh by scoring each candidate
    decoder (restart_pos ∈ {0,1}, degen_advances ∈ {False,True}) against
    the stored vertex normals: whichever setting produces more face normals
    that agree (positive dot) with the stored smooth normals is used.
    Falls back to (0, False) when no stored normals are available.
    """
    def _score(restart_pos, degen_adv):
        ok = 0; pos = 0; i = 1
        while i < len(raw) - 1:
            a, b, c = raw[i-1], raw[i], raw[i+1]
            if a == b:
                pos = restart_pos; i += 1; continue
            if b == c or a == c:
                if degen_adv: pos += 1
                i += 1; continue
            if a >= vc or b >= vc or c >= vc: i += 1; continue
            t = (a, b, c) if pos % 2 == 0 else (b, a, c)
            va, vb, vc_ = verts[t[0]], verts[t[1]], verts[t[2]]
            e1 = (vb[0]-va[0], vb[1]-va[1], vb[2]-va[2])
            e2 = (vc_[0]-va[0], vc_[1]-va[1], vc_[2]-va[2])
            nx = e1[1]*e2[2] - e1[2]*e2[1]
            ny = e1[2]*e2[0] - e1[0]*e2[2]
            nz = e1[0]*e2[1] - e1[1]*e2[0]
            if nx*nx + ny*ny + nz*nz < 1e-12: pos += 1; i += 1; continue
            sx = normals[t[0]][0]+normals[t[1]][0]+normals[t[2]][0]
            sy = normals[t[0]][1]+normals[t[1]][1]+normals[t[2]][1]
            sz = normals[t[0]][2]+normals[t[1]][2]+normals[t[2]][2]
            if nx*sx + ny*sy + nz*sz > 0: ok += 1
            pos += 1; i += 1
        return ok

    if normals is not None:
        modes=[(0,False),(0,True),(1,False),(1,True)]
        restart_pos, degen_adv=max(modes, key=lambda m:_score(*m))
    else:
        restart_pos, degen_adv = 0, False

    tris = []; pos = 0; i = 1
    while i < len(raw) - 1:
        a, b, c = raw[i-1], raw[i], raw[i+1]
        if a == b:
            pos = restart_pos; i += 1; continue
        if b == c or a == c:
            if degen_adv: pos += 1
            i += 1; continue
        if a >= vc or b >= vc or c >= vc: i += 1; continue
        t = (a, b, c) if pos % 2 == 0 else (b, a, c)
        if max(math.sqrt(sum((verts[p][k]-verts[q][k])**2 for k in range(3)))
               for p, q in ((t[0],t[1]), (t[1],t[2]), (t[0],t[2]))) <= th:
            tris.append(t)
        pos += 1; i += 1

    # ── Per-triangle winding correction ──────────────────────────────
    # After the global-parity decode, some triangles may still have
    # inverted winding (especially on highly-curved or concave surfaces
    # where neither global parity setting gave a clear winner).
    # Check each triangle independently: if its face normal disagrees
    # with the average stored vertex normal, swap two vertices to flip it.
    # Correctly-wound triangles on concave surfaces are safe because
    # their stored normals also point "inward", giving a positive dot
    # product with the inward-facing face normal → no spurious flip.
    if normals is not None:
        out = []
        for t in tris:
            va,vb,vc_ = verts[t[0]],verts[t[1]],verts[t[2]]
            e1=(vb[0]-va[0],vb[1]-va[1],vb[2]-va[2])
            e2=(vc_[0]-va[0],vc_[1]-va[1],vc_[2]-va[2])
            nx=e1[1]*e2[2]-e1[2]*e2[1]
            ny=e1[2]*e2[0]-e1[0]*e2[2]
            nz=e1[0]*e2[1]-e1[1]*e2[0]
            if nx*nx+ny*ny+nz*nz < 1e-12:
                out.append(t); continue
            sn=(normals[t[0]][0]+normals[t[1]][0]+normals[t[2]][0],
                normals[t[0]][1]+normals[t[1]][1]+normals[t[2]][1],
                normals[t[0]][2]+normals[t[1]][2]+normals[t[2]][2])
            if nx*sn[0]+ny*sn[1]+nz*sn[2] < 0:
                out.append((t[0],t[2],t[1]))   # face normal was inverted — flip
            else:
                out.append(t)
        return out
    return tris


# ════════════════════════════════════════════════════════════════════
#  BONE DATA  (model-specific, from vertex assignments)
# ════════════════════════════════════════════════════════════════════

def _parse_bin(bin_path):
    """Read .bin attachment file → {mesh_name_lower: (x,y,z)}.

    The .bin stores world-space attachment positions for each mesh object
    in the scene.  Records are 0x40 bytes each starting at file offset
    0x0030; the position (3 LE floats) sits at record + 0x20.
    The name table at 0x0210 holds null-terminated ASCII names padded to
    16-byte boundaries (names longer than 15 chars span two slots).
    """
    try:
        with open(bin_path,'rb') as f: raw=f.read()
        # Read names sequentially: null-terminated, padded to next 16-byte boundary
        names=[]; ptr=0x0210
        while len(names)<16 and ptr<len(raw):
            j=ptr
            while j<len(raw) and raw[j]!=0: j+=1
            name=raw[ptr:j].decode('ascii','replace').strip()
            if not name: break              # empty slot = end of table
            names.append(name)
            ptr=(j+1+15)&~15              # skip null, align to 16
        out={}
        for idx,name in enumerate(names):
            pos_off=0x0030+idx*0x40+0x20
            if pos_off+12>len(raw): break
            x,y,z=struct.unpack_from('<3f',raw,pos_off)
            out[name.lower()]=(x,y,z)
        return out
    except Exception as exc:
        print(f"[ltimesh] .bin read failed: {exc}")
        return {}

def _parse_song_skeleton(song_path, limit=None):
    """Read skeleton names and parent indices from the matching song.bin.

    Records are 0x30 bytes.  Some models store an animation/control record
    before the actual mesh skeleton, while others append it after the mesh
    skeleton.  The parent field is a song.bin record index, so infer the
    contiguous record window that maps to the LTIM matrix table first.
    """
    try:
        with open(song_path,'rb') as f: raw=f.read()
        matches=[m.start() for m in re.finditer(rb'bone_[A-Za-z0-9_]+', raw)
                 if not m.group(0).startswith(b'bonegroup')]
        if not matches:
            return {}, {}
        start=min(matches)-4
        records=[]
        rec=start
        while rec+0x30 <= len(raw):
            nb=raw[rec+4:rec+28].split(b'\x00',1)[0]
            if b'bone_' not in nb:
                break
            name=nb.decode('ascii','replace')
            par=struct.unpack_from('<i',raw,rec+0x2C)[0]
            records.append((name,par))
            rec += 0x30

        if limit is None or limit <= 0:
            limit=len(records)
        if len(records) < limit:
            return {}, {}

        def score_window(start_idx):
            window=records[start_idx:start_idx+limit]
            rec_to_g={start_idx+i:i for i in range(limit)}
            score=0
            if 'root' in window[0][0].lower():
                score += 100
            for i,(name,par_rec) in enumerate(window):
                low=name.lower()
                if 'trajectory' in low:
                    score -= 50
                if par_rec < 0:
                    score += 5 if i == 0 else -3
                elif par_rec in rec_to_g:
                    score += 3 if rec_to_g[par_rec] < i else 1
                else:
                    score -= 5
            return score

        best_start=max(range(0,len(records)-limit+1), key=score_window)
        rec_to_g={best_start+i:i for i in range(limit)}
        names={}; parents={}
        for gi,(name,par_rec) in enumerate(records[best_start:best_start+limit]):
            names[gi]=name
            parents[gi]=rec_to_g.get(par_rec) if par_rec >= 0 else None
        return names, parents
    except Exception as exc:
        print(f"[ltimesh] song.bin skeleton read failed: {exc}")
        return {}, {}


def _get_remap(sm, vi):
    """Return the local→global remap list for vertex vi.
    Multi-batch submeshes have one remap per batch of vertices; single-batch
    submeshes expose one remap via bone_remap.
    """
    if sm.bone_batches:
        for s, e, br in sm.bone_batches:
            if s <= vi < e:
                return br
    return sm.bone_remap

def _read_bone_remap(data, ptr, count):
    """Read count uint16 bone indices packed two per little-endian uint32."""
    if not ptr or count <= 0:
        return None
    n_entries = (count + 1) // 2
    if ptr + n_entries * 4 > len(data):
        return None
    out = []
    for k in range(n_entries):
        v = _u32(data, ptr + k * 4)
        out.append(v & 0xFFFF)
        if len(out) < count:
            out.append((v >> 16) & 0xFFFF)
    return out


def _bone_data(submeshes, bin_positions=None, global_bone_pos=None, skeleton_meta=None):
    """Derive (centroids, parents, bone_names) for building the armature.

    Fast path (global_bone_pos available):
      - Bones WITH vertex assignments → weighted centroid from vertex data
        (gives correct visual position for weight-painting; matrix row-3 can
        be misleading when a low-index bone like bone_00 controls sleeve
        geometry far from its nominal joint location).
      - Bones WITHOUT vertex assignments → matrix row-3 position from
        global_bone_pos (arm / leg / finger bones not weighted in this mesh).
      All bones share one '__rig__' namespace so every mesh object's vertex
      groups resolve to the same armature.

    Fallback (no matrix table): per-mesh-group centroids from vertex data.
    """
    # ── Fast path ────────────────────────────────────────────────────────
    if global_bone_pos:
        # The bind-pose matrix table already contains anatomically correct
        # world-space positions for every bone in the skeleton.  All the
        # vertex-centroid overriding we tried earlier was moving correct
        # matrix positions to wrong places (e.g. the left-knee bone at
        # Y=0.69 being pulled to Y=1.0 because skirt vertices weighted to
        # it happen to sit higher up the leg).
        # Just use the matrix positions directly and run Prim's MST.
        centroids = dict(global_bone_pos)   # gi → (tx, ty, tz)

        skel_names, skel_parents = skeleton_meta or ({}, {})

        # Short prefix from first submesh mesh_name
        short = 'bone'
        for sm in submeshes:
            s = sm.mesh_name.replace('skin_','').replace('ngl_','')
            s = s.replace('fiona_','').replace('shrekskin_','')[:6]
            if s: short = s; break

        sorted_gi = sorted(centroids.keys())
        if skel_parents:
            parents = {}
            for b in sorted_gi:
                p = skel_parents.get(b)
                parents[b] = p if p in centroids and p != b else None
        else:
            # Fallback only: each bone's parent = nearest bone with a lower index.
            parents = {sorted_gi[0]: None}
            for idx, b in enumerate(sorted_gi[1:], 1):
                prev = sorted_gi[:idx]
                parents[b] = min(prev, key=lambda p: math.dist(centroids[b], centroids[p]))

        M = '__rig__'
        all_c = {(M, gi): pos for gi, pos in centroids.items()}
        all_p = {(M, gi): (M, par) if par is not None else None
                 for gi, par in parents.items()}
        all_n = {(M, gi): skel_names.get(gi, f"{short}_b{gi:02d}") for gi in centroids}
        return all_c, all_p, all_n

    # ── Fallback: derive from vertex data ───────────────────────────────
    groups={}
    for sm in submeshes:
        if sm.bone_indices:
            groups.setdefault(sm.mesh_name,[]).append(sm)

    all_centroids={}; all_parents={}; all_names={}

    for mname,group in groups.items():
        short=mname.replace('skin_','').replace('ngl_','')
        short=short.replace('fiona_','').replace('shrekskin_','')[:8]

        excl={}; weighted={}; dom_wt={}

        for sm in group:
            bw=sm.bone_weights
            for vi,bt in enumerate(sm.bone_indices):
                remap=_get_remap(sm,vi)
                active_local=[b for b in bt if b!=255]
                if not active_local: continue
                active=[remap[b] if (remap and b<len(remap)) else b for b in active_local]
                x,y,z=sm.verts[vi]
                for k,gb in enumerate(active):
                    w=(bw[vi][k] if bw else 1.0)
                    weighted.setdefault(gb,[]).append((x,y,z,w))
                    dom_wt[gb]=dom_wt.get(gb,0.0)+w
                if len(active)==1:
                    excl.setdefault(active[0],[]).append((x,y,z))

        if not weighted: continue

        centroids={}
        for b,pts in excl.items():
            n=len(pts)
            centroids[b]=(sum(p[0] for p in pts)/n,
                          sum(p[1] for p in pts)/n,
                          sum(p[2] for p in pts)/n)
        for b,pts in weighted.items():
            if b in centroids: continue
            tw=sum(w for _,_,_,w in pts)
            if tw>0:
                centroids[b]=(sum(x*w for x,y,z,w in pts)/tw,
                              sum(y*w for x,y,z,w in pts)/tw,
                              sum(z*w for x,y,z,w in pts)/tw)
            else:
                n=len(pts)
                centroids[b]=(sum(x for x,y,z,_ in pts)/n,
                              sum(y for x,y,z,_ in pts)/n,
                              sum(z for x,y,z,_ in pts)/n)

        # Snap dominant bone to .bin attachment position when available
        if bin_positions and dom_wt:
            pos=bin_positions.get(mname.lower())
            if pos:
                dom_b=max(dom_wt,key=dom_wt.get)
                centroids[dom_b]=pos

        # Override ALL centroids with exact bind-pose positions from the
        # mesh descriptor's 4×4 matrix table (highest priority).
        if global_bone_pos:
            for b in list(centroids):
                if b in global_bone_pos:
                    centroids[b]=global_bone_pos[b]

        # ── Hierarchy via Prim's MST on Euclidean distance ──────────────
        # With correct bind-pose positions now available, nearest-neighbor
        # distance gives the right anatomical parent-child chain far more
        # reliably than the old co-assignment BFS (which produced long
        # diagonal connections between distant bones).
        # Prim's: repeatedly attach the unparented bone closest to any
        # already-added bone.  O(n²) but n ≤ 119 so it's instant.
        root=min(centroids,key=lambda b:centroids[b][1])
        parents={root:None}
        added={root}; remaining=set(centroids.keys())-{root}
        while remaining:
            best_b=best_p=None; best_d=1e18
            for b in remaining:
                pb=min(added,key=lambda p:math.dist(centroids[b],centroids[p]))
                d=math.dist(centroids[b],centroids[pb])
                if d<best_d: best_d=d; best_b=b; best_p=pb
            parents[best_b]=best_p
            added.add(best_b); remaining.remove(best_b)

        for b,pos in centroids.items():
            all_centroids[(mname,b)]=pos
        for b,par in parents.items():
            all_parents[(mname,b)]=(mname,par) if par is not None else None
        for b in centroids:
            all_names[(mname,b)]=f"{short}_b{b:02d}"

    return all_centroids, all_parents, all_names


# ════════════════════════════════════════════════════════════════════
#  ARMATURE
# ════════════════════════════════════════════════════════════════════

def _make_armature(name, col, context, centroids, parents, bone_names):
    arm_data=bpy.data.armatures.new(name)
    arm_obj=bpy.data.objects.new(name,arm_data)
    arm_obj.rotation_euler[0]=_ROT
    col.objects.link(arm_obj)

    prev=context.view_layer.objects.active
    context.view_layer.objects.active=arm_obj
    arm_obj.select_set(True)
    try:
        bpy.ops.object.mode_set(mode='EDIT')
    except Exception as e:
        print(f"[ltimesh] armature edit mode failed: {e}")
        col.objects.unlink(arm_obj)
        bpy.data.objects.remove(arm_obj)
        bpy.data.armatures.remove(arm_data)
        context.view_layer.objects.active=prev
        return None

    eb=arm_data.edit_bones; bmap={}
    children=defaultdict(list)
    for b,p in parents.items():
        if p is not None: children[p].append(b)

    for b,head in centroids.items():
        fb=f"{b[0][:6]}_b{b[1]:02d}" if isinstance(b,tuple) else f"bone_{b:02d}"
        e=eb.new(bone_names.get(b,fb))
        e.head=head
        ch=children.get(b,[])
        if ch:
            ch_h=[centroids[c] for c in ch]
            tx=sum(h[0] for h in ch_h)/len(ch_h)
            ty=sum(h[1] for h in ch_h)/len(ch_h)
            tz=sum(h[2] for h in ch_h)/len(ch_h)
            e.tail=(tx,ty,tz)
            if math.dist(e.head,e.tail)<0.001:
                e.tail=(head[0],head[1]+0.05,head[2])
        else:
            p=parents.get(b)
            if p is not None and p in centroids:
                ph=centroids[p]
                dx,dy,dz=head[0]-ph[0],head[1]-ph[1],head[2]-ph[2]
                L=math.sqrt(dx*dx+dy*dy+dz*dz) or 0.05
                e.tail=(head[0]+dx*0.07/L,head[1]+dy*0.07/L,head[2]+dz*0.07/L)
            else:
                e.tail=(head[0],head[1]+0.07,head[2])
        bmap[b]=e

    for b,p in parents.items():
        if p is not None and p in bmap:
            bmap[b].parent=bmap[p]

    bpy.ops.object.mode_set(mode='OBJECT')
    context.view_layer.objects.active=prev
    arm_data.pose_position='REST'
    return arm_obj


# ════════════════════════════════════════════════════════════════════
#  PARSER
# ════════════════════════════════════════════════════════════════════

def _read_bone_positions(data, do):
    """Extract world-space bone positions from the bind-pose matrix table.

    At mesh-descriptor + 0x10: global bone count N
    At mesh-descriptor + 0x14: pointer to N × 64-byte row-major 4×4 matrices
    The world-space translation sits in row 3 of each matrix (bytes 48–59).

    Returns {global_bone_idx: (tx, ty, tz)}.
    """
    n   = _u32(data, do+0x10)
    ptr = _u32(data, do+0x14)
    if n == 0 or ptr + n*64 > len(data): return {}
    out = {}
    for i in range(n):
        off = ptr + i*64 + 48          # row 3 starts at byte 48
        out[i] = (_f32(data, off),
                  _f32(data, off+4),
                  _f32(data, off+8))
    return out


class Submesh:
    __slots__=('mesh_name','mat_name','shader_name','tex_names',
               'verts','normals','uvs','tris','bone_indices',
               'bone_weights','bone_remap','bone_batches',
               'stride','extra_bytes',
               '_vert_off','_vert_count','_uv_off',
               '_header','_add_ptr','_add_count')
    def __init__(self,**kw):
        for k,v in kw.items(): setattr(self,k,v)
    @property
    def tex_name(self): return self.tex_names[0] if self.tex_names else self.mat_name


def _texture_record_name(d,p):
    if not p or p+8>=len(d):
        return ''
    n=_name(d,p)
    if not n or len(n) < 2 or len(n) > 40:
        return ''
    if not all((ch.isalnum() or ch in '._:-/ #') for ch in n):
        return ''
    return n

def _tex_slots(d,do):
    out=[]
    first_tex=None
    for s in range(_TEX_SLOT_COUNT):
        p=_u32(d,do+0x18+s*8)
        n=_texture_record_name(d,p)
        if n:
            first_tex=p if first_tex is None else min(first_tex,p)
            out.append(n)
        else:
            out.append('')
        # Level material headers are often shorter than character shrekskin
        # headers; their first texture record can begin immediately after the
        # last real slot field.  Stop before interpreting inline texture-record
        # bytes as fake later slots.
        next_slot=do+0x18+(s+1)*8
        if first_tex is not None and next_slot >= first_tex:
            out.extend(['']*(_TEX_SLOT_COUNT-len(out)))
            break
    return out

def _mat_shader_name(d,do):
    if not do or do+8 > len(d):
        return ''
    try:
        return _texture_record_name(d,_u32(d,do+0x04)) or _name(d,_u32(d,do+0x04))
    except Exception:
        return ''

def _texpack_hashes(texpack_path):
    """Return {texture_name: hash} from object.texpack."""
    try:
        with open(texpack_path,'rb') as f: raw=f.read()
        if raw[:4] != b'KPXT':
            return {}
        count=_u32(raw,0x08)
        out={}
        for i in range(count):
            off=0x10+i*0x30
            if off+0x30 > len(raw):
                break
            h=_u32(raw,off)
            name=raw[off+4:off+0x20].split(b'\x00',1)[0].decode('ascii','replace')
            if name:
                out[name]=h
        return out
    except Exception as exc:
        print(f"[ltimesh] texpack read failed: {exc}")
        return {}

def _engine_hash(text):
    h=0
    for ch in text:
        h=((h << 5) | (h >> 27)) & 0xFFFFFFFF
        h ^= ord(ch)
    return h

def _read_texpack(texpack_path):
    with open(texpack_path,'rb') as f:
        raw=f.read()
    if raw[:4] != b'KPXT':
        raise ValueError("Not a KPXT/object.texpack file")
    count_le=struct.unpack_from('<I',raw,0x08)[0]
    count_be=struct.unpack_from('>I',raw,0x08)[0]
    endian='<'
    count=count_le
    if 0x10+count*0x30 > len(raw):
        endian='>'; count=count_be
    if 0x10+count*0x30 > len(raw):
        raise ValueError("Corrupt texpack header")
    entries=[]
    first_off=len(raw)
    for i in range(count):
        eb=0x10+i*0x30
        h=struct.unpack_from(f'{endian}I',raw,eb)[0]
        name=raw[eb+4:eb+0x20].split(b'\x00',1)[0].decode('ascii','replace')
        off,size=struct.unpack_from(f'{endian}II',raw,eb+0x20)
        data=raw[off:off+size] if off+size<=len(raw) else b''
        first_off=min(first_off,off)
        entries.append({'name':name,'hash':h,'offset':off,'size':size,'data':data,'entry_base':eb})
    header=bytearray(raw[:first_off if entries else len(raw)])
    return endian,header,entries

def _write_texpack(texpack_path,endian,header,entries):
    if len(header) < 0x10:
        raise ValueError("Invalid texpack header")
    struct.pack_into(f'{endian}I',header,0x08,len(entries))
    needed=0x10+len(entries)*0x30
    if len(header) < needed:
        header.extend(b'\x00'*(needed-len(header)))
    current=needed
    out=bytearray(header[:needed])
    for i,t in enumerate(entries):
        eb=0x10+i*0x30
        name=str(t['name'])[:27]
        data=t.get('data',b'')
        h=t.get('hash',_engine_hash(name))
        out[eb:eb+0x30]=b'\x00'*0x30
        struct.pack_into(f'{endian}I',out,eb,h)
        out[eb+4:eb+4+len(name)]=name.encode('ascii','replace')
        pad=(16-(current%16))%16
        current+=pad
        struct.pack_into(f'{endian}II',out,eb+0x20,current,len(data))
        if len(out)<current:
            out.extend(b'\x00'*(current-len(out)))
        out.extend(data)
        current+=len(data)
    with open(texpack_path,'wb') as f:
        f.write(out)

def _texture_record_cache(data):
    """Collect texture-name records already referenced by material slots."""
    tc=_u32(data,0x08); to=_u32(data,0x0C)
    out={}
    blank=None
    for i in range(tc):
        base=to+i*12
        if data[base+3] != 0x01:
            continue
        do=_u32(data,base+4)
        for s in range(_TEX_SLOT_COUNT):
            p=_u32(data,do+0x18+s*8)
            if not p or p+4>=len(data):
                continue
            n=_name(data,p)
            if n:
                out.setdefault(n,(p,_u32(data,p)))
            elif blank is None:
                blank=p
    return out,blank

def _append_texture_record(data, name, tex_hashes, cache):
    if not name:
        return None
    name=str(name or '').strip()[:27]
    if not name:
        return None
    if name in cache:
        return cache[name][0]
    h=tex_hashes.get(name)
    if h is None:
        h=_engine_hash(name)
    while len(data)%4:
        data+=b'\x00'
    ptr=len(data)
    rec=bytearray(0x20)
    struct.pack_into('<I',rec,0,h)
    nb=name.encode('ascii','replace')[:27]
    rec[4:4+len(nb)]=nb
    data+=rec
    cache[name]=(ptr,h)
    return ptr


def parse_ltimesh(filepath):
    with open(filepath,'rb') as f: data=f.read()
    if data[:4]!=b'LTIM': raise ValueError(f"Not LTIM: {filepath!r}")
    tc=_u32(data,0x08); to=_u32(data,0x0C)
    mat_info={}; mesh_toc=[]
    for i in range(tc):
        base=to+i*12; typ=data[base+3]
        do=_u32(data,base+4); mr=_u32(data,base+8)
        if typ==0x01: mat_info[mr]=(_name(data,mr),do)
        elif typ==0x02: mesh_toc.append((_name(data,mr),do))
    subs=[]
    for mname,do in mesh_toc:
        for j in range(_u32(data,do+0x08)):
            sh=_u32(data,do+0x44+j*8)
            mr=_u32(data,sh); fc=_u32(data,sh+0x2C)
            vc=_u32(data,sh+0x4C); st=_u32(data,sh+0x50)
            sb=_u32(data,sh+0x60)
            if st not in _STRIDE: print(f"  [SKIP] stride={st}: {mname}"); continue
            mat,md=mat_info.get(mr,('unknown',0))
            if vc == 0 or fc == 0:
                print(f"  [SKIP] disabled/no-data submesh: {mname}.{mat}")
                continue
            tex=_tex_slots(data,md)
            shader=_mat_shader_name(data,md)
            s=_sentinel(data,sb)
            if s is None: print(f"  [SKIP] no sentinel: {mname}.{mat}"); continue
            fo=_u32(data,s-8); fs=_u32(data,s-4)
            vd=(fo+fs+3)&~3; vo=_u32(data,vd)
            # positions + normals + extra
            verts=[]; normals=None; extra=[]
            uvo,nro=_STRIDE[st]
            if nro is not None: normals=[]
            for vi in range(vc):
                base=vo+vi*st
                verts.append(struct.unpack_from('<3f',data,base))
                if nro is not None:
                    normals.append(struct.unpack_from('<3f',data,base+nro))
                extra.append(bytes(data[base+12:base+st]))
            # spike threshold
            if vc>1:
                xs=[v[0] for v in verts]; ys=[v[1] for v in verts]
                zs=[v[2] for v in verts]
                dg=math.sqrt((max(xs)-min(xs))**2+(max(ys)-min(ys))**2+(max(zs)-min(zs))**2)
            else: dg=1.0
            th=max(0.15,dg*0.5)
            # tris
            raw=list(struct.unpack_from(f'<{fc}H',data,fo))
            tris=_strip(raw,vc,verts,th,normals)
            # UVs
            if uvo is not None:
                uvs=[(_f32(data,vo+vi*st+uvo),1.0-_f32(data,vo+vi*st+uvo+4))
                     for vi in range(vc)]
                uso=None
            else:
                uso=_u32(data,vo+vc*st)
                uvs=[(_f32(data,uso+vi*8),1.0-_f32(data,uso+vi*8+4))
                     for vi in range(vc)]
            # bone indices + remap  (skinned stride 56/64)
            bi=None; bw=None; bone_remap=None; bone_batches=None
            add_cnt=0; add_ptr=0
            if st in _SKIN_STRIDES:
                idx_offs=_bone_idx_offs_for_stride(st)
                wt_off=_bone_weight_off_for_stride(st)
                bi=[tuple(int(_f32(data,vo+vi*st+o)) for o in idx_offs)
                    for vi in range(vc)]
                # actual per-vertex blend weights at offset 48
                bw=[tuple(_f32(data,vo+vi*st+wt_off+k*4) for k in range(4))
                    for vi in range(vc)]
                # local→global remap — may be split into per-batch tables
                bc      = _u32(data,sh+0x08)
                rem_ptr = _u32(data,sh+0x0C)
                add_cnt = _u32(data,sh+0x44)
                add_ptr = _u32(data,sh+0x48)
                full_remap = _read_bone_remap(data, rem_ptr, bc)
                if bc > 0 and add_cnt == 0:
                    # Single-batch meshes usually store their local→global
                    # bone remap directly at submesh + 0x0C.  Without this,
                    # local indices 0..N were treated as global bones, so
                    # most Fiona parts skinned to the wrong skeleton joints.
                    bone_remap = full_remap
                elif add_cnt > 0 and bc > 0:
                    # Read all add_ptr blocks (28 bytes each: type,ptr,sv,cv,...)
                    blocks=[]
                    for k in range(add_cnt):
                        off=add_ptr+k*28
                        blocks.append((_u32(data,off),       # type
                                       _u32(data,off+4),     # remap_ptr
                                       _u32(data,off+8),     # start_vertex
                                       _u32(data,off+12)))   # batch_vertex_count
                    if add_cnt == 1:
                        # Single batch: global remap for all vertices
                        pairs_ptr=blocks[0][1]
                        bone_remap=_read_bone_remap(data, pairs_ptr, bc)
                    else:
                        # Multi-batch: each batch covers [sv, sv+cv) vertices
                        # with its own bc_local-entry remap table.
                        # Detect bc_local by finding the max local bone index
                        # actually used in each batch's vertices.
                        bone_batches=[]
                        for typ,rptr,sv,cv in blocks:
                            if cv==0: continue
                            if sv >= vc:
                                print(f"  [WARN] skip out-of-range bone batch: {mname}.{mat} sv={sv} vc={vc}")
                                continue
                            end=min(sv+cv,vc)
                            local_count = typ if 0 < typ <= bc else 0
                            max_lb=0
                            for vi in range(sv,end):
                                for lb in bi[vi]:
                                    if lb!=255 and lb>max_lb: max_lb=lb
                            bc_local=max(local_count, max_lb+1)
                            local_remap=_read_bone_remap(data, rptr, bc_local) or []
                            if full_remap and local_remap and max(local_remap) < len(full_remap):
                                bremap=[full_remap[x] for x in local_remap]
                            else:
                                bremap=local_remap
                            bone_batches.append((sv, end, bremap))
                        # Backward-compat: expose first batch remap as bone_remap
                        if bone_batches:
                            bone_remap=bone_batches[0][2]
            subs.append(Submesh(
                mesh_name=mname,mat_name=mat,shader_name=shader,tex_names=tex,
                verts=verts,normals=normals,uvs=uvs,tris=tris,
                bone_indices=bi,bone_weights=bw,bone_remap=bone_remap,
                bone_batches=bone_batches,
                stride=st,extra_bytes=extra,
                _vert_off=vo,_vert_count=vc,_uv_off=uso,
                _header=sh,_add_ptr=add_ptr,_add_count=add_cnt))
    # Gather global bone world-positions from each mesh descriptor.
    # All mesh objects in one file share the same skeleton; later
    # descriptors just add the same entries, so update() is safe.
    global_bone_pos = {}
    for _mname, do in mesh_toc:
        global_bone_pos.update(_read_bone_positions(data, do))
    if global_bone_pos:
        print(f"[ltimesh] bone matrix table: {len(global_bone_pos)} entries")
    return subs, global_bone_pos


# ════════════════════════════════════════════════════════════════════
#  NORMALS  (Blender 3.x / 4.x compatible)
# ════════════════════════════════════════════════════════════════════

def _apply_normals(me, sm):
    """
    Apply game normals as custom split normals.

    Primary path (Blender 3.5+ / 4.x):
      normals_split_custom_set_vertex() takes one normal per VERTEX and
      expands to per-loop automatically.  Avoids the stale-after-update()
      problem that affects normals_split_custom_set on 4.x.

    Fallback path (Blender 3.0–3.4):
      Build a per-loop list indexed by loop-index, then call
      normals_split_custom_set() + use_auto_smooth (3.x only).
    """
    if sm.normals is None:
        return

    # Primary: per-vertex (Blender 3.5+)
    try:
        me.normals_split_custom_set_vertex(sm.normals)
        return
    except Exception:
        pass

    # Fallback: per-loop (Blender 3.0–3.4)
    try:
        loop_nrm=[(0.0,0.0,1.0)]*len(me.loops)
        for poly in me.polygons:
            for li in poly.loop_indices:
                vi=me.loops[li].vertex_index
                if vi<len(sm.normals):
                    loop_nrm[li]=sm.normals[vi]
        try:
            me.calc_normals_split()
        except AttributeError:
            pass
        me.normals_split_custom_set(loop_nrm)
        try:
            me.use_auto_smooth=True
        except AttributeError:
            pass
    except Exception as e:
        print(f"[ltimesh] normals: {e}")


# ════════════════════════════════════════════════════════════════════
#  MATERIAL
# ════════════════════════════════════════════════════════════════════

def _mat(mat_name,tex_names,tex_dir,shader_name=''):
    m=bpy.data.materials.get(mat_name)
    if m:
        # Re-imports reuse Blender material datablocks by name; refresh the
        # LTIM slot cache so stale texture names do not leak into exports.
        m['ltimesh_shader']=shader_name or str(m.get('ltimesh_shader','') or '')
        for k,tn in enumerate((tex_names or [])[:_TEX_SLOT_COUNT]):
            m[f'ltimesh_tex_{k}']=tn
        for k in range(len(tex_names or []),_TEX_SLOT_COUNT):
            m[f'ltimesh_tex_{k}']=''
        return m
    m=bpy.data.materials.new(mat_name)
    m['ltimesh_shader']=shader_name or ''
    for k,tn in enumerate((tex_names or [])[:_TEX_SLOT_COUNT]):
        m[f'ltimesh_tex_{k}']=tn
    for k in range(len(tex_names or []),_TEX_SLOT_COUNT):
        m[f'ltimesh_tex_{k}']=''
    m.use_nodes=True; nd=m.node_tree.nodes; lk=m.node_tree.links
    nd.clear()
    out=nd.new('ShaderNodeOutputMaterial'); out.location=(400,0)
    bsdf=nd.new('ShaderNodeBsdfPrincipled'); bsdf.location=(0,0)
    lk.new(bsdf.outputs['BSDF'],out.inputs['Surface'])
    m.blend_method='HASHED'
    for k,tn in enumerate(tex_names[:_TEX_SLOT_COUNT]):
        if not tn:
            continue
        n=nd.new('ShaderNodeTexImage')
        n.location=(-380,-k*220); n.label=tn+'.dds'
        for ext in ('.png','.dds','.tga','.bmp','.jpg'):
            cand=os.path.join(tex_dir,tn+ext)
            if os.path.isfile(cand): n.image=bpy.data.images.load(cand); break
        if k==0:
            lk.new(n.outputs['Color'],bsdf.inputs['Base Color'])
            lk.new(n.outputs['Alpha'],bsdf.inputs['Alpha'])
        elif k>=4:
            n.label='reflection: '+tn+'.dds'
    return m


# ════════════════════════════════════════════════════════════════════
#  SCENE BUILDER
# ════════════════════════════════════════════════════════════════════

def build_objects(subs, col, tex_dir, src, context, do_skel, global_bone_pos=None):
    arm_obj=None; bone_names={}
    if do_skel and any(s.bone_indices for s in subs):
        # Try to load a matching .bin for accurate bone attachment positions
        bin_path=os.path.splitext(src)[0]+'.bin'
        if not os.path.isfile(bin_path):
            alt_bin=os.path.join(os.path.dirname(src),'object.bin')
            bin_path=alt_bin if os.path.isfile(alt_bin) else bin_path
        bin_pos=_parse_bin(bin_path) if os.path.isfile(bin_path) else {}
        if bin_pos:
            print(f"[ltimesh] .bin loaded: {len(bin_pos)} attachment point(s)")
        skeleton_meta=None
        song_path=os.path.join(os.path.dirname(src),'song.bin')
        if os.path.isfile(song_path):
            limit=len(global_bone_pos) if global_bone_pos else None
            skel_names,skel_parents=_parse_song_skeleton(song_path,limit)
            if skel_names and skel_parents:
                skeleton_meta=(skel_names,skel_parents)
                print(f"[ltimesh] song.bin skeleton loaded: "
                      f"{len(skel_names)} bone name(s)")
        centroids,parents,bone_names=_bone_data(subs,bin_pos,global_bone_pos,
                                                skeleton_meta=skeleton_meta)
        bone_index_by_name={}
        for key,name in bone_names.items():
            if isinstance(key,tuple) and len(key)==2:
                bone_index_by_name[name]=key[1]
        if centroids:
            base=os.path.splitext(os.path.basename(src))[0]
            arm_obj=_make_armature(base+"_rig",col,context,
                                   centroids,parents,bone_names)
            if arm_obj:
                arm_obj['ltimesh_bone_map']=json.dumps(bone_index_by_name)
                arm_obj['ltimesh_source']=src
                print(f"[ltimesh] Armature '{arm_obj.name}' created "
                      f"({len(centroids)} bones)")
            else:
                print("[ltimesh] Armature creation failed; import without rig")

    created=[]
    for sm in subs:
        oname=f"{sm.mesh_name}.{sm.mat_name}"
        me=bpy.data.meshes.new(oname)
        me.from_pydata(sm.verts,[],sm.tris)

        # ── initialise mesh so loop data is valid ────────────────────
        me.update()

        # ── smooth shading ────────────────────────────────────────────
        # Blender 4.1+: absence of sharp_face attr = all-smooth by default.
        # Setting use_smooth=True also works on older builds.
        for poly in me.polygons:
            poly.use_smooth = True

        # ── game normals ──────────────────────────────────────────────
        # Called AFTER me.update() so me.loops[li].vertex_index is valid.
        # A second me.update() below finalises the normals in Blender 4.x.
        _apply_normals(me, sm)
        me.update()   # required in Blender 4.2+ to commit custom normals

        # ── material + UV ─────────────────────────────────────────────
        me.materials.append(_mat(sm.mat_name,sm.tex_names,tex_dir,sm.shader_name))
        uvl=me.uv_layers.new(name='UVMap')
        for poly in me.polygons:
            for li in poly.loop_indices:
                uvl.data[li].uv=sm.uvs[me.loops[li].vertex_index]

        obj=bpy.data.objects.new(oname,me)

        # ── vertex groups: bone_XX (global indices, actual blend weights) ────
        if sm.bone_indices:
            bw=sm.bone_weights
            vgd={}
            for vi,bt in enumerate(sm.bone_indices):
                remap=_get_remap(sm,vi)
                active_local=[b for b in bt if b!=255]
                if not active_local: continue
                for slot,local_b in enumerate(bt):
                    if local_b==255: continue
                    global_b=(remap[local_b]
                               if (remap and local_b<len(remap))
                               else local_b)
                    if bw is not None:
                        w=bw[vi][slot]
                    else:
                        w=1.0 if slot==0 else 0.5
                    if w<=0.0: continue
                    vgd.setdefault(global_b,{})
                    vgd[global_b][vi]=vgd[global_b].get(vi,0.0)+w
            for bidx,assigns in sorted(vgd.items()):
                key=(sm.mesh_name,bidx)
                gname=bone_names.get(key) or bone_names.get(('__rig__',bidx),f"bone_{bidx:02d}")
                vg=obj.vertex_groups.new(name=gname)
                for vi,w in assigns.items():
                    vg.add([vi],w,'REPLACE')

        col.objects.link(obj)

        if arm_obj and sm.bone_indices:
            # ── parent to armature + armature modifier ────────────────
            # The armature already carries the Y-up→Z-up 90° X rotation.
            # Parented children must NOT duplicate that rotation or the
            # mesh will be rotated 180° instead of 90°.
            mod=obj.modifiers.new("Armature",'ARMATURE')
            mod.object=arm_obj
            mod.use_vertex_groups=True
            obj.parent=arm_obj
            obj.matrix_parent_inverse.identity()   # child stays at origin
        else:
            # standalone mesh (no skinning) gets its own Y-up→Z-up flip
            obj.rotation_euler[0]=_ROT

        obj['ltimesh_mesh']=sm.mesh_name
        obj['ltimesh_mat']=sm.mat_name
        obj['ltimesh_key']=f"{sm.mesh_name}\x1f{sm.mat_name}"
        obj['ltimesh_source_mesh']=sm.mesh_name
        obj['ltimesh_source_mat']=sm.mat_name
        obj['ltimesh_source_key']=f"{sm.mesh_name}\x1f{sm.mat_name}"
        # The binary header is the real LTIM submesh-slot identity. Names are
        # labels and are allowed to repeat. Preserve the immutable header so
        # Blender duplicates can be assigned to separate runtime records.
        obj['ltimesh_source_header']=int(sm._header)
        obj['ltimesh_source_ordinal']=len(created)
        obj['ltimesh_source']=src
        obj['ltimesh_shader']=sm.shader_name
        if bone_names:
            obj['ltimesh_bone_map']=json.dumps(bone_index_by_name)
        for k,tn in enumerate(sm.tex_names): obj[f'ltimesh_tex_{k}']=tn
        created.append(obj)

    # Deselect everything then select the new objects
    for o in context.view_layer.objects:
        try: o.select_set(False)
        except Exception: pass
    for o in created: o.select_set(True)
    if arm_obj:
        arm_obj.select_set(True)
        context.view_layer.objects.active=arm_obj
    elif created:
        context.view_layer.objects.active=created[0]
    return created,arm_obj


# ════════════════════════════════════════════════════════════════════
#  EXPORTER
# ════════════════════════════════════════════════════════════════════

def _evaluated_mesh(obj):
    deps=bpy.context.evaluated_depsgraph_get()
    ev=obj.evaluated_get(deps)
    try:
        me=ev.to_mesh(preserve_all_data_layers=True,depsgraph=deps)
    except TypeError:
        me=ev.to_mesh()
    return ev,me

def _clear_evaluated_mesh(ev):
    try:
        ev.to_mesh_clear()
    except Exception:
        pass

def _triangulated_copy(me):
    bm=bmesh.new(); bm.from_mesh(me)
    bmesh.ops.triangulate(bm,faces=bm.faces[:])
    tmp=bpy.data.meshes.new('_ltimesh_eval_tri'); bm.to_mesh(tmp); bm.free()
    return tmp

def _geo(obj):
    ev,me=_evaluated_mesh(obj)
    try:
        tmp=_triangulated_copy(me)
        ul=tmp.uv_layers.active; vm={}; P=[]; U=[]; S=[]
        for p in tmp.polygons:
            for li in p.loop_indices:
                vi=tmp.loops[li].vertex_index
                uv=ul.data[li].uv if (ul and li<len(ul.data)) else (0,0)
                k=(vi,round(float(uv[0]),6),round(float(uv[1]),6))
                if k not in vm:
                    vm[k]=len(P); co=obj.matrix_basis @ tmp.vertices[vi].co
                    P.append((co.x,co.y,co.z)); U.append((float(uv[0]),float(uv[1])))
                    S.append(vi)
        bpy.data.meshes.remove(tmp)
        return P,U,S
    finally:
        _clear_evaluated_mesh(ev)

def _normal_tuple(n):
    try:
        return (float(n.x),float(n.y),float(n.z))
    except Exception:
        return (float(n[0]),float(n[1]),float(n[2]))

def _geo_vertices(obj):
    try:
        obj.update_from_editmode()
    except Exception:
        pass
    me=obj.data
    try:
        try:
            me.calc_normals()
        except Exception:
            pass
        P=[]
        for v in me.vertices:
            co=obj.matrix_basis @ v.co
            P.append((co.x,co.y,co.z))
        U=[(0.0,0.0) for _v in me.vertices]
        nsum=[ [0.0,0.0,0.0,0] for _v in me.vertices]
        try:
            me.calc_normals_split()
        except Exception:
            pass
        seen=set()
        ul=me.uv_layers.active
        for p in me.polygons:
            for li in p.loop_indices:
                vi=me.loops[li].vertex_index
                if vi not in seen:
                    if ul and li < len(ul.data):
                        uv=ul.data[li].uv
                        U[vi]=(float(uv[0]),float(uv[1]))
                    seen.add(vi)
                try:
                    n=_normal_tuple(me.loops[li].normal)
                except Exception:
                    n=_normal_tuple(me.vertices[vi].normal)
                nsum[vi][0]+=n[0]; nsum[vi][1]+=n[1]; nsum[vi][2]+=n[2]; nsum[vi][3]+=1
        N=[]
        for vi,v in enumerate(me.vertices):
            c=nsum[vi][3]
            if c:
                x,y,z=nsum[vi][0]/c,nsum[vi][1]/c,nsum[vi][2]/c
                L=math.sqrt(x*x+y*y+z*z) or 1.0
                N.append((x/L,y/L,z/L))
            else:
                N.append(_normal_tuple(v.normal))
        return P,U,N,list(range(len(P)))
    finally:
        pass

def _geo_normals(obj):
    ev,me=_evaluated_mesh(obj)
    try:
        tmp=_triangulated_copy(me)
        try:
            tmp.calc_normals()
        except Exception:
            pass
        try:
            tmp.calc_normals_split()
        except Exception:
            pass
        ul=tmp.uv_layers.active; vm={}; P=[]; U=[]; N=[]; S=[]
        for p in tmp.polygons:
            for li in p.loop_indices:
                vi=tmp.loops[li].vertex_index
                uv=ul.data[li].uv if (ul and li<len(ul.data)) else (0,0)
                k=(vi,round(float(uv[0]),6),round(float(uv[1]),6))
                if k not in vm:
                    vm[k]=len(P); co=obj.matrix_basis @ tmp.vertices[vi].co
                    P.append((co.x,co.y,co.z))
                    U.append((float(uv[0]),float(uv[1])))
                    try:
                        N.append(_normal_tuple(tmp.loops[li].normal))
                    except Exception:
                        N.append(_normal_tuple(tmp.vertices[vi].normal))
                    S.append(vi)
        bpy.data.meshes.remove(tmp)
        return P,U,N,S
    finally:
        _clear_evaluated_mesh(ev)

def _geo_triangulated(obj):
    """Return export vertices and triangles from one raw mesh pass.

    Rebuilt-topology exports must use triangle indices that reference the
    exact same deduplicated vertex order as the vertex buffer. Building them
    in separate mesh passes can scramble indices on evaluated meshes and
    creates the classic in-game spike explosion.

    Use the raw mesh datablock instead of Blender's evaluated mesh. Imported
    LTIM meshes often have an armature modifier for display; baking that
    modifier into the vertex buffer makes the game skin the mesh a second
    time, which explodes the model in-game.
    """
    try:
        obj.update_from_editmode()
    except Exception:
        pass
    me=obj.data
    try:
        try:
            me.calc_normals()
        except Exception:
            pass
        try:
            me.calc_normals_split()
        except Exception:
            pass
        try:
            me.calc_loop_triangles()
        except Exception:
            pass
        ul=me.uv_layers.active
        vm={}; P=[]; U=[]; N=[]; S=[]; tris=[]
        def gv(li):
            vi=me.loops[li].vertex_index
            uv=ul.data[li].uv if (ul and li<len(ul.data)) else (0,0)
            k=(vi,round(float(uv[0]),6),round(float(uv[1]),6))
            if k not in vm:
                vm[k]=len(P)
                co=obj.matrix_basis @ me.vertices[vi].co
                P.append((co.x,co.y,co.z))
                U.append((float(uv[0]),float(uv[1])))
                try:
                    N.append(_normal_tuple(me.loops[li].normal))
                except Exception:
                    N.append(_normal_tuple(me.vertices[vi].normal))
                S.append(vi)
            return vm[k]
        for tri_loop in me.loop_triangles:
            tri=[gv(li) for li in tri_loop.loops]
            if len(tri)==3 and len(set(tri))==3:
                tris.append(tuple(tri))
        return P,U,N,S,tris
    finally:
        pass

def _pack_normal_into_vertex(data, base, st, n):
    nro=_STRIDE[st][1]
    if nro is not None and n is not None:
        struct.pack_into('<3f',data,base+nro,*n)

def _pack_normal_into_extra(extra, st, n):
    nro=_STRIDE[st][1]
    if nro is None or n is None:
        return extra
    ex=bytearray(extra)
    off=nro-12
    if off >= 0 and off+12 <= len(ex):
        struct.pack_into('<3f',ex,off,*n)
    return bytes(ex)

def _enc(tris):
    """Encode triangles as isolated mini-strips.

    The previous compact stitcher produced legal-looking strips for the
    addon's decoder, but in-game it can create long accidental bridge
    triangles if restart parity does not match perfectly. Isolated strips are
    larger but much safer for edited/ported meshes: each triangle starts with
    a restart pair and ends with a degenerate pair.

    Pattern [b,b,a,c,c] decodes to (a,b,c) with the game's observed
    restart_pos=1 / swap convention.
    """
    s=[]
    for a,b,c in tris:
        if a==b or b==c or a==c:
            continue
        s += [b,b,a,c,c]
    return s

def _validate_rebuilt_geometry(obj_name, vertex_count, tris):
    if vertex_count <= 0:
        raise RuntimeError(f"{obj_name}: rebuilt mesh has no vertices")
    if vertex_count > 65535:
        raise RuntimeError(f"{obj_name}: {vertex_count} vertices exceeds LTIM 16-bit index limit")
    bad=[t for t in tris if min(t) < 0 or max(t) >= vertex_count]
    if bad:
        raise RuntimeError(f"{obj_name}: triangle index outside rebuilt vertex buffer")

def _hdr(data,mn,mat):
    tc=_u32(data,0x08); to=_u32(data,0x0C)
    for i in range(tc):
        base=to+i*12
        if data[base+3]!=0x02: continue
        dc=_u32(data,base+4)
        if _cstr(data,_u32(data,base+8)+4)!=mn: continue
        for j in range(_u32(data,dc+0x08)):
            h=_u32(data,dc+0x44+j*8)
            if _cstr(data,_u32(data,h)+4)==mat: return h
    return None

def _write_submesh_bounds(data, h, verts):
    if not h or not verts:
        return
    xs=[p[0] for p in verts]; ys=[p[1] for p in verts]; zs=[p[2] for p in verts]
    cx=(min(xs)+max(xs))*0.5
    cy=(min(ys)+max(ys))*0.5
    cz=(min(zs)+max(zs))*0.5
    r=max(math.sqrt((x-cx)*(x-cx)+(y-cy)*(y-cy)+(z-cz)*(z-cz)) for x,y,z in verts)
    struct.pack_into('<3f',data,h+0x10,cx,cy,cz)
    struct.pack_into('<f',data,h+0x20,r)
    print(f"  [C] bounds center=({cx:.3f},{cy:.3f},{cz:.3f}) radius={r:.3f}")

def _submesh_refs(data):
    tc=_u32(data,0x08); to=_u32(data,0x0C)
    mat_info={}; refs=[]
    for i in range(tc):
        base=to+i*12
        typ=data[base+3]
        do=_u32(data,base+4)
        mr=_u32(data,base+8)
        if typ==0x01:
            mat_info[mr]=_cstr(data,mr+4)
        elif typ==0x02:
            mname=_cstr(data,mr+4)
            if do+0x44 > len(data):
                continue
            for j in range(_u32(data,do+0x08)):
                sh=_u32(data,do+0x44+j*8)
                if sh+4 > len(data):
                    continue
                mat=mat_info.get(_u32(data,sh),'unknown')
                refs.append((mname,mat))
    return refs

def _submesh_entries(data):
    tc=_u32(data,0x08); to=_u32(data,0x0C)
    mat_info={}
    for i in range(tc):
        base=to+i*12
        if data[base+3] == 0x01:
            mat_info[_u32(data,base+8)] = _cstr(data,_u32(data,base+8)+4)
    for i in range(tc):
        base=to+i*12
        if data[base+3] != 0x02:
            continue
        do=_u32(data,base+4)
        mname=_cstr(data,_u32(data,base+8)+4)
        if do+0x44 > len(data):
            continue
        entries=[]
        for j in range(_u32(data,do+0x08)):
            ent=do+0x44+j*8
            if ent+8 > len(data):
                break
            sh=_u32(data,ent)
            unk=_u32(data,ent+4)
            mat=mat_info.get(_u32(data,sh),'unknown') if sh+4 <= len(data) else 'unknown'
            entries.append((mname,mat,sh,unk))
        yield mname,do,entries

def _compact_submesh_tables(data, present_headers):
    # Names repeat legitimately; header addresses are the actual slot ids.
    present_headers={int(h) for h in present_headers}
    removed=0
    for _mname,do,entries in _submesh_entries(data):
        kept=[e for e in entries if int(e[2]) in present_headers]
        if len(kept) == len(entries):
            continue
        struct.pack_into('<I',data,do+0x08,len(kept))
        table=do+0x44
        for j,(_mn,_mat,sh,unk) in enumerate(kept):
            struct.pack_into('<II',data,table+j*8,sh,unk)
        # Do not clear trailing entries. In Fiona, the final inline table
        # entry overlaps the first submesh header; zeroing it corrupts that
        # header's material pointer and can crash the game.
        removed += len(entries)-len(kept)
    return removed

def _mat_desc(data,mat):
    tc=_u32(data,0x08); to=_u32(data,0x0C)
    for i in range(tc):
        base=to+i*12
        if data[base+3] != 0x01:
            continue
        mr=_u32(data,base+8)
        if _cstr(data,mr+4)==mat:
            return _u32(data,base+4)
    return None

def _mat_row_desc(data,mat):
    tc=_u32(data,0x08); to=_u32(data,0x0C)
    for i in range(tc):
        base=to+i*12
        if data[base+3] != 0x01:
            continue
        mr=_u32(data,base+8)
        if _cstr(data,mr+4)==mat:
            return base,_u32(data,base+4),mr
    return None,None,None

_NAME_RECORD_SIZE = 0x20   # Shrek.exe compares hash + 28 name bytes (0x5C7D10)

def _append_name_record(data,name):
    name=str(name or '').strip()[:63] or 'material'
    while len(data)%4:
        data+=b'\x00'
    ptr=len(data)
    data+=struct.pack('<I',_engine_hash(name))+name.encode('ascii','replace')+b'\x00'
    # The loader resolves submesh materials by comparing the full 32-byte
    # name record, not the C string.  Zero-pad short records so the compare
    # never reads into whatever data happens to be appended next.
    while len(data)-ptr < _NAME_RECORD_SIZE:
        data+=b'\x00'
    while len(data)%4:
        data+=b'\x00'
    return ptr


# ════════════════════════════════════════════════════════════════════
#  MATERIAL ROWS
#
#  Shrek.exe (LTIM loader 0x005C8470) walks the TOC in order.  Every type-1
#  row links its descriptor into the file's material list; every submesh of a
#  later type-2 row copies the 32-byte record at submesh+0x00 and looks it up
#  in that list (0x005C7D10).  A miss returns NULL and the loader immediately
#  dereferences it, so a submesh whose name record has no material row crashes
#  the game.  Extra Blender materials therefore need real TOC rows and
#  descriptors placed before the mesh rows — cloning a submesh header alone
#  only clones a pointer to the template's material.
# ════════════════════════════════════════════════════════════════════

_MAT_DESC_DEFAULT_SIZE = 0x60

def _material_rows(data):
    tc=_u32(data,0x08); to=_u32(data,0x0C)
    rows=[]
    for i in range(tc):
        base=to+i*12
        if base+12 > len(data) or data[base+3] != 0x01:
            continue
        rows.append({'row':base,'index':i,'dw0':_u32(data,base),
                     'desc':_u32(data,base+4),'name':_u32(data,base+8)})
    return rows

def _name_record_bytes(data, ptr):
    if not ptr or ptr+_NAME_RECORD_SIZE > len(data):
        return None
    return bytes(data[ptr:ptr+_NAME_RECORD_SIZE])

def _material_row_for_header(data, header, rows=None):
    """Resolve a submesh header to its material row the way the game does."""
    rows=_material_rows(data) if rows is None else rows
    mr=_u32(data,header)
    for r in rows:
        if r['name']==mr:
            return r
    rec=_name_record_bytes(data,mr)
    if rec is not None:
        for r in rows:
            if _name_record_bytes(data,r['name'])==rec:
                return r
    return None

def _material_desc_size(data, row):
    size=int(row['dw0']) & 0x00FFFFFF
    if size < 0x58 or size > 0x400:
        size=_MAT_DESC_DEFAULT_SIZE
    return size

def _insert_material_toc_rows(data, new_rows):
    """Republish the TOC with extra material rows before the first mesh row.

    The header stores the TOC offset (+0x0C) and count (+0x08) and the loader
    relocates through them, so the grown table is appended to the file.
    """
    if not new_rows:
        return
    tc=_u32(data,0x08); to=_u32(data,0x0C)
    rows=[bytes(data[to+i*12:to+i*12+12]) for i in range(tc)]
    insert_at=len(rows)
    for i,r in enumerate(rows):
        if r[3]==0x01:
            insert_at=i+1
    for i,r in enumerate(rows):
        if r[3]==0x02:
            insert_at=min(insert_at,i)
            break
    rows[insert_at:insert_at]=list(new_rows)
    _align_append(data,16)
    new_to=len(data)
    for r in rows:
        data+=r
    _align_append(data,16)
    struct.pack_into('<II',data,0x08,len(rows),new_to)
    print(f"  [M+] TOC relocated 0x{to:X}->0x{new_to:X}: {tc}->{len(rows)} row(s), "
          f"{len(new_rows)} new material row(s)")

def _append_material_row(data, template, name):
    """Clone a material descriptor under a new name; return (row_bytes, desc, name_ptr)."""
    size=_material_desc_size(data,template)
    td=int(template['desc'])
    if td <= 0 or td+size > len(data):
        raise RuntimeError(f"Invalid LTIM material template descriptor 0x{td:X}")
    mr=_append_name_record(data,name)
    _align_append(data,16)
    nd=len(data)
    data+=bytes(data[td:td+size])
    struct.pack_into('<I',data,nd+0x00,mr)
    # +0x08 owner and +0x0C next-material link are runtime fields.
    struct.pack_into('<II',data,nd+0x08,0,0)
    return struct.pack('<III',int(template['dw0']),nd,mr),nd,mr

def _assign_material_rows(data, objs, assignments):
    """Give every exported submesh a material row the game can resolve.

    Returns {submesh_header: material_descriptor}.  Submeshes keep their own
    row when nobody else claimed it (or the claimer wants the same material
    name); otherwise — extra Blender materials on dynamic/duplicated slots,
    or headers whose material record no longer exists — a new row is cloned.
    """
    rows=_material_rows(data)
    if not rows:
        raise RuntimeError("LTIM file has no material rows to use as a template")
    claimed={}          # desc -> output material name
    created={}          # output material name -> (desc, name_ptr)
    plan={}
    new_rows=[]
    for obj in objs:
        if getattr(obj,'type',None)!='MESH':
            continue
        mapped=assignments.get(id(obj))
        if mapped is None:
            continue
        _mn,mat,sm=mapped
        h=int(sm._header)
        if not h or h in plan:
            continue
        out_mat=str(_export_material_name(obj,mat) or mat or 'material').strip()[:63]
        r=_material_row_for_header(data,h,rows)
        if r is not None and claimed.get(r['desc'],out_mat)==out_mat:
            claimed[r['desc']]=out_mat
            plan[h]=r['desc']
            struct.pack_into('<I',data,h+0x00,r['name'])
            continue
        if out_mat in created:
            nd,mr=created[out_mat]
        else:
            row_bytes,nd,mr=_append_material_row(data,r or rows[0],out_mat)
            new_rows.append(row_bytes)
            created[out_mat]=(nd,mr)
            claimed[nd]=out_mat
            why='shares a claimed material' if r is not None else 'has no material row'
            print(f"  [M+] new material '{out_mat}' for slot 0x{h:X} ({why})")
        struct.pack_into('<I',data,h+0x00,mr)
        plan[h]=nd
    _insert_material_toc_rows(data,new_rows)
    return plan

def _material_row_by_desc(data, desc):
    for r in _material_rows(data):
        if r['desc']==desc:
            return r
    return None

def _rename_material_desc(data, desc, new_mat, submesh_header, fallback):
    """Rename the material row owning ``desc`` and point the submesh at it."""
    r=_material_row_by_desc(data,desc)
    if r is None:
        return fallback
    old=_cstr(data,r['name']+4)
    new_mat=str(new_mat or '').strip()[:63] or old
    mr=r['name']
    if new_mat != old:
        mr=_append_name_record(data,new_mat)
        struct.pack_into('<I',data,r['row']+8,mr)
        struct.pack_into('<I',data,desc+0x00,mr)
        print(f"  [M] material '{old}' -> '{new_mat}'")
    if submesh_header:
        struct.pack_into('<I',data,submesh_header+0x00,mr)
    return new_mat

def _write_material_textures_desc(data, md, tex_names, tex_hashes, cache, blank_ptr):
    if md is None:
        return
    tex_names=(list(tex_names)+['']*_TEX_SLOT_COUNT)[:_TEX_SLOT_COUNT]
    for k,name in enumerate(tex_names):
        if name:
            ptr=_append_texture_record(data,name,tex_hashes,cache)
        else:
            ptr=blank_ptr or _u32(data,md+0x18+k*8)
        if ptr:
            struct.pack_into('<I',data,md+0x18+k*8,ptr)

def _cleanup_unused_material_descs(data, live_descs, blank_ptr=None):
    """Blank texture refs of material rows no published submesh resolves to."""
    if not blank_ptr:
        return 0
    removed=0
    for r in _material_rows(data):
        md=r['desc']
        if md in live_descs or not md or md+0x58 > len(data):
            continue
        for k in range(_TEX_SLOT_COUNT):
            struct.pack_into('<I',data,md+0x18+k*8,blank_ptr)
        removed+=1
    return removed

def _validate_submesh_materials(data):
    """Mirror the loader: each published submesh must resolve to an earlier material row."""
    tc=_u32(data,0x08); to=_u32(data,0x0C)
    seen=[]
    bad=[]
    for i in range(tc):
        base=to+i*12
        typ=data[base+3]
        if typ==0x01:
            rec=_name_record_bytes(data,_u32(data,base+8))
            if rec is not None:
                seen.append(rec)
        elif typ==0x02:
            do=_u32(data,base+4)
            mname=_cstr(data,_u32(data,base+8)+4)
            for j in range(_u32(data,do+0x08)):
                sh=_u32(data,do+0x44+j*8)
                rec=_name_record_bytes(data,_u32(data,sh)) if sh+4 <= len(data) else None
                if rec is None or rec not in seen:
                    bad.append(f"{mname}[{j}]@0x{sh:X}")
    if bad:
        raise RuntimeError("LTIM material validation failed (game would crash): "
                           "submesh material not found for "+', '.join(bad[:8]))

def _export_material(obj):
    mat=None
    try:
        mat=obj.active_material
    except Exception:
        mat=None
    if mat is None:
        try:
            mat=obj.data.materials[0] if obj.data.materials else None
        except Exception:
            mat=None
    return mat

def _export_material_name(obj, fallback):
    mat=_export_material(obj)
    name=''
    if mat:
        name=str(mat.get('ltimesh_material_name','') or mat.name or '').strip()
    if not name:
        name=str(obj.get('ltimesh_mat','') or fallback or '').strip()
    return name[:63] or fallback

def _strip_blender_suffix(name):
    return re.sub(r'\.\d{3}$','',str(name or '').strip())

def _export_mesh_name(obj, src_mesh, src_mat):
    name=str(obj.get('ltimesh_export_mesh','') or obj.get('ltimesh_mesh','') or '').strip()
    default=f"{src_mesh}.{src_mat}"
    if not name:
        on=_strip_blender_suffix(obj.name)
        if on and on != default:
            name=on.split('.',1)[0] if '.' in on else on
    return (name[:63] if name else src_mesh) or src_mesh

def _source_key_candidates(obj):
    out=[]
    def add(mn,mat):
        mn=str(mn or '').strip(); mat=str(mat or '').strip()
        if mn and mat and (mn,mat) not in out:
            out.append((mn,mat))
    key=obj.get('ltimesh_source_key','')
    if key and '\x1f' in key:
        add(*key.split('\x1f',1))
    add(obj.get('ltimesh_source_mesh',''),obj.get('ltimesh_source_mat',''))
    key=obj.get('ltimesh_key','')
    if key and '\x1f' in key:
        add(*key.split('\x1f',1))
    add(obj.get('ltimesh_mesh',''),obj.get('ltimesh_mat',''))
    on=_strip_blender_suffix(obj.name)
    if '.' in on:
        add(*on.split('.',1))
    return out

def _source_slot_tables(subs):
    by_header={int(sm._header):sm for sm in subs}
    by_key={}
    order={}
    for ordinal,sm in enumerate(subs):
        by_key.setdefault((sm.mesh_name,sm.mat_name),[]).append(sm)
        order[int(sm._header)]=ordinal
    return by_header,by_key,order


def _clone_submesh_record(sm, new_header=0):
    """Clone parsed source metadata for a newly allocated runtime slot.

    Geometry arrays remain source templates.  The exporter always rebuilds the
    streams of dynamically allocated records, so sharing immutable tuples/bytes
    here is intentional and avoids a large deepcopy of the source mesh.
    """
    values={}
    for field in Submesh.__slots__:
        value=getattr(sm,field)
        if isinstance(value,list):
            value=list(value)
        elif isinstance(value,dict):
            value=dict(value)
        values[field]=value
    values['_header']=int(new_header or 0)
    return Submesh(**values)


def _object_source_ordinal(obj):
    try:
        return int(obj.get('ltimesh_source_ordinal',1 << 30))
    except Exception:
        return 1 << 30


def _allocate_export_slots(objs, subs):
    """Assign every Blender mesh to one distinct LTIM runtime submesh.

    Existing headers are reserved first.  When the scene contains more meshes
    than the template, the assignment is marked for dynamic structural-record
    creation instead of rejecting the export.  Runtime names are labels, not
    capacity limits.
    """
    by_header,by_key,slot_order=_source_slot_tables(subs)
    mesh_objs=[obj for obj in objs if getattr(obj,'type',None)=='MESH']
    mesh_objs.sort(key=lambda obj:(_object_source_ordinal(obj),
                                   str(getattr(obj,'name','')).casefold()))
    assignments={}
    used_headers=set()
    group_target={}
    dynamic_requests=[]

    def compatible(sm, desired):
        current=group_target.get(sm.mesh_name)
        return current is None or current == desired

    def claim(obj, sm, desired):
        header=int(sm._header)
        assignments[id(obj)]=(sm.mesh_name,sm.mat_name,sm)
        used_headers.add(header)
        group_target.setdefault(sm.mesh_name,desired)
        print(f"  [A] slot 0x{header:X}: {obj.name} -> "
              f"{sm.mesh_name}.{sm.mat_name} as '{desired}'")

    # Reserve exact surviving source slots first. This prevents a duplicate
    # body/head object from stealing basket, weapon, eye, or cape records that
    # are still represented by their own scene objects.
    for obj in mesh_objs:
        keys=_source_key_candidates(obj)
        stored=0
        try:
            stored=int(obj.get('ltimesh_source_header',0) or 0)
        except Exception:
            stored=0
        exact=[]
        sm=by_header.get(stored)
        if sm is not None and (not keys or (sm.mesh_name,sm.mat_name) in keys):
            exact.append(sm)
        for key in keys:
            for candidate in by_key.get(key,()):
                if candidate not in exact:
                    exact.append(candidate)
        for candidate in exact:
            if int(candidate._header) in used_headers:
                continue
            desired=_export_mesh_name(obj,candidate.mesh_name,candidate.mat_name)
            if compatible(candidate,desired):
                claim(obj,candidate,desired)
                break

    # Allocate duplicate/custom objects. Prefer an exact spare header, then a
    # group already publishing the requested name, then the original group,
    # and finally a wholly unused source group.
    for obj in mesh_objs:
        if id(obj) in assignments:
            continue
        keys=_source_key_candidates(obj)
        fallback_mn=keys[0][0] if keys else str(
            obj.get('ltimesh_source_mesh','') or obj.get('ltimesh_mesh','') or '').strip()
        fallback_mat=keys[0][1] if keys else str(
            obj.get('ltimesh_source_mat','') or obj.get('ltimesh_mat','') or '').strip()
        desired=_export_mesh_name(obj,fallback_mn or 'custom_mesh',
                                  fallback_mat or 'material')
        source_groups={key[0] for key in keys}
        ranked=[]
        for candidate in subs:
            header=int(candidate._header)
            if header in used_headers or not compatible(candidate,desired):
                continue
            current=group_target.get(candidate.mesh_name)
            key=(candidate.mesh_name,candidate.mat_name)
            rank=(
                0 if key in keys else 1,
                0 if current == desired else 1,
                0 if candidate.mesh_name in source_groups else 1,
                0 if current is None else 1,
                slot_order.get(header,1 << 30),
            )
            ranked.append((rank,candidate))
        if ranked:
            ranked.sort(key=lambda item:item[0])
            claim(obj,ranked[0][1],desired)
            continue

        # No source header remains.  Reuse the best matching record only as a
        # binary template, then materialize a new 0x70-byte submesh header and
        # publish it through a relocated descriptor table.  Prefer a group that
        # already has the requested runtime name; that is the normal duplicate
        # Blender-object case and does not require any object.bin changes.
        templates=[]
        stored=0
        try:
            stored=int(obj.get('ltimesh_source_header',0) or 0)
        except Exception:
            stored=0
        for candidate in subs:
            current=group_target.get(candidate.mesh_name)
            if current not in (None,desired):
                continue
            key=(candidate.mesh_name,candidate.mat_name)
            rank=(
                0 if int(candidate._header)==stored and stored else 1,
                0 if key in keys else 1,
                0 if current == desired else 1,
                0 if candidate.mesh_name in source_groups else 1,
                slot_order.get(int(candidate._header),1 << 30),
            )
            templates.append((rank,candidate))
        if not templates:
            raise RuntimeError(
                f"Cannot place '{obj.name}' in an existing runtime mesh group. "
                "Keep its name before the first dot equal to one of the imported "
                "game mesh groups; the number of submeshes itself is no longer limited."
            )
        templates.sort(key=lambda item:item[0])
        template=templates[0][1]
        placeholder=_clone_submesh_record(template,0)
        assignments[id(obj)]=(template.mesh_name,template.mat_name,placeholder)
        group_target.setdefault(template.mesh_name,desired)
        dynamic_requests.append((id(obj),template,placeholder))
        print(f"  [A+] dynamic slot: {obj.name} -> "
              f"{template.mesh_name}.{template.mat_name} as '{desired}'")
    return assignments,group_target,dynamic_requests

def _align_append(data, alignment=16):
    alignment=max(1,int(alignment))
    pad=(-len(data)) % alignment
    if pad:
        data+=b'\x00'*pad


def _append_dynamic_submesh_structure(data, template_sm):
    """Append a real LTIM submesh header/control block cloned from template.

    The resulting record owns an independent face descriptor and will receive
    completely rebuilt vertex/UV/aux/render streams before the file is saved.
    """
    old_h=int(template_sm._header)
    if old_h <= 0 or old_h+0x70 > len(data):
        raise RuntimeError(f"Invalid LTIM source header 0x{old_h:X}")
    old_sb=_u32(data,old_h+0x60)
    old_s=_sentinel(data,old_sb) if old_sb else None
    if old_s is None or old_s+8 > len(data):
        raise RuntimeError(
            f"{template_sm.mesh_name}.{template_sm.mat_name}: source draw-control block is invalid")

    _align_append(data,16)
    new_h=len(data)
    data+=bytes(data[old_h:old_h+0x70])

    _align_append(data,4)
    new_sb=len(data)
    control=bytes(data[old_sb:old_s+8])
    data+=control
    new_s=new_sb+(old_s-old_sb)

    # Pointers that originally targeted the source control block must target
    # the copied one.  Other stream pointers are source templates and are
    # replaced by _write_rebuilt_chunk.
    old_palette=_u32(data,new_h+0x0C)
    if old_sb <= old_palette < old_s+8:
        struct.pack_into('<I',data,new_h+0x0C,new_sb+(old_palette-old_sb))
    struct.pack_into('<I',data,new_h+0x30,new_s-8)
    struct.pack_into('<I',data,new_h+0x60,new_sb)

    clone=_clone_submesh_record(template_sm,new_h)
    clone._add_count=_u32(data,new_h+0x44)
    clone._add_ptr=_u32(data,new_h+0x48)
    return clone


def _mesh_toc_row(data, mesh_name):
    tc=_u32(data,0x08); to=_u32(data,0x0C)
    for i in range(tc):
        row=to+i*12
        if data[row+3] != 0x02:
            continue
        if _cstr(data,_u32(data,row+8)+4)==mesh_name:
            return row,_u32(data,row+4)
    return None,None


def _relocate_mesh_descriptor(data, mesh_name, extra_headers):
    """Relocate a mesh descriptor so its inline pointer table can grow."""
    if not extra_headers:
        return None
    row,old_do=_mesh_toc_row(data,mesh_name)
    if row is None or old_do is None or old_do+0x44 > len(data):
        raise RuntimeError(f"LTIM mesh descriptor '{mesh_name}' was not found")
    old_count=_u32(data,old_do+0x08)
    entries=[]
    for j in range(old_count):
        ent=old_do+0x44+j*8
        if ent+8 > len(data):
            raise RuntimeError(f"LTIM mesh descriptor '{mesh_name}' has a truncated table")
        entries.append((_u32(data,ent),_u32(data,ent+4)))
    entries.extend((int(h),0) for h in extra_headers)

    _align_append(data,16)
    new_do=len(data)
    blob=bytearray(data[old_do:old_do+0x44])
    struct.pack_into('<I',blob,0x08,len(entries))
    struct.pack_into('<I',blob,0x0C,new_do+0x40)
    for sh,unk in entries:
        blob+=struct.pack('<II',sh,unk)
    while len(blob)%16:
        blob+=b'\x00'
    data+=blob
    struct.pack_into('<I',data,row+4,new_do)
    print(f"  [A+] descriptor '{mesh_name}' relocated 0x{old_do:X}->0x{new_do:X}; "
          f"{old_count}->{len(entries)} submesh record(s)")
    return new_do


def _materialize_dynamic_slots(data, assignments, dynamic_requests, subs):
    by_group=defaultdict(list)
    dynamic_headers=set()
    for obj_id,template,_placeholder in dynamic_requests:
        clone=_append_dynamic_submesh_structure(data,template)
        mn,mat,_old=assignments[obj_id]
        assignments[obj_id]=(mn,mat,clone)
        subs.append(clone)
        by_group[mn].append(int(clone._header))
        dynamic_headers.add(int(clone._header))
    for mesh_name,headers in by_group.items():
        _relocate_mesh_descriptor(data,mesh_name,headers)
    return dynamic_headers


def _validate_published_submesh_headers(data, expected_headers):
    refs=[]
    for _mn,_do,entries in _submesh_entries(data):
        refs.extend(int(e[2]) for e in entries)
    counts=defaultdict(int)
    for h in refs:
        counts[h]+=1
    missing=[h for h in expected_headers if counts.get(int(h),0)==0]
    duplicate=[h for h in expected_headers if counts.get(int(h),0)!=1]
    if missing or duplicate:
        detail=[]
        if missing:
            detail.append('missing '+', '.join(f'0x{h:X}' for h in missing[:8]))
        if duplicate:
            detail.append('non-unique '+', '.join(f'0x{h:X}' for h in duplicate[:8]))
        raise RuntimeError('LTIM submesh publication validation failed: '+'; '.join(detail))


_MAT_VALUE_RE = re.compile(r'^\d+_.+?_(\d*\.\d+|\d+)_')

def _material_reflectivity(mat):
    """Reflection strength: the material slider when changed, otherwise the
    reflectivity encoded in imported material names such as '27_watch_0.5_0_0'."""
    if mat is None:
        return 0.18
    try:
        slider=float(getattr(mat,'ltimesh_reflection_strength',0.18))
    except Exception:
        slider=0.18
    if abs(slider-0.18) > 1e-4:
        return slider
    m=_MAT_VALUE_RE.match(str(getattr(mat,'name','') or ''))
    if m:
        try:
            return max(0.0,min(1.0,float(m.group(1))))
        except ValueError:
            pass
    return slider

def _export_shader_name(obj, sm):
    mat=_export_material(obj)
    name=''
    if mat:
        name=str(mat.get('ltimesh_shader','') or '').strip()
    if not name:
        name=str(obj.get('ltimesh_shader','') or '').strip()
    if not name:
        name=str(getattr(sm,'shader_name','') or '').strip()
    return name[:63]

def _write_material_shader(data, mat_name, shader_name):
    shader_name=str(shader_name or '').strip()
    if not shader_name:
        return
    md=_mat_desc(data,mat_name)
    if md is None or md+8 > len(data):
        return
    ptr=_append_name_record(data,shader_name)
    struct.pack_into('<I',data,md+0x04,ptr)

def _image_path(img):
    try:
        p=img.filepath_from_user()
    except Exception:
        p=getattr(img,'filepath','')
    if not p:
        return ''
    try:
        return bpy.path.abspath(p)
    except Exception:
        return os.path.abspath(p)

def _tex_name_from_image(img):
    p=_image_path(img)
    base=os.path.basename(p) if p else getattr(img,'name','')
    name=os.path.splitext(base)[0] if base else getattr(img,'name','')
    name=re.sub(r'\.\d{3}$','',str(name or '').strip())
    return name[:27]

def _material_image_sources(mat):
    out=[]
    if not mat or not getattr(mat,'use_nodes',False):
        return out
    try:
        nodes=list(mat.node_tree.nodes)
    except Exception:
        return out
    tex_nodes=[n for n in nodes if getattr(n,'type','') == 'TEX_IMAGE' and getattr(n,'image',None)]
    tex_nodes.sort(key=lambda n:(getattr(n,'location',(0,0))[1], getattr(n,'location',(0,0))[0]))
    seen=set()
    for n in tex_nodes:
        img=n.image
        name=str(n.label or '').strip()
        if name.lower().endswith(('.dds','.png','.tga','.bmp','.jpg','.jpeg','.tm2','.gct')):
            name=os.path.splitext(name)[0]
        if not name:
            name=_tex_name_from_image(img)
        path=_image_path(img)
        if name and name not in seen:
            seen.add(name)
            out.append((name[:27],path))
    return out

# Cyrillic/Greek letters that look identical to Latin ones.  A texture typed
# with one of these (e.g. Cyrillic 'с' in 'сhain') hashes differently from the
# TexPack entry, so the game never finds it.
_HOMOGLYPHS=str.maketrans({
    '\u0430':'a','\u0432':'b','\u0435':'e','\u043a':'k','\u043c':'m','\u043d':'h',
    '\u043e':'o','\u0440':'p','\u0441':'c','\u0442':'t','\u0443':'y','\u0445':'x',
    '\u0455':'s','\u0456':'i','\u0458':'j','\u0501':'d','\u051b':'q','\u051d':'w',
    '\u0410':'A','\u0412':'B','\u0415':'E','\u041a':'K','\u041c':'M','\u041d':'H',
    '\u041e':'O','\u0420':'P','\u0421':'C','\u0422':'T','\u0425':'X','\u0405':'S',
    '\u0406':'I','\u0408':'J',
    '\u03b1':'a','\u03bf':'o','\u03c1':'p','\u03bd':'v','\u0391':'A','\u0392':'B',
    '\u0395':'E','\u0396':'Z','\u0397':'H','\u0399':'I','\u039a':'K','\u039c':'M',
    '\u039d':'N','\u039f':'O','\u03a1':'P','\u03a4':'T','\u03a5':'Y','\u03a7':'X',
})
_EXPORT_WARNINGS=[]

def _ascii_tex_name(name):
    name=str(name or '').strip()
    if name.isascii():
        return name
    fixed=name.translate(_HOMOGLYPHS)
    fixed=''.join(ch if ch.isascii() else '_' for ch in fixed)
    msg=(f"texture name {name.encode('unicode_escape').decode()} has non-ASCII "
         f"characters; exported as '{fixed}'")
    if msg not in _EXPORT_WARNINGS:
        _EXPORT_WARNINGS.append(msg)
    return fixed

def _export_tex_names(obj, sm):
    mat=_export_material(obj)
    image_sources=_material_image_sources(mat)
    names=[]
    for k in range(_TEX_SLOT_COUNT):
        val=None
        if mat:
            val=mat.get(f'ltimesh_tex_{k}')
        if val is None:
            val=obj.get(f'ltimesh_tex_{k}')
        if val is None and k < len(image_sources):
            val=image_sources[k][0]
        if val is None and k < len(sm.tex_names):
            val=sm.tex_names[k]
        names.append(_ascii_tex_name(val))
    return names

def _export_tex_source_paths(obj, tex_names):
    mat=_export_material(obj)
    sources={_ascii_tex_name(name):path for name,path in _material_image_sources(mat) if name and path}
    out={}
    for name in tex_names:
        if name in sources:
            out[name]=sources[name]
    return out

def _write_material_textures(data, mat_name, tex_names, tex_hashes, cache, blank_ptr):
    md=_mat_desc(data,mat_name)
    if md is None:
        return
    tex_names=(list(tex_names)+['']*_TEX_SLOT_COUNT)[:_TEX_SLOT_COUNT]
    for k,name in enumerate(tex_names):
        if name:
            ptr=_append_texture_record(data,name,tex_hashes,cache)
        else:
            ptr=blank_ptr or _u32(data,md+0x18+k*8)
        if ptr:
            struct.pack_into('<I',data,md+0x18+k*8,ptr)

def _sync_texpack_sources(texpack_path, tex_sources):
    if not texpack_path or not os.path.isfile(texpack_path) or not tex_sources:
        return {}
    allowed={'.dds','.tm2','.gct'}
    try:
        endian,header,entries=_read_texpack(texpack_path)
    except Exception as exc:
        print(f"  [WARN] object.texpack not updated: {exc}")
        return {}
    by_name={t['name']:t for t in entries}
    changed=False
    hashes={}
    for name,path in tex_sources.items():
        ext=os.path.splitext(path)[1].lower()
        if ext not in allowed:
            print(f"  [WARN] texture '{name}' uses {ext or 'unknown'}; add a DDS/TM2/GCT to object.texpack")
            continue
        try:
            with open(path,'rb') as f:
                blob=f.read()
        except Exception as exc:
            print(f"  [WARN] texture '{name}' not packed: {exc}")
            continue
        h=_engine_hash(name)
        if name in by_name:
            by_name[name].update({'hash':h,'data':blob,'size':len(blob)})
        else:
            ent={'name':name,'hash':h,'data':blob,'size':len(blob)}
            entries.append(ent); by_name[name]=ent
        hashes[name]=h
        changed=True
    if changed:
        _write_texpack(texpack_path,endian,header,entries)
        print(f"  [T] object.texpack updated: {len(hashes)} texture(s)")
    return hashes

def _companion_texpack(ltimesh_path):
    """TexPack the game loads with an LTIM: same folder, same basename."""
    return os.path.splitext(os.path.abspath(ltimesh_path))[0]+'.texpack'

def _referenced_texture_names(data, descs):
    names=[]
    for md in descs:
        if not md or md+0x58 > len(data):
            continue
        for k in range(_TEX_SLOT_COUNT):
            p=_u32(data,md+0x18+k*8)
            n=_name(data,p) if p and p+8 <= len(data) else ''
            if n and n not in names:
                names.append(n)
    return names

def _texpack_candidates(paths, exclude):
    """Other .texpack files that may already hold the textures (e.g. object_bayo.texpack)."""
    out=[]
    for p in paths:
        p=os.path.abspath(p)
        if os.path.isfile(p) and p != exclude and p not in out:
            out.append(p)
    folders=[]
    for p in paths:
        d=os.path.dirname(os.path.abspath(p))
        if d not in folders:
            folders.append(d)
    for d in folders:
        try:
            names=sorted(os.listdir(d))
        except OSError:
            continue
        for fn in names:
            fp=os.path.abspath(os.path.join(d,fn))
            if fn.lower().endswith('.texpack') and os.path.isfile(fp) and fp != exclude and fp not in out:
                out.append(fp)
    return out

# ── DDS safety ─────────────────────────────────────────────────────
#  Shrek.exe parses TexPack DDS itself (0x005DB850) and creates the D3D
#  texture at 0x005DAB40 WITHOUT checking CreateTexture's result.  Direct3D
#  rejects DXT surfaces whose size is not a multiple of 4 (e.g. 64x250), so
#  such a texture leaves a NULL surface behind and the game crashes when it
#  uploads/binds it.  Non-power-of-two sizes are also unsafe on the game's
#  POW2-only path.  Offending DXT textures are resampled to the next
#  power-of-two size here.

_DXT_BLOCK_BYTES={b'DXT1':8,b'DXT2':16,b'DXT3':16,b'DXT4':16,b'DXT5':16}

def _is_pow2(n):
    return n >= 1 and (n & (n-1)) == 0

def _next_pow2(n):
    p=4
    while p < n:
        p <<= 1
    return p

def _dxt_decode_rgba(np, raw, w, h, fourcc):
    bb=_DXT_BLOCK_BYTES[fourcc]
    bx=(w+3)//4; by=(h+3)//4
    blk=np.frombuffer(raw[:bx*by*bb],dtype=np.uint8).reshape(by*bx,bb)
    col=blk[:,bb-8:]
    c0=col[:,0].astype(np.uint32)|(col[:,1].astype(np.uint32)<<8)
    c1=col[:,2].astype(np.uint32)|(col[:,3].astype(np.uint32)<<8)
    idx=(col[:,4].astype(np.uint32)|(col[:,5].astype(np.uint32)<<8)|
         (col[:,6].astype(np.uint32)<<16)|(col[:,7].astype(np.uint32)<<24))
    def rgb(c):
        return np.stack([((c>>11)&31)*255.0/31,((c>>5)&63)*255.0/63,(c&31)*255.0/31],-1)
    p0=rgb(c0); p1=rgb(c1)
    four=(c0>c1) | (fourcc!=b'DXT1')
    p2=np.where(four[:,None],(2*p0+p1)/3,(p0+p1)/2)
    p3=np.where(four[:,None],(p0+2*p1)/3,0.0)
    pal=np.stack([p0,p1,p2,p3],1)                                # n,4,3
    alpha_pal=np.full((len(blk),4),255.0)
    alpha_pal[:,3]=np.where(four,255.0,0.0)
    sel=np.stack([(idx>>(2*i))&3 for i in range(16)],1)          # n,16
    n=np.arange(len(blk))[:,None]
    rgbpx=pal[n,sel]                                            # n,16,3
    apx=alpha_pal[n,sel]                                        # n,16
    if fourcc in (b'DXT2',b'DXT3'):
        a=blk[:,:8]
        nib=np.stack([(a[:,i//2]>>(4*(i%2)))&15 for i in range(16)],1)
        apx=nib*17.0
    elif fourcc in (b'DXT4',b'DXT5'):
        a0=blk[:,0].astype(np.float64); a1=blk[:,1].astype(np.float64)
        bits=np.zeros(len(blk),dtype=np.uint64)
        for i in range(6):
            bits|=blk[:,2+i].astype(np.uint64)<<np.uint64(8*i)
        ai=np.stack([(bits>>np.uint64(3*i))&np.uint64(7) for i in range(16)],1).astype(np.int64)
        eight=a0>a1
        ap=np.zeros((len(blk),8))
        ap[:,0]=a0; ap[:,1]=a1
        for i in range(1,7):
            ap[:,i+1]=np.where(eight,((7-i)*a0+i*a1)/7,0)
        for i in range(1,5):
            ap[:,i+1]=np.where(eight,ap[:,i+1],((5-i)*a0+i*a1)/5)
        ap[:,6]=np.where(eight,ap[:,6],0.0)
        ap[:,7]=np.where(eight,ap[:,7],255.0)
        apx=ap[n,ai]
    px=np.concatenate([rgbpx,apx[...,None]],-1).reshape(by,bx,4,4,4)
    img=px.transpose(0,2,1,3,4).reshape(by*4,bx*4,4)
    return img[:h,:w]

def _dxt_encode(np, img, fourcc):
    H,W=img.shape[:2]
    by=H//4; bx=W//4
    px=img.reshape(by,4,bx,4,4).transpose(0,2,1,3,4).reshape(by*bx,16,4)
    rgbv=px[...,:3]; av=px[...,3]
    dxt1_alpha=(fourcc==b'DXT1') & (av<128).any(1)
    mx=rgbv.max(1); mn=rgbv.min(1)
    def q565(c):
        c=np.clip(np.rint(c),0,255).astype(np.uint32)
        return ((c[:,0]*31+127)//255<<11)|((c[:,1]*63+127)//255<<5)|((c[:,2]*31+127)//255)
    e0=q565(mx); e1=q565(mn)
    swap=e0<e1
    e0,e1=np.where(swap,e1,e0),np.where(swap,e0,e1)
    # 3-colour mode (DXT1 with transparency) needs c0 <= c1
    c0=np.where(dxt1_alpha,e1,e0); c1=np.where(dxt1_alpha,e0,e1)
    def rgb(c):
        return np.stack([((c>>11)&31)*255.0/31,((c>>5)&63)*255.0/63,(c&31)*255.0/31],-1)
    p0=rgb(c0); p1=rgb(c1)
    four=c0>c1
    p2=np.where(four[:,None],(2*p0+p1)/3,(p0+p1)/2)
    p3=np.where(four[:,None],(p0+2*p1)/3,1e9)
    pal=np.stack([p0,p1,p2,p3],1)
    d=((rgbv[:,:,None,:]-pal[:,None,:,:])**2).sum(-1)            # n,16,4
    sel=d.argmin(-1).astype(np.uint32)
    sel=np.where(dxt1_alpha[:,None] & (av<128),3,sel)
    sel=np.where((c0==c1)[:,None] & ~(dxt1_alpha[:,None] & (av<128)),0,sel)
    idx=np.zeros(len(px),dtype=np.uint32)
    for i in range(16):
        idx|=sel[:,i]<<(2*i)
    color=np.zeros((len(px),8),dtype=np.uint8)
    color[:,0]=c0&255; color[:,1]=c0>>8; color[:,2]=c1&255; color[:,3]=c1>>8
    for i in range(4):
        color[:,4+i]=(idx>>(8*i))&255
    if fourcc==b'DXT1':
        return color.tobytes()
    alpha=np.zeros((len(px),8),dtype=np.uint8)
    if fourcc in (b'DXT2',b'DXT3'):
        nib=np.clip((av*15+127)//255,0,15).astype(np.uint8)
        for i in range(8):
            alpha[:,i]=nib[:,2*i]|(nib[:,2*i+1]<<4)
    else:
        a0=np.clip(np.rint(av.max(1)),0,255); a1=np.clip(np.rint(av.min(1)),0,255)
        ap=np.stack([a0,a1]+[((7-i)*a0+i*a1)/7 for i in range(1,7)],1)
        ai=np.abs(av[:,:,None]-ap[:,None,:]).argmin(-1).astype(np.uint64)
        ai=np.where((a0==a1)[:,None],np.uint64(0),ai)
        bits=np.zeros(len(px),dtype=np.uint64)
        for i in range(16):
            bits|=ai[:,i]<<np.uint64(3*i)
        alpha[:,0]=a0.astype(np.uint8); alpha[:,1]=a1.astype(np.uint8)
        for i in range(6):
            alpha[:,2+i]=((bits>>np.uint64(8*i))&np.uint64(255)).astype(np.uint8)
    return np.concatenate([alpha,color],1).tobytes()

def _game_safe_dds(name, blob):
    """Return (dds_bytes, note).  note is '' when the texture was already safe."""
    if blob[:4] != b'DDS ' or len(blob) < 128 or struct.unpack_from('<I',blob,4)[0] != 0x7C:
        return blob,''
    h,w=struct.unpack_from('<II',blob,12)
    fourcc=bytes(blob[84:88])
    if _is_pow2(w) and _is_pow2(h) and w >= 4 and h >= 4:
        return blob,''
    if fourcc not in _DXT_BLOCK_BYTES:
        return blob,(f"texture '{name}' is {w}x{h}; uncompressed textures must be resized to a "
                     "power-of-two size by hand")
    try:
        import numpy as np
    except Exception:
        return blob,f"texture '{name}' is {w}x{h} and numpy is unavailable to resize it"
    bb=_DXT_BLOCK_BYTES[fourcc]
    need=((w+3)//4)*((h+3)//4)*bb
    if len(blob)-128 < need:
        return blob,f"texture '{name}' DDS data is truncated ({w}x{h} {fourcc.decode()})"
    img=_dxt_decode_rgba(np,blob[128:128+need],w,h,fourcc)
    W=_next_pow2(w); H=_next_pow2(h)
    ys=np.minimum(((np.arange(H)+0.5)*h/H).astype(np.int64),h-1)
    xs=np.minimum(((np.arange(W)+0.5)*w/W).astype(np.int64),w-1)
    out=_dxt_encode(np,img[ys][:,xs],fourcc)
    hdr=bytearray(blob[:128])
    struct.pack_into('<IIII',hdr,12,H,W,len(out),0)
    struct.pack_into('<I',hdr,28,1)                       # top level only
    flags=struct.unpack_from('<I',hdr,8)[0] | 0x80000     # DDSD_LINEARSIZE
    struct.pack_into('<I',hdr,8,flags & ~0x8)             # not DDSD_PITCH
    caps=struct.unpack_from('<I',hdr,108)[0] & ~(0x400000|0x8)
    struct.pack_into('<I',hdr,108,caps|0x1000)
    return bytes(hdr)+out,(f"texture '{name}' was {w}x{h} {fourcc.decode()} (crashes Shrek.exe); "
                          f"resized to {W}x{H}")

# ── Reflection strength ────────────────────────────────────────────
#  ShrekSkinShaderPixel_Env (ps.1.1, embedded in Shrek.exe) is:
#      tex t0 ; tex t1 ; mov r1,t0 ; mad r0, r1.a, t1, r1 ; mul_x2 r0, r0, v0
#  i.e. colour = diffuse + diffuse.ALPHA * reflection.  Retail art keeps the
#  diffuse alpha as a partial reflection mask and the reflection maps dark,
#  so the added light is ~7% (median of 169 retail materials).  Imported
#  models usually have opaque diffuse textures and bright environment maps,
#  which adds the map at full strength and swamps the base colour.  For
#  materials whose texture pair is new, a per-material copy of the
#  reflection map is darkened so the added light matches the material's
#  "Reflection strength" (0.5 * strength of the base, 0.18 -> ~9%).

_REFLECTION_GAIN = 0.35

def _dds_rgba(blob):
    """Decode a DXT DDS to float RGBA 0..255 (top level) or None."""
    if blob[:4] != b'DDS ' or len(blob) < 128:
        return None
    fourcc=bytes(blob[84:88])
    if fourcc not in _DXT_BLOCK_BYTES:
        return None
    try:
        import numpy as np
    except Exception:
        return None
    h,w=struct.unpack_from('<II',blob,12)
    need=((w+3)//4)*((h+3)//4)*_DXT_BLOCK_BYTES[fourcc]
    if len(blob)-128 < need:
        return None
    return _dxt_decode_rgba(np,blob[128:128+need],w,h,fourcc)

def _scaled_reflection_dds(blob, scale):
    import numpy as np
    img=_dds_rgba(blob)
    h,w=img.shape[:2]
    W=((w+3)//4)*4; H=((h+3)//4)*4
    pad=np.zeros((H,W,4)); pad[:h,:w]=img
    if H > h: pad[h:,:w]=img[h-1:h]
    if W > w: pad[:,w:]=pad[:,w-1:w]
    pad[...,:3]*=scale
    fourcc=bytes(blob[84:88])
    out=_dxt_encode(np,pad,fourcc)
    hdr=bytearray(blob[:128])
    struct.pack_into('<IIII',hdr,12,H,W,len(out),0)
    struct.pack_into('<I',hdr,28,1)
    return bytes(hdr)+out

def _tone_reflections(data, refl_info, pool, cache):
    """Darken new reflection maps per material so the game adds them subtly.

    refl_info: {desc: (strength, exported_tex_names, source_tex_names)}.
    Returns the number of material slots retargeted.
    """
    stats={}
    def alpha_mask(name):
        key=('a',name)
        if key not in stats:
            img=_dds_rgba(pool.get(name,b''))
            if img is None:
                stats[key]=None
            else:
                a=img[...,3]/255.0
                stats[key]=float((a*a).sum()/max(a.sum(),1e-6))
        return stats[key]
    def env_level(name):
        key=('e',name)
        if key not in stats:
            img=_dds_rgba(pool.get(name,b''))
            stats[key]=None if img is None else float(
                (0.299*img[...,0]+0.587*img[...,1]+0.114*img[...,2]).mean()/255.0)
        return stats[key]
    changed=0
    for md,(strength,names,src_names) in refl_info.items():
        names=(list(names)+['']*_TEX_SLOT_COUNT)[:_TEX_SLOT_COUNT]
        src_names=(list(src_names)+['']*_TEX_SLOT_COUNT)[:_TEX_SLOT_COUNT]
        for k in range(4):
            env=names[k+4]
            diffuse=names[k] or names[0]
            if not env or not diffuse:
                continue
            if (diffuse,env) == (src_names[k] or src_names[0],src_names[k+4]):
                continue        # untouched game material: keep retail look
            a=alpha_mask(diffuse); e=env_level(env)
            if a is None or e is None or a*e <= 1e-4:
                continue
            target=_REFLECTION_GAIN*max(0.0,min(1.0,float(strength)))
            scale=min(1.0,target/(a*e))
            if scale >= 0.97:
                continue
            pct=max(0,min(99,int(round(scale*100))))
            vname=f"{env[:22]}_r{pct:02d}"
            if vname not in pool:
                try:
                    pool[vname]=_scaled_reflection_dds(pool[env],pct/100.0)
                except Exception as exc:
                    _EXPORT_WARNINGS.append(f"reflection '{env}' could not be toned: {exc}")
                    continue
                print(f"  [R] reflection '{env}' -> '{vname}' (added light "
                      f"{a*e:.2f} -> {a*e*pct/100:.2f})")
            ptr=_append_texture_record(data,vname,{},cache)
            struct.pack_into('<I',data,md+0x18+(k+4)*8,ptr)
            changed+=1
    return changed

# ── Specular maps ──────────────────────────────────────────────────
#  Imported materials (e.g. Bayonetta's hair) can carry a UV-space specular
#  map ("*_ref") where SuperSlam expects an environment map.  ShrekSkin's
#  reflection mask is the diffuse alpha, so:
#    * opaque diffuse  -> diffuse copy with alpha = spec-map brightness, and
#                         the matching environment map ("hair_env") in the
#                         reflection slot;
#    * cut-out diffuse -> the game cannot reflect it (drawn solid), so the
#                         spec map is baked into the colour as a highlight.

_SPEC_MAP_RE = re.compile(r'(_ref|_spec|_spc|_sp)\d*$', re.I)

def _is_spec_map(name):
    return bool(name) and bool(_SPEC_MAP_RE.search(name))

def _env_for_spec(spec, pool):
    stem=re.sub(r'\d*(_ref|_spec|_spc|_sp)\d*$','',spec,flags=re.I)
    for cand in (f'{stem}_env', f'{stem}env', 'environment2', 'environment'):
        if cand in pool and not _is_spec_map(cand):
            return cand
    for cand in pool:
        if cand.lower().endswith('_env'):
            return cand
    return ''

def _resample_to(np, img, h, w):
    sh, sw = img.shape[:2]
    ys=np.minimum(((np.arange(h)+0.5)*sh/h).astype(np.int64),sh-1)
    xs=np.minimum(((np.arange(w)+0.5)*sw/w).astype(np.int64),sw-1)
    return img[ys][:,xs]

def _dxt5_from_rgba(np, template_blob, img):
    h,w=img.shape[:2]
    W=((w+3)//4)*4; H=((h+3)//4)*4
    pad=np.zeros((H,W,4)); pad[:h,:w]=img
    if H > h: pad[h:,:w]=img[h-1:h]
    if W > w: pad[:,w:]=pad[:,w-1:w]
    out=_dxt_encode(np,np.clip(pad,0,255),b'DXT5')
    hdr=bytearray(template_blob[:128])
    struct.pack_into('<IIII',hdr,12,H,W,len(out),0)
    struct.pack_into('<I',hdr,28,1)
    hdr[84:88]=b'DXT5'
    return bytes(hdr)+out

def _apply_specular_maps(data, descs, pool, cache, strengths):
    try:
        import numpy as np
    except Exception:
        return 0
    done=0
    for md in descs:
        if not md or md+0x58 > len(data):
            continue
        mat=_cstr(data,_u32(data,md)+4)
        strength=max(0.0,min(1.0,float(strengths.get(md,0.18))))
        for k in range(4):
            rptr=_u32(data,md+0x18+(k+4)*8)
            spec=_name(data,rptr) if rptr else ''
            if not _is_spec_map(spec):
                continue
            dptr=_u32(data,md+0x18+k*8)
            diffuse=_name(data,dptr) if dptr else ''
            dimg=_dds_rgba(pool.get(diffuse,b'')); simg=_dds_rgba(pool.get(spec,b''))
            if dimg is None or simg is None:
                continue
            h,w=dimg.shape[:2]
            srgb=_resample_to(np,simg,h,w)[...,:3]
            lum=0.299*srgb[...,0]+0.587*srgb[...,1]+0.114*srgb[...,2]
            lum=lum/max(float(lum.max()),1.0)
            holes=float((dimg[...,3]<=8).mean()) >= 0.01
            if not holes:
                env=_env_for_spec(spec,pool)
                if not env:
                    continue
                vname=f"{diffuse[:23]}_sm"
                if vname not in pool:
                    out=dimg.copy()
                    out[...,3]=np.clip(lum*255.0,9.0,255.0)     # >8: never read as a cut-out
                    pool[vname]=_dxt5_from_rgba(np,pool[diffuse],out)
                struct.pack_into('<I',data,md+0x18+k*8,_append_texture_record(data,vname,{},cache))
                struct.pack_into('<I',data,md+0x18+(k+4)*8,_append_texture_record(data,env,{},cache))
                print(f"  [S] material '{mat}': '{spec}' is a specular map -> mask in '{vname}' alpha, "
                      f"reflection '{env}'")
            else:
                vname=f"{diffuse[:23]}_hl"
                if vname not in pool:
                    out=dimg.copy()
                    out[...,:3]=np.clip(out[...,:3]+srgb*(0.35+0.65*strength),0,255)
                    pool[vname]=_dxt5_from_rgba(np,pool[diffuse],out)
                struct.pack_into('<I',data,md+0x18+k*8,_append_texture_record(data,vname,{},cache))
                print(f"  [S] material '{mat}': cut-out, specular '{spec}' baked into '{vname}' as a highlight")
            done+=1
    return done

# ── Game alpha rules ───────────────────────────────────────────────
#  Shrek.exe switches blend state through 0x005DDAD0:
#    * no reflection texture  -> mode 1: alpha test ON (alpha > 0 passes)
#    * reflection texture set -> mode 0: alpha test OFF, blending OFF (opaque)
#  ShrekSkin has no translucent mode at all.  So a cut-out material (chains,
#  hair cards, rings) that also has a reflection is drawn as a solid card with
#  the environment map smeared over it, and soft/translucent alpha (glass)
#  becomes solid.  Retail art never combines the two.  The exporter therefore
#  drops the reflection from cut-out materials and hard-thresholds soft alpha.

def _alpha_stats(blob):
    img=_dds_rgba(blob)
    if img is None:
        return None
    a=img[...,3]
    n=float(a.size) or 1.0
    return {'lo':float((a<=8).sum())/n,'mid':float(((a>8)&(a<248)).sum())/n,
            'mean':float(a.mean())/255.0,'img':img,'fourcc':bytes(blob[84:88])}

def _cutout_dds(blob, img, mode):
    """DXT5 copy with alpha forced to 0/255 (mode 'threshold') or 0 ('clear')."""
    import numpy as np
    h,w=img.shape[:2]
    W=((w+3)//4)*4; H=((h+3)//4)*4
    pad=np.zeros((H,W,4)); pad[:h,:w]=img
    if H > h: pad[h:,:w]=img[h-1:h]
    if W > w: pad[:,w:]=pad[:,w-1:w]
    if mode == 'clear':
        pad[...,3]=0.0
    else:
        pad[...,3]=np.where(pad[...,3]>=128.0,255.0,0.0)
    out=_dxt_encode(np,pad,b'DXT5')
    hdr=bytearray(blob[:128])
    struct.pack_into('<IIII',hdr,12,H,W,len(out),0)
    struct.pack_into('<I',hdr,28,1)
    hdr[84:88]=b'DXT5'
    return bytes(hdr)+out

def _blank_texture_record(data, cache, blank_ptr):
    if blank_ptr:
        return blank_ptr
    while len(data)%4:
        data+=b'\x00'
    ptr=len(data)
    data+=bytes(0x20)
    return ptr

def _apply_game_alpha_rules(data, descs, pool, cache, blank_ptr):
    """Make materials render with the game's real alpha behaviour."""
    stats={}
    def st(name):
        if name not in stats:
            stats[name]=_alpha_stats(pool.get(name,b''))
        return stats[name]
    fixed=0
    for md in descs:
        if not md or md+0x58 > len(data):
            continue
        mat=_cstr(data,_u32(data,md)+4)
        for k in range(4):
            dptr=_u32(data,md+0x18+k*8)
            diffuse=_name(data,dptr) if dptr else ''
            if not diffuse:
                continue
            s_=st(diffuse)
            if s_ is None:
                continue
            transparent=s_['lo']+s_['mid']
            if transparent < 0.01:
                continue                      # opaque diffuse: reflection is fine
            if s_['lo'] < 0.01 and (s_['mean'] >= 0.25 or diffuse.endswith('_sm')):
                continue                      # no holes: alpha is a shine mask, like retail
            rptr=_u32(data,md+0x18+(k+4)*8)
            refl=_name(data,rptr) if rptr else ''
            if refl:
                struct.pack_into('<I',data,md+0x18+(k+4)*8,_blank_texture_record(data,cache,blank_ptr))
                _EXPORT_WARNINGS.append(
                    f"material '{mat}': reflection '{refl}' removed - the game draws reflective "
                    f"materials fully opaque, which would hide the cut-out in '{diffuse}'")
                fixed+=1
            if s_['mid'] <= 0.02:
                continue                      # already a clean 0/255 cut-out
            # Soft/translucent alpha: the game passes ANY alpha > 0 as solid.
            mode='clear' if float((s_['img'][...,3]>=128.0).mean()) < 0.001 else 'threshold'
            vname=f"{diffuse[:23]}_{'cl' if mode=='clear' else 'ct'}"
            if vname not in pool:
                try:
                    pool[vname]=_cutout_dds(pool[diffuse],s_['img'],mode)
                except Exception as exc:
                    _EXPORT_WARNINGS.append(f"texture '{diffuse}' alpha could not be fixed: {exc}")
                    continue
            struct.pack_into('<I',data,md+0x18+k*8,_append_texture_record(data,vname,{},cache))
            if mode == 'clear':
                _EXPORT_WARNINGS.append(
                    f"material '{mat}': '{diffuse}' is translucent (alpha {s_['mean']:.2f}); the game has "
                    "no translucent skin shader, so it is exported clear instead of solid")
            fixed+=1
    return fixed

def _manifest_frame_names(blob, pool_names):
    """Frame names referenced from a non-DDS TexPack entry (animation manifest)."""
    if blob[:4] == b'DDS ':
        return []
    out=[]
    for n in pool_names:
        if n and n.encode('ascii','replace') in blob:
            out.append(n)
    return out

def _gather_texture_pool(dst_texpack, image_sources, search, needed=()):
    """Collect every available texture blob by name.

    Sources, by priority: Blender DDS/TM2/GCT images, the existing companion
    TexPack, the source TexPack, then any other TexPack in the folder.
    """
    allowed={'.dds','.tm2','.gct'}
    pool={}
    unpackable={}
    for name,path in image_sources.items():
        ext=os.path.splitext(path)[1].lower()
        if ext not in allowed:
            unpackable[name]=ext or 'unsaved'
            continue
        try:
            with open(path,'rb') as f:
                pool[name]=f.read()
        except OSError as exc:
            _EXPORT_WARNINGS.append(f"texture '{name}' could not be read: {exc}")
    old_entries=[]
    sources=([dst_texpack] if os.path.isfile(dst_texpack) else [])+list(search)
    for i,cand in enumerate(sources):
        try:
            c_endian,_h,c_entries=_read_texpack(cand)
        except Exception as exc:
            print(f"  [WARN] skipped {cand}: {exc}")
            continue
        if c_endian != '<':
            continue
        if i == 0 and cand == dst_texpack:
            old_entries=c_entries
        for t in c_entries:
            if t['name'] and t.get('data') and t['name'] not in pool:
                pool[t['name']]=t['data']
                if cand != dst_texpack and t['name'] in needed:
                    print(f"  [T] '{t['name']}' taken from {os.path.basename(cand)}")
    return pool,unpackable,old_entries

def _write_export_texpack(dst_texpack, needed, pool, unpackable, old_entries):
    """Write the TexPack beside the exported LTIM with exactly what it uses.

    Only textures referenced by the exported materials (plus frames named by
    an included animation manifest) are packed, every DDS is made game-safe,
    and nothing unrelated from the template TexPack is carried over.
    Returns (packed_names, missing_names).
    """
    final=[]
    queue=list(needed)
    while queue:
        n=queue.pop(0)
        if n in final or n not in pool:
            continue
        final.append(n)
        queue.extend(f for f in _manifest_frame_names(pool[n],pool.keys()) if f not in final)
    # Keep runtime variants that already live in this TexPack (team/recolour
    # swaps such as charming_band_r / charming_band_g / charming_armorback2):
    # the game selects them by name, no material references them.  Unrelated
    # leftovers from the template (e.g. fioceltic_* in a Bayonetta pack) go.
    def _variant_of_kept(n):
        for f in final:
            if len(n) > len(f) and n.startswith(f) and (n[len(f)] in '_-' or n[len(f)].isdigit()):
                return True
        return False
    for t in old_entries:
        n=t['name']
        if n and n not in final and n in pool and _variant_of_kept(n):
            final.append(n)
    missing=[n for n in needed if n not in pool]
    entries=[]
    for n in final:
        blob,note=_game_safe_dds(n,pool[n])
        if note:
            _EXPORT_WARNINGS.append(note)
        entries.append({'name':n,'hash':_engine_hash(n),'data':blob,'size':len(blob)})
    old_sig=[(t['name'],bytes(t.get('data',b''))) for t in old_entries]
    new_sig=[(t['name'],t['data']) for t in entries]
    if entries and new_sig != old_sig:
        backup=dst_texpack+'.bak'
        if os.path.isfile(dst_texpack) and not os.path.isfile(backup):
            import shutil
            shutil.copy2(dst_texpack,backup)
            print(f"  [BACKUP] {backup}")
        dropped=[t['name'] for t in old_entries if t['name'] not in final]
        _write_texpack(dst_texpack,'<',bytearray(b'KPXT'+struct.pack('<III',1,0,0)),entries)
        print(f"  [T] {os.path.basename(dst_texpack)}: {len(entries)} texture(s) packed"
              + (f", {len(dropped)} unused removed" if dropped else ""))
    for n in missing:
        if n in unpackable:
            _EXPORT_WARNINGS.append(f"texture '{n}' is a {unpackable[n]} image in Blender; save it as "
                                    "DDS so it can be packed into the TexPack")
        else:
            _EXPORT_WARNINGS.append(f"texture '{n}' is not in {os.path.basename(dst_texpack)} or any other "
                                    ".texpack in the folder; the game will draw it untextured")
    return final,missing

def _rename_material_slot(data, old_mat, new_mat, submesh_header):
    new_mat=str(new_mat or '').strip()[:63] or old_mat
    if not new_mat or new_mat == old_mat:
        return old_mat
    row,md,_old_mr=_mat_row_desc(data,old_mat)
    if row is None or md is None:
        return old_mat
    mr=_append_name_record(data,new_mat)
    struct.pack_into('<I',data,row+8,mr)
    struct.pack_into('<I',data,md+0x00,mr)
    if submesh_header:
        struct.pack_into('<I',data,submesh_header+0x00,mr)
    print(f"  [M] material '{old_mat}' -> '{new_mat}'")
    return new_mat

def _rename_mesh_slot(data, old_mn, new_mn):
    new_mn=str(new_mn or '').strip()[:63] or old_mn
    if not new_mn or new_mn == old_mn:
        return old_mn
    tc=_u32(data,0x08); to=_u32(data,0x0C)
    changed=False
    mr=_append_name_record(data,new_mn)
    for i in range(tc):
        base=to+i*12
        if data[base+3] != 0x02:
            continue
        if _cstr(data,_u32(data,base+8)+4) == old_mn:
            struct.pack_into('<I',data,base+8,mr)
            changed=True
    if changed:
        print(f"  [N] mesh '{old_mn}' -> '{new_mn}'")
        return new_mn
    return old_mn

def _group_bone_index(name):
    m=_BONE_NAME_RE.search(name)
    return int(m.group(1)) if m else None

def _clean_bone_group_name(name):
    n=str(name or '').split('|')[-1].split(':')[-1]
    n=re.sub(r'\.\d{3}$','',n)
    return n

def _bone_name_aliases(name):
    n=_clean_bone_group_name(name)
    aliases=[n]
    low=n.lower()
    if low != n:
        aliases.append(low)
    # Some tools/users spell the lower-lid pair as lidlr/lidrr while the
    # game skeleton stores lidrl/lidll. Try both swapped suffix orders.
    if low.endswith('lidlr'):
        aliases.append(n[:-2]+'rl')
    if low.endswith('lidrl'):
        aliases.append(n[:-2]+'lr')
    if low.endswith('lidrr'):
        aliases.append(n[:-2]+'ll')
    if low.endswith('lidll'):
        aliases.append(n[:-2]+'rr')
    return aliases

def _song_bone_name_map(src, global_bone_pos=None):
    song_path=os.path.join(os.path.dirname(src),'song.bin')
    if not os.path.isfile(song_path):
        return {}
    limit=len(global_bone_pos) if global_bone_pos else None
    names,_parents=_parse_song_skeleton(song_path,limit)
    out={}
    for gi,name in names.items():
        out[name]=gi
        out[name.lower()]=gi
    return out

def _custom_bone_map(obj):
    raw=None
    for mod in getattr(obj,'modifiers',[]):
        if getattr(mod,'type','') == 'ARMATURE' and getattr(mod,'object',None):
            raw=mod.object.get('ltimesh_bone_map')
            if raw:
                break
    if not raw and obj.parent and getattr(obj.parent,'type','') == 'ARMATURE':
        raw=obj.parent.get('ltimesh_bone_map')
    if not raw:
        raw=obj.get('ltimesh_bone_map')
    if not raw and obj.parent:
        raw=obj.parent.get('ltimesh_bone_map')
    if not raw:
        return {}
    try:
        return {str(k):int(v) for k,v in json.loads(raw).items()}
    except Exception:
        return {}

def _group_bone_map(obj, fallback_names=None):
    custom=_custom_bone_map(obj)
    fallback_names=fallback_names or {}
    out={}
    for vg in obj.vertex_groups:
        b=None
        for alias in _bone_name_aliases(vg.name):
            b=custom.get(alias)
            if b is None:
                b=fallback_names.get(alias)
            if b is not None:
                break
        if b is None:
            b=_group_bone_index(vg.name)
        if b is not None:
            out[vg.index]=b
    return out

def _print_weight_map_probe(obj, group_bones):
    probe={'bone_r_forearm','bone_l_forearm','bone_r_thigh','bone_l_thigh',
           'bone_r_calf','bone_l_calf','bone_r_heel','bone_l_heel',
           'bone_r_ball','bone_l_ball','bone_lidll','bone_lidrl',
           'bone_eyelidl','bone_eyelidr'}
    rows=[]
    for vg in obj.vertex_groups:
        if vg.name in probe and vg.index in group_bones:
            rows.append(f"{vg.name}->{group_bones[vg.index]}")
    if rows:
        print(f"  [M] {obj.name} bone map: "+", ".join(rows))
    suspect={20,21,22,23,25,26,27,28,35,36,61,62,87,88,107,108}
    by_global=defaultdict(list)
    for vg in obj.vertex_groups:
        gb=group_bones.get(vg.index)
        if gb in suspect:
            by_global[gb].append(vg.name)
    for gb,names in sorted(by_global.items()):
        print(f"  [M] {obj.name} global {gb}: "+", ".join(names[:12]))

def _print_weight_extent_probe(obj):
    probe={'bone_r_forearm','bone_l_forearm','bone_r_thigh','bone_l_thigh',
           'bone_r_calf','bone_l_calf','bone_r_heel','bone_l_heel',
           'bone_r_ball','bone_l_ball','bone_lidll','bone_lidrl',
           'bone_eyelidl','bone_eyelidr'}
    group_names={vg.index:vg.name for vg in obj.vertex_groups if vg.name in probe}
    if not group_names:
        return
    pts={name:[] for name in group_names.values()}
    for v in obj.data.vertices:
        co=obj.matrix_basis @ v.co
        for ge in v.groups:
            name=group_names.get(ge.group)
            if name and ge.weight > 0.001:
                pts[name].append((co.x,co.y,co.z,ge.weight))
    for name,vals in sorted(pts.items()):
        if not vals:
            continue
        xs=[p[0] for p in vals]; ys=[p[1] for p in vals]; zs=[p[2] for p in vals]
        mw=max(p[3] for p in vals)
        print(f"  [G] {obj.name}.{name}: {len(vals)}v max={mw:.3f} "
              f"bbox=({min(xs):.3f},{max(xs):.3f}; "
              f"{min(ys):.3f},{max(ys):.3f}; {min(zs):.3f},{max(zs):.3f})")

def _warn_unmapped_weight_groups(obj, group_bones):
    names={vg.index:vg.name for vg in obj.vertex_groups}
    used=set()
    for v in obj.data.vertices:
        for ge in v.groups:
            if ge.weight > 0.0:
                used.add(ge.group)
    missing=[names.get(i,str(i)) for i in sorted(used) if i not in group_bones]
    if missing:
        print(f"  [WARN] {obj.name}: unmapped weighted bone group(s): "
              +", ".join(missing[:40]))

def _safe_skin():
    return [0,255,255,255],[1.0,0.0,0.0,0.0]

def _vertex_skin(obj, sm, vi, group_bones, allow_safe=False):
    if sm.stride not in _SKIN_STRIDES or not sm.bone_indices or vi >= len(obj.data.vertices):
        return None
    remap=_get_remap(sm,vi)
    inv={gb:li for li,gb in enumerate(remap)} if remap else None
    acc={}
    for ge in obj.data.vertices[vi].groups:
        gb=group_bones.get(ge.group)
        if gb is None or ge.weight <= 0.0:
            continue
        if inv is not None:
            li=inv.get(gb)
            if li is None:
                continue
        else:
            li=gb
        if 0 <= li < 255:
            acc[li]=acc.get(li,0.0)+float(ge.weight)
    if not acc:
        return _safe_skin() if allow_safe else None
    items=sorted(acc.items(), key=lambda x:x[1], reverse=True)[:4]
    total=sum(w for _li,w in items)
    if total <= 0.0:
        return _safe_skin() if allow_safe else None
    inds=[li for li,_w in items]
    wts=[w/total for _li,w in items]
    while len(inds)<4:
        inds.append(255); wts.append(0.0)
    return inds,wts

def _pack_skin_into_vertex(data, base, st, skin):
    if skin is None:
        return
    idx_offs=_bone_idx_offs_for_stride(st)
    wt_off=_bone_weight_off_for_stride(st)
    inds,wts=skin
    for slot,li in enumerate(inds):
        struct.pack_into('<f',data,base+idx_offs[slot],float(li))
    for slot,w in enumerate(wts):
        struct.pack_into('<f',data,base+wt_off+slot*4,float(w))

def _pack_skin_into_extra(extra, st, skin):
    if skin is None:
        return extra
    ex=bytearray(extra)
    idx_offs=_bone_idx_offs_for_stride(st)
    wt_off=_bone_weight_off_for_stride(st)
    if len(ex) < wt_off-12+16:
        return extra
    inds,wts=skin
    for slot,li in enumerate(inds):
        struct.pack_into('<f',ex,idx_offs[slot]-12,float(li))
    for slot,w in enumerate(wts):
        struct.pack_into('<f',ex,wt_off-12+slot*4,float(w))
    return bytes(ex)

def _pack_u8_bones(vals):
    out=[]
    for v in vals[:4]:
        out.append(0xFF if v is None or v == 255 else max(0,min(254,int(v))))
    while len(out)<4:
        out.append(0xFF)
    return out[0] | (out[1]<<8) | (out[2]<<16) | (out[3]<<24)

def _append_stream_descriptor(data, payload, magic=0x00080000):
    while len(data)%4:
        data+=b'\x00'
    desc=len(data)
    data+=struct.pack('<4I',desc+16,len(payload),magic,0)+payload
    return desc

def _descriptor_payload(data, desc):
    if not desc or desc+16 > len(data):
        return b''
    ptr=_u32(data,desc)
    size=_u32(data,desc+4)
    if not ptr or ptr+size > len(data):
        return b''
    return bytes(data[ptr:ptr+size])

def _build_aux_stream(data, sm, srcv, count):
    """Rebuild the auxiliary +0x3C stream by carrying source records over.

    For the character meshes this stream is 24 bytes per vertex and appears to
    hold precomputed tangent/lighting data.  It is not derivable from LTIM
    geometry alone, so preserve nearest-source records when vertex counts
    change instead of leaving the old stream count attached to the new mesh.
    """
    desc=_u32(data,sm._header+0x3C)
    payload=_descriptor_payload(data,desc)
    if not payload or sm._vert_count <= 0:
        return b''
    stride=len(payload)//sm._vert_count
    if stride <= 0 or stride*sm._vert_count != len(payload):
        return b''
    out=bytearray()
    for i in range(count):
        src=srcv[i] if i < len(srcv) else 0
        src=max(0,min(sm._vert_count-1,int(src)))
        out+=payload[src*stride:(src+1)*stride]
    return bytes(out)

def _build_render_stream(P, N, local_skins, palette):
    """Build the explicit +0x40 render stream used by the game.

    The +0x34 stream stores bone indices as floats in local-palette space.
    The +0x40 stream packs global bone ids as bytes, then weights, then the
    local byte indices.  Leaving this stream pointed at the original data makes
    the game draw/skin old vertices with new index buffers.
    """
    out=bytearray()
    for vi,(x,y,z) in enumerate(P):
        nx,ny,nz=(N[vi] if vi < len(N) else (0.0,0.0,1.0))
        skin=local_skins[vi] if local_skins and vi < len(local_skins) else _safe_skin()
        inds,wts=skin
        globals_=[]
        for li in inds:
            if li == 255 or not palette or li >= len(palette):
                globals_.append(255)
            else:
                globals_.append(palette[li])
        out+=struct.pack('<3fI3fI',x,y,z,0,nx,ny,nz,0)
        out+=struct.pack('<I4fIII',_pack_u8_bones(globals_),
                         float(wts[0]),float(wts[1]),float(wts[2]),float(wts[3]),
                         _pack_u8_bones(inds),0x000000FF,0xCDCDCDCD)
    return bytes(out)

def _vertex_global_skin(obj, vi, group_bones):
    if vi >= len(obj.data.vertices):
        return None
    acc={}
    for ge in obj.data.vertices[vi].groups:
        gb=group_bones.get(ge.group)
        if gb is None or ge.weight <= 0.0:
            continue
        acc[gb]=acc.get(gb,0.0)+float(ge.weight)
    if not acc:
        return None
    items=sorted(acc.items(), key=lambda x:x[1], reverse=True)[:4]
    total=sum(w for _gb,w in items)
    if total <= 0.0:
        return None
    return [(gb,w/total) for gb,w in items]

def _vertex_global_bones(obj, vi, group_bones):
    if vi >= len(obj.data.vertices):
        return set()
    out=set()
    for ge in obj.data.vertices[vi].groups:
        gb=group_bones.get(ge.group)
        if gb is not None and ge.weight > 0.0:
            out.add(gb)
    return out

def _pack_remap_table(data, globals_):
    while len(data)%4:
        data+=b'\x00'
    ptr=len(data)
    vals=list(globals_)
    for i in range(0,len(vals),2):
        a=int(vals[i]) & 0xFFFF
        b=int(vals[i+1]) & 0xFFFF if i+1 < len(vals) else 0xFFFF
        data+=struct.pack('<I',a | (b << 16))
    return ptr

def _rewrite_single_palette(data, sm, globals_):
    if sm.stride != 64 or not globals_:
        return False,{}
    if len(globals_) > 255:
        raise RuntimeError(f"{sm.mesh_name}.{sm.mat_name}: {len(globals_)} bones exceeds 255-bone local palette")
    ptr=_pack_remap_table(data,globals_)
    struct.pack_into('<I',data,sm._header+0x08,len(globals_))
    struct.pack_into('<I',data,sm._header+0x0C,ptr)
    struct.pack_into('<I',data,sm._header+0x44,0)
    struct.pack_into('<I',data,sm._header+0x48,0)
    return True,{gb:i for i,gb in enumerate(globals_)}

def _local_skin_from_globals(global_skin, local_map):
    if not global_skin:
        return None
    inds=[]; wts=[]
    for gb,w in global_skin[:4]:
        li=local_map.get(gb)
        if li is None:
            continue
        inds.append(li); wts.append(w)
    if not inds:
        return None
    total=sum(wts)
    if total <= 0.0:
        return None
    wts=[w/total for w in wts]
    while len(inds)<4:
        inds.append(255); wts.append(0.0)
    return inds,wts

def _armature_from_export(objs):
    for obj in objs:
        if obj.type == 'ARMATURE':
            return obj
    for obj in objs:
        if obj.type != 'MESH':
            continue
        for mod in obj.modifiers:
            if mod.type == 'ARMATURE' and mod.object:
                return mod.object
    return None

def _mesh_for_armature(objs, arm):
    for obj in objs:
        if obj.type != 'MESH':
            continue
        for mod in obj.modifiers:
            if mod.type == 'ARMATURE' and mod.object == arm:
                return obj
    for obj in objs:
        if obj.type == 'MESH':
            return obj
    return None

def _bone_global_from_name(name, fallback_names=None):
    fallback_names=fallback_names or {}
    for alias in _bone_name_aliases(name):
        if alias in fallback_names:
            return fallback_names[alias]
    return _group_bone_index(name)

def _ltim_matrix_translation_from_bone(bone, arm_obj=None, mesh_obj=None):
    m=bone.matrix_local
    if arm_obj is not None and mesh_obj is not None:
        try:
            # Vertices are exported as (mesh.matrix_basis @ vertex.co), not as
            # Blender world coordinates.  Only the translation is safe to copy
            # from Blender here: LTIM stores bind matrices which the game
            # normalizes/inverts at load time, while Blender-generated bone roll
            # is not the original game bind orientation.
            m=mesh_obj.matrix_basis @ mesh_obj.matrix_world.inverted() @ arm_obj.matrix_world @ bone.matrix_local
        except Exception:
            m=bone.matrix_local
    return float(m[0][3]), float(m[1][3]), float(m[2][3])

def _write_armature_positions(data, objs, fallback_names=None):
    arm=_armature_from_export(objs)
    if not arm:
        return
    mesh_obj=_mesh_for_armature(objs,arm)
    mats={}
    for b in arm.data.bones:
        gi=_bone_global_from_name(b.name,fallback_names)
        if gi is None:
            continue
        mats[gi]=_ltim_matrix_translation_from_bone(b,arm,mesh_obj)
    if not mats:
        return
    tc=_u32(data,0x08); to=_u32(data,0x0C)
    written=0
    max_delta=0.0
    max_rot_delta=0.0
    for i in range(tc):
        base=to+i*12
        if data[base+3] != 0x02:
            continue
        do=_u32(data,base+4)
        n=_u32(data,do+0x10)
        ptr=_u32(data,do+0x14)
        if n == 0 or ptr + n*64 > len(data):
            continue
        for gi,m in mats.items():
            if gi < n:
                old=struct.unpack_from('<16f',data,ptr+gi*64)
                max_delta=max(max_delta,math.dist(old[12:15],m))
                # Preserve the original game bind orientation.  Replacing it
                # with Blender bone roll produced max_rot_delta≈2.0 and broken
                # in-game skinning even when the weights were correct.
                if max(abs(old[12+k]-m[k]) for k in range(3)) > 1e-5:
                    struct.pack_into('<3f',data,ptr+gi*64+48,*m)
                    written += 1
    if written:
        print(f"  [B] armature bind translations updated ({written}), "
              f"max_pos_delta={max_delta:.4f}; bind orientations preserved")
    else:
        print(f"  [B] armature bind matrices preserved; max_pos_delta={max_delta:.4f}")

def _append_empty_vertex_descriptor(data):
    while len(data)%4:
        data+=b'\x00'
    ptr=len(data)
    data+=struct.pack('<4I',ptr+16,0,0x00080000,0)
    return ptr

def _disable_submesh(data, sm, empty_vd):
    h=int(getattr(sm,'_header',0) or 0)
    if not h or h+0x64 > len(data):
        return False
    s=_sentinel(data,_u32(data,h+0x60))
    if s:
        # A zero face-size makes the vertex descriptor start at face_offset.
        # Keep that pointer valid; leaving it on old triangle bytes makes
        # some runtime paths read garbage vertex-buffer pointers for deleted
        # submeshes, which shows up as long random spikes.
        struct.pack_into('<I',data,s-8,empty_vd)
        struct.pack_into('<I',data,s-4,0)
    struct.pack_into('<I',data,h+0x2C,0)
    struct.pack_into('<I',data,h+0x4C,0)
    return True

def _rewrite_batch_ranges(data, sm, new_vc):
    if sm.stride != 64 or not sm._add_ptr or sm._add_count <= 0 or new_vc <= 0:
        return False
    old=[]
    for k in range(sm._add_count):
        off=sm._add_ptr+k*28
        if off+16 > len(data):
            return False
        old.append(_u32(data,off+12))
    total=sum(c for c in old if c > 0)
    if total <= 0:
        total=sm._vert_count or new_vc
        old=[1 for _ in old]
    start=0
    remaining=new_vc
    for k,count in enumerate(old):
        off=sm._add_ptr+k*28
        if k == sm._add_count-1:
            new_count=remaining
        else:
            new_count=max(0, round(new_vc * (count / total)))
            new_count=min(new_count, remaining)
        struct.pack_into('<I',data,off+8,start)
        struct.pack_into('<I',data,off+12,new_count)
        start += new_count
        remaining -= new_count
    return True

def _nearest_original_indices(sm, positions):
    out=[]
    if not sm.verts:
        return [0 for _p in positions]
    for p in positions:
        px,py,pz=p
        best_i=0; best_d=None
        for i,v in enumerate(sm.verts):
            dx=px-v[0]; dy=py-v[1]; dz=pz-v[2]
            d=dx*dx+dy*dy+dz*dz
            if best_d is None or d<best_d:
                best_i=i; best_d=d
        out.append(best_i)
    return out

def _palette_from_global_skins(global_skins):
    out=[]
    seen=set()
    for skin in global_skins:
        if not skin:
            continue
        for gb,_w in skin:
            if gb not in seen:
                seen.add(gb); out.append(gb)
    return out

def _object_global_skins(obj, source_indices, group_bones):
    if not group_bones:
        return []
    out=[]
    for vi in source_indices:
        out.append(_vertex_global_skin(obj,vi,group_bones))
    return out

def _object_global_bones(obj, source_indices, group_bones):
    out=[]
    for vi in source_indices:
        out.append(_vertex_global_bones(obj,vi,group_bones))
    return out

def _palette_from_global_bones(global_bones):
    used=set()
    for bones in global_bones:
        used.update(bones or set())
    return sorted(used)

def _rewrite_palette_for_skins(data, sm, global_skins, global_bones=None):
    used=_palette_from_global_bones(global_bones) if global_bones is not None else sorted(_palette_from_global_skins(global_skins))
    if not used:
        return None
    palette=list(used)
    print(f"  [U] {sm.mesh_name}.{sm.mat_name} used bones: "+",".join(str(x) for x in palette))
    _ok,local_map=_rewrite_single_palette(data,sm,palette)
    return [_local_skin_from_globals(skin,local_map) for skin in global_skins],palette


def _rewrite_existing_batch_palettes(data, sm, global_skins, global_bones, max_batch_bones=24):
    """Rewrite weights without collapsing an existing multi-draw submesh.

    Some PC LTIM submeshes store two or more independent draw ranges in the
    +0x44/+0x48 batch table.  Their face strips are intentionally concatenated
    without a degenerate restart between ranges because Shrek.exe submits each
    range separately.  Replacing that table with a single palette makes the
    renderer continue the strip across the boundary, producing one enormous
    triangle between otherwise unrelated parts such as Shrek's left and right
    palms.

    Preserve the original vertex and face ranges, rebuild only the full/batch
    bone-remap tables, and repack each vertex against the palette for the batch
    that owns it.  Return None when the edited weights no longer fit the source
    ranges so the caller can use the full rebuilt-stream path instead.
    """
    if (sm.stride != 64 or sm._add_count <= 1 or not sm._add_ptr or
            not sm.bone_batches or len(sm.bone_batches) != sm._add_count):
        return None
    if len(global_skins) != sm._vert_count or len(global_bones) != sm._vert_count:
        return None

    used=_palette_from_global_bones(global_bones)
    if not used:
        return None
    full_map={gb:i for i,gb in enumerate(used)}
    converted=[None]*sm._vert_count
    batch_palettes=[]

    for batch_index,(start_v,end_v,_old_remap) in enumerate(sm.bone_batches):
        start_v=max(0,int(start_v)); end_v=min(sm._vert_count,int(end_v))
        if start_v >= end_v:
            return None
        batch_used=set()
        for vi in range(start_v,end_v):
            batch_used.update(global_bones[vi] or set())
        palette=sorted(batch_used)
        if not palette or len(palette) > max_batch_bones:
            return None
        local_map={gb:i for i,gb in enumerate(palette)}
        for vi in range(start_v,end_v):
            local=_local_skin_from_globals(global_skins[vi],local_map)
            if local is None and global_skins[vi]:
                return None
            converted[vi]=local or _safe_skin()
        batch_palettes.append(palette)

    if any(skin is None for skin in converted):
        return None

    full_ptr=_pack_remap_table(data,used)
    struct.pack_into('<I',data,sm._header+0x08,len(used))
    struct.pack_into('<I',data,sm._header+0x0C,full_ptr)
    # Keep +0x44/+0x48 and every original start/count field intact.  Only the
    # palette count/pointer pair changes.
    for batch_index,palette in enumerate(batch_palettes):
        rem_ptr=_pack_remap_table(data,[full_map[gb] for gb in palette])
        off=sm._add_ptr+batch_index*28
        if off+28 > len(data):
            return None
        struct.pack_into('<II',data,off,len(palette),rem_ptr)

    print(f"  [B] preserved {sm._add_count} PC draw batch(es) for "
          f"{sm.mesh_name}.{sm.mat_name}; no cross-strip connector")
    return converted,used

def _rigid_root_skins(data, sm, count, obj_name, reason):
    _rewrite_single_palette(data,sm,[0])
    print(f"  [WARN] {obj_name}: {reason}; exported rigid on bone 0")
    return [_safe_skin() for _i in range(count)],[0]

def _print_packed_skin_probe(obj_name, P, local_skins, palette):
    if not local_skins or not palette:
        return
    probe={'bone_r_forearm':61,'bone_l_forearm':35,'bone_r_thigh':20,
           'bone_l_thigh':25,'bone_eyelidl':87,'bone_eyelidr':88,
           'bone_lidll':107,'bone_lidrl':108}
    for name,gb in probe.items():
        pts=[]
        for vi,skin in enumerate(local_skins):
            if not skin:
                continue
            inds,wts=skin
            for li,w in zip(inds,wts):
                if li == 255 or w <= 0.001:
                    continue
                if 0 <= li < len(palette) and palette[li] == gb:
                    pts.append((P[vi],w)); break
        if not pts:
            continue
        xs=[p[0][0] for p in pts]; ys=[p[0][1] for p in pts]; zs=[p[0][2] for p in pts]
        print(f"  [P] {obj_name}.{name}: {len(pts)}v "
              f"bbox=({min(xs):.3f},{max(xs):.3f}; "
              f"{min(ys):.3f},{max(ys):.3f}; {min(zs):.3f},{max(zs):.3f})")

def _print_global_skin_probe(obj_name, P, global_skins):
    probe={'bone_r_forearm':61,'bone_l_forearm':35,'bone_r_thigh':20,
           'bone_l_thigh':25,'bone_r_calf':21,'bone_l_calf':26,
           'bone_r_heel':22,'bone_l_heel':27,'bone_r_ball':23,
           'bone_l_ball':28,'bone_eyelidl':87,'bone_eyelidr':88,
           'bone_lidll':107,'bone_lidrl':108}
    for name,gb in probe.items():
        pts=[]
        for vi,skin in enumerate(global_skins):
            for sgb,w in (skin or []):
                if sgb == gb and w > 0.001:
                    pts.append((P[vi],w)); break
        if not pts:
            continue
        xs=[p[0][0] for p in pts]; ys=[p[0][1] for p in pts]; zs=[p[0][2] for p in pts]
        print(f"  [P] {obj_name}.{name}: {len(pts)}v "
              f"bbox=({min(xs):.3f},{max(xs):.3f}; "
              f"{min(ys):.3f},{max(ys):.3f}; {min(zs):.3f},{max(zs):.3f})")

def _skin_bones(skin):
    return {gb for gb,w in (skin or []) if w > 0.001}

def _prepare_batched_skin(data, sm, P, U, N, global_skins, global_bones, tris, max_batch_bones=24):
    used=_palette_from_global_bones(global_bones)
    if not used:
        return None
    full_map={gb:i for i,gb in enumerate(used)}
    print(f"  [U] {sm.mesh_name}.{sm.mat_name} used bones: "+",".join(str(x) for x in used))
    batches=[]; cur_tris=[]; cur_bones=set()
    for tri in tris:
        tb=set()
        for vi in tri:
            if 0 <= vi < len(global_bones):
                tb.update(global_bones[vi])
        if cur_tris and len(cur_bones | tb) > max_batch_bones:
            batches.append((cur_tris,cur_bones))
            cur_tris=[]; cur_bones=set()
        cur_tris.append(tri); cur_bones.update(tb)
    if cur_tris:
        batches.append((cur_tris,cur_bones))
    if len(batches) <= 1:
        palette=used
        _ok,local_map=_rewrite_single_palette(data,sm,palette)
        return P,U,N,[_local_skin_from_globals(s,local_map) for s in global_skins],_enc(tris),palette,None

    outP=[]; outU=[]; outN=[]; outS=[]; strip=[]; batch_infos=[]
    for btris,bbones in batches:
        bpalette=sorted(bbones)
        local_map={gb:i for i,gb in enumerate(bpalette)}
        vmap={}
        start_v=len(outP)
        start_f=len(strip)
        local_tris=[]
        for tri in btris:
            nt=[]
            for old in tri:
                if old not in vmap:
                    vmap[old]=len(outP)
                    outP.append(P[old]); outU.append(U[old]); outN.append(N[old] if old < len(N) else (0,0,1))
                    outS.append(_local_skin_from_globals(global_skins[old],local_map) or _safe_skin())
                nt.append(vmap[old])
            if len(set(nt)) == 3:
                local_tris.append(tuple(nt))
        bstrip=_enc(local_tris)
        strip.extend(bstrip)
        batch_infos.append({
            'palette':[full_map[gb] for gb in bpalette],
            'start_v':start_v,
            'count_v':len(outP)-start_v,
            'start_f':start_f,
            'count_f':len(bstrip),
        })

    full_ptr=_pack_remap_table(data,used)
    add_ptr=len(data)
    data+=b'\x00'*(len(batch_infos)*28)
    for i,bi in enumerate(batch_infos):
        rem_ptr=_pack_remap_table(data,bi['palette'])
        off=add_ptr+i*28
        fc=bi['count_f']
        struct.pack_into('<7I',data,off,
                         len(bi['palette']),rem_ptr,
                         bi['start_v'],bi['count_v'],
                         bi['start_f'],fc,max(0,fc-2))
    struct.pack_into('<I',data,sm._header+0x08,len(used))
    struct.pack_into('<I',data,sm._header+0x0C,full_ptr)
    struct.pack_into('<I',data,sm._header+0x44,len(batch_infos))
    struct.pack_into('<I',data,sm._header+0x48,add_ptr)
    print(f"  [B] LTIM skin batches for {sm.mesh_name}.{sm.mat_name}: "
          f"{len(batch_infos)} batch(es), {len(used)} total bone(s)")
    return outP,outU,outN,outS,strip,used,batch_infos

def _batch_index_for_source(sm, src_vi):
    if sm.bone_batches:
        for i,(s,e,_br) in enumerate(sm.bone_batches):
            if s <= src_vi < e:
                return i
    return 0

def _reorder_rebuilt_for_batches(sm, P,U,N,S,tris):
    if sm.stride != 64 or not sm.bone_batches:
        return P,U,N,S,tris
    old_to_new=sorted(range(len(P)), key=lambda i: (_batch_index_for_source(sm,S[i]), S[i], i))
    remap={old:new for new,old in enumerate(old_to_new)}
    P=[P[i] for i in old_to_new]
    U=[U[i] for i in old_to_new]
    N=[N[i] for i in old_to_new]
    S=[S[i] for i in old_to_new]
    tris=[tuple(remap[v] for v in t) for t in tris]
    return P,U,N,S,tris

def _rewrite_batch_ranges_from_sources(data, sm, sources):
    if sm.stride != 64 or not sm._add_ptr or sm._add_count <= 0:
        return False
    counts=[0 for _ in range(sm._add_count)]
    for src_vi in sources:
        bi=_batch_index_for_source(sm,src_vi)
        if 0 <= bi < len(counts):
            counts[bi]+=1
    start=0
    for k,count in enumerate(counts):
        off=sm._add_ptr+k*28
        if off+16 > len(data):
            return False
        struct.pack_into('<I',data,off+8,start)
        struct.pack_into('<I',data,off+12,count)
        start += count
    return True

def _nearest_source_submesh(subs, p):
    px,py,pz=p
    best=None; best_d=None
    for sm in subs:
        for v in sm.verts:
            dx=px-v[0]; dy=py-v[1]; dz=pz-v[2]
            d=dx*dx+dy*dy+dz*dz
            if best_d is None or d<best_d:
                best=sm; best_d=d
    return best

def _split_rebuilt_by_source(subs, P, U, N, tris):
    chunks={}
    for tri in tris:
        cx=sum(P[i][0] for i in tri)/3.0
        cy=sum(P[i][1] for i in tri)/3.0
        cz=sum(P[i][2] for i in tri)/3.0
        sm=_nearest_source_submesh(subs,(cx,cy,cz))
        if not sm:
            continue
        key=(sm.mesh_name,sm.mat_name)
        ch=chunks.setdefault(key,{'sm':sm,'P':[],'U':[],'N':[],'tris':[],'map':{}})
        out_tri=[]
        for old in tri:
            if old not in ch['map']:
                ch['map'][old]=len(ch['P'])
                ch['P'].append(P[old])
                ch['U'].append(U[old])
                ch['N'].append(N[old])
            out_tri.append(ch['map'][old])
        if len(set(out_tri))==3:
            ch['tris'].append(tuple(out_tri))
    return chunks

def _merge_rebuilt_chunks(dst, src):
    for key,ch in src.items():
        out=dst.setdefault(key,{'sm':ch['sm'],'P':[],'U':[],'N':[],'tris':[]})
        off=len(out['P'])
        out['P'].extend(ch['P'])
        out['U'].extend(ch['U'])
        out['N'].extend(ch['N'])
        out['tris'].extend(tuple(v+off for v in tri) for tri in ch['tris'])

def _write_rebuilt_chunk(data, sm, obj, P, U, N, tris, source_indices=None, group_bones=None):
    obj_name=obj.name
    _validate_rebuilt_geometry(obj_name,len(P),tris)
    st=sm.stride; uvo=_STRIDE[st][0]
    srcv=_nearest_original_indices(sm,P) if st in _SKIN_STRIDES else [0 for _p in P]
    local_skins=None
    palette=None
    prebuilt_strip=None
    if st in _SKIN_STRIDES:
        if source_indices is not None and group_bones:
            global_skins=_object_global_skins(obj,source_indices,group_bones)
            global_bones=_object_global_bones(obj,source_indices,group_bones)
            _print_global_skin_probe(obj_name,P,global_skins)
            batched=_prepare_batched_skin(data,sm,P,U,N,global_skins,global_bones,tris)
            if batched:
                P,U,N,local_skins,prebuilt_strip,palette,_batch_infos=batched
                srcv=[0 for _p in P]
                print(f"  [W] Blender armature weights for {sm.mesh_name}.{sm.mat_name}: {len(palette)} bone(s)")
        if local_skins is None:
            reason="no mapped Blender vertex-group weights"
            if not group_bones:
                reason="no Blender vertex groups matched LTIM armature bones"
            local_skins,_palette=_rigid_root_skins(data,sm,len(P),obj_name,reason)
    if st in _SKIN_STRIDES and local_skins is None:
        P,U,N,srcv,tris=_reorder_rebuilt_for_batches(sm,P,U,N,srcv,tris)
    strip=prebuilt_strip if prebuilt_strip is not None else _enc(tris)
    fb=struct.pack(f'<{len(strip)}H',*strip)
    vb=bytearray()
    for vi,(x,y,z) in enumerate(P):
        vb+=struct.pack('<3f',x,y,z)
        src_vi=srcv[vi] if vi<len(srcv) else vi
        ex=sm.extra_bytes[src_vi] if src_vi<len(sm.extra_bytes) else b'\x00'*(st-12)
        ex=_pack_normal_into_extra(ex,st,N[vi] if vi<len(N) else None)
        if uvo:
            ex=bytearray(ex); u,v=U[vi]
            struct.pack_into('<2f',ex,uvo-12,u,1-v); ex=bytes(ex)
        if local_skins is not None and vi < len(local_skins):
            ex=_pack_skin_into_extra(ex,st,local_skins[vi] or _safe_skin())
        vb+=ex
    ub=b''
    if not uvo:
        for u,v in U:
            ub+=struct.pack('<2f',u,1-v)
    h=int(getattr(sm,'_header',0) or 0)
    if not h or h+0x64 > len(data):
        print(f"  [FAIL] {obj_name}: missing structural header for {sm.mesh_name}.{sm.mat_name}")
        return False
    _write_submesh_bounds(data,h,P)
    s=_sentinel(data,_u32(data,h+0x60))
    if not s:
        print(f"  [FAIL] {obj_name}: no sentinel for {sm.mesh_name}.{sm.mat_name}")
        return False
    while len(data)%4: data+=b'\x00'
    nfo=len(data); data+=fb
    while len(data)%4: data+=b'\x00'
    nvd=len(data); nvo=nvd+16
    data+=struct.pack('<4I',nvo,len(P)*st,0x00080000,0)+bytes(vb)
    if ub:
        while len(data)%4: data+=b'\x00'
        nud=len(data); data+=struct.pack('<II',nud+8,len(P)*8)+ub
    struct.pack_into('<I',data,s-8,nfo)
    struct.pack_into('<I',data,s-4,len(fb))
    struct.pack_into('<I',data,h+0x2C,len(strip))
    struct.pack_into('<I',data,h+0x4C,len(P))
    # Rebuild the explicit LTIM streams used by the game runtime.  The add-on
    # parser can derive the vertex descriptor from the face stream, but the
    # executable relocates and consumes +0x34/+0x38/+0x3C/+0x40 directly.
    struct.pack_into('<I',data,h+0x34,nvd)
    uv_payload=b''.join(struct.pack('<2f',u,1-v) for u,v in U)
    struct.pack_into('<I',data,h+0x38,_append_stream_descriptor(data,uv_payload,0x00080000))
    aux_payload=_build_aux_stream(data,sm,srcv,len(P))
    if aux_payload:
        old_aux_desc=_u32(data,sm._header+0x3C)
        aux_magic=_u32(data,old_aux_desc+8) if old_aux_desc and old_aux_desc+12 <= len(data) else 0x02080000
        struct.pack_into('<I',data,h+0x3C,_append_stream_descriptor(data,aux_payload,aux_magic))
    if st in _SKIN_STRIDES and local_skins is not None:
        render_payload=_build_render_stream(P,N,local_skins,palette)
        struct.pack_into('<I',data,h+0x40,_append_stream_descriptor(data,render_payload,0x00000002))
    print(f"  [S] LTIM streams rebuilt for {sm.mesh_name}.{sm.mat_name}")
    if st in _SKIN_STRIDES and local_skins is None and _rewrite_batch_ranges_from_sources(data,sm,srcv):
        print(f"  [B] batch ranges rebuilt for {sm.mesh_name}.{sm.mat_name}")
    print(f"  [R] {obj_name} -> {sm.mesh_name}.{sm.mat_name} {sm._vert_count}->{len(P)}v")
    return True

def _cleanup_unused_materials(data, live_materials, blank_ptr=None):
    """Conservatively prune unused material texture refs.

    Do not remove or deactivate material TOC rows here. The game appears to
    expect the original table layout to remain parseable even when a submesh
    using a material has been disabled. Clearing unused texture slots is safe
    when a blank texture record exists; changing the row type can crash load.
    """
    tc=_u32(data,0x08); to=_u32(data,0x0C)
    removed=0
    if not blank_ptr:
        return 0
    for i in range(tc):
        base=to+i*12
        if data[base+3] != 0x01:
            continue
        mr=_u32(data,base+8)
        name=_cstr(data,mr+4)
        if name not in live_materials:
            md=_u32(data,base+4)
            if md and md+0x58 <= len(data):
                for k in range(_TEX_SLOT_COUNT):
                    struct.pack_into('<I',data,md+0x18+k*8,blank_ptr)
                removed += 1
    return removed

def _template_slot_count(path):
    try:
        subs,gbp=parse_ltimesh(path)
        return len(subs),subs,gbp
    except Exception:
        return -1,[],{}


def _choose_export_template(src):
    backup=os.path.abspath(src)+'.bak'
    current_count,current_subs,current_gbp=_template_slot_count(src)
    if os.path.isfile(backup):
        backup_count,backup_subs,backup_gbp=_template_slot_count(backup)
        if backup_count > current_count:
            print(f"  [TEMPLATE] using {backup} ({backup_count} slots instead of {current_count})")
            return backup,backup_subs,backup_gbp
    return src,current_subs,current_gbp


def export_ltimesh(src,dst,objs):
    template_src,subs,_gbp=_choose_export_template(src)
    with open(template_src,'rb') as f: data=bytearray(f.read())
    if not subs:
        subs,_gbp=parse_ltimesh(template_src)
    assignments,group_targets,dynamic_requests=_allocate_export_slots(objs,subs)
    dynamic_headers=_materialize_dynamic_slots(data,assignments,dynamic_requests,subs)
    material_plan=_assign_material_rows(data,objs,assignments)
    fallback_bone_names=_song_bone_name_map(src,_gbp)
    del _EXPORT_WARNINGS[:]
    src_texpack=_companion_texpack(src)
    if not os.path.isfile(src_texpack):
        src_texpack=os.path.join(os.path.dirname(src),'object.texpack')
    dst_texpack=_companion_texpack(dst)
    tex_hashes={}
    image_sources={}
    refl_info={}
    tex_cache,blank_tex_ptr=_texture_record_cache(data)
    exported=0
    skipped=[]
    present_keys=set()
    present_headers=set()
    pending_mesh_renames={}
    for obj in objs:
        if obj.type!='MESH': continue
        mapped=assignments.get(id(obj))
        if mapped is None:
            skipped.append(obj.name); print(f"  [SKIP] {obj.name}: no structural slot assignment"); continue
        mn,mat,sm=mapped
        present_headers.add(int(sm._header))
        out_mn=_export_mesh_name(obj,mn,mat)
        out_mat=_export_material_name(obj,mat)
        tex_names=_export_tex_names(obj,sm)
        image_sources.update(_export_tex_source_paths(obj,tex_names))
        _write_material_textures_desc(data,material_plan.get(int(sm._header)),
                                      tex_names,tex_hashes,tex_cache,blank_tex_ptr)
        _md=material_plan.get(int(sm._header))
        if _md is not None and _md not in refl_info:
            _bm=_export_material(obj)
            _strength=_material_reflectivity(_bm)
            refl_info[_md]=(_strength,tuple(tex_names),tuple(getattr(sm,'tex_names',()) or ()))
        # Preserve the original game material function for now. The pointer at
        # material descriptor +0x04 is not just a plain editable name in every
        # file; level/animated materials can hang extra state off the function
        # record. Writing a bare name record here can make the mesh invisible.
        group_bones=_group_bone_map(obj,fallback_bone_names)
        _warn_unmapped_weight_groups(obj,group_bones)
        _print_weight_map_probe(obj,group_bones)
        _print_weight_extent_probe(obj)
        vp,vu,vn,vs=_geo_vertices(obj)
        np,nu,nn,srcv,tris2=_geo_triangulated(obj)
        st=sm.stride; uvo=_STRIDE[st][0]
        same_stream=(int(sm._header) not in dynamic_headers and
                     len(vp)==sm._vert_count and len(np)==len(vp) and
                     len(tris2)==len(sm.tris))
        if len(vp)==sm._vert_count and not same_stream:
            why=[]
            if len(np)!=len(vp):
                why.append(f"UV seams {len(vp)}->{len(np)}v")
            if len(tris2)!=len(sm.tris):
                why.append(f"triangles {len(sm.tris)}->{len(tris2)}")
            print(f"  [U] rebuilt export for {obj.name}: {', '.join(why)}")
        prepacked_skins=None
        prepacked_palette=None
        preserve_template_skins=False
        if same_stream and st in _SKIN_STRIDES and sm._add_count > 1 and sm.bone_batches:
            if group_bones:
                global_skins=_object_global_skins(obj,vs,group_bones)
                global_bones=_object_global_bones(obj,vs,group_bones)
                packed=_rewrite_existing_batch_palettes(data,sm,global_skins,global_bones)
                if packed:
                    prepacked_skins,prepacked_palette=packed
                else:
                    # Edited weights no longer fit the source batch palettes.
                    # Rebuild the full streams and draw ranges instead of
                    # flattening them into one strip and manufacturing spikes.
                    same_stream=False
                    print(f"  [B] {obj.name}: source PC draw batches need rebuilding")
            else:
                # No trustworthy Blender groups: retain the template's original
                # local indices, weights and batch table rather than rigid-rooting
                # both draw ranges into one palette.
                preserve_template_skins=True
                print(f"  [B] {obj.name}: preserving original PC batch weights")

        if same_stream:
            local_skins=prepacked_skins
            if st in _SKIN_STRIDES:
                if local_skins is not None:
                    palette=prepacked_palette or []
                    print(f"  [W] Blender armature weights for {sm.mesh_name}.{sm.mat_name}: {len(palette)} bone(s)")
                    _print_packed_skin_probe(obj.name,vp,local_skins,palette)
                elif preserve_template_skins:
                    local_skins=None
                elif group_bones:
                    global_skins=_object_global_skins(obj,vs,group_bones)
                    global_bones=_object_global_bones(obj,vs,group_bones)
                    packed=_rewrite_palette_for_skins(data,sm,global_skins,global_bones)
                    if packed:
                        local_skins,palette=packed
                        print(f"  [W] Blender armature weights for {sm.mesh_name}.{sm.mat_name}: {len(palette)} bone(s)")
                        _print_packed_skin_probe(obj.name,vp,local_skins,palette)
                if local_skins is None and not preserve_template_skins:
                    reason="no mapped Blender vertex-group weights"
                    if not group_bones:
                        reason="no Blender vertex groups matched LTIM armature bones"
                    local_skins,_palette=_rigid_root_skins(data,sm,len(vp),obj.name,reason)
            vo=sm._vert_off
            h=int(sm._header)
            if h:
                _write_submesh_bounds(data,h,vp)
            for vi in range(sm._vert_count):
                b=vo+vi*st; struct.pack_into('<3f',data,b,*vp[vi])
                if uvo: u,v=vu[vi]; struct.pack_into('<2f',data,b+uvo,u,1-v)
                _pack_normal_into_vertex(data,b,st,vn[vi] if vi<len(vn) else None)
                if local_skins is not None and vi < len(local_skins):
                    _pack_skin_into_vertex(data,b,st,local_skins[vi] or _safe_skin())
            if not uvo and sm._uv_off:
                for vi in range(sm._vert_count):
                    u,v=vu[vi]; struct.pack_into('<2f',data,sm._uv_off+vi*8,u,1-v)
            final_mat=_rename_material_desc(data,material_plan.get(h),out_mat,h,mat)
            previous=pending_mesh_renames.get(mn)
            if previous is not None and previous != out_mn:
                raise RuntimeError(
                    f"Source mesh group '{mn}' cannot publish both '{previous}' and '{out_mn}'. "
                    "A separate structural group is required.")
            pending_mesh_renames[mn]=out_mn
            present_keys.add((out_mn,final_mat))
            print(f"  [P] {obj.name}")
            exported += 1
        else:
            if _write_rebuilt_chunk(data,sm,obj,np,nu,nn,tris2,srcv,group_bones):
                h=int(sm._header)
                final_mat=_rename_material_desc(data,material_plan.get(h),out_mat,h,mat)
                previous=pending_mesh_renames.get(mn)
                if previous is not None and previous != out_mn:
                    raise RuntimeError(
                        f"Source mesh group '{mn}' cannot publish both '{previous}' and '{out_mn}'. "
                        "A separate structural group is required.")
                pending_mesh_renames[mn]=out_mn
                present_keys.add((out_mn,final_mat))
                exported += 1
            else:
                print(f"  [FAIL] {obj.name}: rebuilt export failed")
    for old_mn,new_mn in pending_mesh_renames.items():
        _rename_mesh_slot(data,old_mn,new_mn)
    empty_vd=_append_empty_vertex_descriptor(data)
    removed=_compact_submesh_tables(data,present_headers)
    _validate_published_submesh_headers(data,present_headers)
    for sm in subs:
        if int(sm._header) not in present_headers:
            if _disable_submesh(data,sm,empty_vd):
                print(f"  [D] slot 0x{int(sm._header):X} {sm.mesh_name}.{sm.mat_name}")
    live_descs={material_plan[h] for h in present_headers if h in material_plan}
    removed_mats=_cleanup_unused_material_descs(data,live_descs,blank_tex_ptr)
    _validate_submesh_materials(data)
    search_packs=_texpack_candidates([dst_texpack,src_texpack],os.path.abspath(dst_texpack))
    pool,unpackable,old_tex_entries=_gather_texture_pool(dst_texpack,image_sources,search_packs,
                                                        _referenced_texture_names(data,live_descs))
    spec_fixed=_apply_specular_maps(data,live_descs,pool,tex_cache,{md:v[0] for md,v in refl_info.items()})
    if spec_fixed:
        print(f"  [S] {spec_fixed} specular-map slot(s) converted")
    alpha_fixed=_apply_game_alpha_rules(data,live_descs,pool,tex_cache,blank_tex_ptr)
    if alpha_fixed:
        print(f"  [A] {alpha_fixed} material slot(s) adjusted to the game's alpha rules")
    refl_info={md:(v[0],tuple(_name(data,_u32(data,md+0x18+k*8)) if _u32(data,md+0x18+k*8) else ''
                              for k in range(_TEX_SLOT_COUNT)),v[2])
               for md,v in refl_info.items()}
    toned=_tone_reflections(data,{md:v for md,v in refl_info.items() if md in live_descs},pool,tex_cache)
    if toned:
        print(f"  [R] {toned} reflection slot(s) toned to the game's additive reflection model")
    needed_textures=_referenced_texture_names(data,live_descs)
    if exported == 0:
        detail=f"; skipped: {', '.join(skipped[:5])}" if skipped else ""
        raise RuntimeError("No LTIM mesh objects matched the source file"+detail)
    _write_armature_positions(data,objs,fallback_bone_names)
    try:
        same_path=os.path.abspath(src)==os.path.abspath(dst)
    except Exception:
        same_path=False
    backup=os.path.abspath(src)+'.bak'
    if same_path and not os.path.isfile(backup):
        import shutil
        shutil.copy2(src,backup)
        print(f"  [BACKUP] preserved structural template: {backup}")
    with open(dst,'wb') as f: f.write(data)
    _write_export_texpack(dst_texpack,needed_textures,pool,unpackable,old_tex_entries)
    print(f"[ltimesh] exported {exported} Blender mesh(es), removed {removed} deleted submesh reference(s), pruned {removed_mats} unused material texture set(s) → {dst}")
    for w in _EXPORT_WARNINGS:
        print('  [WARN]',w)
    return list(_EXPORT_WARNINGS)


# ════════════════════════════════════════════════════════════════════
#  OPERATORS
# ════════════════════════════════════════════════════════════════════

class LTIMESH_OT_Import(bpy.types.Operator, ImportHelper):
    """Import .ltimesh with correct normals and auto-skeleton"""
    bl_idname="import_mesh.ltimesh"; bl_label="Import LTIM Mesh"
    bl_options={'UNDO'}
    filename_ext=".ltimesh"
    filter_glob:    StringProperty(default="*.ltimesh",options={'HIDDEN'})
    auto_textures:  BoolProperty(name="Auto-load textures",default=True)
    build_skeleton: BoolProperty(name="Build skeleton",default=True,
        description="Generate armature from bone indices (bone_00..bone_NN)")

    def execute(self,context):
        try:   subs,global_bone_pos=parse_ltimesh(self.filepath)
        except Exception as e:
            self.report({'ERROR'},str(e)); return{'CANCELLED'}
        if not subs:
            self.report({'WARNING'},"No submeshes"); return{'CANCELLED'}
        td=os.path.dirname(self.filepath) if self.auto_textures else ''
        objs,arm=build_objects(subs,context.collection,td,
                               self.filepath,context,self.build_skeleton,
                               global_bone_pos=global_bone_pos)
        msg=f"Imported {len(objs)} mesh(es)"
        if arm: msg+=f" + armature '{arm.name}'"
        self.report({'INFO'},msg)
        return{'FINISHED'}


class LTIMESH_OT_Export(bpy.types.Operator, ExportHelper):
    """Export selected objects back to .ltimesh"""
    bl_idname="export_mesh.ltimesh"; bl_label="Export LTIM Mesh"
    bl_options={'UNDO'}
    filename_ext=".ltimesh"
    filter_glob: StringProperty(default="*.ltimesh",options={'HIDDEN'})

    def _mesh_selection(self,context):
        out=[]
        for o in context.selected_objects:
            if o.type=='MESH' and o not in out:
                out.append(o)
            elif o.type=='ARMATURE':
                for child in o.children:
                    if child.type=='MESH' and child not in out:
                        out.append(child)
        return out

    def _meshes_for_source(self,context,src):
        out=[]
        for o in context.scene.objects:
            if o.type!='MESH':
                continue
            if o.get('ltimesh_source','')==src:
                out.append(o)
        if out:
            return out
        return self._mesh_selection(context)

    def _source_from_selection(self,context):
        objs=list(context.selected_objects)
        for o in list(objs):
            if o.type=='MESH' and o.parent:
                objs.append(o.parent)
            elif o.type=='ARMATURE':
                for child in o.children:
                    if child not in objs:
                        objs.append(child)
        sources=[]
        for o in objs:
            s=o.get('ltimesh_source','')
            if s and s not in sources:
                sources.append(s)
        if len(sources)>1:
            return None,sources
        return (sources[0] if sources else ''),sources

    def invoke(self,context,event):
        src,_sources=self._source_from_selection(context)
        if src and not self.filepath:
            self.filepath=src
        return super().invoke(context,event)

    def execute(self,context):
        src,sources=self._source_from_selection(context)
        if sources and src is None:
            self.report({'ERROR'},"Selected meshes come from multiple .ltimesh files")
            return{'CANCELLED'}
        if not os.path.isfile(src):
            self.report({'ERROR'},"Select an imported LTIM mesh with ltimesh_source data")
            return{'CANCELLED'}
        sel=self._meshes_for_source(context,src)
        if not sel: self.report({'ERROR'},"No mesh selected"); return{'CANCELLED'}
        for obj in sel:
            try:
                obj.update_from_editmode()
            except Exception:
                pass
        try: export_ltimesh(src,self.filepath,sel)
        except Exception as e: self.report({'ERROR'},str(e)); return{'CANCELLED'}
        self.report({'INFO'},f"Saved: {self.filepath}")
        return{'FINISHED'}


def _texpack_from_context(context):
    for o in context.selected_objects:
        s=o.get('ltimesh_source','') or (o.parent.get('ltimesh_source','') if o.parent else '')
        if s:
            p=os.path.join(os.path.dirname(s),'object.texpack')
            if os.path.isfile(p):
                return p
    return ''

class LTIMESH_OT_TexpackExtractAll(bpy.types.Operator):
    bl_idname="ltimesh.texpack_extract_all"; bl_label="Extract TexPack Textures"
    directory: StringProperty(subtype='DIR_PATH')

    def invoke(self,context,event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self,context):
        texpack=_texpack_from_context(context)
        if not texpack:
            self.report({'ERROR'},"Select an imported LTIM object with object.texpack beside it")
            return {'CANCELLED'}
        try:
            _endian,_header,entries=_read_texpack(texpack)
            os.makedirs(self.directory,exist_ok=True)
            for t in entries:
                data=t['data']
                ext='.tm2' if data[:4]==b'TIM2' else '.gct' if data[:4]==b'GCNT' else '.dds'
                with open(os.path.join(self.directory,t['name']+ext),'wb') as f:
                    f.write(data)
        except Exception as e:
            self.report({'ERROR'},str(e)); return {'CANCELLED'}
        self.report({'INFO'},f"Extracted {len(entries)} texture(s)")
        return {'FINISHED'}

class LTIMESH_OT_TexpackAddReplace(bpy.types.Operator):
    bl_idname="ltimesh.texpack_add_replace"; bl_label="Add/Replace TexPack Texture"
    filepath: StringProperty(subtype='FILE_PATH')
    texture_name: StringProperty(name="Texture name",default="")

    def invoke(self,context,event):
        if not self.texture_name:
            mat=getattr(context.object,'active_material',None)
            if mat:
                self.texture_name=str(mat.get('ltimesh_tex_0',''))
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self,context):
        texpack=_texpack_from_context(context)
        if not texpack:
            self.report({'ERROR'},"Select an imported LTIM object with object.texpack beside it")
            return {'CANCELLED'}
        name=self.texture_name.strip()[:27]
        if not name:
            self.report({'ERROR'},"Texture name is required")
            return {'CANCELLED'}
        try:
            with open(self.filepath,'rb') as f:
                data=f.read()
            endian,header,entries=_read_texpack(texpack)
            h=_engine_hash(name)
            for t in entries:
                if t['name']==name:
                    t.update({'hash':h,'data':data,'size':len(data)})
                    break
            else:
                entries.append({'name':name,'hash':h,'data':data,'size':len(data)})
            _write_texpack(texpack,endian,header,entries)
        except Exception as e:
            self.report({'ERROR'},str(e)); return {'CANCELLED'}
        self.report({'INFO'},f"Saved texture '{name}' to object.texpack")
        return {'FINISHED'}

class LTIMESH_OT_InitMaterialProps(bpy.types.Operator):
    bl_idname="ltimesh.init_material_props"; bl_label="Enable LTIM Material Editing"

    def execute(self,context):
        obj=context.object
        mat=getattr(obj,'active_material',None) if obj else None
        if not mat:
            self.report({'ERROR'},"Select an object with an active material")
            return {'CANCELLED'}
        if 'ltimesh_material_name' not in mat:
            mat['ltimesh_material_name']=mat.name
        if 'ltimesh_shader' not in mat:
            mat['ltimesh_shader']=str(obj.get('ltimesh_shader','') or '')
        for k in range(_TEX_SLOT_COUNT):
            key=f'ltimesh_tex_{k}'
            if key not in mat:
                mat[key]=str(obj.get(key,'') or '')
        self.report({'INFO'},"LTIM material properties enabled")
        return {'FINISHED'}

class LTIMESH_PT_TexpackPanel(bpy.types.Panel):
    bl_label="LTIM Mesh Tools"; bl_idname="LTIMESH_PT_texpack"
    bl_space_type='VIEW_3D'; bl_region_type='UI'; bl_category='SuperSlam'

    def draw(self,context):
        layout=self.layout
        col=layout.column(align=True)
        col.operator(LTIMESH_OT_Import.bl_idname,text="Import LTIM Mesh",icon='IMPORT')
        col.operator(LTIMESH_OT_Export.bl_idname,text="Export LTIM Mesh",icon='EXPORT')

        obj=context.object
        src=''
        if obj:
            src=obj.get('ltimesh_source','') or (obj.parent.get('ltimesh_source','') if obj.parent else '')
        box=layout.box()
        box.label(text="Current Source")
        if src:
            box.label(text=os.path.basename(src),icon='FILE')
        else:
            box.label(text="Select imported LTIM object",icon='INFO')

        mat=getattr(obj,'active_material',None) if obj else None
        if mat:
            mbox=layout.box()
            mbox.label(text="Active Material",icon='MATERIAL')
            missing=('ltimesh_material_name' not in mat or
                     'ltimesh_shader' not in mat or
                     any(f'ltimesh_tex_{k}' not in mat for k in range(_TEX_SLOT_COUNT)))
            if missing:
                mbox.operator(LTIMESH_OT_InitMaterialProps.bl_idname,icon='GREASEPENCIL')
            if 'ltimesh_material_name' in mat:
                mbox.prop(mat,'["ltimesh_material_name"]',text="Name")
            else:
                mbox.label(text=f"Name: {mat.name}")
            if 'ltimesh_shader' in mat:
                mbox.prop(mat,'["ltimesh_shader"]',text="Function")
                shader=str(mat.get('ltimesh_shader','') or '')
            else:
                shader=str(obj.get('ltimesh_shader','') or '') if obj else ''
                mbox.label(text=f"Function: {shader or '<empty>'}")
            mbox.separator()
            mbox.label(text="Texture Slots",icon='TEXTURE')
            for k in range(_TEX_SLOT_COUNT):
                key=f'ltimesh_tex_{k}'
                label=_tex_slot_label(shader,k)
                row=mbox.row(align=True)
                if key in mat:
                    row.prop(mat,f'["{key}"]',text=f"{k} {label}")
                else:
                    row.label(text=f"{k} {label}: {str(obj.get(key,'') or '<empty>') if obj else '<empty>'}")

        texpack=_texpack_from_context(context)
        layout.separator()
        if texpack:
            try:
                _e,_h,entries=_read_texpack(texpack)
                tbox=layout.box()
                tbox.label(text=os.path.basename(texpack),icon='TEXTURE')
                tbox.label(text=f"{len(entries)} texture(s)")
                for i,t in enumerate(entries):
                    row=tbox.row(align=True)
                    name=t.get('name','') or '<unnamed>'
                    row.label(text=f"{i:02d} {name}",icon='IMAGE_DATA')
                    row.label(text=f"0x{int(t.get('hash',0)):08X}")
                    row.label(text=f"{int(t.get('size',0))//1024} KB")
            except Exception as e:
                layout.label(text=f"TexPack unreadable: {e}",icon='ERROR')
        else:
            layout.label(text="No adjacent object.texpack found",icon='INFO')
        col=layout.column(align=True)
        col.operator(LTIMESH_OT_TexpackExtractAll.bl_idname,text="Extract All Textures",icon='EXPORT')
        col.operator(LTIMESH_OT_TexpackAddReplace.bl_idname,text="Add/Replace Texture",icon='IMPORT')


_CL=(LTIMESH_OT_Import,LTIMESH_OT_Export,
     LTIMESH_OT_TexpackExtractAll,LTIMESH_OT_TexpackAddReplace,
     LTIMESH_OT_InitMaterialProps,
     LTIMESH_PT_TexpackPanel)
def register():
    for c in _CL: bpy.utils.register_class(c)
def unregister():
    for c in reversed(_CL): bpy.utils.unregister_class(c)
if __name__=='__main__': register()
