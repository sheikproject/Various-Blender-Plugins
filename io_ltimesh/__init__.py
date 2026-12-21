bl_info = {
    "name":        "Shrek SuperSlam Tools",
    "author":      "SheikP",
    "version":     (3, 4, 5),
    "blender":     (3, 0, 0),
    "location":    "View3D > Sidebar > SuperSlam",
    "description": "Shrek SuperSlam modding tools",
    "category":    "Import-Export",
}

import bpy, bmesh, struct, os, math, re, json, tempfile, hashlib, shutil
import xml.etree.ElementTree as _ET
from pathlib import Path
from collections import defaultdict
from bpy.props import StringProperty, BoolProperty, IntProperty, EnumProperty, FloatProperty, CollectionProperty
from bpy_extras.io_utils import ImportHelper, ExportHelper
from . import working_export as _working_export
from . import gamecube as _gamecube
from . import ps2 as _ps2
from . import apkf as _apkf
from . import xbmesh as _xbmesh
from mathutils import Matrix, Vector


# ════════════════════════════════════════════════════════════════════
_STRIDE = {24:(16,None), 32:(24,12), 36:(28,12), 56:(None,12), 64:(24,12)}
_TEX_SLOT_COUNT = 8
_TEX_SLOT_LABELS = tuple(f"slot {i}" for i in range(_TEX_SLOT_COUNT))
_BONE_IDX_OFFS = [32, 36, 40, 44]
_SKIN_STRIDES = {56, 64}
_ROT = math.radians(90.0)   # game Y-up → Blender Z-up
_BONE_NAME_RE = re.compile(r'(?:^bone_|_b)(\d+)$')
# LTIM/game bones use local +X as their longitudinal axis. Blender edit bones
# require local +Y along head->tail. This proper rotation maps Blender Y to
# game X while keeping a right-handed basis. The same basis is applied to rest
# and animated globals, so it cancels out of the skinning deformation matrix.
_GAME_TO_BLENDER_BONE_BASIS = Matrix((
    (0.0, 1.0, 0.0, 0.0),
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 0.0,-1.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
))


# Material functions registered by Shrek.exe.  The identifiers intentionally
# match the lowercase strings serialized by the supplied LTIM files.
_GAME_MATERIAL_FUNCTION_ITEMS=(
    ('shreksimple','ShrekSimple','Standard opaque/cutout material'),
    ('shrekskin','ShrekSkin','Character skin with diffuse, recolor and reflection slots'),
    ('shrek_grass','Shrek_Grass','Alpha-cutout foliage/grass material'),
    ('shrek_layered','Shrek_Layered','Layered multi-texture material'),
    ('shrek_puppet','Shrek_Puppet','Puppet/skinned character material'),
    ('shrek_scrolluv','Shrek_ScrollUV','Scrolling UV material'),
    ('shrek_skinspritefx','Shrek_SkinSpriteFx','Skin sprite/effect material'),
    ('shrek_specular','Shrek_Specular','Diffuse plus specular-map material'),
    ('shrek_staticlit','Shrek_StaticLit','Static-lit level material'),
    ('shaderfx_fireanim','ShaderFX_FireAnim','Animated texture/effect material'),
    ('shaderfx_glow','ShaderFX_Glow','Glow effect material'),
    ('shaderfx_metal','ShaderFX_Metal','Metal/reflection effect material'),
    ('shaderfx_refract','ShaderFX_Refract','Refraction effect material'),
    ('shaderfx_refract_wall','ShaderFX_Refract_Wall','Wall refraction effect material'),
    ('CUSTOM','Custom / unknown','Keep an unrecognized function string'),
)
_GAME_MATERIAL_FUNCTION_IDS={item[0] for item in _GAME_MATERIAL_FUNCTION_ITEMS if item[0] != 'CUSTOM'}


_SHREKSKIN_TEXTURE_SET_ITEMS=(
    ('0','Set 1 / default','Diffuse slot 0 with reflection/effect slot 4'),
    ('1','Set 2 / alternate 1','Diffuse slot 1 with reflection/effect slot 5'),
    ('2','Set 3 / alternate 2','Diffuse slot 2 with reflection/effect slot 6'),
    ('3','Set 4 / alternate 3','Diffuse slot 3 with reflection/effect slot 7'),
)

_HITBOX_SHAPE_ITEMS=(
    ('SPHERE','Sphere','Bone-attached spherical hitbox'),
    ('CAPSULE','Capsule','Bone-attached capsule approximation'),
    ('BOX','Box','Bone-attached box hitbox'),
)
_HITBOX_ROLE_ITEMS=(
    ('HURT','Hurt region','Receives hits'),
    ('ATTACK','Attack region','Deals damage'),
    ('GRAB','Grab region','Grab/throw interaction region'),
    ('PUSH','Push/body region','Body or push collision region'),
)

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
#  DIRECT3D TRIANGLE-STRIP DECODER
# ════════════════════════════════════════════════════════════════════

def _draw_batch_records(data, submesh_header, total_indices):
    """Read the runtime draw table relocated by the executable at +0x48.

    Each 0x1C-byte record is:
      palette_count, palette_ptr, start_vertex, vertex_count,
      start_index, index_count, primitive_count.

    ``primitive_count == index_count - 2`` is the triangle-strip invariant
    found in the supplied character files.  Only a complete, contiguous
    table is used to split topology; the raw records are still returned for
    the skin-palette remapping code.
    """
    count=_u32(data,submesh_header+0x44)
    pointer=_u32(data,submesh_header+0x48)
    records=[]
    ranges=[]
    if not count:
        return count,pointer,records,ranges
    if not pointer or pointer+count*0x1C > len(data):
        return count,pointer,records,ranges

    valid=True
    expected_start=0
    for k in range(count):
        off=pointer+k*0x1C
        rec=tuple(_u32(data,off+n) for n in range(0,0x1C,4))
        records.append(rec)
        start_index,index_count,primitive_count=rec[4],rec[5],rec[6]
        if (index_count < 2
                or start_index != expected_start
                or start_index+index_count > total_indices
                or primitive_count != index_count-2):
            valid=False
        ranges.append((start_index,index_count))
        expected_start=start_index+index_count
    if expected_start != total_indices:
        valid=False
    return count,pointer,records,(ranges if valid else [])

def _strip(raw, vc, verts, th=None, normals=None, ranges=None):
    """Decode one or more Direct3D triangle-strip draw batches.

    LTIM submeshes may contain several independent draw calls inside one
    shared index buffer.  The executable relocates the batch table at
    submesh+0x48; each 0x1C-byte record stores index_start at +0x10 and
    index_count at +0x14.  D3D strip parity restarts for every draw call.

    Treating the complete buffer as one strip creates two bridge triangles at
    a batch boundary.  Those are the long spikes visible between unrelated
    body parts.  Degenerate windows inside a draw call still consume parity,
    exactly as D3DPT_TRIANGLESTRIP does.
    """
    if ranges is None:
        ranges=[(0,len(raw))]

    tris=[]
    for start,count in ranges:
        if start < 0 or count < 0 or start + count > len(raw):
            continue
        segment=raw[start:start+count]
        for i in range(2,len(segment)):
            a,b,c=segment[i-2],segment[i-1],segment[i]
            if a >= vc or b >= vc or c >= vc:
                continue
            if a == b or b == c or a == c:
                continue
            # Parity is local to this draw call, not global to the file buffer.
            t=(a,b,c) if (i & 1) == 0 else (b,a,c)
            tris.append(t)

    if normals is None:
        return tris

    out=[]
    for t in tris:
        va,vb,vc_=verts[t[0]],verts[t[1]],verts[t[2]]
        e1=(vb[0]-va[0],vb[1]-va[1],vb[2]-va[2])
        e2=(vc_[0]-va[0],vc_[1]-va[1],vc_[2]-va[2])
        fn=(e1[1]*e2[2]-e1[2]*e2[1],
            e1[2]*e2[0]-e1[0]*e2[2],
            e1[0]*e2[1]-e1[1]*e2[0])
        sn=(normals[t[0]][0]+normals[t[1]][0]+normals[t[2]][0],
            normals[t[0]][1]+normals[t[1]][1]+normals[t[2]][1],
            normals[t[0]][2]+normals[t[1]][2]+normals[t[2]][2])
        if (math.isfinite(fn[0]) and math.isfinite(fn[1]) and math.isfinite(fn[2])
                and math.isfinite(sn[0]) and math.isfinite(sn[1]) and math.isfinite(sn[2])
                and (sn[0]*sn[0]+sn[1]*sn[1]+sn[2]*sn[2]) > 1e-12
                and fn[0]*sn[0]+fn[1]*sn[1]+fn[2]*sn[2] < 0.0):
            out.append((t[0],t[2],t[1]))
        else:
            out.append(t)
    return out


# ════════════════════════════════════════════════════════════════════
#  BONE DATA  (model-specific, from vertex assignments)
# ════════════════════════════════════════════════════════════════════

def _parse_song_bin(song_path, ltim_bone_count=None):
    """Parse the character NAL database loaded by Shrek.exe's BIN reader.

    The executable's generic loader at 0x00410DF0 relocates the data blob at
    file +0x40.  song.bin has no object/type descriptors; its root stores:
      +0x04 clip pointer array / +0x08 count
      +0x10 state-name pointer array / +0x14 count
      +0x18 parameter-name pointer array / +0x1C count
      +0x20 machine table / +0x24 count

    Skeleton records are 0x30 bytes: hash, a 28-byte name, flags/track fields,
    and a signed parent record index at +0x2C.  The 28-byte name is important:
    the old scanner truncated item_primary/item_secondary socket names.
    """
    with open(song_path,'rb') as f:
        d=f.read()
    if len(d) < 0x40:
        raise ValueError('song.bin is shorter than its 0x40-byte BIN header')
    data_base=0x40
    data_size=_u32(d,0x10)
    data_end=data_base+data_size
    if data_size < 0x40 or data_end > len(d):
        raise ValueError(f'Invalid song.bin data size 0x{data_size:X}')

    def valid(off,size=1):
        return isinstance(off,int) and 0 <= off and off+size <= data_size
    def du32(off):
        return _u32(d,data_base+off)
    def di32(off):
        return struct.unpack_from('<i',d,data_base+off)[0]
    def dstr(off,size=96):
        return _fixed_ascii(d,data_base+off,min(size,data_size-off)) if valid(off,1) else ''

    root={
        'clip_ptr':du32(0x04), 'clip_count':du32(0x08),
        'state_ptr':du32(0x10), 'state_count':du32(0x14),
        'param_ptr':du32(0x18), 'param_count':du32(0x1C),
        'machine_ptr':du32(0x20), 'machine_count':du32(0x24),
    }
    for key in ('clip_count','state_count','param_count','machine_count'):
        if root[key] > 100000:
            raise ValueError(f'Implausible song.bin {key}: {root[key]}')

    clips=[]
    if valid(root['clip_ptr'],root['clip_count']*4):
        for i in range(root['clip_count']):
            p=du32(root['clip_ptr']+i*4)
            if not valid(p,0x30):
                continue
            name_ptr=du32(p+0x20)
            clips.append({
                'index':i, 'data_offset':p,
                'name':dstr(name_ptr),
                'speed':_f32(d,data_base+p+0x24),
                'flags':du32(p+0x28),
                'slot':di32(p+0x2C),
            })

    def pointer_strings(ptr,count):
        out=[]
        if not valid(ptr,count*4):
            return out
        for i in range(count):
            p=du32(ptr+i*4)
            out.append(dstr(p) if valid(p,1) else '')
        return out

    states=pointer_strings(root['state_ptr'],root['state_count'])
    params=pointer_strings(root['param_ptr'],root['param_count'])

    machines=[]
    # The machine root is an array of 0x0C-byte {id, pointer, runtime} records.
    if valid(root['machine_ptr'],root['machine_count']*0x0C):
        for i in range(root['machine_count']):
            rec=root['machine_ptr']+i*0x0C
            p=du32(rec+4)
            name=dstr(p+0x14,28) if valid(p,0x20) else ''
            duration=_f32(d,data_base+p+0xA8) if valid(p,0xB8) else 0.0
            fps=_f32(d,data_base+p+0xB0) if valid(p,0xB8) else 30.0
            frame_count=du32(p+0xB4) if valid(p,0xB8) else 0
            machines.append({
                'index':i, 'id':du32(rec), 'data_offset':p, 'name':name,
                'duration':float(duration), 'fps':float(fps),
                'frame_count':int(frame_count),
            })

    # Root clip slots correspond to machine indices in the retail song format.
    # The supplied Shrek file demonstrates the two behavior values used by the
    # game: ambient clip flag 0x2 repeats, while quirk flag 0x1 is one-shot.
    clips_by_slot=defaultdict(list)
    for clip in clips:
        clips_by_slot[int(clip.get('slot',-1))].append(clip)
    for machine in machines:
        linked=clips_by_slot.get(int(machine['index']),[])
        clip=linked[0] if len(linked)==1 else None
        if clip is not None:
            flags=int(clip.get('flags',0)) & 0xFFFFFFFF
            machine.update({
                'clip_index':int(clip['index']),
                'clip_name':str(clip.get('name','') or ''),
                'clip_speed':float(clip.get('speed',1.0) or 1.0),
                'clip_flags':flags,
                'loop':bool(flags & 0x2),
                'one_shot':bool(flags & 0x1),
            })
        else:
            machine.update({
                'clip_index':-1, 'clip_name':'', 'clip_speed':1.0,
                'clip_flags':0, 'loop':False, 'one_shot':False,
            })

    # Locate the longest self-validating skeleton table.  Hash validation uses
    # the same rotate/XOR hash already used by TexPack/material identifiers.
    name_re=re.compile(r'(?:tbone|bone)_[A-Za-z0-9_]+$')
    raw_pat=re.compile(rb'(?:tbone|bone)_[A-Za-z0-9_]+')
    runs=[]; consumed=set()
    blob=d[data_base:data_end]
    for m in raw_pat.finditer(blob):
        rec=data_base+m.start()-4
        rel=rec-data_base
        if rel < 0 or rel in consumed or (rel & 3):
            continue
        run=[]; cur=rec
        while cur+0x30 <= data_end:
            name=_fixed_ascii(d,cur+4,28)
            if not name_re.fullmatch(name or ''):
                break
            if _engine_hash(name) != _u32(d,cur):
                break
            parent=struct.unpack_from('<i',d,cur+0x2C)[0]
            if parent < -1 or parent > 100000:
                break
            run.append({
                'index':len(run), 'record_offset':cur,
                'data_offset':cur-data_base, 'name':name,
                'hash':_u32(d,cur), 'flags':_u32(d,cur+0x20),
                'track_a':_u32(d,cur+0x24),
                'track_b':_u32(d,cur+0x28), 'parent':parent,
            })
            cur+=0x30
        if len(run)>=2:
            runs.append(run)
            consumed.update(r['data_offset'] for r in run)
    skeleton=max(runs,key=len) if runs else []

    # Choose the contiguous skeleton window represented by LTIM bind matrices.
    render_start=0
    render=skeleton
    if ltim_bone_count and ltim_bone_count > 0 and len(skeleton)>=ltim_bone_count:
        best=None
        for ws in range(len(skeleton)-ltim_bone_count+1):
            win=skeleton[ws:ws+ltim_bone_count]
            score=100 if win and 'root' in win[0]['name'].casefold() else 0
            if any('trajectory' in r['name'].casefold() for r in win):
                score-=100
            for j,r in enumerate(win):
                parent=r['parent']
                if parent < 0:
                    score += 5 if j==0 else -2
                elif ws <= parent < ws+ltim_bone_count:
                    score += 3 if parent < ws+j else 1
                else:
                    score -= 5
            if best is None or score>best[0]:
                best=(score,ws,win)
        _score,render_start,render=best

    render_names={i:r['name'] for i,r in enumerate(render)}
    render_parents={}
    for i,r in enumerate(render):
        p=r['parent']
        render_parents[i]=(p-render_start if render_start <= p < render_start+len(render) else None)
    all_names={i:r['name'] for i,r in enumerate(skeleton)}
    all_parents={i:(r['parent'] if 0 <= r['parent'] < len(skeleton) else None)
                 for i,r in enumerate(skeleton)}

    return {
        'path':song_path, 'data_size':data_size, 'root':root,
        'clips':clips, 'states':states, 'params':params,
        'machines':machines, 'skeleton':skeleton,
        'render_start':render_start, 'render_names':render_names,
        'render_parents':render_parents,
        'all_names':all_names, 'all_parents':all_parents,
    }


def _map_song_skeleton_to_ltim(song_info,ltim_positions):
    """Map LTIM matrix indices onto the exact song.bin skeleton window.

    ``song.bin`` may contain controls before or after the render skeleton.  LTIM
    palettes always use a dense zero-based render index.  Treating those two
    index spaces as identical shifts names and parents whenever render_start is
    non-zero, which is precisely how a valid bind pose becomes a Blender
    armature-shaped plate of spaghetti.

    Returns:
      positions       armature-key -> bind position
      names           armature-key -> exact song name
      parents         armature-key -> armature parent key / None
      key_to_ltim     armature-key -> LTIM matrix index (render bones only)
      key_to_song     armature-key -> song skeleton record index
    """
    ltim_positions={int(k):tuple(v) for k,v in (ltim_positions or {}).items()}
    skeleton=list(song_info.get('skeleton',()) or ())
    render_start=max(0,int(song_info.get('render_start',0) or 0))
    render_count=len(ltim_positions)
    positions={}; names={}; parents={}; key_to_ltim={}; key_to_song={}
    song_to_key={}

    # Render keys intentionally remain the LTIM local indices so vertex groups,
    # remaps and matrix export keep their immutable runtime numbering.
    for local_index,pos in sorted(ltim_positions.items()):
        key=int(local_index)
        song_index=render_start+int(local_index)
        positions[key]=pos
        key_to_ltim[key]=int(local_index)
        if 0 <= song_index < len(skeleton):
            song_to_key[song_index]=key
            key_to_song[key]=song_index
            names[key]=str(skeleton[song_index].get('name','') or f'bone_{local_index:02d}')
        else:
            names[key]=f'bone_{local_index:02d}'

    # Keep real song-only controls without letting them displace render indices.
    next_key=(max(positions)+1) if positions else 0
    for song_index,rec in enumerate(skeleton):
        if song_index in song_to_key:
            continue
        key=next_key; next_key+=1
        song_to_key[song_index]=key
        key_to_song[key]=song_index
        names[key]=str(rec.get('name','') or f'song_bone_{song_index:03d}')

    # Translate exact signed song parent indices into the armature key space.
    for key,song_index in key_to_song.items():
        p=int(skeleton[song_index].get('parent',-1)) if 0 <= song_index < len(skeleton) else -1
        parents[key]=song_to_key.get(p)
        if parents[key]==key:
            parents[key]=None
    for key in positions:
        parents.setdefault(key,None)

    # Place controls at their nearest resolved ancestor.  Their location is only
    # a Blender editing aid; they have no LTIM bind matrix and are never exported
    # into the render matrix table.
    unresolved=[key for key in key_to_song if key not in positions]
    default_pos=next(iter(ltim_positions.values()),(0.0,0.0,0.0))
    for _pass in range(max(1,len(unresolved)+1)):
        changed=False
        for key in list(unresolved):
            parent=parents.get(key)
            if parent in positions:
                positions[key]=positions[parent]
                unresolved.remove(key); changed=True
            elif parent is None:
                positions[key]=default_pos
                unresolved.remove(key); changed=True
        if not changed:
            break
    for key in unresolved:
        positions[key]=default_pos

    return positions,names,parents,key_to_ltim,key_to_song


def _parse_bin(bin_path):
    """Compatibility helper returning character LevelMesh pivot positions."""
    try:
        info=_parse_level_bin(bin_path)
        return {_level_name_key(r['name']):r['position'] for r in info['records']}
    except Exception as exc:
        print(f"[ltimesh] .bin read failed: {exc}")
        return {}


def _parse_song_skeleton(song_path, limit=None):
    """Compatibility wrapper returning LTIM-indexed names and parents."""
    try:
        info=_parse_song_bin(song_path,limit)
        return info['render_names'],info['render_parents']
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
            # LTIM stores the bind matrices and palette indices, but no parent
            # table.  The executable relocates the matrix pointer at mesh+0x14
            # and never reads hierarchy data from this file.  Do not invent a
            # nearest-neighbour skeleton: wrong parenting is worse than an
            # explicitly unparented bind-pose armature.  A matching song.bin
            # supplies the real hierarchy when available.
            parents = {b: None for b in sorted_gi}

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

def _median_positive(values, default=0.07):
    values=sorted(float(v) for v in values if math.isfinite(float(v)) and float(v)>1e-6)
    if not values:
        return float(default)
    n=len(values)
    return values[n//2] if n&1 else (values[n//2-1]+values[n//2])*0.5


def _bone_display_scale(centroids):
    """Estimate a useful display length from the game bind-pose points.

    This affects Blender bone tails only.  The executable skins with the LTIM
    matrix table, not with Blender's octahedron length, so this value must never
    be written back into the file.
    """
    keys=list(centroids)
    nearest=[]
    for i,b in enumerate(keys):
        hb=centroids[b]
        best=None
        for j,c in enumerate(keys):
            if i==j:
                continue
            d=math.dist(hb,centroids[c])
            if d>1e-6 and (best is None or d<best):
                best=d
        if best is not None:
            nearest.append(best)
    return max(0.015,min(0.20,_median_positive(nearest,0.07)))


def _normalised_vec(a,b):
    x=b[0]-a[0]; y=b[1]-a[1]; z=b[2]-a[2]
    length=math.sqrt(x*x+y*y+z*z)
    if length<=1e-8:
        return (0.0,0.0,0.0),0.0
    return (x/length,y/length,z/length),length


def _bone_side_token(name):
    n='_'+str(name or '').casefold().replace('.','_')+'_'
    if any(t in n for t in ('_left_','_l_','_lf_')) or n.endswith(('_l_','_left_')):
        return 'l'
    if any(t in n for t in ('_right_','_r_','_rt_')) or n.endswith(('_r_','_right_')):
        return 'r'
    return ''


def _bone_chain_hint(parent_name,child_name):
    """Small tie-breaker for branch joints; geometry remains authoritative."""
    p=str(parent_name or '').casefold()
    c=str(child_name or '').casefold()
    score=0.0
    ps=_bone_side_token(p); cs=_bone_side_token(c)
    if ps and cs:
        score += 0.35 if ps==cs else -0.75
    chains=(
        (('root','pelvis','hip'),('pelvis','hip','spine')),
        (('pelvis','hip'),('spine','waist','chest')),
        (('spine','waist','chest'),('spine','chest','neck')),
        (('neck',),('head',)),
        (('clav','shoulder'),('arm','upperarm','bicep')),
        (('upperarm','bicep'),('forearm','elbow')),
        (('forearm','elbow'),('hand','wrist')),
        (('thigh','upleg'),('calf','shin','knee','leg')),
        (('calf','shin','knee'),('foot','ankle')),
        (('foot','ankle'),('toe',)),
    )
    for left,right in chains:
        if any(t in p for t in left) and any(t in c for t in right):
            score += 0.8
    # Finger/toe chains usually retain a shared stem or digit number.
    pt=set(re.findall(r'[a-z]+|\d+',p))
    ct=set(re.findall(r'[a-z]+|\d+',c))
    score += min(0.35,0.07*len(pt.intersection(ct)))
    return score


def _primary_bone_child(b,children,centroids,parents,bone_names,display_scale):
    candidates=[c for c in children.get(b,()) if c in centroids and math.dist(centroids[b],centroids[c])>1e-6]
    if not candidates:
        return None
    if len(candidates)==1:
        return candidates[0]
    parent=parents.get(b)
    incoming=(0.0,0.0,0.0); incoming_len=0.0
    if parent in centroids:
        incoming,incoming_len=_normalised_vec(centroids[parent],centroids[b])
    p_name=bone_names.get(b,'')
    best=None
    for c in candidates:
        direction,distance=_normalised_vec(centroids[b],centroids[c])
        alignment=sum(incoming[k]*direction[k] for k in range(3)) if incoming_len>1e-8 else 0.0
        # Prefer the continuation of the incoming chain.  Distance is only a
        # weak tie-breaker because real thighs/upper arms are longer than facial
        # helper bones clustered at the same branch point.
        score=alignment*2.0 + _bone_chain_hint(p_name,bone_names.get(c,''))
        score -= 0.04*(distance/max(display_scale,1e-6))
        item=(score,-distance,str(bone_names.get(c,'')),c)
        if best is None or item>best:
            best=item
    return best[-1]


def _bone_display_tail(b,children,centroids,parents,bone_names,display_scale):
    head=centroids[b]
    child=_primary_bone_child(b,children,centroids,parents,bone_names,display_scale)
    max_length=max(0.12,display_scale*7.0)
    min_length=max(0.012,display_scale*0.40)
    if child is not None:
        direction,distance=_normalised_vec(head,centroids[child])
        length=min(distance,max_length)
        if length>=min_length:
            return tuple(head[k]+direction[k]*length for k in range(3))
    parent=parents.get(b)
    if parent in centroids:
        direction,parent_distance=_normalised_vec(centroids[parent],head)
        length=max(min_length,min(max_length*0.35,parent_distance*0.30,display_scale*1.35))
        if parent_distance>1e-8:
            return tuple(head[k]+direction[k]*length for k in range(3))
    return (head[0],head[1]+max(min_length,display_scale),head[2])


def _make_armature(name, col, context, centroids, parents, bone_names, bind_matrices=None):
    bind_matrices=bind_matrices or {}
    arm_data=bpy.data.armatures.new(name)
    arm_obj=bpy.data.objects.new(name,arm_data)
    arm_obj.rotation_euler[0]=_ROT
    try:
        arm_data.display_type='STICK'
    except Exception:
        pass
    try:
        arm_obj.show_in_front=True
    except Exception:
        pass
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
        if p is not None and p in centroids and p!=b:
            children[p].append(b)
    display_scale=_bone_display_scale(centroids)

    for b,head in centroids.items():
        fb=f"{b[0][:6]}_b{b[1]:02d}" if isinstance(b,tuple) else f"bone_{b:02d}"
        e=eb.new(bone_names.get(b,fb))
        display_tail=_bone_display_tail(b,children,centroids,parents,bone_names,display_scale)
        display_length=max((Vector(display_tail)-Vector(head)).length,display_scale*0.08,1.0e-4)
        game_bind=bind_matrices.get(b)
        if game_bind is not None:
            try:
                # Preserve the exact global LTIM bind orientation.  Only the
                # constant local-axis conversion and display length are Blender
                # conveniences; neither changes runtime skinning.
                e.matrix=game_bind @ _GAME_TO_BLENDER_BONE_BASIS
                e.length=display_length
            except Exception as exc:
                print(f"[ltimesh] full bind matrix failed for {e.name}: {exc}")
                e.head=head
                e.tail=display_tail
        else:
            e.head=head
            e.tail=display_tail
        # The game hierarchy does not imply Blender connected joints.  Forcing
        # connection moves child heads and therefore destroys the exact bind
        # translations read from LTIM.
        e.use_connect=False
        bmap[b]=e

    for b,p in parents.items():
        if p is not None and p in bmap and b in bmap and p!=b:
            bmap[b].parent=bmap[p]
            bmap[b].use_connect=False

    bpy.ops.object.mode_set(mode='OBJECT')
    context.view_layer.objects.active=prev
    arm_data.pose_position='REST'
    arm_obj['ltimesh_armature_layout']='game_full_bind_v290'
    arm_obj['ltimesh_armature_display_scale']=float(display_scale)
    return arm_obj


# ════════════════════════════════════════════════════════════════════
#  PARSER
# ════════════════════════════════════════════════════════════════════

def _read_bone_positions(data, do):
    """Extract world-space bone positions from the bind-pose matrix table.

    Shrek.exe 0x00418892 copies mesh-descriptor +0x10/+0x14 into the
    runtime skin object.  The draw update at 0x00419B90 walks that exact table
    and combines each entry through the matrix routine at 0x004173E0 before
    uploading the 3×4 skin constants.  The bind pivot is therefore the row-3
    translation at bytes 48–59; it is not a Blender bone-tail endpoint.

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

def _read_bone_matrices(data, do):
    """Return complete LTIM global bind matrices in Blender column form.

    LTIM stores row-major row-vector matrices with translation in row 3.  A
    transpose converts them to Blender's column-vector convention without
    changing the game coordinate system.
    """
    n=_u32(data,do+0x10)
    ptr=_u32(data,do+0x14)
    if n<=0 or not ptr or ptr+n*64>len(data):
        return {}
    out={}
    for i in range(n):
        values=struct.unpack_from('<16f',data,ptr+i*64)
        matrix=Matrix((values[0:4],values[4:8],values[8:12],values[12:16])).transposed()
        try:
            if abs(matrix.to_3x3().determinant())<1.0e-8:
                continue
        except Exception:
            continue
        out[i]=matrix
    return out


def _read_ltim_bind_matrices(filepath):
    """Read the largest complete render-bone matrix table from an LTIM."""
    with open(filepath,'rb') as f:
        data=f.read()
    if data[:4]!=b'LTIM':
        return {}
    tc=_u32(data,0x08); to=_u32(data,0x0C)
    best={}
    for i in range(tc):
        base=to+i*12
        if base+12>len(data) or data[base+3]!=0x02:
            continue
        do=_u32(data,base+4)
        if not do or do+0x18>len(data):
            continue
        matrices=_read_bone_matrices(data,do)
        if len(matrices)>len(best):
            best=matrices
    if best:
        print(f"[ltimesh] full LTIM bind matrix table: {len(best)} entries")
    return best



class Submesh:
    __slots__=('mesh_name','mat_name','shader_name','tex_names',
               'verts','normals','uvs','tris','bone_indices',
               'bone_weights','bone_remap','bone_batches',
               'stride','extra_bytes',
               '_vert_off','_vert_count','_uv_off',
               '_header','_add_ptr','_add_count','_index_batches')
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
        # (records written before the descriptor, as shared names are, never overlap it)
        if first_tex is not None and first_tex > do and next_slot >= first_tex:
            out.extend(['']*(_TEX_SLOT_COUNT-len(out)))
            break
    if first_tex is not None and first_tex < do:
        # descriptor written by the new exporter: only the shader's real slots exist
        used={'shrekskin':8,'shrek_specular':2}.get(_mat_shader_name(d,do).lower(),1)
        out=out[:used]+['']*(_TEX_SLOT_COUNT-used)
    return out

def _mat_shader_name(d,do):
    if not do or do+8 > len(d):
        return ''
    try:
        return _texture_record_name(d,_u32(d,do+0x04)) or _name(d,_u32(d,do+0x04))
    except Exception:
        return ''

def _companion_texpack_path(source_path, must_exist=False):
    """Return the sibling TexPack whose basename matches the LTIM file.

    The engine builds level paths as ``data/LEVEL/NAME.texpack``. Therefore
    ``track.ltimesh`` uses ``track.texpack`` and ``object.ltimesh`` uses
    ``object.texpack``.  A numeric ``(n)`` upload suffix is tried only as a
    convenience when testing renamed copies outside the game directory.
    """
    source_path=os.path.abspath(source_path)
    folder=os.path.dirname(source_path)
    stem=os.path.splitext(os.path.basename(source_path))[0]
    stems=[stem]
    clean=re.sub(r'\(\d+\)$','',stem).rstrip()
    if clean and clean not in stems:
        stems.append(clean)

    try:
        names=os.listdir(folder)
        siblings={name.casefold():name for name in names}
    except OSError:
        names=[]; siblings={}
    candidates=[]
    for item in stems:
        wanted=item+'.texpack'
        actual=siblings.get(wanted.casefold(),wanted)
        candidates.append(os.path.join(folder,actual))
    # Uploaded test files may acquire unrelated numeric suffixes, e.g.
    # object(4).ltimesh beside object(2).texpack.  The in-game basename is still
    # ``object``; accept a numbered variant only after exact and clean names.
    if clean:
        rx=re.compile(r'^'+re.escape(clean)+r'(?:\(\d+\))?\.texpack$',re.I)
        for n in sorted((n for n in names if rx.fullmatch(n)),key=str.casefold):
            path=os.path.join(folder,n)
            if path not in candidates:
                candidates.append(path)
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    return '' if must_exist else candidates[0]




def _companion_level_bin_path(source_path, must_exist=False):
    """Resolve ``track.ltimesh`` -> sibling ``track.bin`` case-insensitively."""
    source_path=os.path.abspath(source_path)
    folder=os.path.dirname(source_path)
    stem=os.path.splitext(os.path.basename(source_path))[0]
    stems=[stem]
    clean=re.sub(r'\(\d+\)$','',stem).rstrip()
    if clean and clean not in stems:
        stems.append(clean)
    try:
        siblings={name.casefold():name for name in os.listdir(folder)}
    except OSError:
        siblings={}
    candidates=[]
    for item in stems:
        wanted=item+'.bin'
        actual=siblings.get(wanted.casefold(),wanted)
        candidates.append(os.path.join(folder,actual))
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    return '' if must_exist else candidates[0]



def _companion_named_bin_path(source_path,base_name,must_exist=False):
    """Find object.bin/song.bin, including upload suffixes such as ``(2)``.

    Real game folders use the exact names.  Renamed ChatGPT uploads often carry
    numeric suffixes, so prefer the source suffix and then accept a unique
    sibling variant rather than requiring the user to rename files repeatedly.
    """
    source_path=os.path.abspath(source_path)
    folder=os.path.dirname(source_path)
    stem=os.path.splitext(os.path.basename(source_path))[0]
    m=re.search(r'(\(\d+\))$',stem)
    suffix=m.group(1) if m else ''
    clean=re.sub(r'\(\d+\)$','',stem).rstrip()
    wanted=[]
    if clean.casefold()==base_name.casefold():
        wanted.append(stem+'.bin')
    if suffix:
        wanted.append(base_name+suffix+'.bin')
    wanted.append(base_name+'.bin')
    try:
        names=os.listdir(folder)
        siblings={n.casefold():n for n in names}
    except OSError:
        names=[]; siblings={}
    candidates=[]
    for name in wanted:
        actual=siblings.get(name.casefold(),name)
        path=os.path.join(folder,actual)
        if path not in candidates:
            candidates.append(path)
    variant_re=re.compile(r'^'+re.escape(base_name)+r'(?:\(\d+\))?\.bin$',re.I)
    variants=[os.path.join(folder,n) for n in names if variant_re.fullmatch(n)]
    for path in sorted(variants,key=lambda x:os.path.basename(x).casefold()):
        if path not in candidates:
            candidates.append(path)
    for path in candidates:
        if os.path.isfile(path):
            return path
    return '' if must_exist else (candidates[0] if candidates else os.path.join(folder,base_name+'.bin'))


def _companion_object_bin_path(source_path,must_exist=False):
    return _companion_named_bin_path(source_path,'object',must_exist)


def _companion_song_bin_path(source_path,must_exist=False):
    return _companion_named_bin_path(source_path,'song',must_exist)


def _companion_player_db_path(source_path,must_exist=False):
    """Resolve the character gameplay database beside an LTIM copy.

    Retail installs commonly call it ``player.db`` while extracted/uploaded
    copies often become ``player.db.bin`` or gain a ``(n)`` suffix.
    """
    source_path=os.path.abspath(source_path)
    folder=os.path.dirname(source_path)
    try:
        names=os.listdir(folder)
    except OSError:
        names=[]
    preferred=('player.db.bin','player.db','player.bin')
    folded={n.casefold():n for n in names}
    candidates=[]
    for wanted in preferred:
        actual=folded.get(wanted.casefold(),wanted)
        candidates.append(os.path.join(folder,actual))
    variants=[]
    rx=re.compile(r'^player(?:\.db)?(?:\(\d+\))?(?:\.db)?\.bin$|^player\.db(?:\(\d+\))?$',re.I)
    for n in names:
        if rx.fullmatch(n):
            variants.append(os.path.join(folder,n))
    for path in sorted(variants,key=lambda x:os.path.basename(x).casefold()):
        if path not in candidates:
            candidates.append(path)
    for path in candidates:
        if os.path.isfile(path):
            return path
    return '' if must_exist else candidates[0]


def _parse_player_db(player_path):
    """Parse the generic player DB dictionary and AttackMoveRegion records.

    The executable's generic BIN loader relocates the data blob at file +0x40.
    The player root stores a pointer/count dictionary at data +0x14/+0x18; each
    dictionary record is 0x10 bytes.  Existing attack-region values are 0x40-byte
    Game::AttackMoveRegion records whose external type id is 0xF2CFE08D.

    Several integer fields remain deliberately exposed as raw values because the
    executable consumes them as flags/type hashes and the supplied database does
    not contain reflection names for every bit.  Geometry is never guessed.
    """
    with open(player_path,'rb') as f:
        raw=f.read()
    if len(raw)<0x40:
        raise ValueError('player.db is shorter than its 0x40-byte header')
    data_base=0x40
    data_size=_u32(raw,0x10)
    data_end=data_base+data_size
    if data_size<0x40 or data_end>len(raw):
        raise ValueError(f'Invalid player.db data size 0x{data_size:X}')
    table_rel=_u32(raw,data_base+0x14)
    count=_u32(raw,data_base+0x18)
    table=data_base+table_rel
    if count>100000 or table<data_base or table+count*0x10>data_end:
        raise ValueError('Invalid player.db root dictionary')
    entries=[]; regions=[]
    for index in range(count):
        e=table+index*0x10
        name_rel=_u32(raw,e)
        value_rel=_u32(raw,e+4)
        name=_cstr(raw,data_base+name_rel,0x100) if name_rel and data_base+name_rel<data_end else ''
        value=data_base+value_rel if value_rel else 0
        rec={'index':index,'name':name,'name_rel':name_rel,'value_rel':value_rel,
             'entry_offset':e,'value_offset':value}
        entries.append(rec)
        if not value or value+0x40>data_end:
            continue
        signature=_u32(raw,value)
        if signature!=0xF2CFE08D:
            continue
        # Confirm the semantic name as well.  This rejects unrelated records that
        # happen to share the same external reference in future character DBs.
        if 'region' not in name.casefold():
            continue
        words=struct.unpack_from('<16I',raw,value)
        floats=struct.unpack_from('<16f',raw,value)
        regions.append({
            **rec,'signature':signature,'words':words,'floats':floats,
            'time':floats[1],
            'raw_08':words[2],'raw_0c':words[3],
            'vector_a':tuple(floats[4:7]),'raw_1c':words[7],
            'vector_b':tuple(floats[8:11]),'raw_2c':words[11],
            'angle_cos':floats[12],'raw_34':words[13],
            'reach':floats[14],'raw_3c':words[15],
        })
    return {'path':os.path.abspath(player_path),'raw':raw,'data_size':data_size,
            'entries':entries,'regions':regions,'root_count':count}


def _fixed_ascii(d,o,size):
    if o < 0 or o+size > len(d):
        return ''
    return bytes(d[o:o+size]).split(b'\x00',1)[0].decode('ascii',errors='replace')


def _parse_level_bin(bin_path):
    """Parse the generic serialized BIN layout used by ``Game::LevelMesh``.

    Shrek.exe routine 0x00410DF0 lays the file out as follows:

    - data blob at file +0x40, length from header +0x10;
    - relocation groups: count at +0x18, 0x10 bytes each;
    - object descriptors: count at +0x24, 0x80 bytes each;
    - type descriptors: count at +0x2C, 0x40 bytes each.

    Each 0x80-byte object descriptor stores a 0x3C-byte path, a 0x3C-byte
    object name, a type id at +0x78 and a data reference at +0x7C.  Type 2 is
    ``Game::LevelMesh`` in the supplied track.  Its reference points to field
    +0x24 of a 0x40-byte placement record, so the inherited transform starts
    0x24 bytes before it.  This avoids scanning for names or assuming object
    descriptor order, which is deliberately shuffled in track.bin.
    """
    with open(bin_path,'rb') as f:
        d=f.read()
    if len(d) < 0x40:
        raise ValueError('BIN is shorter than its 0x40-byte header')

    data_base=0x40
    data_size=_u32(d,0x10)
    reloc_count=_u32(d,0x18)
    object_count=_u32(d,0x24)
    type_count=_u32(d,0x2C)
    data_end=data_base+data_size
    object_table=data_end+reloc_count*0x10
    object_end=object_table+object_count*0x80
    type_end=object_end+type_count*0x40
    if data_size < 0x10 or data_end > len(d):
        raise ValueError(f'Invalid BIN data blob size 0x{data_size:X}')
    if object_count <= 1 or object_count > 100000:
        raise ValueError(f'Invalid BIN object count {object_count}')
    if object_end > len(d) or type_end > len(d):
        raise ValueError('BIN object/type descriptor tables exceed file size')

    type_refs={}
    for type_index in range(type_count):
        t=object_end+type_index*0x40
        type_name=_fixed_ascii(d,t,0x3C)
        type_ref=_u32(d,t+0x3C)
        if type_name:
            type_refs[type_name.casefold()]=type_ref

    # The level's Havok table is another generic pointer/count container.
    # Its 0x18-byte records bind a physics body name and LTIM mesh name to a
    # LevelMesh index.  The rigid-body world transform itself lives in the
    # companion track.shx, which is why flag-0x40 pieces cannot be placed from
    # track.bin alone.
    havok_entries=[]
    havok_ref=type_refs.get('havok')
    if havok_ref is not None:
        hroot=data_base+havok_ref
        if hroot+8 <= data_end:
            harr=data_base+_u32(d,hroot)
            hcount=_u32(d,hroot+4)
            if 0 <= hcount <= 100000 and harr >= data_base and harr+hcount*0x18 <= data_end:
                for hi in range(hcount):
                    h=harr+hi*0x18
                    body_ptr=_u32(d,h)
                    mesh_ptr=_u32(d,h+4)
                    havok_entries.append({
                        'index':hi,
                        'body_name':_cstr(d,data_base+body_ptr,0x80) if body_ptr else '',
                        'mesh_name':_cstr(d,data_base+mesh_ptr,0x80) if mesh_ptr else '',
                        'level_mesh_index':struct.unpack_from('<i',d,h+8)[0],
                        'enabled':_u32(d,h+0x0C),
                        'field_10':_u32(d,h+0x10),
                        'field_14':_u32(d,h+0x14),
                        'record_offset':h,
                    })

    records={}
    root_name=''
    root_path=''
    for descriptor_index in range(object_count):
        o=object_table+descriptor_index*0x80
        path=_fixed_ascii(d,o,0x3C)
        name=_fixed_ascii(d,o+0x3C,0x3C)
        type_id=_u32(d,o+0x78)
        data_ref=_u32(d,o+0x7C)
        if type_id == 1:
            root_name=name
            root_path=path
            continue
        if type_id != 2:
            continue

        rec=data_base+data_ref-0x24
        first_rec=data_base+0x10
        if rec < first_rec or rec+0x40 > data_end or (rec-first_rec)%0x40:
            raise ValueError(
                f'Invalid LevelMesh reference 0x{data_ref:X} for {name!r}')
        index=(rec-first_rec)//0x40
        if index in records:
            raise ValueError(f'Duplicate LevelMesh record index {index}')

        pointer_name=''
        name_ptr=_u32(d,rec+0x20)
        if name_ptr and data_base+name_ptr < data_end:
            pointer_name=_cstr(d,data_base+name_ptr,0x80)
        if pointer_name and pointer_name != name:
            raise ValueError(
                f'LevelMesh name mismatch at record {index}: '
                f'{name!r} != {pointer_name!r}')

        pos=struct.unpack_from('<3f',d,rec)
        quat=struct.unpack_from('<4f',d,rec+0x10)  # x, y, z, w
        qlen=math.sqrt(sum(v*v for v in quat))
        if qlen > 1.0e-8:
            quat=tuple(v/qlen for v in quat)
        else:
            quat=(0.0,0.0,0.0,1.0)
        records[index]={
            'index':index,
            'name':name or pointer_name or f'LevelMesh_{index}',
            'path':path,
            'position':pos,
            'quaternion_xyzw':quat,
            'flags':_u32(d,rec+0x28),
            'parent':struct.unpack_from('<i',d,rec+0x2C)[0],
            'link':struct.unpack_from('<i',d,rec+0x30)[0],
            'instance':struct.unpack_from('<i',d,rec+0x34)[0],
            'aux':struct.unpack_from('<i',d,rec+0x38)[0],
            'record_offset':rec,
            'descriptor_index':descriptor_index,
        }

    if not records:
        raise ValueError('BIN contains no Game::LevelMesh (type 2) records')
    ordered=[records[k] for k in sorted(records)]
    for r in ordered:
        parent=r['parent']
        if parent != -1 and parent not in records:
            raise ValueError(
                f"LevelMesh {r['index']} has invalid parent index {parent}")
    return {
        'root_name':root_name,
        'root_path':root_path,
        'records':ordered,
        'records_by_index':records,
        'object_count':object_count,
        'type_count':type_count,
        'data_size':data_size,
        'type_refs':type_refs,
        'havok_entries':havok_entries,
    }


def _level_name_key(name):
    return str(name or '').strip().casefold()
def _texpack_label(texpack_path):
    return os.path.basename(texpack_path) if texpack_path else 'matching .texpack'


def _texpack_hashes(texpack_path):
    """Return {texture_name: hash} from a companion KPXT TexPack."""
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
        raise ValueError("Not a KPXT .texpack file")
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


_TEXPACK_CACHE={}
_IMAGE_EXTENSIONS=('.png','.dds','.tga','.bmp','.jpg','.jpeg')


def _safe_cache_name(name):
    cleaned=re.sub(r'[^A-Za-z0-9._-]+','_',str(name or '')).strip('._')
    return cleaned or 'texture'


def _texture_animation_manifest(data):
    """Return ordered frame names from a TexPack animation-list payload.

    ``fireanim`` is a plain CRLF list (fire1.tga ... fire45.tga).  TexPack frame
    entries themselves contain DDS data and are resolved by basename, matching
    the game's resource lookup rather than trusting the historical .tga suffix.
    """
    if not data or b'\x00' in data:
        return []
    try:
        text=data.decode('ascii')
    except Exception:
        return []
    lines=[line.strip() for line in text.replace('\r','\n').split('\n') if line.strip()]
    if len(lines)<2 or len(lines)>4096:
        return []
    out=[]
    for line in lines:
        if len(line)>128 or any(ch in line for ch in '<>"|?*'):
            return []
        base,ext=os.path.splitext(os.path.basename(line))
        if not base or ext.casefold() not in _IMAGE_EXTENSIONS:
            return []
        out.append(line)
    return out


def _texture_data_extension(data):
    if data[:4]==b'DDS ':
        return '.dds'
    if data[:8]==b'\x89PNG\r\n\x1a\n':
        return '.png'
    if data[:2]==b'BM':
        return '.bmp'
    if data[:2] in (b'\xff\xd8',):
        return '.jpg'
    if data[:4]==b'TIM2':
        return '.tm2'
    if data[:4]==b'GCNT':
        return '.gct'
    # PC TexPacks normally contain complete DDS files. Unknown payloads are
    # still cached for extraction, but Blender will not be asked to load them.
    return '.bin'


def _prepare_texpack_texture_cache(texpack_path):
    """Extract a KPXT TexPack and resolve image-animation manifests.

    Normal entries are cached as images.  A manifest such as ``fireanim`` is
    cached as text *and* expanded into a consistently numbered image sequence
    so Blender can preview the same ordered frames used by the game.
    """
    if not texpack_path or not os.path.isfile(texpack_path):
        return {}
    st=os.stat(texpack_path)
    key=(os.path.abspath(texpack_path),int(st.st_mtime_ns),int(st.st_size))
    cached=_TEXPACK_CACHE.get(key)
    if cached is not None:
        return cached
    _endian,_header,entries=_read_texpack(texpack_path)
    token=hashlib.sha1((key[0]+'|'+str(key[1])+'|'+str(key[2])).encode('utf-8')).hexdigest()[:16]
    out_dir=os.path.join(tempfile.gettempdir(),'shrek_ltimesh_texcache',token)
    os.makedirs(out_dir,exist_ok=True)
    lookup={}; records=[]
    for index,entry in enumerate(entries):
        name=str(entry.get('name','') or '')
        data=entry.get('data',b'')
        ext=_texture_data_extension(data)
        manifest=_texture_animation_manifest(data)
        if manifest:
            ext='.anim.txt'
        filename=f"{index:04d}_{_safe_cache_name(name)}{ext}"
        path=os.path.join(out_dir,filename)
        if not os.path.isfile(path) or os.path.getsize(path)!=len(data):
            with open(path,'wb') as f:
                f.write(data)
        record={'name':name,'path':path,'ext':ext,'hash':int(entry.get('hash',0)),
                'loadable':ext in _IMAGE_EXTENSIONS,'manifest_frames':manifest}
        records.append(record)
        if name:
            lookup[name]=record
            lookup[name.casefold()]=record

    # Resolve each manifest after all ordinary texture entries are known.
    for record in records:
        manifest=record.get('manifest_frames') or []
        if not manifest:
            continue
        resolved=[]
        for frame in manifest:
            base=os.path.splitext(os.path.basename(frame))[0]
            frame_rec=lookup.get(base) or lookup.get(base.casefold())
            if not frame_rec or not frame_rec.get('loadable'):
                resolved.append({'name':frame,'base':base,'path':'','missing':True})
            else:
                resolved.append({'name':frame,'base':base,'path':frame_rec['path'],'missing':False})
        valid=[r for r in resolved if not r['missing']]
        record['animation_frames']=resolved
        record['frame_count']=len(resolved)
        record['missing_frames']=sum(1 for r in resolved if r['missing'])
        if valid and len(valid)==len(resolved):
            seq_dir=os.path.join(out_dir,'anim_'+_safe_cache_name(record['name']))
            os.makedirs(seq_dir,exist_ok=True)
            seq_paths=[]
            for frame_index,frame in enumerate(valid,1):
                src=frame['path']
                ext=os.path.splitext(src)[1].casefold() or '.dds'
                dst=os.path.join(seq_dir,f"{_safe_cache_name(record['name'])}_{frame_index:04d}{ext}")
                # Copy bytes instead of symlinking: Windows Blender installations
                # and temporary directories are not consistently symlink-friendly.
                if not os.path.isfile(dst) or os.path.getsize(dst)!=os.path.getsize(src):
                    with open(src,'rb') as fi, open(dst,'wb') as fo:
                        fo.write(fi.read())
                seq_paths.append(dst)
            record['sequence_path']=seq_paths[0]
            record['sequence_paths']=seq_paths
            record['loadable']=True
            record['is_animation']=True
        else:
            record['is_animation']=True
            record['loadable']=False
    lookup['__texpack__']={'path':os.path.abspath(texpack_path),'directory':out_dir,
                           'count':len(entries),
                           'animation_count':sum(1 for r in records if r.get('is_animation'))}
    _TEXPACK_CACHE.clear()
    _TEXPACK_CACHE[key]=lookup
    return lookup


def _find_loose_texture(tex_dir,name):
    if not tex_dir or not name:
        return ''
    try:
        siblings={entry.casefold():entry for entry in os.listdir(tex_dir)}
    except OSError:
        siblings={}
    for ext in _IMAGE_EXTENSIONS:
        wanted=(name+ext).casefold()
        actual=siblings.get(wanted)
        if actual:
            return os.path.join(tex_dir,actual)
    return ''


def _texture_source_record(name,tex_dir,texpack_lookup):
    rec=(texpack_lookup or {}).get(name) or (texpack_lookup or {}).get(str(name).casefold())
    if rec:
        return rec
    loose=_find_loose_texture(tex_dir,name)
    if loose:
        return {'name':name,'path':loose,'loadable':True,'is_animation':False}
    return None


def _texture_source_path(name,tex_dir,texpack_lookup):
    loose=_find_loose_texture(tex_dir,name)
    if loose:
        return loose
    rec=(texpack_lookup or {}).get(name) or (texpack_lookup or {}).get(str(name).casefold())
    if rec and rec.get('loadable'):
        return rec.get('path','')
    return ''


def _material_needs_alpha(mat_name,shader_name,tex_name):
    shader=str(shader_name or '').casefold()
    words=' '.join((str(mat_name or ''),str(tex_name or ''))).casefold()
    # The old importer connected alpha for every DXT texture. Many game assets
    # store masks or unused values there, turning whole meshes invisible in
    # Material Preview. Keep ordinary materials opaque and enable cutout only
    # for shaders/assets that visibly rely on it.
    if 'grass' in shader:
        return True
    alpha_tokens=('grass','leaf','leaves','frond','foliage','bush','plant','fern')
    return any(token in words for token in alpha_tokens)


def _load_blender_image(path,non_color=False):
    if not path:
        return None
    try:
        image=bpy.data.images.load(path,check_existing=True)
    except TypeError:
        image=bpy.data.images.load(path)
    except Exception as exc:
        print(f"[ltimesh] texture load failed: {os.path.basename(path)}: {exc}")
        return None
    if non_color:
        try: image.colorspace_settings.name='Non-Color'
        except Exception: pass
    return image


def _load_blender_image_sequence(record,non_color=False):
    """Load the first frame of a TexPack animation.

    Blender's DDS image-sequence path is inconsistent across versions and often
    leaves Material Preview stuck on frame one.  v2.69 swaps the image datablock
    from a frame-change handler instead, which also works when an animation lives
    in a reflection/effect slot rather than diffuse.
    """
    paths=list((record or {}).get('sequence_paths') or [])
    path=paths[0] if paths else str((record or {}).get('sequence_path','') or '')
    image=_load_blender_image(path,non_color=non_color)
    if image is None:
        return None
    image['ltimesh_animation_manifest']=str(record.get('name',''))
    image['ltimesh_animation_frames']=int(record.get('frame_count',len(paths)))
    return image


def _animated_node_paths(node):
    try:
        raw=str(node.get('ltimesh_animation_paths','') or '')
        value=json.loads(raw) if raw else []
        return [str(p) for p in value if p]
    except Exception:
        return []


def _refresh_animated_texture_nodes(scene=None,force=False):
    """Swap animated TexPack image nodes to the current Blender timeline frame."""
    try:
        frame=int(getattr(scene,'frame_current',1) if scene is not None else 1)
        materials=list(getattr(bpy.data,'materials',[]))
    except Exception:
        return 0
    changed=0
    for mat in materials:
        tree=getattr(mat,'node_tree',None)
        if not tree:
            continue
        loop=bool(getattr(mat,'ltimesh_texture_animation_loop',True))
        for node in getattr(tree,'nodes',[]):
            paths=_animated_node_paths(node)
            if not paths:
                continue
            start=max(1,int(node.get('ltimesh_animation_start',1) or 1))
            raw_index=frame-start
            if loop:
                index=raw_index % len(paths)
            else:
                index=max(0,min(len(paths)-1,raw_index))
            if not force and int(node.get('ltimesh_animation_current',-1))==index:
                continue
            non_color=bool(node.get('ltimesh_animation_non_color',False))
            image=_load_blender_image(paths[index],non_color=non_color)
            if image is None:
                continue
            try:
                node.image=image
                node['ltimesh_animation_current']=index
                node.label=f"{node.get('ltimesh_animation_base_label',node.label)} [frame {index+1}/{len(paths)}]"
                changed+=1
            except Exception:
                pass
    return changed


def _ltimesh_frame_change_handler(scene,*_args):
    _refresh_animated_texture_nodes(scene,False)


def _install_ltimesh_handlers():
    try:
        handlers=bpy.app.handlers.frame_change_post
        if _ltimesh_frame_change_handler not in handlers:
            handlers.append(_ltimesh_frame_change_handler)
    except Exception:
        pass


def _remove_ltimesh_handlers():
    try:
        handlers=bpy.app.handlers.frame_change_post
        while _ltimesh_frame_change_handler in handlers:
            handlers.remove(_ltimesh_frame_change_handler)
    except Exception:
        pass


def _refresh_texpack_materials(texpack_path):
    """Re-extract a modified TexPack and rebuild every material using it."""
    _TEXPACK_CACHE.clear()
    if not texpack_path or not os.path.isfile(texpack_path):
        return 0
    try:
        lookup=_prepare_texpack_texture_cache(texpack_path)
    except Exception as exc:
        print(f'[ltimesh] TexPack refresh failed: {exc}')
        return 0
    target=os.path.normcase(os.path.abspath(texpack_path))
    count=0
    for mat in list(getattr(bpy.data,'materials',[])):
        source=str(mat.get('ltimesh_texpack_source','') or '')
        if source and os.path.normcase(os.path.abspath(source))==target:
            _rebuild_material_nodes(mat,os.path.dirname(texpack_path),texpack_path,lookup)
            count+=1
    try:
        _refresh_animated_texture_nodes(getattr(bpy.context,'scene',None),True)
    except Exception:
        pass
    return count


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
        print(f"  [WARN] texture '{name}' not found in companion TexPack; generated hash=0x{h:08X}")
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


def _read_stream_descriptor(data, desc, label):
    """Return (payload_offset, payload_size, magic) for an LTIM stream.

    The executable's LTIM relocation routine fixes submesh stream descriptor
    pointers at +0x30, +0x34, +0x38, +0x3C and +0x40, then fixes the payload
    pointer at descriptor +0x00.  Read those fields directly rather than
    scanning for the 0x00080000 marker in unrelated shader/name data.
    """
    if not desc or desc + 16 > len(data):
        raise ValueError(f"Invalid {label} descriptor pointer 0x{desc:X}")
    ptr=_u32(data,desc)
    size=_u32(data,desc+4)
    magic=_u32(data,desc+8)
    if not ptr or ptr + size > len(data):
        raise ValueError(
            f"Invalid {label} payload: ptr=0x{ptr:X}, size=0x{size:X}")
    return ptr,size,magic


def parse_ltimesh(filepath, include_disabled=False):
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
            # Older exporter builds disabled a structural slot by zeroing only
            # the visible index/vertex counts.  Shrek.exe still relocates the
            # untouched stream descriptors, so an export template can recover
            # the original capacity from those descriptor sizes.  Normal
            # imports continue to hide disabled records.
            if vc == 0 or fc == 0:
                if not include_disabled:
                    print(f"  [SKIP] disabled/no-data submesh: {mname}.{mat}")
                    continue
                try:
                    _fo,_fs,_im=_read_stream_descriptor(data,_u32(data,sh+0x30),'disabled index')
                    _vo,_vs,_vm=_read_stream_descriptor(data,_u32(data,sh+0x34),'disabled vertex')
                    if vc == 0 and st > 0 and _vs % st == 0:
                        vc=_vs//st
                    if fc == 0 and _fs % 2 == 0:
                        fc=_fs//2
                except ValueError:
                    pass
                if vc == 0 or fc == 0:
                    print(f"  [SKIP] unrecoverable disabled submesh: {mname}.{mat}")
                    continue
                print(f"  [RECOVER] disabled slot {mname}.{mat}: {vc}v/{fc} indices")
            tex=_tex_slots(data,md)
            shader=_mat_shader_name(data,md)
            # The executable relocates these descriptor pointers directly:
            # +0x30 index stream, +0x34 primary vertex stream, +0x38 optional
            # separate UV stream.  Use them instead of assuming contiguous data.
            idesc=_u32(data,sh+0x30)
            vdesc=_u32(data,sh+0x34)
            try:
                fo,fs,_imagic=_read_stream_descriptor(data,idesc,'index')
                vo,vs,_vmagic=_read_stream_descriptor(data,vdesc,'vertex')
            except ValueError as exc:
                print(f"  [SKIP] {mname}.{mat}: {exc}")
                continue
            if fs < fc*2:
                print(f"  [SKIP] short index stream: {mname}.{mat} "
                      f"need={fc*2} have={fs}")
                continue
            if vs < vc*st:
                print(f"  [SKIP] short vertex stream: {mname}.{mat} "
                      f"need={vc*st} have={vs}")
                continue

            # positions + normals + source bytes
            verts=[]; normals=None; extra=[]
            uvo,nro=_STRIDE[st]
            if nro is not None: normals=[]
            for vi in range(vc):
                base=vo+vi*st
                verts.append(struct.unpack_from('<3f',data,base))
                if nro is not None:
                    normals.append(struct.unpack_from('<3f',data,base+nro))
                extra.append(bytes(data[base+12:base+st]))

            raw=list(struct.unpack_from(f'<{fc}H',data,fo))

            # A submesh can contain multiple independent draw calls.  The
            # executable relocates this 0x1C-byte table at +0x48.
            add_cnt,add_ptr,batch_records,index_batches = \
                _draw_batch_records(data,sh,fc)
            tris=_strip(raw,vc,verts,normals=normals,
                        ranges=index_batches or [(0,fc)])

            # UVs are embedded for 24/32/36/64-byte streams.  Stride 56 uses
            # the separately relocated +0x38 stream descriptor.
            if uvo is not None:
                uvs=[(_f32(data,vo+vi*st+uvo),1.0-_f32(data,vo+vi*st+uvo+4))
                     for vi in range(vc)]
                uso=None
            else:
                uvdesc=_u32(data,sh+0x38)
                try:
                    uso,uss,_umagic=_read_stream_descriptor(data,uvdesc,'UV')
                except ValueError as exc:
                    print(f"  [SKIP] {mname}.{mat}: {exc}")
                    continue
                if uss < vc*8:
                    print(f"  [SKIP] short UV stream: {mname}.{mat} "
                          f"need={vc*8} have={uss}")
                    continue
                uvs=[(_f32(data,uso+vi*8),1.0-_f32(data,uso+vi*8+4))
                     for vi in range(vc)]
            # bone indices + remap  (skinned stride 56/64)
            bi=None; bw=None; bone_remap=None; bone_batches=None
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
                full_remap = _read_bone_remap(data, rem_ptr, bc)
                if bc > 0 and add_cnt == 0:
                    # Single-batch meshes usually store their local→global
                    # bone remap directly at submesh + 0x0C.  Without this,
                    # local indices 0..N were treated as global bones, so
                    # most Fiona parts skinned to the wrong skeleton joints.
                    bone_remap = full_remap
                elif add_cnt > 0 and bc > 0:
                    # Read all add_ptr blocks (28 bytes each: type,ptr,sv,cv,...)
                    blocks=[(rec[0],rec[1],rec[2],rec[3])
                            for rec in batch_records]
                    if add_cnt == 1 and blocks:
                        # Single batch: global remap for all vertices
                        pairs_ptr=blocks[0][1]
                        bone_remap=_read_bone_remap(data, pairs_ptr, bc)
                    elif blocks:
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
                _header=sh,_add_ptr=add_ptr,_add_count=add_cnt,
                _index_batches=index_batches))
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

def _normalized_material_function(value):
    value=str(value or '').strip().casefold()
    aliases={
        'shreksimple':'shreksimple', 'shrek_simple':'shreksimple',
        'shrekskin':'shrekskin', 'shrek_skin':'shrekskin',
        'shrek_grass':'shrek_grass', 'shrek_layered':'shrek_layered',
        'shrek_puppet':'shrek_puppet', 'shrek_scrolluv':'shrek_scrolluv',
        'shrek_skinspritefx':'shrek_skinspritefx', 'shrek_skin_sprite_fx':'shrek_skinspritefx',
        'shrek_specular':'shrek_specular', 'shrek_staticlit':'shrek_staticlit',
    }
    return aliases.get(value,value)


def _material_function_update(mat,context):
    try:
        value=str(mat.ltimesh_material_function)
        if value!='CUSTOM':
            mat['ltimesh_shader']=value
        _material_preview_property_update(mat,context)
    except Exception:
        pass


def _material_preview_property_update(mat,context):
    try:
        if mat.get('superslam_gc_material_name',''):
            _gamecube.rebuild_material_preview(mat)
        elif mat.get('superslam_ps2_material_name',''):
            _ps2.rebuild_material_preview(mat)
        elif mat.get('superslam_apkf_material_name',''):
            _apkf.rebuild_material_preview(mat)
        else:
            _rebuild_material_nodes(mat,'',str(mat.get('ltimesh_texpack_source','') or ''))
    except Exception:
        pass


def _material_tex_names(mat):
    return [str(mat.get(f'ltimesh_tex_{k}','') or '') for k in range(_TEX_SLOT_COUNT)]



def _shrekskin_active_slots(mat):
    """Return the paired ShrekSkin diffuse/reflection slots selected for preview."""
    try:
        set_index=int(str(getattr(mat,'ltimesh_skin_texture_set','0') or '0'))
    except Exception:
        set_index=0
    set_index=max(0,min(3,set_index))
    return set_index,set_index+4


def _set_principled_specular_link(links,source,bsdf):
    target=bsdf.inputs.get('Specular IOR Level') or bsdf.inputs.get('Specular')
    if target is None:
        return False
    try:
        links.new(source,target)
        return True
    except Exception:
        return False


def _rebuild_material_nodes(m,tex_dir='',texpack_path='',texpack_lookup=None):
    """Build a readable Blender preview without altering serialized LTIM data.

    ShrekSkin reflection textures are previewed as a controlled overlay.  The
    engine's exact reflection-vector math is proprietary, so this is deliberately
    a preview graph; slot names and export values remain exact.
    """
    shader=_normalized_material_function(m.get('ltimesh_shader',''))
    tex_names=_material_tex_names(m)
    mat_name=str(m.get('ltimesh_material_name',m.name) or m.name)
    if texpack_path and not texpack_lookup:
        try: texpack_lookup=_prepare_texpack_texture_cache(texpack_path)
        except Exception: texpack_lookup={}
    if not tex_dir and texpack_path:
        tex_dir=os.path.dirname(texpack_path)

    # Rebuilding a material must not retain animation metadata from a previous
    # descriptor that happened to share its Blender name.
    for key in ('ltimesh_texture_animation_manifest','ltimesh_texture_animation_frames',
                'ltimesh_texture_animation_missing','ltimesh_texture_animation_slot','ltimesh_reflection_slot'):
        try:
            if key in m: del m[key]
        except Exception:
            pass

    m.use_nodes=True
    nd=m.node_tree.nodes; lk=m.node_tree.links
    nd.clear()
    out=nd.new('ShaderNodeOutputMaterial'); out.location=(760,0)
    bsdf=nd.new('ShaderNodeBsdfPrincipled'); bsdf.location=(430,0); bsdf.name='LTIM_Principled'
    lk.new(bsdf.outputs['BSDF'],out.inputs['Surface'])

    use_alpha=_material_needs_alpha(mat_name,shader,tex_names[0] if tex_names else '')
    m['ltimesh_use_alpha']=bool(use_alpha)
    if not use_alpha:
        try: bsdf.inputs['Alpha'].default_value=1.0
        except Exception: pass
        try: m.blend_method='OPAQUE'
        except Exception: pass
    else:
        try: m.surface_render_method='DITHERED'
        except Exception:
            try: m.blend_method='CLIP'
            except Exception: pass
        try: m.alpha_threshold=0.25
        except Exception: pass

    image_nodes={}
    for k,tn in enumerate(tex_names):
        if not tn:
            continue
        n=nd.new('ShaderNodeTexImage')
        n.name=f'LTIM_Texture_{k}'
        n.location=(-760,160-k*190)
        n.label=f"{k} {_tex_slot_label(shader,k)}: {tn}"
        rec=_texture_source_record(tn,tex_dir,texpack_lookup)
        path=str((rec or {}).get('path','') or '')
        is_animation=bool(rec and rec.get('is_animation'))
        # Animated reflection/effect maps such as fireanim carry visible colour;
        # loading them as Non-Color made the preview look like a grey mask.
        non_color=((shader=='shrek_specular' and k==1) or (shader=='shrekskin' and k>=4)) and not is_animation
        if is_animation:
            image=_load_blender_image_sequence(rec,non_color=non_color)
        else:
            image=_load_blender_image(path,non_color=non_color)
        if image:
            n.image=image
            n['ltimesh_texture_name']=tn
            n['ltimesh_texture_source']=str((rec or {}).get('sequence_path',path) or path)
            if is_animation:
                count=int(rec.get('frame_count',0))
                paths=list(rec.get('sequence_paths') or [])
                n.label+=f' [animated: {count} frames]'
                n['ltimesh_animation_base_label']=n.label
                n['ltimesh_animation_manifest']=tn
                n['ltimesh_animation_frames']=count
                n['ltimesh_animation_paths']=json.dumps(paths)
                n['ltimesh_animation_start']=1
                n['ltimesh_animation_non_color']=bool(non_color)
                n['ltimesh_animation_current']=-1
                m['ltimesh_texture_animation_manifest']=tn
                m['ltimesh_texture_animation_frames']=count
                m['ltimesh_texture_animation_missing']=int(rec.get('missing_frames',0))
                m['ltimesh_texture_animation_slot']=int(k)
        else:
            n.label+=' [not loadable/found]'
        image_nodes[k]=n

    # ShrekSkin has four complete texture sets.  Slots 0-3 are the four
    # diffuse/recolour variants and slots 4-7 are their matching reflection or
    # effect textures.  Preview the selected pair instead of permanently using
    # diffuse slot 0 and the first populated reflection slot.
    if shader=='shrekskin':
        active_diffuse_slot,active_reflection_slot=_shrekskin_active_slots(m)
        diffuse=image_nodes.get(active_diffuse_slot) or image_nodes.get(0)
        if diffuse is not None and active_diffuse_slot not in image_nodes:
            active_diffuse_slot=0
        m['ltimesh_skin_active_diffuse_slot']=int(active_diffuse_slot)
        m['ltimesh_skin_active_reflection_slot']=int(active_reflection_slot)
    else:
        active_diffuse_slot=0
        active_reflection_slot=None
        diffuse=image_nodes.get(0)
    diffuse_output=diffuse.outputs['Color'] if diffuse else None

    # Animated textures in non-diffuse slots are active colour/effect inputs,
    # not invisible metadata. For ShrekSkin, only the selected texture pair is
    # previewed; the other three pairs remain loaded and exportable.
    if shader=='shrekskin':
        animation_candidates=(active_reflection_slot,active_diffuse_slot)
        animated_slot=next((k for k in animation_candidates
                            if image_nodes.get(k) and
                            image_nodes[k].get('ltimesh_animation_manifest','')),None)
    else:
        animated_slot=next((k for k,n in image_nodes.items()
                            if n.get('ltimesh_animation_manifest','')),None)
    animated=image_nodes.get(animated_slot) if animated_slot is not None else None
    animation_mode=str(getattr(m,'ltimesh_animation_preview_mode','ADD') or 'ADD')
    animation_enabled=bool(getattr(m,'ltimesh_texture_animation_preview',True))
    animation_strength=max(0.0,min(2.0,float(getattr(m,'ltimesh_animation_strength',0.65) or 0.0)))
    if animated is not None and animated_slot!=0 and animation_enabled:
        if animation_mode in {'ADD','SCREEN'} and diffuse_output is not None:
            mix=nd.new('ShaderNodeMixRGB'); mix.name='LTIM_AnimatedEffectPreview'
            mix.blend_type=animation_mode; mix.location=(120,120)
            mix.label=f'Animated effect slot {animated_slot}'
            mix.inputs[0].default_value=min(1.0,animation_strength)
            lk.new(diffuse_output,mix.inputs[1]); lk.new(animated.outputs['Color'],mix.inputs[2])
            diffuse_output=mix.outputs['Color']
        elif animation_mode=='EMISSION':
            emission=bsdf.inputs.get('Emission Color') or bsdf.inputs.get('Emission')
            emission_strength=bsdf.inputs.get('Emission Strength')
            if emission is not None:
                try: lk.new(animated.outputs['Color'],emission)
                except Exception: pass
            if emission_strength is not None:
                try: emission_strength.default_value=animation_strength
                except Exception: pass
        elif diffuse_output is None and animation_mode!='REFLECTION':
            diffuse_output=animated.outputs['Color']

    use_reflection=bool(getattr(m,'ltimesh_use_reflection',False))
    if shader=='shrekskin' and use_reflection:
        # Each diffuse/recolour variant owns one corresponding reflection slot.
        # Do not silently fall back to another set's reflection texture.
        reflection_slot=active_reflection_slot
        reflection=(image_nodes.get(reflection_slot)
                    if reflection_slot is not None and
                    (animation_mode=='REFLECTION' or
                     not image_nodes.get(reflection_slot,{}).get('ltimesh_animation_manifest',''))
                    else None)
        if reflection is not None:
            m['ltimesh_reflection_slot']=int(reflection_slot)
            strength=max(0.0,min(1.0,float(getattr(m,'ltimesh_reflection_strength',0.18) or 0.0)))
            rgb=nd.new('ShaderNodeRGBToBW'); rgb.name='LTIM_ReflectionMask'; rgb.location=(110,-300)
            rgb.label=f'Reflection mask from slot {reflection_slot}'
            mul=nd.new('ShaderNodeMath'); mul.name='LTIM_ReflectionStrength'; mul.operation='MULTIPLY'
            mul.location=(260,-260); mul.inputs[1].default_value=strength
            lk.new(reflection.outputs['Color'],rgb.inputs['Color']); lk.new(rgb.outputs['Val'],mul.inputs[0])
            coat=bsdf.inputs.get('Coat Weight') or bsdf.inputs.get('Clearcoat')
            if coat is not None:
                try: lk.new(mul.outputs[0],coat)
                except Exception: coat.default_value=strength
                tint=bsdf.inputs.get('Coat Tint')
                if tint is not None:
                    try: lk.new(reflection.outputs['Color'],tint)
                    except Exception: pass
                rough=bsdf.inputs.get('Coat Roughness') or bsdf.inputs.get('Clearcoat Roughness')
                if rough is not None:
                    try: rough.default_value=0.2
                    except Exception: pass
            else:
                _set_principled_specular_link(lk,mul.outputs[0],bsdf)

    if diffuse_output is not None:
        lk.new(diffuse_output,bsdf.inputs['Base Color'])
    if diffuse and use_alpha:
        try: lk.new(diffuse.outputs['Alpha'],bsdf.inputs['Alpha'])
        except Exception: pass
    try:
        _refresh_animated_texture_nodes(getattr(bpy.context,'scene',None),True)
    except Exception:
        pass

    if shader=='shrek_specular' and image_nodes.get(1):
        spec=image_nodes[1]
        rgb=nd.new('ShaderNodeRGBToBW'); rgb.location=(120,-180); rgb.label='Specular intensity'
        lk.new(spec.outputs['Color'],rgb.inputs['Color'])
        _set_principled_specular_link(lk,rgb.outputs['Val'],bsdf)

    m['ltimesh_preview_shader']=shader
    return m


def _mat(mat_name,tex_names,tex_dir,shader_name='',texpack_path='',texpack_lookup=None):
    tex_names=(list(tex_names or [])+['']*_TEX_SLOT_COUNT)[:_TEX_SLOT_COUNT]
    shader=_normalized_material_function(shader_name)
    source=os.path.abspath(texpack_path) if texpack_path else ''
    signature_text='\x1f'.join([str(mat_name),str(shader_name or ''),source]+[str(x or '') for x in tex_names])
    signature=hashlib.sha1(signature_text.encode('utf-8','replace')).hexdigest()
    material_key=str(mat_name)
    if texpack_path:
        stem=os.path.splitext(os.path.basename(texpack_path))[0]
        material_key=f"{mat_name} [{stem}]"

    # Blender materials are shared datablocks.  Reusing one merely because the
    # game material name matches lets a later reflection/animation descriptor
    # overwrite every mesh already using it.  Reuse only an exact descriptor.
    m=bpy.data.materials.get(material_key)
    if m and str(m.get('ltimesh_material_signature','')) != signature:
        material_key=f"{material_key} {signature[:8]}"
        m=bpy.data.materials.get(material_key)
    if not m:
        m=bpy.data.materials.new(material_key)
    m['ltimesh_material_signature']=signature
    m['ltimesh_material_name']=mat_name
    m['ltimesh_import_material_datablock_name']=m.name
    m['ltimesh_shader']=shader_name or ''
    m['ltimesh_texpack_source']=source
    for k in range(_TEX_SLOT_COUNT):
        m[f'ltimesh_tex_{k}']=tex_names[k]
    try:
        m.ltimesh_material_function=shader if shader in _GAME_MATERIAL_FUNCTION_IDS else 'CUSTOM'
        m.ltimesh_use_reflection=bool(shader=='shrekskin' and any(tex_names[k] for k in range(4,8)))
    except Exception:
        pass
    _rebuild_material_nodes(m,tex_dir,texpack_path,texpack_lookup)
    return m



def _new_child_collection(parent,name):
    col=bpy.data.collections.new(name)
    parent.children.link(col)
    return col


def _move_to_collection(obj,target):
    if target not in obj.users_collection:
        target.objects.link(obj)
    for old in list(obj.users_collection):
        if old != target:
            try:
                old.objects.unlink(obj)
            except Exception:
                pass


def _clean_source_stem(src):
    stem=os.path.splitext(os.path.basename(str(src or '')))[0]
    return re.sub(r'\(\d+\)$','',stem).rstrip() or 'LTIM_Asset'


def _infer_asset_name(subs,src):
    """Infer the character/item name without trusting an unrelated upload sidecar."""
    mesh_keys={_level_name_key(getattr(sm,'mesh_name','')) for sm in subs}
    obj_path=_companion_object_bin_path(src,must_exist=True)
    if obj_path:
        try:
            info=_parse_level_bin(obj_path)
            record_keys={_level_name_key(r.get('name','')) for r in info.get('records',[])}
            if mesh_keys.intersection(record_keys):
                root=str(info.get('root_path','') or '').replace('\\','/').rstrip('/')
                parts=[x for x in root.split('/') if x]
                if parts and parts[-1].casefold()=='object': parts=parts[:-1]
                if parts: return parts[-1]
        except Exception:
            pass

    candidates=[]
    for sm in subs:
        name=str(getattr(sm,'mesh_name','') or '')
        m=re.match(r'(?i)^skin_([^_]+)',name)
        if m: candidates.append(m.group(1)); continue
        token=name.split('_',1)[0].strip()
        if token and token.casefold() not in {'skin','mesh','object','item','level'}:
            candidates.append(token)
    if candidates:
        counts=defaultdict(int)
        spellings={}
        for c in candidates:
            key=c.casefold(); counts[key]+=1; spellings.setdefault(key,c)
        return spellings[max(counts,key=lambda k:(counts[k],k))]
    stem=_clean_source_stem(src)
    return stem if stem.casefold() not in {'object','track'} else 'LTIM_Asset'


def _asset_import_collection(parent,subs,src):
    has_skin=any(bool(getattr(sm,'bone_indices',None)) for sm in subs)
    generic_object=_clean_source_stem(src).casefold()=='object'
    if not (has_skin or generic_object):
        return parent,None
    asset_name=_infer_asset_name(subs,src)
    col=_new_child_collection(parent,asset_name)
    col['ltimesh_asset_root']=True
    col['ltimesh_asset_name']=asset_name
    col['ltimesh_asset_kind']='CHARACTER' if has_skin else 'ITEM'
    col['ltimesh_source']=os.path.abspath(src)
    return col,asset_name


def _asset_collection_for_object(obj,context):
    for candidate in (obj,getattr(obj,'parent',None) if obj else None):
        if not candidate: continue
        for col in getattr(candidate,'users_collection',[]):
            if bool(col.get('ltimesh_asset_root',False)):
                return col
    return context.collection


def _reconstruct_level_scene(created,src,parent_collection,context):
    """Place imported LTIM mesh groups using the matching serialized BIN.

    Geometry remains in its original game-local coordinates.  One root empty
    performs the game's Y-up -> Blender Z-up conversion.  Every LevelMesh node
    then receives the exact local translation and x/y/z/w quaternion from the
    BIN, including the parent indices used by linked breakable assemblies.
    """
    bin_path=_companion_level_bin_path(src,must_exist=True)
    if not bin_path:
        return None
    info=_parse_level_bin(bin_path)
    records=info['records']
    by_index=info['records_by_index']
    havok_entries=info.get('havok_entries',[])

    stem=os.path.splitext(os.path.basename(src))[0]
    stem=re.sub(r'\(\d+\)$','',stem).rstrip() or 'level'
    scene_col=_new_child_collection(parent_collection,stem+'_LevelScene')
    geometry_col=_new_child_collection(scene_col,stem+'_Geometry')
    node_col=_new_child_collection(scene_col,stem+'_LevelMeshNodes')
    marker_col=_new_child_collection(scene_col,stem+'_Markers')
    unplaced_col=_new_child_collection(scene_col,stem+'_Unplaced')
    havok_col=_new_child_collection(scene_col,stem+'_HavokLinked_Unresolved')
    unplaced_col.hide_render=True
    havok_col.hide_render=True
    havok_col.hide_viewport=True

    root=bpy.data.objects.new(stem+'_LEVEL_ROOT',None)
    node_col.objects.link(root)
    root.rotation_euler[0]=_ROT
    root['ltimesh_source']=src
    root['ltimesh_level_bin']=bin_path
    root['ltimesh_level_record_count']=len(records)
    root['ltimesh_level_path']=info.get('root_path','')

    geometry_by_name=defaultdict(list)
    for obj in created:
        geometry_by_name[_level_name_key(obj.get('ltimesh_mesh',''))].append(obj)

    nodes={}
    matched_keys=set()
    unresolved_havok=0
    placed_groups=0
    placed_objects=0
    marker_count=0

    # Create all nodes before parenting because object descriptor order is
    # shuffled and child records may appear before their parents.
    for r in records:
        name=r['name']
        key=_level_name_key(name)
        has_geometry=bool(geometry_by_name.get(key))
        is_special=bool(r['flags'] & 0x40000000)
        collection=node_col if (has_geometry or r['parent'] >= 0) else marker_col
        node=bpy.data.objects.new(f"LM_{r['index']:03d}_{name}",None)
        collection.objects.link(node)
        node.empty_display_type=('SPHERE' if is_special else
                                 'CUBE' if (r['flags'] & 0x40) else
                                 'PLAIN_AXES')
        node.empty_display_size=0.12 if is_special else 0.08
        node['ltimesh_source']=src
        node['ltimesh_level_bin']=bin_path
        node['ltimesh_level_index']=r['index']
        node['ltimesh_level_name']=name
        node['ltimesh_level_export_name']=name
        node['ltimesh_level_flags']=int(r['flags'])
        node['ltimesh_level_parent']=r['parent']
        node['ltimesh_level_link']=r['link']
        node['ltimesh_level_instance']=r['instance']
        if 0 <= r['link'] < len(havok_entries):
            h=havok_entries[r['link']]
            node['ltimesh_havok_body']=h.get('body_name','')
            node['ltimesh_havok_mesh']=h.get('mesh_name','')
        nodes[r['index']]=node
        if not has_geometry:
            marker_count+=1

    # Apply the exact local hierarchy and transform.  Blender quaternions use
    # (w,x,y,z), while the file stores (x,y,z,w).
    for r in records:
        node=nodes[r['index']]
        node.parent=nodes.get(r['parent'],root)
        node.matrix_parent_inverse.identity()
        node.location=r['position']
        x,y,z,w=r['quaternion_xyzw']
        node.rotation_mode='QUATERNION'
        node.rotation_quaternion=(w,x,y,z)
        node.scale=(1.0,1.0,1.0)

        key=_level_name_key(r['name'])
        mesh_objects=geometry_by_name.get(key,())
        if not mesh_objects:
            continue

        # Flag 0x40 records are tied to the separate Havok table via +0x30.
        # Their near-zero transforms are local to a rigid body, not level
        # space.  Keeping them hidden is safer than piling bench/trash fragments
        # at the origin until the Havok transform records are decoded.
        if r['flags'] & 0x40:
            unresolved_havok+=1
            for obj in mesh_objects:
                _move_to_collection(obj,havok_col)
                obj['ltimesh_level_index']=r['index']
                obj['ltimesh_level_flags']=int(r['flags'])
                obj['ltimesh_havok_link']=r['link']
                if 0 <= r['link'] < len(havok_entries):
                    h=havok_entries[r['link']]
                    obj['ltimesh_havok_body']=h.get('body_name','')
                    obj['ltimesh_havok_mesh']=h.get('mesh_name','')
            matched_keys.add(key)
            continue

        placed_groups+=1
        matched_keys.add(key)
        for obj in mesh_objects:
            _move_to_collection(obj,geometry_col)
            obj.parent=node
            obj.matrix_parent_inverse.identity()
            obj.location=(0.0,0.0,0.0)
            obj.rotation_mode='QUATERNION'
            obj.rotation_quaternion=(1.0,0.0,0.0,0.0)
            obj.scale=(1.0,1.0,1.0)
            obj['ltimesh_level_index']=r['index']
            obj['ltimesh_level_flags']=int(r['flags'])
            obj['ltimesh_level_parent']=r['parent']
            placed_objects+=1

    unplaced_groups=0
    unplaced_objects=0
    for key,objects in geometry_by_name.items():
        if key in matched_keys:
            continue
        unplaced_groups+=1
        for obj in objects:
            _move_to_collection(obj,unplaced_col)
            unplaced_objects+=1
    if unplaced_objects:
        unplaced_col.hide_viewport=True

    root['ltimesh_level_placed_groups']=placed_groups
    root['ltimesh_level_placed_objects']=placed_objects
    root['ltimesh_level_marker_count']=marker_count
    root['ltimesh_level_unplaced_groups']=unplaced_groups
    root['ltimesh_level_havok_unresolved']=unresolved_havok
    print(f"[ltimesh] level BIN: {os.path.basename(bin_path)}; "
          f"{len(records)} LevelMesh records, {placed_groups} geometry groups "
          f"placed, {marker_count} marker/link nodes, "
          f"{unresolved_havok} Havok-linked group(s) isolated, "
          f"{unplaced_groups} LTIM-only group(s)")
    return {
        'root':root,
        'bin_path':bin_path,
        'records':len(records),
        'placed_groups':placed_groups,
        'placed_objects':placed_objects,
        'markers':marker_count,
        'unplaced_groups':unplaced_groups,
        'unplaced_objects':unplaced_objects,
        'havok_unresolved':unresolved_havok,
    }


def _import_character_object_bin_scene(created,arm_obj,src,parent_collection,context):
    """Import character object.bin as editable pivots/attachment records.

    LTIM character vertices are already in bind/model space (the basket/apple
    samples visibly contain the same pivot coordinates as object.bin).  Applying
    the LevelMesh transform again would double-translate them.  The importer
    therefore creates linked pivot nodes without reparenting or moving render
    geometry.  The nodes remain editable and export back to object.bin.
    """
    bin_path=_companion_object_bin_path(src,must_exist=True)
    if not bin_path:
        return None
    info=_parse_level_bin(bin_path)
    records=info['records']
    stem=re.sub(r'\(\d+\)$','',os.path.splitext(os.path.basename(src))[0]).rstrip() or 'object'
    geometry=defaultdict(list)
    for obj in created:
        geometry[_level_name_key(obj.get('ltimesh_mesh',''))].append(obj)
    record_keys={_level_name_key(r['name']) for r in records}
    overlap=record_keys.intersection(geometry)
    if geometry and not overlap:
        # Numeric upload suffixes are only a convenience.  Never attach an
        # unrelated object(2).bin merely because it is the only sibling file.
        print(f"[ltimesh] skipped mismatched {os.path.basename(bin_path)}: no LevelMesh names match the LTIM")
        return None

    col=_new_child_collection(parent_collection,stem+'_CharacterObjectBIN')
    col['ltimesh_character_kind']='OBJECT_BIN'
    col['ltimesh_object_bin']=bin_path
    root=bpy.data.objects.new(stem+'_OBJECT_BIN_ROOT',None)
    col.objects.link(root)
    if arm_obj:
        root.parent=arm_obj
        root.matrix_parent_inverse.identity()
        arm_obj['ltimesh_object_bin']=bin_path
        arm_obj['ltimesh_object_record_count']=len(records)
    else:
        root.rotation_euler[0]=_ROT
    root['ltimesh_source']=src
    root['ltimesh_object_bin']=bin_path
    root['ltimesh_object_root_name']=info.get('root_name','')
    root['ltimesh_object_root_path']=info.get('root_path','')
    root['ltimesh_object_record_count']=len(records)

    nodes={}
    for r in records:
        node=bpy.data.objects.new(f"OBJ_{r['index']:03d}_{r['name']}",None)
        col.objects.link(node)
        node.empty_display_type='SPHERE' if not geometry.get(_level_name_key(r['name'])) else 'PLAIN_AXES'
        node.empty_display_size=0.055
        node['ltimesh_source']=src
        node['ltimesh_object_bin']=bin_path
        node['ltimesh_object_index']=r['index']
        node['ltimesh_object_name']=r['name']
        node['ltimesh_object_export_name']=r['name']
        node['ltimesh_object_path']=r.get('path','')
        node['ltimesh_object_flags']=int(r['flags'])
        node['ltimesh_object_link']=int(r['link'])
        node['ltimesh_object_instance']=int(r['instance'])
        node['ltimesh_object_aux']=int(r['aux'])
        nodes[r['index']]=node

    matched=0; linked_objects=0
    for r in records:
        node=nodes[r['index']]
        node.parent=nodes.get(r['parent'],root)
        node.matrix_parent_inverse.identity()
        node.location=r['position']
        x,y,z,w=r['quaternion_xyzw']
        node.rotation_mode='QUATERNION'
        node.rotation_quaternion=(w,x,y,z)
        node.scale=(1.0,1.0,1.0)
        linked=geometry.get(_level_name_key(r['name']),())
        node['ltimesh_object_render_count']=len(linked)
        if linked:
            matched+=1
        for obj in linked:
            obj['ltimesh_object_bin']=bin_path
            obj['ltimesh_object_index']=r['index']
            obj['ltimesh_object_node']=node.name
            linked_objects+=1

    root['ltimesh_object_matched_groups']=matched
    root['ltimesh_object_linked_objects']=linked_objects
    print(f"[ltimesh] character object BIN: {os.path.basename(bin_path)}; "
          f"{len(records)} pivot/attachment records, {matched} render group(s) linked, "
          f"{len(records)-matched} placeholder/socket record(s)")
    return {'root':root,'bin_path':bin_path,'records':len(records),
            'matched_groups':matched,'linked_objects':linked_objects}


def _player_region_preview_transform(node,region):
    """Build a conservative reach/direction preview, not invented collision."""
    vec=Vector(region.get('vector_a',(0.0,0.0,1.0)))
    reach=abs(float(region.get('reach',0.0)))
    node.location=tuple(float(v) for v in region.get('vector_b',(0.0,0.0,0.0)))
    node.empty_display_size=max(0.08,min(2.0,reach*0.12 if math.isfinite(reach) else 0.12))
    if vec.length_squared>1.0e-8:
        try: node.rotation_mode='QUATERNION'; node.rotation_quaternion=vec.normalized().to_track_quat('Z','Y')
        except Exception: pass


def _import_player_db_scene(arm_obj,src,parent_collection,context,player_path=''):
    player_path=os.path.abspath(player_path) if player_path else _companion_player_db_path(src,must_exist=True)
    if not player_path:
        return None
    info=_parse_player_db(player_path)
    if not info['regions']:
        print(f"[ltimesh] {os.path.basename(player_path)} contains no recognized AttackMoveRegion records")
        return None
    base=str(arm_obj.get('ltimesh_asset_name','') or parent_collection.get('ltimesh_asset_name','') or _clean_source_stem(src))
    col=_new_child_collection(parent_collection,base+'_PlayerDB_AttackRegions')
    col['ltimesh_player_owner']=arm_obj.name
    col['ltimesh_player_db']=player_path; col['ltimesh_player_kind']='ATTACK_REGIONS'
    root=bpy.data.objects.new(base+'_player_db',None); col.objects.link(root)
    root.parent=arm_obj; root.matrix_parent_inverse.identity(); root.location=(0,0,0)
    root['ltimesh_player_db']=player_path
    root['ltimesh_player_region_count']=len(info['regions'])
    arm_obj['ltimesh_player_db']=player_path
    arm_obj['ltimesh_player_region_count']=len(info['regions'])
    for region in info['regions']:
        node=bpy.data.objects.new('REG_'+region['name'],None); col.objects.link(node)
        node.parent=root; node.matrix_parent_inverse.identity(); node.empty_display_type='ARROWS'
        node.show_in_front=True; node.show_name=True; node.hide_viewport=False
        node['ltimesh_player_db']=player_path
        node['ltimesh_player_region']=True
        node['ltimesh_player_region_index']=int(region['index'])
        node['ltimesh_player_region_name']=region['name']
        node['ltimesh_player_region_offset']=int(region['value_offset'])
        node['ltimesh_region_time']=float(region['time'])
        node['ltimesh_region_raw_08']=int(region['raw_08'])
        node['ltimesh_region_raw_0c']=int(region['raw_0c'])
        node['ltimesh_region_vector_a']=list(float(v) for v in region['vector_a'])
        node['ltimesh_region_raw_1c']=int(region['raw_1c'])
        node['ltimesh_region_vector_b']=list(float(v) for v in region['vector_b'])
        node['ltimesh_region_raw_2c']=int(region['raw_2c'])
        node['ltimesh_region_angle_cos']=float(region['angle_cos'])
        node['ltimesh_region_raw_34']=int(region['raw_34'])
        node['ltimesh_region_reach']=float(region['reach'])
        node['ltimesh_region_raw_3c']=int(region['raw_3c'])
        _player_region_preview_transform(node,region)
    # Keep attack previews visible on import.  Explicit Show/Hide controls
    # are less mysterious than creating useful objects and immediately burying them.
    col.hide_viewport=False
    try: col.hide_render=False
    except Exception: pass
    print(f"[ltimesh] player.db: {len(info['regions'])} editable AttackMoveRegion record(s)")
    return {'path':player_path,'regions':len(info['regions']),'root':root,'collection':col}


def _player_region_nodes(context,src=''):
    src=src or _source_from_context(context,'ltimesh_player_db')
    return sorted([o for o in context.scene.objects
                   if o.get('ltimesh_player_region',False)
                   and (not src or str(o.get('ltimesh_player_db',''))==str(src))],
                  key=lambda o:int(o.get('ltimesh_player_region_index',0)))


def _export_player_db(src,dst,context):
    info=_parse_player_db(src)
    raw=bytearray(info['raw']); original=bytes(raw)
    by_offset={int(r['value_offset']):r for r in info['regions']}
    nodes=_player_region_nodes(context,src)
    if not nodes:
        raise RuntimeError('No imported player.db AttackMoveRegion nodes exist in the scene')
    written=0
    for node in nodes:
        off=int(node.get('ltimesh_player_region_offset',-1))
        if off not in by_offset or off<0 or off+0x40>len(raw):
            raise RuntimeError(f'{node.name}: invalid player.db region offset 0x{off:X}')
        if struct.unpack_from('<I',raw,off)[0]!=0xF2CFE08D:
            raise RuntimeError(f'{node.name}: AttackMoveRegion signature changed')
        def gv(key,default):
            return node.get(key,default)
        va=list(gv('ltimesh_region_vector_a',by_offset[off]['vector_a']))
        vb=list(gv('ltimesh_region_vector_b',by_offset[off]['vector_b']))
        if len(va)!=3 or len(vb)!=3:
            raise RuntimeError(f'{node.name}: region vectors must contain three values')
        struct.pack_into('<f',raw,off+0x04,float(gv('ltimesh_region_time',by_offset[off]['time'])))
        struct.pack_into('<II',raw,off+0x08,int(gv('ltimesh_region_raw_08',by_offset[off]['raw_08']))&0xFFFFFFFF,
                         int(gv('ltimesh_region_raw_0c',by_offset[off]['raw_0c']))&0xFFFFFFFF)
        struct.pack_into('<3f',raw,off+0x10,*[float(v) for v in va])
        struct.pack_into('<I',raw,off+0x1C,int(gv('ltimesh_region_raw_1c',by_offset[off]['raw_1c']))&0xFFFFFFFF)
        struct.pack_into('<3f',raw,off+0x20,*[float(v) for v in vb])
        struct.pack_into('<I',raw,off+0x2C,int(gv('ltimesh_region_raw_2c',by_offset[off]['raw_2c']))&0xFFFFFFFF)
        struct.pack_into('<fIfI',raw,off+0x30,float(gv('ltimesh_region_angle_cos',by_offset[off]['angle_cos'])),
                         int(gv('ltimesh_region_raw_34',by_offset[off]['raw_34']))&0xFFFFFFFF,
                         float(gv('ltimesh_region_reach',by_offset[off]['reach'])),
                         int(gv('ltimesh_region_raw_3c',by_offset[off]['raw_3c']))&0xFFFFFFFF)
        written+=1
    with open(dst,'wb') as f: f.write(raw)
    print(f'[ltimesh] player.db: patched {written} AttackMoveRegion record(s) → {dst}')
    return written, bytes(raw)==original


# ════════════════════════════════════════════════════════════════════
#  SCENE BUILDER
# ════════════════════════════════════════════════════════════════════

def build_objects(subs, col, tex_dir, src, context, do_skel, global_bone_pos=None, global_bone_matrices=None, reconstruct_level=False):
    arm_obj=None; bone_names={}
    texpack_path=_companion_texpack_path(src,must_exist=True) if tex_dir else ''
    texpack_lookup={}
    if texpack_path:
        try:
            texpack_lookup=_prepare_texpack_texture_cache(texpack_path)
            print(f"[ltimesh] TexPack: {os.path.basename(texpack_path)}; "
                  f"{int(texpack_lookup.get('__texpack__',{}).get('count',0))} texture(s) cached")
        except Exception as exc:
            print(f"[ltimesh] matching TexPack was not loaded: {exc}")
            texpack_path=''
            texpack_lookup={}
    song_info=None
    if do_skel and any(s.bone_indices for s in subs):
        object_bin_path=_companion_object_bin_path(src,must_exist=True)
        bin_pos=_parse_bin(object_bin_path) if object_bin_path else {}
        mesh_keys={_level_name_key(sm.mesh_name) for sm in subs}
        if bin_pos and not mesh_keys.intersection(bin_pos):
            print(f"[ltimesh] ignored mismatched {os.path.basename(object_bin_path)} for this LTIM")
            bin_pos={}
        elif bin_pos:
            print(f"[ltimesh] object.bin loaded: {len(bin_pos)} pivot/attachment record(s)")

        skeleton_meta=None
        matrix_bone_count=len(global_bone_pos) if global_bone_pos else 0
        working_bone_pos=dict(global_bone_pos or {})
        render_key_to_ltim={int(i):int(i) for i in working_bone_pos}
        arm_key_to_song={}
        song_path=_companion_song_bin_path(src,must_exist=True)
        if song_path:
            try:
                song_info=_parse_song_bin(song_path,matrix_bone_count or None)
            except Exception as exc:
                song_info=None
                print(f"[ltimesh] song.bin read failed: {exc}")
        if song_info and song_info['skeleton']:
            (working_bone_pos,mapped_names,mapped_parents,
             render_key_to_ltim,arm_key_to_song)=_map_song_skeleton_to_ltim(song_info,working_bone_pos)
            skeleton_meta=(mapped_names,mapped_parents)
            print(f"[ltimesh] song.bin: {len(song_info['skeleton'])} skeleton record(s), "
                  f"render window {int(song_info['render_start'])}.."
                  f"{int(song_info['render_start'])+max(0,matrix_bone_count-1)}, "
                  f"{len(song_info['clips'])} clip(s), {len(song_info['machines'])} machine(s)")
        centroids,parents,bone_names=_bone_data(subs,bin_pos,working_bone_pos,
                                                skeleton_meta=skeleton_meta)
        bone_index_by_name={}
        for key,name in bone_names.items():
            if isinstance(key,tuple) and len(key)==2 and key[1] in render_key_to_ltim:
                bone_index_by_name[name]=render_key_to_ltim[key[1]]
        if centroids:
            base=os.path.splitext(os.path.basename(src))[0]
            arm_bind_matrices={}
            for key in centroids:
                if not (isinstance(key,tuple) and len(key)==2):
                    continue
                arm_key=int(key[1])
                ltim_index=render_key_to_ltim.get(arm_key)
                if ltim_index is None:
                    continue
                matrix=(global_bone_matrices or {}).get(int(ltim_index))
                if matrix is not None:
                    arm_bind_matrices[key]=matrix.copy()
            arm_obj=_make_armature(base+"_rig",col,context,
                                   centroids,parents,bone_names,
                                   bind_matrices=arm_bind_matrices)
            if arm_obj:
                arm_obj['ltimesh_bone_map']=json.dumps(bone_index_by_name)
                arm_obj['ltimesh_source']=src
                try:
                    arm_obj['ltimesh_asset_name']=str(col.get('ltimesh_asset_name','') or _clean_source_stem(src))
                except Exception:
                    arm_obj['ltimesh_asset_name']=_clean_source_stem(src)
                # Immutable render-index provenance.  Names, parents, tails and
                # roll are editable Blender data; LTIM palette addressing is not.
                for key,bone_name in bone_names.items():
                    if not (isinstance(key,tuple) and len(key)==2):
                        continue
                    arm_key=int(key[1])
                    bone=arm_obj.data.bones.get(bone_name)
                    if bone is None:
                        continue
                    if arm_key in render_key_to_ltim:
                        ltim_index=int(render_key_to_ltim[arm_key])
                        bone['ltimesh_global_index']=ltim_index
                        bind_head=(global_bone_pos or {}).get(ltim_index)
                        if bind_head is not None:
                            bone['ltimesh_bind_head']=[float(v) for v in bind_head]
                        bind_matrix=(global_bone_matrices or {}).get(ltim_index)
                        if bind_matrix is not None:
                            bone['ltimesh_bind_matrix']=[float(bind_matrix[r][c])
                                                         for r in range(4) for c in range(4)]
                        bone['ltimesh_song_only']=False
                    if arm_key in arm_key_to_song and song_info:
                        song_index=int(arm_key_to_song[arm_key])
                        rec=song_info['skeleton'][song_index]
                        bone['ltimesh_song_index']=song_index
                        bone['ltimesh_song_record_offset']=int(rec['record_offset'])
                        song_only=arm_key not in render_key_to_ltim
                        bone['ltimesh_song_only']=bool(song_only)
                        if song_only:
                            try: bone.use_deform=False
                            except Exception: pass
                if song_info:
                    arm_obj['ltimesh_song_bin']=song_info['path']
                    arm_obj['ltimesh_song_bone_count']=len(song_info['skeleton'])
                    arm_obj['ltimesh_song_render_bone_count']=matrix_bone_count
                    arm_obj['ltimesh_song_render_start']=int(song_info['render_start'])
                    arm_obj['ltimesh_song_clip_count']=len(song_info['clips'])
                    arm_obj['ltimesh_song_state_count']=len(song_info['states'])
                    arm_obj['ltimesh_song_param_count']=len(song_info['params'])
                    arm_obj['ltimesh_song_machine_count']=len(song_info['machines'])
                    arm_obj['ltimesh_song_clips']=json.dumps(song_info['clips'])
                    arm_obj['ltimesh_song_clip_edits']='{}'
                    arm_obj['ltimesh_song_states']=json.dumps(song_info['states'])
                    arm_obj['ltimesh_song_params']=json.dumps(song_info['params'])
                    arm_obj['ltimesh_song_machines']=json.dumps([x['name'] for x in song_info['machines']])
                print(f"[ltimesh] Armature '{arm_obj.name}' created "
                      f"({len(centroids)} bones)")
            else:
                print("[ltimesh] Armature creation failed; import without rig")

    created=[]
    for sub_index,sm in enumerate(subs):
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
        me.materials.append(_mat(sm.mat_name,sm.tex_names,tex_dir,sm.shader_name,texpack_path,texpack_lookup))
        uvl=me.uv_layers.new(name='UVMap')
        for poly in me.polygons:
            for li in poly.loop_indices:
                uvl.data[li].uv=sm.uvs[me.loops[li].vertex_index]

        # ── baked vertex colours (stage strides 24/36: D3DCOLOR ARGB) ──
        color_off={24:0,36:12}.get(int(getattr(sm,'stride',0) or 0))
        if color_off is not None and getattr(sm,'extra_bytes',None):
            try:
                attr=me.color_attributes.new(name='ltimesh_color',type='BYTE_COLOR',domain='POINT')
                for vi,ex in enumerate(sm.extra_bytes[:len(me.vertices)]):
                    if len(ex) >= color_off+4:
                        argb=struct.unpack_from('<I',ex,color_off)[0]
                        attr.data[vi].color_srgb=(((argb>>16)&255)/255.0,((argb>>8)&255)/255.0,
                                                  (argb&255)/255.0,((argb>>24)&255)/255.0)
                me.color_attributes.active_color=attr
            except Exception as exc:
                print(f"[ltimesh] vertex colours skipped for {oname}: {exc}")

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
        obj['ltimesh_source_header']=int(sm._header)
        obj['ltimesh_source_ordinal']=int(sub_index)
        obj['ltimesh_import_object_name']=obj.name
        obj['ltimesh_export_mesh']=sm.mesh_name
        obj['ltimesh_source']=src
        obj['ltimesh_shader']=sm.shader_name
        if bone_names:
            obj['ltimesh_bone_map']=json.dumps(bone_index_by_name)
        for k,tn in enumerate(sm.tex_names): obj[f'ltimesh_tex_{k}']=tn
        created.append(obj)

    character_info=None
    player_info=None
    if arm_obj:
        try:
            character_info=_import_character_object_bin_scene(created,arm_obj,src,col,context)
        except Exception as exc:
            print(f"[ltimesh] character object.bin was not imported: {exc}")
        try:
            player_info=_import_player_db_scene(arm_obj,src,col,context)
        except Exception as exc:
            print(f"[ltimesh] player.db was not imported: {exc}")

    level_info=None
    if reconstruct_level and not arm_obj:
        try:
            level_info=_reconstruct_level_scene(created,src,col,context)
        except Exception as exc:
            print(f"[ltimesh] matching level BIN was not reconstructed: {exc}")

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
    return created,arm_obj,level_info,character_info,player_info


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

def _compact_submesh_tables(data, present_keys):
    removed=0
    for _mname,do,entries in _submesh_entries(data):
        kept=[e for e in entries if (e[0],e[1]) in present_keys]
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


def _compact_submesh_tables_by_headers(data,present_headers):
    present_headers={int(h) for h in present_headers}
    removed=0
    for _mname,do,entries in _submesh_entries(data):
        kept=[e for e in entries if int(e[2]) in present_headers]
        if len(kept)==len(entries):
            continue
        struct.pack_into('<I',data,do+0x08,len(kept))
        table=do+0x44
        for j,(_mn,_mat,sh,unk) in enumerate(kept):
            struct.pack_into('<II',data,table+j*8,sh,unk)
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

def _append_name_record(data,name):
    name=str(name or '').strip()[:63] or 'material'
    while len(data)%4:
        data+=b'\x00'
    ptr=len(data)
    data+=struct.pack('<I',_engine_hash(name))+name.encode('ascii','replace')+b'\x00'
    while len(data)%4:
        data+=b'\x00'
    return ptr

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

def _strip_blender_suffix(name):
    return re.sub(r'\.\d{3}$','',str(name or '').strip())


def _material_requested_name(mat, fallback=''):
    """Return the material name the user actually asked to export.

    Imported materials carry the original serialized name in
    ``ltimesh_material_name`` while Blender displays a decorated datablock name
    such as ``head_mat [object]``.  A user rename like ``LILRed_MAT_001`` must
    win over that stale property, but the generated ``[texpack]`` decoration
    must not become a game material name.
    """
    if mat is None:
        return str(fallback or '').strip()[:63]
    explicit=str(mat.get('ltimesh_export_material','') or '').strip()
    if explicit:
        return explicit[:63]
    stored=str(mat.get('ltimesh_material_name','') or fallback or '').strip()
    actual=_strip_blender_suffix(getattr(mat,'name',''))
    imported_display=str(mat.get('ltimesh_import_material_datablock_name','') or '').strip()
    if actual:
        # Exact importer-created display names are not user renames.
        generated=False
        if imported_display and actual == _strip_blender_suffix(imported_display):
            generated=True
        elif stored:
            if actual == stored or actual.startswith(stored+' ['):
                generated=True
            else:
                # Descriptor-signature collisions are named
                # ``<stored> [pack] deadbeef``.
                prefix=stored+' ['
                if actual.startswith(prefix) and re.search(r' [0-9a-fA-F]{8}$',actual):
                    generated=True
        if not generated:
            return actual[:63]
    return (stored or actual or str(fallback or '').strip())[:63]


def _export_material_name(obj, fallback):
    mat=_export_material(obj)
    name=_material_requested_name(mat,fallback)
    if not name:
        name=str(obj.get('ltimesh_mat','') or fallback or '').strip()
    return name[:63] or fallback

def _export_mesh_name(obj, src_mesh, src_mat):
    """Resolve the exact game mesh-group name used on export.

    The source name remains immutable for locating the original submesh. A
    user can set an explicit custom name in Mesh Name Manager or rename the
    Blender object from ``mesh.material`` to ``custom.material``.
    """
    explicit=str(obj.get('ltimesh_export_mesh','') or '').strip()
    if explicit and explicit != src_mesh:
        return explicit[:63]
    on=_strip_blender_suffix(obj.name)
    imported=_strip_blender_suffix(str(obj.get('ltimesh_import_object_name','') or ''))
    default=f"{src_mesh}.{src_mat}"
    if on and on not in (default, imported):
        candidate=on.rsplit('.',1)[0] if '.' in on else on
        if candidate:
            return candidate[:63]
    return (explicit[:63] if explicit else src_mesh) or src_mesh


def _object_ltim_source(obj):
    """Find an LTIM source for imported *or* custom Blender objects.

    Imported meshes carry ``ltimesh_source`` themselves. Replacement meshes
    commonly do not: users parent them to the imported armature or place them
    in the named asset collection. The old exporter ignored those meshes and
    then exported the untouched original model, which is a particularly rude
    failure mode because the operator still appeared to succeed.
    """
    if obj is None:
        return ''
    value=_property_from_ancestors(obj,'ltimesh_source')
    if value:
        return str(value)
    try:
        for mod in getattr(obj,'modifiers',()):
            if getattr(mod,'type','')=='ARMATURE' and getattr(mod,'object',None):
                value=_property_from_ancestors(mod.object,'ltimesh_source')
                if value:
                    return str(value)
    except Exception:
        pass
    try:
        for col in getattr(obj,'users_collection',()):
            value=col.get('ltimesh_source','')
            if value:
                return str(value)
    except Exception:
        pass
    return ''


def _material_source_name(obj):
    """Return the exact serialized game material name, when available."""
    mat=_export_material(obj)
    if mat is not None:
        name=str(mat.get('ltimesh_material_name','') or '').strip()
        if name:
            return name
        name=_strip_blender_suffix(getattr(mat,'name',''))
        if name:
            return name
    return str(obj.get('ltimesh_source_mat','') or obj.get('ltimesh_mat','') or '').strip()

def _source_key_candidates(obj):
    out=[]
    def add(mn,mat):
        mn=str(mn or '').strip(); mat=str(mat or '').strip()
        if mn and mat and (mn,mat) not in out:
            out.append((mn,mat))
    key=obj.get('ltimesh_source_key','')
    if key and '\x1f' in key:
        add(*key.split('\x1f',1))
    key=obj.get('ltimesh_template_key','')
    if key and '\x1f' in key:
        add(*key.split('\x1f',1))
    add(obj.get('ltimesh_template_mesh',''),obj.get('ltimesh_template_mat',''))
    add(obj.get('ltimesh_source_mesh',''),obj.get('ltimesh_source_mat',''))
    key=obj.get('ltimesh_key','')
    if key and '\x1f' in key:
        add(*key.split('\x1f',1))
    add(obj.get('ltimesh_mesh',''),obj.get('ltimesh_mat',''))
    on=_strip_blender_suffix(obj.name)
    if '.' in on:
        add(*on.split('.',1))
    return out

def _resolve_source_submesh(obj, si):
    for key in _source_key_candidates(obj):
        sm=si.get(key)
        if sm is not None:
            return key[0],key[1],sm
    # Last resort for custom-named ports: if there is exactly one source
    # submesh with the stored source mesh name, use it as the template.
    mn=str(obj.get('ltimesh_source_mesh','') or obj.get('ltimesh_mesh','') or '').strip()
    if mn:
        matches=[(k,sm) for k,sm in si.items() if k[0] == mn]
        if len(matches) == 1:
            (src_mn,src_mat),sm=matches[0]
            return src_mn,src_mat,sm

    # Replacement meshes often have no LTIM object properties but keep or
    # copy the original game material. A unique exact material match is a
    # reliable template slot and makes one-object replacements work without a
    # ritual of manually recreating hidden custom properties.
    mat_name=_material_source_name(obj)
    if mat_name:
        exact=[(k,sm) for k,sm in si.items() if k[1] == mat_name]
        if len(exact) == 1:
            (src_mn,src_mat),sm=exact[0]
            return src_mn,src_mat,sm
        folded=[(k,sm) for k,sm in si.items() if k[1].casefold() == mat_name.casefold()]
        if len(folded) == 1:
            (src_mn,src_mat),sm=folded[0]
            return src_mn,src_mat,sm

    # A one-submesh item needs no explicit binding. This covers the common
    # workflow of deleting the imported geometry and parenting a new mesh to
    # the imported armature/asset collection.
    if len(si) == 1:
        (src_mn,src_mat),sm=next(iter(si.items()))
        return src_mn,src_mat,sm
    return None,None,None


def _same_source_path(a,b):
    if not a or not b:
        return False
    try:
        return os.path.normcase(os.path.abspath(str(a))) == os.path.normcase(os.path.abspath(str(b)))
    except Exception:
        return str(a) == str(b)


def _direct_ltim_source(obj):
    try:
        return str(obj.get('ltimesh_source','') or '')
    except Exception:
        return ''


def _custom_group_name(obj):
    """Exact output mesh-group name requested by a custom Blender mesh.

    Direct Blender renames must beat stale source metadata.  This is crucial
    when a mesh imported from another character is parented to the target
    skeleton and renamed in the Outliner.
    """
    stored=str(obj.get('ltimesh_source_mesh','') or obj.get('ltimesh_mesh','') or '').strip()
    explicit=str(obj.get('ltimesh_export_mesh','') or '').strip()
    imported=_strip_blender_suffix(str(obj.get('ltimesh_import_object_name','') or ''))
    current=_strip_blender_suffix(getattr(obj,'name',''))
    candidate=current.rsplit('.',1)[0] if '.' in current else current
    imported_group=imported.rsplit('.',1)[0] if '.' in imported else imported
    if candidate and candidate not in (stored,imported_group):
        return candidate[:63]
    if explicit and explicit != stored:
        return explicit[:63]
    if stored:
        return stored[:63]
    if explicit:
        return explicit[:63]
    return (candidate.strip() or 'custom_mesh')[:63]


def _custom_material_name(obj):
    mat=_export_material(obj)
    value=_material_requested_name(mat,'') if mat is not None else ''
    if value:
        return value[:63]
    value=str(obj.get('ltimesh_source_mat','') or obj.get('ltimesh_mat','') or '').strip()
    return value[:63]


def _mesh_vertex_count(obj):
    try:
        return len(obj.data.vertices)
    except Exception:
        return 0


def _name_tokens(text):
    text=str(text or '').casefold()
    aliases={
        'eye':('eye','eyel','eyer','iris'),
        'teeth':('teeth','tooth','mouth'),
        'hair':('hair','braid'),
        'skirt':('skirt','dress'),
        'body':('body','mesh','torso','skin'),
        'hammer':('hammer','mallet','weapon'),
        'basket':('basket',),
        'apple':('apple',),
        'cape':('cape','cloak'),
    }
    out=set()
    for token,words in aliases.items():
        if any(word in text for word in words):
            out.add(token)
    return out


def _source_group_table(subs):
    groups={}
    order=[]
    for sm in subs:
        if sm.mesh_name not in groups:
            groups[sm.mesh_name]=[]
            order.append(sm.mesh_name)
        groups[sm.mesh_name].append(sm)
    return groups,order


def _custom_group_parts(items):
    """Collapse separate Blender objects that are one LTIM material part.

    Left/right pieces are often kept as separate Blender objects even though
    the game stores them as one submesh.  Count unique output materials, not
    raw objects, when assigning template slots.  Objects with no material name
    remain separate so unrelated geometry is never merged accidentally.
    """
    buckets={}
    order=[]
    for obj in items:
        mat=_custom_material_name(obj).strip()
        key=('mat',mat.casefold()) if mat else ('obj',id(obj))
        if key not in buckets:
            buckets[key]=[]; order.append(key)
        buckets[key].append(obj)
    return [buckets[key] for key in order]


def _build_export_assignments(objs,subs,src):
    """Map the Blender scene to LTIM template slots without manual binding.

    The scene is the authority.  Original source objects that still exist must
    never be consumed as anonymous spare slots by unrelated custom geometry.
    Deleted source groups may be reused as structural templates for extra custom
    groups, while exact-name replacements may coexist with untouched original
    material parts from the same source group.
    """
    groups,group_order=_source_group_table(subs)
    group_index={name:i for i,name in enumerate(group_order)}
    source_by_fold={name.casefold():name for name in group_order}
    # Resolve surviving source objects by their immutable LTIM key, not only
    # by the stored absolute path.  Blender files are routinely moved, copied,
    # or imported from a differently named object.ltimesh; path-only matching
    # misclassified real basket/apple/hammer/cape objects as custom geometry and
    # allowed the eye mapper to steal their whole LTIM mesh descriptors.
    slots_by_header={int(sm._header):sm for sm in subs}
    slots_by_key={}
    for sm in subs:
        slots_by_key.setdefault((sm.mesh_name,sm.mat_name),[]).append(sm)

    template_match={}
    custom=[]; originals=[]
    claimed_headers=set()
    for obj in objs:
        matched=None
        direct=_direct_ltim_source(obj)
        same_path=_same_source_path(direct,src)
        keys=_source_key_candidates(obj)
        try:
            stored_header=int(obj.get('ltimesh_source_header',0) or 0)
        except Exception:
            stored_header=0
        candidate=slots_by_header.get(stored_header)
        if candidate is not None:
            key=(candidate.mesh_name,candidate.mat_name)
            if same_path or key in keys:
                matched=candidate
        if matched is None:
            for key in keys:
                choices=[sm for sm in slots_by_key.get(key,())
                         if int(sm._header) not in claimed_headers]
                if choices:
                    matched=choices[0]
                    break
        if matched is not None and not bool(obj.get('ltimesh_custom_export_binding',False)):
            originals.append(obj)
            template_match[id(obj)]=matched
            claimed_headers.add(int(matched._header))
        else:
            custom.append(obj)

    # Protect every source group represented by a surviving exact source
    # object.  Exact custom replacements may share their own group, but no
    # heuristic mapping may consume a live prop group.
    originals_by_group={}
    for obj in originals:
        sm=template_match.get(id(obj))
        if sm is not None:
            originals_by_group.setdefault(sm.mesh_name,[]).append(obj)
    live_original_groups=set(originals_by_group)

    custom_groups={}
    for obj in custom:
        custom_groups.setdefault(_custom_group_name(obj),[]).append(obj)

    specs=[]
    for desired,items in custom_groups.items():
        parts=_custom_group_parts(items)
        exact_name=source_by_fold.get(desired.casefold())
        total_vertices=sum(_mesh_vertex_count(o) for o in items)
        specs.append({
            'desired':desired,
            'items':items,
            'parts':parts,
            'exact':exact_name,
            'total_vertices':total_vertices,
        })

    # Exact target names always win.  The old size-first sort let two eye
    # objects reserve unrelated prop groups before the explicitly named body.
    specs.sort(key=lambda spec:(
        0 if spec['exact'] else 1,
        -len(spec['parts']),
        -spec['total_vertices'],
        spec['desired'].casefold(),
    ))

    reserved={}
    used_source_groups=set()
    for spec in specs:
        desired=spec['desired']; items=spec['items']; parts=spec['parts']
        count=len(parts)
        desired_tokens=_name_tokens(desired+' '+' '.join(_custom_material_name(o) for o in items))
        total_vertices=spec['total_vertices']
        candidates=[]

        candidate_order=[]
        if spec['exact'] and spec['exact'] not in used_source_groups:
            candidate_order.append(spec['exact'])
        # Unused/deleted groups are legitimate spare structural templates.
        candidate_order.extend(name for name in group_order
                               if name not in used_source_groups
                               and name not in candidate_order
                               and name not in live_original_groups)
        # Live original groups are never heuristic spare slots.  An exact-name
        # custom replacement is already handled above and may intentionally
        # share its group with surviving original material parts.

        for source_name in candidate_order:
            if source_name in used_source_groups:
                continue
            slots=groups[source_name]
            # An exact output group may use additional unused structural groups
            # below.  Older add-on versions could also hide most of this group's
            # table entries by shrinking its count, so do not reject it merely
            # because the currently visible capacity is smaller.
            if len(slots)<count and source_name.casefold()!=desired.casefold():
                continue
            source_text=source_name+' '+' '.join(sm.mat_name for sm in slots)
            token_hits=len(desired_tokens & _name_tokens(source_text))
            material_names={sm.mat_name.casefold() for sm in slots}
            material_hits=sum(1 for part in parts
                              if _custom_material_name(part[0]).casefold() in material_names)
            exact=int(source_name.casefold()==desired.casefold())
            source_vertices=sum(len(sm.verts) for sm in slots)
            large_joined=int(count==1 and total_vertices>=500)
            score=(exact,token_hits,material_hits,
                   source_vertices if large_joined else -abs(len(slots)-count),
                   -group_index[source_name])
            candidates.append((score,source_name))
            if exact:
                break

        if not candidates:
            free=[name for name in group_order
                  if name not in used_source_groups and name not in live_original_groups]
            exact_name=source_by_fold.get(desired.casefold())
            fallback=None
            if exact_name and exact_name not in used_source_groups:
                fallback=exact_name
            elif free:
                fallback=max(free,key=lambda name:(len(groups[name]),
                                                   sum(len(sm.verts) for sm in groups[name]),
                                                   -group_index[name]))
            if fallback is not None:
                candidates.append(((int(fallback.casefold()==desired.casefold()),0,0,
                                    len(groups[fallback]),-group_index[fallback]),fallback))
            else:
                detail=', '.join(f"{_custom_material_name(part[0]) or '<unnamed>'} ({len(part)} object(s))" for part in parts)
                raise RuntimeError(
                    f"No unused LTIM structural records remain for custom mesh group '{desired}' [{detail}]. "
                    "Restore the original object.ltimesh or its .bak copy; an older exporter has removed the template records."
                )
        candidates.sort(reverse=True)
        source_name=candidates[0][1]
        reserved[source_name]=(desired,parts)
        used_source_groups.add(source_name)

    # If an exact source group is partly replaced, keep all original material
    # parts that remain in the scene.  A custom part replaces only an original
    # part with the same output material; it does not erase the whole group.
    consumed_original_ids=set()
    for source_name,(desired,parts) in list(reserved.items()):
        custom_materials={_custom_material_name(part[0]).casefold()
                          for part in parts if _custom_material_name(part[0]).strip()}
        combined=list(parts)
        for obj in originals_by_group.get(source_name,()):
            mat_name=_custom_material_name(obj).strip()
            if mat_name and mat_name.casefold() in custom_materials:
                # The custom geometry owns this material slot.
                consumed_original_ids.add(id(obj))
                continue
            combined.append([obj])
            consumed_original_ids.add(id(obj))
        combined=_custom_group_parts([o for part in combined for o in part])
        capacity=len(groups[source_name])
        reserved[source_name]=(desired,combined[:capacity])
        overflow=list(combined[capacity:])
        # A visible game mesh name is allowed to span several LTIM object rows.
        # This is how we keep separate Blender material parts without demanding
        # destructive joins or sacrificing basket/apple/hammer records.
        while overflow:
            spare=next((name for name in group_order
                        if name not in used_source_groups
                        and name not in live_original_groups
                        and len(groups.get(name,()))>0),None)
            if spare is None:
                detail=', '.join(_custom_material_name(part[0]) or '<unnamed>' for part in overflow)
                raise RuntimeError(
                    f"Not enough recoverable LTIM records for mesh group '{desired}' [{detail}]. "
                    "The source object.ltimesh was already destructively reduced by an older exporter. "
                    "Restore its .bak/original once, then export again."
                )
            take=min(len(overflow),len(groups[spare]))
            reserved[spare]=(desired,overflow[:take])
            overflow=overflow[take:]
            used_source_groups.add(spare)
            print(f"  [A] '{desired}' uses recovered spare group '{spare}'")

    assignments={}; used_headers=set()
    merge_members={}; custom_output={}
    # Custom/replacement groups own only the source slots assigned below.
    # Exact material matches are used first; remaining parts use source order.
    for source_name in group_order:
        if source_name not in reserved:
            continue
        desired,parts=reserved[source_name]
        remaining=list(groups[source_name])
        ordered_parts=sorted(parts,key=lambda part:(
            min(int(o.get('ltimesh_source_ordinal',1<<30)) for o in part),
            getattr(part[0],'name','').casefold()))
        for part in ordered_parts:
            leader=part[0]
            wanted=_custom_material_name(leader).casefold()
            match=next((sm for sm in remaining if wanted and sm.mat_name.casefold()==wanted),None)
            if match is None:
                counts={sm.mat_name:sum(1 for x in remaining if x.mat_name==sm.mat_name) for sm in remaining}
                match=next((sm for sm in remaining if counts.get(sm.mat_name,0)==1),remaining[0])
            remaining.remove(match)
            assignments[id(leader)]=(match.mesh_name,match.mat_name,match)
            merge_members[id(leader)]=list(part)
            custom_output[id(leader)]=(desired,_custom_material_name(leader))
            used_headers.add(match._header)
            for member in part:
                if member in originals:
                    consumed_original_ids.add(id(member))

    # Preserve every untouched original scene object.  Do not skip an entire
    # source group merely because another material part in that group changed.
    originals.sort(key=lambda o:(int(o.get('ltimesh_source_ordinal',1<<30)),getattr(o,'name','').casefold()))
    for obj in originals:
        if id(obj) in consumed_original_ids:
            continue
        sm=template_match.get(id(obj))
        if sm is not None and sm._header in used_headers:
            sm=None
        if sm is None:
            # Conservative fallback for old .blend files lacking a stored
            # header: use the exact immutable source key, never a name token.
            for key in _source_key_candidates(obj):
                for candidate in slots_by_key.get(key,()):
                    if candidate._header not in used_headers:
                        sm=candidate; break
                if sm is not None:
                    break
        if sm is None:
            continue
        assignments[id(obj)]=(sm.mesh_name,sm.mat_name,sm)
        merge_members[id(obj)]=[obj]
        used_headers.add(sm._header)

    return assignments,reserved,merge_members,custom_output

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

def _export_tex_names(obj, sm):
    mat=_export_material(obj)
    image_sources=_material_image_sources(mat)
    names=[]
    for k in range(_TEX_SLOT_COUNT):
        val=None
        if mat:
            val=mat.get(f'ltimesh_tex_{k}')
            # A duplicated/custom Blender material commonly owns all LTIM
            # properties but stores empty strings in slots it never defined.
            # Empty must mean "inherit", not "erase the source texture".
            if val is not None and not str(val).strip():
                val=None
        if val is None:
            val=obj.get(f'ltimesh_tex_{k}')
            if val is not None and not str(val).strip():
                val=None
        if val is None and k < len(image_sources):
            val=image_sources[k][0]
        if val is None and k < len(sm.tex_names):
            val=sm.tex_names[k]
        names.append(str(val or '').strip())
    return names

def _export_tex_source_paths(obj, tex_names):
    mat=_export_material(obj)
    sources={name:path for name,path in _material_image_sources(mat) if name and path}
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
        print(f"  [WARN] {_texpack_label(texpack_path)} not updated: {exc}")
        return {}
    by_name={t['name']:t for t in entries}
    changed=False
    hashes={}
    for name,path in tex_sources.items():
        ext=os.path.splitext(path)[1].lower()
        if ext not in allowed:
            print(f"  [WARN] texture '{name}' uses {ext or 'unknown'}; add a DDS/TM2/GCT to {_texpack_label(texpack_path)}")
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
        print(f"  [T] {_texpack_label(texpack_path)} updated: {len(hashes)} texture(s)")
    return hashes

def _rename_material_slot(data, old_mat, new_mat, submesh_header):
    new_mat=str(new_mat or '').strip()[:63] or old_mat
    if not new_mat or new_mat == old_mat:
        return old_mat
    row,md,_old_mr=_mat_row_desc(data,old_mat)
    if row is None or md is None:
        # A repeated source material may already have been renamed by an
        # earlier submesh (Little Red's two sleeve headers share one material
        # row). Reuse the existing renamed row instead of silently reverting.
        _row2,_md2,mr2=_mat_row_desc(data,new_mat)
        if mr2 is not None:
            if submesh_header:
                struct.pack_into('<I',data,submesh_header+0x00,mr2)
            return new_mat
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
    song_path=_companion_song_bin_path(src,must_exist=True)
    if not song_path:
        return {}
    limit=len(global_bone_pos) if global_bone_pos else None
    try:
        names=_parse_song_bin(song_path,limit)['render_names']
    except Exception:
        return {}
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

def _object_has_weighted_groups(obj):
    """Return True when Blender contains real non-zero vertex weights."""
    try:
        for vert in obj.data.vertices:
            for elem in vert.groups:
                if float(elem.weight) > 1.0e-8:
                    return True
    except Exception:
        pass
    return False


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


def _pack_u8_weights(weights):
    """Pack four blend weights exactly as the game's +0x40 stream expects.

    Shrek.exe's LTIM loader copies the explicit render stream byte-for-byte
    into a D3D vertex buffer.  The dword at vertex +0x38 is four normalized
    UBYTE weights whose sum must be 255.  Earlier add-on builds wrote the
    constant ``0x000000FF`` here, making every vertex rigid to influence zero
    even though the float weights beside it were correct.
    """
    values=[max(0.0,float(w)) for w in list(weights[:4])]
    while len(values)<4:
        values.append(0.0)
    total=sum(values)
    if total <= 1.0e-12:
        quant=[255,0,0,0]
    else:
        scaled=[v*255.0/total for v in values]
        quant=[int(math.floor(v)) for v in scaled]
        remain=255-sum(quant)
        order=sorted(range(4),key=lambda i:(scaled[i]-quant[i],-i),reverse=True)
        for i in order[:max(0,remain)]:
            quant[i]+=1
        # Guard against pathological floating-point input while retaining the
        # exact 255 total required by D3D normalized UBYTE blend weights.
        if sum(quant)!=255:
            quant[0]+=255-sum(quant)
    quant=[max(0,min(255,int(v))) for v in quant]
    return quant[0] | (quant[1]<<8) | (quant[2]<<16) | (quant[3]<<24)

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

def _build_render_stream(P, N, local_skins, palette, batch_infos=None):
    """Build the explicit +0x40 render stream consumed by the game.

    ``+0x34`` stores float bone indices in *local palette* space.  For a
    single draw batch that palette is ``palette``.  For a multi-batch mesh the
    indices restart at zero for every draw record and must be resolved through
    that record's own palette.  v2.80 incorrectly resolved every vertex through
    the full mesh palette, which produced valid-looking files whose vertices
    jumped to unrelated bones as soon as the game animated them.

    The original files prove the +0x40 packed bone bytes are global skeleton
    indices: resolving +0x34 through the draw-batch remap matches them exactly.
    """
    out=bytearray()
    batch_index=0
    for vi,(x,y,z) in enumerate(P):
        nx,ny,nz=(N[vi] if vi < len(N) else (0.0,0.0,1.0))
        skin=local_skins[vi] if local_skins and vi < len(local_skins) else _safe_skin()
        inds,wts=skin

        active_palette=palette or []
        if batch_infos:
            while (batch_index+1 < len(batch_infos)
                   and vi >= int(batch_infos[batch_index].get('start_v',0))
                             + int(batch_infos[batch_index].get('count_v',0))):
                batch_index+=1
            info=batch_infos[min(batch_index,len(batch_infos)-1)]
            start=int(info.get('start_v',0)); count=int(info.get('count_v',0))
            if start <= vi < start+count:
                direct=info.get('global_palette')
                if direct is not None:
                    active_palette=list(direct)
                else:
                    # Older in-memory callers store batch palette entries as
                    # indices into the full mesh palette.
                    active_palette=[palette[i] for i in info.get('palette',())
                                    if palette and 0 <= i < len(palette)]

        globals_=[]
        for li in inds:
            if li == 255 or li < 0 or li >= len(active_palette):
                globals_.append(255)
            else:
                globals_.append(int(active_palette[li]))
        out+=struct.pack('<3fI3fI',x,y,z,0,nx,ny,nz,0)
        # Original single-batch streams keep local palette indices in the
        # secondary packed field.  Multi-batch streams use resolved global
        # skeleton ids there because each batch owns a different local palette.
        secondary=globals_ if batch_infos else inds
        out+=struct.pack('<I4fIII',_pack_u8_bones(globals_),
                         float(wts[0]),float(wts[1]),float(wts[2]),float(wts[3]),
                         _pack_u8_bones(secondary),_pack_u8_weights(wts),0xCDCDCDCD)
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
    """Return the game-space bind head, independent of Blender tail and roll."""
    try:
        p=bone.head_local.copy()
    except Exception:
        m=bone.matrix_local
        p=(float(m[0][3]),float(m[1][3]),float(m[2][3]))
    if arm_obj is not None and mesh_obj is not None:
        try:
            # Mesh vertices export through mesh.matrix_basis.  Transform the
            # armature-local game bind head into that same space.  Using the
            # full bone matrix here made display roll/tail edits leak into the
            # LTIM bind table even though the executable only needs the pivot.
            rel=mesh_obj.matrix_basis @ mesh_obj.matrix_world.inverted() @ arm_obj.matrix_world
            p=rel @ p
        except Exception:
            pass
    return float(p[0]),float(p[1]),float(p[2])


def _bone_original_bind_head(bone):
    try:
        value=bone.get('ltimesh_bind_head')
        if value is not None and len(value)>=3:
            out=tuple(float(value[k]) for k in range(3))
            if all(math.isfinite(v) for v in out):
                return out
    except Exception:
        pass
    return None


def _write_armature_positions(data, objs, fallback_names=None):
    arm=_armature_from_export(objs)
    if not arm:
        return
    mesh_obj=_mesh_for_armature(objs,arm)
    mats={}
    legacy_skipped=0
    for b in arm.data.bones:
        try:
            gi=int(b['ltimesh_global_index']) if 'ltimesh_global_index' in b else None
        except Exception:
            gi=None
        original=_bone_original_bind_head(b)
        if gi is None:
            # Old projects do not contain immutable LTIM index provenance.
            # Name-based guessing is safe for vertex groups, but not for writing
            # a runtime bind matrix.  Preserve the template and require a v2.88
            # re-import before intentional rest-pose editing.
            guessed=_bone_global_from_name(b.name,fallback_names)
            if guessed is not None:
                legacy_skipped+=1
            continue
        current=_ltim_matrix_translation_from_bone(b,arm,mesh_obj)
        if original is not None and math.dist(original,current)<=1e-5:
            continue
        mats[gi]=(current,original,b.name)
    if not mats:
        extra=f'; preserved {legacy_skipped} legacy name-only bone(s)' if legacy_skipped else ''
        print(f"  [B] LTIM bind matrices preserved byte-for-byte{extra}")
        return

    tc=_u32(data,0x08); to=_u32(data,0x0C)
    descriptors=[]
    for i in range(tc):
        base=to+i*12
        if data[base+3] != 0x02:
            continue
        do=_u32(data,base+4)
        n=_u32(data,do+0x10)
        ptr=_u32(data,do+0x14)
        if n and ptr and ptr+n*64<=len(data):
            descriptors.append((do,n,ptr))

    written=0; changed_bones=set(); max_delta=0.0
    for _do,n,ptr in descriptors:
        for gi,(current,original,bone_name) in mats.items():
            if not (0 <= gi < n):
                continue
            old=struct.unpack_from('<3f',data,ptr+gi*64+48)
            delta=math.dist(old,current)
            max_delta=max(max_delta,delta)
            if delta>1e-5:
                struct.pack_into('<3f',data,ptr+gi*64+48,*current)
                written+=1
                changed_bones.add((gi,bone_name))

    # Every mesh descriptor in one LTIM references the same character bind pose.
    # Verify edited matrix translations remain identical across duplicated tables.
    if len(descriptors)>1 and changed_bones:
        for gi,bone_name in changed_bones:
            seen=[]
            for _do,n,ptr in descriptors:
                if gi<n:
                    seen.append(struct.unpack_from('<3f',data,ptr+gi*64+48))
            if seen and any(math.dist(seen[0],v)>1e-5 for v in seen[1:]):
                raise RuntimeError(f"Bind matrix {gi} ({bone_name}) differs between LTIM mesh descriptors")

    if written:
        print(f"  [B] intentionally moved {len(changed_bones)} bind bone(s); "
              f"updated {written} matrix record(s), max_pos_delta={max_delta:.4f}; "
              f"orientation/tail/roll bytes preserved")
    else:
        print("  [B] LTIM bind matrices preserved byte-for-byte")

def _append_empty_stream_descriptor(data, magic=0x00080000):
    """Append a valid zero-byte LTIM stream descriptor.

    Shrek.exe relocates and creates buffers for every non-null descriptor at
    submesh +0x30..+0x40. A deleted submesh must therefore point at harmless
    zero-byte descriptors, not at its old vertex/index payload.
    """
    while len(data)%4:
        data+=b'\x00'
    ptr=len(data)
    data+=struct.pack('<4I',ptr+16,0,int(magic)&0xFFFFFFFF,0)
    return ptr

def _append_empty_vertex_descriptor(data):
    return _append_empty_stream_descriptor(data,0x00080000)

def _disable_submesh(data, sm, empty_vd, empty_render=None):
    """Fully detach a source submesh that is absent from Blender.

    Zeroing only the top-level face/vertex counts is insufficient. The game
    also follows the draw-batch table at +0x44/+0x48 and uploads all explicit
    streams at +0x30..+0x40. Leaving those pointers live is the stale geometry
    seen in game even though the objects no longer exist in Blender.
    """
    h=int(getattr(sm,'_header',0) or 0)
    if h<=0 or h+0x64>len(data):
        h=_hdr(data,sm.mesh_name,sm.mat_name)
    if not h:
        return False
    if empty_render is None:
        empty_render=empty_vd
    s=_sentinel(data,_u32(data,h+0x60))
    if s:
        struct.pack_into('<I',data,s-8,empty_vd)
        struct.pack_into('<I',data,s-4,0)
    # Skeleton/palette and topology.
    struct.pack_into('<I',data,h+0x08,0)
    struct.pack_into('<I',data,h+0x0C,0)
    struct.pack_into('<I',data,h+0x2C,0)
    # Explicit index, primary vertex, UV, auxiliary and runtime render streams.
    for off in (0x30,0x34,0x38,0x3C):
        struct.pack_into('<I',data,h+off,empty_vd)
    struct.pack_into('<I',data,h+0x40,empty_render)
    # The executable iterates these records independently of the top-level
    # counts, so the stale draw table must be detached as well.
    struct.pack_into('<I',data,h+0x44,0)
    struct.pack_into('<I',data,h+0x48,0)
    struct.pack_into('<I',data,h+0x4C,0)
    return True

def _finalize_scene_submesh_tables(data, present_headers):
    """Make each game-facing mesh table match the Blender scene exactly.

    The source backup retains the original structural capacity. The exported
    file must not retain deleted headers after the visible entries, because
    some engine paths still reach their draw records. Compact live pointers to
    the front, clear the rest, and publish the exact live count.
    """
    present={int(h) for h in present_headers}
    tc=_u32(data,0x08); to=_u32(data,0x0C)
    kept=0; removed=0
    for i in range(tc):
        base=to+i*12
        if base+12>len(data) or data[base+3]!=0x02:
            continue
        do=_u32(data,base+4)
        if not do or do+0x4C>len(data):
            continue
        old_count=_u32(data,do+0x08)
        table=do+0x44
        headers=[]
        for j in range(old_count):
            ent=table+j*8
            if ent+8>len(data):
                break
            h=_u32(data,ent)
            if h and h in present and h not in headers:
                headers.append(h)
        for j in range(old_count):
            ent=table+j*8
            if ent+8>len(data):
                break
            if j<len(headers):
                struct.pack_into('<II',data,ent,headers[j],0)
            else:
                struct.pack_into('<II',data,ent,0,0)
        struct.pack_into('<I',data,do+0x08,len(headers))
        kept+=len(headers)
        removed+=max(0,old_count-len(headers))
    print(f"  [SCENE] published {kept} live submesh table entry/entries; removed {removed} stale template entry/entries")
    return kept,removed

def _find_exact_ltim_name_record(data, text):
    """Find one existing hash+ASCII LTIM name record without appending data."""
    encoded=str(text).encode('latin-1')+b'\x00'
    needle=struct.pack('<I',_engine_hash(text))+encoded
    matches=[]
    pos=0
    while True:
        pos=data.find(needle,pos)
        if pos < 0:
            break
        matches.append(pos)
        pos+=1
    if len(matches)!=1:
        raise RuntimeError(f"Expected one LTIM name record {text!r}, found {len(matches)}")
    return matches[0]


def _find_mesh_descriptor_ci(data, mesh_name):
    """Return the unique mesh descriptor whose serialized name matches."""
    tc=_u32(data,0x08); to=_u32(data,0x0C)
    wanted=str(mesh_name).casefold()
    found=[]
    for i in range(tc):
        base=to+i*12
        if base+12>len(data) or data[base+3]!=0x02:
            continue
        if _name(data,_u32(data,base+8)).casefold()==wanted:
            found.append(_u32(data,base+4))
    if len(found)!=1:
        raise RuntimeError(f"Expected one LTIM mesh resource {mesh_name!r}, found {len(found)}")
    return found[0]


def _singleton_mesh_submesh(data, mesh_desc, label):
    count=_u32(data,mesh_desc+0x08)
    table=_u32(data,mesh_desc+0x0C)
    if count!=1 or not table or table+8>len(data):
        raise RuntimeError(f"{label}: expected one published submesh, got {count}")
    # The descriptor points at the flags word; the header pointer follows it.
    sub=_u32(data,table+4)
    if not sub or sub+0x64>len(data):
        raise RuntimeError(f"{label}: invalid submesh header pointer")
    return sub


def _repair_lilred_eye_runtime_export(data):
    """Apply the confirmed v2.86 Little Red eye runtime ownership repair.

    object.bin does not reliably instantiate the two independently-exported eye
    mesh resources.  The working game file publishes those existing headers
    through skin_lilred_mesh and restores the original eye material descriptor.
    This function changes no geometry or stream payloads.
    """
    mesh_names=[]
    tc=_u32(data,0x08); to=_u32(data,0x0C)
    for i in range(tc):
        base=to+i*12
        if base+12<=len(data) and data[base+3]==0x02:
            mesh_names.append(_name(data,_u32(data,base+8)).casefold())
    required={'skin_lilred_mesh','skin_lilred_2_eyer','skin_lilred_2_eyel'}
    if not required.issubset(set(mesh_names)):
        return False

    body=_find_mesh_descriptor_ci(data,'skin_lilred_mesh')
    right=_find_mesh_descriptor_ci(data,'skin_lilred_2_eyer')
    left=_find_mesh_descriptor_ci(data,'skin_lilred_2_eyel')

    # Already repaired output is valid and must not be patched twice.
    if _u32(data,right+0x08)==0 and _u32(data,left+0x08)==0:
        return False

    right_sub=_singleton_mesh_submesh(data,right,'Little Red right eye')
    left_sub=_singleton_mesh_submesh(data,left,'Little Red left eye')

    body_bones,body_mats=_u32(data,body+0x10),_u32(data,body+0x14)
    right_bones,right_mats=_u32(data,right+0x10),_u32(data,right+0x14)
    left_bones,left_mats=_u32(data,left+0x10),_u32(data,left+0x14)
    if not body_bones or not (body_bones==right_bones==left_bones):
        raise RuntimeError('Little Red body and eye resources do not share one skeleton')
    matrix_bytes=body_bones*64
    for ptr,label in ((body_mats,'body'),(right_mats,'right eye'),(left_mats,'left eye')):
        if not ptr or ptr+matrix_bytes>len(data):
            raise RuntimeError(f'Little Red {label} bind-matrix table is invalid')
    body_matrix_blob=bytes(data[body_mats:body_mats+matrix_bytes])
    if (body_matrix_blob!=bytes(data[right_mats:right_mats+matrix_bytes]) or
            body_matrix_blob!=bytes(data[left_mats:left_mats+matrix_bytes])):
        raise RuntimeError('Little Red body and eye bind-matrix tables differ')

    body_count=_u32(data,body+0x08)
    body_table=_u32(data,body+0x0C)
    if not body_table or body_table+body_count*8+16>len(data):
        raise RuntimeError('Little Red body submesh table has no room for both eyes')
    append0=body_table+body_count*8
    append1=append0+8
    if bytes(data[append0:append1+8])!=b'\x00'*16:
        raise RuntimeError('Little Red body table spare entries are not empty')

    # Publish each existing eye header through the body resource that the stock
    # object.bin already creates. Empty the old standalone resources to avoid
    # double relocation/drawing of the same stream headers.
    struct.pack_into('<II',data,append0,0,right_sub)
    struct.pack_into('<II',data,append1,0,left_sub)
    struct.pack_into('<I',data,body+0x08,body_count+2)
    for eye in (right,left):
        struct.pack_into('<I',data,eye+0x08,0)
        struct.pack_into('<I',data,eye+0x0C,0)

    eye_material_record=_find_exact_ltim_name_record(data,'lilred_eye')
    eye_texture_record=_find_exact_ltim_name_record(data,'lilred_2_eye')
    old_right_material=_u32(data,right_sub+0x00)
    material_rows=[]
    for i in range(tc):
        base=to+i*12
        if base+12<=len(data) and data[base+3]==0x01 and _u32(data,base+8)==old_right_material:
            material_rows.append((base,_u32(data,base+4)))
    if len(material_rows)!=1:
        raise RuntimeError(f'Expected one material row for Little Red right eye, found {len(material_rows)}')
    material_row,material_desc=material_rows[0]
    if not material_desc or material_desc+0x24>len(data):
        raise RuntimeError('Little Red eye material descriptor is invalid')
    struct.pack_into('<I',data,material_row+0x08,eye_material_record)
    struct.pack_into('<I',data,material_desc+0x00,eye_material_record)
    # ShrekSkin keeps the character texture-set record at +0x18 and the actual
    # eye diffuse texture in the following pointer at +0x20.
    struct.pack_into('<I',data,material_desc+0x20,eye_texture_record)
    struct.pack_into('<I',data,right_sub+0x00,eye_material_record)
    struct.pack_into('<I',data,left_sub+0x00,eye_material_record)

    published=[]
    for i in range(tc):
        base=to+i*12
        if base+12>len(data) or data[base+3]!=0x02:
            continue
        desc=_u32(data,base+4)
        if not desc or desc+0x10>len(data):
            continue
        count=_u32(data,desc+0x08)
        table=_u32(data,desc+0x0C)
        for j in range(count):
            ent=table+j*8
            if not table or ent+8>len(data):
                raise RuntimeError('Invalid published LTIM submesh table after eye repair')
            sub=_u32(data,ent+4)
            if not sub:
                raise RuntimeError('Null published LTIM submesh after eye repair')
            published.append(sub)
    if published.count(right_sub)!=1 or published.count(left_sub)!=1:
        raise RuntimeError('Little Red eye headers are not published exactly once')
    if _u32(data,right+0x08) or _u32(data,left+0x08):
        raise RuntimeError('Little Red standalone eye resources are still live')
    if _name(data,_u32(data,right_sub))!='lilred_eye' or _name(data,_u32(data,left_sub))!='lilred_eye':
        raise RuntimeError('Little Red eye submeshes do not use lilred_eye')
    if _name(data,_u32(data,material_desc+0x20))!='lilred_2_eye':
        raise RuntimeError('Little Red eye material does not use lilred_2_eye')

    print(f"  [EYES] embedded both Little Red eyes in skin_lilred_mesh "
          f"({body_count}->{body_count+2}); restored lilred_eye / lilred_2_eye")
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
            # The serialized remap stores indices into the full mesh palette,
            # while +0x40 needs the resolved global skeleton ids.
            'palette':[full_map[gb] for gb in bpalette],
            'global_palette':list(bpalette),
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

def _merge_export_members(members, fallback_bone_names):
    """Join several Blender objects into one exported LTIM submesh in memory."""
    P=[]; U=[]; N=[]; tris=[]
    global_skins=[]; global_bones=[]
    any_weight_data=False
    for obj in members:
        group_bones=_group_bone_map(obj,fallback_bone_names)
        _warn_unmapped_weight_groups(obj,group_bones)
        _print_weight_map_probe(obj,group_bones)
        _print_weight_extent_probe(obj)
        p,u,n,src_indices,t=_geo_triangulated(obj)
        offset=len(P)
        P.extend(p); U.extend(u); N.extend(n)
        tris.extend(tuple(v+offset for v in tri) for tri in t)
        if group_bones:
            skins=_object_global_skins(obj,src_indices,group_bones)
            bones=_object_global_bones(obj,src_indices,group_bones)
            if any(skin for skin in skins) or any(bone_set for bone_set in bones):
                any_weight_data=True
            elif _object_has_weighted_groups(obj):
                raise RuntimeError(
                    f"{obj.name}: Blender has vertex weights, but none map to the LTIM skeleton. "
                    "Export stopped instead of silently making the mesh rigid to bone 0.")
        else:
            if _object_has_weighted_groups(obj):
                raise RuntimeError(
                    f"{obj.name}: Blender has vertex weights, but no vertex-group names map to the LTIM skeleton. "
                    "Export stopped instead of silently making the mesh rigid to bone 0.")
            skins=[]; bones=[]
        if len(skins)<len(p):
            skins=list(skins)+[None]*(len(p)-len(skins))
        if len(bones)<len(p):
            bones=list(bones)+[set() for _i in range(len(p)-len(bones))]
        global_skins.extend(skins[:len(p)])
        global_bones.extend(bones[:len(p)])
    return P,U,N,tris,(global_skins if any_weight_data else None),(global_bones if any_weight_data else None)


def _write_rebuilt_chunk(data, sm, obj, P, U, N, tris, source_indices=None, group_bones=None,
                         global_skins_override=None, global_bones_override=None,
                         object_label=None):
    obj_name=object_label or obj.name
    _validate_rebuilt_geometry(obj_name,len(P),tris)
    st=sm.stride; uvo=_STRIDE[st][0]
    srcv=_nearest_original_indices(sm,P) if st in _SKIN_STRIDES else [0 for _p in P]
    local_skins=None
    palette=None
    prebuilt_strip=None
    batch_infos=None
    if st in _SKIN_STRIDES:
        global_skins=None; global_bones=None
        if global_skins_override is not None and global_bones_override is not None:
            global_skins=list(global_skins_override)
            global_bones=list(global_bones_override)
        elif source_indices is not None and group_bones:
            global_skins=_object_global_skins(obj,source_indices,group_bones)
            global_bones=_object_global_bones(obj,source_indices,group_bones)
        if global_skins is not None and global_bones is not None:
            _print_global_skin_probe(obj_name,P,global_skins)
            batched=_prepare_batched_skin(data,sm,P,U,N,global_skins,global_bones,tris)
            if batched:
                P,U,N,local_skins,prebuilt_strip,palette,batch_infos=batched
                srcv=[0 for _p in P]
                print(f"  [W] Blender armature weights for {sm.mesh_name}.{sm.mat_name}: {len(palette)} bone(s)")
        if local_skins is None:
            if _object_has_weighted_groups(obj):
                raise RuntimeError(
                    f"{obj_name}: Blender has non-zero vertex weights, but the exporter could not map them "
                    "to the LTIM skeleton. Export stopped instead of writing a bone-0 wreck.")
            reason="mesh has no mapped Blender vertex-group weights"
            if not group_bones:
                reason="mesh has no Blender vertex groups matched to LTIM bones"
            local_skins,palette=_rigid_root_skins(data,sm,len(P),obj_name,reason)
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
    if h<=0 or h+0x64>len(data):
        h=_hdr(data,sm.mesh_name,sm.mat_name)
    if not h:
        print(f"  [FAIL] {obj_name}: missing {sm.mesh_name}.{sm.mat_name}")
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
        render_payload=_build_render_stream(P,N,local_skins,palette,batch_infos)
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


def _valid_ltim_submesh_header(data,sh,material_records):
    """Conservative validation for an inline LTIM submesh header."""
    sh=int(sh or 0)
    if sh<=0 or sh+0x64>len(data):
        return False
    mr=_u32(data,sh)
    if mr not in material_records:
        return False
    fc=_u32(data,sh+0x2C)
    vc=_u32(data,sh+0x4C)
    st=_u32(data,sh+0x50)
    if st not in _STRIDE or not (0<fc<100000000) or not (0<vc<20000000):
        return False
    idesc=_u32(data,sh+0x30)
    vdesc=_u32(data,sh+0x34)
    if idesc<=0 or vdesc<=0 or idesc+16>len(data) or vdesc+16>len(data):
        return False
    try:
        io,isz,_imag=_read_stream_descriptor(data,idesc,'index')
        vo,vsz,_vmag=_read_stream_descriptor(data,vdesc,'vertex')
    except Exception:
        return False
    return (io>=0 and vo>=0 and isz>=fc*2 and vsz>=vc*st
            and io+fc*2<=len(data) and vo+vc*st<=len(data))


def _recover_compacted_submesh_tables(data):
    """Restore structural LTIM table entries hidden by older exporters.

    v2.77-v2.79 reduced each mesh descriptor's visible submesh count and copied
    surviving pointers to the front of the inline table.  The trailing pointers
    and original inline headers were deliberately not erased, so the original
    structural capacity can be recovered without guessing geometry.
    """
    tc=_u32(data,0x08)
    to=_u32(data,0x0C)
    material_records=set()
    mesh_rows=[]
    for i in range(tc):
        base=to+i*12
        if base+12>len(data):
            break
        typ=data[base+3]
        if typ==0x01:
            material_records.add(_u32(data,base+8))
        elif typ==0x02:
            mesh_rows.append((_name(data,_u32(data,base+8)),_u32(data,base+4)))
    recovered=0
    details=[]
    for mesh_name,do in mesh_rows:
        if do<=0 or do+0x4C>len(data):
            continue
        current=_u32(data,do+0x08)
        table=do+0x44
        start=max(table+8,table+current*8)
        start=(start+3)&~3
        first_header=None
        # Normal files find this after at most a few words.  Compacted files
        # scan through the preserved trailing pointer table.
        limit=min(len(data)-0x64,table+0x20000)
        for pos in range(start,limit+1,4):
            if _valid_ltim_submesh_header(data,pos,material_records):
                first_header=pos
                break
        if first_header is None:
            continue
        delta=first_header-table
        if delta%8==4:
            capacity=(delta-4)//8
        elif delta%8==0:
            capacity=delta//8
        else:
            continue
        if capacity<=0 or capacity>16384 or capacity<current:
            continue
        headers=[]
        seen=set()
        for j in range(capacity):
            ent=table+j*8
            if ent+8>len(data):
                break
            sh=_u32(data,ent)
            if sh not in seen and _valid_ltim_submesh_header(data,sh,material_records):
                seen.add(sh)
                headers.append(sh)
        # The first inline header is itself a valid structural slot.  It is
        # commonly the head/body slot overwritten by a previous compaction.
        if first_header not in seen:
            headers.insert(0,first_header)
            seen.add(first_header)
        if len(headers)>current:
            struct.pack_into('<I',data,do+0x08,len(headers))
            for j,sh in enumerate(headers):
                struct.pack_into('<II',data,table+j*8,sh,0)
            recovered+=len(headers)-current
            details.append((mesh_name,current,len(headers),capacity))
    if recovered:
        print(f"  [RECOVER] restored {recovered} hidden LTIM structural slot(s)")
        for mesh_name,old,new,capacity in details:
            print(f"    {mesh_name}: {old}->{new} visible slot(s), capacity {capacity}")
    return recovered,details


def _parse_export_template(data,src):
    """Parse the recovered in-memory template without touching the source."""
    fd,tmp=tempfile.mkstemp(prefix='ltim_export_template_',suffix='.ltimesh')
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(data)
        return parse_ltimesh(tmp,include_disabled=True)
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


def _ltim_visible_template_score(path):
    """Score how much live structural data an LTIM template still exposes."""
    try:
        data=open(path,'rb').read()
        if data[:4]!=b'LTIM':
            return (-1,-1,-1)
        tc=_u32(data,0x08); to=_u32(data,0x0C)
        live=0; total=0; weighted=0
        for i in range(tc):
            base=to+i*12
            if base+12>len(data) or data[base+3]!=0x02:
                continue
            do=_u32(data,base+4)
            if not do or do+0x4C>len(data):
                continue
            count=_u32(data,do+0x08)
            total+=count
            for j in range(count):
                ent=do+0x44+j*8
                if ent+4>len(data):
                    continue
                sh=_u32(data,ent)
                if not sh or sh+0x64>len(data):
                    continue
                if _u32(data,sh+0x2C)>0 and _u32(data,sh+0x4C)>0:
                    live+=1
                    weighted+=_u32(data,sh+0x08)
        return (live,total,weighted)
    except Exception:
        return (-1,-1,-1)


def _choose_ltim_export_template(src):
    """Prefer the untouched first backup when an older export hid slots."""
    backup=os.path.abspath(src)+'.bak'
    if not os.path.isfile(backup):
        return src
    current_score=_ltim_visible_template_score(src)
    backup_score=_ltim_visible_template_score(backup)
    if backup_score[0] > current_score[0]:
        print(f"  [TEMPLATE] using cleaner backup {backup} "
              f"({backup_score[0]} live submeshes versus {current_score[0]})")
        return backup
    return src


def _u8_tuple(word):
    return tuple((int(word)>>(8*i))&0xFF for i in range(4))


def _runtime_batch_palette(data,sh,vi,local_indices):
    """Resolve the palette used by one vertex exactly like the LTIM parser."""
    bc=_u32(data,sh+0x08)
    full=_read_bone_remap(data,_u32(data,sh+0x0C),bc) or []
    add_count=_u32(data,sh+0x44)
    add_ptr=_u32(data,sh+0x48)
    if add_count<=0 or not add_ptr:
        return full,False
    records=[]
    for i in range(add_count):
        off=add_ptr+i*28
        if off+28>len(data):
            break
        records.append(struct.unpack_from('<7I',data,off))
    if not records:
        return full,False
    chosen=None
    for rec in records:
        typ,rptr,sv,cv,_sf,_cf,_pc=rec
        if sv<=vi<sv+cv:
            chosen=rec
            break
    if chosen is None:
        chosen=records[-1]
    typ,rptr,sv,cv,_sf,_cf,_pc=chosen
    active=[li for li in local_indices if li!=255]
    needed=(max(active)+1) if active else 0
    local_count=max(int(typ or 0),needed)
    remap=_read_bone_remap(data,rptr,local_count) or []
    if add_count==1:
        # Existing game files with one auxiliary record store a direct global
        # remap here; do not reinterpret it through the full table.
        palette=remap or full
    elif full and remap and max(remap,default=-1)<len(full):
        palette=[full[x] for x in remap]
    else:
        palette=remap or full
    return palette,add_count>1


def _verify_shrek_runtime_streams(data):
    """Reject LTIM skin streams that Shrek.exe would upload incorrectly.

    Shrek.exe 0x005C8470 relocates each stream pointer and 0x005C9480 copies
    the +0x40 payload directly into a D3D vertex buffer.  There is no runtime
    repair step.  Validate the packed global ids, secondary ids and normalized
    UBYTE weights before an export is allowed to replace the user's file.
    """
    if data[:4]!=b'LTIM':
        raise RuntimeError('Runtime validation failed: output is not LTIM')
    tc=_u32(data,0x08); to=_u32(data,0x0C)
    checked=0
    problems=[]
    for i in range(tc):
        base=to+i*12
        if base+12>len(data) or data[base+3]!=0x02:
            continue
        do=_u32(data,base+4)
        if not do or do+0x4C>len(data):
            continue
        count=_u32(data,do+0x08)
        for j in range(count):
            ent=do+0x44+j*8
            if ent+4>len(data):
                continue
            sh=_u32(data,ent)
            if not sh or sh+0x64>len(data):
                continue
            vc=_u32(data,sh+0x4C); fc=_u32(data,sh+0x2C); st=_u32(data,sh+0x50)
            if vc<=0 or fc<=0 or st not in _SKIN_STRIDES:
                continue
            try:
                vo,vs,_=_read_stream_descriptor(data,_u32(data,sh+0x34),'runtime primary vertex')
                ro,rs,_=_read_stream_descriptor(data,_u32(data,sh+0x40),'runtime render vertex')
            except ValueError as exc:
                problems.append(f"header 0x{sh:X}: {exc}")
                continue
            if vs<vc*st or rs<vc*64:
                problems.append(f"header 0x{sh:X}: short primary/render stream")
                continue
            idx_offs=_bone_idx_offs_for_stride(st)
            wt_off=_bone_weight_off_for_stride(st)
            for vi in range(vc):
                pb=vo+vi*st; rb=ro+vi*64
                local=[]
                for off in idx_offs:
                    value=int(round(_f32(data,pb+off)))
                    local.append(255 if value<0 else value)
                primary_weights=struct.unpack_from('<4f',data,pb+wt_off)
                render_weights=struct.unpack_from('<4f',data,rb+36)
                if any(not math.isfinite(w) for w in render_weights):
                    problems.append(f"header 0x{sh:X} vertex {vi}: non-finite render weight")
                    break
                if max(abs(a-b) for a,b in zip(primary_weights,render_weights))>2.0e-5:
                    problems.append(f"header 0x{sh:X} vertex {vi}: float weights disagree")
                    break
                packed_weights=_u32(data,rb+56)
                expected_weights=_pack_u8_weights(render_weights)
                if packed_weights!=expected_weights:
                    problems.append(
                        f"header 0x{sh:X} vertex {vi}: packed weights "
                        f"0x{packed_weights:08X} != 0x{expected_weights:08X}")
                    break
                palette,multi=_runtime_batch_palette(data,sh,vi,local)
                expected_global=[]
                for li in local:
                    expected_global.append(
                        255 if li==255 or li<0 or li>=len(palette) else int(palette[li]))
                packed_global=_u8_tuple(_u32(data,rb+32))
                packed_secondary=_u8_tuple(_u32(data,rb+52))
                for slot,w in enumerate(render_weights):
                    if w<=1.0e-5:
                        continue
                    if packed_global[slot]!=expected_global[slot]:
                        problems.append(
                            f"header 0x{sh:X} vertex {vi} influence {slot}: global bone "
                            f"{packed_global[slot]} != {expected_global[slot]}")
                        break
                    expected_secondary=expected_global[slot] if multi else local[slot]
                    if packed_secondary[slot]!=expected_secondary:
                        problems.append(
                            f"header 0x{sh:X} vertex {vi} influence {slot}: secondary bone "
                            f"{packed_secondary[slot]} != {expected_secondary}")
                        break
                if problems and problems[-1].startswith(f"header 0x{sh:X} vertex {vi}"):
                    break
                checked+=1
            if len(problems)>=12:
                break
        if len(problems)>=12:
            break
    if problems:
        raise RuntimeError('Shrek.exe LTIM stream validation failed: '+ '; '.join(problems[:12]))
    print(f"  [VERIFY] Shrek.exe runtime skin streams: {checked} vertices passed")
    return checked


def _safe_write_export(dst,data,src):
    """Write atomically and retain the first pre-export source backup."""
    dst=os.path.abspath(dst)
    src=os.path.abspath(src)
    if os.path.normcase(dst)==os.path.normcase(src):
        backup=src+'.bak'
        if not os.path.exists(backup):
            try:
                shutil.copy2(src,backup)
                print(f"  [BACKUP] {backup}")
            except OSError as exc:
                print(f"  [WARN] could not create LTIM backup: {exc}")
    folder=os.path.dirname(dst) or '.'
    os.makedirs(folder,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=os.path.basename(dst)+'.',suffix='.tmp',dir=folder)
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(data)
        os.replace(tmp,dst)
    except Exception:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def export_ltimesh(src,dst,objs):
    template_src=_choose_ltim_export_template(src)
    with open(template_src,'rb') as f:
        data=bytearray(f.read())
    _recover_compacted_submesh_tables(data)
    subs,_gbp=_parse_export_template(data,template_src)
    assignments,custom_group_map,merge_members,custom_output=_build_export_assignments(objs,subs,src)
    fallback_bone_names=_song_bone_name_map(src,_gbp)
    texpack_path=_companion_texpack_path(src)
    tex_hashes=_texpack_hashes(texpack_path) if os.path.isfile(texpack_path) else {}
    tex_cache,blank_tex_ptr=_texture_record_cache(data)
    exported=0
    skipped=[]
    present_keys=set()
    present_headers=set()
    pending_mesh_renames={}

    leader_by_member={}
    for leader_id,members in merge_members.items():
        for member in members:
            leader_by_member[id(member)]=leader_id

    for obj in objs:
        if obj.type!='MESH':
            continue
        leader_id=leader_by_member.get(id(obj),id(obj))
        if leader_id != id(obj):
            # This object is merged into the leader's LTIM submesh.
            continue
        mapped=assignments.get(id(obj))
        if mapped is None:
            skipped.append(obj.name)
            print(f"  [SKIP] {obj.name}: not part of the automatic custom-model mapping")
            continue
        members=merge_members.get(id(obj),[obj])
        mn,mat,sm=mapped
        present_headers.add(sm._header)
        override=custom_output.get(id(obj))
        if override:
            out_mn=override[0] or _export_mesh_name(obj,mn,mat)
            out_mat=override[1] or _export_material_name(obj,mat)
        else:
            out_mn=_export_mesh_name(obj,mn,mat)
            out_mat=_export_material_name(obj,mat)

        tex_names=_export_tex_names(obj,sm)
        new_hashes=_sync_texpack_sources(texpack_path,_export_tex_source_paths(obj,tex_names))
        if new_hashes:
            tex_hashes.update(new_hashes)
        _write_material_textures(data,mat,tex_names,tex_hashes,tex_cache,blank_tex_ptr)

        merged_skins=None; merged_bones=None
        if len(members)>1:
            np,nu,nn,tris2,merged_skins,merged_bones=_merge_export_members(members,fallback_bone_names)
            vp=np; vu=nu; vn=nn; vs=[]
            group_bones={}
            same_stream=False
            print(f"  [J] merged {len(members)} Blender object(s) into {out_mn}.{out_mat}")
        else:
            group_bones=_group_bone_map(obj,fallback_bone_names)
            _warn_unmapped_weight_groups(obj,group_bones)
            _print_weight_map_probe(obj,group_bones)
            _print_weight_extent_probe(obj)
            vp,vu,vn,vs=_geo_vertices(obj)
            np,nu,nn,srcv,tris2=_geo_triangulated(obj)
            same_stream=(len(vp)==sm._vert_count and len(np)==len(vp) and len(tris2)==len(sm.tris))

        st=sm.stride; uvo=_STRIDE[st][0]
        if same_stream and sm._add_count > 0:
            # The source index buffer contains independent triangle strips.
            # Clearing/replacing its skin palette while leaving the old index
            # buffer in place removes the draw-boundary parity reset and creates
            # bridge triangles between batches. Rebuild the edited mesh and its
            # draw table together instead.
            same_stream=False
            print(f"  [U] rebuilt export for {obj.name}: preserve {sm._add_count} draw-batch boundary/boundaries")
        if len(members)==1 and len(vp)==sm._vert_count and not same_stream:
            why=[]
            if len(np)!=len(vp):
                why.append(f"UV seams {len(vp)}->{len(np)}v")
            if len(tris2)!=len(sm.tris):
                why.append(f"triangles {len(sm.tris)}->{len(tris2)}")
            print(f"  [U] rebuilt export for {obj.name}: {', '.join(why)}")

        if same_stream:
            local_skins=None
            palette=None
            if st in _SKIN_STRIDES:
                if group_bones:
                    global_skins=_object_global_skins(obj,vs,group_bones)
                    global_bones=_object_global_bones(obj,vs,group_bones)
                    packed=_rewrite_palette_for_skins(data,sm,global_skins,global_bones)
                    if packed:
                        local_skins,palette=packed
                        print(f"  [W] Blender armature weights for {sm.mesh_name}.{sm.mat_name}: {len(palette)} bone(s)")
                        _print_packed_skin_probe(obj.name,vp,local_skins,palette)
                if local_skins is None:
                    if _object_has_weighted_groups(obj):
                        raise RuntimeError(
                            f"{obj.name}: Blender has non-zero vertex weights, but the exporter could not map them "
                            "to the LTIM skeleton. Export stopped instead of writing a bone-0 wreck.")
                    reason="mesh has no mapped Blender vertex-group weights"
                    if not group_bones:
                        reason="mesh has no Blender vertex groups matched to LTIM bones"
                    local_skins,palette=_rigid_root_skins(data,sm,len(vp),obj.name,reason)
            vo=sm._vert_off
            h=sm._header
            if h:
                _write_submesh_bounds(data,h,vp)
            for vi in range(sm._vert_count):
                b=vo+vi*st; struct.pack_into('<3f',data,b,*vp[vi])
                if uvo:
                    u,v=vu[vi]; struct.pack_into('<2f',data,b+uvo,u,1-v)
                _pack_normal_into_vertex(data,b,st,vn[vi] if vi<len(vn) else None)
                if local_skins is not None and vi < len(local_skins):
                    _pack_skin_into_vertex(data,b,st,local_skins[vi] or _safe_skin())
            if not uvo and sm._uv_off:
                for vi in range(sm._vert_count):
                    u,v=vu[vi]; struct.pack_into('<2f',data,sm._uv_off+vi*8,u,1-v)
            if st in _SKIN_STRIDES and local_skins is not None:
                # Keep the executable's explicit render stream synchronized
                # even when topology did not change but weights did.
                render_payload=_build_render_stream(vp,vn,local_skins,palette)
                struct.pack_into('<I',data,h+0x40,
                                 _append_stream_descriptor(data,render_payload,0x00000002))
            final_mat=_rename_material_slot(data,mat,out_mat,h)
            previous=pending_mesh_renames.get(mn)
            if previous is not None and previous != out_mn:
                raise RuntimeError(f"Mesh group '{mn}' has conflicting custom names: '{previous}' and '{out_mn}'.")
            pending_mesh_renames[mn]=out_mn
            present_keys.add((out_mn,final_mat))
            print(f"  [P] {obj.name}")
            exported += 1
        else:
            source_indices=None if len(members)>1 else srcv
            if _write_rebuilt_chunk(
                    data,sm,obj,np,nu,nn,tris2,source_indices,group_bones,
                    global_skins_override=merged_skins,
                    global_bones_override=merged_bones,
                    object_label=' + '.join(member.name for member in members)):
                h=sm._header
                final_mat=_rename_material_slot(data,mat,out_mat,h)
                previous=pending_mesh_renames.get(mn)
                if previous is not None and previous != out_mn:
                    raise RuntimeError(f"Mesh group '{mn}' has conflicting custom names: '{previous}' and '{out_mn}'.")
                pending_mesh_renames[mn]=out_mn
                present_keys.add((out_mn,final_mat))
                exported += 1
            else:
                print(f"  [FAIL] {obj.name}: rebuilt export failed")

    # Keep every recovered structural table entry.  Missing scene parts are
    # disabled in place instead of shrinking the table and destroying future
    # custom-export capacity.
    empty_vd=_append_empty_vertex_descriptor(data)
    empty_render=_append_empty_stream_descriptor(data,0x00000002)
    disabled=0
    for sm in subs:
        if int(sm._header) not in present_headers:
            if _disable_submesh(data,sm,empty_vd,empty_render):
                disabled+=1
    removed=disabled
    for old_mn,new_mn in pending_mesh_renames.items():
        _rename_mesh_slot(data,old_mn,new_mn)
    _finalize_scene_submesh_tables(data,present_headers)
    live_materials={mat for _mn,mat in present_keys}
    removed_mats=_cleanup_unused_materials(data,live_materials,blank_tex_ptr)
    # v2.87: perform the confirmed runtime ownership/material repair on the
    # fully scene-authoritative output, before stream validation and writing.
    _repair_lilred_eye_runtime_export(data)
    if exported == 0:
        detail=f"; skipped: {', '.join(skipped[:5])}" if skipped else ""
        raise RuntimeError("No LTIM mesh objects matched the source file"+detail)
    _write_armature_positions(data,objs,fallback_bone_names)
    _verify_shrek_runtime_streams(data)
    _safe_write_export(dst,data,src)
    print(f"[ltimesh] exported {exported} LTIM submesh(es), disabled {removed} unused structural slot(s), pruned {removed_mats} unused material texture set(s) → {dst}")


# ════════════════════════════════════════════════════════════════════
#  HAVOK XML + LEVEL PLACEMENT SUPPORT (v2.62)
# ════════════════════════════════════════════════════════════════════

_HAVOK_FLOAT_RE=re.compile(r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?')


def _companion_havok_xml_path(source_path,must_exist=False):
    """Resolve a level LTIM to its sibling ``havok.xml``.

    Shrek.exe routine 0x0051B180 constructs this exact filename and passes it
    to the Havok serializer loader at 0x0051D560. It is not track.xml.
    """
    folder=os.path.dirname(os.path.abspath(source_path))
    try:
        siblings={name.casefold():name for name in os.listdir(folder)}
    except OSError:
        siblings={}
    candidate=os.path.join(folder,siblings.get('havok.xml','havok.xml'))
    if os.path.isfile(candidate):
        return candidate
    return '' if must_exist else candidate


def _hk_param(obj,name):
    return obj.find(f"./hkparam[@name='{name}']")


def _hk_text(obj,name,default=''):
    p=_hk_param(obj,name)
    return ((p.text or '').strip() if p is not None else default)


def _hk_numbers(text):
    return [float(x) for x in _HAVOK_FLOAT_RE.findall(text or '')]


def _hk_vectors(text,width=4):
    vals=_hk_numbers(text)
    return [tuple(vals[i:i+width]) for i in range(0,len(vals)-width+1,width)]


def _hk_ints(text):
    return [int(x) for x in re.findall(r'[-+]?\d+',text or '')]


def _normalise_quat_xyzw(q):
    if len(q)<4:
        return (0.0,0.0,0.0,1.0)
    q=tuple(float(v) for v in q[:4])
    length=math.sqrt(sum(v*v for v in q))
    if length<=1.0e-10:
        return (0.0,0.0,0.0,1.0)
    return tuple(v/length for v in q)


def _canonical_triangles(faces):
    return [tuple(int(v) for v in face[:3]) for face in faces if len(face)>=3]


def _havok_geometry_hash(vertices,faces=None):
    h=hashlib.sha256()
    h.update(struct.pack('<I',len(vertices)))
    for v in vertices:
        # Blender stores float32 while havok.xml is parsed as double: compare at float32
        h.update(struct.pack('<3d',*(round(struct.unpack('<f',struct.pack('<f',float(c)))[0],6) for c in v[:3])))
    faces=_canonical_triangles(faces or [])
    h.update(struct.pack('<I',len(faces)))
    for face in faces:
        h.update(struct.pack('<3I',*face))
    return h.hexdigest()


def _convex_planes_and_faces(vertices,eps=1.0e-5):
    """Build a deterministic hull for the small hkConvexVerticesShape sets."""
    verts=[tuple(float(c) for c in v[:3]) for v in vertices]
    n=len(verts)
    if n<4:
        return [],[]
    planes={}
    for ia in range(n-2):
        ax,ay,az=verts[ia]
        for ib in range(ia+1,n-1):
            bx,by,bz=verts[ib]
            ux,uy,uz=bx-ax,by-ay,bz-az
            for ic in range(ib+1,n):
                cx,cy,cz=verts[ic]
                vx,vy,vz=cx-ax,cy-ay,cz-az
                nx=uy*vz-uz*vy; ny=uz*vx-ux*vz; nz=ux*vy-uy*vx
                ln=math.sqrt(nx*nx+ny*ny+nz*nz)
                if ln<=eps:
                    continue
                nx/=ln; ny/=ln; nz/=ln
                d=-(nx*ax+ny*ay+nz*az)
                dist=[nx*x+ny*y+nz*z+d for x,y,z in verts]
                if max(dist)<=eps:
                    pass
                elif min(dist)>=-eps:
                    nx,ny,nz,d=-nx,-ny,-nz,-d
                else:
                    continue
                key=(round(nx,5),round(ny,5),round(nz,5),round(d,5))
                planes[key]=(nx,ny,nz,d)
    faces=[]
    for nx,ny,nz,d in planes.values():
        ids=[i for i,(x,y,z) in enumerate(verts) if abs(nx*x+ny*y+nz*z+d)<=eps*4.0]
        if len(ids)<3:
            continue
        cx=sum(verts[i][0] for i in ids)/len(ids)
        cy=sum(verts[i][1] for i in ids)/len(ids)
        cz=sum(verts[i][2] for i in ids)/len(ids)
        if abs(nx)<0.8:
            rx,ry,rz=1.0,0.0,0.0
        else:
            rx,ry,rz=0.0,1.0,0.0
        ux=ry*nz-rz*ny; uy=rz*nx-rx*nz; uz=rx*ny-ry*nx
        ul=math.sqrt(ux*ux+uy*uy+uz*uz)
        ux/=ul; uy/=ul; uz/=ul
        vx=ny*uz-nz*uy; vy=nz*ux-nx*uz; vz=nx*uy-ny*ux
        ids.sort(key=lambda i:math.atan2(
            (verts[i][0]-cx)*vx+(verts[i][1]-cy)*vy+(verts[i][2]-cz)*vz,
            (verts[i][0]-cx)*ux+(verts[i][1]-cy)*uy+(verts[i][2]-cz)*uz))
        for k in range(1,len(ids)-1):
            tri=(ids[0],ids[k],ids[k+1])
            if len(set(tri))==3:
                faces.append(tri)
    unique=[]; seen=set()
    for tri in faces:
        key=tuple(sorted(tri))
        if key not in seen:
            seen.add(key); unique.append(tri)
    return list(planes.values()),unique


def _parse_havok_xml(xml_path):
    tree=_ET.parse(xml_path)
    root=tree.getroot()
    objects={o.get('name',''):o for o in root.findall('hkobject') if o.get('name')}
    bodies=[]
    for obj in root.findall('hkobject'):
        if obj.get('class')!='hkRigidBody':
            continue
        body_name=obj.get('name','')
        shape_name=_hk_text(obj,'shape')
        wrapper=objects.get(shape_name)
        wrapper_class=wrapper.get('class','') if wrapper is not None else ''
        source_shape=wrapper; source_name=shape_name; mopp_code=''
        if wrapper_class=='hkMoppBvTreeShape':
            source_name=_hk_text(wrapper,'shapeCollection')
            mopp_code=_hk_text(wrapper,'code')
            source_shape=objects.get(source_name)
        shape_class=source_shape.get('class','') if source_shape is not None else ''
        vertices=[]; faces=[]; radius=0.0; planes=[]
        if source_shape is not None and shape_class=='hkStorageMeshShape':
            vertices=[v[:3] for v in _hk_vectors(_hk_text(source_shape,'trianglesVertices'))]
            raw_indices=_hk_ints(_hk_text(source_shape,'trianglesIndices'))
            faces=[tuple(raw_indices[i:i+3]) for i in range(0,len(raw_indices)-2,3)]
            radius=float(_hk_text(source_shape,'radius','0') or 0.0)
        elif source_shape is not None and shape_class=='hkConvexVerticesShape':
            vertices=[v[:3] for v in _hk_vectors(_hk_text(source_shape,'vertices'))]
            planes=[v for v in _hk_vectors(_hk_text(source_shape,'planeEquations'))]
            radius=float(_hk_text(source_shape,'radius','0') or 0.0)
            _planes,faces=_convex_planes_and_faces(vertices)
        elif source_shape is not None and shape_class=='hkSphereShape':
            radius=float(_hk_text(source_shape,'radius','0') or 0.0)
        pos=_hk_vectors(_hk_text(obj,'position'))
        rot=_hk_vectors(_hk_text(obj,'rotation'))
        props=[]
        pp=_hk_param(obj,'properties')
        if pp is not None:
            for st in pp.findall('struct'):
                key=_hk_text(st,'key'); value=_hk_text(st,'value')
                if key or value:
                    props.append((key,value))
        bodies.append({
            'name':body_name,'shape_name':shape_name,'wrapper_class':wrapper_class,
            'source_shape_name':source_name,'shape_class':shape_class,'mopp_code':mopp_code,
            'vertices':vertices,'faces':faces,'planes':planes,'radius':radius,
            'position':tuple(pos[0][:3]) if pos else (0.0,0.0,0.0),
            'rotation_xyzw':_normalise_quat_xyzw(rot[0] if rot else (0,0,0,1)),
            'collision_filter':int(float(_hk_text(obj,'collisionFilterInfo','0') or 0)),
            'motion_type':_hk_text(obj,'motionType','MOTION_FIXED'),
            'mass':float(_hk_text(obj,'mass','0') or 0.0),
            'friction':float(_hk_text(obj,'friction','0.3') or 0.3),
            'restitution':float(_hk_text(obj,'restitution','0.0') or 0.0),
            'linear_damping':float(_hk_text(obj,'linearDamping','0') or 0.0),
            'angular_damping':float(_hk_text(obj,'angularDamping','0') or 0.0),
            'deactivator_type':_hk_text(obj,'rigidBodyDeactivatorType','DEACTIVATOR_NEVER'),
            'center_of_mass':_hk_text(obj,'centerOfMass',''),
            'inertia_tensor':_hk_text(obj,'inertiaTensor',''),
            'properties':props,
        })
    return {'path':xml_path,'root':root,'objects':objects,'bodies':bodies}


def _sphere_preview(radius):
    r=float(radius)
    verts=[(r,0,0),(-r,0,0),(0,r,0),(0,-r,0),(0,0,r),(0,0,-r)]
    faces=[(0,2,4),(2,1,4),(1,3,4),(3,0,4),(2,0,5),(1,2,5),(3,1,5),(0,3,5)]
    return verts,faces


def _make_havok_shape_object(body,collection,xml_path):
    vertices=list(body['vertices']); faces=list(body['faces'])
    if body['shape_class']=='hkSphereShape':
        vertices,faces=_sphere_preview(body['radius'])
    if not vertices:
        return None
    valid_faces=[tuple(int(i) for i in face[:3]) for face in faces
                 if len(face)>=3 and all(0<=int(i)<len(vertices) for i in face[:3])]
    mesh=bpy.data.meshes.new('COL_'+body['name'])
    mesh.from_pydata(vertices,[],valid_faces); mesh.update()
    obj=bpy.data.objects.new('COL_'+body['name'],mesh)
    collection.objects.link(obj)
    obj.display_type='WIRE'; obj.hide_render=True
    try: obj.show_in_front=True
    except Exception: pass
    obj['havok_xml_source']=xml_path
    obj['havok_body_name']=body['name']
    obj['havok_shape_name']=body['source_shape_name']
    obj['havok_shape_reference']=body['shape_name']
    obj['havok_shape_class']=body['shape_class']
    obj['havok_wrapper_class']=body['wrapper_class']
    obj['havok_mopp_code']=body['mopp_code']
    obj['havok_radius']=float(body['radius'])
    # hash what Blender actually stores (float32, cleaned faces) so "unedited" is exact
    _raw=[tuple(float(c) for c in (obj.matrix_basis @ v.co)) for v in mesh.vertices]
    _tris=[]
    for poly in mesh.polygons:
        ids=list(poly.vertices)
        for k in range(1,len(ids)-1):
            t=(int(ids[0]),int(ids[k]),int(ids[k+1]))
            if len(set(t))==3: _tris.append(t)
    obj['havok_geometry_hash']=_havok_geometry_hash(_raw,_tris)   # COL child starts with an identity transform
    return obj


def _import_havok_xml_scene(src,level_info,context):
    xml_path=_companion_havok_xml_path(src,must_exist=True)
    if not xml_path or not level_info:
        return None
    parsed=_parse_havok_xml(xml_path)
    root=level_info['root']
    parent_col=root.users_collection[0] if root.users_collection else context.collection
    stem=re.sub(r'\(\d+\)$','',os.path.splitext(os.path.basename(src))[0]).rstrip() or 'level'
    body_col=_new_child_collection(parent_col,stem+'_HavokBodies')
    collision_col=_new_child_collection(parent_col,stem+'_HavokCollision')
    render_col=_new_child_collection(parent_col,stem+'_HavokRender')
    for col,kind in ((body_col,'BODIES'),(collision_col,'COLLISION'),(render_col,'RENDER')):
        col['ltimesh_havok_kind']=kind
        col['havok_xml_source']=xml_path
    collision_col.hide_render=True
    body_by_name={}; collision_count=0
    for body in parsed['bodies']:
        node=bpy.data.objects.new('HK_'+body['name'],None)
        body_col.objects.link(node)
        node.parent=root; node.matrix_parent_inverse.identity()
        node.location=body['position']
        x,y,z,w=body['rotation_xyzw']
        node.rotation_mode='QUATERNION'; node.rotation_quaternion=(w,x,y,z)
        node.scale=(1.0,1.0,1.0)
        node.empty_display_type='CUBE' if body['motion_type']=='MOTION_FIXED' else 'SPHERE'
        node.empty_display_size=0.12
        node['havok_xml_source']=xml_path; node['havok_body_name']=body['name']
        node['havok_shape_name']=body['source_shape_name']; node['havok_shape_reference']=body['shape_name']
        node['havok_shape_class']=body['shape_class']
        node['havok_collision_filter']=int(body['collision_filter'])
        node['havok_motion_type']=body['motion_type']; node['havok_mass']=float(body['mass'])
        node['havok_friction']=float(body['friction']); node['havok_restitution']=float(body['restitution'])
        node['havok_linear_damping']=float(body['linear_damping'])
        node['havok_angular_damping']=float(body['angular_damping'])
        node['havok_deactivator_type']=body.get('deactivator_type','DEACTIVATOR_NEVER')
        node['havok_center_of_mass']=body['center_of_mass']; node['havok_inertia_tensor']=body['inertia_tensor']
        node.ltimesh_havok_body_role=('STATIC_COLLISION' if body['motion_type']=='MOTION_FIXED' else 'DYNAMIC_PHYSICS')
        node['havok_properties']=json.dumps(body['properties'])
        shape_obj=_make_havok_shape_object(body,collision_col,xml_path)
        if shape_obj:
            if body['shape_class']=='hkStorageMeshShape':
                shape_obj.ltimesh_havok_storage_mode=('PRESERVE_MOPP' if body.get('wrapper_class')=='hkMoppBvTreeShape' else 'DIRECT_MESH')
            shape_obj.parent=node; shape_obj.matrix_parent_inverse.identity()
            shape_obj.location=(0.0,0.0,0.0); shape_obj.rotation_mode='QUATERNION'
            shape_obj.rotation_quaternion=(1.0,0.0,0.0,0.0); shape_obj.scale=(1.0,1.0,1.0)
            collision_count+=1
        body_by_name[body['name']]=node

    resolved=0
    for obj in list(context.scene.objects):
        if obj.get('ltimesh_source','')!=src:
            continue
        body_name=str(obj.get('ltimesh_havok_body','') or '')
        body_node=body_by_name.get(body_name)
        if not body_node:
            continue
        _move_to_collection(obj,render_col)
        obj.parent=body_node; obj.matrix_parent_inverse.identity()
        obj.location=(0.0,0.0,0.0); obj.rotation_mode='QUATERNION'
        obj.rotation_quaternion=(1.0,0.0,0.0,0.0); obj.scale=(1.0,1.0,1.0)
        resolved+=1
        body_node['havok_render_count']=int(body_node.get('havok_render_count',0))+1

    root['havok_xml_source']=xml_path; root['havok_body_count']=len(parsed['bodies'])
    root['havok_collision_object_count']=collision_count; root['havok_render_resolved']=resolved
    print(f"[ltimesh] Havok XML: {os.path.basename(xml_path)}; {len(parsed['bodies'])} rigid bodies, "
          f"{collision_count} collision shapes, {resolved} LTIM render object(s) placed")
    return {'xml_path':xml_path,'bodies':len(parsed['bodies']),
            'collision_shapes':collision_count,'render_resolved':resolved}


_reconstruct_level_scene_v261=_reconstruct_level_scene

def _reconstruct_level_scene(created,src,parent_collection,context):
    level_info=_reconstruct_level_scene_v261(created,src,parent_collection,context)
    if not level_info:
        return None
    try:
        havok_info=_import_havok_xml_scene(src,level_info,context)
    except Exception as exc:
        havok_info=None
        print(f"[ltimesh] sibling havok.xml was not imported: {exc}")
    if havok_info:
        level_info['havok']=havok_info
        level_info['havok_unresolved']=max(0,int(level_info.get('havok_unresolved',0))-
                                             int(havok_info.get('render_resolved',0)))
    return level_info


def _property_from_ancestors(obj,key):
    seen=set()
    while obj is not None and obj not in seen:
        seen.add(obj)
        value=obj.get(key,'')
        if value:
            return value
        obj=obj.parent
    return ''


def _source_from_context(context,key):
    objs=list(context.selected_objects)
    if context.object and context.object not in objs:
        objs.append(context.object)
    for obj in objs:
        value=_property_from_ancestors(obj,key)
        if value:
            return str(value)
    for obj in context.scene.objects:
        value=obj.get(key,'')
        if value:
            return str(value)
    return ''


def _valid_game_object_name(name, limit=59):
    name=str(name or '').strip()
    if not name:
        raise ValueError('Game mesh name cannot be empty')
    try:
        raw=name.encode('ascii')
    except UnicodeEncodeError:
        raise ValueError('Game mesh names must use ASCII characters')
    if any(b < 0x20 or b > 0x7E for b in raw):
        raise ValueError('Game mesh names must use printable ASCII characters')
    if len(raw) > limit:
        raise ValueError(f'Game mesh name is {len(raw)} bytes; maximum is {limit}')
    return name


def _patch_generic_bin_levelmesh_names(data, info, rename_by_index, update_havok=True):
    """Rename LevelMesh names without overwriting adjacent serialized data."""
    clean={}
    for index,name in rename_by_index.items():
        rec=info['records_by_index'].get(int(index))
        if rec is None:
            continue
        name=_valid_game_object_name(name,59)
        if name != rec['name']:
            clean[int(index)]=name
    if not clean:
        return bytearray(data),0
    data=bytearray(data)
    data_base=0x40
    old_size=_u32(data,0x10)
    old_end=data_base+old_size
    reloc_count=_u32(data,0x18)
    old_object_table=old_end+reloc_count*0x10
    appendix=bytearray(); ptrs={}
    for index,name in sorted(clean.items()):
        while (old_size+len(appendix)) & 3:
            appendix.append(0)
        ptrs[index]=old_size+len(appendix)
        appendix.extend(name.encode('ascii')+b'\x00')
    while (old_size+len(appendix)) & 3:
        appendix.append(0)
    delta=len(appendix)
    data[old_end:old_end]=appendix
    struct.pack_into('<I',data,0x10,old_size+delta)
    for index,name in clean.items():
        rec=info['records_by_index'][index]
        struct.pack_into('<I',data,rec['record_offset']+0x20,ptrs[index])
        desc=old_object_table+delta+rec['descriptor_index']*0x80
        raw=name.encode('ascii')
        data[desc+0x3C:desc+0x78]=raw+b'\x00'*(0x3C-len(raw))
    if update_havok:
        old_to_new={info['records_by_index'][i]['name']:n for i,n in clean.items()}
        ptr_by_name={n:ptrs[i] for i,n in clean.items()}
        for h in info.get('havok_entries',[]):
            new=old_to_new.get(h.get('mesh_name',''))
            if new and 'record_offset' in h:
                struct.pack_into('<I',data,int(h['record_offset'])+4,ptr_by_name[new])
    return data,len(clean)


def _export_level_bin(src,dst,context):
    info=_parse_level_bin(src)
    nodes={}
    for obj in context.scene.objects:
        if str(obj.get('ltimesh_level_bin',''))!=src or 'ltimesh_level_index' not in obj:
            continue
        nodes[int(obj['ltimesh_level_index'])]=obj
    if not nodes:
        raise RuntimeError('No imported LevelMesh nodes from this BIN exist in the scene')
    data=bytearray(open(src,'rb').read()); written=0; skipped_havok=0
    for rec in info['records']:
        node=nodes.get(rec['index'])
        if node is None:
            continue
        if int(rec['flags']) & 0x40:
            skipped_havok+=1; continue
        loc,rot,scale=node.matrix_basis.decompose()
        sc=(float(scale.x),float(scale.y),float(scale.z))
        if max(abs(v-1.0) for v in sc)>1.0e-4:
            raise RuntimeError(f"{node.name}: LevelMesh scale must remain 1; BIN has no scale field")
        q=_normalise_quat_xyzw((float(rot.x),float(rot.y),float(rot.z),float(rot.w)))
        off=rec['record_offset']; struct.pack_into('<3f',data,off,float(loc.x),float(loc.y),float(loc.z))
        struct.pack_into('<4f',data,off+0x10,*q)
        parent=-1
        if node.parent is not None and 'ltimesh_level_index' in node.parent:
            parent=int(node.parent['ltimesh_level_index'])
        struct.pack_into('<i',data,off+0x2C,parent)
        written+=1
    if not written:
        raise RuntimeError('No non-Havok LevelMesh transforms were available to export')
    rename_by_index={idx:str(node.get('ltimesh_level_export_name',node.get('ltimesh_level_name','')) or '')
                     for idx,node in nodes.items()}
    data,renamed=_patch_generic_bin_levelmesh_names(data,info,rename_by_index,update_havok=True)
    with open(dst,'wb') as f: f.write(data)
    print(f"[ltimesh] level BIN: patched {written} records, renamed {renamed}; preserved {skipped_havok} Havok links → {dst}")
    return written,skipped_havok



def _export_character_object_bin(src,dst,context):
    info=_parse_level_bin(src)
    nodes={}
    for obj in context.scene.objects:
        if str(obj.get('ltimesh_object_bin',''))!=src or 'ltimesh_object_index' not in obj:
            continue
        # Render meshes carry the same index; only the editable empty is a record node.
        if obj.type is not None and obj.type!='EMPTY':
            continue
        nodes[int(obj['ltimesh_object_index'])]=obj
    if not nodes:
        raise RuntimeError('No imported character object.bin pivot nodes exist in the scene')
    data=bytearray(open(src,'rb').read()); written=0
    for rec in info['records']:
        node=nodes.get(rec['index'])
        if node is None:
            continue
        loc,rot,scale=node.matrix_basis.decompose()
        if max(abs(float(v)-1.0) for v in scale)>1.0e-4:
            raise RuntimeError(f'{node.name}: object.bin LevelMesh scale must remain 1')
        q=_normalise_quat_xyzw((float(rot.x),float(rot.y),float(rot.z),float(rot.w)))
        off=rec['record_offset']
        cur_pos=(float(loc.x),float(loc.y),float(loc.z))
        old_pos=tuple(float(v) for v in rec['position'])
        old_q=tuple(float(v) for v in rec['quaternion_xyzw'])
        # Preserve original float bit patterns when the imported node was not
        # actually edited.  This keeps -0.0 and authoring-tool quaternion bits
        # byte-identical instead of gratuitously normalising every record.
        same_pos=max(abs(cur_pos[i]-old_pos[i]) for i in range(3)) <= 1.0e-6
        same_q=(max(abs(q[i]-old_q[i]) for i in range(4)) <= 1.0e-6 or
                max(abs(q[i]+old_q[i]) for i in range(4)) <= 1.0e-6)
        if not same_pos:
            struct.pack_into('<3f',data,off,*cur_pos)
        if not same_q:
            struct.pack_into('<4f',data,off+0x10,*q)
        flags=int(node.get('ltimesh_object_flags',rec['flags']))
        struct.pack_into('<I',data,off+0x28,flags & 0xFFFFFFFF)
        parent=-1
        if node.parent is not None and 'ltimesh_object_index' in node.parent:
            parent=int(node.parent['ltimesh_object_index'])
        struct.pack_into('<i',data,off+0x2C,parent)
        struct.pack_into('<i',data,off+0x30,int(node.get('ltimesh_object_link',rec['link'])))
        struct.pack_into('<i',data,off+0x34,int(node.get('ltimesh_object_instance',rec['instance'])))
        struct.pack_into('<i',data,off+0x38,int(node.get('ltimesh_object_aux',rec['aux'])))
        written+=1
    if not written:
        raise RuntimeError('No character object.bin records were available to export')
    rename_by_index={idx:str(node.get('ltimesh_object_export_name',node.get('ltimesh_object_name','')) or '')
                     for idx,node in nodes.items()}
    data,renamed=_patch_generic_bin_levelmesh_names(data,info,rename_by_index,update_havok=False)
    with open(dst,'wb') as f: f.write(data)
    print(f'[ltimesh] character object.bin: patched {written} records, renamed {renamed} → {dst}')
    return written


def _song_armature_for_source(context,src):
    candidates=[]
    for obj in list(context.selected_objects)+([context.object] if context.object else []):
        if obj and obj not in candidates:
            candidates.append(obj)
        if obj and obj.parent and obj.parent not in candidates:
            candidates.append(obj.parent)
    candidates.extend(o for o in context.scene.objects if o not in candidates)
    for obj in candidates:
        if getattr(obj,'type','')=='ARMATURE' and str(obj.get('ltimesh_song_bin',''))==src:
            return obj
    return None


def _song_clip_edits(arm):
    try:
        value=json.loads(str(arm.get('ltimesh_song_clip_edits','{}') or '{}'))
        return value if isinstance(value,dict) else {}
    except Exception:
        return {}


def _export_song_bin(src,dst,context):
    """Patch fixed-size skeleton records and safe clip header/remap settings.

    Compressed NAL keyframe payloads are never rewritten.  Clip editing changes
    only speed, flags, slot and which existing compiled clip a root entry points
    to, all fields used directly by the executable's song root/clip records.
    """
    info=_parse_song_bin(src,None)
    skeleton=info['skeleton']
    if not skeleton:
        raise RuntimeError('song.bin contains no validated skeleton table')
    arm=_song_armature_for_source(context,src)
    if arm is None:
        raise RuntimeError('Select the armature imported from this song.bin')

    indexed={}; unindexed=[]
    for bone in arm.data.bones:
        if 'ltimesh_song_index' in bone:
            idx=int(bone['ltimesh_song_index'])
            if idx in indexed:
                raise RuntimeError(f'Duplicate song bone index {idx}: {indexed[idx].name}, {bone.name}')
            indexed[idx]=bone
        else:
            unindexed.append(bone.name)
    render_count=int(arm.get('ltimesh_song_render_bone_count',0) or 0)
    missing=[i for i in range(min(render_count,len(skeleton))) if i not in indexed]
    if missing:
        raise RuntimeError('Cannot export song.bin after deleting indexed render bones: '+
                           ', '.join(str(i) for i in missing[:16]))

    names=[]
    for i,rec in enumerate(skeleton):
        bone=indexed.get(i)
        names.append(bone.name if bone else rec['name'])
    folded=[n.casefold() for n in names]
    dup=next((n for n in folded if folded.count(n)>1),None)
    if dup:
        raise RuntimeError(f'song.bin bone names must remain unique: {dup}')

    data=bytearray(open(src,'rb').read()); written=0
    for i,rec in enumerate(skeleton):
        bone=indexed.get(i)
        if bone is None:
            continue
        try:
            encoded=bone.name.encode('ascii')
        except UnicodeEncodeError:
            raise RuntimeError(f'{bone.name}: song bone names must be ASCII')
        if not encoded or len(encoded)>27:
            raise RuntimeError(f'{bone.name}: song bone names are limited to 27 ASCII characters')
        parent=-1
        if bone.parent is not None:
            if 'ltimesh_song_index' not in bone.parent:
                raise RuntimeError(f'{bone.name}: parent {bone.parent.name} has no original song index')
            parent=int(bone.parent['ltimesh_song_index'])
            if not (0 <= parent < len(skeleton)):
                raise RuntimeError(f'{bone.name}: invalid song parent index {parent}')
        off=rec['record_offset']
        struct.pack_into('<I',data,off,_engine_hash(bone.name))
        data[off+4:off+0x20]=encoded+b'\x00'*(28-len(encoded))
        struct.pack_into('<i',data,off+0x2C,parent)
        written+=1

    clip_edits=_song_clip_edits(arm); clip_written=0
    clips=info['clips']; by_index={int(c['index']):c for c in clips}
    root=info['root']; data_base=0x40; target_settings={}
    for raw_index,edit in clip_edits.items():
        try: index=int(raw_index)
        except Exception: continue
        clip=by_index.get(index)
        if clip is None or not isinstance(edit,dict):
            continue
        source=int(edit.get('source_clip',index))
        source_rec=by_index.get(source)
        if source_rec is None:
            raise RuntimeError(f"Clip {index} {clip['name']}: source clip index {source} does not exist")
        speed=float(edit.get('speed',source_rec['speed']))
        if not math.isfinite(speed) or speed <= 0.0 or speed > 100.0:
            raise RuntimeError(f"Clip {index} {clip['name']}: speed must be > 0 and <= 100")
        flags=int(edit.get('flags',source_rec['flags'])) & 0xFFFFFFFF
        slot=int(edit.get('slot',source_rec['slot']))
        settings=(speed,flags,slot)
        if source in target_settings and target_settings[source]!=settings:
            raise RuntimeError(f'Conflicting header settings for shared compiled source clip {source}')
        target_settings[source]=settings
        ptr_off=data_base+int(root['clip_ptr'])+index*4
        struct.pack_into('<I',data,ptr_off,int(source_rec['data_offset']))
        clip_written+=1
    for source,(speed,flags,slot) in target_settings.items():
        source_rec=by_index[source]
        off=data_base+int(source_rec['data_offset'])
        struct.pack_into('<fIi',data,off+0x24,speed,flags,slot)

    with open(dst,'wb') as f: f.write(data)
    print(f'[ltimesh] song.bin: patched {written} skeleton record(s), '
          f'{clip_written} clip setting/remap record(s); preserved compressed NAL payloads → {dst}')
    return written,len(unindexed),len(info['clips']),clip_written


def _havok_node_local(node):
    """Body transform in stage (game) space: relative to the level root, whatever
    the parenting (a 'keep transform' parent adds a hidden parent-inverse matrix)."""
    root=node.parent
    while root is not None and root.get('ltimesh_level_record_count') is None:
        root=root.parent
    if root is None:
        return node.matrix_parent_inverse @ node.matrix_basis
    return root.matrix_world.inverted() @ node.matrix_world


def _object_mesh_geometry(obj):
    """Collision vertices in the space of their body node (parent), including the
    hidden parent-inverse matrix that 'keep transform' parenting creates."""
    try: obj.update_from_editmode()
    except Exception: pass
    verts=[]
    m=obj.matrix_parent_inverse @ obj.matrix_basis     # == parent.world^-1 @ world, without float noise
    ident=all(abs(m[r][c]-(1.0 if r==c else 0.0))<1e-6 for r in range(4) for c in range(4))
    for v in obj.data.vertices:
        co=v.co if ident else m @ v.co           # untouched collision keeps exact values
        verts.append((float(co.x),float(co.y),float(co.z)))
    faces=[]
    for poly in obj.data.polygons:
        ids=list(poly.vertices)
        for k in range(1,len(ids)-1):
            tri=(int(ids[0]),int(ids[k]),int(ids[k+1]))
            if len(set(tri))==3: faces.append(tri)
    return verts,faces


def _xml_object_span(text,obj_name):
    pat=re.compile(r'<hkobject\b[^>]*\bname="'+re.escape(obj_name)+r'"[^>]*>.*?</hkobject>',re.S)
    m=pat.search(text)
    if not m: raise RuntimeError(f"Havok XML object {obj_name!r} was not found")
    return m.start(),m.end(),m.group(0)


_XML_NUM=re.compile(r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?')


def _same_xml_numbers(old,new):
    if old.strip()==new.strip(): return True
    a=_XML_NUM.findall(old); b=_XML_NUM.findall(new)
    if not a or len(a)!=len(b): return False
    if _XML_NUM.sub('',old).split()!=_XML_NUM.sub('',new).split(): return False
    try: return all(abs(float(x)-float(y))<=1.5e-6 for x,y in zip(a,b))
    except ValueError: return False


def _replace_xml_param(text,obj_name,param_name,inner):
    start,end,block=_xml_object_span(text,obj_name)
    pat=re.compile(r'(<hkparam\s+name="'+re.escape(param_name)+r'"\s*>)(.*?)(</hkparam>)',re.S)
    m=pat.search(block)
    if not m: raise RuntimeError(f"{obj_name}: hkparam {param_name!r} was not found")
    if _same_xml_numbers(m.group(2),inner):
        return text          # value unchanged (within print precision): keep the original bytes
    new_block=block[:m.start(2)]+inner+block[m.end(2):]
    return text[:start]+new_block+text[end:]


def _fmt_vec(values):
    return '('+' '.join(f'{float(v):.6f}' for v in values)+')'


def _fmt_vector_block(vectors,indent='\t\t\t',per_line=1):
    lines=[]
    for i in range(0,len(vectors),per_line):
        lines.append(indent+' '.join(_fmt_vec(v) for v in vectors[i:i+per_line]))
    return '\n'+'\n'.join(lines)+'\n\t\t'


def _fmt_index_block(indices,indent='\t\t\t',per_line=16):
    vals=[str(int(v)) for v in indices]
    lines=[indent+' '.join(vals[i:i+per_line]) for i in range(0,len(vals),per_line)]
    return '\n'+'\n'.join(lines)+'\n\t\t'


def _new_havok_shape_block(shape_name,shape_class,vertices,faces,radius=0.05):
    if shape_class=='hkStorageMeshShape':
        flat=[i for face in faces for i in face]
        return (f'\n\t<hkobject name="{shape_name}" class="hkStorageMeshShape">\n'
                f'\t\t<hkparam name="userData">0</hkparam>\n'
                f'\t\t<hkparam name="radius">{float(radius):.6f}</hkparam>\n'
                f'\t\t<hkparam name="trianglesIndices">{_fmt_index_block(flat)}</hkparam>\n'
                f'\t\t<hkparam name="trianglesVertices">{_fmt_vector_block([(*v,0.0) for v in vertices])}</hkparam>\n'
                f'\t\t<hkparam name="materialIndices">()</hkparam>\n'
                f'\t</hkobject>\n')
    if shape_class=='hkConvexVerticesShape':
        planes,_faces=_convex_planes_and_faces(vertices)
        if len(planes)<4: raise RuntimeError(f'{shape_name}: convex hull is degenerate')
        return (f'\n\t<hkobject name="{shape_name}" class="hkConvexVerticesShape">\n'
                f'\t\t<hkparam name="userData">0</hkparam>\n'
                f'\t\t<hkparam name="radius">{float(radius):.6f}</hkparam>\n'
                f'\t\t<hkparam name="vertices">{_fmt_vector_block([(*v,0.0) for v in vertices])}</hkparam>\n'
                f'\t\t<hkparam name="planeEquations">{_fmt_vector_block(planes)}</hkparam>\n'
                f'\t</hkobject>\n')
    if shape_class=='hkSphereShape':
        return (f'\n\t<hkobject name="{shape_name}" class="hkSphereShape">\n'
                f'\t\t<hkparam name="userData">0</hkparam>\n'
                f'\t\t<hkparam name="radius">{float(radius):.6f}</hkparam>\n'
                f'\t</hkobject>\n')
    raise RuntimeError(f'Unsupported custom Havok shape class: {shape_class}')


def _new_havok_body_block(name,shape_name,node,role,vertices):
    loc,rot,scale=_havok_node_local(node).decompose()
    if max(abs(float(v)-1.0) for v in scale)>1.0e-4:
        raise RuntimeError(f'{node.name}: rigid-body scale must remain 1; edit the collision child instead')
    q=_normalise_quat_xyzw((float(rot.x),float(rot.y),float(rot.z),float(rot.w)))
    dynamic=(role=='DYNAMIC_PHYSICS')
    mass=max(float(node.get('havok_mass',5.0) or 5.0),1.0e-4) if dynamic else 0.0
    if dynamic:
        center,inertia=_havok_mass_properties(vertices,mass)
        motion='MOTION_BOX_INERTIA'; deactivator='DEACTIVATOR_SPATIAL'
    else:
        center=(0.0,0.0,0.0,0.0); inertia=(0.0,0.0,0.0)
        motion='MOTION_FIXED'; deactivator='DEACTIVATOR_NEVER'
    filt=int(node.get('havok_collision_filter',0) or 0)
    friction=float(node.get('havok_friction',0.3) or 0.3)
    restitution=float(node.get('havok_restitution',0.3) or 0.3)
    ld=float(node.get('havok_linear_damping',0.0) or 0.0)
    ad=float(node.get('havok_angular_damping',0.05 if dynamic else 0.0) or 0.0)
    return (f'\n\t<hkobject name="{name}" class="hkRigidBody" owner="default_world">\n'
            f'\t\t<hkparam name="collisionFilterInfo">{filt}</hkparam>\n'
            f'\t\t<hkparam name="shape">{shape_name}</hkparam>\n'
            f'\t\t<hkparam name="broadPhaseType">BROAD_PHASE_ENTITY</hkparam>\n'
            f'\t\t<hkparam name="properties">\n\t\t\t<struct>\n'
            f'\t\t\t\t<hkparam name="key">15</hkparam>\n'
            f'\t\t\t\t<hkparam name="value">0</hkparam>\n'
            f'\t\t\t</struct>\n\t\t</hkparam>\n'
            f'\t\t<hkparam name="collisionResponse">RESPONSE_SIMPLE_CONTACT</hkparam>\n'
            f'\t\t<hkparam name="processContactCallbackDelay">65535</hkparam>\n'
            f'\t\t<hkparam name="position">{_fmt_vec((loc.x,loc.y,loc.z,0.0))}</hkparam>\n'
            f'\t\t<hkparam name="rotation">{_fmt_vec(q)}</hkparam>\n'
            f'\t\t<hkparam name="linearVelocity">(0.000000 0.000000 0.000000 0.000000)</hkparam>\n'
            f'\t\t<hkparam name="angularVelocity">(0.000000 0.000000 0.000000 0.000000)</hkparam>\n'
            f'\t\t<hkparam name="inertiaTensor">{_fmt_inertia(inertia)}</hkparam>\n'
            f'\t\t<hkparam name="centerOfMass">{_fmt_vec(center)}</hkparam>\n'
            f'\t\t<hkparam name="mass">{mass:.6f}</hkparam>\n'
            f'\t\t<hkparam name="linearDamping">{ld:.6f}</hkparam>\n'
            f'\t\t<hkparam name="angularDamping">{ad:.6f}</hkparam>\n'
            f'\t\t<hkparam name="friction">{friction:.6f}</hkparam>\n'
            f'\t\t<hkparam name="restitution">{restitution:.6f}</hkparam>\n'
            f'\t\t<hkparam name="motionType">{motion}</hkparam>\n'
            f'\t\t<hkparam name="rigidBodyDeactivatorType">{deactivator}</hkparam>\n'
            f'\t</hkobject>\n')


def _mopp_raw_bytes(vertices,faces,radius):
    from . import mopp as _mopp
    return _mopp.build(vertices,[tuple(f[:3]) for f in faces],float(radius))


def _mopp_raw_xml(raw_name,raw):
    import base64
    enc=base64.b64encode(raw).decode('ascii')
    lines='\n'.join(enc[i:i+76] for i in range(0,len(enc),76))
    return (f'\n\t<hkrawdata name="{raw_name}" size="{len(raw)}" info="moppcode"><![CDATA[\n'
            f'{lines}\n]]></hkrawdata>\n')


def _replace_mopp_raw(text,raw_name,raw):
    import re as _re
    pat=_re.compile(r'\n?\t?<hkrawdata name="'+_re.escape(raw_name)+r'"[^>]*><!\[CDATA\[.*?\]\]></hkrawdata>\n?',_re.S)
    if not pat.search(text):
        raise RuntimeError(f'MOPP code block {raw_name!r} was not found in havok.xml')
    return pat.sub(lambda _m:_mopp_raw_xml(raw_name,raw),text,count=1)


def _append_havok_blocks(text,blocks):
    if not blocks: return text
    pos=text.rfind('</hke>')
    if pos<0: raise RuntimeError('havok.xml has no closing </hke> element')
    return text[:pos]+''.join(blocks)+text[pos:]


_HAVOK_PARK_Y=-490.0               # inside the world's +-500 broadphase
_HAVOK_PARK_SHAPE='ltimesh_parked_SHAPE'
_LAST_HAVOK_PARKED=[]
_LAST_HAVOK_REMOVED=[]


_HAVOK_CHUNK_TRIS=500     # keeps generated MOPP blocks within retail sizes (max 8.3 KB)


def _custom_family(name,obj_name):
    return obj_name==name or obj_name.startswith(name+'_SHAPE') or obj_name.startswith(name+'__')


def _strip_custom_havok(text,custom):
    """Remove every block written for these custom bodies by an earlier export."""
    if not custom: return text
    pat=re.compile(r'[ \t]*<(hkobject|hkrawdata) name="([^"]+)"[^>]*>.*?</\1>[ \t]*\n?',re.S)
    def keep(m):
        return '' if any(_custom_family(c,m.group(2)) for c in custom) else m.group(0)
    text=pat.sub(keep,text)
    return re.sub(r'\n(?:[ \t]*\n){2,}','\n\n',text)     # no blank-line build-up


def _insert_havok_blocks(text,blocks):
    """Insert new objects where retail keeps bodies: before the first constraint /
    action, else before the hkGroupFilter (always last in retail), else at the end."""
    if not blocks: return text
    m=re.search(r'[ \t]*<hkobject name="[^"]+" class="hk\w*(?:Constraint|Action)\w*"',text)
    if not m: m=re.search(r'[ \t]*<hkobject name="[^"]+" class="hkGroupFilter"',text)
    if not m: return _append_havok_blocks(text,blocks)
    body=''.join(b.lstrip('\n') if b.endswith('\n') else b.lstrip('\n')+'\n' for b in blocks)
    return text[:m.start()]+body+text[m.start():]


def _split_triangle_mesh(verts,faces,limit=_HAVOK_CHUNK_TRIS):
    """Split a triangle mesh into spatial chunks of at most `limit` triangles."""
    out=[]
    def rec(fs):
        if len(fs)<=limit:
            used=sorted({i for f in fs for i in f[:3]}); remap={v:k for k,v in enumerate(used)}
            out.append(([verts[i] for i in used],[tuple(remap[i] for i in f[:3]) for f in fs])); return
        cent=[tuple(sum(verts[i][a] for i in f[:3])/3.0 for a in range(3)) for f in fs]
        ext=[max(c[a] for c in cent)-min(c[a] for c in cent) for a in range(3)]
        ax=ext.index(max(ext))
        order=sorted(range(len(fs)),key=lambda k:cent[k][ax]); mid=len(order)//2
        rec([fs[k] for k in order[:mid]]); rec([fs[k] for k in order[mid:]])
    rec([tuple(f[:3]) for f in faces])
    return out


def _export_havok_xml(src,dst,context,allow_empty=False):
    """Write havok.xml.  Bodies from the XML whose Blender body node was deleted
    are parked: made fixed and moved far below the level.  They stay in the file
    because track.bin / scripts look bodies up by name."""
    parsed=_parse_havok_xml(src); text=Path(src).read_text(encoding='utf-8')
    del _LAST_HAVOK_PARKED[:]
    del _LAST_HAVOK_REMOVED[:]
    body_nodes={}; shape_objs={}
    for obj in context.scene.objects:
        if str(obj.get('havok_xml_source',''))!=src:
            continue
        body_name=str(obj.get('havok_body_name','') or '')
        if not body_name: continue
        if obj.type=='EMPTY': body_nodes[body_name]=obj
        elif obj.type=='MESH' and obj.get('havok_shape_class',''): shape_objs[body_name]=obj
    if not body_nodes and not allow_empty:
        raise RuntimeError('No Havok rigid-body objects from this XML exist in the scene')
    blocked=[]; bodies_written=0; shapes_written=0
    custom={n for n,o in body_nodes.items() if bool(o.get('havok_is_custom',False))}
    text=_strip_custom_havok(text,custom)
    parsed_names=set()
    for body in parsed['bodies']:
        name=body['name']
        if any(_custom_family(c,name) for c in custom):
            continue                      # rewritten from Blender below
        node=body_nodes.get(name)
        if node is None:
            # deleted in Blender: no collision any more, but keep the name resolvable
            # 1 cm sphere far below the level: nothing can touch it
            text=_replace_xml_param(text,name,'position',_fmt_vec((0.0,_HAVOK_PARK_Y,0.0,0.0)))
            text=_replace_xml_param(text,name,'shape',_HAVOK_PARK_SHAPE)
            for param,value in (('motionType','MOTION_FIXED'),('mass','0.000000'),
                                ('linearVelocity','(0.000000 0.000000 0.000000 0.000000)'),
                                ('angularVelocity','(0.000000 0.000000 0.000000 0.000000)'),
                                ('centerOfMass','(0.000000 0.000000 0.000000 0.000000)'),
                                ('inertiaTensor','(0.000000 0.000000 0.000000)(0.000000 0.000000 0.000000)(0.000000 0.000000 0.000000)'),
                                ('rigidBodyDeactivatorType','DEACTIVATOR_NEVER')):
                try: text=_replace_xml_param(text,name,param,value)
                except RuntimeError: pass
            _LAST_HAVOK_PARKED.append(name)
            continue
        shape_obj=shape_objs.get(name)
        loc,rot,scale=_havok_node_local(node).decompose()
        if max(abs(float(v)-1.0) for v in scale)>1.0e-4:
            raise RuntimeError(f"{node.name}: scale must remain 1; edit the collision child instead")
        q=_normalise_quat_xyzw((float(rot.x),float(rot.y),float(rot.z),float(rot.w)))
        text=_replace_xml_param(text,name,'position',_fmt_vec((loc.x,loc.y,loc.z,0.0)))
        text=_replace_xml_param(text,name,'rotation',_fmt_vec(q))
        for param,key,kind in (
            ('collisionFilterInfo','havok_collision_filter',int),
            ('friction','havok_friction',float),('restitution','havok_restitution',float),
            ('linearDamping','havok_linear_damping',float),('angularDamping','havok_angular_damping',float)):
            if key in node:
                value=kind(node[key]); formatted=str(value) if kind is int else f'{value:.6f}'
                text=_replace_xml_param(text,name,param,formatted)

        role=_havok_body_role(node)
        shape_class=(str(shape_obj.get('havok_shape_class','')) if shape_obj else body['shape_class'])
        shape_verts=[]; shape_faces=[]
        if shape_obj is not None:
            shape_verts,shape_faces=_object_mesh_geometry(shape_obj)
        if role=='DYNAMIC_PHYSICS':
            if shape_class=='hkStorageMeshShape':
                raise RuntimeError(f'{name}: dynamic physics cannot use a triangle-mesh collision child. Use Convex Hull or switch the body to Collision only.')
            mass=max(float(node.get('havok_mass',body.get('mass',5.0)) or 5.0),1.0e-4)
            was_fixed=str(body.get('motion_type','') or '')=='MOTION_FIXED'
            shape_edited=(shape_obj is not None and
                          _havok_geometry_hash(shape_verts,shape_faces)!=str(shape_obj.get('havok_geometry_hash','')))
            mass_edited=abs(mass-float(body.get('mass',mass) or 0.0))>1.0e-5
            if was_fixed or shape_edited or mass_edited:
                # retail bodies keep their authored inertia unless the shape or mass was edited
                center,inertia=_havok_mass_properties(shape_verts,mass)
                if was_fixed: text=_replace_xml_param(text,name,'motionType','MOTION_BOX_INERTIA')
                text=_replace_xml_param(text,name,'mass',f'{mass:.6f}')
                text=_replace_xml_param(text,name,'centerOfMass',_fmt_vec(center))
                text=_replace_xml_param(text,name,'inertiaTensor',_fmt_inertia(inertia))
                if was_fixed: text=_replace_xml_param(text,name,'rigidBodyDeactivatorType','DEACTIVATOR_SPATIAL')
        else:
            text=_replace_xml_param(text,name,'motionType','MOTION_FIXED')
            text=_replace_xml_param(text,name,'mass','0.000000')
            text=_replace_xml_param(text,name,'centerOfMass','(0.000000 0.000000 0.000000 0.000000)')
            text=_replace_xml_param(text,name,'inertiaTensor','(0.000000 0.000000 0.000000)(0.000000 0.000000 0.000000)(0.000000 0.000000 0.000000)')
            text=_replace_xml_param(text,name,'rigidBodyDeactivatorType','DEACTIVATOR_NEVER')
        bodies_written+=1

        if shape_obj is None: continue
        verts,faces=shape_verts,shape_faces
        shape_name=body['source_shape_name']
        if shape_class=='hkStorageMeshShape':
            changed=(_havok_geometry_hash(verts,faces)!=str(shape_obj.get('havok_geometry_hash','')))
            mode=str(getattr(shape_obj,'ltimesh_havok_storage_mode','PRESERVE_MOPP') or 'PRESERVE_MOPP')
            if changed or mode=='DIRECT_MESH':
                if not verts or not faces:
                    raise RuntimeError(f"{shape_obj.name}: triangle collision must contain vertices and triangles")
                flat=[i for face in faces for i in face[:3]]
                text=_replace_xml_param(text,shape_name,'trianglesVertices',
                                        _fmt_vector_block([(*v,0.0) for v in verts]))
                text=_replace_xml_param(text,shape_name,'trianglesIndices',_fmt_index_block(flat))
                if body.get('wrapper_class')=='hkMoppBvTreeShape' and body.get('mopp_code'):
                    # regenerate the accelerated tree (generator verified against the game's MOPP VM)
                    radius=float(shape_obj.get('havok_radius',0.05) or 0.05)
                    text=_replace_mopp_raw(text,body['mopp_code'],_mopp_raw_bytes(verts,faces,radius))
                    text=_replace_xml_param(text,name,'shape',body['shape_name'])
                else:
                    text=_replace_xml_param(text,name,'shape',shape_name)
                shapes_written+=1
            elif body.get('wrapper_class')=='hkMoppBvTreeShape':
                text=_replace_xml_param(text,name,'shape',body['shape_name'])
            continue
        if _havok_geometry_hash(verts,faces)==str(shape_obj.get('havok_geometry_hash','')):
            continue          # unedited: keep the original XML block byte for byte
        if shape_class=='hkConvexVerticesShape':
            if len(verts)>96:
                raise RuntimeError(f'{shape_obj.name}: convex collision has {len(verts)} vertices; reduce it to 96 or fewer')
            planes,_faces=_convex_planes_and_faces(verts)
            if len(planes)<4: raise RuntimeError(f"{shape_obj.name}: edited convex collision is degenerate")
            text=_replace_xml_param(text,shape_name,'vertices',_fmt_vector_block([(*v,0.0) for v in verts]))
            text=_replace_xml_param(text,shape_name,'planeEquations',_fmt_vector_block(planes))
            shapes_written+=1
        elif shape_class=='hkSphereShape':
            radius=max((math.sqrt(x*x+y*y+z*z) for x,y,z in verts),default=0.0)
            if radius<=1.0e-6: raise RuntimeError(f"{shape_obj.name}: sphere radius became zero")
            text=_replace_xml_param(text,shape_name,'radius',f'{radius:.6f}'); shapes_written+=1

    blocks=[]
    if _LAST_HAVOK_PARKED:
        # Havok crashes adding a constraint whose bodies are both fixed (both in the
        # fixed island), so constraints/actions touching a parked body are removed.
        # Nothing else references them by name (checked on retail levels).
        dead=set(_LAST_HAVOK_PARKED)
        obj_re=re.compile(r'[ \t]*<hkobject name="([^"]+)" class="(hk\w*(?:Constraint|Action)\w*)"[^>]*>(.*?)</hkobject>[ \t]*\n?',re.S)
        while True:
            hit=None
            for m in obj_re.finditer(text):
                refs=set(x.strip() for x in re.findall(r'<hkparam name="\w+">([^<(]*)</hkparam>',m.group(3)))
                if refs & dead:
                    hit=m; break
            if hit is None: break
            dead.add(hit.group(1)); _LAST_HAVOK_REMOVED.append(hit.group(1))
            text=text[:hit.start()]+text[hit.end():]
    existing_objects=set(re.findall(r'<hk(?:object|rawdata) name="([^"]+)"',text))
    if _LAST_HAVOK_PARKED and _HAVOK_PARK_SHAPE not in existing_objects:
        # defined before the first rigid body, like retail shapes precede their bodies
        sphere=('\t<hkobject name="'+_HAVOK_PARK_SHAPE+'" class="hkSphereShape">\n'
                '\t\t<hkparam name="userData">0</hkparam>\n'
                '\t\t<hkparam name="radius">0.010000</hkparam>\n'
                '\t</hkobject>\n')
        m=re.search(r'\t?<hkobject name="[^"]+" class="hkRigidBody"',text)
        text=(text[:m.start()]+sphere+text[m.start():]) if m else _append_havok_blocks(text,['\n'+sphere])
    for name,node in sorted(body_nodes.items(),key=lambda it:it[0].casefold()):
        if name in parsed_names: continue
        if not bool(node.get('havok_is_custom',False)):
            continue
        shape_obj=shape_objs.get(name)
        if shape_obj is None:
            raise RuntimeError(f'{node.name}: custom rigid body has no collision child')
        shape_name=str(node.get('havok_shape_name','') or shape_obj.get('havok_shape_name','') or (name+'_SHAPE'))
        if name in existing_objects or shape_name in existing_objects:
            raise RuntimeError(f'Custom Havok name already exists in XML: {name} / {shape_name}')
        verts,faces=_object_mesh_geometry(shape_obj)
        shape_class=str(shape_obj.get('havok_shape_class','') or '')
        role=_havok_body_role(node)
        if role=='DYNAMIC_PHYSICS' and shape_class=='hkStorageMeshShape':
            raise RuntimeError(f'{name}: dynamic physics requires a convex collision child, not a triangle mesh')
        if shape_class=='hkConvexVerticesShape' and len(verts)>96:
            raise RuntimeError(f'{shape_obj.name}: convex collision has {len(verts)} vertices; reduce it to 96 or fewer')
        radius=float(shape_obj.get('havok_radius',0.05) or 0.05)
        if shape_class=='hkSphereShape':
            radius=max((math.sqrt(x*x+y*y+z*z) for x,y,z in verts),default=radius)
        if shape_class=='hkStorageMeshShape':
            # big meshes become several retail-sized bodies: name, name__1, name__2...
            for k,(cv,cf) in enumerate(_split_triangle_mesh(verts,faces)):
                bname=name if k==0 else f'{name}__{k}'
                sname=shape_name if k==0 else f'{name}__{k}_SHAPE'
                mesh_name=sname+'_MESH'; raw_name=sname+'_MOPP'
                for n_ in (bname,sname,mesh_name,raw_name):
                    if n_ in existing_objects:
                        raise RuntimeError(f'Custom Havok name already exists in XML: {n_}')
                blocks.append(_new_havok_shape_block(mesh_name,shape_class,cv,cf,radius))
                blocks.append(_mopp_raw_xml(raw_name,_mopp_raw_bytes(cv,cf,radius)))
                blocks.append(f'\n\t<hkobject name="{sname}" class="hkMoppBvTreeShape">\n'
                              f'\t\t<hkparam name="userData">0</hkparam>\n'
                              f'\t\t<hkparam name="shapeCollection">{mesh_name}</hkparam>\n'
                              f'\t\t<hkparam name="code">{raw_name}</hkparam>\n'
                              f'\t</hkobject>\n')
                blocks.append(_new_havok_body_block(bname,sname,node,role,cv))
                bodies_written+=1; shapes_written+=1
            continue
        else:
            blocks.append(_new_havok_shape_block(shape_name,shape_class,verts,faces,radius))
        blocks.append(_new_havok_body_block(name,shape_name,node,role,verts))
        bodies_written+=1; shapes_written+=1
    text=_insert_havok_blocks(text,blocks)

    if blocked:
        names=', '.join(blocked[:8]); more='' if len(blocked)<=8 else f' (+{len(blocked)-8} more)'
        raise RuntimeError('Edited hkStorageMeshShape collision needs regenerated MOPP bytecode. '
                           f'Export stopped instead of writing stale collision: {names}{more}. '
                           'Set the collision child to Editable Direct Mesh to export triangle edits without using the stale MOPP wrapper, '
                           'or move the rigid-body parent for transform-only edits.')
    Path(dst).write_text(text,encoding='utf-8',newline='')
    print(f"[ltimesh] Havok XML: wrote {bodies_written} bodies and {shapes_written} editable/custom shape(s) → {dst}")
    return bodies_written,shapes_written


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
    reconstruct_level: BoolProperty(name="Reconstruct level from matching .bin",default=True,
        description="Use the sibling BIN LevelMesh records to rebuild level hierarchy and placement")

    def execute(self,context):
        try:
            subs,global_bone_pos=parse_ltimesh(self.filepath)
            global_bone_matrices=(_read_ltim_bind_matrices(self.filepath)
                                  if self.build_skeleton else {})
        except Exception as e:
            self.report({'ERROR'},str(e)); return{'CANCELLED'}
        if not subs:
            self.report({'WARNING'},"No submeshes"); return{'CANCELLED'}
        td=os.path.dirname(self.filepath) if self.auto_textures else ''
        import_collection,asset_name=_asset_import_collection(context.collection,subs,self.filepath)
        objs,arm,level,character,player=build_objects(subs,import_collection,td,
                               self.filepath,context,self.build_skeleton,
                               global_bone_pos=global_bone_pos,
                               global_bone_matrices=global_bone_matrices,
                               reconstruct_level=self.reconstruct_level)
        if asset_name:
            for obj in ([arm] if arm else [])+list(objs):
                if obj is not None:
                    obj['ltimesh_asset_name']=asset_name
        msg=f"Imported {len(objs)} mesh(es)"
        if arm: msg+=f" + armature '{arm.name}'"
        if level:
            msg+=f"; placed {level['placed_groups']} level mesh group(s) from {os.path.basename(level['bin_path'])}"
        if character:
            msg+=f"; linked {character['matched_groups']} character object.bin group(s)"
        if player:
            msg+=f"; loaded {player['regions']} player.db attack region(s)"
        self.report({'INFO'},msg)
        return{'FINISHED'}


class LTIMESH_OT_Export(bpy.types.Operator, ExportHelper):
    """Export the selected model (imported, edited or ported) as a new .ltimesh + .texpack"""
    bl_idname="export_mesh.ltimesh"; bl_label="Export LTIM Mesh"
    bl_options={'UNDO'}
    filename_ext=".ltimesh"
    filter_glob: StringProperty(default="*.ltimesh",options={'HIDDEN'})
    template_path: StringProperty(name="Retail template",subtype='FILE_PATH',default='',
        description="Retail .ltimesh of the same slot: supplies the skeleton and shader. "
                    "Defaults to the model the selection was imported from, or the file being replaced")
    mesh_name: StringProperty(name="Mesh name",default='',
        description="Mesh-group name for objects that do not set 'ltimesh_mesh_group'. "
                    "Characters must keep the name object.bin uses (empty = template's)")
    max_texture_size: EnumProperty(name="Max texture size",default='2048',
        items=(('512','512',''),('1024','1024',''),('2048','2048','')))

    def _objects(self,context):
        out=[]
        for o in context.selected_objects:
            if o.type=='MESH' and o not in out:
                out.append(o)
            elif o.type=='ARMATURE':
                for child in o.children:
                    if child.type=='MESH' and child not in out and child.visible_get():
                        out.append(child)
        return out

    def _source(self,context):
        for o in self._objects(context)+list(context.selected_objects):
            node=o
            while node is not None:
                s=str(node.get('ltimesh_source','') or '')
                if s:
                    return s
                node=node.parent
        return ''

    def _template(self,context):
        for cand in (self.template_path,self._source(context),self.filepath+'.bak',self.filepath):
            if cand and os.path.isfile(cand):
                with open(cand,'rb') as f:
                    if f.read(4)==b'LTIM':
                        return cand
        return ''

    def invoke(self,context,event):
        src=self._source(context)
        if src and not self.filepath:
            self.filepath=src
        return super().invoke(context,event)

    def execute(self,context):
        from . import ltim_export
        objs=self._objects(context)
        if not objs:
            self.report({'ERROR'},"Select the model's meshes or its armature")
            return{'CANCELLED'}
        template=self._template(context)
        if not template:
            self.report({'ERROR'},"Choose a retail .ltimesh as the template (skeleton/shader)")
            return{'CANCELLED'}
        for obj in objs:
            try: obj.update_from_editmode()
            except Exception: pass
        try:
            report,warnings=ltim_export.export_model(template,self.filepath,objs,self.mesh_name,
                                                     int(self.max_texture_size))
        except Exception as e:
            self.report({'ERROR'},str(e))
            return{'CANCELLED'}
        for line in report:
            print('[ltimesh]',line)
        for w in warnings:
            print('[ltimesh] WARNING',w)
            self.report({'WARNING'},w)
        texpack=os.path.basename(os.path.splitext(self.filepath)[0]+'.texpack')
        self.report({'WARNING'} if warnings else {'INFO'},
                    f"Saved {os.path.basename(self.filepath)} + {texpack}"+
                    (f" with {len(warnings)} warning(s)" if warnings else ""))
        return{'FINISHED'}


class LTIMESH_OT_ExportStage(bpy.types.Operator, ExportHelper):
    """Export the imported (edited) stage: track.ltimesh, track.texpack and track.bin"""
    bl_idname="export_scene.ltimesh_stage"; bl_label="Export Stage"
    bl_options={'UNDO'}
    filename_ext=".ltimesh"
    filter_glob: StringProperty(default="track.ltimesh",options={'HIDDEN'})
    max_texture_size: EnumProperty(name="Max texture size",default='2048',
        items=(('512','512',''),('1024','1024',''),('2048','2048','')))

    def invoke(self,context,event):
        from . import stage_export
        root=stage_export.stage_root(context)
        if root and not self.filepath:
            self.filepath=os.path.join(os.path.dirname(str(root.get('ltimesh_source',''))),'track.ltimesh')
        return super().invoke(context,event)

    def execute(self,context):
        from . import stage_export
        root=stage_export.stage_root(context)
        if root is None:
            self.report({'ERROR'},"Import a stage (track.ltimesh) first, then select any part of it")
            return{'CANCELLED'}
        for obj in context.scene.objects:
            if obj.type=='MESH':
                try: obj.update_from_editmode()
                except Exception: pass
        try:
            report,warnings=stage_export.export_stage(root,os.path.dirname(self.filepath),int(self.max_texture_size))
        except Exception as e:
            self.report({'ERROR'},str(e))
            return{'CANCELLED'}
        for line in report: print('[ltimesh stage]',line)
        for w in warnings:
            print('[ltimesh stage] WARNING',w); self.report({'WARNING'},w)
        self.report({'WARNING'} if warnings else {'INFO'},
                    "Stage saved: track.ltimesh + track.texpack + track.bin"+
                    (f" ({len(warnings)} warning(s))" if warnings else ""))
        return{'FINISHED'}


class LTIMESH_OT_RestoreStageMarkers(bpy.types.Operator):
    """Bring back deleted gameplay markers (player starts, spawns...) from track.bin as movable empties"""
    bl_idname="ltimesh.restore_stage_markers"; bl_label="Restore Spawn Markers"
    bl_options={'REGISTER','UNDO'}
    patterns: StringProperty(name="Name contains",default="player_start,alt_start,spawn,pedestal",
        description="Comma-separated parts of track.bin object names to restore")

    def invoke(self,context,event):
        return context.window_manager.invoke_props_dialog(self,width=420)

    def execute(self,context):
        from . import stage_export, bin_track
        root=stage_export.stage_root(context)
        if root is None:
            self.report({'ERROR'},"Import a stage (track.ltimesh) first, then select any part of it")
            return{'CANCELLED'}
        if not root.users_collection:          # an unlinked root is not in the scene
            context.scene.collection.objects.link(root)
        try: track=bin_track.read(str(root['ltimesh_level_bin']))
        except Exception as e:
            self.report({'ERROR'},f"Could not read track.bin: {e}"); return{'CANCELLED'}
        have={}
        for o in context.scene.objects:
            if o.type=='EMPTY' and 'ltimesh_level_index' in o and o is not root:
                have[int(o['ltimesh_level_index'])]=o
        pats=[p.strip().lower() for p in self.patterns.split(',') if p.strip()]
        col=next((c for c in bpy.data.collections if c.get('ltimesh_marker_root')==root.name),None)
        if col is None:
            col=bpy.data.collections.new(root.name.replace('_LEVEL_ROOT','')+'_SpawnMarkers')
            col['ltimesh_marker_root']=root.name
            (root.users_collection[0] if root.users_collection else context.scene.collection).children.link(col)
        made=[]
        for i,r in enumerate(track.records):
            if i in have or not any(p in r.name.lower() for p in pats):
                continue
            node=bpy.data.objects.new(f"LM_{i:03d}_{r.name}",None); col.objects.link(node)
            node.empty_display_type='SINGLE_ARROW' if 'start' in r.name.lower() else 'SPHERE'
            node.empty_display_size=0.6
            for k,v in (('ltimesh_source',root.get('ltimesh_source','')),('ltimesh_level_bin',root['ltimesh_level_bin']),
                        ('ltimesh_level_index',i),('ltimesh_level_name',r.name),('ltimesh_level_export_name',r.name),
                        ('ltimesh_level_flags',int(r.flags)),('ltimesh_level_parent',r.parent),
                        ('ltimesh_level_link',r.link),('ltimesh_level_instance',r.instance)):
                node[k]=v
            node.parent=have.get(r.parent,root) if r.flags & 1 else root
            node.matrix_parent_inverse.identity()
            node.location=r.position
            x,y,z,w=r.quaternion
            node.rotation_mode='QUATERNION'; node.rotation_quaternion=(w,x,y,z)
            have[i]=node; made.append(node)
        if not made:
            self.report({'INFO'},"All matching markers are already in the scene"); return{'FINISHED'}
        bpy.ops.object.select_all(action='DESELECT')
        for n in made: n.select_set(True)
        context.view_layer.objects.active=made[0]
        self.report({'INFO'},f"Restored {len(made)} marker(s): move them and use Export Stage")
        return{'FINISHED'}


class LTIMESH_OT_ExportLegacy(bpy.types.Operator, ExportHelper):
    """Old exporter: patches the imported retail file in place"""
    bl_idname="export_mesh.ltimesh_legacy"; bl_label="Export LTIM (legacy)"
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
            if o.type=='MESH' and o.get('ltimesh_source','')==src and o not in out:
                out.append(o)
        # Brand-new meshes have no source property. Include explicitly selected
        # meshes so the structural-slot allocator can publish them too.
        for o in self._mesh_selection(context):
            if o.type=='MESH' and o not in out:
                out.append(o)
        return out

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
        if not sel:
            self.report({'ERROR'},"No mesh selected")
            return{'CANCELLED'}
        for obj in sel:
            try:
                obj.update_from_editmode()
            except Exception:
                pass
        try:
            warnings=_working_export.export_ltimesh(src,self.filepath,sel) or []
        except Exception as e:
            self.report({'ERROR'},str(e))
            return{'CANCELLED'}
        for w in warnings:
            self.report({'WARNING'},w)
        texpack=os.path.basename(os.path.splitext(self.filepath)[0]+'.texpack')
        if warnings:
            self.report({'WARNING'},f"Saved {os.path.basename(self.filepath)} + {texpack} "
                                    f"with {len(warnings)} texture warning(s); see above")
        else:
            self.report({'INFO'},f"Saved {os.path.basename(self.filepath)} + {texpack} (all textures packed)")
        return{'FINISHED'}


class LTIMESH_OT_ExportLevelBin(bpy.types.Operator, ExportHelper):
    """Write edited LevelMesh local transforms back to the sibling BIN"""
    bl_idname='export_scene.ltimesh_level_bin'; bl_label='Export Level BIN'
    filename_ext='.bin'; filter_glob: StringProperty(default='*.bin',options={'HIDDEN'})
    def invoke(self,context,event):
        src=_source_from_context(context,'ltimesh_level_bin')
        if src and not self.filepath: self.filepath=src
        return super().invoke(context,event)
    def execute(self,context):
        src=_source_from_context(context,'ltimesh_level_bin')
        if not os.path.isfile(src):
            self.report({'ERROR'},'Select an imported level object or LevelMesh node'); return {'CANCELLED'}
        try: written,skipped=_export_level_bin(src,self.filepath,context)
        except Exception as exc: self.report({'ERROR'},str(exc)); return {'CANCELLED'}
        self.report({'INFO'},f'Saved {written} LevelMesh transforms; preserved {skipped} Havok links')
        return {'FINISHED'}



class LTIMESH_OT_ExportObjectBin(bpy.types.Operator, ExportHelper):
    """Export edited character object.bin pivot/attachment records"""
    bl_idname='export_scene.ltimesh_object_bin'; bl_label='Export Character Object BIN'
    filename_ext='.bin'; filter_glob: StringProperty(default='*.bin',options={'HIDDEN'})
    def invoke(self,context,event):
        src=_source_from_context(context,'ltimesh_object_bin')
        if src and not self.filepath: self.filepath=src
        return super().invoke(context,event)
    def execute(self,context):
        src=_source_from_context(context,'ltimesh_object_bin')
        if not os.path.isfile(src):
            self.report({'ERROR'},'Select an imported character pivot, render mesh, or armature'); return {'CANCELLED'}
        try: written=_export_character_object_bin(src,self.filepath,context)
        except Exception as exc: self.report({'ERROR'},str(exc)); return {'CANCELLED'}
        self.report({'INFO'},f'Saved {written} character object.bin records')
        return {'FINISHED'}


class LTIMESH_OT_ExportSongBin(bpy.types.Operator, ExportHelper):
    """Export safe skeleton rename/reparent edits to song.bin"""
    bl_idname='export_scene.ltimesh_song_bin'; bl_label='Export Song BIN'
    filename_ext='.bin'; filter_glob: StringProperty(default='*.bin',options={'HIDDEN'})
    def invoke(self,context,event):
        src=_source_from_context(context,'ltimesh_song_bin')
        if src and not self.filepath: self.filepath=src
        return super().invoke(context,event)
    def execute(self,context):
        src=_source_from_context(context,'ltimesh_song_bin')
        if not os.path.isfile(src):
            self.report({'ERROR'},'Select the armature imported from song.bin'); return {'CANCELLED'}
        try: written,ignored,clips,clip_edits=_export_song_bin(src,self.filepath,context)
        except Exception as exc: self.report({'ERROR'},str(exc)); return {'CANCELLED'}
        self.report({'INFO'},f'Saved {written} skeleton records and {clip_edits} clip setting(s); preserved {clips} compressed NAL clips; ignored {ignored} new Blender-only bones')
        return {'FINISHED'}


class LTIMESH_OT_ObjectSelectLinked(bpy.types.Operator):
    bl_idname='ltimesh.object_select_linked'; bl_label='Select Linked Render Meshes'
    def execute(self,context):
        obj=context.object
        src=_property_from_ancestors(obj,'ltimesh_object_bin') if obj else ''
        idx=obj.get('ltimesh_object_index') if obj else None
        if not src or idx is None:
            self.report({'ERROR'},'Select a character object.bin pivot or linked render mesh'); return {'CANCELLED'}
        found=[]
        for item in context.scene.objects:
            if item.type=='MESH' and str(item.get('ltimesh_object_bin',''))==str(src) and int(item.get('ltimesh_object_index',-9999))==int(idx):
                found.append(item)
        for item in context.view_layer.objects:
            try: item.select_set(False)
            except Exception: pass
        for item in found: item.select_set(True)
        if found: context.view_layer.objects.active=found[0]
        self.report({'INFO'},f'Selected {len(found)} linked render mesh(es)')
        return {'FINISHED'}


class LTIMESH_OT_ObjectToggleNodes(bpy.types.Operator):
    bl_idname='ltimesh.object_toggle_nodes'; bl_label='Toggle Character Pivot Nodes'
    def execute(self,context):
        src=_source_from_context(context,'ltimesh_object_bin')
        nodes=[o for o in context.scene.objects if str(o.get('ltimesh_object_bin',''))==src and 'ltimesh_object_index' in o and o.type=='EMPTY']
        hide=not all(bool(o.hide_viewport) for o in nodes)
        for o in nodes:
            o.hide_viewport=hide
            try: o.hide_set(hide)
            except Exception: pass
        return {'FINISHED'}


def _active_song_armature(context):
    obj=context.object
    for candidate in (obj,getattr(obj,'parent',None) if obj else None):
        if candidate and getattr(candidate,'type','')=='ARMATURE' and candidate.get('ltimesh_song_bin',''):
            return candidate
    src=_source_from_context(context,'ltimesh_song_bin')
    return _song_armature_for_source(context,src) if src else None


def _song_clip_source_update(self,context):
    try:
        arm=_active_song_armature(context)
        src=str(arm.get('ltimesh_song_bin','')) if arm else ''
        source=int(self.source_clip)
        clip=next(c for c in _parse_song_bin(src,None)['clips'] if int(c['index'])==source)
        self.speed=float(clip['speed'])
        self.flags=_format_u32_text(clip['flags'])
        self.slot=int(clip['slot'])
    except Exception:
        pass


def _hitbox_role_color(role):
    return {
        'HURT':(0.15,0.45,1.0,1.0),'ATTACK':(1.0,0.12,0.08,1.0),
        'GRAB':(0.75,0.2,1.0,1.0),'PUSH':(0.15,1.0,0.3,1.0),
    }.get(str(role),(1.0,1.0,1.0,1.0))


def _set_hitbox_visible(obj,visible=True):
    for col in getattr(obj,'users_collection',[]):
        try: col.hide_viewport=False
        except Exception: pass
        try: col.hide_render=False
        except Exception: pass
    try: obj.hide_viewport=not bool(visible)
    except Exception: pass
    try: obj.hide_render=not bool(visible)
    except Exception: pass
    try: obj.hide_set(not bool(visible))
    except Exception: pass


def _update_hitbox_properties(obj,context):
    try:
        obj['ltimesh_hitbox_role']=str(obj.ltimesh_hitbox_role)
        obj['ltimesh_hitbox_shape']=str(obj.ltimesh_hitbox_shape)
        obj['ltimesh_hitbox_radius']=float(obj.ltimesh_hitbox_radius)
        obj['ltimesh_hitbox_length']=float(obj.ltimesh_hitbox_length)
        obj['ltimesh_hitbox_size_x']=float(obj.ltimesh_hitbox_size_x)
        obj['ltimesh_hitbox_size_y']=float(obj.ltimesh_hitbox_size_y)
        obj['ltimesh_hitbox_size_z']=float(obj.ltimesh_hitbox_size_z)
        obj.show_in_front=True; obj.show_name=True; obj.empty_display_size=1.0
        try: obj.color=_hitbox_role_color(obj.ltimesh_hitbox_role)
        except Exception: pass
        shape=str(obj.ltimesh_hitbox_shape)
        if shape=='BOX':
            obj.empty_display_type='CUBE'
            obj.scale=(obj.ltimesh_hitbox_size_x*0.5,obj.ltimesh_hitbox_size_y*0.5,obj.ltimesh_hitbox_size_z*0.5)
        elif shape=='CAPSULE':
            # Blender has no capsule empty.  A stretched sphere is an obvious,
            # selectable preview and the exact radius/length remain properties.
            obj.empty_display_type='SPHERE'
            obj.scale=(obj.ltimesh_hitbox_radius,obj.ltimesh_hitbox_radius,
                       max(obj.ltimesh_hitbox_radius,obj.ltimesh_hitbox_length*0.5+obj.ltimesh_hitbox_radius))
        else:
            obj.empty_display_type='SPHERE'
            obj.scale=(obj.ltimesh_hitbox_radius,)*3
        _set_hitbox_visible(obj,True)
    except Exception:
        pass


def _song_clip_enum_items(self,context):
    arm=_active_song_armature(context)
    src=str(arm.get('ltimesh_song_bin','')) if arm else ''
    try: clips=_parse_song_bin(src,None)['clips'] if src else []
    except Exception: clips=[]
    return [(str(int(c['index'])),f"{int(c['index']):03d}  {c['name']}",
             f"Use compiled NAL clip {c['name']}") for c in clips] or [('0','0','No clips found')]


def _parse_u32_text(value, field_name='Flags'):
    """Parse a Blender-safe unsigned 32-bit field from decimal or 0x hex text."""
    text=str(value).strip()
    if not text:
        return 0
    try:
        number=int(text,0)
    except Exception:
        raise ValueError(f'{field_name} must be a decimal number or 0x hexadecimal value')
    if not (0 <= number <= 0xFFFFFFFF):
        raise ValueError(f'{field_name} must be between 0 and 0xFFFFFFFF')
    return number


def _format_u32_text(value):
    return f"0x{int(value) & 0xFFFFFFFF:08X}"


def _seed_editable_pose_action(arm, action, frame=1.0):
    """Create a visible one-pose replacement Action without context-dependent keying.

    v2.70 used PoseBone.keyframe_insert(), which can silently fail when Blender's
    current context is not the armature/Action Editor expected by that API.  This
    version writes F-curves directly, so the Action always contains channels.
    It is still an editable replacement pose, not a decoded native NAL clip.
    """
    # Clear an accidentally-created empty/partial Action before rebuilding it.
    try:
        while action.fcurves:
            action.fcurves.remove(action.fcurves[0])
    except Exception:
        pass

    def add_curve(path, index, value, group):
        try:
            fc=action.fcurves.new(data_path=path,index=index,action_group=group)
        except TypeError:
            fc=action.fcurves.new(data_path=path,index=index)
            try: fc.group=action.groups.get(group) or action.groups.new(group)
            except Exception: pass
        kp=fc.keyframe_points.insert(float(frame),float(value),options={'FAST'})
        try: kp.interpolation='LINEAR'
        except Exception: pass
        try: fc.update()
        except Exception: pass

    count=0
    for pb in getattr(getattr(arm,'pose',None),'bones',[]):
        try:
            pb.rotation_mode='QUATERNION'
            escaped=str(pb.name).replace('\\','\\\\').replace('"','\\"')
            base=f'pose.bones["{escaped}"]'
            for i,v in enumerate(tuple(pb.location)):
                add_curve(base+'.location',i,v,pb.name)
            for i,v in enumerate(tuple(pb.rotation_quaternion)):
                add_curve(base+'.rotation_quaternion',i,v,pb.name)
            for i,v in enumerate(tuple(pb.scale)):
                add_curve(base+'.scale',i,v,pb.name)
            count+=1
        except Exception:
            continue
    try:
        action.use_fake_user=True
        action['ltimesh_replacement_pose']=True
        action['ltimesh_seeded_bones']=count
    except Exception:
        pass
    return count


class LTIMESH_OT_SongClipEdit(bpy.types.Operator):
    bl_idname='ltimesh.song_clip_edit'; bl_label='Edit Song Clip Settings'
    clip_index: IntProperty(name='Clip index',default=0,min=0)
    speed: FloatProperty(name='Playback speed',default=1.0,min=0.001,max=100.0)
    flags: StringProperty(name='Flags',default='0x00000000',description='Unsigned 32-bit flags; decimal or 0x hexadecimal')
    slot: IntProperty(name='Slot',default=-1)
    source_clip: EnumProperty(name='Compiled animation source',items=_song_clip_enum_items,update=_song_clip_source_update)

    def invoke(self,context,event):
        arm=_active_song_armature(context)
        if arm is None:
            self.report({'ERROR'},'Select the song.bin armature'); return {'CANCELLED'}
        src=str(arm.get('ltimesh_song_bin',''))
        info=_parse_song_bin(src,None)
        clip=next((c for c in info['clips'] if int(c['index'])==int(self.clip_index)),None)
        if clip is None:
            self.report({'ERROR'},f'Clip index {self.clip_index} was not found'); return {'CANCELLED'}
        edit=_song_clip_edits(arm).get(str(int(self.clip_index)),{})
        self.source_clip=str(int(edit.get('source_clip',self.clip_index)))
        self.speed=float(edit.get('speed',clip['speed']))
        self.flags=_format_u32_text(edit.get('flags',clip['flags']))
        self.slot=int(edit.get('slot',clip['slot']))
        return context.window_manager.invoke_props_dialog(self,width=560)

    def draw(self,context):
        layout=self.layout
        arm=_active_song_armature(context); src=str(arm.get('ltimesh_song_bin','')) if arm else ''
        try:
            clip=next(c for c in _parse_song_bin(src,None)['clips'] if int(c['index'])==int(self.clip_index))
            layout.label(text=f"{int(clip['index']):03d}  {clip['name']}",icon='ACTION')
        except Exception: pass
        layout.prop(self,'source_clip')
        layout.prop(self,'speed')
        row=layout.row(align=True); row.prop(self,'flags'); row.prop(self,'slot')
        box=layout.box(); box.label(text='Safe edits only',icon='INFO')
        box.label(text='This remaps an existing compiled NAL clip and changes its header settings.')
        box.label(text='A remapped source shares its header with every slot using that source.')
        box.label(text='It does not pretend Blender keyframes are the game compression format.')

    def execute(self,context):
        arm=_active_song_armature(context)
        if arm is None: return {'CANCELLED'}
        edits=_song_clip_edits(arm)
        edits[str(int(self.clip_index))]={
            'speed':float(self.speed),'flags':_parse_u32_text(self.flags),'slot':int(self.slot),
            'source_clip':int(self.source_clip),
        }
        arm['ltimesh_song_clip_edits']=json.dumps(edits,sort_keys=True)
        self.report({'INFO'},f'Staged song clip {self.clip_index} settings for export')
        return {'FINISHED'}


class LTIMESH_OT_SongClipReset(bpy.types.Operator):
    bl_idname='ltimesh.song_clip_reset'; bl_label='Reset Song Clip Edits'
    def execute(self,context):
        arm=_active_song_armature(context)
        if arm is None:
            self.report({'ERROR'},'Select the song.bin armature'); return {'CANCELLED'}
        arm['ltimesh_song_clip_edits']='{}'
        self.report({'INFO'},'Cleared staged song clip edits')
        return {'FINISHED'}


def _song_action_map(arm):
    try:
        value=json.loads(str(arm.get('ltimesh_song_action_map','{}') or '{}'))
        return value if isinstance(value,dict) else {}
    except Exception:
        return {}


def _set_song_action_map(arm,mapping):
    arm['ltimesh_song_action_map']=json.dumps(mapping,sort_keys=True)


def _current_armature_action(arm):
    data=getattr(arm,'animation_data',None)
    return getattr(data,'action',None) if data else None


def _assign_armature_action(arm,action):
    if getattr(arm,'animation_data',None) is None:
        arm.animation_data_create()
    arm.animation_data.action=action


def _action_to_project(action):
    curves=[]
    for fc in getattr(action,'fcurves',[]):
        keys=[]
        for kp in fc.keyframe_points:
            keys.append({'frame':float(kp.co[0]),'value':float(kp.co[1]),
                         'interpolation':str(getattr(kp,'interpolation','BEZIER')),
                         'easing':str(getattr(kp,'easing','AUTO'))})
        curves.append({'data_path':str(fc.data_path),'array_index':int(fc.array_index),
                       'extrapolation':str(getattr(fc,'extrapolation','CONSTANT')),
                       'keys':keys})
    return {'format':'ShrekSuperSlam.BlenderAction','version':1,'name':action.name,
            'frame_range':[float(action.frame_range[0]),float(action.frame_range[1])],
            'fcurves':curves}


def _project_to_action(payload,name_hint='ImportedAction'):
    if payload.get('format')!='ShrekSuperSlam.BlenderAction':
        raise ValueError('Not an LTIM Blender Action project')
    name=str(payload.get('name') or name_hint)
    action=bpy.data.actions.get(name)
    if action is None:
        action=bpy.data.actions.new(name)
    else:
        try:
            while action.fcurves: action.fcurves.remove(action.fcurves[0])
        except Exception:
            action=bpy.data.actions.new(name+'_imported')
    for item in payload.get('fcurves',[]):
        path=str(item.get('data_path',''))
        if not path:
            continue
        fc=action.fcurves.new(data_path=path,index=int(item.get('array_index',0)))
        try: fc.extrapolation=str(item.get('extrapolation','CONSTANT'))
        except Exception: pass
        keys=list(item.get('keys',[]))
        fc.keyframe_points.add(len(keys))
        for i,key in enumerate(keys):
            kp=fc.keyframe_points[i]
            kp.co=(float(key.get('frame',1.0)),float(key.get('value',0.0)))
            try: kp.interpolation=str(key.get('interpolation','BEZIER'))
            except Exception: pass
            try: kp.easing=str(key.get('easing','AUTO'))
            except Exception: pass
        try: fc.update()
        except Exception: pass
    try: action.use_fake_user=True
    except Exception: pass
    return action




def _native_action_map(arm):
    try:
        value=json.loads(str(arm.get('ltimesh_native_action_map','{}') or '{}'))
        return value if isinstance(value,dict) else {}
    except Exception:
        return {}


def _set_native_action_map(arm,mapping):
    arm['ltimesh_native_action_map']=json.dumps(mapping,sort_keys=True)


def _native_decoder_api():
    """Load the packaged executable-backed NAL decoder lazily.

    Unicorn is deliberately imported only when the user imports an animation,
    so a blocked DLL cannot stop the rest of the add-on from registering.
    """
    try:
        from .nal_decoder import decode_native_animation, NativeAnimationError
        return decode_native_animation, NativeAnimationError
    except Exception as package_exc:
        package_root=Path(__file__).resolve().parent
        dll_path=package_root/'vendor'/'unicorn'/'lib'/'unicorn.dll'
        decoder_path=package_root/'nal_decoder.py'
        missing=[]
        if not decoder_path.is_file(): missing.append('nal_decoder.py')
        if os.name=='nt' and not dll_path.is_file(): missing.append('vendor/unicorn/lib/unicorn.dll')
        detail=(f" Missing packaged file(s): {', '.join(missing)}." if missing else '')
        raise RuntimeError(
            'The packaged Unicorn animation runtime could not be loaded.'
            +detail+f' Loader error: {package_exc}'
        ) from package_exc


def _find_shrek_executable(arm, explicit=''):
    explicit=str(explicit or '')
    if explicit and os.path.isfile(explicit):
        return os.path.abspath(explicit)
    stored=str(arm.get('ltimesh_game_exe','') or '') if arm else ''
    if stored and os.path.isfile(stored):
        return os.path.abspath(stored)

    roots=[]
    if arm:
        for key in ('ltimesh_song_bin','ltimesh_source'):
            value=str(arm.get(key,'') or '')
            if value:
                roots.append(Path(value).resolve().parent)
    seen=set()
    candidates=[]
    for root in roots:
        cur=root
        for _ in range(7):
            key=str(cur).casefold()
            if key not in seen and cur.is_dir():
                seen.add(key)
                try:
                    for item in cur.iterdir():
                        low=item.name.casefold()
                        if item.is_file() and low.endswith('.exe') and low.startswith('shrek'):
                            candidates.append(item)
                except Exception:
                    pass
            if cur.parent==cur:
                break
            cur=cur.parent
    if not candidates:
        return ''
    candidates.sort(key=lambda p:(0 if p.name.casefold()=='shrek.exe' else 1,len(p.name),len(str(p))))
    return str(candidates[0])


def _native_matrix(values):
    # Game matrices are serialized row-major with translation in row 3.
    # Blender's Matrix uses column-vector transforms, hence the transpose.
    return Matrix((values[0:4],values[4:8],values[8:12],values[12:16])).transposed()


def _stored_ltim_bind_matrix(bone):
    try:
        raw=bone.get('ltimesh_bind_matrix')
        if raw is None or len(raw)!=16:
            return None
        values=[float(v) for v in raw]
        matrix=Matrix((values[0:4],values[4:8],values[8:12],values[12:16]))
        if abs(matrix.to_3x3().determinant())<1.0e-8:
            return None
        return matrix
    except Exception:
        return None


def _clear_action_curves(action):
    try:
        while action.fcurves:
            action.fcurves.remove(action.fcurves[0])
    except Exception:
        pass


def _new_fcurve_keys(action,path,index,group,values):
    try:
        fc=action.fcurves.new(data_path=path,index=index,action_group=group)
    except TypeError:
        fc=action.fcurves.new(data_path=path,index=index)
        try: fc.group=action.groups.get(group) or action.groups.new(group)
        except Exception: pass
    fc.keyframe_points.add(len(values))
    coords=[]
    for frame,value in enumerate(values,1):
        coords.extend((float(frame),float(value)))
    try:
        fc.keyframe_points.foreach_set('co',coords)
    except Exception:
        for kp,(frame,value) in zip(fc.keyframe_points,zip(range(1,len(values)+1),values)):
            kp.co=(float(frame),float(value))
    for kp in fc.keyframe_points:
        try: kp.interpolation='LINEAR'
        except Exception: pass
    try: fc.update()
    except Exception: pass
    return fc


def _build_native_blender_action(arm,native,song_info):
    """Apply executable-sampled absolute global poses to the exact LTIM bind.

    Shrek.exe 0x0053B340 already outputs hierarchy-consistent global matrices.
    v2.89 incorrectly normalized each bone against animation frame zero and then
    applied those unrelated world-space deltas to the LTIM rest skeleton. Since
    frame zero is an animated pose, not the bind pose, parent-child distances
    were changed independently and fingers/arms stretched violently.

    Render bones now use the complete LTIM global bind matrix imported with the
    armature. If B is Blender's rest matrix and G is the game LTIM bind matrix,
    C=G^-1*B is the constant game-to-Blender local basis. Every native global A
    is transferred as A*C. Thus pose*rest^-1 is exactly A*G^-1, the deformation
    used by the game, while Blender remains free to display bones along local Y.
    """
    skeleton=list(song_info.get('skeleton',[]))
    if len(skeleton)!=int(native.bone_count):
        raise RuntimeError(
            f"song.bin skeleton mismatch: parser found {len(skeleton)} bones, "
            f"the game executable created {native.bone_count}."
        )

    pose_bones={}
    for pb in getattr(getattr(arm,'pose',None),'bones',[]):
        try:
            index=int(pb.bone.get('ltimesh_song_index',-1))
        except Exception:
            index=-1
        if 0 <= index < native.bone_count:
            pose_bones[index]=pb
    minimum=max(1,int(native.bone_count*0.75))
    if len(pose_bones)<minimum:
        raise RuntimeError(
            f'Only {len(pose_bones)} of {native.bone_count} song bones exist on this armature. '
            'The selected song.bin does not match this model.'
        )

    def valid_native_values(values):
        try:
            a,b,c=float(values[0]),float(values[1]),float(values[2])
            d,e,f=float(values[4]),float(values[5]),float(values[6])
            g,h,i=float(values[8]),float(values[9]),float(values[10])
            det=a*(e*i-f*h)-b*(d*i-f*g)+c*(d*h-e*g)
            return (math.isfinite(det) and abs(det)>1.0e-8
                    and all(math.isfinite(float(v)) for v in values))
        except Exception:
            return False

    # Preserve optional inactive sockets when the native stream emits a singular
    # zero matrix. Leading gaps use the first real sample for that bone.
    raw_frames=[]
    first_valid=[None]*int(native.bone_count)
    last_valid=[None]*int(native.bone_count)
    for frame in native.frames:
        converted=[]
        for index,values in enumerate(frame):
            values=tuple(values)
            if valid_native_values(values):
                matrix=_native_matrix(values)
                if first_valid[index] is None:
                    first_valid[index]=matrix.copy()
                last_valid[index]=matrix.copy()
                converted.append(matrix)
            elif last_valid[index] is not None:
                converted.append(last_valid[index].copy())
            else:
                converted.append(None)
        raw_frames.append(converted)
    for frame in raw_frames:
        for index,matrix in enumerate(frame):
            if matrix is None:
                replacement=first_valid[index]
                frame[index]=(replacement.copy() if replacement is not None
                              else Matrix.Identity(4))
    global_frames=raw_frames

    rest_by_index={index:pb.bone.matrix_local.copy()
                   for index,pb in pose_bones.items()}
    parent_by_index={}
    basis_by_index={}
    missing_render=[]
    for index,pb in pose_bones.items():
        parent_index=-1
        if pb.parent is not None:
            try:
                parent_index=int(pb.parent.bone.get('ltimesh_song_index',-1))
            except Exception:
                parent_index=-1
        parent_by_index[index]=(parent_index if parent_index in pose_bones else -1)

        game_bind=_stored_ltim_bind_matrix(pb.bone)
        song_only=bool(pb.bone.get('ltimesh_song_only',False))
        if game_bind is not None:
            basis_by_index[index]=game_bind.inverted_safe() @ rest_by_index[index]
        elif song_only:
            # Non-deforming controls have no LTIM matrix table entry. Their
            # frame-zero placement is used only as a Blender control basis.
            basis_by_index[index]=global_frames[0][index].inverted_safe() @ rest_by_index[index]
        else:
            missing_render.append(pb.name)

    if missing_render:
        names=', '.join(missing_render[:8])
        more='' if len(missing_render)<=8 else f' (+{len(missing_render)-8} more)'
        raise RuntimeError(
            'This armature was imported without complete LTIM bind matrices. '
            f'Re-import object.ltimesh with v2.90 before loading animations: {names}{more}'
        )

    action_name=f"{native.name}_game"
    action=bpy.data.actions.get(action_name)
    if action is None:
        action=bpy.data.actions.new(action_name)
    _clear_action_curves(action)

    # Absolute native globals preserve the hierarchy and the real first pose.
    desired_frames=[]
    for frame_globals in global_frames:
        desired={index:(frame_globals[index] @ basis_by_index[index])
                 for index in pose_bones}
        desired_frames.append(desired)

    basis_frames={index:[] for index in pose_bones}
    for desired in desired_frames:
        for index,pb in pose_bones.items():
            rest=rest_by_index[index]
            parent_index=parent_by_index.get(index,-1)
            if parent_index >= 0:
                parent_pose=desired[parent_index]
                parent_rest=rest_by_index[parent_index]
            else:
                parent_pose=Matrix.Identity(4)
                parent_rest=Matrix.Identity(4)
            try:
                basis=pb.bone.convert_local_to_pose(
                    desired[index],rest,
                    parent_matrix=parent_pose,
                    parent_matrix_local=parent_rest,
                    invert=True,
                )
            except Exception:
                if parent_index >= 0:
                    basis=(rest.inverted_safe() @ parent_rest
                           @ parent_pose.inverted_safe() @ desired[index])
                else:
                    basis=rest.inverted_safe() @ desired[index]
            basis_frames[index].append(basis)

    for index,pb in sorted(pose_bones.items()):
        pb.rotation_mode='QUATERNION'
        escaped=str(pb.name).replace('\\','\\\\').replace('"','\\"')
        base=f'pose.bones["{escaped}"]'
        loc_values=[[],[],[]]
        rot_values=[[],[],[],[]]
        scale_values=[[],[],[]]
        previous_quat=None
        for basis in basis_frames[index]:
            loc,quat,scale=basis.decompose()
            try: quat.normalize()
            except Exception: pass
            if previous_quat is not None and quat.dot(previous_quat)<0.0:
                quat=-quat
            previous_quat=quat.copy()
            for axis in range(3):
                loc_values[axis].append(float(loc[axis]))
                scale_values[axis].append(float(scale[axis]))
            for axis in range(4):
                rot_values[axis].append(float(quat[axis]))
        for axis in range(3):
            _new_fcurve_keys(action,base+'.location',axis,pb.name,loc_values[axis])
        for axis in range(4):
            _new_fcurve_keys(action,base+'.rotation_quaternion',axis,pb.name,rot_values[axis])
        for axis in range(3):
            _new_fcurve_keys(action,base+'.scale',axis,pb.name,scale_values[axis])

    machine=next((m for m in song_info.get('machines',[])
                  if int(m.get('index',-1))==int(native.machine_index)),{})
    loop_playback=bool(machine.get('loop',False))
    if loop_playback:
        for curve in action.fcurves:
            try:
                modifier=curve.modifiers.new('CYCLES')
                modifier.mode_before='REPEAT'
                modifier.mode_after='REPEAT'
            except Exception:
                pass
    try:
        if hasattr(action,'use_cyclic'):
            action.use_cyclic=loop_playback
    except Exception:
        pass

    try:
        action.use_fake_user=True
        action['ltimesh_native_animation']=True
        action['ltimesh_native_machine_index']=int(native.machine_index)
        action['ltimesh_native_name']=str(native.name)
        action['ltimesh_native_fps']=float(native.fps)
        action['ltimesh_native_frame_count']=int(native.frame_count)
        action['ltimesh_native_bone_count']=int(native.bone_count)
        action['ltimesh_native_relative_to_first_frame']=False
        action['ltimesh_native_retarget_version']=292
        action['ltimesh_native_matrix_space']='absolute_game_global_to_full_ltim_bind'
        action['ltimesh_native_time_space']='normalized_clip_0_to_1'
        action['ltimesh_native_loop']=loop_playback
        action['ltimesh_native_clip_flags']=int(machine.get('clip_flags',0))
        action['ltimesh_native_clip_name']=str(machine.get('clip_name','') or '')
    except Exception:
        pass
    _assign_armature_action(arm,action)
    try: arm.data.pose_position='POSE'
    except Exception: pass
    return action,len(pose_bones)


class LTIMESH_OT_NativeAnimationImport(bpy.types.Operator,ImportHelper):
    bl_idname='ltimesh.native_animation_import'; bl_label='Import Game Animation'
    bl_description='Run the game executable NAL sampler and import this song.bin animation onto the skeleton'
    filename_ext='.exe'
    filter_glob:StringProperty(default='*.exe',options={'HIDDEN'})
    machine_index:IntProperty(default=0,min=0)

    def invoke(self,context,event):
        arm=_active_song_armature(context)
        if arm is None:
            self.report({'ERROR'},'Select the imported character armature')
            return {'CANCELLED'}
        mapped=str(_native_action_map(arm).get(str(int(self.machine_index)),'') or '')
        action=bpy.data.actions.get(mapped) if mapped else None
        if action is not None and int(action.get('ltimesh_native_retarget_version',0) or 0) >= 292:
            _assign_armature_action(arm,action)
            arm['ltimesh_native_active_machine']=int(self.machine_index)
            try:
                context.scene.frame_start=1
                context.scene.frame_end=max(1,int(action.get('ltimesh_native_frame_count',1)))
                fps=float(action.get('ltimesh_native_fps',30.0))
                context.scene.render.fps=max(1,int(round(fps)))
                context.scene.render.fps_base=max(0.001,context.scene.render.fps/fps)
            except Exception:
                pass
            self.report({'INFO'},f'Opened imported game animation {action.name}')
            return {'FINISHED'}
        exe=_find_shrek_executable(arm)
        if exe:
            self.filepath=exe
            return self.execute(context)
        self.filepath=''
        self.report({'INFO'},'Select the game Shrek.exe once; the path will be remembered for this character')
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self,context):
        arm=_active_song_armature(context)
        if arm is None:
            self.report({'ERROR'},'Select the imported character armature')
            return {'CANCELLED'}
        song_path=str(arm.get('ltimesh_song_bin','') or '')
        if not os.path.isfile(song_path):
            self.report({'ERROR'},'The character has no readable song.bin source')
            return {'CANCELLED'}
        exe=_find_shrek_executable(arm,self.filepath)
        if not exe:
            self.report({'ERROR'},'Select the matching 32-bit Shrek.exe')
            return {'CANCELLED'}
        arm['ltimesh_game_exe']=exe
        try:
            song_info=_parse_song_bin(song_path,None)
            machine=next(m for m in song_info['machines'] if int(m['index'])==int(self.machine_index))
            decode_native_animation,_native_error=_native_decoder_api()
            native=decode_native_animation(
                exe,song_path,int(machine['index']),
                float(machine.get('fps',30.0) or 30.0),
                float(machine.get('duration',0.0) or 0.0),
                int(machine.get('frame_count',0) or 0),
                str(machine.get('name','') or ''),
            )
            action,mapped_bones=_build_native_blender_action(arm,native,song_info)
            mapping=_native_action_map(arm)
            mapping[str(int(machine['index']))]=action.name
            _set_native_action_map(arm,mapping)
            arm['ltimesh_native_active_machine']=int(machine['index'])
            context.scene.frame_start=1
            context.scene.frame_end=max(1,int(native.frame_count))
            context.scene.frame_set(1)
            context.scene.render.fps=max(1,int(round(native.fps)))
            context.scene.render.fps_base=max(0.001,context.scene.render.fps/float(native.fps))
        except Exception as exc:
            self.report({'ERROR'},f'Animation import failed: {exc}')
            return {'CANCELLED'}
        self.report({'INFO'},
            f'Imported {native.name}: {native.frame_count} frames, {mapped_bones} bones, '
            f'sampled by {os.path.basename(exe)}')
        return {'FINISHED'}


class LTIMESH_OT_NativeActionSave(bpy.types.Operator):
    bl_idname='ltimesh.native_action_save'; bl_label='Save Animation'
    bl_description='Keep the current edited Blender Action assigned to this game animation'
    def execute(self,context):
        arm=_active_song_armature(context)
        action=_current_armature_action(arm) if arm else None
        if arm is None or action is None:
            self.report({'ERROR'},'No imported animation is open')
            return {'CANCELLED'}
        index=int(action.get('ltimesh_native_machine_index',arm.get('ltimesh_native_active_machine',-1)))
        if index<0:
            self.report({'ERROR'},'The current Action is not linked to a game animation')
            return {'CANCELLED'}
        action.use_fake_user=True
        mapping=_native_action_map(arm); mapping[str(index)]=action.name; _set_native_action_map(arm,mapping)
        arm['ltimesh_native_active_machine']=index
        self.report({'INFO'},f'Saved editable Action {action.name}')
        return {'FINISHED'}

class LTIMESH_OT_ActionNew(bpy.types.Operator):
    bl_idname='ltimesh.action_new'; bl_label='Create New Editable Animation'
    bl_description='Create a new Blender Action starting from the current skeleton pose'
    def execute(self,context):
        arm=_active_song_armature(context)
        if arm is None:
            self.report({'ERROR'},'Select the character armature'); return {'CANCELLED'}
        idx=int(context.scene.ltimesh_song_active_clip)
        try: clip=next(c for c in _parse_song_bin(str(arm.get('ltimesh_song_bin','')),None)['clips'] if int(c['index'])==idx)
        except Exception: clip={'name':f'clip_{idx:03d}'}
        base=str(clip.get('name') or f'clip_{idx:03d}')+'_edit'
        name=base; suffix=2
        while bpy.data.actions.get(name) is not None:
            name=f'{base}_{suffix}'; suffix+=1
        action=bpy.data.actions.new(name)
        _assign_armature_action(arm,action)
        seeded=_seed_editable_pose_action(arm,action,1.0)
        mapping=_song_action_map(arm); mapping[str(idx)]=action.name; _set_song_action_map(arm,mapping)
        context.scene.ltimesh_song_loaded_clip=idx
        arm['ltimesh_active_clip_index']=idx
        self.report({'INFO'},f'Created {action.name} with editable channels for {seeded} bones')
        return {'FINISHED'}


class LTIMESH_OT_ActionImportProject(bpy.types.Operator,ImportHelper):
    bl_idname='import_anim.ltimesh_action_project'; bl_label='Import Animation Project'
    filename_ext='.ltimanim.json'; filter_glob:StringProperty(default='*.ltimanim.json;*.json',options={'HIDDEN'})
    def execute(self,context):
        arm=_active_song_armature(context)
        if arm is None:
            self.report({'ERROR'},'Select the destination character armature'); return {'CANCELLED'}
        try:
            payload=json.loads(Path(self.filepath).read_text(encoding='utf-8'))
            action=_project_to_action(payload,Path(self.filepath).stem)
            _assign_armature_action(arm,action)
            idx=int(context.scene.ltimesh_song_active_clip)
            mapping=_song_action_map(arm); mapping[str(idx)]=action.name; _set_song_action_map(arm,mapping)
            context.scene.ltimesh_song_loaded_clip=idx
        except Exception as exc:
            self.report({'ERROR'},str(exc)); return {'CANCELLED'}
        self.report({'INFO'},f'Loaded {action.name} onto {arm.name}')
        return {'FINISHED'}


class LTIMESH_OT_ActionExportProject(bpy.types.Operator,ExportHelper):
    bl_idname='export_anim.ltimesh_action_project'; bl_label='Export Current Animation Project'
    filename_ext='.ltimanim.json'; filter_glob:StringProperty(default='*.ltimanim.json',options={'HIDDEN'})
    def invoke(self,context,event):
        arm=_active_song_armature(context); action=_current_armature_action(arm) if arm else None
        if action and not self.filepath: self.filepath=action.name+'.ltimanim.json'
        return super().invoke(context,event)
    def execute(self,context):
        arm=_active_song_armature(context); action=_current_armature_action(arm) if arm else None
        if action is None:
            self.report({'ERROR'},'The armature has no active Blender Action'); return {'CANCELLED'}
        try: Path(self.filepath).write_text(json.dumps(_action_to_project(action),indent=2),encoding='utf-8')
        except Exception as exc:
            self.report({'ERROR'},str(exc)); return {'CANCELLED'}
        self.report({'INFO'},f'Exported editable action {action.name}')
        return {'FINISHED'}


class LTIMESH_OT_SongAnimationLoad(bpy.types.Operator):
    bl_idname='ltimesh.song_animation_load'; bl_label='Open Editable Animation'
    bl_description='Open the Blender Action already assigned to the selected game clip'
    def execute(self,context):
        arm=_active_song_armature(context)
        if arm is None:
            self.report({'ERROR'},'Select the character armature'); return {'CANCELLED'}
        src=str(arm.get('ltimesh_song_bin','') or '')
        try:
            idx=int(context.scene.ltimesh_song_active_clip)
            clip=next(c for c in _parse_song_bin(src,None)['clips'] if int(c['index'])==idx)
            edit=_song_clip_edits(arm).get(str(idx),{})
            context.scene.ltimesh_song_loaded_clip=idx
            context.scene.ltimesh_song_edit_source=str(int(edit.get('source_clip',idx)))
            context.scene.ltimesh_song_edit_speed=float(edit.get('speed',clip['speed']))
            context.scene.ltimesh_song_edit_flags=_format_u32_text(edit.get('flags',clip['flags']))
            context.scene.ltimesh_song_edit_slot=int(edit.get('slot',clip['slot']))
            arm['ltimesh_active_clip_index']=idx
        except Exception as exc:
            self.report({'ERROR'},str(exc)); return {'CANCELLED'}

        action_name=str(_song_action_map(arm).get(str(idx),'') or '')
        action=bpy.data.actions.get(action_name) if action_name else None
        if action is None:
            self.report({'ERROR'},
                'This game clip has no editable Blender Action. Use Create New Editable Animation or Import Action File.')
            return {'CANCELLED'}

        _assign_armature_action(arm,action)
        # Repair the empty Actions created by v2.70 so users do not have to
        # delete/reimport the whole character.
        try: curve_count=len(action.fcurves)
        except Exception: curve_count=0
        if curve_count==0:
            seeded=_seed_editable_pose_action(arm,action,1.0)
            self.report({'WARNING'},
                f'Repaired the old empty Action with an editable {seeded}-bone pose. This is not the packed game motion.')
        else:
            self.report({'INFO'},f'Opened editable Action {action.name}')
        try:
            context.scene.frame_start=int(math.floor(action.frame_range[0]))
            context.scene.frame_end=max(context.scene.frame_start,int(math.ceil(action.frame_range[1])))
        except Exception: pass
        return {'FINISHED'}


class LTIMESH_OT_SongAnimationSave(bpy.types.Operator):
    bl_idname='ltimesh.song_animation_save'; bl_label='Save Animation Changes'
    bl_description='Stage the edited animation assignment and header values for song.bin export'
    def execute(self,context):
        arm=_active_song_armature(context)
        idx=int(getattr(context.scene,'ltimesh_song_loaded_clip',-1))
        if arm is None or idx<0:
            self.report({'ERROR'},'Import an animation into the editor first'); return {'CANCELLED'}
        edits=_song_clip_edits(arm)
        edits[str(idx)]={
            'speed':float(context.scene.ltimesh_song_edit_speed),
            'flags':_parse_u32_text(context.scene.ltimesh_song_edit_flags),
            'slot':int(context.scene.ltimesh_song_edit_slot),
            'source_clip':int(context.scene.ltimesh_song_edit_source),
        }
        arm['ltimesh_song_clip_edits']=json.dumps(edits,sort_keys=True)
        action=_current_armature_action(arm)
        if action is not None:
            try: action.use_fake_user=True
            except Exception: pass
            mapping=_song_action_map(arm); mapping[str(idx)]=action.name; _set_song_action_map(arm,mapping)
        self.report({'INFO'},f'Saved clip settings and '+(f'action {action.name}' if action else 'no action'))
        return {'FINISHED'}


class LTIMESH_OT_SongAnimationReset(bpy.types.Operator):
    bl_idname='ltimesh.song_animation_reset'; bl_label='Reset Animation'
    def execute(self,context):
        arm=_active_song_armature(context)
        idx=int(getattr(context.scene,'ltimesh_song_loaded_clip',-1))
        if arm is None or idx<0: return {'CANCELLED'}
        edits=_song_clip_edits(arm); edits.pop(str(idx),None)
        arm['ltimesh_song_clip_edits']=json.dumps(edits,sort_keys=True)
        context.scene.ltimesh_song_active_clip=str(idx)
        return bpy.ops.ltimesh.song_animation_load()


class LTIMESH_OT_AnimationPicker(bpy.types.Operator):
    bl_idname='ltimesh.animation_picker'; bl_label='Import Game Animation'
    bl_description='Browse native song.bin animations and import one directly onto the skeleton'
    filter_text:StringProperty(name='Search',default='')
    page:IntProperty(name='Page',default=0,min=0)
    page_size:IntProperty(default=16,min=8,max=40,options={'HIDDEN'})

    def invoke(self,context,event):
        self.page=0
        return context.window_manager.invoke_props_dialog(self,width=760)

    def draw(self,context):
        layout=self.layout
        arm=_active_song_armature(context)
        if arm is None:
            layout.label(text='Select the imported character armature.',icon='ERROR')
            return
        src=str(arm.get('ltimesh_song_bin','') or '')
        try: machines=_parse_song_bin(src,None)['machines']
        except Exception as exc:
            layout.label(text=str(exc),icon='ERROR')
            return
        top=layout.row(align=True)
        top.prop(self,'filter_text',text='',icon='VIEWZOOM')
        exe=_find_shrek_executable(arm)
        top.label(text=(os.path.basename(exe) if exe else 'Shrek.exe will be requested on first import'),
                  icon=('CHECKMARK' if exe else 'FILE_FOLDER'))
        needle=self.filter_text.strip().casefold()
        values=[m for m in machines if not needle or needle in str(m.get('name','')).casefold()
                or needle in f"{int(m.get('index',0)):03d}"]
        pages=max(1,(len(values)+self.page_size-1)//self.page_size)
        self.page=min(self.page,pages-1)
        nav=layout.row(align=True)
        nav.prop(self,'page',text='Page')
        nav.label(text=f'of {pages}   |   {len(values)} animation(s)')
        mapping=_native_action_map(arm)
        box=layout.box()
        start=self.page*self.page_size
        for machine in values[start:start+self.page_size]:
            idx=int(machine.get('index',0)); name=str(machine.get('name','') or f'animation_{idx:03d}')
            frames=int(machine.get('frame_count',0) or 0); fps=float(machine.get('fps',30.0) or 30.0)
            row=box.row(align=True)
            row.label(text=f'{idx:03d}',icon='ACTION')
            row.label(text=name)
            duration=float(machine.get('duration',0.0) or 0.0)
            behavior='loop' if bool(machine.get('loop',False)) else 'one-shot'
            row.label(text=f'{frames} frames  {fps:g} fps  {duration:.2f}s  {behavior}')
            action_name=str(mapping.get(str(idx),'') or '')
            action=bpy.data.actions.get(action_name) if action_name else None
            op=row.operator(LTIMESH_OT_NativeAnimationImport.bl_idname,
                            text=('Open' if action else 'Import'),
                            icon=('CHECKMARK' if action else 'IMPORT'))
            op.machine_index=idx
        if not values:
            box.label(text='No matching animations.',icon='INFO')

    def execute(self,context):
        return {'FINISHED'}


class LTIMESH_OT_SongBrowser(bpy.types.Operator):
    bl_idname='ltimesh.song_browser'; bl_label='Song BIN Browser'
    section: EnumProperty(name='Section',items=(
        ('CLIPS','Clips','Compiled NAL animation clips'),
        ('MACHINES','Machines','Character animation state machines'),
        ('STATES','States','Animation state/signal names'),
        ('PARAMS','Parameters','Animation parameter names')),
        default='CLIPS')
    def invoke(self,context,event):
        return context.window_manager.invoke_props_dialog(self,width=720)
    def draw(self,context):
        layout=self.layout
        layout.prop(self,'section',expand=True)
        src=_source_from_context(context,'ltimesh_song_bin')
        if not src or not os.path.isfile(src):
            layout.label(text='No imported song.bin source',icon='ERROR'); return
        try: info=_parse_song_bin(src,None)
        except Exception as exc:
            layout.label(text=str(exc),icon='ERROR'); return
        if self.section=='CLIPS': values=info['clips']
        elif self.section=='MACHINES': values=info['machines']
        elif self.section=='STATES': values=[{'index':i,'name':v} for i,v in enumerate(info['states'])]
        else: values=[{'index':i,'name':v} for i,v in enumerate(info['params'])]
        row=layout.row(align=True)
        row.prop(context.scene,'ltimesh_song_filter',text='',icon='VIEWZOOM')
        row.prop(context.scene,'ltimesh_song_page',text='Page')
        q=str(context.scene.ltimesh_song_filter or '').casefold().strip()
        values=[v for v in values if v.get('name') and (not q or q in str(v.get('name','')).casefold())]
        per_page=20; pages=max(1,(len(values)+per_page-1)//per_page)
        page=min(max(0,int(context.scene.ltimesh_song_page)),pages-1)
        layout.label(text=f'{len(values)} result(s)  •  page {page+1}/{pages}')
        box=layout.box()
        for item in values[page*per_page:(page+1)*per_page]:
            row=box.row(align=True)
            name=str(item.get('name',''))
            if self.section=='CLIPS':
                row.label(text=f"{int(item['index']):03d}  {name}")
                row.label(text=f"speed {float(item.get('speed',1.0)):.3g}  slot {int(item.get('slot',-1))}")
                op=row.operator(LTIMESH_OT_SongClipEdit.bl_idname,text='Edit',icon='GREASEPENCIL'); op.clip_index=int(item['index'])
            else:
                row.label(text=f"{int(item.get('index',0)):03d}  {name}",icon='ACTION')
        if self.section=='CLIPS':
            layout.label(text='Edit changes clip assignment/speed/flags/slot; compressed keyframes stay intact.',icon='INFO')
    def execute(self,context): return {'FINISHED'}


def _hitbox_collection(context,arm=None):
    arm=arm or _hitbox_armature(context)
    if arm:
        stored=str(arm.get('ltimesh_hitbox_collection','') or '')
        col=bpy.data.collections.get(stored) if stored else None
        root=_asset_collection_for_object(arm,context)
        if col is None:
            asset=str(arm.get('ltimesh_asset_name','') or root.get('ltimesh_asset_name','') or arm.name)
            name=asset+'_Hitboxes'
            col=bpy.data.collections.get(name)
            if col is None:
                col=bpy.data.collections.new(name)
                root.children.link(col)
            arm['ltimesh_hitbox_collection']=col.name
        col['ltimesh_hitbox_owner']=arm.name
    else:
        name='LTIM_Character_Hitboxes'
        col=bpy.data.collections.get(name)
        if col is None:
            col=bpy.data.collections.new(name)
            context.scene.collection.children.link(col)
    try: col.hide_viewport=False
    except Exception: pass
    try: col.hide_render=False
    except Exception: pass
    return col


def _hitbox_objects(context,arm=None):
    arm=arm or _hitbox_armature(context)
    out=[]
    for obj in getattr(context.scene,'objects',[]):
        if not bool(obj.get('ltimesh_hitbox',False)):
            continue
        if arm is not None and obj.parent!=arm:
            continue
        out.append(obj)
    return sorted(out,key=lambda o:o.name.casefold())


def _hitbox_armature(context):
    obj=context.object
    if obj and getattr(obj,'type','')=='ARMATURE': return obj
    if obj and obj.get('ltimesh_hitbox',False) and obj.parent and getattr(obj.parent,'type','')=='ARMATURE': return obj.parent
    if obj and obj.parent and getattr(obj.parent,'type','')=='ARMATURE': return obj.parent
    return _active_song_armature(context)


class LTIMESH_OT_HitboxCreate(bpy.types.Operator):
    bl_idname='ltimesh.hitbox_create'; bl_label='Create Bone Hitbox'
    hitbox_name: StringProperty(name='Name',default='Hitbox')
    role: EnumProperty(name='Role',items=_HITBOX_ROLE_ITEMS,default='HURT')
    shape: EnumProperty(name='Shape',items=_HITBOX_SHAPE_ITEMS,default='CAPSULE')
    radius: FloatProperty(name='Radius',default=0.15,min=0.001)
    length: FloatProperty(name='Length',default=0.5,min=0.001)
    size_x: FloatProperty(name='Box X',default=0.3,min=0.001)
    size_y: FloatProperty(name='Box Y',default=0.3,min=0.001)
    size_z: FloatProperty(name='Box Z',default=0.3,min=0.001)

    def invoke(self,context,event):
        arm=_hitbox_armature(context)
        bone=getattr(getattr(context,'active_pose_bone',None),'name','')
        if not bone and arm and getattr(arm.data,'bones',None):
            try: bone=arm.data.bones.active.name if arm.data.bones.active else ''
            except Exception: bone=''
        self.hitbox_name=(bone+'_hitbox') if bone else 'Hitbox'
        return context.window_manager.invoke_props_dialog(self,width=460)

    def draw(self,context):
        layout=self.layout; layout.prop(self,'hitbox_name'); layout.prop(self,'role'); layout.prop(self,'shape')
        if self.shape=='BOX':
            row=layout.row(align=True); row.prop(self,'size_x'); row.prop(self,'size_y'); row.prop(self,'size_z')
        else:
            layout.prop(self,'radius')
            if self.shape=='CAPSULE': layout.prop(self,'length')
        layout.label(text='The hitbox is parented to the active armature bone.',icon='BONE_DATA')

    def execute(self,context):
        arm=_hitbox_armature(context)
        if arm is None:
            self.report({'ERROR'},'Select a song armature or one of its meshes'); return {'CANCELLED'}
        bone=''
        try:
            if context.active_pose_bone: bone=context.active_pose_bone.name
        except Exception: pass
        if not bone:
            try: bone=arm.data.bones.active.name if arm.data.bones.active else ''
            except Exception: pass
        if not bone:
            self.report({'ERROR'},'Select a bone in Pose/Edit mode before creating a hitbox'); return {'CANCELLED'}
        name=(self.hitbox_name.strip() or bone+'_hitbox')
        obj=bpy.data.objects.new(name,None)
        _hitbox_collection(context,arm).objects.link(obj)
        obj.parent=arm; obj.parent_type='BONE'; obj.parent_bone=bone
        obj.location=(0.0,0.0,0.0); obj.rotation_mode='XYZ'
        obj['ltimesh_hitbox']=True; obj['ltimesh_hitbox_bone']=bone
        obj.ltimesh_hitbox_role=self.role; obj.ltimesh_hitbox_shape=self.shape
        obj.ltimesh_hitbox_radius=float(self.radius); obj.ltimesh_hitbox_length=float(self.length)
        obj.ltimesh_hitbox_size_x=float(self.size_x); obj.ltimesh_hitbox_size_y=float(self.size_y); obj.ltimesh_hitbox_size_z=float(self.size_z)
        _update_hitbox_properties(obj,context)
        _set_hitbox_visible(obj,True)
        for old in context.selected_objects: old.select_set(False)
        obj.select_set(True); context.view_layer.objects.active=obj
        self.report({'INFO'},f'Created {self.role.lower()} {self.shape.lower()} on {bone}')
        return {'FINISHED'}


class LTIMESH_OT_HitboxToggle(bpy.types.Operator):
    bl_idname='ltimesh.hitbox_toggle'; bl_label='Set Character Hitbox Visibility'
    visible: BoolProperty(name='Visible',default=True)
    def execute(self,context):
        objs=_hitbox_objects(context)
        if not objs:
            self.report({'WARNING'},'No custom character hitboxes exist for this armature')
            return {'CANCELLED'}
        for obj in objs: _set_hitbox_visible(obj,self.visible)
        self.report({'INFO'},('Shown' if self.visible else 'Hidden')+f' {len(objs)} hitbox(es)')
        return {'FINISHED'}


class LTIMESH_OT_HitboxSelect(bpy.types.Operator):
    bl_idname='ltimesh.hitbox_select'; bl_label='Select Character Hitbox'
    object_name: StringProperty(default='')
    def execute(self,context):
        obj=bpy.data.objects.get(self.object_name)
        if obj is None or not obj.get('ltimesh_hitbox',False):
            return {'CANCELLED'}
        _set_hitbox_visible(obj,True)
        try: bpy.ops.object.select_all(action='DESELECT')
        except Exception: pass
        obj.select_set(True); context.view_layer.objects.active=obj
        return {'FINISHED'}


class LTIMESH_OT_HitboxDelete(bpy.types.Operator):
    bl_idname='ltimesh.hitbox_delete'; bl_label='Delete Selected Hitbox'
    bl_options={'REGISTER','UNDO'}
    def execute(self,context):
        obj=context.object
        if not obj or not obj.get('ltimesh_hitbox',False):
            self.report({'ERROR'},'Select a custom hitbox first'); return {'CANCELLED'}
        name=obj.name
        bpy.data.objects.remove(obj,do_unlink=True)
        self.report({'INFO'},f'Deleted hitbox {name}')
        return {'FINISHED'}


class LTIMESH_OT_HitboxExportJSON(bpy.types.Operator, ExportHelper):
    bl_idname='export_scene.ltimesh_hitboxes_json'; bl_label='Export Hitbox Project JSON'
    filename_ext='.hitboxes.json'; filter_glob: StringProperty(default='*.hitboxes.json',options={'HIDDEN'})
    def execute(self,context):
        items=[]
        for o in context.scene.objects:
            if not bool(o.get('ltimesh_hitbox',False)): continue
            items.append({
                'name':o.name,'bone':str(o.get('ltimesh_hitbox_bone',getattr(o,'parent_bone',''))),
                'role':str(getattr(o,'ltimesh_hitbox_role',o.get('ltimesh_hitbox_role','HURT'))),'shape':str(getattr(o,'ltimesh_hitbox_shape',o.get('ltimesh_hitbox_shape','CAPSULE'))),
                'location':[float(v) for v in o.location],
                'rotation_euler':[float(v) for v in o.rotation_euler],
                'radius':float(getattr(o,'ltimesh_hitbox_radius',o.get('ltimesh_hitbox_radius',0.15))),
                'length':float(getattr(o,'ltimesh_hitbox_length',o.get('ltimesh_hitbox_length',0.5))),
                'size':[float(getattr(o,'ltimesh_hitbox_size_x',o.get('ltimesh_hitbox_size_x',0.3))),float(getattr(o,'ltimesh_hitbox_size_y',o.get('ltimesh_hitbox_size_y',0.3))),float(getattr(o,'ltimesh_hitbox_size_z',o.get('ltimesh_hitbox_size_z',0.3)))],
            })
        with open(self.filepath,'w',encoding='utf-8') as f:
            json.dump({'format':'ShrekSuperSlam.HitboxProject','version':1,'hitboxes':items},f,indent=2)
        self.report({'INFO'},f'Saved {len(items)} Blender hitbox authoring record(s)')
        return {'FINISHED'}


class LTIMESH_OT_HitboxImportJSON(bpy.types.Operator, ImportHelper):
    bl_idname='import_scene.ltimesh_hitboxes_json'; bl_label='Import Hitbox Project JSON'
    filename_ext='.hitboxes.json'; filter_glob: StringProperty(default='*.json',options={'HIDDEN'})
    def execute(self,context):
        arm=_hitbox_armature(context)
        if arm is None:
            self.report({'ERROR'},'Select the destination song armature'); return {'CANCELLED'}
        payload=json.load(open(self.filepath,'r',encoding='utf-8')); made=0
        for item in payload.get('hitboxes',[]):
            bone=str(item.get('bone',''))
            if not bone or arm.data.bones.get(bone) is None: continue
            obj=bpy.data.objects.new(str(item.get('name',bone+'_hitbox')),None)
            _hitbox_collection(context,arm).objects.link(obj); obj.parent=arm; obj.parent_type='BONE'; obj.parent_bone=bone
            obj['ltimesh_hitbox']=True; obj['ltimesh_hitbox_bone']=bone
            role=str(item.get('role','HURT')); shape=str(item.get('shape','CAPSULE'))
            obj.location=tuple(item.get('location',(0,0,0))); obj.rotation_euler=tuple(item.get('rotation_euler',(0,0,0)))
            radius=float(item.get('radius',0.15)); length=float(item.get('length',0.5)); size=item.get('size',(0.3,0.3,0.3))
            obj.ltimesh_hitbox_role=role if role in {x[0] for x in _HITBOX_ROLE_ITEMS} else 'HURT'
            obj.ltimesh_hitbox_shape=shape if shape in {x[0] for x in _HITBOX_SHAPE_ITEMS} else 'CAPSULE'
            obj.ltimesh_hitbox_radius=radius; obj.ltimesh_hitbox_length=length
            obj.ltimesh_hitbox_size_x=float(size[0]); obj.ltimesh_hitbox_size_y=float(size[1]); obj.ltimesh_hitbox_size_z=float(size[2])
            _update_hitbox_properties(obj,context); _set_hitbox_visible(obj,True)
            made+=1
        self.report({'INFO'},f'Imported {made} hitbox authoring record(s)')
        return {'FINISHED'}


def _active_asset_armature(context):
    obj=context.object
    for candidate in (obj,getattr(obj,'parent',None) if obj else None):
        if candidate and getattr(candidate,'type','')=='ARMATURE' and candidate.get('ltimesh_source',''):
            return candidate
    for candidate in getattr(context,'selected_objects',[]):
        if getattr(candidate,'type','')=='ARMATURE' and candidate.get('ltimesh_source',''):
            return candidate
        parent=getattr(candidate,'parent',None)
        if parent and getattr(parent,'type','')=='ARMATURE' and parent.get('ltimesh_source',''):
            return parent
    return None


def _player_db_source_for_context(context):
    obj=context.object
    candidates=list(getattr(context,'selected_objects',[]) or [])
    if obj is not None and obj not in candidates: candidates.insert(0,obj)
    for candidate in candidates:
        value=_property_from_ancestors(candidate,'ltimesh_player_db')
        if value: return str(value)
    arm=_active_asset_armature(context)
    if arm:
        value=arm.get('ltimesh_player_db','')
        if value: return str(value)
    return ''


def _remove_player_db_for_armature(arm,context):
    doomed=[]
    for obj in list(context.scene.objects):
        cur=obj
        while cur is not None and cur is not arm:
            cur=getattr(cur,'parent',None)
        if cur is arm and obj.get('ltimesh_player_db',''):
            doomed.append(obj)
    def depth(obj):
        value=0; cur=getattr(obj,'parent',None)
        while cur is not None and cur is not arm:
            value+=1; cur=getattr(cur,'parent',None)
        return value
    for obj in sorted(doomed,key=depth,reverse=True):
        try: bpy.data.objects.remove(obj,do_unlink=True)
        except Exception: pass
    for col in list(bpy.data.collections):
        if str(col.get('ltimesh_player_owner',''))==str(arm.name):
            try: bpy.data.collections.remove(col)
            except Exception: pass
    for key in ('ltimesh_player_db','ltimesh_player_region_count'):
        try:
            if key in arm: del arm[key]
        except Exception: pass


class LTIMESH_OT_ImportPlayerDB(bpy.types.Operator, ImportHelper):
    bl_idname='import_scene.ltimesh_player_db'; bl_label='Import player.db'
    bl_description='Attach a player.db stored in another folder to the selected imported character'
    filename_ext='.bin'
    filter_glob: StringProperty(default='*.bin;*.db;*.db.bin',options={'HIDDEN'})
    replace_existing: BoolProperty(name='Replace current player.db',default=True)

    @classmethod
    def poll(cls,context):
        return _active_asset_armature(context) is not None

    def execute(self,context):
        arm=_active_asset_armature(context)
        if arm is None:
            self.report({'ERROR'},'Select an imported character armature or one of its meshes')
            return {'CANCELLED'}
        try:
            info=_parse_player_db(self.filepath)
            if not info.get('regions'):
                raise RuntimeError('No Game::AttackMoveRegion records were found in this database')
            if self.replace_existing:
                _remove_player_db_for_armature(arm,context)
            src=str(arm.get('ltimesh_source','') or '')
            parent=_asset_collection_for_object(arm,context)
            result=_import_player_db_scene(arm,src,parent,context,player_path=self.filepath)
            if not result:
                raise RuntimeError('The database did not create any editable gameplay records')
        except Exception as exc:
            self.report({'ERROR'},str(exc)); return {'CANCELLED'}
        self.report({'INFO'},f"Imported {result['regions']} attack region(s) from {os.path.basename(self.filepath)}")
        return {'FINISHED'}


class LTIMESH_OT_ExportPlayerDB(bpy.types.Operator, ExportHelper):
    """Export edited existing Game::AttackMoveRegion records"""
    bl_idname='export_scene.ltimesh_player_db'; bl_label='Export Player DB'
    filename_ext='.bin'; filter_glob:StringProperty(default='*.bin;*.db',options={'HIDDEN'})
    def invoke(self,context,event):
        src=_player_db_source_for_context(context)
        if src: self.filepath=src
        return super().invoke(context,event)
    def execute(self,context):
        src=_player_db_source_for_context(context)
        if not src:
            self.report({'ERROR'},'Select a player.db region or its character armature'); return {'CANCELLED'}
        try: count,no_change=_export_player_db(src,self.filepath,context)
        except Exception as exc:
            self.report({'ERROR'},str(exc)); return {'CANCELLED'}
        self.report({'INFO'},f'Saved {count} attack regions'+(' (byte-identical)' if no_change else ''))
        return {'FINISHED'}


class LTIMESH_OT_PlayerRegionSelect(bpy.types.Operator):
    bl_idname='ltimesh.player_region_select'; bl_label='Select Attack Region'
    region_index:IntProperty(default=0)
    def execute(self,context):
        src=_player_db_source_for_context(context)
        node=next((o for o in _player_region_nodes(context,src)
                   if int(o.get('ltimesh_player_region_index',-1))==self.region_index),None)
        if not node: return {'CANCELLED'}
        for col in node.users_collection: col.hide_viewport=False
        bpy.ops.object.select_all(action='DESELECT'); node.hide_viewport=False
        try: node.hide_set(False)
        except Exception: pass
        node.select_set(True); context.view_layer.objects.active=node
        return {'FINISHED'}


class LTIMESH_OT_PlayerRegionToggle(bpy.types.Operator):
    bl_idname='ltimesh.player_region_toggle'; bl_label='Set Attack Region Visibility'
    visible:BoolProperty(name='Visible',default=True)
    def execute(self,context):
        src=_player_db_source_for_context(context)
        nodes=_player_region_nodes(context,src)
        cols={col for node in nodes for col in node.users_collection}
        if not cols:
            self.report({'WARNING'},'No imported player.db attack regions'); return {'CANCELLED'}
        for col in cols:
            col.hide_viewport=not self.visible
        for node in nodes:
            try: node.hide_viewport=not self.visible; node.hide_set(not self.visible)
            except Exception: pass
        return {'FINISHED'}


class LTIMESH_OT_ExportHavokXML(bpy.types.Operator, ExportHelper):
    """Export edited rigid bodies and supported collision shapes to havok.xml"""
    bl_idname='export_scene.ltimesh_havok_xml'; bl_label='Export Havok XML'
    filename_ext='.xml'; filter_glob: StringProperty(default='*.xml',options={'HIDDEN'})
    def invoke(self,context,event):
        src=_source_from_context(context,'havok_xml_source')
        if src and not self.filepath: self.filepath=src
        return super().invoke(context,event)
    def execute(self,context):
        src=_source_from_context(context,'havok_xml_source')
        if not os.path.isfile(src):
            self.report({'ERROR'},'Select an imported Havok body, collision shape, or level root'); return {'CANCELLED'}
        try: bodies,shapes=_export_havok_xml(src,self.filepath,context)
        except Exception as exc: self.report({'ERROR'},str(exc)); return {'CANCELLED'}
        self.report({'INFO'},f'Saved {bodies} rigid bodies and {shapes} editable shape(s)')
        return {'FINISHED'}



_HAVOK_STORAGE_MODE_ITEMS=(
    ('PRESERVE_MOPP','Automatic (rebuild MOPP when edited)',
     'Keep the original MOPP code while the triangles are unchanged; when they are edited, new MOPP code is generated'),
    ('DIRECT_MESH','Always rebuild MOPP',
     'Write the triangles and generate new MOPP code on every export'),
)

_HAVOK_BODY_ROLE_ITEMS=(
    ('STATIC_COLLISION','Collision only (fixed)',
     'A fixed rigid body used as ordinary level collision. It does not move under physics and exports with zero mass'),
    ('DYNAMIC_PHYSICS','Physics object (dynamic)',
     'A simulated rigid body. Its render mesh follows the body and its collision child is used by Havok for contacts'),
)

_HAVOK_NEW_SHAPE_ITEMS=(
    ('AUTO','Automatic','Use triangle collision for fixed bodies and a convex hull for dynamic bodies'),
    ('CONVEX','Convex hull','Build an hkConvexVerticesShape. Required for dynamic physics objects'),
    ('TRIANGLE_MESH','Triangle mesh','Build a directly referenced hkStorageMeshShape. Intended for fixed level collision'),
)


def _update_havok_body_role(self,context):
    role=str(getattr(self,'ltimesh_havok_body_role','STATIC_COLLISION') or 'STATIC_COLLISION')
    if role=='DYNAMIC_PHYSICS':
        self['havok_motion_type']='MOTION_BOX_INERTIA'
        if float(self.get('havok_mass',0.0) or 0.0)<=0.0:
            self['havok_mass']=5.0
        self['havok_deactivator_type']='DEACTIVATOR_SPATIAL'
    else:
        self['havok_motion_type']='MOTION_FIXED'
        self['havok_mass']=0.0
        self['havok_deactivator_type']='DEACTIVATOR_NEVER'


def _havok_body_role(node):
    try:
        role=str(node.ltimesh_havok_body_role or '')
    except Exception:
        role=''
    if role in {'STATIC_COLLISION','DYNAMIC_PHYSICS'}:
        return role
    motion=str(node.get('havok_motion_type','MOTION_FIXED') or 'MOTION_FIXED')
    return 'STATIC_COLLISION' if motion=='MOTION_FIXED' else 'DYNAMIC_PHYSICS'


def _safe_havok_name(text):
    text=re.sub(r'[^A-Za-z0-9_]+','_',str(text or '').strip()).strip('_')
    if not text: text='CustomCollision'
    if text[0].isdigit(): text='Custom_'+text
    return text[:96]


def _havok_root_for_source(context,src):
    roots=[o for o in context.scene.objects
           if str(o.get('havok_xml_source',''))==src and o.get('ltimesh_level_bin','')]
    if roots: return roots[0]
    node=next((o for o in context.scene.objects
               if str(o.get('havok_xml_source',''))==src and o.type=='EMPTY' and o.get('havok_body_name','')),None)
    return node.parent if node else None


def _convex_hull_geometry(vertices):
    bm=bmesh.new()
    try:
        for co in vertices: bm.verts.new(tuple(float(v) for v in co[:3]))
        bm.verts.ensure_lookup_table()
        if len(bm.verts)<4: return [],[]
        bmesh.ops.convex_hull(bm,input=list(bm.verts),use_existing_faces=False)
        bm.faces.ensure_lookup_table()
        if not bm.faces: return [],[]
        bmesh.ops.triangulate(bm,faces=list(bm.faces))
        used=[]; seen=set()
        for face in bm.faces:
            for v in face.verts:
                if v not in seen: seen.add(v); used.append(v)
        index={v:i for i,v in enumerate(used)}
        verts=[tuple(float(c) for c in v.co[:3]) for v in used]
        faces=[tuple(index[v] for v in f.verts[:3]) for f in bm.faces if len(f.verts)>=3]
        return verts,faces
    finally:
        bm.free()


def _havok_mass_properties(vertices,mass):
    mass=max(float(mass),1.0e-4)
    if not vertices:
        center=(0.0,0.0,0.0,1.0/mass)
        return center,(mass,mass,mass)
    mins=[min(float(v[i]) for v in vertices) for i in range(3)]
    maxs=[max(float(v[i]) for v in vertices) for i in range(3)]
    center=tuple((mins[i]+maxs[i])*0.5 for i in range(3))+(1.0/mass,)
    dx=max(maxs[0]-mins[0],1.0e-4); dy=max(maxs[1]-mins[1],1.0e-4); dz=max(maxs[2]-mins[2],1.0e-4)
    inertia=(mass*(dy*dy+dz*dz)/12.0,
             mass*(dx*dx+dz*dz)/12.0,
             mass*(dx*dx+dy*dy)/12.0)
    return center,inertia


def _fmt_inertia(diag):
    x,y,z=(float(v) for v in diag)
    return f'({x:.6f} 0.000000 0.000000)(0.000000 {y:.6f} 0.000000)(0.000000 0.000000 {z:.6f})'


def _havok_source_from_context(context):
    return _source_from_context(context,'havok_xml_source')


def _havok_body_nodes(context,src=''):
    src=src or _havok_source_from_context(context)
    nodes=[]
    for obj in context.scene.objects:
        if obj.type!='EMPTY' or not obj.get('havok_body_name',''):
            continue
        if src and str(obj.get('havok_xml_source',''))!=src:
            continue
        nodes.append(obj)
    return sorted(nodes,key=lambda o:str(o.get('havok_body_name',o.name)).casefold())


def _havok_children(node,kind='ALL'):
    children=list(node.children)
    collision=[o for o in children if o.type=='MESH' and o.get('havok_shape_class','')]
    render=[o for o in children if o not in collision]
    if kind=='BODY': return [node]
    if kind=='COLLISION': return collision
    if kind=='RENDER': return render
    return [node]+collision+render


def _objects_hidden(objects):
    objects=list(objects)
    return bool(objects) and all(bool(getattr(o,'hide_viewport',False)) for o in objects)


def _set_hidden(objects,hidden):
    for obj in objects:
        obj.hide_viewport=bool(hidden)
        try: obj.hide_set(bool(hidden))
        except Exception: pass


def _havok_collection(context,src,kind):
    for col in bpy.data.collections:
        if str(col.get('havok_xml_source',''))==src and str(col.get('ltimesh_havok_kind',''))==kind:
            return col
    return None


class LTIMESH_OT_HavokToggleVisibility(bpy.types.Operator):
    bl_idname='ltimesh.havok_toggle_visibility'; bl_label='Toggle Havok Visibility'
    body_name: StringProperty(default='')
    target: EnumProperty(items=(('ALL','All',''),('BODY','Body node',''),
                               ('COLLISION','Collision',''),('RENDER','Render mesh','')),
                         default='ALL')
    global_scope: BoolProperty(default=False)

    def execute(self,context):
        src=_havok_source_from_context(context)
        nodes=_havok_body_nodes(context,src)
        if not self.global_scope:
            nodes=[n for n in nodes if str(n.get('havok_body_name',''))==self.body_name]
        targets=[]
        for node in nodes: targets.extend(_havok_children(node,self.target))
        if not targets:
            self.report({'WARNING'},'No matching Havok objects')
            return {'CANCELLED'}
        hide=not _objects_hidden(targets)
        _set_hidden(targets,hide)
        return {'FINISHED'}


class LTIMESH_OT_HavokToggleCollection(bpy.types.Operator):
    bl_idname='ltimesh.havok_toggle_collection'; bl_label='Toggle Havok Collection'
    kind: EnumProperty(items=(('BODIES','Bodies',''),('COLLISION','Collision',''),('RENDER','Render','')))

    def execute(self,context):
        src=_havok_source_from_context(context)
        col=_havok_collection(context,src,self.kind)
        if not col:
            self.report({'WARNING'},f'No {self.kind.lower()} collection for this Havok XML')
            return {'CANCELLED'}
        col.hide_viewport=not bool(col.hide_viewport)
        return {'FINISHED'}


class LTIMESH_OT_HavokSelectBody(bpy.types.Operator):
    bl_idname='ltimesh.havok_select_body'; bl_label='Select Havok Body'
    body_name: StringProperty(default='')

    def execute(self,context):
        src=_havok_source_from_context(context)
        node=next((n for n in _havok_body_nodes(context,src)
                   if str(n.get('havok_body_name',''))==self.body_name),None)
        if not node: return {'CANCELLED'}
        bpy.ops.object.select_all(action='DESELECT')
        node.hide_viewport=False
        try: node.hide_set(False)
        except Exception: pass
        node.select_set(True); context.view_layer.objects.active=node
        return {'FINISHED'}


class LTIMESH_OT_HavokEnableDirectMesh(bpy.types.Operator):
    bl_idname='ltimesh.havok_enable_direct_mesh'; bl_label='Enable Editable Triangle Collision'

    def execute(self,context):
        obj=context.object
        if not obj or obj.type!='MESH' or str(obj.get('havok_shape_class',''))!='hkStorageMeshShape':
            self.report({'ERROR'},'Select an hkStorageMeshShape collision object')
            return {'CANCELLED'}
        obj.ltimesh_havok_storage_mode='DIRECT_MESH'
        obj.hide_viewport=False
        self.report({'INFO'},'Triangle collision editing enabled; export regenerates its MOPP code')
        return {'FINISHED'}


class LTIMESH_OT_HavokReplaceCollisionFromMesh(bpy.types.Operator):
    bl_idname='ltimesh.havok_replace_collision_from_mesh'; bl_label='Replace Collision From Selected Mesh'
    bl_description='Copy another selected mesh into the active Havok collision object in collision-local coordinates'

    def execute(self,context):
        dst=context.object
        sources=[o for o in context.selected_objects if o is not dst and o.type=='MESH']
        if not dst or dst.type!='MESH' or not dst.get('havok_shape_class',''):
            self.report({'ERROR'},'Make the Havok collision mesh the active object')
            return {'CANCELLED'}
        if len(sources)!=1:
            self.report({'ERROR'},'Select exactly one source mesh plus the active Havok collision mesh')
            return {'CANCELLED'}
        src=sources[0]
        try: src.update_from_editmode()
        except Exception: pass
        rel=dst.matrix_world.inverted() @ src.matrix_world
        verts=[tuple(rel @ v.co) for v in src.data.vertices]
        if str(dst.get('havok_shape_class',''))=='hkConvexVerticesShape' and len(verts)>96:
            self.report({'ERROR'},'Convex collision source has more than 96 vertices. Decimate it first or use an hkStorageMeshShape direct mesh.')
            return {'CANCELLED'}
        faces=[]
        for poly in src.data.polygons:
            ids=list(poly.vertices)
            for k in range(1,len(ids)-1):
                tri=(ids[0],ids[k],ids[k+1])
                if len(set(tri))==3: faces.append(tri)
        if len(verts)<3 or not faces:
            self.report({'ERROR'},'Source mesh has no usable triangles')
            return {'CANCELLED'}
        new_mesh=bpy.data.meshes.new(dst.data.name+'_edited')
        new_mesh.from_pydata(verts,[],faces); new_mesh.update()
        old=dst.data; dst.data=new_mesh
        if old.users==0: bpy.data.meshes.remove(old)
        if str(dst.get('havok_shape_class',''))=='hkStorageMeshShape':
            dst.ltimesh_havok_storage_mode='DIRECT_MESH'
        self.report({'INFO'},f'Replaced collision with {len(verts)} vertices and {len(faces)} triangles')
        return {'FINISHED'}


class LTIMESH_OT_HavokCreateCollisionFromMesh(bpy.types.Operator):
    bl_idname='ltimesh.havok_create_from_mesh'; bl_label='Create Custom Collision / Physics'
    bl_description='Create a new Havok rigid body and collision child from the active Blender mesh'
    bl_options={'REGISTER','UNDO'}

    body_name: StringProperty(name='Havok name',default='CustomCollision')
    body_role: EnumProperty(name='Use as',items=_HAVOK_BODY_ROLE_ITEMS,default='STATIC_COLLISION')
    shape_mode: EnumProperty(name='Collision shape',items=_HAVOK_NEW_SHAPE_ITEMS,default='AUTO')
    mass: FloatProperty(name='Mass',default=5.0,min=0.001,soft_max=1000.0)
    collision_filter: IntProperty(name='Collision filter',default=0,min=0)
    attach_render: BoolProperty(name='Attach selected render mesh to body',default=True,
        description='Parent the selected visual mesh to the new rigid body so dynamic physics moves the visible model')

    def invoke(self,context,event):
        obj=context.object
        if obj and obj.type=='MESH': self.body_name=_safe_havok_name(obj.name)
        return context.window_manager.invoke_props_dialog(self,width=460)

    def draw(self,context):
        layout=self.layout
        layout.prop(self,'body_name'); layout.prop(self,'body_role'); layout.prop(self,'shape_mode')
        if self.body_role=='DYNAMIC_PHYSICS':
            layout.prop(self,'mass')
            layout.label(text='Dynamic bodies use convex collision; triangle meshes are fixed collision only.',icon='INFO')
        layout.prop(self,'collision_filter'); layout.prop(self,'attach_render')

    def execute(self,context):
        source=context.object
        if not source or source.type!='MESH' or source.get('havok_shape_class',''):
            self.report({'ERROR'},'Make a normal render mesh the active object')
            return {'CANCELLED'}
        src=_havok_source_from_context(context)
        if not src or not os.path.isfile(src):
            self.report({'ERROR'},'No imported havok.xml is active in this level')
            return {'CANCELLED'}
        root=_havok_root_for_source(context,src)
        body_col=_havok_collection(context,src,'BODIES')
        collision_col=_havok_collection(context,src,'COLLISION')
        render_col=_havok_collection(context,src,'RENDER')
        if not root or not body_col or not collision_col:
            self.report({'ERROR'},'Import the level and havok.xml before creating custom collision')
            return {'CANCELLED'}

        try: parsed=_parse_havok_xml(src)
        except Exception as exc:
            self.report({'ERROR'},f'Could not read havok.xml: {exc}'); return {'CANCELLED'}
        used=set(parsed['objects'])
        used.update(str(o.get('havok_body_name','')) for o in context.scene.objects if o.get('havok_body_name',''))
        base=_safe_havok_name(self.body_name or source.name); name=base; n=2
        while name in used or name+'_SHAPE' in used:
            name=f'{base}_{n:02d}'; n+=1
        shape_name=name+'_SHAPE'

        try: source.update_from_editmode()
        except Exception: pass
        rel_to_root=root.matrix_world.inverted() @ source.matrix_world
        loc,rot,_scale=rel_to_root.decompose()
        body_basis=Matrix.Translation(loc) @ rot.to_matrix().to_4x4()
        body_world=root.matrix_world @ body_basis
        to_body=body_world.inverted() @ source.matrix_world
        vertices=[tuple(to_body @ v.co) for v in source.data.vertices]
        faces=[]
        for poly in source.data.polygons:
            ids=list(poly.vertices)
            for k in range(1,len(ids)-1):
                tri=(ids[0],ids[k],ids[k+1])
                if len(set(tri))==3: faces.append(tri)
        if len(vertices)<3 or not faces:
            self.report({'ERROR'},'Selected mesh has no usable triangles')
            return {'CANCELLED'}

        mode=self.shape_mode
        if mode=='AUTO': mode='CONVEX' if self.body_role=='DYNAMIC_PHYSICS' else 'TRIANGLE_MESH'
        if self.body_role=='DYNAMIC_PHYSICS' and mode=='TRIANGLE_MESH':
            self.report({'ERROR'},'Dynamic physics objects require Convex Hull collision')
            return {'CANCELLED'}
        if mode=='CONVEX':
            vertices,faces=_convex_hull_geometry(vertices)
            if len(vertices)<4 or not faces:
                self.report({'ERROR'},'Could not build a valid convex hull from the selected mesh')
                return {'CANCELLED'}
            if len(vertices)>96:
                self.report({'ERROR'},f'Convex hull has {len(vertices)} vertices. Decimate the source to 96 hull vertices or fewer.')
                return {'CANCELLED'}
            shape_class='hkConvexVerticesShape'
        else:
            shape_class='hkStorageMeshShape'

        node=bpy.data.objects.new('HK_'+name,None); body_col.objects.link(node)
        node.parent=root; node.matrix_parent_inverse.identity(); node.matrix_basis=body_basis
        node.scale=(1.0,1.0,1.0); node.empty_display_type='SPHERE' if self.body_role=='DYNAMIC_PHYSICS' else 'CUBE'
        node.empty_display_size=0.12
        node['havok_xml_source']=src; node['havok_body_name']=name; node['havok_shape_name']=shape_name
        node['havok_shape_reference']=shape_name; node['havok_shape_class']=shape_class; node['havok_is_custom']=True
        node['havok_collision_filter']=int(self.collision_filter); node['havok_mass']=float(self.mass)
        node['havok_friction']=0.3; node['havok_restitution']=0.3
        node['havok_linear_damping']=0.0; node['havok_angular_damping']=0.05 if self.body_role=='DYNAMIC_PHYSICS' else 0.0
        node.ltimesh_havok_body_role=self.body_role

        mesh=bpy.data.meshes.new('COL_'+name); mesh.from_pydata(vertices,[],faces); mesh.update()
        shape=bpy.data.objects.new('COL_'+name,mesh); collision_col.objects.link(shape)
        shape.parent=node; shape.matrix_parent_inverse.identity(); shape.location=(0,0,0); shape.rotation_mode='QUATERNION'
        shape.rotation_quaternion=(1,0,0,0); shape.scale=(1,1,1); shape.display_type='WIRE'; shape.hide_render=True
        try: shape.show_in_front=True
        except Exception: pass
        shape['havok_xml_source']=src; shape['havok_body_name']=name; shape['havok_shape_name']=shape_name
        shape['havok_shape_reference']=shape_name; shape['havok_shape_class']=shape_class; shape['havok_wrapper_class']=''
        shape['havok_radius']=0.05; shape['havok_geometry_hash']=_havok_geometry_hash(vertices,faces); shape['havok_is_custom']=True
        if shape_class=='hkStorageMeshShape': shape.ltimesh_havok_storage_mode='DIRECT_MESH'

        if self.attach_render:
            world=source.matrix_world.copy()
            if render_col: _move_to_collection(source,render_col)
            source.parent=node; source.matrix_world=world
            source['ltimesh_havok_body']=name
            node['havok_render_count']=int(node.get('havok_render_count',0))+1

        bpy.ops.object.select_all(action='DESELECT'); shape.select_set(True); context.view_layer.objects.active=shape
        self.report({'INFO'},f'Created {name}: {"dynamic physics" if self.body_role=="DYNAMIC_PHYSICS" else "fixed collision"} with {len(vertices)} collision vertices')
        return {'FINISHED'}


class LTIMESH_OT_HavokSelectPart(bpy.types.Operator):
    bl_idname='ltimesh.havok_select_part'; bl_label='Select Havok Part'
    target: EnumProperty(items=(('COLLISION','Collision child',''),('RENDER','Render mesh','')),default='COLLISION')

    def execute(self,context):
        body,_shape=_active_havok_parts(context.object)
        if not body:
            self.report({'ERROR'},'Select a Havok body or one of its children'); return {'CANCELLED'}
        objs=_havok_children(body,self.target)
        if not objs:
            self.report({'WARNING'},f'Body has no {self.target.lower()} object'); return {'CANCELLED'}
        bpy.ops.object.select_all(action='DESELECT')
        for obj in objs:
            obj.hide_viewport=False
            try: obj.hide_set(False)
            except Exception: pass
            obj.select_set(True)
        context.view_layer.objects.active=objs[0]
        return {'FINISHED'}


class LTIMESH_OT_TextureBrowser(bpy.types.Operator):
    bl_idname='ltimesh.texture_browser'; bl_label='TexPack Texture Browser'

    def invoke(self,context,event):
        return context.window_manager.invoke_popup(self,width=900)

    def execute(self,context):
        return {'FINISHED'}

    def draw(self,context):
        _draw_texture_browser(self.layout,context,show_actions=True)

def _texpack_from_context(context):
    objs=list(context.selected_objects)
    if context.object and context.object not in objs:
        objs.append(context.object)
    for o in objs:
        s=_property_from_ancestors(o,'ltimesh_source')
        if s:
            p=_companion_texpack_path(str(s),must_exist=True)
            if p:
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
            self.report({'ERROR'},"Select an imported LTIM object with its matching .texpack beside it")
            return {'CANCELLED'}
        try:
            _endian,_header,entries=_read_texpack(texpack)
            os.makedirs(self.directory,exist_ok=True)
            for t in entries:
                data=t['data']
                manifest=_texture_animation_manifest(data)
                ext='.anim.txt' if manifest else _texture_data_extension(data)
                with open(os.path.join(self.directory,t['name']+ext),'wb') as f:
                    f.write(data)
        except Exception as e:
            self.report({'ERROR'},str(e)); return {'CANCELLED'}
        self.report({'INFO'},f"Extracted {len(entries)} texture(s)")
        return {'FINISHED'}

def _validate_texpack_entry_name(name,label='Texture name'):
    """Validate one exact KPXT entry name without silently changing it."""
    name=str(name or '').strip()
    if not name:
        raise ValueError(f'{label} is empty')
    if '/' in name or '\\' in name:
        raise ValueError(f"{label} '{name}' must not contain a path separator")
    if any(ord(ch)<32 or ord(ch)>126 for ch in name):
        raise ValueError(f"{label} '{name}' must use printable ASCII characters")
    encoded=name.encode('ascii')
    if len(encoded)>27:
        raise ValueError(
            f"{label} '{name}' is {len(encoded)} bytes. TexPack names are limited to 27 bytes")
    return name


def _texpack_entry_name_from_filename(path):
    """Use the complete source file stem as the default TexPack name."""
    filename=os.path.basename(str(path or ''))
    name=os.path.splitext(filename)[0].strip()
    return _validate_texpack_entry_name(name,f"File name '{filename}'")


def _natural_path_key(path):
    return [int(part) if part.isdigit() else part.casefold()
            for part in re.split(r'(\d+)',os.path.basename(str(path)))]


def _parse_custom_texture_names(text):
    # New lines are the clearest mapping for bulk imports, while comma and
    # semicolon remain convenient for short lists.
    return [part.strip() for part in re.split(r'[\r\n;,]+',str(text or '')) if part.strip()]


def _resolve_texpack_import_names(paths,name_mode='FILE',custom_names='',prefix='texture',
                                  first_index=1,padding=0,natural_sort=True):
    """Return ordered ``(path, exact_entry_name)`` pairs for a bulk import."""
    clean=[]
    seen_paths=set()
    for path in paths:
        path=os.path.abspath(str(path or ''))
        key=os.path.normcase(path)
        if path and os.path.isfile(path) and key not in seen_paths:
            clean.append(path); seen_paths.add(key)
    if not clean:
        raise ValueError('Select one or more texture files')
    if natural_sort:
        clean.sort(key=_natural_path_key)

    mode=str(name_mode or 'FILE').upper()
    if mode=='FILE':
        names=[_texpack_entry_name_from_filename(path) for path in clean]
    elif mode=='CUSTOM':
        names=_parse_custom_texture_names(custom_names)
        if len(names)!=len(clean):
            raise ValueError(
                f'Custom names: enter exactly {len(clean)} name(s), one for each selected file; '
                f'{len(names)} were provided')
        names=[_validate_texpack_entry_name(name,f'Custom name {index+1}')
               for index,name in enumerate(names)]
    elif mode=='PREFIX':
        prefix=_validate_texpack_entry_name(prefix,'Custom prefix')
        names=[]
        for offset in range(len(clean)):
            number=str(int(first_index)+offset)
            if int(padding)>0:
                number=number.zfill(int(padding))
            names.append(_validate_texpack_entry_name(prefix+number,f'Generated name {offset+1}'))
    else:
        raise ValueError(f'Unknown texture naming mode: {name_mode}')

    used={}
    for path,name in zip(clean,names):
        folded=name.casefold()
        if folded in used:
            raise ValueError(
                f"'{os.path.basename(used[folded])}' and '{os.path.basename(path)}' "
                f"both map to TexPack name '{name}'")
        used[folded]=path
    return list(zip(clean,names))


def _validate_imported_texture_file(path,data):
    """Reject obvious wrong files before they are embedded in a TexPack."""
    ext=os.path.splitext(str(path))[1].casefold()
    allowed={'.dds','.png','.tga','.bmp','.jpg','.jpeg','.tm2','.gct'}
    if ext not in allowed:
        raise ValueError(f"Unsupported texture file: {os.path.basename(path)}")
    checks={
        '.dds': data[:4]==b'DDS ',
        '.png': data[:8]==b'\x89PNG\r\n\x1a\n',
        '.bmp': data[:2]==b'BM',
        '.jpg': data[:2]==b'\xff\xd8',
        '.jpeg': data[:2]==b'\xff\xd8',
        '.tm2': data[:4]==b'TIM2',
        '.gct': data[:4]==b'GCNT',
    }
    if ext in checks and not checks[ext]:
        raise ValueError(f"{os.path.basename(path)} does not contain valid {ext[1:].upper()} data")
    if ext=='.tga':
        valid=(len(data)>=18 and data[2] in (1,2,3,9,10,11) and
               int.from_bytes(data[12:14],'little')>0 and
               int.from_bytes(data[14:16],'little')>0 and data[16] in (8,16,24,32))
        if not valid:
            raise ValueError(f"{os.path.basename(path)} does not contain valid TGA data")


def _texpack_add_replace_files(texpack,paths,overwrite_existing=True,names=None):
    """Add/replace several files and write the TexPack only once."""
    clean=[]
    for path in paths:
        path=os.path.abspath(str(path or ''))
        if path and os.path.isfile(path):
            clean.append(path)
    if not clean:
        raise ValueError('Select one or more texture files')
    if names is None:
        names=[_texpack_entry_name_from_filename(path) for path in clean]
    if len(names)!=len(clean):
        raise ValueError('The number of TexPack names must match the number of files')

    prepared=[]; selected_names={}
    for path,raw_name in zip(clean,names):
        name=_validate_texpack_entry_name(raw_name,'Texture name')
        folded=name.casefold()
        if folded in selected_names:
            raise ValueError(
                f"Selected files '{os.path.basename(selected_names[folded])}' and "
                f"'{os.path.basename(path)}' both use TexPack name '{name}'")
        data=Path(path).read_bytes()
        _validate_imported_texture_file(path,data)
        selected_names[folded]=path
        prepared.append((name,data,path))

    endian,header,entries=_read_texpack(texpack)
    by_name={str(t.get('name','')).casefold():t for t in entries}
    added=0; replaced=0; skipped=0; imported=[]; mapping=[]
    for name,data,path in prepared:
        folded=name.casefold(); rec=by_name.get(folded)
        if rec is not None and not overwrite_existing:
            skipped+=1
            continue
        if rec is None:
            rec={'name':name}; entries.append(rec); by_name[folded]=rec; added+=1
        else:
            replaced+=1
        rec.update({'name':name,'hash':_engine_hash(name),'data':data,'size':len(data)})
        imported.append(name); mapping.append((os.path.basename(path),name))

    if imported:
        _backup_texpack_once(texpack)
        _write_texpack(texpack,endian,header,entries)
    return {'added':added,'replaced':replaced,'skipped':skipped,
            'imported':imported,'mapping':mapping,'selected':len(prepared),
            'entry_count':len(entries)}


class LTIMESH_OT_TexpackAddReplace(bpy.types.Operator):
    bl_idname='ltimesh.texpack_add_replace'; bl_label='Add Multiple Textures'
    bl_description=(
        'Add or replace any number of texture files. Use the file names, enter '
        'an exact custom name list, or generate numbered custom names')
    directory:StringProperty(subtype='DIR_PATH')
    files:CollectionProperty(type=bpy.types.OperatorFileListElement)
    filepath:StringProperty(subtype='FILE_PATH')
    filter_glob:StringProperty(
        default='*.dds;*.png;*.tga;*.bmp;*.jpg;*.jpeg;*.tm2;*.gct',options={'HIDDEN'})
    overwrite_existing:BoolProperty(
        name='Replace matching names',default=True,
        description='Replace an existing TexPack entry if the chosen name already exists')
    natural_sort:BoolProperty(
        name='Natural-sort selected files',default=True,
        description='Sort 1, 2, 10 correctly before applying custom names')
    name_mode:EnumProperty(name='TexPack names',items=(
        ('FILE','Use file names','Use every selected file name without its extension'),
        ('CUSTOM','Exact custom list','Enter one custom TexPack name per selected file'),
        ('PREFIX','Numbered custom names','Generate names from a custom prefix and number')),
        default='FILE')
    custom_names:StringProperty(
        name='Custom names',default='',
        description='One name per file, separated by new lines, commas, or semicolons')
    name_prefix:StringProperty(name='Custom prefix',default='texture')
    first_index:IntProperty(name='First number',default=1)
    number_padding:IntProperty(name='Number padding',default=0,min=0,max=8)

    def draw(self,context):
        layout=self.layout
        layout.label(text='Select as many files as needed with Shift/Ctrl.',icon='INFO')
        layout.prop(self,'name_mode',expand=True)
        if self.name_mode=='CUSTOM':
            layout.prop(self,'custom_names')
            layout.label(text='Names map to the naturally sorted selected files.',icon='SORTALPHA')
        elif self.name_mode=='PREFIX':
            layout.prop(self,'name_prefix')
            row=layout.row(align=True); row.prop(self,'first_index'); row.prop(self,'number_padding')
        layout.prop(self,'natural_sort')
        layout.prop(self,'overwrite_existing')

    def invoke(self,context,event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self,context):
        texpack=_texpack_from_context(context)
        if not texpack:
            self.report({'ERROR'},'Select an imported LTIM object with its matching .texpack')
            return {'CANCELLED'}
        paths=[]
        if len(self.files)>0:
            paths=[os.path.join(self.directory,item.name) for item in self.files]
        elif self.filepath:
            paths=[self.filepath]
        try:
            pairs=_resolve_texpack_import_names(
                paths,self.name_mode,self.custom_names,self.name_prefix,
                self.first_index,self.number_padding,self.natural_sort)
            result=_texpack_add_replace_files(
                texpack,[path for path,_name in pairs],self.overwrite_existing,
                [name for _path,name in pairs])
            rebuilt=_refresh_texpack_materials(texpack) if result['imported'] else 0
        except Exception as exc:
            self.report({'ERROR'},str(exc)); return {'CANCELLED'}
        if not result['imported']:
            self.report({'WARNING'},f"No textures changed; skipped {result['skipped']} existing file(s)")
            return {'FINISHED'}
        self.report(
            {'INFO'},
            f"Imported {len(result['imported'])} texture(s): {result['added']} added, "
            f"{result['replaced']} replaced; rebuilt {rebuilt} material(s)")
        return {'FINISHED'}


class LTIMESH_OT_TexpackAddAnimation(bpy.types.Operator):
    bl_idname='ltimesh.texpack_add_animation'; bl_label='Import Animated Texture Frames'
    bl_description='Import multiple DDS frames with file names or exact custom frame names, then create a manifest'
    directory:StringProperty(subtype='DIR_PATH')
    files:CollectionProperty(type=bpy.types.OperatorFileListElement)
    manifest_name:StringProperty(name='Animation name',default='textureanim')
    natural_sort:BoolProperty(name='Natural-sort selected files',default=True)
    frame_name_mode:EnumProperty(name='Frame names',items=(
        ('FILE','Use file names','Use the selected DDS file names'),
        ('CUSTOM','Exact custom list','Enter one exact frame name per file'),
        ('PREFIX','Numbered custom names','Generate names from a custom prefix and number')),
        default='FILE')
    frame_custom_names:StringProperty(
        name='Custom frame names',default='',
        description='One name per selected frame, separated by new lines, commas, or semicolons')
    frame_prefix:StringProperty(name='Frame prefix',default='frame')
    first_frame:IntProperty(name='First number',default=1)
    number_padding:IntProperty(name='Number padding',default=0,min=0,max=8)

    def invoke(self,context,event):
        mat=getattr(context.object,'active_material',None) if context.object else None
        if mat:
            candidate=str(mat.get('ltimesh_texture_animation_manifest','') or '')
            if candidate: self.manifest_name=candidate
        context.window_manager.fileselect_add(self); return {'RUNNING_MODAL'}

    def draw(self,context):
        layout=self.layout
        layout.prop(self,'manifest_name')
        layout.label(text='Select two or more DDS files with Shift/Ctrl.',icon='INFO')
        layout.prop(self,'frame_name_mode',expand=True)
        if self.frame_name_mode=='CUSTOM':
            layout.prop(self,'frame_custom_names')
        elif self.frame_name_mode=='PREFIX':
            layout.prop(self,'frame_prefix')
            row=layout.row(align=True); row.prop(self,'first_frame'); row.prop(self,'number_padding')
        layout.prop(self,'natural_sort')

    def execute(self,context):
        texpack=_texpack_from_context(context)
        if not texpack:
            self.report({'ERROR'},'Select an imported LTIM object with its matching .texpack'); return {'CANCELLED'}
        try:
            name=_validate_texpack_entry_name(self.manifest_name,'Animation name')
            paths=[os.path.join(self.directory,item.name) for item in self.files]
            pairs=_resolve_texpack_import_names(
                paths,self.frame_name_mode,self.frame_custom_names,self.frame_prefix,
                self.first_frame,self.number_padding,self.natural_sort)
            if len(pairs)<2:
                raise ValueError('An animated texture requires at least two selected frames')
            frames=[]
            for path,frame_name in pairs:
                data=Path(path).read_bytes()
                if data[:4]!=b'DDS ':
                    raise ValueError(f'{os.path.basename(path)} is not a DDS frame')
                frames.append((frame_name,data))
            if name.casefold() in {frame_name.casefold() for frame_name,_data in frames}:
                raise ValueError('Animation name must not match a frame texture name')
            endian,header,entries=_read_texpack(texpack)
            by_name={str(entry.get('name','')).casefold():entry for entry in entries}
            for frame_name,data in frames:
                rec=by_name.get(frame_name.casefold())
                if rec is None:
                    rec={'name':frame_name}; entries.append(rec); by_name[frame_name.casefold()]=rec
                rec.update({'name':frame_name,'hash':_engine_hash(frame_name),'data':data,'size':len(data)})
            manifest=('\r\n'.join(frame_name+'.tga' for frame_name,_data in frames)+'\r\n').encode('ascii')
            rec=by_name.get(name.casefold())
            if rec is None:
                rec={'name':name}; entries.append(rec)
            rec.update({'name':name,'hash':_engine_hash(name),'data':manifest,'size':len(manifest)})
            _backup_texpack_once(texpack)
            _write_texpack(texpack,endian,header,entries)
            rebuilt=_refresh_texpack_materials(texpack)
        except Exception as exc:
            self.report({'ERROR'},str(exc)); return {'CANCELLED'}
        self.report({'INFO'},f"Saved animated texture '{name}' with {len(frames)} custom-named frame(s); rebuilt {rebuilt} material(s)")
        return {'FINISHED'}


def _backup_texpack_once(texpack):
    backup=texpack+'.bak'
    if not os.path.exists(backup):
        shutil.copy2(texpack,backup)
    return backup


def _rename_texpack_entry(texpack,old_name,new_name):
    """Rename one TexPack entry and repair animation manifests that reference it."""
    old_name=str(old_name or '').strip()
    new_name=_validate_texpack_entry_name(new_name,'New texture name')
    if not old_name:
        raise ValueError('Original texture name is empty')
    endian,header,entries=_read_texpack(texpack)
    old_fold=old_name.casefold(); new_fold=new_name.casefold()
    target=next((entry for entry in entries if str(entry.get('name','')).casefold()==old_fold),None)
    if target is None:
        raise ValueError(f"Texture '{old_name}' was not found")
    collision=next((entry for entry in entries
                    if entry is not target and str(entry.get('name','')).casefold()==new_fold),None)
    if collision is not None:
        raise ValueError(f"Texture '{new_name}' already exists")
    if str(target.get('name',''))==new_name:
        return {'renamed':False,'updated_manifests':0,'entry_count':len(entries)}

    target.update({'name':new_name,'hash':_engine_hash(new_name)})
    updated=0
    for entry in entries:
        frames=_texture_animation_manifest(entry.get('data',b''))
        if not frames:
            continue
        changed=False; repaired=[]
        for frame in frames:
            base=os.path.splitext(os.path.basename(frame))[0]
            if base.casefold()==old_fold:
                ext=os.path.splitext(os.path.basename(frame))[1] or '.tga'
                repaired.append(new_name+ext); changed=True
            else:
                repaired.append(frame)
        if changed:
            data=('\r\n'.join(repaired)+'\r\n').encode('ascii')
            entry.update({'data':data,'size':len(data)})
            updated+=1
    _backup_texpack_once(texpack)
    _write_texpack(texpack,endian,header,entries)
    return {'renamed':True,'updated_manifests':updated,'entry_count':len(entries)}


def _update_blender_texture_name_references(texpack,old_name,new_name):
    """Keep current Blender materials aligned with a TexPack rename."""
    old_fold=str(old_name).casefold(); target=os.path.normcase(os.path.abspath(texpack))
    changed=0
    for mat in list(getattr(bpy.data,'materials',[])):
        source=str(mat.get('ltimesh_texpack_source','') or '')
        if not source or os.path.normcase(os.path.abspath(source))!=target:
            continue
        local=False
        for slot in range(_TEX_SLOT_COUNT):
            key=f'ltimesh_tex_{slot}'
            if str(mat.get(key,'') or '').casefold()==old_fold:
                mat[key]=new_name; local=True
        if str(mat.get('ltimesh_texture_animation_manifest','') or '').casefold()==old_fold:
            mat['ltimesh_texture_animation_manifest']=new_name; local=True
        if local: changed+=1
    return changed


class LTIMESH_OT_TexpackRename(bpy.types.Operator):
    bl_idname='ltimesh.texpack_rename'; bl_label='Rename TexPack Texture'
    bl_description='Give this texture an exact custom TexPack name and update animation references'
    old_name:StringProperty(name='Current name',default='')
    new_name:StringProperty(name='New custom name',default='')

    def invoke(self,context,event):
        if not self.new_name:
            self.new_name=self.old_name
        return context.window_manager.invoke_props_dialog(self,width=500)

    def draw(self,context):
        layout=self.layout
        layout.label(text=f"Current: {self.old_name}",icon='IMAGE_DATA')
        layout.prop(self,'new_name')
        layout.label(text='Maximum 27 printable ASCII characters.',icon='INFO')

    def execute(self,context):
        texpack=_texpack_from_context(context)
        if not texpack:
            self.report({'ERROR'},'Select an imported LTIM asset'); return {'CANCELLED'}
        try:
            result=_rename_texpack_entry(texpack,self.old_name,self.new_name)
            material_count=_update_blender_texture_name_references(texpack,self.old_name,self.new_name)
            rebuilt=_refresh_texpack_materials(texpack)
        except Exception as exc:
            self.report({'ERROR'},str(exc)); return {'CANCELLED'}
        if not result['renamed']:
            self.report({'INFO'},'Texture name was not changed'); return {'FINISHED'}
        self.report({'INFO'},
                    f"Renamed '{self.old_name}' to '{self.new_name}'; updated "
                    f"{result['updated_manifests']} animation manifest(s), "
                    f"{material_count} material slot set(s), rebuilt {rebuilt} material(s)")
        return {'FINISHED'}


class LTIMESH_OT_TexpackDelete(bpy.types.Operator):
    bl_idname='ltimesh.texpack_delete'; bl_label='Delete TexPack Texture'
    bl_description='Delete one texture or animation manifest and update manifests that reference it'
    texture_name:StringProperty(name='Texture name',default='')
    update_manifests:BoolProperty(name='Remove frame from animations that use it',default=True)
    delete_manifest_frames:BoolProperty(name='Also delete frames listed by this animation',default=False)
    def invoke(self,context,event):
        return context.window_manager.invoke_props_dialog(self,width=520)
    def draw(self,context):
        layout=self.layout
        layout.label(text=f"Delete: {self.texture_name or '<none>'}",icon='TRASH')
        layout.prop(self,'update_manifests')
        layout.prop(self,'delete_manifest_frames')
        layout.label(text='A .bak copy is created before the first TexPack change.',icon='INFO')
    def execute(self,context):
        texpack=_texpack_from_context(context); target=self.texture_name.strip().casefold()
        if not texpack or not target:
            self.report({'ERROR'},'Select an imported asset and a texture'); return {'CANCELLED'}
        try:
            endian,header,entries=_read_texpack(texpack)
            match=next((e for e in entries if str(e.get('name','')).casefold()==target),None)
            if match is None: raise ValueError(f"Texture '{self.texture_name}' was not found")
            manifest_frames=_texture_animation_manifest(match.get('data',b''))
            delete_names={target}
            if manifest_frames and self.delete_manifest_frames:
                delete_names.update(os.path.splitext(os.path.basename(n))[0].casefold() for n in manifest_frames)
            changed_manifests=[]; removed_manifests=[]
            for entry in list(entries):
                if entry is match or str(entry.get('name','')).casefold() in delete_names:
                    continue
                frames=_texture_animation_manifest(entry.get('data',b''))
                if not frames: continue
                kept=[n for n in frames if os.path.splitext(os.path.basename(n))[0].casefold() not in delete_names]
                if len(kept)!=len(frames):
                    if not self.update_manifests:
                        raise ValueError(f"{self.texture_name} is used by animation {entry.get('name','')}; enable manifest updating")
                    if len(kept)<2:
                        removed_manifests.append(str(entry.get('name','')))
                        delete_names.add(str(entry.get('name','')).casefold())
                    else:
                        data=('\r\n'.join(kept)+'\r\n').encode('ascii')
                        entry.update({'data':data,'size':len(data)})
                        changed_manifests.append(str(entry.get('name','')))
            kept_entries=[e for e in entries if str(e.get('name','')).casefold() not in delete_names]
            _backup_texpack_once(texpack)
            _write_texpack(texpack,endian,header,kept_entries)
            rebuilt=_refresh_texpack_materials(texpack)
        except Exception as exc:
            self.report({'ERROR'},str(exc)); return {'CANCELLED'}
        extra=''
        if changed_manifests: extra+=f'; updated {len(changed_manifests)} animation(s)'
        if removed_manifests: extra+=f'; removed {len(removed_manifests)} invalid animation(s)'
        self.report({'INFO'},f"Deleted {len(entries)-len(kept_entries)} TexPack entry/entries; rebuilt {rebuilt} material(s){extra}")
        return {'FINISHED'}


class LTIMESH_OT_TexpackCreateAnimation(bpy.types.Operator):
    bl_idname='ltimesh.texpack_create_animation'; bl_label='Create Animation From Existing Textures'
    bl_description='Create/replace an animation manifest using frame textures already inside the TexPack'
    manifest_name:StringProperty(name='Animation name',default='textureanim')
    source_mode:EnumProperty(name='Frames',items=(
        ('RANGE','Numbered range','Build names from a prefix and number range'),
        ('LIST','Name list','Use comma/semicolon/newline-separated texture names')),
        default='RANGE')
    frame_prefix:StringProperty(name='Frame prefix',default='fire')
    first_frame:IntProperty(name='First',default=1,min=0)
    last_frame:IntProperty(name='Last',default=8,min=0)
    zero_padding:IntProperty(name='Number padding',default=0,min=0,max=8)
    frame_names:StringProperty(name='Texture names',default='fire1, fire2, fire3')
    manifest_extension:EnumProperty(name='Manifest suffix',items=(('TGA','.tga','Original game convention'),('DDS','.dds','DDS names'),('PNG','.png','PNG names')),default='TGA')
    def invoke(self,context,event):
        mat=getattr(context.object,'active_material',None) if context.object else None
        if mat:
            candidate=str(mat.get('ltimesh_texture_animation_manifest','') or '')
            if candidate: self.manifest_name=candidate
        return context.window_manager.invoke_props_dialog(self,width=560)
    def draw(self,context):
        layout=self.layout; layout.prop(self,'manifest_name'); layout.prop(self,'source_mode',expand=True)
        if self.source_mode=='RANGE':
            layout.prop(self,'frame_prefix'); row=layout.row(align=True); row.prop(self,'first_frame'); row.prop(self,'last_frame'); row.prop(self,'zero_padding')
        else:
            layout.prop(self,'frame_names')
        layout.prop(self,'manifest_extension')
        layout.label(text='Frame textures must already exist in the selected TexPack.',icon='INFO')
    def execute(self,context):
        texpack=_texpack_from_context(context); name=self.manifest_name.strip()[:27]
        if not texpack or not name:
            self.report({'ERROR'},'Select an asset and enter an animation name'); return {'CANCELLED'}
        try:
            endian,header,entries=_read_texpack(texpack)
            by_name={str(e.get('name','')).casefold():e for e in entries}
            if self.source_mode=='RANGE':
                if self.last_frame<self.first_frame: raise ValueError('Last frame must be at least the first frame')
                names=[]
                for i in range(self.first_frame,self.last_frame+1):
                    number=str(i).zfill(self.zero_padding) if self.zero_padding else str(i)
                    names.append((self.frame_prefix+number)[:27])
            else:
                names=[x.strip()[:27] for x in re.split(r'[,;\n\r]+',self.frame_names) if x.strip()]
            if len(names)<2: raise ValueError('An animated texture needs at least two frame names')
            if len({n.casefold() for n in names})!=len(names): raise ValueError('Frame names must be unique')
            missing=[n for n in names if n.casefold() not in by_name or _texture_animation_manifest(by_name[n.casefold()].get('data',b'')) or _texture_data_extension(by_name[n.casefold()].get('data',b'')) not in _IMAGE_EXTENSIONS]
            if missing: raise ValueError('Missing/non-image frame textures: '+', '.join(missing[:12]))
            ext={'TGA':'.tga','DDS':'.dds','PNG':'.png'}[self.manifest_extension]
            data=('\r\n'.join(n+ext for n in names)+'\r\n').encode('ascii')
            rec=by_name.get(name.casefold())
            if rec is None:
                rec={'name':name}; entries.append(rec)
            rec.update({'name':name,'hash':_engine_hash(name),'data':data,'size':len(data)})
            _backup_texpack_once(texpack)
            _write_texpack(texpack,endian,header,entries)
            rebuilt=_refresh_texpack_materials(texpack)
        except Exception as exc:
            self.report({'ERROR'},str(exc)); return {'CANCELLED'}
        self.report({'INFO'},f"Created animation '{name}' from {len(names)} existing textures; rebuilt {rebuilt} material(s)")
        return {'FINISHED'}


class LTIMESH_OT_TextureAnimationRefresh(bpy.types.Operator):
    bl_idname='ltimesh.texture_animation_refresh'; bl_label='Refresh Animated Texture Frame'
    def execute(self,context):
        changed=_refresh_animated_texture_nodes(context.scene,True)
        self.report({'INFO'},f'Refreshed {changed} animated texture node(s)')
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


class LTIMESH_OT_RebuildMaterialPreview(bpy.types.Operator):
    bl_idname='ltimesh.rebuild_material_preview'; bl_label='Rebuild Game Material Preview'
    def execute(self,context):
        obj=context.object; mat=getattr(obj,'active_material',None) if obj else None
        if not mat:
            self.report({'ERROR'},'Select an object with an active material'); return {'CANCELLED'}
        try:
            fn=str(mat.ltimesh_material_function)
            if fn!='CUSTOM': mat['ltimesh_shader']=fn
        except Exception: pass
        if mat.get('superslam_gc_material_name',''):
            _gamecube.rebuild_material_preview(mat)
        elif mat.get('superslam_ps2_material_name',''):
            _ps2.rebuild_material_preview(mat)
        elif mat.get('superslam_apkf_material_name',''):
            _apkf.rebuild_material_preview(mat)
        else:
            texpack=str(mat.get('ltimesh_texpack_source','') or '')
            try: lookup=_prepare_texpack_texture_cache(texpack) if texpack and os.path.isfile(texpack) else {}
            except Exception: lookup={}
            _rebuild_material_nodes(mat,os.path.dirname(texpack) if texpack else '',texpack,lookup)
        self.report({'INFO'},f"Rebuilt {mat.get('ltimesh_shader','')} material preview")
        return {'FINISHED'}

def _active_havok_parts(obj):
    if not obj: return None,None
    if obj.type=='EMPTY' and obj.get('havok_body_name',''):
        body=obj
    elif obj.parent and obj.parent.get('havok_body_name',''):
        body=obj.parent
    else:
        body=None
    shape=None
    if obj.type=='MESH' and obj.get('havok_shape_class',''):
        shape=obj
    elif body:
        shape=next((c for c in body.children if c.type=='MESH' and c.get('havok_shape_class','')),None)
    return body,shape


def _draw_texture_browser(layout,context,show_actions=False):
    texpack=_texpack_from_context(context)
    if not texpack:
        layout.label(text='No matching sibling .texpack found',icon='INFO')
        return
    try:
        _e,_h,entries=_read_texpack(texpack)
    except Exception as exc:
        layout.label(text=f'TexPack unreadable: {exc}',icon='ERROR')
        return

    layout.label(text=f'{os.path.basename(texpack)}  •  {len(entries)} texture(s)',icon='TEXTURE')
    if show_actions:
        actions=layout.box()
        actions.label(text='Add or create textures',icon='ADD')
        actions.operator(LTIMESH_OT_TexpackAddReplace.bl_idname,
                         text='Add Multiple Textures…',icon='IMPORT')
        actions.label(text='Multi-select files, then use file names or exact custom names in the options.',icon='INFO')
        row=actions.row(align=True)
        row.operator(LTIMESH_OT_TexpackCreateAnimation.bl_idname,
                     text='Create Animated Texture…',icon='FILE_MOVIE')
        row.operator(LTIMESH_OT_TexpackAddAnimation.bl_idname,
                     text='Import Animation Frames…',icon='SEQUENCE')
        actions.operator(LTIMESH_OT_TexpackExtractAll.bl_idname,
                         text='Extract All…',icon='EXPORT')

    tools=layout.box(); tools.label(text='Textures',icon='IMAGE_DATA')
    row=tools.row(align=True)
    row.prop(context.scene,'ltimesh_texture_filter',text='',icon='VIEWZOOM')
    row.prop(context.scene,'ltimesh_texture_page',text='Page')
    query=str(context.scene.ltimesh_texture_filter or '').casefold().strip()
    filtered=[t for t in entries if not query or query in str(t.get('name','')).casefold()]
    per_page=20; pages=max(1,(len(filtered)+per_page-1)//per_page)
    page=min(max(0,int(context.scene.ltimesh_texture_page)),pages-1)
    tools.label(text=f'Showing {page*per_page+1 if filtered else 0}–{min((page+1)*per_page,len(filtered))} of {len(filtered)}  •  page {page+1}/{pages}')
    for i,t in enumerate(filtered[page*per_page:(page+1)*per_page],start=page*per_page):
        row=tools.row(align=True)
        anim=_texture_animation_manifest(t.get('data',b''))
        row.label(text=f'{i:03d}',icon='FILE_MOVIE' if anim else 'IMAGE_DATA')
        row.label(text=(str(t.get('name','') or '<unnamed>')+(f'  [ANIM {len(anim)}]' if anim else '')))
        row.label(text=f"{int(t.get('size',0))/1024:.1f} KB")
        rename=row.operator(LTIMESH_OT_TexpackRename.bl_idname,text='',icon='GREASEPENCIL')
        rename.old_name=str(t.get('name','')); rename.new_name=str(t.get('name',''))
        op=row.operator(LTIMESH_OT_TexpackDelete.bl_idname,text='',icon='TRASH')
        op.texture_name=str(t.get('name',''))


def _ltim_source_from_context(context):
    obj=context.object
    return _object_ltim_source(obj) if obj else ''


def _mesh_group_objects(context,source_path,source_mesh):
    return [o for o in context.scene.objects
            if getattr(o,'type','')=='MESH'
            and str(o.get('ltimesh_source',''))==str(source_path)
            and str(o.get('ltimesh_source_mesh',o.get('ltimesh_mesh','')))==str(source_mesh)]


def _mesh_group_rows(context,source_path):
    groups={}
    for obj in context.scene.objects:
        if getattr(obj,'type','')!='MESH' or str(obj.get('ltimesh_source',''))!=str(source_path):
            continue
        original=str(obj.get('ltimesh_source_mesh',obj.get('ltimesh_mesh','')) or '')
        if not original:
            continue
        row=groups.setdefault(original,{'original':original,'objects':[],'custom':''})
        row['objects'].append(obj)
        custom=str(obj.get('ltimesh_export_mesh','') or '')
        if custom and custom!=original:
            row['custom']=custom
    return [groups[k] for k in sorted(groups,key=str.casefold)]


def _sync_mesh_sidecar_names(context,source_path,old_name,new_name):
    for obj in context.scene.objects:
        if str(obj.get('ltimesh_source',''))!=str(source_path):
            continue
        if str(obj.get('ltimesh_object_name',''))==old_name:
            obj['ltimesh_object_export_name']=new_name
        if str(obj.get('ltimesh_level_name',''))==old_name:
            obj['ltimesh_level_export_name']=new_name


class LTIMESH_OT_MeshGroupRename(bpy.types.Operator):
    bl_idname='ltimesh.mesh_group_rename'; bl_label='Set Custom Game Mesh Name'
    bl_options={'UNDO'}
    source_path:StringProperty(options={'HIDDEN'})
    source_mesh:StringProperty(options={'HIDDEN'})
    new_name:StringProperty(name='Custom game mesh name',description='Exact name serialized into LTIM and matching object/level BIN records')
    rename_blender_objects:BoolProperty(name='Rename Blender objects too',default=True)
    sync_sidecars:BoolProperty(name='Update matching object.bin / level BIN names',default=True)
    def invoke(self,context,event):
        if not self.source_path:
            self.source_path=_ltim_source_from_context(context)
        if not self.source_mesh and context.object:
            self.source_mesh=str(context.object.get('ltimesh_source_mesh',context.object.get('ltimesh_mesh','')) or '')
        objs=_mesh_group_objects(context,self.source_path,self.source_mesh)
        if not self.new_name and objs:
            self.new_name=str(objs[0].get('ltimesh_export_mesh','') or self.source_mesh)
        return context.window_manager.invoke_props_dialog(self,width=480)
    def draw(self,context):
        layout=self.layout
        layout.label(text=f'Original name: {self.source_mesh}',icon='MESH_DATA')
        layout.prop(self,'new_name')
        layout.prop(self,'rename_blender_objects')
        layout.prop(self,'sync_sidecars')
        layout.label(text='The source identity stays intact, so export still finds the original submeshes.',icon='INFO')
    def execute(self,context):
        try: name=_valid_game_object_name(self.new_name,59)
        except Exception as exc:
            self.report({'ERROR'},str(exc)); return {'CANCELLED'}
        objs=_mesh_group_objects(context,self.source_path,self.source_mesh)
        if not objs:
            self.report({'ERROR'},'No imported meshes belong to this source group'); return {'CANCELLED'}
        for obj in objs:
            obj['ltimesh_export_mesh']=name
            if self.rename_blender_objects:
                mat=str(obj.get('ltimesh_mat','') or '')
                obj.name=f'{name}.{mat}' if mat else name
                try: obj.data.name=f'{name}_{mat}_mesh' if mat else f'{name}_mesh'
                except Exception: pass
        if self.sync_sidecars:
            _sync_mesh_sidecar_names(context,self.source_path,self.source_mesh,name)
        self.report({'INFO'},f"Mesh group '{self.source_mesh}' will export as '{name}' ({len(objs)} submesh object(s))")
        return {'FINISHED'}


class LTIMESH_OT_MeshGroupReset(bpy.types.Operator):
    bl_idname='ltimesh.mesh_group_reset'; bl_label='Reset Game Mesh Name'
    bl_options={'UNDO'}
    source_path:StringProperty(options={'HIDDEN'})
    source_mesh:StringProperty(options={'HIDDEN'})
    def execute(self,context):
        objs=_mesh_group_objects(context,self.source_path,self.source_mesh)
        if not objs:
            self.report({'ERROR'},'Mesh group was not found'); return {'CANCELLED'}
        for obj in objs:
            obj['ltimesh_export_mesh']=self.source_mesh
            mat=str(obj.get('ltimesh_mat','') or '')
            obj.name=f'{self.source_mesh}.{mat}' if mat else self.source_mesh
        _sync_mesh_sidecar_names(context,self.source_path,self.source_mesh,self.source_mesh)
        self.report({'INFO'},f"Reset '{self.source_mesh}'")
        return {'FINISHED'}


def _copy_missing_game_material_state(source_obj,dest_obj):
    """Give a replacement material the source slot metadata it lacks.

    User-authored images and nodes are left alone.  Only serialized game names,
    shader identity and empty LTIM slot properties are copied, so exporting a
    custom Blender material does not accidentally rename the game material to
    Blender's inspiring default of ``Material.001``.
    """
    source=_export_material(source_obj)
    dest=_export_material(dest_obj)
    if source is None or dest is None:
        return
    keys=['ltimesh_material_name','ltimesh_shader','ltimesh_texpack_source']
    keys.extend(f'ltimesh_tex_{i}' for i in range(_TEX_SLOT_COUNT))
    for key in keys:
        if key in dest and str(dest.get(key,'') or '').strip():
            continue
        if key in source:
            dest[key]=source.get(key)
    try:
        shader=_normalized_material_function(dest.get('ltimesh_shader',''))
        if shader in _GAME_MATERIAL_FUNCTION_IDS:
            dest.ltimesh_material_function=shader
    except Exception:
        pass


def _bind_custom_mesh_objects(custom,active):
    """Bind custom mesh objects to one imported LTIM source submesh."""
    src=_object_ltim_source(active)
    src_mesh=str(active.get('ltimesh_source_mesh',active.get('ltimesh_mesh','')) or '').strip()
    src_mat=str(active.get('ltimesh_source_mat',active.get('ltimesh_mat','')) or '').strip()
    if not src or not src_mesh or not src_mat:
        raise ValueError('The template object is not an imported LTIM submesh')
    export_mesh=str(active.get('ltimesh_export_mesh','') or src_mesh)
    copied=0
    for obj in custom:
        if getattr(obj,'type','')!='MESH' or obj is active:
            continue
        obj['ltimesh_source']=src
        obj['ltimesh_source_key']=src_mesh+'\x1f'+src_mat
        obj['ltimesh_template_key']=src_mesh+'\x1f'+src_mat
        obj['ltimesh_source_mesh']=src_mesh
        obj['ltimesh_source_mat']=src_mat
        obj['ltimesh_template_mesh']=src_mesh
        obj['ltimesh_template_mat']=src_mat
        obj['ltimesh_mesh']=src_mesh
        obj['ltimesh_mat']=src_mat
        obj['ltimesh_export_mesh']=export_mesh
        obj['ltimesh_import_object_name']=obj.name
        obj['ltimesh_custom_export_binding']=True
        obj['ltimesh_template_object']=active.name
        for key in ('ltimesh_shader',)+tuple(f'ltimesh_tex_{i}' for i in range(_TEX_SLOT_COUNT)):
            if key not in obj and key in active:
                obj[key]=active.get(key)
        _copy_missing_game_material_state(active,obj)
        copied+=1
    return copied,src_mesh,src_mat


class LTIMESH_OT_BindCustomMesh(bpy.types.Operator):
    bl_idname='ltimesh.bind_custom_mesh'; bl_label='Bind Custom Mesh to Game Slot'
    bl_description=('Use one selected imported LTIM mesh as the export template for the other '
                    'selected custom mesh objects')
    bl_options={'UNDO'}

    def execute(self,context):
        selected=[o for o in context.selected_objects if getattr(o,'type','')=='MESH']
        targets=[o for o in selected
                 if _object_ltim_source(o)
                 and str(o.get('ltimesh_source_mesh',o.get('ltimesh_mesh','')) or '').strip()
                 and str(o.get('ltimesh_source_mat',o.get('ltimesh_mat','')) or '').strip()]
        active=context.object if context.object in targets else None
        if active is None:
            if len(targets)==1:
                active=targets[0]
            else:
                self.report({'ERROR'},'Select custom mesh(es), then select one imported LTIM mesh last as the active export slot')
                return {'CANCELLED'}
        custom=[o for o in selected if o is not active]
        if not custom:
            self.report({'ERROR'},'No custom mesh is selected with the imported game mesh')
            return {'CANCELLED'}

        try:
            copied,src_mesh,src_mat=_bind_custom_mesh_objects(custom,active)
        except Exception as exc:
            self.report({'ERROR'},str(exc)); return {'CANCELLED'}
        self.report({'INFO'},f'Bound {copied} custom mesh object(s) to {src_mesh}.{src_mat}')
        return {'FINISHED'}


class LTIMESH_OT_MeshNameManager(bpy.types.Operator):
    bl_idname='ltimesh.mesh_name_manager'; bl_label='Mesh Name Manager'
    source_path:StringProperty(options={'HIDDEN'})
    def invoke(self,context,event):
        if not self.source_path:
            self.source_path=_ltim_source_from_context(context)
        if not self.source_path:
            self.report({'ERROR'},'Select an imported LTIM mesh or armature'); return {'CANCELLED'}
        return context.window_manager.invoke_props_dialog(self,width=720)
    def draw(self,context):
        layout=self.layout
        rows=_mesh_group_rows(context,self.source_path)
        top=layout.row(align=True)
        top.prop(context.scene,'ltimesh_mesh_name_filter',text='',icon='VIEWZOOM')
        top.prop(context.scene,'ltimesh_mesh_name_page',text='Page')
        query=str(context.scene.ltimesh_mesh_name_filter or '').casefold().strip()
        rows=[r for r in rows if not query or query in r['original'].casefold() or query in r['custom'].casefold()]
        per_page=14; pages=max(1,(len(rows)+per_page-1)//per_page)
        page=min(max(0,int(context.scene.ltimesh_mesh_name_page)),pages-1)
        layout.label(text=f'{len(rows)} mesh group(s), page {page+1}/{pages}')
        for item in rows[page*per_page:(page+1)*per_page]:
            row=layout.row(align=True)
            row.label(text=item['original'],icon='MESH_DATA')
            row.label(text=('→ '+item['custom']) if item['custom'] else 'unchanged')
            op=row.operator(LTIMESH_OT_MeshGroupRename.bl_idname,text='Rename',icon='GREASEPENCIL')
            op.source_path=self.source_path; op.source_mesh=item['original']; op.new_name=item['custom'] or item['original']
            op=row.operator(LTIMESH_OT_MeshGroupReset.bl_idname,text='',icon='LOOP_BACK')
            op.source_path=self.source_path; op.source_mesh=item['original']
        layout.label(text='Custom names are exact printable ASCII names and are written to LTIM on export.',icon='INFO')
    def execute(self,context): return {'FINISHED'}


class LTIMESH_PT_MeshNamesPanel(bpy.types.Panel):
    bl_label='Mesh Names'; bl_idname='LTIMESH_PT_mesh_names'
    bl_space_type='VIEW_3D'; bl_region_type='UI'; bl_category='SuperSlam'; bl_options={'DEFAULT_CLOSED'}
    @classmethod
    def poll(cls,context): return bool(_ltim_source_from_context(context))
    def draw(self,context):
        layout=self.layout; src=_ltim_source_from_context(context); obj=context.object
        op=layout.operator(LTIMESH_OT_MeshNameManager.bl_idname,text='Open Mesh Name Manager…',icon='WINDOW'); op.source_path=src
        info=layout.box(); info.label(text='Custom model export is automatic.',icon='CHECKMARK')
        info.label(text='Parent or Armature-modify custom meshes to the target skeleton, then export.')
        info.label(text='No active game slot or manual binding is required.')
        if obj and getattr(obj,'type','')=='MESH' and str(obj.get('ltimesh_source',''))==src:
            original=str(obj.get('ltimesh_source_mesh',obj.get('ltimesh_mesh','')) or '')
            current=str(obj.get('ltimesh_export_mesh','') or original)
            box=layout.box(); box.label(text='Selected mesh group',icon='MESH_DATA')
            box.label(text=f'Original: {original}')
            box.label(text=f'Exports as: {current}')
            row=box.row(align=True)
            op=row.operator(LTIMESH_OT_MeshGroupRename.bl_idname,text='Set Custom Name',icon='GREASEPENCIL')
            op.source_path=src; op.source_mesh=original; op.new_name=current
            op=row.operator(LTIMESH_OT_MeshGroupReset.bl_idname,text='Reset',icon='LOOP_BACK')
            op.source_path=src; op.source_mesh=original
        layout.label(text='Renaming applies to every material/submesh in the game mesh group.',icon='INFO')


class LTIMESH_PT_MainPanel(bpy.types.Panel):
    bl_label='SuperSlam Tools'; bl_idname='LTIMESH_PT_main'
    bl_space_type='VIEW_3D'; bl_region_type='UI'; bl_category='SuperSlam'

    def draw(self,context):
        layout=self.layout
        col=layout.column(align=True)
        col.operator(LTIMESH_OT_Import.bl_idname,text='Import LTIM Mesh',icon='IMPORT')
        col.operator(LTIMESH_OT_Export.bl_idname,text='Export LTIM Mesh',icon='EXPORT')
        col.operator(LTIMESH_OT_ExportLegacy.bl_idname,text='Export LTIM (legacy)',icon='FILE_REFRESH')
        col.operator(LTIMESH_OT_ExportStage.bl_idname,text='Export Stage',icon='WORLD')
        col.operator(LTIMESH_OT_RestoreStageMarkers.bl_idname,text='Restore Spawn Markers',icon='EMPTY_SINGLE_ARROW')
        col.separator()
        col.operator(LTIMESH_OT_ExportLevelBin.bl_idname,text='Export Level BIN',icon='EXPORT')
        col.operator(LTIMESH_OT_ImportPlayerDB.bl_idname,text='Import player.db',icon='IMPORT')
        col.operator(LTIMESH_OT_ExportHavokXML.bl_idname,text='Export Havok XML',icon='EXPORT')
        obj=context.object
        gc_src=_gamecube.source_from_context(context)
        ps2_src=_ps2.source_from_context(context)
        apkf_src=_apkf.source_from_context(context)
        src=_property_from_ancestors(obj,'ltimesh_source') if obj else ''
        box=layout.box(); box.label(text='Current Source')
        if gc_src:
            box.label(text=os.path.basename(gc_src),icon='FILE')
        elif ps2_src:
            box.label(text=os.path.basename(ps2_src),icon='FILE')
        elif apkf_src:
            box.label(text=os.path.basename(apkf_src),icon='FILE')
        else:
            box.label(text=os.path.basename(src) if src else 'Select imported LTIM object',
                      icon='FILE' if src else 'INFO')



class LTIMESH_PT_ObjectBinPanel(bpy.types.Panel):
    bl_label='Character Attachments (object.bin)'; bl_idname='LTIMESH_PT_object_bin'
    bl_space_type='VIEW_3D'; bl_region_type='UI'; bl_category='SuperSlam'; bl_options={'DEFAULT_CLOSED'}
    @classmethod
    def poll(cls,context): return bool(_source_from_context(context,'ltimesh_object_bin'))
    def draw(self,context):
        layout=self.layout; obj=context.object; src=_source_from_context(context,'ltimesh_object_bin')
        layout.label(text=os.path.basename(src),icon='EMPTY_AXIS')
        try: layout.label(text=f"{len(_parse_level_bin(src)['records'])} attachment/pivot record(s)")
        except Exception: pass
        box=layout.box(); box.label(text='What this file controls',icon='INFO')
        box.label(text='Mesh groups, attachment placeholders, pivots and hierarchy.')
        box.label(text='It is not the skeleton and does not contain animation keyframes.')
        row=layout.row(align=True)
        row.operator(LTIMESH_OT_ExportObjectBin.bl_idname,text='Export object.bin',icon='EXPORT')
        row.operator(LTIMESH_OT_ObjectToggleNodes.bl_idname,text='Pivots',icon='HIDE_OFF')
        if obj and 'ltimesh_object_index' in obj:
            rec=layout.box(); rec.label(text=f"Selected record {int(obj['ltimesh_object_index'])}",icon='RESTRICT_SELECT_OFF')
            rec.label(text=f"Original: {str(obj.get('ltimesh_object_name',obj.name))}")
            if 'ltimesh_object_export_name' not in obj: obj['ltimesh_object_export_name']=str(obj.get('ltimesh_object_name',obj.name))
            rec.prop(obj,'["ltimesh_object_export_name"]',text='Export name')
            if 'ltimesh_object_flags' in obj: rec.prop(obj,'["ltimesh_object_flags"]',text='Flags')
            rec.operator(LTIMESH_OT_ObjectSelectLinked.bl_idname,text='Select linked render mesh(es)',icon='MESH_DATA')
            if int(obj.get('ltimesh_object_render_count',0) or 0)==0 and obj.type=='EMPTY':
                rec.label(text='Placeholder/socket with no visible LTIM mesh',icon='INFO')
        layout.label(text='Move/rotate pivot nodes, then export. Scale is not serialized.',icon='ORIENTATION_LOCAL')


class LTIMESH_PT_SongBinPanel(bpy.types.Panel):
    bl_label='Animations (song.bin)'; bl_idname='LTIMESH_PT_song_bin'
    bl_space_type='VIEW_3D'; bl_region_type='UI'; bl_category='SuperSlam'; bl_options={'DEFAULT_CLOSED'}
    @classmethod
    def poll(cls,context): return bool(_source_from_context(context,'ltimesh_song_bin'))
    def draw(self,context):
        layout=self.layout; src=_source_from_context(context,'ltimesh_song_bin'); arm=_active_song_armature(context)
        if not arm:
            layout.label(text='Select the imported character armature.',icon='INFO')
            return
        try:
            info=_parse_song_bin(src,None)
            layout.label(text=f"{len(info['machines'])} game animations",icon='ACTION')
        except Exception as exc:
            layout.label(text=str(exc),icon='ERROR')
            return

        layout.operator(LTIMESH_OT_AnimationPicker.bl_idname,
                        text='Import Game Animation...',icon='WINDOW')

        action=_current_armature_action(arm)
        if action and bool(action.get('ltimesh_native_animation',False)):
            box=layout.box()
            box.label(text=str(action.get('ltimesh_native_name',action.name)),icon='CHECKMARK')
            playback='loop' if bool(action.get('ltimesh_native_loop',False)) else 'one-shot'
            box.label(text=f"{int(action.get('ltimesh_native_frame_count',0))} frames  •  "
                           f"{float(action.get('ltimesh_native_fps',30.0)):g} fps  •  {playback}")
            row=box.row(align=True)
            row.operator(LTIMESH_OT_NativeActionSave.bl_idname,text='Save',icon='FILE_TICK')
            row.operator(LTIMESH_OT_ActionExportProject.bl_idname,text='Export Action...',icon='EXPORT')
            box.label(text='Edit normally in Dope Sheet or Graph Editor.',icon='INFO')
        else:
            layout.label(text='No game animation is open.',icon='INFO')

class LTIMESH_PT_PlayerDBPanel(bpy.types.Panel):
    bl_label='Attack Regions (player.db)'; bl_idname='LTIMESH_PT_player_db'
    bl_space_type='VIEW_3D'; bl_region_type='UI'; bl_category='SuperSlam'; bl_options={'DEFAULT_CLOSED'}
    @classmethod
    def poll(cls,context):
        return bool(_player_db_source_for_context(context) or _active_asset_armature(context))
    def draw(self,context):
        layout=self.layout; src=_player_db_source_for_context(context); obj=context.object
        row=layout.row(align=True)
        row.operator(LTIMESH_OT_ImportPlayerDB.bl_idname,text='Import player.db',icon='IMPORT')
        if src: row.operator(LTIMESH_OT_ExportPlayerDB.bl_idname,text='Export',icon='EXPORT')
        if not src:
            box=layout.box(); box.label(text='No player.db attached.',icon='INFO')
            box.label(text='Import the file from the character gameplay folder.')
            return
        try: info=_parse_player_db(src)
        except Exception as exc:
            layout.label(text=f'Cannot read player.db: {exc}',icon='ERROR'); return

        controls=layout.box(); controls.label(text=f"{len(info['regions'])} game attack regions",icon='EMPTY_ARROWS')
        controls.label(text='These are attack sweeps, not bone hurtboxes.')
        row=controls.row(align=True)
        op=row.operator(LTIMESH_OT_PlayerRegionToggle.bl_idname,text='Show All',icon='HIDE_OFF'); op.visible=True
        op=row.operator(LTIMESH_OT_PlayerRegionToggle.bl_idname,text='Hide All',icon='HIDE_ON'); op.visible=False
        controls.prop(context.scene,'ltimesh_player_show_list',text='Browse attack regions',toggle=True,icon='PRESET')

        if obj and obj.get('ltimesh_player_region',False):
            box=layout.box(); box.label(text=str(obj.get('ltimesh_player_region_name',obj.name)),icon='RESTRICT_SELECT_OFF')
            box.prop(obj,'["ltimesh_region_time"]',text='Attack phase')
            box.prop(obj,'["ltimesh_region_vector_a"]',text='Sweep direction')
            box.prop(obj,'["ltimesh_region_vector_b"]',text='Start offset')
            row=box.row(align=True)
            row.prop(obj,'["ltimesh_region_angle_cos"]',text='Arc cosine')
            row.prop(obj,'["ltimesh_region_reach"]',text='Reach')
            box.label(text='Move/rotate preview only for viewing; numeric fields are what export.',icon='INFO')
            box.prop(context.scene,'ltimesh_player_show_advanced',text='Show raw fields',toggle=True)
            if context.scene.ltimesh_player_show_advanced:
                raw=box.box()
                for key,label in (('ltimesh_region_raw_08','Raw +08'),('ltimesh_region_raw_0c','Raw +0C'),
                                  ('ltimesh_region_raw_1c','Raw +1C'),('ltimesh_region_raw_2c','Raw +2C'),
                                  ('ltimesh_region_raw_34','Raw +34'),('ltimesh_region_raw_3c','Raw +3C')):
                    raw.prop(obj,f'["{key}"]',text=label)
        else:
            layout.label(text='Open Browse attack regions and select one to edit.',icon='INFO')

        if context.scene.ltimesh_player_show_list:
            listing=layout.box()
            row=listing.row(align=True)
            row.prop(context.scene,'ltimesh_player_filter',text='',icon='VIEWZOOM')
            row.prop(context.scene,'ltimesh_player_page',text='Page')
            query=str(context.scene.ltimesh_player_filter or '').casefold().strip()
            nodes=[n for n in _player_region_nodes(context,src) if not query or query in str(n.get('ltimesh_player_region_name','')).casefold()]
            per_page=10; pages=max(1,(len(nodes)+per_page-1)//per_page); page=min(max(0,int(context.scene.ltimesh_player_page)),pages-1)
            listing.label(text=f'{len(nodes)} result(s), page {page+1}/{pages}')
            for node in nodes[page*per_page:(page+1)*per_page]:
                idx=int(node.get('ltimesh_player_region_index',0)); name=str(node.get('ltimesh_player_region_name',node.name))
                op=listing.operator(LTIMESH_OT_PlayerRegionSelect.bl_idname,text=name,icon='RESTRICT_SELECT_OFF'); op.region_index=idx


class LTIMESH_PT_HitboxPanel(bpy.types.Panel):
    bl_label='Bone Hitboxes'; bl_idname='LTIMESH_PT_character_hitboxes'
    bl_space_type='VIEW_3D'; bl_region_type='UI'; bl_category='SuperSlam'; bl_options={'DEFAULT_CLOSED'}
    @classmethod
    def poll(cls,context): return bool(_hitbox_armature(context) or (context.object and context.object.get('ltimesh_hitbox',False)))
    def draw(self,context):
        layout=self.layout; obj=context.object; arm=_hitbox_armature(context); items=_hitbox_objects(context,arm)
        steps=layout.box(); steps.label(text='Create a bone-attached hitbox',icon='BONE_DATA')
        steps.label(text='1. Select the armature and enter Pose Mode.')
        steps.label(text='2. Select a bone, then press Create Hitbox.')
        steps.operator(LTIMESH_OT_HitboxCreate.bl_idname,text='Create Hitbox on Selected Bone',icon='ADD')

        controls=layout.box()
        row=controls.row(align=True)
        op=row.operator(LTIMESH_OT_HitboxToggle.bl_idname,text='Show All Hitboxes',icon='HIDE_OFF'); op.visible=True
        op=row.operator(LTIMESH_OT_HitboxToggle.bl_idname,text='Hide All',icon='HIDE_ON'); op.visible=False
        hidden=sum(1 for o in items if _objects_hidden([o]))
        controls.label(text=f'{len(items)} hitbox(es), {hidden} hidden')
        if hidden:
            warn=controls.row(); warn.alert=True
            op=warn.operator(LTIMESH_OT_HitboxToggle.bl_idname,text='Hitboxes are hidden - Show Them',icon='ERROR'); op.visible=True
        controls.prop(context.scene,'ltimesh_hitbox_show_list',text='Browse hitboxes',toggle=True,icon='PRESET')

        if obj and obj.get('ltimesh_hitbox',False):
            hb=layout.box(); hb.label(text='Selected hitbox',icon='META_CAPSULE')
            hb.prop(obj,'name',text='Name')
            row=hb.row(align=True)
            row.prop(obj,'ltimesh_hitbox_role',text='Purpose')
            row.prop(obj,'ltimesh_hitbox_shape',text='Shape')
            hb.label(text=f"Bone: {str(obj.get('ltimesh_hitbox_bone',getattr(obj,'parent_bone','')))}")
            if obj.ltimesh_hitbox_shape=='BOX':
                row=hb.row(align=True); row.prop(obj,'ltimesh_hitbox_size_x',text='X'); row.prop(obj,'ltimesh_hitbox_size_y',text='Y'); row.prop(obj,'ltimesh_hitbox_size_z',text='Z')
            else:
                hb.prop(obj,'ltimesh_hitbox_radius',text='Radius')
                if obj.ltimesh_hitbox_shape=='CAPSULE': hb.prop(obj,'ltimesh_hitbox_length',text='Length')
            hb.label(text='Move and rotate the hitbox normally in the viewport.')
            row=hb.row(align=True)
            op=row.operator(LTIMESH_OT_HitboxSelect.bl_idname,text='Show / Select',icon='HIDE_OFF'); op.object_name=obj.name
            row.operator(LTIMESH_OT_HitboxDelete.bl_idname,text='Delete',icon='TRASH')
        elif items:
            layout.label(text='Open Browse hitboxes and select one to edit.',icon='INFO')

        if context.scene.ltimesh_hitbox_show_list:
            listing=layout.box()
            row=listing.row(align=True); row.prop(context.scene,'ltimesh_hitbox_filter',text='',icon='VIEWZOOM'); row.prop(context.scene,'ltimesh_hitbox_page',text='Page')
            query=str(context.scene.ltimesh_hitbox_filter or '').casefold().strip()
            filtered=[o for o in items if not query or query in o.name.casefold() or query in str(o.get('ltimesh_hitbox_bone','')).casefold()]
            per_page=10; pages=max(1,(len(filtered)+per_page-1)//per_page); page=min(max(0,int(context.scene.ltimesh_hitbox_page)),pages-1)
            listing.label(text=f'{len(filtered)} result(s), page {page+1}/{pages}')
            for hb_obj in filtered[page*per_page:(page+1)*per_page]:
                row=listing.row(align=True)
                op=row.operator(LTIMESH_OT_HitboxSelect.bl_idname,text=hb_obj.name,icon='RESTRICT_SELECT_OFF'); op.object_name=hb_obj.name
                row.label(text=str(hb_obj.get('ltimesh_hitbox_bone','')))

        project=layout.box()
        project.prop(context.scene,'ltimesh_hitbox_show_project_tools',text='Import / export hitbox project',toggle=True,icon='FILE')
        if context.scene.ltimesh_hitbox_show_project_tools:
            row=project.row(align=True)
            row.operator(LTIMESH_OT_HitboxImportJSON.bl_idname,text='Import Project',icon='IMPORT')
            row.operator(LTIMESH_OT_HitboxExportJSON.bl_idname,text='Export Project',icon='EXPORT')
            project.label(text='These custom hitboxes are Blender authoring data, separate from player.db attack sweeps.',icon='INFO')


class LTIMESH_PT_MaterialPanel(bpy.types.Panel):
    bl_label='Game Material'; bl_idname='LTIMESH_PT_material'
    bl_space_type='VIEW_3D'; bl_region_type='UI'; bl_category='SuperSlam'; bl_options={'DEFAULT_CLOSED'}
    @classmethod
    def poll(cls,context): return bool(context.object and getattr(context.object,'active_material',None))
    def draw(self,context):
        layout=self.layout; obj=context.object; mat=obj.active_material
        missing=('ltimesh_material_name' not in mat or 'ltimesh_shader' not in mat or any(f'ltimesh_tex_{k}' not in mat for k in range(_TEX_SLOT_COUNT)))
        if missing: layout.operator(LTIMESH_OT_InitMaterialProps.bl_idname,icon='GREASEPENCIL')
        if 'ltimesh_material_name' in mat: layout.prop(mat,'["ltimesh_material_name"]',text='Material name')
        try:
            layout.prop(mat,'ltimesh_material_function',text='Game function')
            selected=str(mat.ltimesh_material_function)
        except Exception:
            selected='CUSTOM'
        if selected=='CUSTOM':
            layout.prop(mat,'["ltimesh_shader"]',text='Custom function')
        shader=str(mat.get('ltimesh_shader','') or '')
        layout.operator(LTIMESH_OT_RebuildMaterialPreview.bl_idname,text='Rebuild Material Preview',icon='SHADING_RENDERED')

        normalized=_normalized_material_function(shader)
        if normalized=='shrekskin':
            sets=layout.box(); sets.label(text='ShrekSkin texture sets',icon='TEXTURE')
            sets.prop(mat,'ltimesh_skin_texture_set',text='Preview set')
            active_set,_active_reflection=_shrekskin_active_slots(mat)
            for set_index in range(4):
                pair=sets.box()
                title=f'Set {set_index+1}' + ('  • previewing' if set_index==active_set else '')
                pair.label(text=title,icon='RADIOBUT_ON' if set_index==active_set else 'RADIOBUT_OFF')
                pair.prop(mat,f'["ltimesh_tex_{set_index}"]',text=f'Diffuse / colour  (slot {set_index})')
                pair.prop(mat,f'["ltimesh_tex_{set_index+4}"]',text=f'Reflection / effect  (slot {set_index+4})')
            refl=layout.box(); refl.label(text='Reflection preview',icon='WORLD_DATA')
            refl.prop(mat,'ltimesh_use_reflection',text='Use selected set reflection')
            refl.prop(mat,'ltimesh_reflection_strength',text='Strength')
            refl.label(text='All four reflection slots are preserved and exported, including empty/custom names.')
        else:
            diffuse=layout.box(); diffuse.label(text='Diffuse texture',icon='TEXTURE')
            diffuse.prop(mat,'["ltimesh_tex_0"]',text='0 diffuse')

        if normalized=='shrek_specular':
            spec=layout.box(); spec.label(text='Specular texture',icon='SHADING_RENDERED')
            spec.prop(mat,'["ltimesh_tex_1"]',text='1 specular map')
            spec.label(text='Loaded as Non-Color and connected to Principled specular intensity.')
        elif normalized!='shrekskin':
            extra=[k for k in range(1,_TEX_SLOT_COUNT) if str(mat.get(f'ltimesh_tex_{k}','') or '')]
            if extra:
                ex=layout.box(); ex.label(text='Additional game texture slots')
                for k in extra: ex.prop(mat,f'["ltimesh_tex_{k}"]',text=f'{k} {_tex_slot_label(shader,k)}')

        manifest=str(mat.get('ltimesh_texture_animation_manifest','') or '')
        if manifest:
            anim=layout.box(); anim.label(text=f"Animated texture: {manifest}",icon='FILE_MOVIE')
            anim.label(text=f"Frames: {int(mat.get('ltimesh_texture_animation_frames',0))}")
            missing=int(mat.get('ltimesh_texture_animation_missing',0))
            if missing: anim.label(text=f'{missing} frame(s) missing from TexPack',icon='ERROR')
            try:
                anim.prop(mat,'ltimesh_texture_animation_preview',text='Show animated effect')
                anim.prop(mat,'ltimesh_texture_animation_loop',text='Loop')
                anim.prop(mat,'ltimesh_animation_preview_mode',text='Preview as')
                anim.prop(mat,'ltimesh_animation_strength',text='Effect strength')
            except Exception: pass
            anim.operator(LTIMESH_OT_TextureAnimationRefresh.bl_idname,text='Refresh Current Timeline Frame',icon='FILE_REFRESH')
            anim.label(text='The frame-change handler updates diffuse, reflection and effect slots.')


class LTIMESH_PT_HavokPanel(bpy.types.Panel):
    bl_label='Havok & Collision'; bl_idname='LTIMESH_PT_havok'
    bl_space_type='VIEW_3D'; bl_region_type='UI'; bl_category='SuperSlam'

    @classmethod
    def poll(cls,context):
        return bool(_havok_source_from_context(context))

    def draw(self,context):
        layout=self.layout; src=_havok_source_from_context(context)
        body,shape=_active_havok_parts(context.object)
        top=layout.row(align=True)
        for kind,label in (('BODIES','Bodies'),('COLLISION','Collision'),('RENDER','Render')):
            col=_havok_collection(context,src,kind)
            op=top.operator(LTIMESH_OT_HavokToggleCollection.bl_idname,text=label,
                            icon='HIDE_ON' if col and col.hide_viewport else 'HIDE_OFF')
            op.kind=kind
        row=layout.row(align=True)
        op=row.operator(LTIMESH_OT_HavokToggleVisibility.bl_idname,text='Show/Hide All',icon='HIDE_OFF')
        op.global_scope=True; op.target='ALL'
        layout.operator(LTIMESH_OT_HavokCreateCollisionFromMesh.bl_idname,
                        text='Create Custom Collision / Physics From Selected Mesh',icon='ADD')
        layout.operator(LTIMESH_OT_HavokReplaceCollisionFromMesh.bl_idname,
                        text='Replace Active Collision From Selected Mesh',icon='MESH_DATA')

        if body:
            box=layout.box(); box.label(text=str(body.get('havok_body_name','')),icon='PHYSICS')
            box.prop(body,'ltimesh_havok_body_role',text='Use as')
            box.label(text='Rigid body parent = movement and physics settings.')
            box.label(text='Collision child = the shape Havok actually tests.',icon='MESH_DATA')
            row=box.row(align=True)
            op=row.operator(LTIMESH_OT_HavokSelectPart.bl_idname,text='Select Collision Child',icon='MESH_DATA'); op.target='COLLISION'
            op=row.operator(LTIMESH_OT_HavokSelectPart.bl_idname,text='Select Render Mesh',icon='OBJECT_DATA'); op.target='RENDER'
            for key,label in (('havok_collision_filter','Filter'),('havok_mass','Mass'),
                              ('havok_friction','Friction'),('havok_restitution','Restitution'),
                              ('havok_linear_damping','Linear damping'),
                              ('havok_angular_damping','Angular damping')):
                if key in body: box.prop(body,f'["{key}"]',text=label)
            if _havok_body_role(body)=='DYNAMIC_PHYSICS' and shape and str(shape.get('havok_shape_class',''))=='hkStorageMeshShape':
                box.label(text='Dynamic physics requires a convex collision child.',icon='ERROR')
        if shape:
            box=layout.box(); shape_class=str(shape.get('havok_shape_class',''))
            box.label(text=f'Shape: {shape_class}',icon='MESH_DATA')
            box.label(text='This child is collision geometry, not a second visual model.')
            box.label(text='Use Edit Mode to change the shape used by the rigid body.')
            if shape_class=='hkStorageMeshShape':
                box.prop(shape,'ltimesh_havok_storage_mode',text='Triangle export')
                if shape.ltimesh_havok_storage_mode=='PRESERVE_MOPP':
                    box.label(text='Edits regenerate the MOPP collision tree on export.',icon='CHECKMARK')
                    box.operator(LTIMESH_OT_HavokEnableDirectMesh.bl_idname,icon='UNLOCKED')
                else:
                    box.label(text='MOPP collision tree is rebuilt on every export.',icon='CHECKMARK')
                    box.label(text='This is slower in-game, especially for very large collision meshes.')
            elif shape_class=='hkConvexVerticesShape':
                box.label(text='Vertices are rebuilt as a convex hull on export.',icon='CHECKMARK')
            elif shape_class=='hkSphereShape':
                box.label(text='Edit/scale the preview mesh; export derives a new radius.',icon='CHECKMARK')

        listbox=layout.box(); listbox.label(text='Havok Objects',icon='OUTLINER_OB_EMPTY')
        listbox.prop(context.scene,'ltimesh_havok_filter',text='',icon='VIEWZOOM')
        listbox.prop(context.scene,'ltimesh_havok_page',text='Page')
        query=str(context.scene.ltimesh_havok_filter or '').casefold().strip()
        nodes=[n for n in _havok_body_nodes(context,src)
               if not query or query in str(n.get('havok_body_name','')).casefold()]
        per_page=18; pages=max(1,(len(nodes)+per_page-1)//per_page)
        page=min(max(0,int(context.scene.ltimesh_havok_page)),pages-1)
        listbox.label(text=f'{len(nodes)} matching body(s)  •  page {page+1}/{pages}')
        for node in nodes[page*per_page:(page+1)*per_page]:
            name=str(node.get('havok_body_name',''))
            row=listbox.row(align=True)
            op=row.operator(LTIMESH_OT_HavokSelectBody.bl_idname,text=name,icon='RESTRICT_SELECT_OFF'); op.body_name=name
            for target,icon in (('ALL','HIDE_OFF'),('COLLISION','MESH_DATA'),('RENDER','OBJECT_DATA')):
                objs=_havok_children(node,target)
                op=row.operator(LTIMESH_OT_HavokToggleVisibility.bl_idname,text='',
                                icon='HIDE_ON' if _objects_hidden(objs) else icon)
                op.body_name=name; op.target=target; op.global_scope=False


class LTIMESH_PT_TexturePanel(bpy.types.Panel):
    bl_label='Textures / TexPack'; bl_idname='LTIMESH_PT_textures'
    bl_space_type='VIEW_3D'; bl_region_type='UI'; bl_category='SuperSlam'
    bl_options={'DEFAULT_CLOSED'}

    def draw(self,context):
        layout=self.layout
        if _gamecube.draw_texture_panel(layout,context):
            return
        if _ps2.draw_texture_panel(layout,context):
            return
        if _apkf.draw_texture_panel(layout,context):
            return
        texpack=_texpack_from_context(context)
        if not texpack:
            layout.label(text='No matching sibling .texpack found',icon='INFO'); return
        try:
            _e,_h,entries=_read_texpack(texpack)
            layout.label(text=os.path.basename(texpack),icon='TEXTURE')
            layout.label(text=f'{len(entries)} texture(s)')
        except Exception as exc:
            layout.label(text=f'TexPack unreadable: {exc}',icon='ERROR'); return
        layout.operator(LTIMESH_OT_TextureBrowser.bl_idname,text='Open Texture Manager…',icon='WINDOW')
        layout.label(text='Add, custom-name, rename, delete, or animate textures there.',icon='INFO')


def _stage_camera_path(root):
    folder=os.path.dirname(str(root.get('ltimesh_source','') or ''))
    return os.path.join(folder,'level.db.bin') if folder else ''


_GAMECAM_DISTANCE=15.0      # preview distance only; the game positions the camera itself


def _game_view_dir(yaw,pitch):
    """Game-space (Y-up) view direction, as the game builds it (+0xC0)."""
    ry,rp=math.radians(yaw),math.radians(pitch)
    return Vector((-math.sin(ry)*math.cos(rp),-math.sin(rp),math.cos(ry)*math.cos(rp)))


def _stage_focus(root):
    """Centre of the player starts (game space), else the stage origin."""
    pts=[Vector(o.location) for o in root.children_recursive if o.type=='EMPTY'
         and 'player_start' in str(o.get('ltimesh_level_name','')).lower()]
    return sum(pts,Vector())/len(pts) if pts else Vector((0.0,0.0,0.0))


def _sync_game_cameras(context,root):
    """Create/update one Blender camera per game camera angle."""
    layout=json.loads(root['ltcam_layout'])
    focus=_stage_focus(root)
    col=next((c for c in bpy.data.collections if c.get('ltimesh_camera_root')==root.name),None)
    if col is None:
        col=bpy.data.collections.new(root.name.replace('_LEVEL_ROOT','')+'_GameCameras')
        col['ltimesh_camera_root']=root.name
        (root.users_collection[0] if root.users_collection else context.scene.collection).children.link(col)
    made=0
    for i,c in enumerate(layout):
        fov=float(root.get(f'ltcam_{i}_fov',50.0)); pitch=float(root.get(f'ltcam_{i}_pitch',20.0))
        if c['angles']:
            yaws=[(j,float(root[f'ltcam_{i}_angle{j}'])) for j in range(c['angles'])]
        else:
            yaws=[(-1,float(root.get(f'ltcam_{i}_yaw',180.0)))]
        for j,yaw in yaws:
            name=f"GameCam {i+1} {c['name']}"+(f" angle {j+1}" if j>=0 else '')
            obj=next((o for o in col.objects if o.get('ltcam_index')==i and o.get('ltcam_angle')==j),None)
            if obj is None:
                data=bpy.data.cameras.new(name); obj=bpy.data.objects.new(name,data); col.objects.link(obj)
                obj['ltcam_index']=i; obj['ltcam_angle']=j
            obj.data.sensor_fit='VERTICAL'; obj.data.angle_y=math.radians(fov)
            d=_game_view_dir(yaw,pitch)
            z=-d; x=Vector((0.0,1.0,0.0)).cross(z)
            if x.length<1e-6: x=Vector((1.0,0.0,0.0))
            x.normalize(); y=z.cross(x)
            m=Matrix((x,y,z)).transposed().to_4x4()
            m.translation=focus-d*_GAMECAM_DISTANCE
            obj.parent=root; obj.matrix_parent_inverse.identity(); obj.matrix_basis=m
            made+=1
    return made


def _read_game_cameras(root):
    """Blender camera objects -> fov / pitch / yaw angles in the root's ltcam_* properties."""
    cams=[o for o in root.children if o.type=='CAMERA' and 'ltcam_index' in o]
    rinv=root.matrix_world.inverted().to_3x3()
    for o in sorted(cams,key=lambda o:(int(o['ltcam_index']),int(o['ltcam_angle']))):
        i,j=int(o['ltcam_index']),int(o['ltcam_angle'])
        d=(rinv@(o.matrix_world.to_3x3()@Vector((0.0,0.0,-1.0)))).normalized()
        yaw=math.degrees(math.atan2(-d.x,d.z))%360.0
        pitch=math.degrees(math.asin(max(-1.0,min(1.0,-d.y))))
        o.data.sensor_fit='VERTICAL'
        fov=math.degrees(o.data.angle_y)
        key=f'ltcam_{i}_angle{j}' if j>=0 else f'ltcam_{i}_yaw'
        old=float(root.get(key,yaw))
        if abs(old-360.0)<1e-3 and min(yaw,360.0-yaw)<0.01: yaw=360.0      # keep retail's 360
        root[key]=round(yaw,4)
        if j<=0:                                   # first angle drives the shared pitch / fov
            root[f'ltcam_{i}_pitch']=round(pitch,4); root[f'ltcam_{i}_fov']=round(fov,4)
    return len(cams)


class LTIMESH_OT_StageCameraLoad(bpy.types.Operator):
    """Read the stage camera settings from level.db.bin next to track.ltimesh"""
    bl_idname='ltimesh.stage_camera_load'; bl_label='Load Camera Settings'
    def execute(self,context):
        from . import stage_export, level_db
        root=stage_export.stage_root(context)
        if root is None:
            self.report({'ERROR'},'Import a stage first, then select any part of it'); return{'CANCELLED'}
        path=_stage_camera_path(root)
        if not os.path.isfile(path):
            self.report({'ERROR'},f'level.db.bin not found next to track.ltimesh ({path})'); return{'CANCELLED'}
        try: cams=level_db.read(path)
        except Exception as e:
            self.report({'ERROR'},f'level.db.bin: {e}'); return{'CANCELLED'}
        if not cams:
            self.report({'ERROR'},'No stage camera found in level.db.bin'); return{'CANCELLED'}
        for k in [k for k in root.keys() if k.startswith('ltcam_')]: del root[k]
        root['ltcam_layout']=json.dumps([{'offset':c['offset'],'class':c['class'],'name':c['name'],
                                          'angles':len(c['angles'])} for c in cams])
        for i,c in enumerate(cams):
            for key,val in c['values'].items(): root[f'ltcam_{i}_{key}']=float(val)
            for j,a in enumerate(c['angles']): root[f'ltcam_{i}_angle{j}']=float(a)
        n=_sync_game_cameras(context,root)
        self.report({'INFO'},f'Loaded {len(cams)} camera(s) from level.db.bin; {n} Blender camera(s) show the game view')
        return{'FINISHED'}


class LTIMESH_OT_StageCameraSave(bpy.types.Operator):
    """Write the edited camera settings into level.db.bin (a .bak copy is kept)"""
    bl_idname='ltimesh.stage_camera_save'; bl_label='Save Camera Settings'
    def execute(self,context):
        from . import stage_export, level_db
        root=stage_export.stage_root(context)
        if root is None or 'ltcam_layout' not in root:
            self.report({'ERROR'},'Load the camera settings first'); return{'CANCELLED'}
        path=_stage_camera_path(root)
        _read_game_cameras(root)          # the Blender cameras are the source of fov / pitch / angles
        layout=json.loads(root['ltcam_layout']); cams=[]
        for i,c in enumerate(layout):
            values={key:float(root[f'ltcam_{i}_{key}']) for key,_o,_l,_k in level_db.FIELDS[c['class']]
                    if f'ltcam_{i}_{key}' in root}
            angles=[float(root[f'ltcam_{i}_angle{j}']) for j in range(c['angles']) if f'ltcam_{i}_angle{j}' in root]
            cams.append({'offset':c['offset'],'class':c['class'],'name':c['name'],'values':values,'angles':angles})
        try:
            if not os.path.isfile(path+'.bak'): shutil.copyfile(path,path+'.bak')
            report=level_db.write(path,path,cams)
        except Exception as e:
            self.report({'ERROR'},f'level.db.bin: {e}'); return{'CANCELLED'}
        for line in report: print('[ltimesh camera]',line)
        self.report({'INFO'},'Saved camera settings to level.db.bin')
        return{'FINISHED'}


class LTIMESH_PT_StageCameraPanel(bpy.types.Panel):
    bl_label='Stage Camera (level.db.bin)'; bl_idname='LTIMESH_PT_stage_camera'
    bl_space_type='VIEW_3D'; bl_region_type='UI'; bl_category='SuperSlam'; bl_options={'DEFAULT_CLOSED'}
    @classmethod
    def poll(cls,context):
        from . import stage_export
        try: return stage_export.stage_root(context) is not None
        except Exception: return False
    def draw(self,context):
        from . import stage_export, level_db
        layout=self.layout; root=stage_export.stage_root(context)
        row=layout.row(align=True)
        row.operator(LTIMESH_OT_StageCameraLoad.bl_idname,icon='IMPORT')
        row.operator(LTIMESH_OT_StageCameraSave.bl_idname,icon='FILE_TICK')
        if 'ltcam_layout' not in root:
            layout.label(text='Load to edit field of view, pitch, angles and distances',icon='INFO'); return
        for i,c in enumerate(json.loads(root['ltcam_layout'])):
            box=layout.box(); box.label(text=c['name'],icon='CAMERA_DATA')
            cams=[o for o in root.children if o.type=='CAMERA' and o.get('ltcam_index')==i]
            if cams:
                sub=box.box()
                sub.label(text='View, pitch and field of view come from these cameras:',icon='VIEW_CAMERA')
                for o in sorted(cams,key=lambda o:int(o['ltcam_angle'])):
                    sub.label(text=f'  {o.name}',icon='OUTLINER_OB_CAMERA')
                sub.label(text='Select one and press Ctrl+Numpad 0 to look through it.')
                sub.label(text='Rotate it to aim, change its Focal Length for the zoom.')
            for key,_off,label,_kind in level_db.FIELDS[c['class']]:
                if cams and key in ('fov','pitch','yaw'): continue
                if f'ltcam_{i}_{key}' in root: box.prop(root,f'["ltcam_{i}_{key}"]',text=label)
            if c['angles'] and not cams:
                col=box.column(align=True); col.label(text='Camera angles around the stage (deg)')
                for j in range(c['angles']):
                    if f'ltcam_{i}_angle{j}' in root: col.prop(root,f'["ltcam_{i}_angle{j}"]',text=f'Angle {j+1}')
        layout.label(text='Camera position is a preview; the game follows the players',icon='INFO')
        layout.label(text='Distance/height/offset names are best guesses',icon='QUESTION')


_CL=(LTIMESH_OT_Import,LTIMESH_OT_Export,LTIMESH_OT_ExportStage,LTIMESH_OT_RestoreStageMarkers,LTIMESH_OT_ExportLegacy,
     LTIMESH_OT_ExportLevelBin,LTIMESH_OT_ExportObjectBin,LTIMESH_OT_ExportSongBin,LTIMESH_OT_ImportPlayerDB,LTIMESH_OT_ExportPlayerDB,
     LTIMESH_OT_ObjectSelectLinked,LTIMESH_OT_ObjectToggleNodes,LTIMESH_OT_PlayerRegionSelect,LTIMESH_OT_PlayerRegionToggle,
     LTIMESH_OT_SongClipEdit,LTIMESH_OT_SongAnimationLoad,LTIMESH_OT_SongAnimationSave,LTIMESH_OT_SongAnimationReset,
     LTIMESH_OT_AnimationPicker,LTIMESH_OT_NativeAnimationImport,LTIMESH_OT_NativeActionSave,
     LTIMESH_OT_ActionNew,LTIMESH_OT_ActionImportProject,LTIMESH_OT_ActionExportProject,
     LTIMESH_OT_HitboxCreate,LTIMESH_OT_HitboxToggle,LTIMESH_OT_HitboxSelect,LTIMESH_OT_HitboxDelete,LTIMESH_OT_HitboxExportJSON,LTIMESH_OT_HitboxImportJSON,
     LTIMESH_OT_ExportHavokXML,
     LTIMESH_OT_TexpackExtractAll,LTIMESH_OT_TexpackAddReplace,LTIMESH_OT_TexpackAddAnimation,
     LTIMESH_OT_TexpackRename,LTIMESH_OT_TexpackDelete,LTIMESH_OT_TexpackCreateAnimation,LTIMESH_OT_TextureAnimationRefresh,
     LTIMESH_OT_InitMaterialProps,LTIMESH_OT_RebuildMaterialPreview,
     LTIMESH_OT_HavokToggleVisibility,LTIMESH_OT_HavokToggleCollection,
     LTIMESH_OT_HavokSelectBody,LTIMESH_OT_HavokEnableDirectMesh,
     LTIMESH_OT_HavokReplaceCollisionFromMesh,LTIMESH_OT_HavokCreateCollisionFromMesh,
     LTIMESH_OT_HavokSelectPart,LTIMESH_OT_TextureBrowser,
     LTIMESH_PT_MainPanel,LTIMESH_PT_ObjectBinPanel,LTIMESH_PT_SongBinPanel,LTIMESH_PT_PlayerDBPanel,
     LTIMESH_PT_HitboxPanel,LTIMESH_PT_MaterialPanel,
     LTIMESH_PT_HavokPanel,LTIMESH_PT_TexturePanel,
     LTIMESH_OT_StageCameraLoad,LTIMESH_OT_StageCameraSave,LTIMESH_PT_StageCameraPanel)

def register():
    for c in _CL: bpy.utils.register_class(c)
    for c in _gamecube.CLASSES: bpy.utils.register_class(c)
    for c in _ps2.CLASSES: bpy.utils.register_class(c)
    for c in _apkf.CLASSES: bpy.utils.register_class(c)
    for c in _xbmesh.CLASSES: bpy.utils.register_class(c)
    bpy.types.Material.ltimesh_material_function=EnumProperty(
        name='Game material function',items=_GAME_MATERIAL_FUNCTION_ITEMS,default='shreksimple',update=_material_function_update)
    bpy.types.Material.ltimesh_skin_texture_set=EnumProperty(
        name='ShrekSkin preview set',items=_SHREKSKIN_TEXTURE_SET_ITEMS,default='0',
        update=_material_preview_property_update)
    bpy.types.Material.ltimesh_reflection_strength=FloatProperty(
        name='Reflection strength',default=0.18,min=0.0,max=1.0,
        description=('Reflection strength in Blender and in game. For new texture pairs the exporter '
                     'darkens a copy of the reflection map so ShrekSkin adds about half this value '
                     '(0.18 = retail-like). Untouched game materials keep their original look'),
        update=_material_preview_property_update)
    bpy.types.Material.ltimesh_use_reflection=BoolProperty(
        name='Use reflection preview',default=False,
        update=_material_preview_property_update)
    bpy.types.Material.ltimesh_texture_animation_loop=BoolProperty(
        name='Loop animated texture preview',default=True,update=lambda self,context:_refresh_animated_texture_nodes(getattr(context,'scene',None),True))
    bpy.types.Material.ltimesh_texture_animation_preview=BoolProperty(
        name='Show animated texture preview',default=True,
        update=lambda self,context:_rebuild_material_nodes(self,'',str(self.get('ltimesh_texpack_source','') or '')))
    bpy.types.Material.ltimesh_animation_preview_mode=EnumProperty(
        name='Animated texture preview',items=(
            ('ADD','Add over diffuse','Add the animated colour over diffuse'),
            ('SCREEN','Screen over diffuse','Screen-blend the animated colour'),
            ('EMISSION','Emission','Use the animated colour as emission'),
            ('REFLECTION','Reflection only','Use it only as coat/specular input')),
        default='ADD',update=lambda self,context:_rebuild_material_nodes(self,'',str(self.get('ltimesh_texpack_source','') or '')))
    bpy.types.Material.ltimesh_animation_strength=FloatProperty(
        name='Animated effect strength',default=0.65,min=0.0,max=2.0,
        update=lambda self,context:_rebuild_material_nodes(self,'',str(self.get('ltimesh_texpack_source','') or '')))
    bpy.types.Object.ltimesh_hitbox_role=EnumProperty(
        name='Hitbox role',items=_HITBOX_ROLE_ITEMS,default='HURT',update=_update_hitbox_properties)
    bpy.types.Object.ltimesh_hitbox_shape=EnumProperty(
        name='Hitbox shape',items=_HITBOX_SHAPE_ITEMS,default='CAPSULE',update=_update_hitbox_properties)
    bpy.types.Object.ltimesh_hitbox_radius=FloatProperty(name='Hitbox radius',default=0.15,min=0.001,update=_update_hitbox_properties)
    bpy.types.Object.ltimesh_hitbox_length=FloatProperty(name='Hitbox length',default=0.5,min=0.001,update=_update_hitbox_properties)
    bpy.types.Object.ltimesh_hitbox_size_x=FloatProperty(name='Hitbox X',default=0.3,min=0.001,update=_update_hitbox_properties)
    bpy.types.Object.ltimesh_hitbox_size_y=FloatProperty(name='Hitbox Y',default=0.3,min=0.001,update=_update_hitbox_properties)
    bpy.types.Object.ltimesh_hitbox_size_z=FloatProperty(name='Hitbox Z',default=0.3,min=0.001,update=_update_hitbox_properties)
    bpy.types.Object.ltimesh_havok_storage_mode=EnumProperty(
        name='Storage collision export',items=_HAVOK_STORAGE_MODE_ITEMS,default='PRESERVE_MOPP')
    bpy.types.Object.ltimesh_havok_body_role=EnumProperty(
        name='Havok body role',items=_HAVOK_BODY_ROLE_ITEMS,default='STATIC_COLLISION',update=_update_havok_body_role)
    bpy.types.Scene.ltimesh_havok_filter=StringProperty(name='Havok filter',default='')
    bpy.types.Scene.ltimesh_havok_page=IntProperty(name='Havok page',default=0,min=0)
    bpy.types.Scene.ltimesh_texture_filter=StringProperty(name='Texture filter',default='')
    bpy.types.Scene.ltimesh_texture_page=IntProperty(name='Texture page',default=0,min=0)
    bpy.types.Scene.ltimesh_hitbox_filter=StringProperty(name='Hitbox filter',default='')
    bpy.types.Scene.ltimesh_hitbox_page=IntProperty(name='Hitbox page',default=0,min=0)
    bpy.types.Scene.ltimesh_song_active_clip=EnumProperty(name='Animation',items=_song_clip_enum_items)
    bpy.types.Scene.ltimesh_song_edit_source=EnumProperty(name='Animation data',items=_song_clip_enum_items)
    bpy.types.Scene.ltimesh_song_loaded_clip=IntProperty(name='Loaded animation',default=-1,min=-1)
    bpy.types.Scene.ltimesh_song_edit_speed=FloatProperty(name='Playback speed',default=1.0,min=0.001,max=100.0)
    bpy.types.Scene.ltimesh_song_edit_flags=StringProperty(name='Flags',default='0x00000000',description='Unsigned 32-bit flags; decimal or 0x hexadecimal')
    bpy.types.Scene.ltimesh_song_edit_slot=IntProperty(name='Slot',default=-1)
    bpy.types.Scene.ltimesh_song_show_advanced=BoolProperty(name='Advanced animation settings',default=False)
    bpy.types.Scene.ltimesh_player_filter=StringProperty(name='Player region filter',default='')
    bpy.types.Scene.ltimesh_player_page=IntProperty(name='Player region page',default=0,min=0)
    bpy.types.Scene.ltimesh_player_show_list=BoolProperty(name='Browse attacks',default=False)
    bpy.types.Scene.ltimesh_player_show_advanced=BoolProperty(name='Raw attack fields',default=False)
    bpy.types.Scene.ltimesh_hitbox_show_list=BoolProperty(name='Browse hitboxes',default=False)
    bpy.types.Scene.ltimesh_hitbox_show_project_tools=BoolProperty(name='Hitbox project tools',default=False)
    _install_ltimesh_handlers()

def unregister():
    _remove_ltimesh_handlers()
    for owner,name in ((bpy.types.Material,'ltimesh_material_function'),
                       (bpy.types.Material,'ltimesh_skin_texture_set'),
                       (bpy.types.Material,'ltimesh_reflection_strength'),
                       (bpy.types.Material,'ltimesh_use_reflection'),
                       (bpy.types.Material,'ltimesh_texture_animation_loop'),
                       (bpy.types.Material,'ltimesh_texture_animation_preview'),
                       (bpy.types.Material,'ltimesh_animation_preview_mode'),
                       (bpy.types.Material,'ltimesh_animation_strength'),
                       (bpy.types.Object,'ltimesh_hitbox_role'),
                       (bpy.types.Object,'ltimesh_hitbox_shape'),
                       (bpy.types.Object,'ltimesh_hitbox_radius'),
                       (bpy.types.Object,'ltimesh_hitbox_length'),
                       (bpy.types.Object,'ltimesh_hitbox_size_x'),
                       (bpy.types.Object,'ltimesh_hitbox_size_y'),
                       (bpy.types.Object,'ltimesh_hitbox_size_z'),
                       (bpy.types.Object,'ltimesh_havok_storage_mode'),
                       (bpy.types.Object,'ltimesh_havok_body_role'),
                       (bpy.types.Scene,'ltimesh_havok_filter'),
                       (bpy.types.Scene,'ltimesh_havok_page'),
                       (bpy.types.Scene,'ltimesh_texture_filter'),
                       (bpy.types.Scene,'ltimesh_texture_page'),
                       (bpy.types.Scene,'ltimesh_hitbox_filter'),
                       (bpy.types.Scene,'ltimesh_hitbox_page'),
                       (bpy.types.Scene,'ltimesh_song_active_clip'),
                       (bpy.types.Scene,'ltimesh_song_edit_source'),
                       (bpy.types.Scene,'ltimesh_song_loaded_clip'),
                       (bpy.types.Scene,'ltimesh_song_edit_speed'),
                       (bpy.types.Scene,'ltimesh_song_edit_flags'),
                       (bpy.types.Scene,'ltimesh_song_edit_slot'),
                       (bpy.types.Scene,'ltimesh_song_show_advanced'),
                       (bpy.types.Scene,'ltimesh_player_filter'),
                       (bpy.types.Scene,'ltimesh_player_page'),
                       (bpy.types.Scene,'ltimesh_player_show_list'),
                       (bpy.types.Scene,'ltimesh_player_show_advanced'),
                       (bpy.types.Scene,'ltimesh_hitbox_show_list'),
                       (bpy.types.Scene,'ltimesh_hitbox_show_project_tools')):
        if hasattr(owner,name): delattr(owner,name)
    for c in reversed(_xbmesh.CLASSES): bpy.utils.unregister_class(c)
    for c in reversed(_apkf.CLASSES): bpy.utils.unregister_class(c)
    for c in reversed(_ps2.CLASSES): bpy.utils.unregister_class(c)
    for c in reversed(_gamecube.CLASSES): bpy.utils.unregister_class(c)
    for c in reversed(_CL): bpy.utils.unregister_class(c)
if __name__=='__main__': register()
