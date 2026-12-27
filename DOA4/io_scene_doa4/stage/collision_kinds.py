"""Kinds of floors and walls: names, colours and values."""

from collections import Counter

import bpy
import numpy as np


# The game's value for a drop into the stage below (v4.1.5), 0.7 m under the floor. In an added stage doa4mods makes it
# open space (a free fall); in the game's own stages the fighters go over it as over a low railing.
# Ninja Hideout's (0x2323, 0x2B000100; v4.1.4) are doors and windows: thrown straight through
COLL_DROP_VALUE = (0x2626, 0x00000100)
COLL_DROP_HEIGHT = -0.7


# The collision types offered in the panel: what each one writes.
# Floors, stairs and ceilings are the same game data (floor triangles; the
# fighter code walks them by height): the shape decides, and the triangle
# flag (area) is taken from the nearest existing floor of the section. Wall
# values are the ones the shipped stages use most (COLL_WALL_KNOWN).
COLL_TYPES = (
    ('FLOOR', "Floor", "The ground fighters stand on. Only faces that point up are used", 'floor', None),
    ('STAIRS', "Stairs / slope", "Steps become one smooth ramp, as in the game's own stairs", 'floor', None),
    # The old 'Ceiling' (downward floor triangles) is gone - the floor
    # query takes the highest triangle, so it was a second floor, not a ceiling
    ('CEILING2', "Ceiling", "A ceiling. Only faces that point down are used. Works on MK, NY, RN and unused stages, and "
     "needs the doa4mods plugin",
     'floor', None),
    ('WALL', "Low wall", "A low wall or ledge. Knocked fighters fall over it. For a wall that stops them use Wall", 'wall', (0x1A1A, 0x7F000100)),
    # Shipped walls that stop fighters are kind 10 (TC 112 edges, MK 150,
    # SAF 42, DS 31, NY2 7 ... 12 stages, all 1010 / 7F000100); NY's stage code
    # switches kinds 10-27 on. 1A (and 1A with id FF, 3.90.12/13) went over.
    ('SOLID', "Invisible wall", "Stops fighters where nothing is seen, such as the edge of the sea", 'wall', (0x1010, 0x7F000100)),
    # RAY's real wall is kind 25 with id bit 80 (knock test mode 2) and its
    # points 2.7 m up: the knock test (82557650) needs both points >= 1.2 m above the
    # ground there, so new fence-kind wall edges take the face's top height.
    # Kinds 12/13 are the only walls the knock test 82557650 always takes as
    # a wall (no height / fence check); 1212:7F000100 is in 14 stages (BRI CP DS KYN ...)
    ('HARDWALL', "Wall", "A normal wall that fighters slam into", 'wall', (0x1212, 0x7F000100)),
    ('RAYWALL', "RAY wall", "The wall of the RAY stage. On NY fighters fall over it instead, so use Wall there",
     'wall', (0x2525, 0x80000100)),
    # MK / TC / CP railings are kind 1F with the edge at the rail top and
    # floor on both sides (knocked fighters go over and land); 1717 stays in the list
    ('FENCE', "Fence / railing", "Knocked fighters go over it and land behind it. Its top must be lower than 1.2 m, or it acts "
     "as a wall. If there is no floor behind it, a strip of 2 m is made", 'wall', (0x1F1F, 0x00000100)),
    # Needs doa4mods 1.17 (it answers for new stages as Ninja Hideout does)
    ('DROP', "Drop edge", "An open edge: fighters who are knocked over it fall to the stage below. The stage needs another stage below it, or it acts as a wall",
     'wall', COLL_DROP_VALUE),
    ('BREAKABLE', "Breakable wall", "A wall that is gone once the stage is broken", 'wall',
     None),
    ('LIMIT', "Outer limit", "The invisible end of the stage", 'wall', (0xFEFE, 0x7F010100)),
    ('OPEN', "Open edge", "An edge without a wall. Fighters walk through", 'wall',
     (0x00FF, 0x7F010100)),
    # Upper byte = floor status. A hit asks for it (82514474 -> 82567E50): on 5, 6 or 9 the fighter plays the
    # slipping reaction (number + 0xCA). 6 is what the game's water has (0603 BRI CP DS MK2 SAF) and MK / TC / TS
    # use without water (0600). Last in the list: the numbers of the others are stored in .blend files
    ('SLIPPERY', "Slippery floor", "Ground where fighters slip when they are hit, like water, snow and ice", 'floor', 0x0600),
)


# --- Collision editor (DOA4 > Collision) -------------------------------------

def _coll_objects(context):
    col = None
    ob = context.active_object
    roots = [c for c in bpy.data.collections if c.get('DOA_TPR_FILE')]
    for c in roots:
        if ob is not None and ob.name in c.all_objects:
            col = c
    if col is None and len(roots) == 1:
        col = roots[0]
    objs = col.all_objects if col is not None else bpy.data.objects
    return [o for o in objs if o.type == 'MESH' and o.get('DOA_COLL_KIND') in ('mesh', 'outline')
            and o.get('DOA_COLL_SECTION') is not None]


def _coll_face_kind(me):
    """Per face: 0 floor (normal up within 18 deg), 1 slope, 2 wall,
    3 overhang, 4 ceiling - in Blender axes (Z up)."""
    out = []
    for p in me.polygons:
        nz = p.normal.z
        out.append(0 if nz > 0.95 else 1 if nz > 0.2 else 2 if nz > -0.2 else 3 if nz > -0.95 else 4)
    return out


def _coll_check(floor_ob, wall_obs):
    """Report on one collision floor: faces by kind, stair steps (open
    floor edges with another floor edge right above / below), open edges
    with no wall along them. Selects the unwalled edges."""
    me = floor_ob.data
    kinds = Counter(_coll_face_kind(me))
    face_count = {}
    for p in me.polygons:
        for k in p.edge_keys:
            face_count[k] = face_count.get(k, 0) + 1
    vco = [v.co.copy() for v in me.vertices]
    open_edges = [k for k, n in face_count.items() if n == 1]
    xy = lambda v: (round(v.x, 2), round(v.y, 2))
    by_xy = {}
    for k in open_edges:
        by_xy.setdefault(frozenset((xy(vco[k[0]]), xy(vco[k[1]]))), []).append(k)
    steps = sum(1 for k in open_edges if len(by_xy[frozenset((xy(vco[k[0]]), xy(vco[k[1]])))]) > 1)
    segs = []
    for w in wall_obs:
        wm = w.data
        for e in wm.edges:
            a, b = wm.vertices[e.vertices[0]].co, wm.vertices[e.vertices[1]].co
            segs.append((a.x, a.y, b.x, b.y))

    def covered(p):
        for ax, ay, bx, by in segs:
            dx, dy = bx - ax, by - ay
            L2 = dx * dx + dy * dy
            t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((p.x - ax) * dx + (p.y - ay) * dy) / L2))
            if (ax + t * dx - p.x) ** 2 + (ay + t * dy - p.y) ** 2 < 0.05 ** 2:
                return True
        return False
    unwalled = []
    for k in open_edges:
        if len(by_xy[frozenset((xy(vco[k[0]]), xy(vco[k[1]])))]) > 1:
            continue
        mid = (vco[k[0]] + vco[k[1]]) / 2
        if not (covered(vco[k[0]]) and covered(vco[k[1]]) and covered(mid)):
            unwalled.append(k)
    # select the unwalled edges (through bmesh: setting MeshEdge.select on a
    # mesh without selection layers crashes Blender 5)
    import bmesh
    sel = {frozenset(k) for k in unwalled}
    bm = bmesh.new()
    bm.from_mesh(me)
    for f in bm.faces:
        f.select = False
    for e in bm.edges:
        e.select = False
    for v in bm.verts:
        v.select = False
    for e in bm.edges:
        if frozenset(v.index for v in e.verts) in sel:
            e.select = True
            for v in e.verts:
                v.select = True
    bm.to_mesh(me)
    bm.free()
    return {"floors": kinds[0], "slopes": kinds[1], "walls": kinds[2], "overhangs": kinds[3],
            "ceilings": kinds[4], "open_edges": len(open_edges), "steps": steps, "unwalled": len(unwalled),
            "wall_edges": len(segs)}


SURFACE_COLORS = ((0.2, 0.75, 0.25, 1.0), (0.95, 0.8, 0.15, 1.0), (0.9, 0.2, 0.15, 1.0),
                  (0.8, 0.35, 0.8, 1.0), (0.2, 0.4, 0.95, 1.0))


# --- collision as materials (the cdcEditor way) ------------------
# Each collision section imports into its own collection as plain meshes:
#   floor triangles split by what they are - Floors, Slopes & stairs, Steep
#   faces, Ceilings (the same part of the file; merged again on export) -
#   and the wall edges as wall FACES standing on the floor, front towards
#   the walkable side, split by behaviour: Walls, Drop edges, Breakables &
#   fences (edges that change with the stage's state), Outer limits.
# Every collision value is a material (semi-transparent colour): assign it
# to faces like any material; "Add Type" lists every value of all 33
# stages. Edit with ordinary mesh tools.
#
# What the values are (doa4.xex):
# * Triangle flags: high byte = area. The material query (82E76500 vtable
#   +0x38, 82553D98) returns it; < 0x0F is a fighting area (multi-level
#   stages number their levels), 0x0F+ is outside the play area. Low byte:
#   surface bits; with 0x80 the query reports no area.
# * Wall edge {a, b, angle, kind A, kind B, id, state A, state B, 0}: per
#   edge 82557480 picks the live kind (record +0x0B) from the stage's state
#   mask (82E764F0; RAY's start sets state 1, the normal round): states
#   equal and 0 -> kind A always; equal -> kind A while that state is on;
#   different -> kind A in state A, kind B in state B, else nothing. That is
#   how breakable walls / fences switch (intact -> broken). Kinds the code
#   tests by name: 0 = no wall, 0x0F / 0xFE = open / outer limit, 0x12 and
#   0x13 = drop edges (82557650 answers 'drop' at once; other kinds by the
#   floor height on each side), 0x22 / 0x26 / 0x27 = BRI's ropes (1 m high),
#   0x14 0x15 0x17 0x18 0x1F 0x20 0x23 0x24 0x25 0x27 0x2F = a group the
#   fighter code handles per stage (825571A0).

COLL_FLOOR_KNOWN = (
    (0x0000, 'BRI CP DS HEL KYN KYO MK MK2 NY NY2 PRO RN SAF TC TS TS2'),
    (0x0001, 'BRI KYN KYO NY TS'),
    (0x0002, 'HEL RAY RN'),
    (0x0006, 'SAF'),
    (0x0007, 'MK2'),
    (0x0008, 'BRI DS KYN KYO MK NY2 SAF TS'),
    (0x000A, 'RAY'),
    (0x000B, 'MK NY TC'),
    (0x000C, 'SAF'),
    (0x0080, 'BAB BRI CP DS HEL KYN KYO MK MK2 NY NY2 PRO RN SAF TC TS TS2'),
    (0x0081, 'BRI KYN KYO NY TS'),
    (0x0082, 'CP RN'),
    (0x0086, 'SAF'),
    (0x0087, 'MK2'),
    (0x0088, 'BRI DS KYN KYO MK NY2 SAF TS'),
    (0x008B, 'MK NY RN'),
    (0x008C, 'SAF'),
    (0x0400, 'MK'),
    (0x0480, 'MK'),
    (0x0600, 'MK TC TS'),
    (0x0603, 'BRI CP DS MK2 SAF'),
    (0x060C, 'MK2'),
    (0x0683, 'BRI DS KYN KYO MK2 SAF'),
    (0x068C, 'MK2'),
    (0x0700, 'MK SAF TC TS'),
    (0x0780, 'SAF'),
    (0x0802, 'BO'),
    (0x080C, 'BO'),
    (0x0882, 'BO'),
    (0x0A00, 'MK NY RN'),
    (0x0D00, 'MK NY RN'),
    (0x0E00, 'MK NY RN'),
    (0x1680, 'BRI'),
    (0x1780, 'PRO'),
    (0x1C80, 'DS'),
    (0x2100, 'MK'),
    (0x2580, 'PRO'),
    (0x258A, 'RAY'),
    (0x2680, 'BRI'),
)
COLL_WALL_KNOWN = (
    (0x001F, 0x29010C00, 'MK'),
    (0x001F, 0x2A0C0100, 'MK'),
    (0x0022, 0x24010B00, 'MK'),
    (0x0022, 0x260B0100, 'MK'),
    (0x0022, 0x2C0B0100, 'MK'),
    (0x0022, 0x2E010B00, 'MK'),
    (0x0023, 0x00010000, 'MK TS'),
    (0x0023, 0x00010200, 'TS'),
    (0x0023, 0x00010400, 'MK'),
    (0x0023, 0x00020000, 'MK'),
    (0x0023, 0x00020100, 'MK'),
    (0x0023, 0x01010000, 'MK TS'),
    (0x0023, 0x01010200, 'TS'),
    (0x0023, 0x01010400, 'MK'),
    (0x0023, 0x01070000, 'MK'),
    (0x0023, 0x01070100, 'MK'),
    (0x0023, 0x02020100, 'TS'),
    (0x0023, 0x02040100, 'MK'),
    (0x0023, 0x02070000, 'MK'),
    (0x0023, 0x02070100, 'MK'),
    (0x0023, 0x03010000, 'MK'),
    (0x0023, 0x03010500, 'MK'),
    (0x0023, 0x03010700, 'NY'),
    (0x0023, 0x040B0100, 'NY'),
    (0x0023, 0x05010B00, 'NY'),
    (0x0023, 0x08010E00, 'NY'),
    (0x0023, 0x09010500, 'NY'),
    (0x0023, 0x0A010600, 'NY'),
    (0x0023, 0x0D010200, 'MK'),
    (0x0023, 0x0E010300, 'MK'),
    (0x0023, 0x0F010000, 'MK'),
    (0x0023, 0x0F010400, 'NY'),
    (0x0023, 0x0F010500, 'MK'),
    (0x0023, 0x0F030100, 'MK'),
    (0x0023, 0x10010200, 'MK'),
    (0x0023, 0x10010900, 'NY'),
    (0x0023, 0x10040100, 'MK'),
    (0x0023, 0x11010800, 'MK NY'),
    (0x0023, 0x11020100, 'MK'),
    (0x0023, 0x12080100, 'MK'),
    (0x0023, 0x13010000, 'MK'),
    (0x0023, 0x13010300, 'MK'),
    (0x0023, 0x13010900, 'MK'),
    (0x0023, 0x14030100, 'MK'),
    (0x0023, 0x14090100, 'MK'),
    (0x0023, 0x15010000, 'MK'),
    (0x0023, 0x15010600, 'MK'),
    (0x0023, 0x15010A00, 'MK'),
    (0x0023, 0x150A0100, 'NY'),
    (0x0023, 0x16010A00, 'NY'),
    (0x0023, 0x16060100, 'MK'),
    (0x0023, 0x160A0100, 'MK'),
    (0x0023, 0x17010C00, 'NY'),
    (0x0023, 0x17050100, 'MK'),
    (0x0023, 0x18010700, 'MK'),
    (0x0023, 0x180D0100, 'NY'),
    (0x0023, 0x19010000, 'MK'),
    (0x0023, 0x19010D00, 'NY'),
    (0x0023, 0x1A010800, 'MK'),
    (0x0023, 0x1B080100, 'MK'),
    (0x0023, 0x1C010000, 'MK'),
    (0x0023, 0x1C010900, 'MK'),
    (0x0023, 0x1D090100, 'MK'),
    (0x0023, 0x1D0C0100, 'NY'),
    (0x0023, 0x1E010000, 'MK'),
    (0x0023, 0x1E010A00, 'MK'),
    (0x0023, 0x1E0E0100, 'NY'),
    (0x0023, 0x1F010B00, 'MK'),
    (0x0023, 0x1F0A0100, 'MK'),
    (0x0023, 0x200B0100, 'MK'),
    (0x0023, 0x21010700, 'MK'),
    (0x0023, 0x22010000, 'MK'),
    (0x0023, 0x22010600, 'MK'),
    (0x0023, 0x23060100, 'MK'),
    (0x0023, 0x24050100, 'MK'),
    (0x0023, 0x2C010200, 'NY'),
    (0x0023, 0x2E010300, 'NY'),
    (0x0023, 0x2F030100, 'NY'),
    (0x0023, 0x30040100, 'NY'),
    (0x0023, 0x32060100, 'NY'),
    (0x0023, 0x33070100, 'NY'),
    (0x0023, 0x34080100, 'NY'),
    (0x0023, 0x35090100, 'NY'),
    (0x0023, 0x36020100, 'NY'),
    (0x0023, 0x37050100, 'NY'),
    (0x0024, 0x00070000, 'NY'),
    (0x0024, 0x00090000, 'NY'),
    (0x0024, 0x000A0000, 'NY'),
    (0x0024, 0x000B0000, 'NY'),
    (0x0024, 0x000C0000, 'NY'),
    (0x0024, 0x000D0000, 'NY'),
    (0x0024, 0x01020000, 'NY'),
    (0x0024, 0x01020100, 'NY'),
    (0x0024, 0x02010700, 'NY'),
    (0x0024, 0x06060000, 'NY'),
    (0x0024, 0x06060100, 'NY'),
    (0x0024, 0x07010600, 'NY'),
    (0x0024, 0x0B040000, 'NY'),
    (0x0024, 0x0B040100, 'NY'),
    (0x0024, 0x0C010400, 'NY'),
    (0x0024, 0x0D050000, 'NY'),
    (0x0024, 0x0D050100, 'NY'),
    (0x0024, 0x0E010500, 'NY'),
    (0x0024, 0x12080000, 'NY'),
    (0x0024, 0x12080100, 'NY'),
    (0x0024, 0x13010800, 'NY'),
    (0x0024, 0x14010900, 'NY'),
    (0x0024, 0x1A0A0100, 'NY'),
    (0x0024, 0x1B010D00, 'NY'),
    (0x0024, 0x1C0C0100, 'NY'),
    (0x0024, 0x1F0E0000, 'NY'),
    (0x0024, 0x1F0E0100, 'NY'),
    (0x0024, 0x20010E00, 'NY'),
    (0x0024, 0x21030000, 'NY'),
    (0x0024, 0x21030100, 'NY'),
    (0x0024, 0x22010C00, 'NY'),
    (0x0024, 0x230D0100, 'NY'),
    (0x0024, 0x240B0100, 'NY'),
    (0x0024, 0x25010B00, 'NY'),
    (0x0024, 0x26090100, 'NY'),
    (0x0024, 0x28010A00, 'NY'),
    (0x0024, 0x280B0100, 'MK'),
    (0x0024, 0x29070100, 'NY'),
    (0x0024, 0x2A010200, 'NY'),
    (0x0024, 0x2B010B00, 'MK'),
    (0x0024, 0x31010300, 'NY'),
    (0x00FF, 0x7F010100, 'BAB BRI CP DS HEL KYN KYO MK MK2 NY NY2 PRO RAY RN SAF TC TS TS2'),
    (0x00FF, 0x7F020200, 'MK TS'),
    (0x00FF, 0x7F030300, 'MK'),
    (0x00FF, 0x7F040400, 'MK'),
    (0x00FF, 0x7F050500, 'MK'),
    (0x00FF, 0x7F060600, 'MK'),
    (0x00FF, 0x7F070700, 'MK'),
    (0x00FF, 0x7F080800, 'MK'),
    (0x00FF, 0x7F090900, 'MK'),
    (0x00FF, 0x7F0A0A00, 'MK'),
    (0x00FF, 0x7F0B0B00, 'MK'),
    (0x00FF, 0x7F0C0C00, 'MK'),
    (0x06FF, 0x7F010100, 'KYN KYO'),
    (0x07FF, 0x7F010100, 'SAF'),
    (0x08FF, 0x7F010100, 'BO'),
    (0x0D0D, 0x00010100, 'MK NY RN'),
    (0x0E0E, 0x00010100, 'MK NY RN'),
    (0x1010, 0x7F000100, 'BO DS KYN KYO MK MK2 NY2 RN SAF TC TS TS2'),
    (0x1010, 0x7F000C00, 'MK'),
    (0x1212, 0x7F000100, 'BRI CP DS KYN KYO MK MK2 NY NY2 RN SAF TC TS TS2'),
    (0x1212, 0x7F000200, 'MK NY'),
    (0x1212, 0x7F000400, 'NY'),
    (0x1212, 0x7F000600, 'NY'),
    (0x1212, 0x7F000800, 'NY'),
    (0x1212, 0x7F000E00, 'NY'),
    (0x1212, 0xFF000100, 'KYN KYO MK MK2 NY SAF TC TS TS2'),
    (0x1212, 0xFF000300, 'NY'),
    (0x1212, 0xFF000500, 'NY'),
    (0x1616, 0x7F000100, 'BRI KYN KYO NY NY2 RN SAF TS TS2'),
    (0x1717, 0x7F000100, 'CP DS PRO RN TS'),
    (0x1717, 0x7F000200, 'TS'),
    (0x1717, 0xFF000100, 'MK'),
    (0x1A1A, 0x7F000100, 'BRI CP DS KYN KYO MK MK2 NY NY2 RN SAF TC TS TS2'),
    (0x1A1A, 0x7F000200, 'MK'),
    (0x1A1A, 0x7F000300, 'MK'),
    (0x1A1A, 0x7F000400, 'MK'),
    (0x1A1A, 0x7F000500, 'MK'),
    (0x1A1A, 0x7F000600, 'MK'),
    (0x1A1A, 0x7F000700, 'MK'),
    (0x1A1A, 0x7F000800, 'MK'),
    (0x1A1A, 0x7F000900, 'MK'),
    (0x1A1A, 0x7F000A00, 'MK'),
    (0x1A1A, 0x7F000C00, 'MK'),
    (0x1C1C, 0x7F000100, 'BO BRI CP DS MK2 SAF'),
    (0x1F1F, 0x00000100, 'CP DS MK2 NY2 RN SAF TC TS TS2'),
    (0x1F1F, 0x01000100, 'CP NY2 RN SAF TS TS2'),
    (0x1F1F, 0x02000100, 'CP DS MK2 SAF TC'),
    (0x1F1F, 0x03000100, 'CP DS RN SAF TC'),
    (0x1F1F, 0x04000100, 'CP DS KYN KYO MK MK2 TC'),
    (0x1F1F, 0x05000100, 'CP KYN KYO TC'),
    (0x1F1F, 0x06000100, 'CP KYN KYO MK RN TC'),
    (0x1F1F, 0x07000100, 'MK'),
    (0x1F1F, 0x08000100, 'CP MK MK2 TC'),
    (0x1F1F, 0x09000100, 'CP KYN KYO RN TC'),
    (0x1F1F, 0x0A000100, 'CP KYN KYO MK RN'),
    (0x1F1F, 0x0B000100, 'CP RN TC'),
    (0x1F1F, 0x0C000100, 'CP TC'),
    (0x1F1F, 0x0D000100, 'MK2 RN TC'),
    (0x1F1F, 0x0E000100, 'CP RN'),
    (0x1F1F, 0x0F000100, 'RN'),
    (0x1F1F, 0x19000100, 'MK'),
    (0x1F1F, 0x19000700, 'MK'),
    (0x1F1F, 0x1A000100, 'MK'),
    (0x1F1F, 0x1D000100, 'MK'),
    (0x1F1F, 0x1E000100, 'MK'),
    (0x1F1F, 0x1E000B00, 'MK'),
    (0x1F1F, 0x23000100, 'MK'),
    (0x1F1F, 0x27000100, 'NY'),
    (0x1F1F, 0x2D000100, 'MK'),
    (0x1F1F, 0x82000100, 'NY2'),
    (0x1F1F, 0x83000100, 'NY2'),
    (0x1F1F, 0x89000100, 'MK'),
    (0x1F1F, 0x8A000100, 'MK'),
    (0x1F1F, 0x8A000B00, 'MK'),
    (0x1F1F, 0x8E000100, 'MK'),
    (0x1F1F, 0x97000100, 'MK'),
    (0x1F1F, 0x98000B00, 'MK'),
    (0x1F1F, 0xA0000100, 'MK'),
    (0x2121, 0x7F000100, 'MK SAF TC TS'),
    (0x2222, 0x00000100, 'BRI KYN KYO RN TC'),
    (0x2222, 0x01000100, 'DS KYN KYO NY RN TC'),
    (0x2222, 0x02000100, 'KYN KYO TC'),
    (0x2222, 0x03000100, 'DS MK2 TC'),
    (0x2222, 0x04000100, 'TC'),
    (0x2222, 0x05000100, 'MK2'),
    (0x2222, 0x06000100, 'MK2 RN'),
    (0x2222, 0x07000100, 'CP MK2 RN'),
    (0x2222, 0x08000100, 'MK TC'),
    (0x2222, 0x09000100, 'MK MK2 TC'),
    (0x2222, 0x0A000100, 'TC'),
    (0x2222, 0x0B000100, 'MK TC'),
    (0x2222, 0x0C000100, 'MK RN TC'),
    (0x2222, 0x0E000100, 'KYN KYO'),
    (0x2222, 0x1B000100, 'MK'),
    (0x2222, 0x1C000100, 'MK'),
    (0x2222, 0x21000100, 'MK'),
    (0x2222, 0x22000100, 'MK'),
    (0x2323, 0x2B000100, 'NY'),
    (0x2323, 0x2D000100, 'NY'),
    (0x2323, 0x80000100, 'NY'),
    (0x2323, 0x81000100, 'TS'),
    (0x2323, 0x82000100, 'NY'),
    (0x2323, 0x87000100, 'TC'),
    (0x2323, 0x88000100, 'TC'),
    (0x2323, 0x89000100, 'TC'),
    (0x2424, 0x00000100, 'NY'),
    (0x2424, 0x00000700, 'NY'),
    (0x2424, 0x00000900, 'NY'),
    (0x2424, 0x00000A00, 'NY'),
    (0x2424, 0x00000B00, 'NY'),
    (0x2424, 0x00000C00, 'NY'),
    (0x2424, 0x00000D00, 'NY'),
    (0x2424, 0x01000100, 'BRI DS MK2'),
    (0x2424, 0x02000100, 'DS RN'),
    (0x2424, 0x03000100, 'RN'),
    (0x2424, 0x04000100, 'RN'),
    (0x2424, 0x05000100, 'MK RN'),
    (0x2424, 0x07000100, 'RN'),
    (0x2424, 0x08000100, 'RN'),
    (0x2424, 0x0A000100, 'MK2 TC'),
    (0x2424, 0x0B000100, 'MK2'),
    (0x2424, 0x0C000100, 'MK MK2'),
    (0x2424, 0x0D000100, 'MK TC'),
    (0x2424, 0x0E000100, 'MK2'),
    (0x2424, 0x0F000100, 'CP KYN KYO'),
    (0x2525, 0x00000100, 'BAB BO HEL PRO'),
    (0x2525, 0x01000100, 'BAB BO HEL'),
    (0x2525, 0x03000100, 'KYN KYO'),
    (0x2525, 0x07000100, 'KYN KYO'),
    (0x2525, 0x08000100, 'KYN KYO'),
    (0x2525, 0x0C000100, 'KYN KYO'),
    (0x2525, 0x0D000100, 'KYN KYO'),
    (0x2525, 0x10000100, 'KYN KYO'),
    (0x2525, 0x11000100, 'KYN KYO'),
    (0x2525, 0x12000100, 'KYN KYO'),
    (0x2525, 0x13000100, 'KYN KYO'),
    (0x2525, 0x80000100, 'RAY'),
    (0x2525, 0x81000100, 'RAY'),
    (0x2525, 0x8B000100, 'KYN KYO'),
    (0x2626, 0x00000100, 'BRI KYN KYO RN TC'),
    (0x2626, 0x01000100, 'RN TS'),
    (0x2626, 0x02000100, 'RN'),
    (0x2626, 0x03000100, 'MK'),
    (0x2626, 0x04000100, 'TC'),
    (0x2626, 0x05000100, 'RN'),
    (0x2626, 0x06000100, 'TC'),
    (0x2626, 0x07000100, 'TC'),
    (0x2626, 0x0B000100, 'MK'),
    (0x2626, 0x12000100, 'MK'),
    (0x2626, 0x25000100, 'MK'),
    (0x2626, 0x27000100, 'MK'),
    (0x2727, 0x0D000100, 'CP'),
    (0xFEFE, 0x7F010100, 'BAB BO BRI CP DS HEL KYN KYO MK MK2 NY NY2 PRO RN SAF TC TS TS2'),
    (0xFEFE, 0xFF010100, 'KYN KYO NY NY2 RAY SAF TS TS2'),
)
COLL_EDGE18_KNOWN = (
    (0x1000, 'AQU POL'),
    (0x1200, 'AQU POL'),
    (0x1400, 'AQU POL'),
    (0x1700, 'AQU POL'),
    (0x1A00, 'AQU POL'),
    (0x1C00, 'AQU POL'),
    (0xFE00, 'AQU POL'),
)
COLL_WALL_HEIGHT = 2.0


# Wall kinds as the fighter code treats them (record +0x0B, the live kind):
# the movement query (mode 0, 82556544) ignores kinds below 0x0F and 0xFE -
# open edges; mode 1 (823127B0) also lets through COLL_LOW_KINDS - walls a
# fighter can go over; 825571A0 gives COLL_FENCE_KINDS a top height along
# the wall (fences / railings; BRI's 0x22 / 0x26 / 0x27 ropes 1 m); 82557650
# answers 'drop' for 0x12 / 0x13 at once. Any other kind is a full wall.
COLL_LOW_KINDS = {0x10, 0x12, 0x14, 0x16, 0x17, 0x1A, 0x1C, 0x1F, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27}
COLL_FENCE_KINDS = {0x14, 0x15, 0x17, 0x18, 0x1F, 0x20, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x2F}
_COLL_AREA_COLORS = ((0.25, 0.8, 0.3), (0.2, 0.55, 0.95), (0.95, 0.75, 0.15), (0.85, 0.35, 0.85),
                     (0.15, 0.85, 0.85), (0.95, 0.45, 0.2), (0.55, 0.85, 0.2), (0.45, 0.4, 0.95),
                     (0.95, 0.3, 0.5), (0.3, 0.95, 0.6), (0.75, 0.6, 0.35), (0.6, 0.75, 0.95),
                     (0.95, 0.9, 0.5), (0.5, 0.95, 0.95), (0.95, 0.6, 0.85))
COLL_FLOOR_CLASSES = ("Floors", "Stairs & slopes", "Steep faces", "Upper floors & ceilings")
COLL_WALL_CLASSES = ("Walls", "Drop edges", "Breakables (change state)", "Outer limits", "Fences & railings",
                     "Low walls", "Open edges")


def _coll_kind_name(k):
    if k == 0xFE:
        return "outer limit"
    if k < 0x0F:
        return "open edge" if k == 0 else "open edge %X" % k
    if k in (0x12, 0x13):
        return "drop edge %X" % k
    if k in COLL_FENCE_KINDS:
        return "fence %X" % k
    return "wall %X" % k


def _coll_floor_label(v):
    area, low = v >> 8, v & 0xFF
    parts = ["area %d" % area if area < 0x0F else "outside play %02X" % area]
    if area in (5, 6, 9):
        parts.append("slippery")
    if low & 0x80:
        parts.append("no-area bit")
    if low & 0x7F:
        parts.append("bits %02X" % (low & 0x7F))
    return ", ".join(parts)


def _coll_wall_label(t, f=None):
    ka, kb = t >> 8, t & 0xFF
    if f is None:                                  # 0x18 sections: type only
        return _coll_kind_name(ka) if ka == kb else "%s / %s" % (_coll_kind_name(ka), _coll_kind_name(kb))
    i, sa, sb = (f >> 24) & 0xFF, (f >> 16) & 0xFF, (f >> 8) & 0xFF
    if sa == sb == 0:
        s = _coll_kind_name(ka)
    elif sa == sb:
        s = "%s in state %d" % (_coll_kind_name(ka), sa)
    else:
        s = ", ".join(x for x in ("%s in state %d" % (_coll_kind_name(ka), sa) if sa else "",
                                  "%s in state %d" % (_coll_kind_name(kb), sb) if sb else "") if x)
    if i not in (0x7F, 0xFF):
        s += ", id %d" % i
    return s


def _coll_wall_class(t, f):
    """Which wall object an edge record goes to on import."""
    ka, kb = t >> 8, t & 0xFF
    sa, sb = (f >> 16) & 0xFF, (f >> 8) & 0xFF
    if ka == 0xFE:
        return 3
    if (sa != sb and sa and sb) or max(sa, sb) > 1:
        return 2                                   # switches with the stage state
    live = ka if sa == sb or sa else kb
    if live in (0x12, 0x13) or (live == 0x23 and f >> 31):
        return 1
    if live in COLL_FENCE_KINDS:
        return 4
    if live < 0x0F:
        return 6
    return 0


def _coll_floor_classes(V, T):
    """Class of each floor triangle (-1 = repeated corner). The game's
    ground query ignores winding (MK has 360 floor triangles wound
    downwards at ground level), so classes come from the shape and place:
    steep (|ny| < 0.42), ceiling (another floor 1 m or more below it), floor
    (within ~10 degrees of level), else stairs & slopes (RAY's 20 degree
    ring, NY's ramps: the shipped stairs are ramps)."""
    T = np.asarray(T, dtype=np.int64).reshape(-1, 3)
    P = V[T] if len(T) else np.zeros((0, 3, 3))
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]) if len(T) else np.zeros((0, 3))
    L = np.linalg.norm(n, axis=1) if len(T) else np.zeros(0)
    ny = np.abs(n[:, 1]) / np.where(L > 1e-12, L, 1.0)
    cls = np.where(ny >= 0.985, 0, np.where(ny >= 0.42, 1, 2))
    cls[(L <= 1e-12) | (T[:, 0] == T[:, 1]) | (T[:, 1] == T[:, 2]) | (T[:, 0] == T[:, 2])] = -1
    ok = cls >= 0
    flat = np.where(ok & (cls < 2))[0]
    if len(flat):
        x0, z0 = P[flat, 0, 0], P[flat, 0, 2]
        e1x, e1z = P[flat, 1, 0] - x0, P[flat, 1, 2] - z0
        e2x, e2z = P[flat, 2, 0] - x0, P[flat, 2, 2] - z0
        det = e1x * e2z - e2x * e1z
        det = np.where(np.abs(det) > 1e-12, det, np.nan)
        for i in flat:
            c = P[i].mean(0)
            px, pz = c[0] - x0, c[2] - z0
            u = (px * e2z - e2x * pz) / det
            v = (e1x * pz - px * e1z) / det
            hit = (u >= -1e-4) & (v >= -1e-4) & (u + v <= 1 + 1e-4)
            if hit.any():
                y = P[flat, 0, 1] + u * (P[flat, 1, 1] - P[flat, 0, 1]) + v * (P[flat, 2, 1] - P[flat, 0, 1])
                if (y[hit] < c[1] - 1.0).any():
                    cls[i] = 3
    return [int(c) for c in cls]


def _coll_mat_name(kind, value):
    if kind == 'floor':
        return "Floor %04X | %s" % (value, _coll_floor_label(value))
    if kind == 'wall':
        return "Wall %04X %08X | %s" % (value[0], value[1], _coll_wall_label(*value))
    return "Edge %04X | %s" % (value, _coll_wall_label(value))


def _coll_material(kind, value):
    """The material standing for one collision value (shared by every
    collision object; made on first use)."""
    name = _coll_mat_name(kind, value)[:63]
    mat = bpy.data.materials.get(name)
    if mat is not None and mat.get("doa_coll_kind") == kind:
        return mat
    mat = bpy.data.materials.new(name)
    mat["doa_coll_kind"] = kind
    mat["doa_coll_value"] = "%04X:%08X" % value if kind == 'wall' else "%04X" % value
    if kind == 'floor':
        area, low = value >> 8, value & 0xFF
        c = _COLL_AREA_COLORS[area] if area < 0x0F else (0.55, 0.55, 0.55)
        if low & 0x80:
            c = tuple(x * 0.55 for x in c)
        col = c + (0.45,)
    else:
        t = value[0] if kind == 'wall' else value
        if (t >> 8) == 0xFE:
            col = (0.6, 0.6, 0.6, 0.3)
        else:
            import colorsys
            h = ((t * 2654435761 + (value[1] if kind == 'wall' else 0) * 40503) & 0xFFFF) / 65536.0
            col = colorsys.hsv_to_rgb(h, 0.75, 0.95) + (0.55,)
    mat.diffuse_color = col
    mat.use_backface_culling = False
    return mat


def _coll_value_of(mat, kind=None):
    """(kind, value) of a collision material, None for any other material."""
    if mat is None or "doa_coll_kind" not in mat:
        return None
    k = str(mat["doa_coll_kind"])
    if kind is not None and k != kind:
        return None
    s = str(mat.get("doa_coll_value", "0"))
    try:
        if k == 'wall':
            a, b = s.split(":")
            return k, (int(a, 16), int(b, 16))
        return k, int(s, 16)
    except ValueError:
        return None


def _coll_obj_kind(ob):
    if ob is None:
        return None
    if ob.get('DOA_COLL_KIND') == 'mesh':
        return 'floor'
    if ob.get('DOA_COLL_KIND') == 'outline':
        return 'edge18' if int(ob.get('DOA_COLL_PART', 3)) == -1 else 'wall'
    return None


def _coll_set_face_materials(ob, kind, values):
    me = ob.data
    slot = {}
    for v in sorted(set(values)):
        me.materials.append(_coll_material(kind, v))
        slot[v] = len(me.materials) - 1
    if len(me.polygons) == len(values) and values:
        me.polygons.foreach_set("material_index", [slot[v] for v in values])


def _coll_display(ob):
    ob.display_type = 'SOLID'
    ob.show_wire = True
    ob.show_transparent = True
    ob.hide_render = True


def _i32(v):
    v = int(v) & 0xFFFFFFFF
    return v - 0x100000000 if v >= 0x80000000 else v


def _coll_tag(ob, path, kind, part, cls, limits):
    ob["DOA_COLL_FILE"] = path
    ob["DOA_COLL_KIND"] = kind
    ob["DOA_COLL_PART"] = int(part)
    ob["DOA_COLL_V2"] = 1
    ob["DOA_COLL_CLASS"] = cls
    for k, v in limits.items():
        ob[k] = int(v)


def _coll_world_co(ob):
    me = ob.data
    M = np.array(ob.matrix_world)
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    return co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3], M


def _coll_attr(me, name, default, domain_len):
    out = [default] * domain_len
    a = me.attributes.get(name)
    if a is not None and len(a.data) == domain_len:
        a.data.foreach_get("value", out)
    return out


def _coll_add_slot(ob, mat):
    for i, s in enumerate(ob.material_slots):
        if s.material == mat:
            ob.active_material_index = i
            return i
    ob.data.materials.append(mat)
    ob.active_material_index = len(ob.material_slots) - 1
    return ob.active_material_index


# Every wall / floor value a shipped stage uses is a type of its own too
_FENCE_KINDS = (0x15, 0x14, 0x2F, 0x23, 0x24, 0x25, 0x27, 0x18, 0x17, 0x1F, 0x20)   # 824F6520
COLL_TYPES_ALL = COLL_TYPES + tuple(
    ('W%04X%08X' % (t, f), "Wall %04X:%08X (%s)" % (t, f, st),
     "A wall setting copied from the game, used by %s" % st, 'wall', (t, f))
    for t, f, st in COLL_WALL_KNOWN) + tuple(
    ('F%04X' % v, "Floor area %04X (%s)" % (v, st), "A floor setting copied from the game, used by %s" % st, 'floor', v)
    for v, st in COLL_FLOOR_KNOWN)
_n = len(COLL_TYPES) - 1                           # the slippery floor is shown first with the floors, with a number of its own
_COLL_ITEMS = [(t[0], t[1], t[2], 9000 if t[0] == 'SLIPPERY' else i if i < _n else i - 1) for i, t in enumerate(COLL_TYPES_ALL)]
_COLL_ITEMS.insert(1, _COLL_ITEMS.pop(_n))
_COLL_TYPE = {t[0]: t for t in COLL_TYPES_ALL}


def _coll_type_value(s):
    """(family, value or None) of the panel's chosen type."""
    t = _COLL_TYPE[s.coll_type]
    if t[0] == 'BREAKABLE':
        return 'wall', (0x1A00, (0x7F << 24) | (1 << 16) | (int(s.coll_break_state) << 8))
    return t[3], t[4]


_COLL_TYPE_CLASS = {'WALL': 0, 'DROP': 1, 'LIMIT': 3, 'FENCE': 4, 'OPEN': 6}


def _coll_stage_value(secs, typ, default):
    """The wall record this stage itself uses most for the type's class (TC's
    fences are kind 1F / 22 with ids, RAY's 25, ...: a value its code is known
    to take), else the panel's default (v3.40.0)."""
    cls = _COLL_TYPE_CLASS.get(typ)
    if cls is None:
        return default
    if typ == 'DROP':
        return default                             # kinds 12 / 13 share the class but are walls
    use = Counter()
    for d in secs.values():
        for part in (3, 7):
            for o in d.get(part, []):
                vals = [_coll_value_of(sl.material, 'wall') for sl in o.material_slots]
                for p in o.data.polygons:
                    v = vals[p.material_index] if p.material_index < len(vals) else None
                    if v is not None and _coll_wall_class(*v[1]) == cls:
                        use[tuple(v[1])] += 1
    return use.most_common(1)[0][0] if use else default
