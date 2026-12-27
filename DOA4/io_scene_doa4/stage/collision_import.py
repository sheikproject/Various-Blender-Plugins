"""Bringing a stage's collision into Blender."""

import os

import bpy
import numpy as np

from ..formats.stage_dat import parse_stage_collision
from .collision_kinds import _coll_display, _coll_material
from .collision_meshes import _coll_floor_objects, _coll_wall_objects


def _stage_outline_object(name, verts, recs, path, parent_collection):
    """Outline edges at floor level. recs = (a, b, angle, type[, flags]).

    The middle float of each outline vertex is NOT the floor height: sBAB has
    0.75 everywhere while its floor is at 0, sAQU has 1..4 on a flat infinite
    floor. It is kept as the point attribute doa_h (meaning unknown).
    Type: hi byte / lo byte; 0xFE in the hi byte marks the outer box (sAQU
    +-10 m, sBAB +-60 m) - open edges, not walls (sAQU is an infinite stage).
    """
    me = bpy.data.meshes.new(name)
    me.from_pydata([(x, -z, 0.0) for x, _h, z in verts.tolist()], [(r[0], r[1]) for r in recs], [])
    key = {}
    for r in recs:  # Blender merges duplicate edges (BAB stores its ring twice)
        key.setdefault(frozenset((r[0], r[1])), r)
    per_edge = [key.get(frozenset(e.vertices), (0, 0, 0, 0, 0)) for e in me.edges]
    for nm, k in (("doa_angle", 2), ("doa_type", 3), ("doa_flags", 4)):
        if k < len(recs[0]):
            a = me.attributes.new(nm, "INT", "EDGE")
            a.data.foreach_set("value", [int(r[k]) & 0x7FFFFFFF for r in per_edge])
    a = me.attributes.new("doa_open", "BOOLEAN", "EDGE")
    a.data.foreach_set("value", [(int(r[3]) >> 8) == 0xFE for r in per_edge])
    a = me.attributes.new("doa_h", "FLOAT", "POINT")
    a.data.foreach_set("value", [float(h) for _x, h, _z in verts.tolist()])
    ob = bpy.data.objects.new(name, me)
    ob.display_type = "WIRE"
    ob.show_in_front = True
    ob.hide_render = True
    ob["DOA_COLL_FILE"] = path
    ob["DOA_COLL_KIND"] = "outline"
    ob["DOA_COLL_NOTE"] = ("outline at floor level; edge doa_angle = facing (0x4000 = 90 deg), "
                           "doa_type hi byte 0xFE = outer open box (doa_open), point doa_h = "
                           "the file's middle float, meaning unknown (v3.24.2)")
    (parent_collection or bpy.context.scene.collection).objects.link(ob)
    return ob


def _stage_grid_object(name, grid, path, parent_collection, cell=0.25):
    """sAQU 83x83 mask at 0.25 m per cell centred on the origin (verified: the
    marked cells fill exactly the 7 m octagon of the outline)."""
    n = grid.shape[0]
    half = n * cell / 2.0
    verts, faces = [], []
    for r, c in zip(*np.nonzero(grid != 0xF000)):
        x0, z0 = -half + c * cell, -half + r * cell
        i = len(verts)
        verts += [(x0, -z0, 0.0), (x0 + cell, -z0, 0.0), (x0 + cell, -(z0 + cell), 0.0), (x0, -(z0 + cell), 0.0)]
        faces.append((i, i + 3, i + 2, i + 1))
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    ob = bpy.data.objects.new(name, me)
    ob.display_type = "WIRE"
    ob.hide_render = True
    ob["DOA_COLL_FILE"] = path
    ob["DOA_COLL_KIND"] = "grid"
    ob["DOA_COLL_NOTE"] = "cells marked in the 83x83 grid (0.25 m); purpose unknown (v3.24.2)"
    (parent_collection or bpy.context.scene.collection).objects.link(ob)
    return ob


def import_stage_collision(path, parent_collection=None):
    """Import every collision section of a sXX_dat.bin (wire, not rendered):
    the floor mesh, its outline (walls), and the second mesh / outline of
    the 9 / 10-offset sections. Every object carries DOA_COLL_FILE,
    DOA_COLL_SECTION and DOA_COLL_PART (the section's part it came from)
    for the exporter. Returns the first object."""
    first = None
    sections = parse_stage_collision(path)
    stem = os.path.splitext(os.path.basename(path))[0] + "_collision"
    for si, col in sections:
        name = "%s section %02d" % (stem, si)
        for ob in _import_collision_section(path, name, col, parent_collection):
            ob["DOA_COLL_SECTION"] = int(si)
            first = first or ob
    if not any(col["kind"] == "mesh" for _si, col in sections):
        # AQU / POL: the stage's start (8255AB60) gives the floor object no
        # triangles and no walls, so every ground query returns its default
        # height (+0x54, 0 m): an endless flat floor that lives in the code,
        # not in this file. Shown for reference, never exported.
        me = bpy.data.meshes.new(stem + " floor (built into the game)")
        r = 100.0
        me.from_pydata([(-r, -r, 0), (r, -r, 0), (r, r, 0), (-r, r, 0)], [], [(0, 1, 2, 3)])
        ob = bpy.data.objects.new(me.name, me)
        ob["DOA_COLL_FILE"] = path
        ob["DOA_COLL_KIND"] = "builtin"
        ob["DOA_COLL_NOTE"] = ("endless flat floor at 0 m from the game code (8255AB60 sets no floor triangles); "
                               "not stored in %s, not exported" % os.path.basename(path))
        mat = _coll_material('floor', 0)
        me.materials.append(mat)
        _coll_display(ob)
        ob.hide_select = True
        (parent_collection or bpy.context.scene.collection).objects.link(ob)
        print("DOA4 import: %s has no floor triangles - the game uses an endless flat floor at 0 m (shown as '%s')"
              % (os.path.basename(path), ob.name))
    return first


def _coll_mesh_object(name, m, path, parent_collection, part):
    me = bpy.data.meshes.new(name)
    v = [(x, -z, y) for x, y, z in m["verts"].tolist()]  # game -> Blender axes
    f = [tuple(int(i) for i in t) for t in m["tris"]]
    me.from_pydata(v, [], f)
    fa = me.attributes.new("doa_flags", "INT", "FACE")
    fa.data.foreach_set("value", [int(x) for x in m["tflags"]])
    va = me.attributes.new("doa_attr", "INT", "POINT")
    va.data.foreach_set("value", [int(x) & 0x7FFFFFFF for x in m["vattr"]])
    ob = bpy.data.objects.new(name, me)
    ob["DOA_COLL_FILE"] = path
    ob["DOA_COLL_KIND"] = "mesh"
    ob["DOA_COLL_PART"] = int(part)
    # Collision is reference data - drawn as wire, never rendered
    ob.display_type = "WIRE"
    ob.hide_render = True
    (parent_collection or bpy.context.scene.collection).objects.link(ob)
    print("DOA4 import: collision %s - triangle mesh, %d vertices, %d triangles, face flags %s" %
          (name, len(v), len(f), sorted({hex(int(x)) for x in m["tflags"]})[:12]))
    return ob


def _import_collision_section(path, name, col, parent_collection):
    """A section's collision as its own collection of plain meshes (v3.33.0,
    see the collision-as-materials notes): floors split by class, walls as
    faces split by behaviour, the second mesh / walls of MK, NY, RN."""
    parent = parent_collection or bpy.context.scene.collection
    sc = bpy.data.collections.new(name)
    sc["DOA_COLL_SECTION_COLLECTION"] = 1
    parent.children.link(sc)
    if col["kind"] == "mesh":
        obs = _coll_floor_objects(name, col, path, sc, 0)
        floor = (col["verts"], col["tris"])
        if "outline_verts" in col:
            obs += _coll_wall_objects(name, col["outline_verts"], col["outline_edges"], path, sc, 'wall', 3, floor)
        if "mesh2" in col:
            obs += _coll_floor_objects(name + " 2nd", col["mesh2"], path, sc, 5)
        if "outline2" in col:
            f2 = (col["mesh2"]["verts"], col["mesh2"]["tris"]) if "mesh2" in col else floor
            obs += _coll_wall_objects(name + " 2nd", col["outline2"][0], col["outline2"][1], path, sc, 'wall', 7, f2)
        return obs
    obs = _coll_wall_objects(name, col["verts"], col["edges"], path, sc, 'edge18', -1, None)
    g = _stage_grid_object(name + " grid", col["grid"], path, sc)
    print("DOA4 import: collision %s - %d vertices, %d edges (%d dropped), %d marked grid cells" %
          (name, len(col["verts"]), len(col["edges"]), col["dropped_edges"], int((col["grid"] != 0xF000).sum())))
    return obs + [g]
