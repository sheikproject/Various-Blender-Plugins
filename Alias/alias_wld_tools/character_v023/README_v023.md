# Alias WLD Importer / Exporter 0.2.3

This build keeps the verified WLD parser, writer, and export validation from
0.2.2. The importer was optimized because Blender was spending almost all of
its time in repeated Python-to-Blender API calls rather than parsing the WLD.

## Import performance changes

- Creates mesh vertices, loops, polygons, material indices, smoothing flags,
  and UV coordinates with Blender bulk `foreach_set` calls.
- Does not calculate explicit mesh edges during import. Alias export reads loop
  triangles and does not require an edge table.
- Replaces per-triangle `mathutils.Vector` allocations with direct numeric
  winding checks.
- Caches loaded Blender images by WLD texture index.
- Reuses the already parsed source and rig WLD when embedding the export
  template and tagging imported objects.
- Shows Blender progress while models are created.
- Prints per-model and per-phase timings to Blender's console and includes the
  total model-import time in the completion message.

The parser and writer source files are unchanged from 0.2.2.

## Confirmed export rules

The Alias PC skinned vertex shader reads only two influences:

- `BLENDINDICES.x` and `BLENDINDICES.y`
- `BLENDWEIGHT.x` and `BLENDWEIGHT.y`

During export the add-on therefore:

- keeps only the two strongest valid bone influences per vertex;
- normalizes those two byte weights to exactly 255;
- writes blend indices as `mesh-group palette slot * 3`;
- validates the finished WLD and cancels if any third/fourth weight remains;
- detects and corrects mirrored eye bones 29/30 by comparing them with the
  original embedded WLD model;
- adds `DDPF_ALPHAPIXELS` to DXT2-DXT5 DDS headers when it is missing;
- places newly created transparent materials in WLD alpha bucket 1;
- stores reflection/environment textures in material texture slot 3.

## Import

Remove or disable the older add-on, then install this ZIP from Blender's
**Edit > Preferences > Add-ons > Install** menu. Import through
**File > Import > Alias WLD (.wld)**.

For timing details, open **Window > Toggle System Console** before importing.
Lines beginning with `[Alias WLD]` identify the cost of each model and phase.

## Export

Select the correctly named replacement mesh or meshes and use
**File > Export > Alias WLD (.wld)**.

Selection replaces only those model slots. Unselected models remain in their
original physical WLD slots.
