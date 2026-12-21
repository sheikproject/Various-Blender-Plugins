# Import performance audit

For the supplied `FemSkin.wld` sample:

- WLD parse time outside Blender: approximately 0.05 seconds.
- Models: 3.
- Imported vertices after mesh-group mapping: 9,775.
- Triangles: 13,640.
- UV loops: 40,920.
- Old per-element polygon assignments: 27,280.
- Old per-element UV assignments: 40,920.
- Batched vertex-group add operations still required: 1,039.

The old importer therefore crossed Blender's Python/RNA boundary tens of
thousands of times. Version 0.2.3 performs the large mesh and UV transfers in
bulk. Vertex groups remain batched by bone and byte weight because Blender must
retain the exact original weights.

No runtime speed claim is fabricated here: Blender itself is not installed in
the build environment. The ZIP passed Python syntax checks, source-integrity
checks, and geometry-equivalence checks against the supplied body and hair WLD
files. The console timings added to the importer will show the actual result on
the user's Blender installation.
