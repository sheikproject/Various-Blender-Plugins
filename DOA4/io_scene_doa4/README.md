# Dead or Alive 4 Tools: how the code is organized

How to use the add-on is explained in the wiki. This page is for people who want to change the code.

Each file does one job and imports what it needs from the others. No two files import each other in a circle; keep it that way.

## `formats/`

File formats of the game.

| File | What is in it |
|---|---|
| `binary.py` | Reading numbers and strings from the open model file. |
| `bones.py` | Bone names of a fighter and how they connect. |
| `cat.py` | Costume catalogue (.cat): finding it, its command list, object slots and transform channels. |
| `cat_morphs.py` | Shape data of a .cat (MPV / MPP): bust, face and hand poses. |
| `cat_physics.py` | Physics records of a .cat: chains, cloth, sheets, rings, pendulums and bone objects. |
| `cat_xtreme2.py` | Costume catalogues of Dead or Alive Xtreme 2, converted to the DOA4 layout. |
| `resources.py` | The resource table of a .tpr: entries, offsets, free space, adding and moving blocks. |
| `stage_dat.py` | Stage data file (sXX_dat.bin): sections, collision, outlines and motion tracks. |
| `untile.py` | Putting Xbox 360 textures, stored in tiles, back in normal order. |
| `vertex.py` | Vertex number formats of the Xbox 360, both ways, and the change of axes to Blender's. |

## `importing/`

From the game's files to Blender.

| File | What is in it |
|---|---|
| `anim_previews.py` | Playable previews of the game's own animated pieces. |
| `armature.py` | Building the armature of an imported model. |
| `collections.py` | The Blender collections an imported model is sorted into. |
| `doa2u_stage.py` | Stages of Dead or Alive 2 Ultimate (.xpr). |
| `model.py` | The importer for characters, items and stages (.tpr / .tp). |
| `operators.py` | The Import Model or Stage button. |
| `physics_nodes.py` | Weights for meshes the game moves with physics points. |
| `textures.py` | Reading the textures of a .tpr and saving them as .dds. |

## `exporting/`

From Blender to the game's files.

| File | What is in it |
|---|---|
| `budgets.py` | How much memory the game gives each costume. |
| `buffers.py` | Vertex and index buffers, triangle strips, and rewriting a piece in place. |
| `cleanup.py` | Leaving out materials and textures nothing uses. |
| `material_blocks.py` | Writing material blocks and their texture layers. |
| `material_match.py` | Finding the original material block a Blender material came from. |
| `model.py` | The export: takes the model's collections and writes the .tpr, the .cat and a stage's files. |
| `new_mesh.py` | Buffers for a piece whose faces changed or that is new. |
| `object_info.py` | Per-object records: bone pairs, material passes and bounds. |
| `operators.py` | The Export TPR button. |
| `options.py` | Export choices, and what the running export needs to know everywhere. |
| `originals.py` | Untouched copies (.orig) of the source files, and reading the model from them. |
| `scene.py` | What of the Blender scene belongs to the model: collections, pieces, joints and tiers. |
| `tangents.py` | Vertex layouts with tangents and extra UV sets, added when a material needs them. |
| `textures.py` | Encoding images to the game's texture formats and adding them to the file. |
| `vertex_layouts.py` | Which vertex layout each of the game's shaders needs. |

## `materials/`

Materials and textures.

| File | What is in it |
|---|---|
| `animated.py` | New animated textures: all pictures go into one sheet that the game steps through. |
| `game_values.py` | Shine, transparency, culling and scroll a material is exported with. |
| `nodes.py` | Texture roles, texture formats and the Blender nodes of an imported material. |
| `operators.py` | Buttons that work on materials. |
| `shine.py` | The shine the game gives each material, from the file, the .cat and the game's lists. |
| `sources.py` | Finding a material's images, their roles and the UV map they use. |

## `physics/`

Hair, cloth, bust and props.

| File | What is in it |
|---|---|
| `attach.py` | Moving meshes from another armature to the model's. |
| `bust.py` | Bust bones and bust weights. |
| `cat_edit.py` | Changing the physics records of a .cat when vertices or pieces changed. |
| `chain_bones.py` | The bones of a chain and their frames. |
| `chain_operators.py` | Buttons that make, copy, select and reset chains. |
| `chain_presets.py` | Settings of new chains: automatic values, limits and presets from the game. |
| `chain_settings.py` | Settings of new and original chains, straps and cloth, as shown in the panel. |
| `cloth.py` | Turning a mesh into cloth for the game. |
| `cloth_format.py` | Reading and writing a cloth piece of the .cat. |
| `cloth_operators.py` | Buttons for cloth. |
| `collision_operators.py` | Buttons for those collision shapes. |
| `collision_shapes.py` | The shapes hair and cloth bump into. |
| `joint_weights.py` | Blending the weights where two body parts meet. |
| `model_cat.py` | The .cat and the armature of a model in the scene. |
| `new_chains.py` | Writing new chains into the .cat. |
| `preview.py` | The physics preview: the game's chain step, run while the timeline plays. |
| `props.py` | Things that fall off in a fight, such as hats. |

## `faces/`

Faces, hands and their shapes.

| File | What is in it |
|---|---|
| `expressions.py` | Face expressions made of pictures, for faces without face bones or shapes. |
| `morphs.py` | Shape keys and shape points, and writing them back into the .cat. |
| `shape_helper.py` | Making face and hand shape keys from a model's own bones. |

## `motion/`

Animations.

| File | What is in it |
|---|---|
| `apply.py` | Putting a motion on the armature. |
| `mot_file.py` | Reading motions (.mot). |
| `operators.py` | Buttons that load motions. |
| `pose.py` | The pose the game makes of a motion. |
| `shape_keys.py` | Face, finger and lip shapes during a motion. |
| `stage_motion.py` | Motions of a stage: people, animals, vehicles. |

## `stage/`

Stages and their collision.

| File | What is in it |
|---|---|
| `collision_export.py` | Writing a stage's collision. |
| `collision_grid.py` | The search grid the game finds collision with. |
| `collision_import.py` | Bringing a stage's collision into Blender. |
| `collision_kinds.py` | Kinds of floors and walls: names, colours and values. |
| `collision_make.py` | Make Collision and the collision checks. |
| `collision_meshes.py` | Reading floors and walls from Blender meshes. |
| `mod_files.py` | The settings file for the doa4mods plugin. |
| `stage_objects.py` | Which objects of a stage the game draws. |
| `xex_patches.py` | Changes to the game's program that bigger or new stages need. |

## `ui/`

The panels in the sidebar.

| File | What is in it |
|---|---|
| `common.py` | What all panels share. |
| `panel_material.py` | Panel: Material. |
| `panels_main.py` | Panels: Import, Motion, Weights, Collision and Export. |
| `panels_physics.py` | Panels: Physics and what is under it. |
| `panels_shapes.py` | Panels: shape keys and face expressions. |
| `settings.py` | The plugin's settings in the scene. |

## In this folder

| File | What is in it |
|---|---|
| `__init__.py` | The add-on's name and version, and the start |
| `registration.py` | Adds the plugin's classes, properties and handlers to Blender, and removes them. |

## Adding something

- A new button is an operator class in the folder of its topic. Add it to `CLASSES` in `registration.py`.
- A new setting goes in `ui/settings.py`, and a new setting of a material in `registration.py`.
- A new panel goes in `ui/`. A panel only shows things; the work is done elsewhere.
- Raise `version` in `__init__.py`. The message after an export shows it.

To make the file people install, zip the `io_scene_doa4` folder itself, without its `__pycache__` folders.
