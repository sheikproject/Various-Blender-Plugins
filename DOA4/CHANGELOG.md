# Changes

## 4.2.3
- Rebuilding the low poly model works for hair now: the eyes and the neck are kept, soft hair stays soft, the hair moves with the physics, and the links of a braid no longer float below the head.
- **Blended** no longer hides the hair behind the clear parts of a texture, and **Cut-out** no longer eats the ends of the hair on characters.
- The export option is called **Low poly / shadow models** now. The low poly model is only used in reflections.

## 4.2.2
- The tab in the sidebar is now called **DOA4** instead of DoA. The messages use the same name.
- The changelog is now included in the zip.

## 4.2.1
- New **Taunt Effects** in the Physics panel: give any character Zack's blue fire or his antenna light. Choose the head, the hands, the feet or a bone, then move, turn and scale it in the 3D View.
- You can change the color of the fire and the light by editing their pictures.
- The effects work as they do for Zack: a taunt turns them on, and the next taunt or a hit turns them off.
- Needs doa4mods 1.35 or newer to show in the game.

## 4.1
- A stage can be exported as a new stage that replaces nothing, with its own name and picture. Needs doa4mods 1.17 or newer.
- A new stage can have another stage below it.
- In new stages, objects between the camera and the fighters fade out, as in the game's own stages.
- New collision types: **Slippery floor** and **Drop edge**.
- New stages no longer carry the unused materials and textures of the stage they were made from, so the files are smaller.

## 4.0.0
- The plugin is now a normal add-on that you install from a zip. Remove the old one-file version first: the two cannot run together.
- New wiki that explains every panel.
- Fixed fingers and faces not moving when you load a motion.
- Fixed the Material panel calling new see-through materials "cut-out" when they are exported as blended.
- The stage export and collision options have clearer names.

## 3.91.0
- You can make your own animated textures.
- The straps and the cloth that came with a costume can be edited in **Original Physics**.

## 3.90.32
- The swing chains that came with a costume can be edited too.
- Chains show their preset by name, like cloth.

## 3.90.31
- Reflections are made the way the game's own costumes make them, so they look right.

## 3.90.30
- Collision shapes that you delete in Blender are now gone from the exported costume too.
- Fixed the shapes on the head being doubled on every export.

## 3.90.25 to 3.90.29
- Fixed heads and hair ending up too high above the body.
- Fixed a finished mod losing its chains, cloth and other parts when it was exported again.
- Fixed your own shine being replaced by the game's.
- **Make Selected Bones Swing** can make several chains at once, for example both wings.
- The Physics panel works on a selected head or hair part, not only on the body.
