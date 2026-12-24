"""Export choices, and what the running export needs to know everywhere."""


is_stage = False
stage_cull = 'MATERIAL'
LOD_MODE_ITEMS = [
    ('OFF', "Keep", "The simple models for far away and for the shadow stay as they are in the scene"),
    ('ON', "Rebuild", "Make the simple models for far away and for the shadow again from the detailed one. "
                      "Not tested in the game yet"),
]
