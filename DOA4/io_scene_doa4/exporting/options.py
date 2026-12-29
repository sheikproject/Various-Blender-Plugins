"""Export choices, and what the running export needs to know everywhere."""


is_stage = False
stage_cull = 'MATERIAL'
SOFT_REF = 64       # an alpha test under this only drops the clear pixels: soft hair, not a cut-out

LOD_MODE_ITEMS = [
    ('OFF', "Keep", "The low poly model (the one in reflections) and the shadow model stay as they are in the scene"),
    ('ON', "Rebuild", "Make the low poly model (the one in reflections) and the shadow model again from the high poly one. "
                      "Not tested in the game yet"),
]
