"""Dead or Alive 4 (Xbox 360) models, stages and motions in Blender.

Everything is in the 3D View's sidebar (N), tab "DOA4". README.md in this
folder says which file does what.
"""

bl_info = {
    "name": "Dead or Alive 4 Tools",
    "author": "ported from the original xentax fan script",
    "version": (4, 2, 3),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar (N) > DOA4",
    "description": "Import, edit and export Dead or Alive 4 characters and stages, with their physics, "
                   "collision and motions",
    "category": "Import-Export",
}

import sys

# After an update without restarting, Blender only reloads this file. Forget
# the old parts, so that old and new code never run together.
for _name in [n for n in sys.modules if n.startswith(__name__ + ".")]:
    del sys.modules[_name]
globals().pop("registration", None)

from . import registration

OLD_ADDON = "DoA_TPR_Blender42_porting"      # the plugin when it was one file


def register():
    old = sys.modules.get(OLD_ADDON)
    if old is not None and getattr(old, "__addon_enabled__", False):
        raise RuntimeError("The old one-file DOA4 plugin is still on. Turn it off in Preferences > Add-ons, "
                           "restart Blender and turn this one on")
    registration.register()


def unregister():
    registration.unregister()


if __name__ == "__main__":
    register()
