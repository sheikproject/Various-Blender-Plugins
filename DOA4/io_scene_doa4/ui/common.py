"""What all panels share."""


def _say(layout, context, text, icon="NONE"):
    """Panel text over as many lines as the sidebar's width needs (a Blender
    label is cut off at the edge)."""
    region = getattr(context, "region", None)
    scale = (context.preferences.system.ui_scale if getattr(context, "preferences", None) else 0) or 1.0
    room = int((region.width if region is not None and region.width > 1 else 280) / (6.6 * scale)) - 8
    line, lines = "", []
    for word in text.split():
        if line and len(line) + 1 + len(word) > max(room, 18):
            lines.append(line)
            line = word
        else:
            line = (line + " " + word).strip()
    col = layout.column(align=True)
    col.scale_y = 0.85
    for i, ln in enumerate(lines + [line]):
        col.label(text=ln, icon=icon if i == 0 else ("BLANK1" if icon != "NONE" else "NONE"))


class DOA_PT_base:
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "DOA4"
