"""The settings file for the doa4mods plugin."""

from pathlib import Path
import os

from .xex_patches import COLL_COUNT_SITES, FREE_STAGE_SLOTS


def _stage_doa4mods_section(report, out, src, stage_slot, stage_menu, dat_outs):
    """A stage for the doa4mods plugin: no xex patch; a doa4lr.ini section
    (stage code, the files, the select picture) beside the files, to copy into the
    mods folder's doa4lr.ini with them. doa4mods books bigger files itself; a free
    stage gets an endless flat floor (its own collision code is not made yet)."""
    src_code = os.path.splitext(os.path.basename(src))[0][len("stage_"):]
    code = stage_slot or src_code
    tpr = os.path.basename(str(out))
    dat = os.path.basename(dat_outs[0]) if dat_outs else "s%s_dat.bin" % code
    if not dat_outs:
        # no collision objects in the scene: the source's dat goes along unchanged
        dsrc = os.path.join(os.path.dirname(src), "s%s_dat.bin" % src_code)
        if os.path.isfile(dsrc + ".orig"):
            dsrc += ".orig"
        dout = os.path.join(os.path.dirname(str(out)), dat)
        if os.path.isfile(dsrc) and os.path.normcase(os.path.abspath(dsrc)) != os.path.normcase(os.path.abspath(dout)):
            Path(dout).write_bytes(Path(dsrc).read_bytes())
    pic = stage_menu if stage_menu and stage_menu != 'NONE' else ''
    lines = ["[stage_%s]" % code.lower(), "stage   = %s" % code, "tpr     = %s" % tpr, "dat     = %s" % dat]
    if pic:
        lines.append("picture = %s" % pic)
    # A free stage's own collision (doa4mods 0.50 builds its start from these)
    _st = (report.get('_xex', {}).get(dat) or {}).get('start') if stage_slot in FREE_STAGE_SLOTS else None
    if _st and _st.get('offset') is not None:
        x0, z0, cs, _cz, nx, nz = _st['layout']
        lines.append("collision = 0x%X %d %d %d %g %g %g %d %d %g" % (
            int(_st['offset']), int(_st['nv']), int(_st['nt']), int(_st['ne']), x0, z0, cs, nx, nz,
            float(_st['height'])))
        if _st.get('nt2'):
            # The second mesh and its walls (doa4mods 0.56)
            lines.append("collision2 = %d %d %d %g" % (int(_st['nv2']), int(_st['nt2']), int(_st['ne2']),
                                                         float(_st['height2'])))
    # A shipped stage's collision made bigger than its code reads: the
    # counts its start loads with li, raised by doa4mods 0.60 when the entry is picked
    _counts = []
    if stage_slot not in FREE_STAGE_SLOTS:
        _info = report.get('_xex', {}).get(dat) or {}
        for key, vals in sorted((_info.get('counts') or {}).items()):
            for what, va, orig in COLL_COUNT_SITES.get(dat, {}).get(key, ()):
                if what in vals and int(vals[what]) != orig:
                    _counts.append("count   = 0x%08X %d" % (va, int(vals[what])))
        # The section's grid made bigger (doa4mods 0.62)
        _grids = []
        for _si, vals in sorted((_info.get('grid') or {}).items()):
            for va, v in sorted(vals.items()):
                _grids.append("grid    = 0x%08X %.6g" % (va, v))
        lines += _grids
        if _grids:
            report['warnings'].append("doa4mods: %s's floor reaches past the grid set in its code - the %d grid "
                                      "lines in the .ini make it bigger (needs doa4mods 0.67 or later)" % (
                                          dat, len(_grids)))
    lines += _counts
    ini =os.path.join(os.path.dirname(str(out)), "%s.doa4lr.ini" % os.path.splitext(tpr)[0])
    Path(ini).write_text(chr(10).join(lines) + chr(10))
    report['warnings'].append("doa4mods: copy %s and %s into the DOA4Mods folder and the section in %s into its "
                              "doa4lr.ini (the game's xex is not changed)" % (tpr, dat, os.path.basename(ini)))
    if stage_slot in FREE_STAGE_SLOTS:
        if stage_slot == 'LOB':
            report['warnings'].append("doa4mods: LOB is not offered by doa4mods (its stage code differs between the "
                                      "game's releases) - pick another free slot")
        if _st and _st.get('offset') is not None:
            report['warnings'].append("doa4mods: %s is a free stage - the collision line in the .ini gives it this "
                                      "export's floor and walls (doa4mods 0.50 or later)" % stage_slot)
        else:
            report['warnings'].append("doa4mods: %s is a free stage without collision objects - you fight on an "
                                      "endless flat floor" % stage_slot)
    else:
        if _counts:
            report['warnings'].append("doa4mods: %s has more collision than the stage's code reads - the %d count "
                                      "lines in the .ini raise it (needs doa4mods 0.67 or later)" % (dat, len(_counts)))
        for name, info in report.get('_xex', {}).items():
            if info.get('start') is not None:
                report['warnings'].append("doa4mods: %s is a stage without collision code - its new collision is "
                                          "not applied in game yet" % name)
