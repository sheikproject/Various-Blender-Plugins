"""Changes to the game's program that bigger or new stages need."""

from pathlib import Path
import os
import struct


# ---------------------------------------------------------------------------
# doa4.xex / default.xex collision patches
# ---------------------------------------------------------------------------
# Each stage's start code passes its collision counts to the game as
# immediates (li): SetMesh (floor class vtable +8: verts r5, triangles r7),
# the wall setup 82555860 (count stored at +4). The game only keeps the
# pointers and counts (82550830 stores them; 82555860 walks the edge records
# in the dat), so a bigger floor / more walls work once the li is raised.
# Sites: static scan of the stage code (the dat section from the function's
# lwz N(dat base)), checked against every stage file's own counts and the
# emulator trace of each stage's start.
XEX_BASE = 0x82000000
XEX_CAVE = (0x82B64950, 0x82B68000)      # free code space (doa4_xex_tool.py's CAVE, same header)
XEX_NO_COLL_START = 0x8255AB40          # the start of stages without collision (AQU, POL, DAN, TCR, KYR)
XEX_SET_WALLS = 0x82555860


# stage file -> the stage vtable slot holding its collision start
XEX_STAGE_START_SLOTS = {
    'sAQU_dat.bin': 0x8229B9E4, 'sPOL_dat.bin': 0x8229F44C, 'sDAN_dat.bin': 0x8229CA2C,
    'sTCR_dat.bin': 0x822A08AC, 'sKYR_dat.bin': 0x8229DBCC,
}


# Stage slots of doa4.xex (id: g_StageFileTable index)
STAGE_SLOT_IDS = {
    'DS': 0x0A, 'BO': 0x0C, 'TC': 0x0D, 'MK': 0x0E, 'NY': 0x0F, 'TS': 0x10, 'CP': 0x11, 'RN': 0x13, 'PRO': 0x14,
    'KYO': 0x15, 'MK2': 0x16, 'AQU': 0x17, 'SAF': 0x18, 'BRI': 0x1A, 'POL': 0x1C, 'NY2': 0x1D, 'TS2': 0x1E,
    'KYN': 0x1F, 'DAN': 0x23, 'RAY': 0x24, 'HEL': 0x25, 'BAB': 0x26, 'TCR': 0x28, 'KYR': 0x29}


# The versus stage menu - 17 x 16 bytes, byte 0 = stage id
STAGE_MENU_TABLE = 0x82C32AF8
STAGE_MENU_ORDER = ('HEL', 'KYO', 'KYN', 'RN', 'AQU', 'MK', 'NY', 'PRO', 'RAY', 'SAF', 'TC', 'TS', 'RANDOM', 'BO',
                    'BRI', 'CP', 'DS')


# free slots (placeholder files): code -> (id, class vtable, objects its code draws)
FREE_STAGE_SLOTS = {
    'MDL': (0x01, 0x8229DE60, tuple(range(2))),
    'WAL': (0x03, 0x822A1028, tuple(range(6))),
    'WL2': (0x04, 0x822A1190, tuple(range(3))),
    'LOB': (0x08, 0x8229DCF8, tuple(range(14))),
    'MT': (0x12, 0x8229EF50, tuple(range(37))),
    'ST': (0x0B, 0x822A03C0, tuple(range(57))),
    # SNW draws 0-37 but its own code also moves objects (55 matrices,
    # 826C6378); SBE draws ONE object picked by a game variable - not offered
    'SNW': (0x19, 0x822A0230, tuple(range(38))),
    'GL1': (0x02, 0x8229CF88, (93, 175, 176) + tuple(range(1, 11)) + tuple(range(85, 92)) + tuple(range(94, 132))
            + tuple(range(133, 160)) + (179, 180) + tuple(range(182, 189)) + tuple(range(160, 175)) + (11, 12)),
    # a stage number the game has nothing for: doa4mods 1.11 gives it a stage object of its own, which
    # draws every object of the file in order
    'NEW': (0x20, 0, (0,)),
}


for _c, (_id, _vt, _objs) in FREE_STAGE_SLOTS.items():    # 'NEW' only needs an entry here (no xex change)
    XEX_STAGE_START_SLOTS['s%s_dat.bin' % _c] = _vt + 0x3C


STAGE_MENU_ENUM = [('NONE', "Not in the menu", "The stage does not appear in the menu")] + [
    (c, "%s's entry" % c, "This stage is picked with %s's name and picture in the versus menu" % c) for c in STAGE_MENU_ORDER if c != 'RANDOM']
STAGE_SLOT_ENUM = [('SAME', "Itself", "The stage it was imported from")] + [
    (c, c, "Replace stage %s" % c)
    for c in sorted(STAGE_SLOT_IDS, key=lambda c: STAGE_SLOT_IDS[c])] + [
    ('NEW', "A new stage", "Adds a stage to the game and replaces nothing. It has its own name and picture. "
                           "Needs the doa4mods plugin 1.12 or later")] + [
    (c, "%s (unused)" % c,
     "A stage the game never uses. It draws %d objects" % len(FREE_STAGE_SLOTS[c][2]))
    for c in sorted(FREE_STAGE_SLOTS, key=lambda c: FREE_STAGE_SLOTS[c][0]) if c != 'NEW']
COLL_COUNT_SITES = {
    'sBAB_dat.bin': {(0, 0): (('t', 0x82581230, 2), ('v', 0x82581234, 4)), (0, 3): (('e', 0x82581308, 40),)},
    'sBO_dat.bin': {(0, 0): (('t', 0x82587080, 848), ('v', 0x82587084, 973)), (0, 3): (('e', 0x82587158, 119),)},
    'sBRI_dat.bin': {
        (0, 0): (('t', 0x825AA1E0, 73), ('v', 0x825AA1E4, 49)), (0, 3): (('e', 0x825AA2C0, 51),),
        (1, 0): (('t', 0x825AA398, 230), ('v', 0x825AA39C, 119)), (1, 3): (('e', 0x825AA478, 99),),
        (2, 0): (('t', 0x825AA554, 194), ('v', 0x825AA558, 101)), (2, 3): (('e', 0x825AA624, 64),)},
    'sCP_dat.bin': {(0, 0): (('t', 0x825C9630, 228), ('v', 0x825C9634, 123)), (0, 3): (('e', 0x825C9710, 190),)},
    'sDS_dat.bin': {
        (0, 0): (('t', 0x825D9690, 526), ('v', 0x825D9694, 330)), (0, 3): (('e', 0x825D9770, 201),),
        (1, 0): (('t', 0x825D9848, 526), ('v', 0x825D984C, 330)), (1, 3): (('e', 0x825D9928, 203),),
        (2, 0): (('t', 0x825D9A04, 204), ('v', 0x825D9A08, 122)), (2, 3): (('e', 0x825D9AD4, 132),),
        (3, 0): (('t', 0x825D9B24, 129), ('v', 0x825D9B28, 81)), (3, 3): (('e', 0x825D9BF4, 85),),
        (6, 0): (('t', 0x825D9C44, 204), ('v', 0x825D9C48, 122)), (6, 3): (('e', 0x825D9D14, 132),)},
    'sHEL_dat.bin': {
        (0, 0): (('t', 0x825ED6E8, 396), ('v', 0x825ED6EC, 488)), (0, 3): (('e', 0x825ED7C4, 40),),
        (1, 0): (('t', 0x825ED898, 102), ('v', 0x825ED89C, 64)), (1, 3): (('e', 0x825ED974, 40),)},
    'sKYN_dat.bin': {
        (0, 0): (('t', 0x82612B88, 364), ('v', 0x82612B8C, 290)), (0, 3): (('e', 0x82612C68, 339),),
        (1, 0): (('t', 0x82612D40, 2), ('v', 0x82612D44, 4)), (1, 3): (('e', 0x82612E20, 54),)},
    'sMK2_dat.bin': {
        (0, 0): (('t', 0x82659440, 309), ('v', 0x82659444, 182)), (0, 3): (('e', 0x82659524, 150),),
        (1, 0): (('t', 0x826595F8, 2), ('v', 0x826595FC, 4))},
    'sMK_dat.bin': {
        (0, 0): (('t', 0x82646924, 449), ('v', 0x82646928, 281)), (0, 3): (('e', 0x82646A04, 406),),
        (0, 5): (('t', 0x82646A20, 72), ('v', 0x82646A30, 55)), (0, 7): (('e', 0x82646ABC, 40),),
        (1, 0): (('t', 0x82646AF8, 14), ('v', 0x82646AFC, 16)), (1, 3): (('e', 0x82646BDC, 23),),
        (2, 0): (('t', 0x82646EE4, 449), ('v', 0x82646EE8, 281)), (2, 3): (('e', 0x82646FC4, 378),),
        (2, 5): (('t', 0x82646FE0, 72), ('v', 0x82646FF0, 55)), (2, 7): (('e', 0x8264707C, 40),),
        (3, 0): (('t', 0x82646CAC, 312), ('v', 0x82646CB0, 214)), (3, 3): (('e', 0x82646D7C, 148),),
        (4, 0): (('t', 0x82646DCC, 457), ('v', 0x82646DD0, 366)), (4, 3): (('e', 0x82646E9C, 406),)},
    'sNY2_dat.bin': {
        (0, 0): (('t', 0x82674AB0, 794), ('v', 0x82674AB4, 539)), (0, 3): (('e', 0x82674B90, 113),),
        (1, 0): (('t', 0x82674C68, 18), ('v', 0x82674C6C, 12)), (1, 3): (('e', 0x82674D48, 20),)},
    'sNY_dat.bin': {
        (0, 0): (('t', 0x826662D8, 23), ('v', 0x826662DC, 28)), (0, 3): (('e', 0x826663B8, 275),),
        (0, 5): (('t', 0x826663D4, 10), ('v', 0x826663E4, 8)), (0, 7): (('e', 0x82666470, 8),),
        (1, 0): (('t', 0x826664B0, 18), ('v', 0x826664B4, 16)), (1, 3): (('e', 0x82666594, 38),),
        (1, 5): (('t', 0x826665B8, 10), ('v', 0x826665C0, 8)), (1, 7): (('e', 0x82666644, 8),),
        (2, 0): (('t', 0x82666680, 1055), ('v', 0x82666684, 579)), (2, 3): (('e', 0x82666760, 38),)},
    'sPRO_dat.bin': {(0, 0): (('t', 0x8267F3C0, 234), ('v', 0x8267F3C4, 120)), (0, 3): (('e', 0x8267F49C, 20),)},
    'sRAY_dat.bin': {(0, 0): (('t', 0x826990D8, 166), ('v', 0x826990DC, 96)), (0, 3): (('e', 0x826991B0, 72),)},
    'sRN_dat.bin': {
        (0, 0): (('t', 0x826AE7E4, 12), ('v', 0x826AE7E8, 10)), (0, 3): (('e', 0x826AE8C4, 213),),
        (0, 5): (('t', 0x826AE8E0, 34), ('v', 0x826AE8F0, 20)), (0, 7): (('e', 0x826AE97C, 32),),
        (1, 0): (('t', 0x826AE9B8, 10), ('v', 0x826AE9BC, 8)), (1, 3): (('e', 0x826AEA98, 12),),
        (2, 0): (('t', 0x826AEB6C, 121), ('v', 0x826AEB70, 67)), (2, 3): (('e', 0x826AEC4C, 333),),
        (2, 5): (('t', 0x826AEC68, 104), ('v', 0x826AEC78, 66)), (2, 7): (('e', 0x826AED04, 56),),
        (3, 0): (('t', 0x826AEF14, 12), ('v', 0x826AEF18, 10)), (3, 3): (('e', 0x826AEFE4, 213),),
        (4, 0): (('t', 0x826AF034, 26), ('v', 0x826AF038, 32)),
        (5, 0): (('t', 0x826AED3C, 12), ('v', 0x826AED40, 10)), (5, 3): (('e', 0x826AEE1C, 231),),
        (5, 5): (('t', 0x826AEE38, 34), ('v', 0x826AEE48, 20)), (5, 7): (('e', 0x826AEED4, 32),)},
    'sSAF_dat.bin': {
        (0, 0): (('t', 0x826B48A0, 290), ('v', 0x826B48A4, 190)), (0, 3): (('e', 0x826B4980, 142),),
        (1, 0): (('t', 0x826B4A58, 464), ('v', 0x826B4A5C, 263)), (1, 3): (('e', 0x826B4B38, 178),),
        (2, 0): (('t', 0x826B4C10, 140), ('v', 0x826B4C14, 76)), (2, 3): (('e', 0x826B4CEC, 43),)},
    'sTC_dat.bin': {
        (0, 0): (('t', 0x826C7708, 148), ('v', 0x826C770C, 90)), (0, 3): (('e', 0x826C77E8, 188),),
        (1, 0): (('t', 0x826C78C0, 84), ('v', 0x826C78C4, 64)), (1, 3): (('e', 0x826C7998, 64),),
        (2, 0): (('t', 0x826C7A70, 148), ('v', 0x826C7A74, 90)), (2, 3): (('e', 0x826C7B50, 188),),
        (3, 0): (('t', 0x826C7C28, 84), ('v', 0x826C7C2C, 64)), (3, 3): (('e', 0x826C7D00, 64),),
        (4, 0): (('t', 0x826C7DD8, 148), ('v', 0x826C7DDC, 90)), (4, 3): (('e', 0x826C7EB8, 188),),
        (5, 0): (('t', 0x826C7F90, 84), ('v', 0x826C7F94, 64)), (5, 3): (('e', 0x826C8068, 64),),
        (6, 0): (('t', 0x826C8140, 148), ('v', 0x826C8144, 90)), (6, 3): (('e', 0x826C8220, 188),),
        (7, 0): (('t', 0x826C82F8, 84), ('v', 0x826C82FC, 64)), (7, 3): (('e', 0x826C83D0, 64),),
        (8, 0): (('t', 0x826C84D0, 64), ('v', 0x826C84D4, 80)), (8, 3): (('e', 0x826C8560, 36),),
        (9, 0): (('t', 0x826C85F0, 64), ('v', 0x826C85F4, 80)), (9, 3): (('e', 0x826C8680, 36),),
        (10, 0): (('t', 0x826C8710, 64), ('v', 0x826C8714, 80)), (10, 3): (('e', 0x826C87A0, 36),),
        (11, 0): (('t', 0x826C8830, 64), ('v', 0x826C8834, 80)), (11, 3): (('e', 0x826C88C0, 36),),
        (12, 0): (('t', 0x826C8950, 64), ('v', 0x826C8954, 80)), (12, 3): (('e', 0x826C89E0, 36),)},
    'sTS2_dat.bin': {
        (0, 0): (('t', 0x826F9F20, 24), ('v', 0x826F9F24, 18)), (0, 3): (('e', 0x826FA000, 139),),
        (1, 0): (('t', 0x826FA0DC, 28), ('v', 0x826FA0E0, 20)), (1, 3): (('e', 0x826FA1AC, 30),)},
    'sTS_dat.bin': {
        (0, 0): (('t', 0x826F3940, 27), ('v', 0x826F3944, 32)), (0, 3): (('e', 0x826F3A20, 227),),
        (1, 0): (('t', 0x826F3AF8, 24), ('v', 0x826F3AFC, 20)), (1, 3): (('e', 0x826F3BD8, 18),),
        (2, 0): (('t', 0x826F3CB0, 36), ('v', 0x826F3CB4, 48)), (2, 3): (('e', 0x826F3D90, 73),),
        (3, 0): (('t', 0x826F3E68, 24), ('v', 0x826F3E6C, 20)), (3, 3): (('e', 0x826F3F48, 18),),
        (4, 0): (('t', 0x826F4020, 54), ('v', 0x826F4024, 80)), (4, 3): (('e', 0x826F4100, 118),),
        (5, 0): (('t', 0x826F41D8, 76), ('v', 0x826F41DC, 42)), (5, 3): (('e', 0x826F42B8, 51),),
        (6, 0): (('t', 0x826F4390, 24), ('v', 0x826F4394, 20)), (6, 3): (('e', 0x826F446C, 18),),
        (7, 0): (('t', 0x826F4540, 276), ('v', 0x826F4544, 260)), (7, 3): (('e', 0x826F4620, 319),),
        (8, 0): (('t', 0x826F48B4, 562), ('v', 0x826F48B8, 747)), (8, 3): (('e', 0x826F4984, 27),),
        (9, 0): (('t', 0x826F46F8, 18), ('v', 0x826F46FC, 13)), (9, 3): (('e', 0x826F47D8, 227),)},
}
COLL_COUNT_SITES['sKYO_dat.bin'] = COLL_COUNT_SITES['sKYN_dat.bin']   # the same file, the same code


# Stages whose collision start is SHARED code - KYN and KYO both
# run 82627548 (vtable slots 8229D784 / 8229DA3C; it picks 82612B68, the
# upper level, or 82612D20, the lower one after the fall). Patching the
# counts there gave KYO the port's counts over its own untouched file: KYO
# crashed on load. Now the stage being exported gets its own copy of the
# three functions in the xex's free code space (relative branches moved,
# the counts set in the copy) and only its slot points at it; the shared
# code keeps the game's counts.
# dat -> (vtable slot, [(function, size)], the first one being the start)
XEX_SHARED_STARTS = {
    'sKYN_dat.bin': (0x8229D784, ((0x82627548, 0x60), (0x82612B68, 0x1B4), (0x82612D20, 0x1B4))),
    'sKYO_dat.bin': (0x8229DA3C, ((0x82627548, 0x60), (0x82612B68, 0x1B4), (0x82612D20, 0x1B4))),
}


def _xex_own_start_copy(x, dat_name, counts):
    """The stage's own copy of its shared collision start (XEX_SHARED_STARTS)
    with `counts` {(section, part): {'v'|'t'|'e': n}}; the shared code and
    the slot go back to the game's when nothing differs from it."""
    slot, funcs = XEX_SHARED_STARTS[dat_name]
    sites = COLL_COUNT_SITES.get(dat_name, {})
    for key, lst in sites.items():
        for _what, va, orig in lst:
            x.set_li(va, orig)                       # the shared code as shipped
    differs = any(int(vals[w]) != orig for key, vals in counts.items()
                  for w, _va, orig in sites.get(key, ()) if w in vals)
    if not differs:
        x.w32(slot, funcs[0][0])
        return
    tag = struct.unpack('>L', ("S" + dat_name[1:4]).encode('ascii', 'replace'))[0]
    at = x.cave_block(tag, sum(n // 4 for _a, n in funcs))
    new_at, q = {}, at
    for a, n in funcs:
        new_at[a] = q
        q += n
    for a, n in funcs:
        for i in range(0, n, 4):
            va, na = a + i, new_at[a] + i
            w = x.u32(va)
            op = w >> 26
            if op == 18 and not w & 2:               # b / bl, relative
                off = w & 0x3FFFFFC
                off -= 0x4000000 if off & 0x2000000 else 0
                t = va + off
                t = new_at[a] + (t - a) if a <= t < a + n else new_at.get(t, t)
                w = (w & 0xFC000003) | ((t - na) & 0x3FFFFFC)
            elif op == 16 and not w & 2:             # bc: must stay inside
                off = w & 0xFFFC
                off -= 0x10000 if off & 0x8000 else 0
                if not a <= va + off < a + n:
                    raise ValueError("%08X: a conditional branch leaves the function; not copied" % va)
            x.w32(na, w)
    for key, vals in counts.items():
        for what, va, _orig in sites.get(key, ()):
            if what in vals:
                f = next(a for a, n in funcs if a <= va < a + n)
                x.set_li(new_at[f] + va - f, int(vals[what]))
    x.w32(slot, new_at[funcs[0][0]])


# Each stage's load (its class vtable +0x28: RAY 82697F80) books
# its own files in the stage buffers by CONSTANT sizes - lis / ori pairs of
# the shipped size + 0x10, rounded to 16 - and puts its runtime structures
# right after. A bigger stage_XX.tpr / sXX_dat.bin had its end overwritten
# at load: RAY's spectators broke when the dat sections moved down, the
# stage crashed when the collision parts went to the end of the file, the
# cubes appended to the TPR went missing. The export raises these sizes in
# the xex with the file. (AQU books only its TPR; POL, KYR none.)
# file -> (lis address, ori address, shipped constant)
STAGE_FILE_SIZE_SITES = {
    'stage_AQU.tpr': (0x82580260, 0x82580264, 0x1168810),
    'stage_BAB.tpr': (0x82581740, 0x82581744, 0x19FB810),
    'sBAB_dat.bin': (0x82581760, 0x8258176C, 0x1A810),
    'stage_BO.tpr': (0x82587220, 0x82587224, 0x21E6810),
    'sBO_dat.bin': (0x82587240, 0x8258724C, 0x40E20),
    'stage_BRI.tpr': (0x825AA660, 0x825AA664, 0x2952810),
    'sBRI_dat.bin': (0x825AA680, 0x825AA68C, 0x50B50),
    'stage_CP.tpr': (0x825B7EA0, 0x825B7EA4, 0x245C810),
    'sCP_dat.bin': (0x825B7EC0, 0x825B7ECC, 0x195B80),
    'stage_DAN.tpr': (0x825D3664, 0x825D3668, 0x2274810),
    'sDAN_dat.bin': (0x825D3684, 0x825D3690, 0x6A060),
    'stage_DS.tpr': (0x825E9DF4, 0x825E9E00, 0x2A3B810),
    'sDS_dat.bin': (0x825E9E18, 0x825E9E24, 0x34F600),
    'stage_HEL.tpr': (0x825FD050, 0x825FD054, 0x2726810),
    'sHEL_dat.bin': (0x825FD070, 0x825FD07C, 0x1DF570),
    'stage_KYN.tpr': (0x82624354, 0x82624360, 0x1F8A810),
    'sKYN_dat.bin': (0x82624378, 0x82624384, 0x27BF0),
    'stage_KYO.tpr': (0x82635F3C, 0x82635F48, 0x21AD810),
    'sKYO_dat.bin': (0x82635F60, 0x82635F6C, 0x27BF0),
    'stage_MK.tpr': (0x82645108, 0x8264510C, 0x2408010),
    'sMK_dat.bin': (0x82645128, 0x82645134, 0x373940),
    'stage_MK2.tpr': (0x826591F8, 0x826591FC, 0x2A0F010),
    'sMK2_dat.bin': (0x82659218, 0x82659224, 0x9A890),
    'stage_NY.tpr': (0x826651E8, 0x826651EC, 0x232F810),
    'sNY_dat.bin': (0x82665208, 0x82665214, 0x16550),
    'stage_NY2.tpr': (0x82674178, 0x8267417C, 0x1FBB810),
    'sNY2_dat.bin': (0x82674198, 0x826741A4, 0x55000),
    'stage_PRO.tpr': (0x8267CB90, 0x8267CB98, 0x2000010),
    'sPRO_dat.bin': (0x8267CBC4, 0x8267CBD0, 0x1DD040),
    'stage_RAY.tpr': (0x82697F90, 0x82697F98, 0x255C810),
    'sRAY_dat.bin': (0x82697FC4, 0x82697FD0, 0x57200),
    'stage_RN.tpr': (0x826AC370, 0x826AC374, 0x22EF810),
    'sRN_dat.bin': (0x826AC390, 0x826AC39C, 0x1A720),
    'stage_SAF.tpr': (0x826B50C4, 0x826B50D0, 0x13F6810),
    'sSAF_dat.bin': (0x826B50E8, 0x826B50F4, 0x266390),
    'stage_TC.tpr': (0x826CF0D0, 0x826CF0D4, 0x24DB810),
    'sTC_dat.bin': (0x826CF0F0, 0x826CF0FC, 0x23E40),
    'stage_TCR.tpr': (0x826E9BC8, 0x826E9BCC, 0x2489810),
    'sTCR_dat.bin': (0x826E9BE8, 0x826E9BF4, 0x46530),
    'stage_TS.tpr': (0x826F35B8, 0x826F35BC, 0x227B810),
    'sTS_dat.bin': (0x826F35D8, 0x826F35E4, 0x217CF0),
    'stage_TS2.tpr': (0x826F9B98, 0x826F9B9C, 0x10F5810),
    'sTS2_dat.bin': (0x826F9BB8, 0x826F9BC4, 0x1DE8F0),
}


def _ppc_d(op, rt, ra, d):
    return (op << 26) | (rt << 21) | (ra << 16) | (d & 0xFFFF)


def _ppc_x(rt, ra, rb, xo):
    return (31 << 26) | (rt << 21) | (ra << 16) | (rb << 11) | (xo << 1)


def _ppc_ha_lo(addr):
    lo = addr & 0xFFFF
    return ((addr >> 16) + (1 if lo & 0x8000 else 0)) & 0xFFFF, lo


def _xex_stage_start_code(at, section, nv, nt, ne, layout, height):
    """PPC code for a stage collision start like RAY's (826990B8): SetMesh,
    SetGrid and the flag call on the floor object 82E76500, walls on
    82E76580 from the collision section at file offset `section` of the
    stage's dat (v3.41.0: the plugin's own section sits at the file's end),
    the second mesh / outline cleared.
    `at` = the address the code goes to; returns the words (code + its 7
    floats)."""
    li = lambda rt, v: _ppc_d(14, rt, 0, v)
    addi = lambda rt, ra, v: _ppc_d(14, rt, ra, v)
    lis = lambda rt, v: _ppc_d(15, rt, 0, v)
    lwz = lambda rt, d, ra: _ppc_d(32, rt, ra, d)
    stw = lambda rs, d, ra: _ppc_d(36, rs, ra, d)
    lfs = lambda fr, d, ra: _ppc_d(48, fr, ra, d)
    std = lambda rs, d, ra: _ppc_d(62, rs, ra, d & 0xFFFC)
    ld = lambda rt, d, ra: _ppc_d(58, rt, ra, d & 0xFFFC)
    add = lambda rt, ra, rb: _ppc_x(rt, ra, rb, 266)
    lwzx = lambda rt, ra, rb: _ppc_x(rt, ra, rb, 23)
    mr = lambda ra, rs: _ppc_x(rs, ra, rs, 444)
    mtctr = lambda rs: (31 << 26) | (rs << 21) | (9 << 16) | (467 << 1)
    BCTRL, BLR, MFLR12, MTLR12 = 0x4E800421, 0x4E800020, 0x7D8802A6, 0x7D8803A6
    x0, z0, cs, _cz, nx, nz = layout
    for v in (nv, nt, ne, nx, nz):
        if not 0 <= v <= 0x7FFF:
            raise ValueError("collision count %d does not fit the game's 16-bit immediates" % v)
    code = []

    def calls(vt_off, ctr_reg=9):
        code.extend([lwz(10, 0, 30), lwz(ctr_reg, vt_off, 10), mtctr(ctr_reg), BCTRL])

    def floats(ofs, regs):
        code.extend([lis(9, cpool_ha), addi(9, 9, cpool_lo)])
        code.extend(lfs(f, ofs + 4 * k, 9) for k, f in enumerate(regs))

    # the constant pool goes after the code: two passes fix its address
    for _pass in range(2):
        code = []
        cpool = at + 4 * (n_code if _pass else 0)
        cpool_ha, cpool_lo = _ppc_ha_lo(cpool)
        code += [MFLR12, stw(12, -8, 1), std(31, -0x10, 1), std(30, -0x18, 1), std(29, -0x20, 1),
                 _ppc_d(37, 1, 1, -0x90)]                              # stwu r1,-0x90(r1)
        code += [lis(10, 0x82E7), addi(30, 10, 0x6500), addi(29, 10, 0x64F0), li(10, 1), stw(10, 0, 29)]
        code += [lis(11, 0x831A), addi(11, 11, 0x64E4),                # dat table, per stage slot
                 lis(10, 0x82FD), _ppc_d(34, 10, 10, -0x3699),         # lbz r10, slot
                 (21 << 26) | (10 << 21) | (8 << 16) | (2 << 11) | (0 << 6) | (31 << 1),   # rotlwi r8,r10,2
                 lwzx(11, 8, 11), lis(10, (section >> 16) & 0xFFFF), _ppc_d(24, 10, 10, section & 0xFFFF),
                 add(31, 10, 11)]                            # r31 = dat + the section's file offset (ori)
        # SetMesh(verts, nv, tris, nt, default height)
        code += [lwz(10, 0, 31), add(4, 10, 31), lwz(10, 4, 31), add(6, 10, 31), li(5, nv), li(7, nt)]
        floats(0, [1])
        code += [mr(3, 30)]
        calls(8)
        # SetGrid(grid, xmin, xmax, zmin, zmax, cell, nz r7 + 0x54(r1), nx r10) - v3.75.0: r10 is the
        # X count (floor +0x58, as KYO's own start stores it); it was given nz (exports make square grids)
        code += [lwz(10, 8, 31), add(4, 10, 31), li(7, nz), stw(7, 0x54, 1)]
        floats(4, [1, 2, 3, 4, 5])
        code += [mr(3, 30), lwz(10, 0, 30), lwz(6, 0x10, 10), li(10, nx), mtctr(6), BCTRL]
        # vtable +0 with the flag word
        code += [mr(4, 29), mr(3, 30)]
        calls(0, 5)
        # walls
        code += [lis(10, 0x82E7), addi(3, 10, 0x6580), lwz(10, 0xC, 31), add(10, 10, 31), stw(10, 8, 3),
                 li(10, ne), stw(10, 4, 3), lwz(10, 0x10, 31), add(10, 10, 31), stw(10, 0xC, 3)]
        code.append(0x48000001 | ((XEX_SET_WALLS - (at + 4 * len(code))) & 0x03FFFFFC))
        # second mesh and outline: none
        code += [lis(11, 0x82E7), addi(31, 11, 0x6640), li(7, 0), li(6, 0), li(5, 0), li(4, 0), mr(3, 31),
                 lwz(11, 0, 31), lwz(10, 8, 11)]
        floats(24, [1])
        code += [mtctr(10), BCTRL]
        code += [li(8, 0), stw(8, 0x54, 1), li(10, 0), li(7, 0), li(4, 0)]
        floats(24, [1, 2, 3, 4, 5])                         # (r9 = the pool: the method next)
        code += [lwz(11, 0, 31), lwz(6, 0x10, 11), mr(3, 31), mtctr(6), BCTRL]
        code += [li(11, 0), stw(11, 0x80, 31), stw(11, 0x84, 31),
                 lis(11, 0x82E7), addi(3, 11, 0x66D0), li(11, 0), stw(11, 8, 3), stw(11, 0xC, 3), stw(11, 4, 3)]
        code.append(0x48000001 | ((XEX_SET_WALLS - (at + 4 * len(code))) & 0x03FFFFFC))
        code += [addi(1, 1, 0x90), lwz(12, -8, 1), MTLR12, ld(29, -0x20, 1), ld(30, -0x18, 1), ld(31, -0x10, 1),
                 BLR]
        n_code = len(code)
    pool = [height, x0, x0 + nx * cs, z0, z0 + nz * cs, cs, 0.0]
    return code + [struct.unpack('>L', struct.pack('>f', float(v)))[0] for v in pool]


class _Xex:
    """An unencrypted, basic-compressed XEX2 (doa4.xex / default.xex as the
    DOA4 tools write it): virtual address -> file offset through the
    compression blocks (doa4_xex_tool.py's Xex)."""

    def __init__(self, path):
        self.path = path
        self.raw = bytearray(Path(path).read_bytes())
        if self.raw[:4] != b'XEX2':
            raise ValueError("%s is not an XEX2 file" % path)
        _m, self.pe_off, _r, _s, n = struct.unpack_from('>IIIII', self.raw, 4)
        hdr = dict(struct.unpack_from('>II', self.raw, 24 + 8 * i) for i in range(n))
        fi = hdr.get(0x3FF)
        if fi is None:
            raise ValueError("%s: no file format header" % path)
        size, enc, comp = struct.unpack_from('>IHH', self.raw, fi)
        if enc != 0 or comp != 1:
            raise ValueError("%s is encrypted or not basic-compressed (decrypt it with the DOA4 xex tools / "
                             "xextool -e u -c b first)" % path)
        self.blocks = []
        img, src = 0, self.pe_off
        for i in range((size - 8) // 8):
            ds, zs = struct.unpack_from('>II', self.raw, fi + 8 + 8 * i)
            self.blocks.append((img, src, ds))
            img += ds + zs
            src += ds
        self.changed = {}

    def off(self, va, n=4):
        io = va - XEX_BASE
        for img, src, ds in self.blocks:
            if img <= io and io + n <= img + ds:
                return src + io - img
        raise ValueError("address %08X is not in the xex file" % va)

    def u32(self, va):
        return struct.unpack_from('>L', self.raw, self.off(va))[0]

    def w32(self, va, v):
        o = self.off(va)
        if struct.unpack_from('>L', self.raw, o)[0] != v & 0xFFFFFFFF:
            self.changed[va] = v & 0xFFFFFFFF
            struct.pack_into('>L', self.raw, o, v & 0xFFFFFFFF)

    def set_lis_ori(self, lis_va, ori_va, value):
        a, b = self.u32(lis_va), self.u32(ori_va)
        if (a >> 26) != 15 or (b >> 26) != 24:
            raise ValueError("%08X / %08X are not the expected lis / ori - another game version?" % (lis_va, ori_va))
        self.w32(lis_va, (a & 0xFFFF0000) | ((value >> 16) & 0xFFFF))
        self.w32(ori_va, (b & 0xFFFF0000) | (value & 0xFFFF))

    def set_li(self, va, value):
        w = self.u32(va)
        if (w >> 26) != 14 or (w >> 16) & 0x1F != 0:
            raise ValueError("%08X is not the expected li instruction (%08X) - another game version?" % (va, w))
        if not 0 <= value <= 0x7FFF:
            raise ValueError("count %d does not fit the game's 16-bit immediate" % value)
        self.w32(va, (w & 0xFFFF0000) | value)

    def cave_block(self, key, n_words):
        """Address for a plugin block of n_words tagged `key` (4 bytes) in the
        free code space: the same block again on a later export, else new
        space after doa4_xex_tool.py's (its 'CAVE' header holds the end)."""
        lo, hi = XEX_CAVE
        if self.u32(lo) != 0x43415645:                       # 'CAVE'
            self.w32(lo, 0x43415645)
            self.w32(lo + 4, lo + 0x20)
        p = lo + 0x20
        end = self.u32(lo + 4)
        while p + 12 <= end:                                 # plugin blocks: 'DCOL' key size
            if self.u32(p) == 0x44434F4C:
                size = self.u32(p + 8)
                if self.u32(p + 4) == key and size >= n_words:
                    return p + 12
                p += 12 + 4 * size
                continue
            p += 4
        p = (end + 15) & ~15
        if p + 12 + 4 * n_words > hi:
            raise ValueError("the xex's free code space is full")
        self.w32(p, 0x44434F4C)
        self.w32(p + 4, key)
        self.w32(p + 8, n_words)
        self.w32(lo + 4, p + 12 + 4 * n_words)
        return p + 12

    def save(self):
        keep = self.path + ".orig"
        if not os.path.isfile(keep):
            Path(keep).write_bytes(Path(self.path).read_bytes())
        Path(self.path).write_bytes(bytes(self.raw))

    def toml(self, title):
        lines = ['[[patch]]', '    name = "%s"' % title, '    author = "DOA4 TPR Blender plugin"',
                 '    is_enabled = true', '']
        for va in sorted(self.changed):
            lines += ['    [[patch.be32]]', '        address = 0x%08X' % va, '        value = 0x%08X' % self.changed[va]]
        return "\n".join(lines) + "\n"


def _xex_find(*dirs):
    """default.xex in or above any of the directories (the game folder)."""
    for d in dirs:
        d = Path(d).resolve() if d else None
        while d is not None:
            for nm in ("default.xex", "doa4.xex"):
                if (d / nm).is_file():
                    return str(d / nm)
            d = d.parent if d.parent != d else None
    return None


def _xex_apply_collision(xex_path, dat_name, counts, start, report):
    """Write the collision counts {(section, part): {'v'|'t'|'e': n}} of a
    stage file and, for a stage without collision, its start ({section, nv,
    nt, ne, layout, height}) into the xex. Returns the patch's Xenia TOML."""
    x = _Xex(xex_path)
    sites = COLL_COUNT_SITES.get(dat_name, {})
    if dat_name in XEX_SHARED_STARTS:
        _xex_own_start_copy(x, dat_name, counts)
        counts = {}
    for key, vals in sorted(counts.items()):
        for what, va, orig in sites.get(key, ()):
            if what in vals:
                x.set_li(va, int(vals[what]))
    if start is not None:
        slot = XEX_STAGE_START_SLOTS[dat_name]
        cur = x.u32(slot)
        tag = struct.unpack('>L', dat_name[1:5].encode('ascii', 'replace').ljust(4, b'_'))[0]
        words = _xex_stage_start_code(0, start['offset'], start['nv'], start['nt'], start['ne'],
                                      start['layout'], start['height'])
        at = x.cave_block(tag, len(words))
        words = _xex_stage_start_code(at, start['offset'], start['nv'], start['nt'], start['ne'],
                                      start['layout'], start['height'])
        for i, w in enumerate(words):
            x.w32(at + 4 * i, w)
        if cur not in (XEX_NO_COLL_START, at) and dat_name[1:-8] not in FREE_STAGE_SLOTS:
            report['warnings'].append("%s: the stage's start slot held %08X (not the game's); replaced"
                                      % (dat_name, cur))
        x.w32(slot, at)
    if x.changed:
        x.save()
    return x.toml("%s collision" % dat_name), len(x.changed)


def _xex_stage_menu(xex_path, entry, stage_id, report):
    """The versus menu entry `entry` (STAGE_MENU_ORDER) selects
    stage id `stage_id`; any other entry that held the id before gets its
    shipped stage back. Returns (toml, words changed)."""
    x = _Xex(xex_path)
    orig = {c: STAGE_SLOT_IDS.get(c, 0xFF) for c in STAGE_MENU_ORDER}
    for k, c in enumerate(STAGE_MENU_ORDER):
        va = STAGE_MENU_TABLE + 0x10 * k
        w = x.u32(va)
        if c == entry:
            want = stage_id
        elif (w >> 24) == stage_id:
            want = orig[c]                   # an entry given to this slot by an earlier export
        else:
            continue
        x.w32(va, (want << 24) | (w & 0xFFFFFF))
    if x.changed:
        x.save()
    return x.toml("stage menu"), len(x.changed)


def _coll_apply_xex(report, dat_out, search_dirs):
    """After the stage files: the collision counts / start of each stage file
    into the game's xex (DOA4 > Export > Game xex, else default.xex found in or
    above the output / stage folders), plus a Xenia patch beside the file."""
    for dat_name, info in report.get('_xex', {}).items():
        if info.get('grid'):
            report['warnings'].append("%s: the floor reaches past the grid set in the stage's code - only doa4mods "
                                      "(Export mode DOA4MODS, 0.62 or later) makes that grid bigger; patched into "
                                      "the xex, the floor outside it is not found in game" % dat_name)
        need = info['raised'] or info['start'] is not None
        if not need and not info['counts']:
            continue
        xp = report.get('_game_xex') or _xex_find(*search_dirs)
        if not xp or not os.path.isfile(xp):
            if need:
                raise ValueError(
                    "%s: more collision than the stage's code reads (or a stage without collision) - the "
                    "plugin raises the game's counts in its xex, but none was found. Set DOA4 > Export > Game "
                    "xex to your default.xex" % dat_name)
            continue
        try:
            toml, n = _xex_apply_collision(xp, dat_name, info['counts'], info['start'], report)
        except ValueError as ex:
            if need:
                raise ValueError("%s: %s" % (os.path.basename(xp), ex))
            continue
        if n:
            out = os.path.join(os.path.dirname(dat_out), dat_name + ".patch.toml")
            Path(out).write_text(toml)
            report.setdefault('xex', []).append((xp, dat_name, n))
            report['warnings'].append("%s: %d words of %s changed for %s (backup %s.orig; Xenia patch %s)" % (
                os.path.basename(xp), n, xp, dat_name, os.path.basename(xp), os.path.basename(out)))


def _stage_sizes_apply_xex(report, files, search_dirs):
    """The stage files' sizes into the xex (STAGE_FILE_SIZE_SITES):
    the booked size goes up with a bigger file (never below the shipped one;
    back to it when the file is that size again)."""
    need = {}
    for path in files:
        name = os.path.basename(path)
        if name in STAGE_FILE_SIZE_SITES and os.path.isfile(path):
            need[name] = max(STAGE_FILE_SIZE_SITES[name][2], (os.path.getsize(path) + 0x10) & ~0xF)
    if not need:
        return
    grown = {n: v for n, v in need.items() if v != STAGE_FILE_SIZE_SITES[n][2]}
    xp = report.get('_game_xex') or _xex_find(*search_dirs)
    if not xp or not os.path.isfile(xp):
        if grown:
            raise ValueError("%s grew: the stage's code books the shipped size and overwrites the rest at load "
                             "- the plugin raises it in the game's xex, but none was found. Set DOA4 > Export > Game "
                             "xex to your default.xex" % ", ".join(sorted(grown)))
        return
    x = _Xex(xp)
    try:
        for n, v in sorted(need.items()):
            lis_va, ori_va, _orig = STAGE_FILE_SIZE_SITES[n]
            x.set_lis_ori(lis_va, ori_va, v)
    except ValueError as ex:
        if grown:
            raise ValueError("%s: %s" % (os.path.basename(xp), ex))
        return
    if x.changed:
        x.save()
        out = os.path.join(os.path.dirname(files[0]), os.path.splitext(os.path.basename(files[0]))[0]
                           + ".sizes.patch.toml")
        Path(out).write_text(x.toml("stage file sizes"))
        report['warnings'].append("%s: stage file sizes booked for %s (%s; Xenia patch %s)" % (
            os.path.basename(xp), ", ".join("%s 0x%X" % kv for kv in sorted(need.items())), xp,
            os.path.basename(out)))
