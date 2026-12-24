"""Settings of new chains: automatic values, limits and presets from the game."""


NEWCHAIN_BASE = 0x8000      # swing id chain numbers of chains made in Blender
NEWCHAIN_MAX_JOINTS = 64    # the vertex writer handles 64 segments (8233B068)


# median of the 1068 shipped vertex chains (output 0xFFFE): the record's
# parameters when the costume has no chain to copy
NEWCHAIN_DEFAULTS = {"gravity": 0.01, "follow": 0.415, "damping": 0.7, "stiff_decay": 0.7,
                     "stiffness": 0.0, "wind": 0.4, "max_move": 0.05}


# The record's rest direction (+0x24) is added to every segment's
# movement each frame (82338C30; DOA4 Decomp CHR_ChainStep), so its LENGTH is
# the pull back to the modelled pose: shipped vertex chains median 0.0485,
# chains of 15 cm+ on Hips (skirts, tails; 28 in 12 costumes) median 0.008
# with gravity 0.015, follow 1, damping 0.3, decay 0.5. v3.46 wrote a unit
# vector - 125x the shipped skirts' pull against gravity 0.01: AYA02_DOAD's
# tail and skirt held their modelled pose.
NEWCHAIN_REST = 0.0485
NEWCHAIN_HIPS_DEFAULTS = {"gravity": 0.015, "follow": 1.0, "damping": 0.3, "stiff_decay": 0.5,
                          "stiffness": 0.0, "wind": 0.4, "max_move": 0.05}
NEWCHAIN_HIPS_REST = 0.008


# collision shapes for a new chain on Hips with nothing to copy: aya01's long
# hip ribbon (7 x 12.5 cm; .cat +0x3760): Chest box, Head, Hips and both legs'
# thighs / shins (virtual bones 0x82-0x89, built for every fighter by
# 82335A18) - so a skirt or tail is pushed by the legs instead of passing
# through them. Entries {bone, type, 2 pad, 6 floats} (82339498).
NEWCHAIN_HIPS_SHAPES = bytes.fromhex(
    "00010000be4ccccd3e4ccccdbd9581063e9f3b64bde76c8b3e010625010200003f800000000000003ced91683e051eb8"
    "3c8b43963e18937502030000000000003d03126f3cb439583e3851ec000000000000000088020000400000003d4ccccd"
    "000000003ddd2f1bbd23d70a3e75c28f890200004000000000000000000000003dc49ba6be4ccccd0000000084020000"
    "40000000bd4ccccd000000003ddd2f1bbd23d70a3e75c28f850200004000000000000000800000003dc49ba6be4ccccd"
    "0000000082020000400000003ca3d70a000000003e051eb8000000003ee666668602000040000000bca3d70a00000000"
    "3e051eb8000000003ee66666")


# Every chain setting the game has (record +8 .. +0x40 and the rest
# pull = the length of +0x24), in the order of NEWCHAIN_SETTINGS
NEWCHAIN_SETTINGS = (
    ("gravity", "Gravity", "How strongly it is pulled down. The game uses 0.002 to 0.03, for skirts and tails about "
                           "0.015", -1.0, 0.1, 0.0, 0.04),
    ("follow", "Follow", "How far it stays behind when the body moves. 1 = it flows behind, lower = it moves along with "
                         "the body", -1.0, 2.0, 0.0, 1.2),
    ("damping", "Damping", "How much of its speed it keeps. Low = it comes to rest quickly, high = it keeps swinging. "
                           "The game uses 0.1 to 0.9", -1.0, 1.0, 0.0, 1.0),
    ("rest", "Shape hold", "How strongly it goes back to the shape you modelled. Higher = stiffer. The game uses 0.002 "
                           "to 0.01 for skirts and 0.02 to 0.3 for hair", -1.0, 1.0, 0.0, 0.3),
    ("stiff_decay", "Hold falloff", "How much of the shape hold reaches the tip. 1 = all of it, 0.3 = only the first "
                                    "bones hold their shape", -1.0, 1.2, 0.0, 1.1),
    ("stiffness", "Bend stiffness", "How straight it stays from one bone to the next", -1.0, 1.0, 0.0, 1.0),
    ("wind", "Wind", "How much the stage's wind moves it", -1.0, 1.0, 0.0, 1.0),
    ("max_move", "Max speed", "The furthest a bone can move in one frame, in metres. The game uses 0.008 to 0.1",
     -1.0, 0.2, 0.0, 0.1),
)
NEWCHAIN_AUTO = -0.5      # At or below = automatic (kor06 has gravity -0.005)
NEWCHAIN_SETTING_NAMES = tuple(n for n, *_r in NEWCHAIN_SETTINGS)


# the game's own chain settings (all costumes' .cat, one per costume and body
# bone - the longest vertex chain - with duplicates merged): gravity, follow,
# damping, rest, stiff_decay, stiffness, wind, max_move
CHAIN_PRESETS = (
    ('P00', 'Chest: hyt02, ryu00, ryu03 (0.62 m)', (0.015, 1.2, 0.5, 0.0, 1.0, 0.0, 0.5, 0.05)),
    ('P01', 'Chest: kor02, kor05, kor07 (0.07 m)', (0.005, 0.4, 0.2, 0.015, 0.5, 0.0, 0.2, 0.05)),
    ('P02', 'Chest: boy00, boy02 (0.47 m)', (0.02, 1.0, 0.3, 0.0, 0.5, 0.0, 0.4, 0.05)),
    ('P03', 'Chest: cri00, cri01 (0.06 m)', (0.03, 0.8, 0.2, 0.0, 0.8, 0.0, 0.2, 0.015)),
    ('P04', 'Chest: hel00, hel05 (0.37 m)', (0.015, 0.8, 0.9, 0.003, 0.9, 0.0, 0.7, 0.012)),
    ('P05', 'Chest: bay01 (0.17 m)', (0.01, 0.6, 0.6, 0.0386, 0.7, 0.2, 0.5, 0.05)),
    ('P06', 'Chest: boy03 (0.20 m)', (0.006, 0.9, 0.5, 0.026, 0.8, 0.0, 0.5, 0.025)),
    ('P07', 'Chest: boy04 (0.21 m)', (0.02, 0.8, 0.3, 0.0187, 0.9, 0.0, 0.4, 0.05)),
    ('P08', 'Chest: bra02 (0.05 m)', (0.01, 0.5, 0.8, 0.0, 0.3, 0.5, 1.0, 0.025)),
    ('P09', 'Chest: hak06 (0.12 m)', (0.017, 0.8, 0.9, 0.003, 0.9, 0.0, 0.7, 0.012)),
    ('P10', 'Chest: hel06 (0.26 m)', (0.015, 0.8, 0.9, 0.0, 0.9, 0.0, 0.7, 0.012)),
    ('P11', 'Chest: kor06 (0.07 m)', (-0.005, 0.4, 0.2, 0.015, 1.0, 0.0, 0.6, 0.05)),
    ('P12', 'Chest: lis03 (0.06 m)', (0.01, 0.4, 0.2, 0.0032, 0.2, 0.0, 0.3, 0.05)),
    ('P13', 'Chest: zac00 (0.13 m)', (0.01, 0.5, 0.5, 0.03, 0.8, 0.2, 0.4, 0.04)),
    ('P14', 'Head: leiAA, leiCA, leiCB +7 (0.10 m)', (0.005, 0.4, 0.8, 0.0468, 0.9, 0.1, 0.4, 0.012)),
    ('P15', 'Head: hakAA, hakAB, hakAC +4 (0.29 m)', (0.007, 0.4, 0.8, 0.1434, 0.4, 0.0, 0.4, 0.04)),
    ('P16', 'Head: hel06, helAA, helAB +3 (0.84 m)', (0.012, 0.35, 0.6, 0.0427, 0.4, 0.1, 0.4, 0.042)),
    ('P17', 'Head: tin00, tin01, tin02 +2 (0.22 m)', (0.01, 0.7, 0.8, 0.0538, 0.93, 0.0, 0.4, 0.075)),
    ('P18', 'Head: gen00, gen01, gen02 +1 (0.45 m)', (0.013, 1.0, 0.5, 0.008, 0.4, 0.0, 0.6, 0.05)),
    ('P19', 'Head: hyt00, hyt01, hyt02 +1 (0.30 m)', (0.01, 0.55, 0.7, 0.3142, 0.8, 0.0, 0.5, 0.012)),
    ('P20', 'Head: bra01, bra02, bra03 (0.15 m)', (0.007, 0.4, 0.6, 0.0739, 0.6, 0.0, 0.4, 0.075)),
    ('P21', 'Head: leiBA, leiEA, leiGA (0.22 m)', (0.005, 0.5, 0.4, 0.01, 0.4, 0.1, 0.4, 0.012)),
    ('P22', 'Head: korAA, korAB (0.27 m)', (0.007, 0.4, 0.8, 0.0361, 0.4, 0.0, 0.7, 0.04)),
    ('P23', 'Head: lisAA, lisEA (0.16 m)', (0.01, 0.8, 0.8, 0.1607, 0.8, 0.0, 0.8, 0.075)),
    ('P24', 'Head: lisCA, lisFA (0.22 m)', (0.002, 0.4, 0.5, 0.0215, 1.0, 0.3, 0.3, 0.05)),
    ('P25', 'Head: ayaAA (0.18 m)', (0.005, 0.4, 0.8, 0.0579, 0.9, 0.1, 0.4, 0.012)),
    ('P26', 'Head: boyAA (0.16 m)', (0.003, 0.4, 0.6, 0.0835, 0.6, 0.1, 0.4, 0.008)),
    ('P27', 'Head: criAA (0.17 m)', (0.003, 0.3, 0.35, 0.1071, 0.9, 0.1, 0.4, 0.008)),
    ('P28', 'Head: einAA (0.30 m)', (0.005, 0.55, 0.6, 0.2956, 0.8, 0.0, 0.4, 0.012)),
    ('P29', 'Head: kasAA (0.14 m)', (0.007, 0.3, 0.8, 0.1003, 0.544, 0.0, 0.5, 0.075)),
    ('P30', 'Head: kasBA (0.36 m)', (0.014, 0.7, 0.55, 0.0141, 0.4, 0.0, 0.5, 0.075)),
    ('P31', 'Head: kasCA (0.56 m)', (0.008, 0.7, 0.8, 0.0262, 0.85, 0.0, 0.5, 0.075)),
    ('P32', 'Head: kasDA (0.48 m)', (0.007, 0.45, 0.8, 0.0479, 0.7, 0.0, 0.6, 0.075)),
    ('P33', 'Head: lisBA (0.18 m)', (0.02, 1.0, 0.3, 0.0206, 0.5, 0.0, 0.4, 0.05)),
    ('P34', 'Head: lisDA (0.10 m)', (0.02, 1.0, 0.3, 0.002, 0.5, 0.0, 0.4, 0.05)),
    ('P35', 'Head: ryu01 (0.64 m)', (0.008, 0.6, 0.7, 0.0262, 0.8, 0.1, 0.6, 0.03)),
    ('P36', 'Head: zac01 (0.30 m)', (0.02, 0.7, 0.3, 0.0, 0.4, 0.0, 0.4, 0.05)),
    ('P37', 'Head: zac02 (0.25 m)', (0.003, 0.3, 0.3, 0.0158, 0.2, 0.2, 0.4, 0.03)),
    ('P38', 'Hips: kas00, kas05, kas06 (0.16 m)', (0.02, 1.0, 0.3, 0.008, 0.5, 0.0, 0.4, 0.05)),
    ('P39', 'Hips: kor02, kor07 (0.12 m)', (0.004, 0.7, 0.5, 0.2562, 0.65, 0.0, 0.6, 0.05)),
    ('P40', 'Hips: kor05, kor06 (0.12 m)', (0.005, 0.7, 0.8, 0.3606, 0.9, 0.0, 0.6, 0.05)),
    ('P41', 'Hips: lis01, zac00 (0.10 m)', (0.02, 1.0, 0.3, 0.002, 0.5, 0.0, 0.4, 0.05)),
    ('P42', 'Hips: tin01, tin02 (0.51 m)', (0.01, 1.0, 0.8, 0.0, 0.3, 0.2, 1.0, 0.025)),
    ('P43', 'Hips: aya00 (0.12 m)', (0.01, 1.0, 0.8, 0.003, 0.3, 0.5, 1.0, 0.025)),
    ('P44', 'Hips: aya01 (0.88 m)', (0.012, 1.0, 0.5, 0.0107, 0.8, 0.03, 0.5, 0.05)),
    ('P45', 'Hips: bra02 (0.55 m)', (0.015, 0.3, 0.5, 0.0, 0.5, 0.0, 0.5, 0.02)),
    ('P46', 'Hips: cri06 (0.37 m)', (0.005, 0.1, 0.13, 0.0036, 0.5, 0.3, 0.1, 0.05)),
    ('P47', 'Hips: ein02 (0.34 m)', (0.008, 0.8, 0.6, 0.0, 0.25, 0.0, 0.45, 0.04)),
    ('P48', 'Hips: hyt00 (0.35 m)', (0.015, 0.8, 0.9, 0.0, 0.9, 0.4, 0.7, 0.012)),
    ('P49', 'Hips: leo01 (0.42 m)', (0.015, 0.8, 0.9, 0.0158, 0.9, 0.0, 0.7, 0.012)),
    ('P50', 'Hips: lis00 (0.14 m)', (0.008, 1.0, 0.9, 0.0022, 0.7, 0.0, 1.0, 0.05)),
    ('P51', 'Hips: lis03 (0.52 m)', (0.01, 1.0, 0.8, 0.0, 0.3, 0.2, 0.3, 0.025)),
)
NEWCHAIN_FIELDS = (("gravity", 0x8), ("follow", 0xC), ("damping", 0x10), ("stiff_decay", 0x34),
                   ("stiffness", 0x38), ("wind", 0x3C), ("max_move", 0x40))


# Automatic settings of a new chain on the hips, by its length.
# Short ones are panels of a skirt. They hold their modelled shape like
# kor05's hip pieces; with loose settings the panels move apart and the cloth
# between them tears.
NEWCHAIN_HIPS_SHORT = dict(zip(("gravity", "follow", "damping", "rest", "stiff_decay", "stiffness", "wind", "max_move"),
                               (0.005, 0.7, 0.8, 0.3606, 0.9, 0.0, 0.6, 0.05)))
NEWCHAIN_SHORT_PANEL = 0.3     # m: a Hips chain shorter than this is a skirt panel


# Long ones are tails and ribbons: the usual values of the game's hip chains.
NEWCHAIN_HIPS_LONG = dict(zip(("gravity", "follow", "damping", "rest", "stiff_decay", "stiffness", "wind", "max_move"),
                              (0.015, 1.0, 0.3, 0.008, 0.5, 0.0, 0.4, 0.05)))


def _chain_auto_settings(bone_name, total_len=None):
    """The values the export uses for settings left at -1 (no chain copied)."""
    if bone_name == "Hips" and total_len is not None:
        return dict(NEWCHAIN_HIPS_SHORT if total_len < NEWCHAIN_SHORT_PANEL else NEWCHAIN_HIPS_LONG)
    hips = bone_name == "Hips"
    d = dict(NEWCHAIN_HIPS_DEFAULTS if hips else NEWCHAIN_DEFAULTS)
    d['rest'] = NEWCHAIN_HIPS_REST if hips else NEWCHAIN_REST
    return d
