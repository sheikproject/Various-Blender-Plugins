"""Costume catalogue (.cat): finding it, its command list, object slots and transform channels."""

import math
import os
import struct


def find_cat_for_tpr(filename, model_root=None):
    """Find the CAT belonging to a TPR. Prefer exact basename, then importer
    metadata, then a single valid .cat in the same directory. This matters for
    exported files such as untitled.tpr when the original source was aya00.tpr."""
    filename = os.path.abspath(filename)
    exact = os.path.splitext(filename)[0] + ".cat"
    if os.path.isfile(exact):
        return exact

    if model_root is not None:
        remembered = str(model_root.get("DOA_CAT_FILE", ""))
        if remembered and os.path.isfile(remembered):
            return remembered

    folder = os.path.dirname(filename)
    cats = []
    try:
        for name in os.listdir(folder):
            if name.lower().endswith(".cat"):
                candidate = os.path.join(folder, name)
                try:
                    with open(candidate, "rb") as f:
                        if f.read(4) == b"CAT\0":
                            cats.append(os.path.abspath(candidate))
                except OSError:
                    pass
    except OSError:
        cats = []

    if len(cats) == 1:
        print("DOA4: using fallback CAT:", cats[0])
        return cats[0]
    if cats:
        # Prefer a CAT whose basename matches the TPR model name after common
        # exporter prefixes such as 'untitled'. Otherwise do not guess.
        stem = os.path.splitext(os.path.basename(filename))[0].lower()
        for candidate in cats:
            if os.path.splitext(os.path.basename(candidate))[0].lower() == stem:
                return candidate
    return None


def parse_cat(filename):
    """Read the skeleton/model classification block used by DOA4 TPR files.

    CAT parsing is deliberately isolated from the global TPR fread context.
    The original importer temporarily swapped fglb["file"], which could
    leave the reader pointing at a closed CAT file when parsing resumed.
    """
    # The game's own reader (82355340 / 82354328, DOA4 Decomp
    # src/chr/chr_cat.c). Returns [tier 1 (high), tier 2 (low), tier 4
    # (shadow)] as {object: (slot, code)}. Prop-set entries (0xA1 inside
    # 0x47 n ... 0x07) are included with their set in cat_slot_table().
    table = cat_slot_table(filename)
    if table is None:
        return [{}, {}, {}], False
    decl = [{}, {}, {}]
    for tier, k in ((0, 0), (1, 1), (3, 2)):
        for code, slot, obj, _set in table["tiers"][tier]:
            if obj in decl[k]:
                continue
            if slot in (0x20, 0x21):
                # forearm slots: the forearm body piece (skinned between
                # hand and upper arm, see TWIST_OF)
                slot, code = {0x20: 4, 0x21: 0xA}[slot], 0x90
            decl[k][obj] = (slot, code)
    return decl, True


def cat_slot_table(filename):
    """The .cat slot table as the game reads it (DOA4 Decomp chr_cat.c).

    Header: +4 command list (u32 flags << 24 | id, then flags & 3 words, 0
    ends it); command 0x200 = offset of the slot table. The table is byte
    codes, each followed by code >> 6 bytes: 1-4 start detail tier 1-4 (tier
    1 = the table start without code 1, tier 3 = tier 2 without code 3),
    0x90 / 0x91 {slot, object} body / joint piece, 0x47 {n} opens prop set n,
    0x07 closes the sets, 0xA1 {slot, object} an entry in a set, 0 ends.
    Other two-byte codes (0x92-0xBF, seen 0x93 / 0xA0 / 0xA2) are kept as
    entries too. Returns {"tiers": [[(code, slot, object, set)] x 4],
    "sets": {object: set}} or None."""
    if not filename or not os.path.isfile(filename):
        return None
    with open(filename, "rb") as fc:
        b = fc.read()
    if len(b) < 0x18 or b[:4] != b"CAT\0":
        return None   # also the 16-byte 'w' placeholder files (bra00, ...)
    u32 = lambda o: struct.unpack_from(">L", b, o)[0]
    slots, cmd = None, u32(4)
    while cmd and cmd + 8 <= len(b) and u32(cmd):
        if u32(cmd) & 0xFFFF == 0x200:
            slots = u32(cmd + 4)
        cmd += 4 * ((b[cmd] & 3) + 1)
    if slots is None or slots >= len(b):
        return None
    start = [None] * 4
    p = slots
    while p < len(b) and b[p] != 0:
        nxt = p + (b[p] >> 6) + 1
        if 1 <= b[p] <= 4:
            start[b[p] - 1] = nxt
        p = nxt
    if start[0] is None:
        start[0] = slots
    if start[2] is None:
        start[2] = start[1]
    tiers, sets = [], {}
    for t in range(4):
        ents, cur, p = [], -1, start[t]
        while p is not None and p + 2 < len(b) and b[p] != 0:
            c = b[p]
            if 1 <= c <= 4:
                break
            if c == 0x47:
                cur = b[p + 1]
            elif c == 0x07:
                cur = -1
            elif c >> 6 == 2:
                ents.append((c, b[p + 1], b[p + 2], cur))
                if cur >= 0:
                    sets.setdefault(b[p + 2], cur)
            p += (c >> 6) + 1
        tiers.append(ents)
    return {"tiers": tiers, "sets": sets}


def parse_cat_transform_channels(filename):
    """Best-effort extraction of the large (position/scale, unit-quaternion)
    transform-pair table found in "main body" CAT files (e.g. aya02.cat,
    hel00.cat) - distinct from the MULTI_CLOTH/GRID_DATA format some
    accessory CAT files use (e.g. ayaAA.cat's hair; see
    parse_cat_physics_grids()).

    Structurally confirmed (verified against aya02.cat):
      - A 52-entry index table immediately follows the small bone-
        classification section, each entry a big-endian uint32 whose low
        16 bits are a byte offset (all confirmed divisible by 32) into a
        following float blob, terminated by 0xFFFFFFFF + 12 bytes padding.
      - The float blob is a sequence of 16-byte (4x float) records. Sorting
        the 52 offsets and taking the gap to the next one gives each
        channel's byte length, and EVERY channel's length divides evenly
        by 16 - i.e. every channel is a whole number of 4-float records,
        not a coincidence of where the index table happens to point.
      - Within a channel, every 2nd record's norm is 1.0 to within float
        precision - a real, unmistakable unit quaternion - averaged across
        all 52 channels the "is this a unit vector" fraction lands close
        to 0.5, confirming (non-unit vec4, unit quaternion) PAIRS repeated
        a variable number of times per channel, not random data.

    What is NOT confirmed: which of these 52 channels corresponds to which
    bone, or what the non-quaternion vec4 in each pair represents (position?
    position+scale? a second bone's offset?). Returned as raw pairs rather
    than wired into bones/shape keys, since guessing that mapping wrong
    would silently produce plausible-looking but incorrect results.
    """
    channels = []
    if not os.path.isfile(filename):
        return channels

    with open(filename, "rb") as f:
        raw = f.read()

    # Locate the header: right after the small bone-classification loop
    # (same one parse_cat() reads), scan for a run of >=8 consecutive
    # 4-byte words whose top byte is 0x00 or 0x80, terminated by
    # 0xFFFFFFFF - this is the 52-entry offset table's actual signature,
    # found empirically rather than assumed at a fixed file offset (CAT
    # files vary in size/bone count so the header doesn't start at a
    # fixed address).
    pos = 0x18
    while pos + 3 <= len(raw) and raw[pos] != 0:
        b0 = raw[pos]
        if b0 == 2:
            pos += 4
        elif b0 == 4:
            pos += 4
        elif b0 in (0x60, 0x47, 7):
            pos += 6 if raw[pos:pos + 3] == b"\x60\x11\xd4" else 5
        else:
            pos += 3
    pos += 1  # past the terminating zero byte the loop above stops on

    def _word_valid(word):
        return (word >> 24) in (0x00, 0x80) and word != 0

    def _run_length(p, cap=200):
        """How many consecutive valid (top byte 0x00/0x80, value != 0)
        words start at p, whether that run ends in a real 0xFFFFFFFF
        terminator followed by at least 8 zero bytes (as opposed to just
        petering out into unrelated data), and whether every low-16-bit
        offset in the run is 16-byte aligned (records are confirmed 16
        bytes each)."""
        n = 0
        q = p
        aligned = True
        while q + 4 <= len(raw):
            word = struct.unpack_from(">L", raw, q)[0]
            if word == 0xFFFFFFFF:
                padded = raw[q + 4:q + 12] == b"\x00" * 8
                return n, padded, aligned
            if not _word_valid(word):
                return n, False, aligned
            if (word & 0xFFFF) % 16 != 0:
                aligned = False
            n += 1
            q += 4
            if n > cap:
                return n, False, aligned
        return n, False, aligned

    def _decode_candidate(header_start):
        """Walk the offset table at header_start and decode the (vec,
        quat) pairs it points at, returning (channels, quat_frac,
        vec_frac), or None if it doesn't parse into the expected shape.
        quat_frac/vec_frac are the fraction of decoded quat/vec fields
        that are unit-norm. A genuine table shows quat_frac far above
        vec_frac - real unit quaternions vs. arbitrary position/scale
        vectors. A coincidental run of float-bit-pattern noise (see
        below) shows the two fractions close together, since neither
        field means anything in that case."""
        offs = []
        p = header_start
        while p + 4 <= len(raw):
            word = struct.unpack_from(">L", raw, p)[0]
            if word == 0xFFFFFFFF:
                break
            if not _word_valid(word):
                break
            offs.append(word & 0xFFFF)
            p += 4
            if len(offs) > 256:
                return None  # not the pattern we expect

        if len(offs) < 4:
            return None

        sorted_offsets = sorted(set(offs))
        region_end = len(raw) - header_start
        boundaries = sorted_offsets + [region_end]

        cand_channels = []
        total_pairs = 0
        unit_quat = 0
        unit_vec = 0
        try:
            for i, off in enumerate(sorted_offsets):
                length = boundaries[i + 1] - boundaries[i]
                n_records = length // 16
                if n_records < 1 or n_records > 4096:
                    continue
                start = header_start + off
                pairs = []
                j = 0
                while j + 1 < n_records:
                    vec = struct.unpack_from(">4f", raw, start + j * 16)
                    quat = struct.unpack_from(">4f", raw, start + (j + 1) * 16)
                    pairs.append({"vec": vec, "quat": quat})
                    total_pairs += 1
                    if abs(math.sqrt(sum(c * c for c in quat)) - 1.0) < 0.01:
                        unit_quat += 1
                    if abs(math.sqrt(sum(c * c for c in vec)) - 1.0) < 0.01:
                        unit_vec += 1
                    j += 2
                cand_channels.append({"offset": off, "record_count": n_records, "pairs": pairs})
        except struct.error:
            return None

        if total_pairs == 0:
            return None
        return cand_channels, unit_quat / total_pairs, unit_vec / total_pairs

    # Scan the whole file (not just a small window past the bone table -
    # the real table can be tens of KB further in, e.g. 0xb000 for
    # aya02.cat while the bone table itself ends around 0xc3) for runs of
    # >=20 valid, 16-aligned entries that end in a genuine zero-padded
    # terminator.
    #
    # Alignment + termination alone are NOT a strong enough filter. Two
    # things confirmed empirically on aya00.cat (a file the original
    # single-signal + first-match version of this scan had not been
    # tested against):
    #   1. The bulk float payload produces MULTIPLE separate ~900-1000
    #      word "aligned" runs purely from float bit-pattern statistics
    #      (not one, as previously assumed from aya02.cat alone) - and by
    #      coincidence some of these runs terminate correctly too, at a
    #      capped scan length, which is exactly indistinguishable from a
    #      real (but larger) table under the old length-alone filter.
    #   2. Only testing "genuine run starts" (a valid word NOT preceded by
    #      another valid word) and then scoring quat_frac - vec_frac
    #      exposes these: every real candidate in aya00.cat shows
    #      quat_frac and vec_frac within ~2 percentage points of each
    #      other (both ~0.34-0.40) - i.e. neither field is meaningfully
    #      more "quaternion-like" than the other, unlike a genuine
    #      (vector, quaternion) pair table.
    # So every structurally-plausible candidate is now decoded and scored;
    # only the single best-scoring candidate is accepted, and only if it
    # clears both an absolute quat_frac floor and a minimum margin over
    # vec_frac. This intentionally fails CLOSED (returns no channels)
    # rather than accepting a plausible-looking but statistically-flat
    # false positive - silently wiring garbage into bones/shape keys later
    # would be worse than reporting "not found" here.
    QUAT_FRAC_MIN = 0.30
    QUAT_VS_VEC_MARGIN_MIN = 0.15

    best = None  # (score, header_start, cand_channels, quat_frac, vec_frac)
    p = pos - (pos % 4)  # word-align
    while p + 4 <= len(raw) - 4:
        word = struct.unpack_from(">L", raw, p)[0]
        if _word_valid(word):
            prevword = struct.unpack_from(">L", raw, p - 4)[0] if p - 4 >= 0 else 0
            if not _word_valid(prevword):
                # Only test genuine run starts. Testing every position
                # (the old behaviour) re-tests every offset *inside* one
                # long invalid run as its own "candidate" too, which is
                # how a false positive several hundred words into a bulk
                # float region could still slip through a first-match
                # scan: the sub-window starting there can look like a
                # shorter, capped, terminated run even when the true start
                # of that same run does not.
                length, terminated, aligned = _run_length(p, cap=200)
                if 20 <= length <= 200 and terminated and aligned:
                    decoded = _decode_candidate(p)
                    if decoded is not None:
                        cand_channels, quat_frac, vec_frac = decoded
                        margin = quat_frac - vec_frac
                        if quat_frac >= QUAT_FRAC_MIN and margin >= QUAT_VS_VEC_MARGIN_MIN:
                            if best is None or margin > best[0]:
                                best = (margin, p, cand_channels, quat_frac, vec_frac)
        p += 4

    if best is None:
        return channels

    _, header_start, channels, quat_frac, vec_frac = best
    return channels
