"""Reading numbers and strings from the open model file."""

import struct


# ---------------------------------------------------------------------------
# Binary helpers
# ---------------------------------------------------------------------------

fglb = {"endian": ">"}


def _ensure_tpr_reader():
    """Return an open reader; transparently reopen the TPR if a CAT helper
    or an older addon edit accidentally left fglb[\"file\"] closed."""
    fp = fglb.get("file")
    if fp is None or getattr(fp, "closed", False):
        path = fglb.get("path")
        if not path:
            raise RuntimeError("TPR reader is closed and no source path is known")
        fp = open(path, "rb")
        fglb["file"] = fp
    return fp


def fread(offset=-1, fmt="L", extractifsingle=True):
    global fglb
    fp = _ensure_tpr_reader()
    if isinstance(offset, str):
        if isinstance(fmt, bool):
            extractifsingle = fmt
        fmt = offset
    elif offset != -1:
        fp.seek(offset)
    size = struct.calcsize("!" + fmt)
    raw = fp.read(size)
    if len(raw) != size:
        raise EOFError("Unexpected end of file at 0x%X" % fp.tell())
    result = struct.unpack(fglb["endian"] + fmt, raw)
    return result[0] if extractifsingle and len(result) == 1 else result


def freadstring(offset=-1):
    fp = _ensure_tpr_reader()
    if offset != -1:
        fp.seek(offset)
    buf = bytearray()
    while True:
        c = fp.read(1)
        if not c:
            raise EOFError("Unterminated string")
        if c == b"\0":
            return buf.decode("ascii", "replace")
        buf.extend(c)
