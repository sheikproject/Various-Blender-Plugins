"""Untouched copies (.orig) of the source files, and reading the model from them."""

from pathlib import Path
import os


_CRC_CACHE = {}


def _file_crc(path):
    """Crc32 of a file as text (an ID property holds no u32), '' when there is none."""
    try:
        st = os.stat(path)
    except OSError:
        return ""
    k = (os.path.abspath(path), st.st_mtime_ns, st.st_size)
    if k not in _CRC_CACHE:
        import zlib
        _CRC_CACHE[k] = "%08X" % (zlib.crc32(Path(path).read_bytes()) & 0xFFFFFFFF)
    return _CRC_CACHE[k]


def _kept_originals(path):
    """The copies exports kept of a file: .orig, .orig2, ... that exist."""
    out, n = [], 1
    while os.path.isfile(path + ".orig" + (str(n) if n > 1 else "")):
        out.append(path + ".orig" + (str(n) if n > 1 else ""))
        n += 1
    return out


def _keep_original(path, data):
    """Keeps `data` beside the file about to be written over: in .orig, or
    when that is another model's in .orig2, ... Never writes over a copy."""
    for k in _kept_originals(path):
        if Path(k).read_bytes() == data:
            return k
    n = len(_kept_originals(path)) + 1
    keep = path + ".orig" + (str(n) if n > 1 else "")
    Path(keep).write_bytes(data)
    return keep


def _source_tpr_bytes(model_col, src):
    """Bytes of the TPR as it was imported. Exporting over the source keeps
    the original as <name>.tpr.orig and later exports read that, so
    exporting twice never stacks additions."""
    base = str(model_col.get("DOA_TPR_BASE", ""))
    want = model_col.get("DOA_TPR_SIZE")
    crc = str(model_col.get("DOA_TPR_CRC", "") or "")
    if crc:
        for c in [base, src] + _kept_originals(src):
            if c and _file_crc(c) == crc:
                return bytearray(Path(c).read_bytes()), c
    if base and os.path.isfile(base) and (want is None or os.path.getsize(base) == int(want)):
        return bytearray(Path(base).read_bytes()), base
    data = bytearray(Path(src).read_bytes())
    keep = src + ".orig"
    if (want is not None and int(want) != len(data) and os.path.isfile(keep)
            and os.path.getsize(keep) == int(want)):
        # Exported over before and the .blend saved without the
        # DOA_TPR_BASE it was given then
        model_col["DOA_TPR_BASE"] = keep
        return bytearray(Path(keep).read_bytes()), keep
    if want is not None and int(want) != len(data):
        raise ValueError("%s changed since it was imported (%d bytes, imported %d). Re-import it, "
                         "or put the original back." % (src, len(data), int(want)))
    return data, src
