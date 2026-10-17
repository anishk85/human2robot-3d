"""Convert the official MANO .pkl files into plain numpy .npz.

The released MANO models are Python 2 pickles containing `chumpy` arrays. Chumpy is long
unmaintained and no longer builds against current numpy, so rather than fight the dependency we
unpickle with a stub that captures the underlying arrays and re-save as .npz. The numbers are
untouched; only the container changes.

    python3 mano_convert.py ../models/mano/MANO_RIGHT.pkl
"""
from __future__ import annotations

import pickle
import sys
import types
from pathlib import Path

import numpy as np


class _Stub:
    """Stands in for a chumpy object during unpickling and remembers its state."""

    def __new__(cls, *args, **kwargs):
        return object.__new__(cls)

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        self.__dict__.update(state if isinstance(state, dict) else {"_state": state})

    def __reduce__(self):
        return (_Stub, ())


def _install_stubs() -> None:
    """Register fake chumpy modules so pickle can resolve the classes it references."""
    for name in ("chumpy", "chumpy.ch", "chumpy.reordering", "chumpy.linalg",
                 "chumpy.optimization", "chumpy.utils", "chumpy.logic"):
        if name in sys.modules:
            continue
        mod = types.ModuleType(name)
        mod.__getattr__ = lambda _attr: _Stub          # any class name resolves to the stub
        sys.modules[name] = mod
    sys.modules["chumpy"].Ch = _Stub
    sys.modules["chumpy.ch"].Ch = _Stub


def _to_array(obj):
    """Recursively turn stubs and scipy sparse matrices into plain numpy arrays."""
    if isinstance(obj, _Stub):
        for key in ("x", "r", "_data", "a"):           # chumpy keeps its values in one of these
            if key in obj.__dict__:
                return _to_array(obj.__dict__[key])
        return None
    if hasattr(obj, "toarray"):                        # scipy sparse, e.g. J_regressor
        return np.asarray(obj.toarray())
    if isinstance(obj, dict):
        return {k: _to_array(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_array(v) for v in obj]
    return obj


def convert(pkl_path: Path, out_path: Path | None = None) -> Path:
    _install_stubs()
    with open(pkl_path, "rb") as f:
        raw = pickle.load(f, encoding="latin1")

    clean = {}
    for k, v in raw.items():
        arr = _to_array(v)
        if arr is None:
            continue
        if isinstance(arr, (dict, list)):
            continue                                   # nested structures are not needed here
        a = np.asarray(arr)
        if a.dtype == object:
            try:
                a = a.astype(np.float64)
            except (TypeError, ValueError):
                continue
        clean[k] = a

    out = out_path or pkl_path.with_suffix(".npz")
    np.savez(out, **clean)
    return out


if __name__ == "__main__":
    for p in sys.argv[1:]:
        src = Path(p)
        dst = convert(src)
        d = np.load(dst)
        print(f"{src.name} -> {dst.name}")
        for k in sorted(d.files):
            print(f"   {k:16s} {str(d[k].shape):18s} {d[k].dtype}")
