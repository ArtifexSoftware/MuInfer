"""Shared session ABI for the PyMuPDF and standalone MuOCR wheels."""

import ctypes as ct
from functools import cache
import os
from pathlib import Path
import platform
import sys

LIBRARY = {"win32": "muinfer.dll", "darwin": "libmuinfer.dylib"}.get(
    sys.platform, "libmuinfer.so"
)


def bind_sessions(lib):
    p, u, s = ct.c_void_p, ct.c_uint32, ct.c_size_t
    lib.mr_abi_version.argtypes = []
    lib.mr_abi_version.restype = u
    if lib.mr_abi_version() != 1:
        raise RuntimeError("Unsupported MuInfer ABI")
    lib.mr_v1_session_create.argtypes = [
        ct.c_char_p,
        u,
        ct.c_char_p,
        p,
        s,
        u,
        u,
        ct.POINTER(p),
    ]
    lib.mr_v1_session_destroy.argtypes = [p]


class Tensor(ct.Structure):
    # Reserved in ABI 1. Always initialize to NULL.
    _fields_ = [
        ("ptr", ct.POINTER(ct.c_float)),
        ("rank", ct.c_int),
        ("dims", ct.c_int * 6),
        ("n", ct.c_int),
        ("owner", ct.c_void_p),
    ]


@cache
def _load(path):
    if not path.is_absolute():
        raise ValueError("MUINFER_LIBRARY must be an absolute path")
    if not path.is_file():
        raise RuntimeError(f"Missing MuInfer library {path}")
    dll = ct.CDLL(str(path))
    bind_sessions(dll)
    p, s = ct.c_void_p, ct.c_size_t
    dll.mr_v1_run.argtypes = [p, ct.POINTER(Tensor), s, ct.POINTER(Tensor), s]
    dll.mr_v1_result_release.argtypes = [p]
    return dll


def _profile(lib):
    # ABI 1 libraries predating the profile query require AVX2/FMA.
    query = getattr(lib, "mr_v1_cpu_profile", None)
    return query() if query else 1


def has_avx2_fma(probe=None):
    # Respect feature masking in hosts using NumPy. Standalone MuOCR
    # can query the Rust CPU check without installing NumPy.
    if "numpy" not in sys.modules:
        lib = probe if probe is not None else _load(packaged())
        return _profile(lib) == 1 and bool(lib.mr_v1_cpu_supported())
    import numpy as np
    from numpy.lib import NumpyVersion

    if NumpyVersion(np.__version__) >= "2.0.0":
        from numpy._core._multiarray_umath import __cpu_features__ as features
    else:
        from numpy.core._multiarray_umath import __cpu_features__ as features
    return bool(features.get("AVX2") and features.get("FMA3"))


def packaged(portable=False):
    filename = LIBRARY
    if portable:
        filename = filename.replace("muinfer.", "muinfer_portable.")
    return Path(__file__).resolve().parent / filename


def library():
    arch = platform.machine().lower()
    x64 = arch in ("amd64", "x86_64")
    if (
        sys.platform not in ("win32", "linux", "darwin")
        or ct.sizeof(ct.c_void_p) != 8
        or not (x64 or arch in ("arm64", "aarch64"))
    ):
        raise RuntimeError(
            "MuInfer requires x86-64 or ARM64 on Windows, Linux or macOS"
        )
    mode = os.environ.get("PYMUPDF_LAYOUT_CPU", "auto").strip().lower()
    if mode not in ("auto", "portable", "avx2"):
        raise ValueError("PYMUPDF_LAYOUT_CPU must be auto, portable or avx2")
    override = os.environ.get("MUINFER_LIBRARY")
    lib = _load(Path(override)) if override else None
    # An explicit portable build also works on AVX2 hosts in automatic mode.
    if lib is not None and mode == "auto" and _profile(lib) == 0:
        return lib
    fast = x64 and mode != "portable" and has_avx2_fma(lib)
    if mode == "avx2" and not fast:
        raise RuntimeError("The optimized profile requires AVX2 and FMA3")
    if lib is None:
        lib = _load(packaged(x64 and not fast))
    if _profile(lib) != int(fast):
        raise RuntimeError(f"MuInfer CPU profile mismatch for {lib._name}")
    return lib
