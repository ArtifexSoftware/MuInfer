"""Shared session ABI for the PyMuPDF and standalone MuOCR wheels."""

import ctypes as ct
from functools import cache
import os
from pathlib import Path
import platform
import sys

LIBRARY = {"win32": "muruntime.dll", "darwin": "libmuruntime.dylib"}.get(
    sys.platform, "libmuruntime.so"
)


def bind_sessions(lib):
    p, u, s = ct.c_void_p, ct.c_uint32, ct.c_size_t
    lib.mr_abi_version.argtypes = []
    lib.mr_abi_version.restype = u
    if lib.mr_abi_version() != 1:
        raise RuntimeError("Unsupported MuRuntime ABI")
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
    # The native context's private owner field is reserved in the public ABI.
    _fields_ = [
        ("ptr", ct.POINTER(ct.c_float)),
        ("rank", ct.c_int),
        ("dims", ct.c_int * 6),
        ("n", ct.c_int),
        ("owner", ct.c_void_p),
    ]


@cache
def _load(path, portable):
    if not path.is_absolute():
        raise ValueError("MURUNTIME_LIBRARY must be an absolute path")
    dll = ct.CDLL(str(path))
    # Older libraries predate the profile query and require AVX2/FMA.
    profile = getattr(dll, "mr_v1_cpu_profile", None)
    if (profile() if profile else 1) != int(not portable):
        raise RuntimeError(f"MuRuntime CPU profile mismatch for {path.name}")
    bind_sessions(dll)
    p, s = ct.c_void_p, ct.c_size_t
    dll.mr_v1_run.argtypes = [p, ct.POINTER(Tensor), s, ct.POINTER(Tensor), s]
    dll.mr_v1_result_release.argtypes = [p]
    return dll


def has_avx2_fma():
    # Respect feature masking in hosts using NumPy. Standalone MuOCR
    # can query the Rust CPU check without installing NumPy.
    if "numpy" not in sys.modules:
        return bool(_load(packaged(), False).mr_v1_cpu_supported())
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
        filename = filename.replace("muruntime.", "muruntime_portable.")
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
            "MuRuntime requires x86-64 or ARM64 on Windows, Linux or macOS"
        )
    mode = os.environ.get("PYMUPDF_LAYOUT_CPU", "auto").strip().lower()
    if mode not in ("auto", "portable", "avx2"):
        raise ValueError("PYMUPDF_LAYOUT_CPU must be auto, portable or avx2")
    fast = x64 and mode != "portable" and has_avx2_fma()
    if mode == "avx2" and not fast:
        raise RuntimeError("The optimized profile requires AVX2 and FMA3")
    portable = mode == "portable" or not fast
    path = Path(os.environ.get("MURUNTIME_LIBRARY") or packaged(x64 and portable))
    if not path.is_file():
        raise RuntimeError(
            f"Missing MuRuntime library {path} for {arch}, CPU mode {mode}"
        )
    return _load(path, portable)
