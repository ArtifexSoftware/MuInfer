"""Check ABI 1 from inside a fresh environment, outside the source tree."""

import ctypes as ct
from importlib.metadata import distribution
import os
from pathlib import Path
import re
import sys
from unittest.mock import patch

import muinfer


def check(version):
    dist = distribution("muinfer")
    assert not dist.requires
    if version is not None:
        assert dist.version == version
    root = Path(muinfer.__file__).resolve().parent
    assert root.is_relative_to(Path(sys.prefix).resolve())
    lib = muinfer.library()
    assert Path(lib._name).resolve().parent == root
    assert lib.mr_abi_version() == lib.mr_v1_doc_abi() == 1
    assert lib.mr_v1_cpu_supported() == 1
    mode = os.environ["PYMUPDF_LAYOUT_CPU"]
    dual = muinfer.packaged(portable=True).is_file()
    fast = mode == "auto" and dual and muinfer.has_avx2_fma()
    assert lib.mr_v1_cpu_profile() == int(fast)
    assert Path(lib._name) == muinfer.packaged(portable=dual and not fast)

    # Standalone MuOCR has no NumPy. Even the CPU probe must respect an
    # explicit library when the bundled libraries are unavailable.
    with patch.dict(os.environ, MUINFER_LIBRARY=lib._name):
        with patch.object(muinfer, "packaged", side_effect=AssertionError):
            assert muinfer.library() is lib
            os.environ["PYMUPDF_LAYOUT_CPU"] = "portable" if fast else "avx2"
            try:
                muinfer.library()
            except RuntimeError as exc:
                assert "profile mismatch" in str(exc) or "requires AVX2" in str(exc)
            else:
                raise AssertionError("An incompatible CPU override was accepted")

    # Every supported plan must expose its model contract without loading weights.
    for role, plans in (("stage1", (0, 3)), ("stage2", (1, 4)), ("table", (2,)), ("ocr", (5, 6))):
        query = getattr(lib, f"mr_v1_{role}_abi")
        query.argtypes = [ct.c_uint32]
        query.restype = ct.c_char_p
        for plan in plans:
            assert re.fullmatch(rb"[0-9a-f]{64}", query(plan)), (role, plan)
    for operation in ("create", "run", "lines", "result_destroy", "destroy"):
        getattr(lib, f"muocr_v1_{operation}")

    # Exercise a page kernel with BGR primaries and both luminance policies.
    gray = lib.mr_v1_doc_gray
    pixel = ct.POINTER(ct.c_uint8)
    gray.argtypes = [pixel, ct.c_int32, pixel, ct.c_int32]
    gray.restype = ct.c_int32
    src = (ct.c_uint8 * 9)(255, 0, 0, 0, 255, 0, 0, 0, 255)
    dst = (ct.c_uint8 * 3)()
    for truncate, expected in enumerate(([29, 150, 76], [29, 149, 76])):
        assert gray(src, 3, dst, truncate) == 0 and list(dst) == expected
    print(f"{mode}: {Path(lib._name).name}, ABI 1, seven contracts and grayscale OK")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        check(sys.argv[1])
    else:
        # cibuildwheel runs this against the installed, repaired wheel.
        for profile in ("auto", "portable"):
            os.environ["PYMUPDF_LAYOUT_CPU"] = profile
            check(None)
