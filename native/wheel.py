"""Build a shared MuRuntime wheel for the current platform with no model files."""

import argparse
from base64 import urlsafe_b64encode
import csv
from hashlib import sha256
from io import StringIO
import os
from pathlib import Path
import re
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
VERSION = "0.1.0"


def write_wheel(target, items, record):
    index = StringIO(newline="")
    rows = csv.writer(index, lineterminator="\n")
    with ZipFile(target, "x", compression=ZIP_DEFLATED) as dest:

        def write(name, data):
            item = ZipInfo(name)
            item.create_system = 3
            dest.writestr(item, data, compress_type=ZIP_DEFLATED)

        for name, data in items:
            if name == record:
                continue
            digest = urlsafe_b64encode(sha256(data).digest()).decode().rstrip("=")
            rows.writerow((name, "sha256=" + digest, len(data)))
            write(name, data)
        rows.writerow((record, "", ""))
        write(record, index.getvalue().encode())


def platform_tag():
    return sysconfig.get_platform().replace("-", "_").replace(".", "_")


def rust_target(platform_tag):
    """Return the platform library name and whether x64 dispatch is needed."""
    if platform_tag in ("win_amd64", "win_arm64"):
        return "muruntime.dll", platform_tag == "win_amd64"
    if re.fullmatch(r"(linux|manylinux_2_\d+)_(x86_64|aarch64)", platform_tag):
        return "libmuruntime.so", platform_tag.endswith("_x86_64")
    if re.fullmatch(r"macosx_\d+_\d+_(arm64|x86_64)", platform_tag):
        return "libmuruntime.dylib", platform_tag.endswith("_x86_64")
    raise ValueError(f"Unsupported MuRuntime platform {platform_tag}")


def prepare_runtime(work):
    """Build the CPU profiles for this platform and check their ABI."""
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(("PYMUPDF_SETUP_", "CARGO_TARGET_")) or key in (
            "AUDITWHEEL_PLAT",
            "RUSTFLAGS",
            "CARGO_ENCODED_RUSTFLAGS",
            "PYTHONPATH",
            "MURUNTIME_LIBRARY",
            "PYMUPDF_LAYOUT_NATIVE_DIR",
            "PYMUPDF_SYSINSTALL_ROOT",
        ):
            del env[key]

    def run(*cmd, cwd=ROOT):
        subprocess.run(cmd, cwd=cwd, env=env, check=True)

    lib, x64 = rust_target(platform_tag())
    outputs = {}
    for mode in ("avx2", "portable") if x64 else ("portable",):
        target = work / mode
        flags = ["--features", "portable"] if mode == "portable" else []
        common = [
            "--release",
            "--locked",
            "--offline",
            "--target-dir",
            str(target),
            *flags,
        ]
        run("cargo", "build", "-p", "muruntime-ffi", *common)
        run("cargo", "test", "--workspace", *common)
        key = "portable" if x64 and mode == "portable" else "default"
        outputs[key] = str(target / "release" / lib)
        # A short-lived process releases the DLL before Windows cleanup.
        run(
            sys.executable,
            "-I",
            "-c",
            "import ctypes,sys; lib=ctypes.CDLL(sys.argv[1]); "
            "sys.exit(0 if lib.mr_abi_version()==1 and "
            "lib.mr_v1_cpu_profile()==int(sys.argv[2]) else 1)",
            outputs[key],
            str(int(mode == "avx2")),
        )

    return outputs


def runtime_wheel(libraries, out, *, manylinux=False):
    platform = platform_tag()
    library, dual = rust_target(platform)
    tag = f"py3-none-{platform}"
    info = f"muruntime-{VERSION}.dist-info/"
    files = {
        "muruntime/__init__.py": ROOT / "python/muruntime/__init__.py",
        "muruntime/" + library: Path(libraries["default"]),
        info + "LICENSE": ROOT / "LICENSE",
        info + "NOTICE": ROOT / "native/NOTICE",
    }
    if dual:
        alt = library.replace("muruntime.", "muruntime_portable.")
        files["muruntime/" + alt] = Path(libraries["portable"])
    items = {name: path.read_bytes() for name, path in files.items()}
    items[info + "METADATA"] = (
        f"Metadata-Version: 2.1\nName: muruntime\nVersion: {VERSION}\n"
        "Requires-Python: >=3.10\nSummary: Shared ViGraph and OCR CPU runtime\n\n"
    ).encode()
    items[info + "WHEEL"] = (
        f"Wheel-Version: 1.0\nGenerator: MuRuntime\nRoot-Is-Purelib: false\nTag: {tag}\n"
    ).encode()
    out.mkdir(parents=True, exist_ok=True)
    filename = f"muruntime-{VERSION}-{tag}.whl"
    if not manylinux:
        write_wheel(out / filename, items.items(), info + "RECORD")
        return out / filename
    if sys.platform != "linux":
        raise ValueError("Build manylinux wheels inside the target Linux image")
    target = "manylinux_2_28_" + ("x86_64" if dual else "aarch64")
    with TemporaryDirectory() as folder:
        raw = Path(folder) / filename
        write_wheel(raw, items.items(), info + "RECORD")
        subprocess.run(["auditwheel", "repair", "--plat", target, "-w", str(out), str(raw)], check=True)
    result, = out.glob(f"muruntime-{VERSION}-py3-none-*{target}*.whl")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--manylinux", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory() as work:
        libraries = prepare_runtime(Path(work))
        print(runtime_wheel(libraries, args.out, manylinux=args.manylinux))
