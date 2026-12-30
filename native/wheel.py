"""Build a shared MuInfer wheel for the current platform with no model files."""

import argparse
from base64 import urlsafe_b64encode
import csv
from hashlib import sha256
from io import StringIO
import os
from pathlib import Path
import platform
import re
import shutil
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
    tag = sysconfig.get_platform().replace("-", "_").replace(".", "_")
    if sys.platform == "darwin" and tag.endswith("_universal2"):
        # Even with a universal2 Python, Cargo only produces one native slice.
        arch = platform.machine()
        tag = tag.removesuffix("_universal2")
        if arch == "arm64" and int(tag.split("_")[1]) < 11:
            tag = "macosx_11_0"
        return f"{tag}_{arch}"
    return tag


def rust_target(platform_tag):
    """Return the platform library name and whether x64 dispatch is needed."""
    if platform_tag in ("win_amd64", "win_arm64"):
        return "muinfer.dll", platform_tag == "win_amd64"
    if re.fullmatch(r"(linux|manylinux_2_\d+)_(x86_64|aarch64)", platform_tag):
        return "libmuinfer.so", platform_tag.endswith("_x86_64")
    if re.fullmatch(r"macosx_\d+_\d+_(arm64|x86_64)", platform_tag):
        return "libmuinfer.dylib", platform_tag.endswith("_x86_64")
    raise ValueError(f"Unsupported MuInfer platform {platform_tag}")


def prepare_runtime(work, *, run_tests=False):
    """Build the CPU profiles for this platform."""
    if not shutil.which("cargo"):
        raise RuntimeError(
            "Building MuInfer from source requires Rust. Install Rust and check "
            "that cargo --version works in this terminal."
        )
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(("PYMUPDF_SETUP_", "CARGO_TARGET_")) or key in (
            "AUDITWHEEL_PLAT",
            "RUSTFLAGS",
            "CARGO_ENCODED_RUSTFLAGS",
            "PYTHONPATH",
            "MUINFER_LIBRARY",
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
        run("cargo", "build", "-p", "muinfer-ffi", *common)
        key = "portable" if x64 and mode == "portable" else "default"
        outputs[key] = str(target / "release" / lib)
        if not run_tests:
            continue
        run("cargo", "test", "--workspace", *common)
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


def package_metadata(metadata_version="2.1"):
    return (
        f"Metadata-Version: {metadata_version}\nName: muinfer\nVersion: {VERSION}\n"
        "Requires-Python: >=3.10\nSummary: Shared ViGraph and OCR CPU runtime\n\n"
    ).encode()


def runtime_wheel(libraries, out, *, manylinux=False):
    target_tag = platform_tag()
    library, dual = rust_target(target_tag)
    tag = f"py3-none-{target_tag}"
    info = f"muinfer-{VERSION}.dist-info/"
    files = {
        "muinfer/__init__.py": ROOT / "python/muinfer/__init__.py",
        "muinfer/" + library: Path(libraries["default"]),
        info + "LICENSE": ROOT / "LICENSE",
        info + "NOTICE": ROOT / "native/NOTICE",
    }
    if dual:
        alt = library.replace("muinfer.", "muinfer_portable.")
        files["muinfer/" + alt] = Path(libraries["portable"])
    items = {name: path.read_bytes() for name, path in files.items()}
    items[info + "METADATA"] = package_metadata()
    items[info + "WHEEL"] = (
        f"Wheel-Version: 1.0\nGenerator: MuInfer\nRoot-Is-Purelib: false\nTag: {tag}\n"
    ).encode()
    out.mkdir(parents=True, exist_ok=True)
    filename = f"muinfer-{VERSION}-{tag}.whl"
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
    result, = out.glob(f"muinfer-{VERSION}-py3-none-*{target}*.whl")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--manylinux", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory() as work:
        libraries = prepare_runtime(Path(work))
        print(runtime_wheel(libraries, args.out, manylinux=args.manylinux))
