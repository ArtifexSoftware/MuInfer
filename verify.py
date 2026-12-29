"""Build MuRuntime and exercise the installed wheel with no model dependencies."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import venv

from native import wheel


ROOT = Path(__file__).resolve().parent


def verify(out):
    if sys.platform == "darwin" and platform.machine() == "arm64":
        # A universal2 Python can build only a single native Rust slice here.
        os.environ["MACOSX_DEPLOYMENT_TARGET"] = "11.0"
        os.environ["_PYTHON_HOST_PLATFORM"] = "macosx-11.0-arm64"
    env = os.environ.copy()
    for key in ("MURUNTIME_LIBRARY", "PYTHONPATH", "PYMUPDF_LAYOUT_CPU"):
        env.pop(key, None)
    subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests"],
        cwd=ROOT, env=env, check=True,
    )
    with TemporaryDirectory() as folder:
        work = Path(folder)
        # The regular builder runs the Rust tests for each packaged profile.
        libraries = wheel.prepare_runtime(work)
        package = wheel.runtime_wheel(libraries, work)
        venv.create(work / "env", with_pip=True)
        python = work / "env" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

        def run(*args):
            subprocess.run([python, "-I", "-B", *args], cwd=work, env=env, check=True)

        run("-m", "pip", "--isolated", "install", "--no-index", "--no-cache-dir", package)
        run("-m", "pip", "--isolated", "check")
        for mode in ("auto", "portable"):
            env["PYMUPDF_LAYOUT_CPU"] = mode
            run(ROOT / "tests/check_installed.py", wheel.VERSION)

        out.mkdir(parents=True, exist_ok=True)
        path = out / package.name
        shutil.copyfile(package, path)
        digest = sha256(path.read_bytes()).hexdigest()
        path.with_suffix(".whl.sha256").write_text(f"{digest}  {path.name}\n", encoding="ascii")
        print(f"Verified {path}\nSHA-256 {digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("dist"))
    verify(parser.parse_args().out)
