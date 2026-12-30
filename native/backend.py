"""PEP 517 hooks for the model-free MuInfer runtime."""

from io import BytesIO
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory

from . import wheel


DIST = f"muinfer-{wheel.VERSION}"


def prepare_metadata_for_build_wheel(metadata_directory, config_settings=None):
    """Let pip resolve dependencies without invoking Cargo."""
    info = Path(metadata_directory) / f"{DIST}.dist-info"
    info.mkdir(exist_ok=True)
    (info / "METADATA").write_bytes(wheel.package_metadata())
    return info.name


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    """Build one native wheel. Metadata is static across all CPU profiles."""
    with TemporaryDirectory() as folder:
        work = Path(folder)
        package = wheel.runtime_wheel(wheel.prepare_runtime(work), work)
        shutil.copyfile(package, Path(wheel_directory) / package.name)
        return package.name


def build_sdist(sdist_directory, config_settings=None):
    """Stage the sources needed to rebuild and verify, excluding build outputs."""
    target = Path(sdist_directory) / f"{DIST}.tar.gz"
    patterns = (
        "pyproject.toml", "Cargo.toml", "Cargo.lock", "LICENSE", "README.md",
        "crates/*/Cargo.toml", "crates/*/build.rs", "crates/*/src/**/*.rs",
        "include/*.h", "native/*.py", "native/NOTICE", "python/muinfer/*.py",
        "tests/*.py", "verify.py",
    )
    with tarfile.open(target, "w:gz", format=tarfile.PAX_FORMAT) as archive:
        for pattern in patterns:
            for path in sorted(wheel.ROOT.glob(pattern)):
                name = path.relative_to(wheel.ROOT).as_posix()
                archive.add(path, f"{DIST}/{name}", recursive=False)
        data = wheel.package_metadata("2.2")
        entry = tarfile.TarInfo(f"{DIST}/PKG-INFO")
        entry.size = len(data)
        archive.addfile(entry, BytesIO(data))
    return target.name
