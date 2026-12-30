"""Check source staging without research tools, models or a network connection."""

from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from native import backend, wheel


class Distribution(unittest.TestCase):
    def test_targets(self):
        for tag, name, dual in (
            ("win_amd64", "muinfer.dll", True),
            ("win_arm64", "muinfer.dll", False),
            ("manylinux_2_28_x86_64", "libmuinfer.so", True),
            ("linux_aarch64", "libmuinfer.so", False),
            ("macosx_11_0_arm64", "libmuinfer.dylib", False),
        ):
            with self.subTest(tag=tag):
                self.assertEqual(wheel.rust_target(tag), (name, dual))
        with self.assertRaises(ValueError):
            wheel.rust_target("win32")

    @patch("sys.platform", "darwin")
    def test_universal_python_native_wheel(self):
        for arch, minimum, expected in (
            ("x86_64", "10.15", "macosx_10_15_x86_64"),
            ("arm64", "10.15", "macosx_11_0_arm64"),
            ("arm64", "13.0", "macosx_13_0_arm64"),
        ):
            tag = f"macosx-{minimum}-universal2"
            with patch("platform.machine", return_value=arch), patch("sysconfig.get_platform", return_value=tag):
                self.assertEqual(wheel.platform_tag(), expected)

    @patch("shutil.which", return_value=None)
    def test_missing_rust(self, which):
        with self.assertRaisesRegex(RuntimeError, "cargo --version"):
            wheel.prepare_runtime(Path("."))

    def test_library_only(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            lib = root / "example.dll"
            lib.write_bytes(b"fixture")
            with patch("sysconfig.get_platform", return_value="win-amd64"):
                path = wheel.runtime_wheel({"default": lib, "portable": lib}, root)
            with ZipFile(path) as z:
                payload = {n for n in z.namelist() if ".dist-info/" not in n}
                self.assertEqual(payload, {
                    "muinfer/__init__.py", "muinfer/muinfer.dll",
                    "muinfer/muinfer_portable.dll",
                })

    def test_pep517(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            lib = root / "example.so"
            lib.write_bytes(b"fixture")
            with patch.object(wheel, "prepare_runtime", return_value={"default": lib}) as build:
                info = backend.prepare_metadata_for_build_wheel(folder)
                build.assert_not_called()
                with patch.object(wheel, "platform_tag", return_value="linux_aarch64"):
                    name = backend.build_wheel(folder, metadata_directory=str(root / info))
                build.assert_called_once()
            self.assertEqual(name, f"{backend.DIST}-py3-none-linux_aarch64.whl")
            with ZipFile(root / name) as z:
                self.assertEqual(z.read(f"{info}/METADATA"), (root / info / "METADATA").read_bytes())
                self.assertEqual(z.read("muinfer/libmuinfer.so"), b"fixture")
                self.assertFalse(any("portable" in n for n in z.namelist()))

    def test_source_distribution(self):
        with TemporaryDirectory() as folder:
            with tarfile.open(Path(folder) / backend.build_sdist(folder)) as archive:
                names = {n.removeprefix(f"{backend.DIST}/") for n in archive.getnames()}
                for name in (
                    "PKG-INFO", "pyproject.toml", "Cargo.lock", "native/backend.py",
                    "crates/muinfer-ffi/build.rs", "python/muinfer/__init__.py",
                ):
                    self.assertIn(name, names)
                for path in (wheel.ROOT / "crates").glob("*/src/**/*.rs"):
                    self.assertIn(path.relative_to(wheel.ROOT).as_posix(), names)
                excluded = (".mupack", ".onnx", ".dll", ".so", ".dylib")
                self.assertFalse(any(n.endswith(excluded) for n in names))


if __name__ == "__main__":
    unittest.main()
