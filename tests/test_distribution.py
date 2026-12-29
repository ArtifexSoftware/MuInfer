"""Check source staging without research tools, models or a network connection."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from native import wheel


class Distribution(unittest.TestCase):
    def test_targets(self):
        for tag, name, dual in (
            ("win_amd64", "muruntime.dll", True),
            ("win_arm64", "muruntime.dll", False),
            ("manylinux_2_28_x86_64", "libmuruntime.so", True),
            ("linux_aarch64", "libmuruntime.so", False),
            ("macosx_11_0_arm64", "libmuruntime.dylib", False),
        ):
            with self.subTest(tag=tag):
                self.assertEqual(wheel.rust_target(tag), (name, dual))
        with self.assertRaises(ValueError):
            wheel.rust_target("win32")

    def test_library_only(self):
        from unittest.mock import patch
        from zipfile import ZipFile

        with TemporaryDirectory() as folder:
            root = Path(folder)
            lib = root / "example.dll"
            lib.write_bytes(b"fixture")
            with patch("sysconfig.get_platform", return_value="win-amd64"):
                path = wheel.runtime_wheel({"default": lib, "portable": lib}, root)
            with ZipFile(path) as z:
                payload = {n for n in z.namelist() if ".dist-info/" not in n}
                self.assertEqual(payload, {
                    "muruntime/__init__.py", "muruntime/muruntime.dll",
                    "muruntime/muruntime_portable.dll",
                })


if __name__ == "__main__":
    unittest.main()
