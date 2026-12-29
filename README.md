# MuRuntime

MuRuntime runs ViGraph and [MuOCR](https://github.com/ArtifexSoftware/MuOCR)
on the CPU. The `muruntime` wheel contains the Rust shared library, its
versioned C ABI and a Python loader. Applications supply the model weights.

For PyMuPDF 2.4, the full wheel includes the Layout adapter and three
ViGraph model packs. It depends on `muruntime` and `muocr`. MuOCR supplies
the text detector and recognizer and also works independently of PyMuPDF.
PyMuPDF Lite has neither dependency.

## Build and test

Use Python 3.11 or newer, a stable Rust toolchain and the native linker.
No model input or Python extension compiler is required. The Cargo
workspace has no external crate dependencies.

```sh
cargo test --workspace --locked
python -m native.wheel dist
python -m unittest discover -s tests -p 'test_distribution.py'
```

Four optional Rust tests compare results with external C reference traces
and model packs. The test descriptions list their environment variables.

For Linux release builds run inside the target manylinux 2.28 environment
with auditwheel installed and add `--manylinux`. The default Linux wheel
is tagged for the local platform. On x86-64 the wheel contains both
AVX2/FMA and portable libraries. ARM64 uses a portable library. The
loader selects the CPU profile at runtime. `PYMUPDF_LAYOUT_CPU=portable`
forces portable kernels. See the [session ABI](include/muruntime.h),
[page API](include/muruntime_page.h) and [image OCR API](include/muocr.h).

## License

See the [GNU Affero General Public License v3](LICENSE) and the
[third-party notices](native/NOTICE) included in the wheel.
