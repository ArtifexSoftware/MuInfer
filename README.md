# MuInfer

MuInfer runs ViGraph and [MuOCR](https://github.com/ArtifexSoftware/MuOCR)
on the CPU. The `muinfer` wheel contains the Rust shared library, its
versioned C ABI and a Python loader. Applications supply the model weights.

For PyMuPDF 2.4, the full wheel includes the Layout adapter and three
ViGraph model packs. It depends on `muinfer` and `muocr`. MuOCR supplies
the text detector and recognizer and also works independently of PyMuPDF.
PyMuPDF Lite has neither dependency.

## Build and test

Use Python 3.11 or newer, a stable Rust toolchain and the native linker.
No model input or Python extension compiler is required. The Cargo
workspace has no external crate dependencies.

```sh
python verify.py
```

This runs the packaging tests, builds and tests each native profile, then
installs the wheel into a temporary virtual environment using bundled pip
and no package index. It checks CPU selection, ABI 1, the seven model
contracts and a grayscale conversion in automatic and portable modes.
With Python's `venv` and `ensurepip` installed, the entire check can run
offline. The verified wheel and its SHA-256 file go to `dist/` or `--out DIR`.

In GitHub Actions, choose **Verify MuInfer** and **Run workflow** to run
the same command on one Linux or Windows x64/ARM64 runner or macOS ARM64.
The workflow runs only on request. Saving the wheel and checksum as a
one-day artifact is optional. The workflow does not publish packages.

To run individual steps locally, use the following commands.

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
forces portable kernels. See the [session ABI](include/muinfer.h),
[page API](include/muinfer_page.h) and [image OCR API](include/muocr.h).

Use `import muinfer` in Python. Native callers link against `muinfer` and
include `muinfer.h`. The library keeps the ABI 1 `mr_*` and `muocr_v1_*`
exports and the same model contracts. To test a local library, set
`MUINFER_LIBRARY` to its absolute path for the selected CPU profile.

## License

See the [GNU Affero General Public License v3](LICENSE) and the
[third-party notices](native/NOTICE) included in the wheel.
