# MuInfer

MuInfer runs ViGraph and [MuOCR](https://github.com/ArtifexSoftware/MuOCR)
on the CPU. The `muinfer` wheel contains the Rust shared library, its
versioned C ABI and a Python loader. Applications supply the model weights.

For PyMuPDF 2.4, the full wheel includes the Layout adapter and three
ViGraph model packs. It depends on `muinfer` and `muocr`. MuOCR supplies
the text detector and recognizer and also works independently of PyMuPDF.
PyMuPDF Lite has neither dependency.

## Build from source

Use Python 3.11 or newer, stable Rust with Cargo and the native linker.
On Windows, check that `cargo --version` works in the terminal you use
for the build. Building MuInfer needs no model files. Installing a
prebuilt wheel requires no Rust toolchain.

From the repository root, build a local wheel or install directly.

```sh
python -m pip wheel --no-deps . -w dist
python -m pip install .
```

The in-tree PEP 517 backend has no Python build dependencies. Cargo runs
offline with the checked-in lockfile. Building a wheel does not run tests.
With the `build` frontend installed, `python -m build` creates a source
archive and builds the wheel from it.

## Build platform wheels

With `cibuildwheel` installed, run the following command on a native
Windows, Linux or macOS host (x86-64 or ARM64).

```sh
python -m cibuildwheel --output-dir wheelhouse
```

The loader uses ctypes, so one CPython 3.11 build per platform produces a
`py3-none` wheel for Python 3.10 and later. cibuildwheel installs the
finished wheel and checks both automatic and portable CPU selection.
On Linux, Docker runs the build inside manylinux 2.28 and installs Cargo
there if needed. The first run needs network access for build tools.
On Windows and macOS, install Rust on the host.

In GitHub Actions, run **Build and test MuInfer wheels** to check all five
native targets (Linux and Windows x64/ARM64, macOS ARM64). Each job uses
cibuildwheel to build and test on Python 3.11, then installs the same
wheel offline on Python 3.12 and repeats the checks. This manual workflow
does not publish or upload wheels.

## Verify locally

```sh
python verify.py
```

This optional command runs packaging tests, builds and tests each native
profile, then installs the wheel into a fresh environment using bundled pip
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

For a manual manylinux build, run `python -m native.wheel dist --manylinux`
inside the target manylinux 2.28 environment with auditwheel installed.
The default local Linux wheel is tagged for the local platform.
On x86-64 the wheel contains both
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
