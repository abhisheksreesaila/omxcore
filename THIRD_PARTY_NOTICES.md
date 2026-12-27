# Third-Party Notices

`omxcore` source code (Mojo engine, C headers, and Python bindings) is licensed under the
**MIT License** (see `LICENSE`). Versions published before 2026-12-23 were released under the Apache License 2.0 and stay
available under it.

## Modular source in this repository

`llm-ctx/` holds reference copies of Mojo source and examples © Modular Inc., under the **Apache License v2.0 with LLVM
Exceptions** (see `llm-ctx/LICENSE`; the files keep their headers). The MIT License above does not cover them, and they are
not part of the built packages.

## Bundled Runtime Libraries (Binary Wheels Only)

Pre-built platform wheels (`omxcore-*-py3-none-manylinux_2_35_x86_64.whl` and
`omxcore-*-py3-none-macosx_15_0_arm64.whl`) bundle the following compiled Mojo runtime
shared libraries inside `omxcore/_libs/` so `pip install omxcore` works without installing
a separate Mojo or CUDA toolkit:

- `libKGENCompilerRTShared` (`.so` / `.dylib`)
- `libAsyncRTMojoBindings` (`.so` / `.dylib`)
- `libMSupportGlobals` (`.so` / `.dylib`)
- `libAsyncRTRuntimeGlobals` (`.so` / `.dylib`)
- `libLLVMSupport` (`.so` / `.dylib`)
- `libMDriver` (`.so` / `.dylib`)
- `libMDriverCompilation` (`.so` / `.dylib`)

They come unmodified from Mojo 1.3.0 / MAX 26.8.0, apart from their library search path, which is set to the folder they
sit in. They are © Modular Inc. and stay under the **Modular MAX License, last modified October 21, 2026**. The full text is in
`licenses/MODULAR_MAX_LICENSE.txt`, and the notices for the open-source code inside them are in
`licenses/MODULAR_THIRD_PARTY_NOTICES.txt`. Both files are in every wheel (`omxcore-*.dist-info/licenses/`). The MIT License
above does not cover these libraries.

omxcore is an independent project. It is not a product of Modular, and Modular has not endorsed, approved or validated it.

**PyPI Distribution Gate:** section 1.2 of those terms allows redistribution as part of an application. Mojo 1.1 and 1.2 shipped with older terms, so
wheels are published only from Mojo 1.3.0 or later; `scripts/check_runtime_license.py` checks that before every upload.

## Build Provenance Note

All bundled shared libraries use relative loader paths (`$ORIGIN` on Linux, `@loader_path` /
`@rpath` on macOS) and contain zero `.pixi`, `conda-bld`, or `libpython` references. Current Mojo releases do not expose a `-ffile-prefix-map` option, so `libomxcore.{so,dylib}`
`.rodata` may retain compile-time `*.mojo` assertion source-location strings; these are
diagnostic text only and are never opened at runtime. Release wheels are built exclusively on
CI runners (`.github/workflows/publish.yml`).
