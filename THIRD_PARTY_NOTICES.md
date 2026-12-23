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

These runtime libraries are © Modular Inc. and are governed by the **Modular MAX License**
(<https://www.modular.com/legal/max-license>).

> **PyPI Distribution Gate:** Public distribution of binary wheels bundling Modular runtime
> libraries requires building with a Modular release licensed under the Modular MAX License
> permitting object-code redistribution (Modular MAX 26.7+ / Mojo 1.2+ stable, or written
> authorization from Modular Inc.). Wheels built with earlier `LicenseRef-Modular-Proprietary`
> toolchains (e.g., `modular 26.6.0` / `mojo 1.1.0`) are for local verification only and must
> not be uploaded to public PyPI.

## Build Provenance Note

All bundled shared libraries use relative loader paths (`$ORIGIN` on Linux, `@loader_path` /
`@rpath` on macOS) and contain zero `.pixi`, `conda-bld`, or `libpython` references. Current Mojo releases do not expose a `-ffile-prefix-map` option, so `libomxcore.{so,dylib}`
`.rodata` may retain compile-time `*.mojo` assertion source-location strings; these are
diagnostic text only and are never opened at runtime. Release wheels are built exclusively on
CI runners (`.github/workflows/publish.yml`).
