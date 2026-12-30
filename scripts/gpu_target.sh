# F-257: the GPU target every `mojo build` of GPU code passes. Sourced by the build scripts; sets the array OMX_GPU_FLAG.
# Mojo's default target is the build machine's own GPU: a 3090 build carried sm_86 cubins only (no PTX) and failed on an A100
# (7,205 tests). On Linux the default is sm_75 (the T4, Colab's free GPU, and the RTX 20 series) as PTX, which the NVIDIA driver compiles
# for every newer GPU (A100, 3090, L4, H100, Blackwell); it was sm_80 until F-292. mojo/omxcore/gpu_age.mojo turns an older card away by name. On macOS it is metal:1 (every Apple Silicon Mac): left to detect the GPU
# itself, Mojo 1.1 writes an EMPTY Metal library, without a word, when MACOSX_DEPLOYMENT_TARGET is 15.0, as our Mac builds set it
# (F-253: vector search and video failed with "Failed to create Metal function"). check_capi_symbols.py refuses such a library.
# OMX_GPU_TARGET=<accelerator> overrides it on any platform (e.g. sm_90 for an H100-only build).
if [ -n "${OMX_GPU_TARGET:-}" ]; then
  OMX_GPU_FLAG=(--target-accelerator "$OMX_GPU_TARGET")
elif [ "$(uname)" != "Darwin" ]; then
  OMX_GPU_FLAG=(--target-accelerator sm_75)
else
  OMX_GPU_FLAG=(--target-accelerator metal:1)
fi
# On a Mac the CPU is named as well. Without it Mojo asks the build machine, a virtual Mac (GitHub's) is not one it knows, and
# `CompilationTarget.is_apple_silicon()` is false: the whole run-time GPU compiler was left out of the wheel, without a word
# (2026-12-27; metal_jit.mojo asks for an Apple GPU target instead since). apple-m1 runs on every M-series chip. check_capi_symbols.py refuses a library without that compiler.
if [ "$(uname)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ]; then
  OMX_GPU_FLAG+=(--target-cpu "${OMX_TARGET_CPU:-apple-m1}")
  # MACOSX_DEPLOYMENT_TARGET reaches the linker only: Mojo compiles for the build machine's own macOS unless the target is named.
  OMX_GPU_FLAG+=(--target-triple "arm64-apple-macosx${MACOSX_DEPLOYMENT_TARGET:-15.0}")
fi
