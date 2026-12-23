# F-257: the GPU target every `mojo build` of GPU code passes. Sourced by the build scripts; sets the array OMX_GPU_FLAG.
# Mojo's default target is the build machine's own GPU: a 3090 build carried sm_86 cubins only (no PTX) and failed on an A100
# (7,205 tests). On Linux the default is sm_80 (A100) as PTX, which the NVIDIA driver compiles for every newer GPU (3090, L4,
# H100, Blackwell); Turing (T4, sm_75) is not supported. On macOS it is metal:1 (every Apple Silicon Mac): left to detect the GPU
# itself, Mojo 1.1 writes an EMPTY Metal library, without a word, when MACOSX_DEPLOYMENT_TARGET is 15.0, as our Mac builds set it
# (F-253: vector search and video failed with "Failed to create Metal function"). check_capi_symbols.py refuses such a library.
# OMX_GPU_TARGET=<accelerator> overrides it on any platform (e.g. sm_90 for an H100-only build).
if [ -n "${OMX_GPU_TARGET:-}" ]; then
  OMX_GPU_FLAG=(--target-accelerator "$OMX_GPU_TARGET")
elif [ "$(uname)" != "Darwin" ]; then
  OMX_GPU_FLAG=(--target-accelerator sm_80)
else
  OMX_GPU_FLAG=(--target-accelerator metal:1)
fi
