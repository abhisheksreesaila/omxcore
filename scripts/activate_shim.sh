# pixi activation, both environments (pixi.toml [activation] and [feature.robotics.activation]; F-236c):
# `import omxcore` resolves to *this* checkout whatever its folder is called (the repo root is the `omxcore` package, but the
# folder is `mxframe` or a worktree's `t3-...`). The robotics environment installs no omxcore (no-default-feature), so
# `pixi run -e robotics python -c "import omxcore.robot"` failed without this. The shim is the one scripts/run_tests.sh makes
# (same folder for the same checkout): a folder holding `omxcore` and `mxframe` links, put first on PYTHONPATH.
_omx_root="${PIXI_PROJECT_ROOT:-$(pwd)}"
_omx_tmp="${MXFRAME_TEST_TMPDIR:-$HOME/.cache/mxframe-test-tmp}"
_omx_shim="$_omx_tmp/omxcore-pytest-$(printf '%s' "$_omx_root" | { sha1sum 2> /dev/null || shasum; } | cut -c1-10)"
if mkdir -p "$_omx_shim" 2> /dev/null && ln -sfn "$_omx_root" "$_omx_shim/omxcore" && ln -sfn "$_omx_root/compat/mxframe" "$_omx_shim/mxframe"; then
  export PYTHONPATH="$_omx_shim${PYTHONPATH:+:$PYTHONPATH}"
fi
unset _omx_root _omx_tmp _omx_shim
