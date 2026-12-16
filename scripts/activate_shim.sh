# pixi activation, both environments (pixi.toml [activation] and [feature.robotics.activation]; F-236c):
# Put this checkout's `python/` directory first on PYTHONPATH so `import omxcore` and `import omxcore.robot`
# resolve to `python/omxcore` in every `pixi run`, whatever the checkout folder is called (including git worktrees).
_omx_root="${PIXI_PROJECT_ROOT:-$(pwd)}"
export PYTHONPATH="$_omx_root/python${PYTHONPATH:+:$PYTHONPATH}"
unset _omx_root
