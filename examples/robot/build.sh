#!/usr/bin/env bash
# Build what the robot quick starts need, from a fresh checkout (`pixi run robot-quickstart-build`; each quick start task runs
# it first): build/libomxcore_robot.so (skipped when up to date), build/mx (rebuilt when missing or older than an engine
# source), the meancolor embedder plugin (plugins/meancolor/build/, where the registry finds it in a checkout) and the C quick
# start, build/quickstart/quickstart_c. Needs the default pixi environment (the Mojo compiler) and a C compiler.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
mkdir -p "$root/build/quickstart"
bash "$root/scripts/build_robot_capi.sh"
mx="$root/build/mx"
if [ ! -x "$mx" ] || [ -n "$(find "$root/mojo/omxcore" "$root/mojo/omxcore_robot" "$root/mojo/cli/mx.mojo" "$root/scripts/build_mx.sh" \
                              -name '*.mojo' -newer "$mx" -o -name 'build_mx.sh' -newer "$mx" | head -1)" ]; then
  bash "$root/scripts/build_mx.sh"
else
  echo "$mx is up to date"
fi
bash "$root/plugins/meancolor/build.sh"
cc="${CC:-$(command -v cc || command -v gcc || command -v clang)}"
"$cc" -std=c11 -O1 -Wall -Wextra -Werror "$root/examples/robot/quickstart.c" -I "$root/include" -L "$root/build" -lomxcore_robot \
  -Wl,-rpath,"$root/build" -o "$root/build/quickstart/quickstart_c"
echo "built $root/build/quickstart/quickstart_c"
