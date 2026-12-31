#!/usr/bin/env bash
# Build the Python-free Mojo packages (F-131, F-165, F-311):
#   build/packages/omxcore.mojoc         the core alone (mojo/omxcore): no robot code in it
#   build/packages/omxcore_robot.mojoc   robotics on top (mojo/omxcore_robot), which imports omxcore
# and, for one stable release, the bundles an app that writes the old names builds from (STABLE.md):
#   build/omxcore.mojoc                  core + robotics as `omxcore.robot`
#   build/mxframe.mojoc                  the same under the name before F-165
# A program uses `-I build/packages` (the packages) or `-I build` (the bundles), never both names of robotics.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$root/build"
# Many builds may run at once (pytest -n workers, mojo-test beside pytest): one at a time behind a lock, staged in
# a private directory and published by rename, so a reader never sees a half-written package; skipped when the
# sources and the compiler are unchanged.
# macOS has neither flock nor sha1sum: a mkdir lock (atomic) and shasum take their place there.
work="$(mktemp -d "$root/build/pkg.XXXXXX")"
if command -v flock > /dev/null; then
  exec 9>"$root/build/.omxcore-pkg.lock"
  flock 9
  trap 'rm -rf "$work"' EXIT
else
  # The lock directory holds the owner's pid: a lock whose owner is dead (killed build) is cleared, and a wait of
  # MXFRAME_LOCK_WAIT seconds (default 1800) ends with a message instead of blocking forever.
  lockdir="$root/build/.omxcore-pkg.lockdir"
  waited=0
  until mkdir "$lockdir" 2> /dev/null; do
    owner="$(cat "$lockdir/pid" 2> /dev/null || true)"
    if [ -n "$owner" ] && ! kill -0 "$owner" 2> /dev/null; then
      echo "build_mojo_pkg.sh: clearing the lock of dead build $owner" >&2
      rm -rf "$lockdir"; continue
    fi
    if [ "$waited" -ge "${MXFRAME_LOCK_WAIT:-1800}" ]; then
      echo "build_mojo_pkg.sh: waited ${waited}s for $lockdir (held by pid ${owner:-unknown}); remove it if no build runs" >&2; exit 1
    fi
    sleep 1; waited=$((waited + 1))
  done
  echo $$ > "$lockdir/pid"
  trap 'rm -rf "$work" "$lockdir"' EXIT
fi
sha1() { if command -v sha1sum > /dev/null; then sha1sum; else shasum; fi; }
# every .mojo below a folder, by path and content: a move changes the hash
sources() { (cd "$1" && find . -name '*.mojo' | LC_ALL=C sort); }
hash_of() { local d; for d in "$@"; do sources "$d"; sources "$d" | while read -r f; do cat "$d/$f"; done; done; }
core="$root/mojo/omxcore" robot="$root/mojo/omxcore_robot" pkgs="$root/build/packages"
mkdir -p "$pkgs"
base="$(mojo --version 2>/dev/null; cat "$0")"
core_stamp="$({ echo "$base"; hash_of "$core"; } | sha1 | cut -c1-40)"
full_stamp="$({ echo "$base"; hash_of "$core" "$robot"; } | sha1 | cut -c1-40)"   # robotics is compiled against the core

short() { local r="$root/"; echo "${1#$r}"; }
fresh() { [ -f "$1" ] && [ "$(cat "$1.stamp" 2>/dev/null)" = "$2" ]; }
# publish <staged .mojoc> <output> <stamp>
publish() { rm -f "$2.stamp"; mv -f "$1" "$2"; echo "$3" > "$2.stamp"; echo "built $(short "$2")"; }

# The compiler names a package after its output file, so each is staged as <its own folder>/<name>.mojoc.
# build_one <package name> <source folder> <stamp> [-I folder]: one package into build/packages/. The core gets no -I: it cannot
# see robotics, even from an earlier build.
build_one() {
  local name="$1" src="$2" stamp="$3" out="$pkgs/$1.mojoc" stage="$work/$1.src"; shift 3
  if fresh "$out" "$stamp"; then echo "$(short "$out") is up to date"; return; fi
  mkdir -p "$stage"
  cp -R "$src" "$stage/$name"
  (cd "$stage" && mojo precompile --disable-warnings ${1+"$@"} "$name" -o "$stage/$name.mojoc")      # bash 3.2: an empty "$@" is unbound
  publish "$stage/$name.mojoc" "$out" "$stamp"
}
# build_bundle <package name>: the core with robotics inside it as robot/. Its `from omxcore.x` lines become relative, so the
# bundle works under either name, and the front page re-exports the four robot names it always had (F-227).
build_bundle() {
  local out="$root/build/$1.mojoc" stage="$work/bundle-$1/$1"
  if fresh "$out" "$full_stamp"; then echo "$(short "$out") is up to date"; return; fi
  mkdir -p "$(dirname "$stage")"
  cp -R "$core" "$stage"
  cp -R "$robot" "$stage/robot"
  sources "$stage/robot" | while read -r f; do
    local up=".." rest="${f#./}"
    while [ "$rest" != "${rest#*/}" ]; do up="$up."; rest="${rest#*/}"; done
    sed "s/^\([[:space:]]*\)from omxcore\./\1from $up/" "$stage/robot/$f" > "$work/$1.line" && cp "$work/$1.line" "$stage/robot/$f"
  done
  echo 'from .robot import LeRobotDataset, open_lerobot, frames, frames_at' >> "$stage/__init__.mojo"
  (cd "$work/bundle-$1" && mojo precompile --disable-warnings "$1" -o "$work/bundle-$1/$1.mojoc")
  publish "$work/bundle-$1/$1.mojoc" "$out" "$full_stamp"
}
build_one omxcore "$core" "$core_stamp"
# A killed build takes its parallel parts with it: none may publish after the lock is gone.
pids=()
trap 'kill ${pids[@]+"${pids[@]}"} 2> /dev/null || true; wait 2> /dev/null || true; exit 143' INT TERM
build_one omxcore_robot "$robot" "$full_stamp" -I "$pkgs" & pids+=($!)
build_bundle omxcore & pids+=($!)
build_bundle mxframe & pids+=($!)
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
exit $rc
