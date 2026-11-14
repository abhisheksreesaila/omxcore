#!/usr/bin/env bash
# Find or stop the full Mojo suite (scripts/mojo_test.sh) running in one checkout, without ever matching the caller's own
# shell (docs/lessons.md: `pkill -f` / `pgrep -f` on that path matched the checking shell three times).
#
#   bash scripts/suite.sh status [DIR]   # prints "running PID..." or "idle"; exit 0 either way
#   bash scripts/suite.sh stop [DIR]     # SIGTERM to the suite in DIR (default: this checkout) and its children
#
# A suite is a process whose argv[0] is a shell and argv[1] is scripts/mojo_test.sh, whose cwd is DIR. The caller's own
# process tree is excluded by PID, so a command line that merely mentions the path never counts.
set -euo pipefail
cmd=${1:-status}
dir=$(cd "${2:-$(dirname "$0")/..}" && pwd -P)

self_tree() {                                   # this script and its ancestors: never a match
    local p=$$
    while [[ -n "$p" && "$p" != 0 ]]; do
        echo "$p"
        p=$(awk '/^PPid:/{print $2}' "/proc/$p/status" 2>/dev/null || true)
    done
}
mapfile -t skip < <(self_tree)

pids=()
for st in /proc/[0-9]*/cmdline; do
    pid=${st#/proc/}; pid=${pid%/cmdline}
    [[ " ${skip[*]} " == *" $pid "* ]] && continue
    { mapfile -d '' -t argv < "$st"; } 2>/dev/null || continue      # the process may have exited meanwhile
    (( ${#argv[@]} >= 2 )) || continue
    [[ "$(basename "${argv[0]}")" == bash || "$(basename "${argv[0]}")" == sh ]] || continue
    [[ "${argv[1]}" == scripts/mojo_test.sh || "${argv[1]}" == */scripts/mojo_test.sh ]] || continue
    [[ "$(readlink "/proc/$pid/cwd" 2>/dev/null)" == "$dir" ]] || continue
    pids+=("$pid")
done

case "$cmd" in
    status)
        if (( ${#pids[@]} )); then echo "running ${pids[*]}"; else echo idle; fi ;;
    stop)
        (( ${#pids[@]} )) || { echo idle; exit 0; }
        for p in "${pids[@]}"; do pkill -TERM -P "$p" 2>/dev/null || true; kill -TERM "$p" 2>/dev/null || true; done
        echo "stopped ${pids[*]}" ;;
    *) echo "usage: scripts/suite.sh status|stop [DIR]" >&2; exit 2 ;;
esac
