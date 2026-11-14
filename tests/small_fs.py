"""F-231d: run a command with a folder that is a tiny file system (a full disk), and optionally with /proc hidden, without root:
`unshare -rm` (a user and mount namespace) mounts a tmpfs of `size` on the folder (and an empty tmpfs on /proc). The tmpfs is gone when
the namespace ends, so what is left in the folder is listed inside it, before it ends.

    p, left = run_small(["mx", "sql", ...], folder, size="16k", hide_proc=False)   # skips where unshare is not permitted
"""
import shutil
import subprocess
from functools import lru_cache

import pytest

_SCRIPT = r'''
folder="$1"; size="$2"; hide="$3"; listing="$4"; shift 4
mount -t tmpfs -o "size=$size" none "$folder" || exit 97
if [ "$hide" = 1 ]; then mount -t tmpfs none /proc || exit 98; fi
"$@"
rc=$?
find "$folder" -mindepth 1 -printf '%P\n' > "$listing"
exit $rc
'''


@lru_cache(maxsize=None)
def _unshare_works(probe_dir):
    if shutil.which("unshare") is None:
        return False
    p = subprocess.run(["unshare", "-rm", "sh", "-c", 'mount -t tmpfs -o size=16k none "$0" && mount -t tmpfs none /proc', probe_dir],
                       capture_output=True)
    return p.returncode == 0


def run_small(cmd, folder, size="16k", hide_proc=False, env=None, cwd=None):
    """`cmd` with `folder` (made if missing) a tmpfs of `size`: (the CompletedProcess, sorted names left in the folder)."""
    folder.mkdir(parents=True, exist_ok=True)
    probe = folder.parent / (folder.name + ".probe")
    probe.mkdir(exist_ok=True)
    if not _unshare_works(str(probe)):
        pytest.skip("unshare -rm (a user + mount namespace for a small tmpfs) is not permitted here")
    listing = folder.parent / (folder.name + ".left")
    p = subprocess.run(["unshare", "-rm", "sh", "-c", _SCRIPT, "sh", str(folder), size, "1" if hide_proc else "0", str(listing)] +
                       [str(c) for c in cmd], capture_output=True, text=True, env=env, cwd=cwd)
    assert p.returncode not in (97, 98), ("the namespace's mount failed", p.stderr)
    left = sorted(l for l in listing.read_text().splitlines() if l) if listing.exists() else None
    assert left is not None, ("the command ran, but the folder was never listed", p.stderr[-600:])
    return p, left
