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


_DEV_SCRIPT = r'''
old="$1"; shift
mount --rbind /dev "$old" || exit 97
mount -t tmpfs none /dev || exit 98
for n in null zero urandom random full; do touch "/dev/$n" && mount --bind "$old/$n" "/dev/$n" || exit 98; done
ln -s /proc/self/fd /dev/fd && ln -s /proc/self/fd/0 /dev/stdin && ln -s /proc/self/fd/1 /dev/stdout && ln -s /proc/self/fd/2 /dev/stderr || exit 98
"$@"
rc=$?
ls -l /dev/stdout >&2
exit $rc
'''


def run_private_dev(cmd, scratch, stdout, env=None, cwd=None):
    """F-231f: `cmd` as root of a user + mount namespace with a private, writable /dev (a tmpfs holding the usual links and the
    null / zero / urandom devices bound in): what root sees, where renaming over /dev/stdout would replace it. `stdout` is the
    command's stdout (an open file). Its stderr ends with `ls -l /dev/stdout` run after it. Skips where unshare is not permitted."""
    if shutil.which("unshare") is None or subprocess.run(["unshare", "-rm", "true"], capture_output=True).returncode != 0:
        pytest.skip("unshare -rm (a user + mount namespace) is not permitted here")
    old = scratch / "olddev"
    old.mkdir(exist_ok=True)
    p = subprocess.run(["unshare", "-rm", "sh", "-c", _DEV_SCRIPT, "sh", str(old)] + [str(c) for c in cmd], stdout=stdout,
                       stderr=subprocess.PIPE, text=True, env=env, cwd=cwd)
    assert p.returncode not in (97, 98), ("the namespace's mount failed", p.stderr)
    return p
