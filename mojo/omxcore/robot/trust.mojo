"""Which files a dataset may open (F-227 S1): a dataset folder is untrusted input, and so is every link in it.

    var trust = FileTrust(root, repo)        # raises for a root that resolves to `/`
    trust.check(path)                        # raises unless `path` (links resolved) is a file the dataset may read
    var f = trust.open(path)                 # check, open, then check the file that was opened (closes the check-then-open race)
    var p = trust.read_path(f, path)         # a path to exactly that open file ("/proc/self/fd/N" on Linux) for readers that open by path

The rule: a file is read only when its real path (every link resolved) is inside the dataset's folder (its real path), or, when that
folder is a Hugging Face snapshot `<hub>/datasets--<org>--<name>/snapshots/<rev>`, a file of that same repo's blob store:
- `<hub>/datasets--<org>--<name>/blobs/<name>` (huggingface_hub's layout: each snapshot file is a link to its repo's blob), or
- `<hub>/blobs/<xx>/<xx...>`, the hub-wide content store some installs keep (a repo blob is then itself a link there; seen on this
  project's machine), accepted only when `<hub>` is the real Hugging Face cache (HF_HUB_CACHE / HF_HOME/hub / ~/.cache/huggingface/hub)
  and the snapshot file's own link points into its repo's `blobs/` (so a snapshot file cannot link straight to another dataset's content).
A path that exists but cannot be resolved here is refused (fail closed). Hard links cannot be told apart from the file itself: a
local user who can hard-link another file into the folder can have it read (an extracted tarball cannot make them).
A file outside these is refused (`... is outside the dataset folder ...: refused`), whatever the link chain: an extracted tarball
cannot hand the engine any MP4 or Parquet the user can read. Folders: the walkers in readers/ do not enter a folder that is a link.

The race: after opening, the open file's own path (`/proc/self/fd/N`, links resolved) is checked again against the same rule (its
final location only: the link-hop rule above is checked before the open), and the reader then reads through `/proc/self/fd/N`, which
names the very file that was checked even if the path was swapped since. Where `/proc/self/fd` does not exist (macOS) the check
before the open is the only one (a later ticket can use fcntl F_GETPATH there).
"""
from ..fdio import fd_of
from std.os.path import realpath, isdir, islink, exists
from std.os import getenv
from std.ffi import external_call
from .errors import fail, one_line, OMX_E_IO, OMX_E_FORMAT


def _dirname(p: String) -> String:
    var slash = p.rfind("/").or_else(-1)
    if slash > 0:
        return String(p[byte=:slash])
    return String("/")


def _basename(p: String) -> String:
    var slash = p.rfind("/").or_else(-1)
    return String(p[byte=slash + 1:]) if slash >= 0 else p


def _readlink(path: String) -> String:
    """The target a link names (as written, maybe relative), or "" when `path` is not a link."""
    var buf = List[UInt8](length=4097, fill=0)
    var c = String(path)
    var n = external_call["readlink", Int](c.as_c_string_span().ptr(), buf.unsafe_ptr(), 4096)
    var out = String(unsafe_from_utf8=Span(buf)[:n]) if n > 0 else String()
    _ = buf^
    _ = c^
    return out^


def _is_hex(s: String) -> Bool:
    for b in s.as_bytes():
        if not ((b >= UInt8(48) and b <= UInt8(57)) or (b >= UInt8(97) and b <= UInt8(102))):
            return False
    return s.byte_length() > 0


struct FileTrust(Copyable, Movable):
    var root: String           # the dataset folder as given (for messages)
    var real_root: String      # its real path: every file must be inside it, or in the repo's blob store below
    var repo_blobs: String     # Hugging Face snapshot: <hub>/datasets--o--n/blobs; "" otherwise
    var hub_blobs: String      # Hugging Face snapshot: <hub>/blobs (the hub-wide content store); "" otherwise
    var repo: String           # the dataset's name, for messages

    def __init__(out self, root: String, repo: String) raises:
        """Raises when `root` (links resolved) is `/`: every file the user can read would be "inside" it."""
        self.root = root
        self.repo = repo
        self.real_root = realpath(root)
        if self.real_root == "/":
            raise fail(OMX_E_FORMAT, "`" + root + "` is the filesystem's root folder (`/`, links resolved): refused as a dataset folder")
        self.repo_blobs = String()
        self.hub_blobs = String()
        var snaps = _dirname(self.real_root)
        var repo_dir = _dirname(snaps)
        if _basename(snaps) == "snapshots" and _basename(repo_dir).startswith("datasets--") and repo_dir != "/":
            self.repo_blobs = repo_dir + "/blobs"
            # the hub-wide store only for the real Hugging Face cache: a `datasets--*/snapshots/*` layout extracted anywhere else
            # (a tarball inside or beside the hub) must not reach other repos' blobs by hash (F-227 S1 review)
            if _is_hf_hub(_dirname(repo_dir)):
                self.hub_blobs = _dirname(repo_dir) + "/blobs"

    def _inside(self, real: String) -> Bool:
        return real.startswith(self.real_root + "/")

    def _repo_blob(self, real: String) -> Bool:
        return self.repo_blobs.byte_length() > 0 and _dirname(real) == self.repo_blobs

    def _hub_blob(self, real: String) -> Bool:
        """`<hub>/blobs/<xx>/<xx...>`: two hex digits, then a hex name starting with them."""
        if self.hub_blobs.byte_length() == 0:
            return False
        var d = _dirname(real)
        var xx = _basename(d)
        var name = _basename(real)
        return _dirname(d) == self.hub_blobs and xx.byte_length() == 2 and _is_hex(xx) and _is_hex(name) and name.startswith(xx)

    def allows(self, real: String) -> Bool:
        """Whether a file whose real path is `real` may be read (its final location; `check` also checks the link hop)."""
        return self._inside(real) or self._repo_blob(real) or self._hub_blob(real)

    def _refuse(self, path: String, real: String) raises:
        raise fail(OMX_E_FORMAT, "dataset `" + self.repo + "`: `" + path + "` is outside the dataset folder (it is `" + real +
                    "` with links resolved, the dataset is `" + self.real_root + "`" +
                    (String(" or its Hugging Face blobs") if self.repo_blobs.byte_length() > 0 else String()) + "): refused")

    def check(self, path: String) raises:
        """Raises unless `path`, links resolved, is a file the dataset may read. A path that does not resolve (missing, a dangling
        link) passes: opening it then says it is missing."""
        var real = String()
        try:
            real = realpath(path)
        except:
            if exists(path):     # it resolves for the kernel but not here (e.g. a path past PATH_MAX): fail closed (F-227 S1 review)
                raise fail(OMX_E_FORMAT, "dataset `" + self.repo + "`: `" + path + "` cannot be resolved to check where it points: refused")
            return               # missing, or a dangling link: opening it says so
        if self._inside(real) or self._repo_blob(real):
            return
        if self._hub_blob(real):
            # the snapshot file's own link must point into its repo's blobs/ (huggingface_hub's layout), not straight at the store
            var hop = _readlink(path)
            if hop.byte_length() > 0:
                var target = hop if hop.startswith("/") else _dirname(path) + "/" + hop
                var dir = String()
                try:
                    dir = realpath(_dirname(target))
                except:
                    dir = String()
                if dir == self.repo_blobs:
                    return
        self._refuse(path, real)

    def open(self, path: String) raises -> FileHandle:
        """`check`, open for reading, then check the file that was opened (on Linux) by its own path, links resolved."""
        self.check(path)
        var f: FileHandle
        try:
            f = open(path, "r")
        except:
            raise fail(OMX_E_IO, "couldn't open `" + path + "`: no such file, or no permission to read it")
        var fd_path = _fd_path(f)
        if fd_path.byte_length() > 0:
            var real = String()
            try:
                real = realpath(fd_path)
            except:
                real = fd_path
            if not self.allows(real):
                self._refuse(path, real)         # (raises; `f` closes as it goes)
        return f^

    def read_path(self, f: FileHandle, path: String) -> String:
        """A path that opens exactly the file `f` holds (`/proc/self/fd/N`), or `path` where there is no /proc. `f` must stay open
        while it is used: close it after the read, on every path (an explicit `close` keeps it alive)."""
        var p = _fd_path(f)
        return p if p.byte_length() > 0 else path


def _is_hf_hub(hub: String) -> Bool:
    """Whether `hub` (a real path) is the Hugging Face cache this user's tools write: HF_HUB_CACHE, else HF_HOME/hub, else
    ~/.cache/huggingface/hub (huggingface_hub's own order). Only that folder's hub-wide blob store is trusted."""
    var want = getenv("HF_HUB_CACHE")
    if want.byte_length() == 0:
        var home = getenv("HF_HOME")
        if home.byte_length() > 0:
            want = home + "/hub"
        else:
            var xdg = getenv("XDG_CACHE_HOME")
            want = (xdg if xdg.byte_length() > 0 else getenv("HOME") + "/.cache") + "/huggingface/hub"
    try:
        return realpath(want) == hub
    except:
        return False


def _fd_path(f: FileHandle) -> String:
    if not isdir("/proc/self/fd"):
        return String()
    return "/proc/self/fd/" + String(fd_of(f))


def close_quietly(var f: FileHandle):
    """Closes `f`, ignoring an error (a reader's file, after its read)."""
    try:
        f^.close()
    except:
        pass


def reword(e: Error, via: String, path: String) -> Error:
    """`e` with the read path (`/proc/self/fd/N`) a reader put in its message replaced by the dataset's own path (its newlines
    escaped, as `fail` does: the path cannot add a hint to a coded error)."""
    var m = String(e)
    if via != path and via.byte_length() > 0:
        m = m.replace(via, one_line(path))
    return Error(m)
