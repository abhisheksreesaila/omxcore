"""omxcore.robot.errors: one exception hierarchy mirroring the C status codes (F-234, docs/design/robot-api.md 1.4).

    try:
        ds.frames_at(rows)
    except BudgetError as e:          # also a MemoryError
        print(e.code, e.max_frames, e.hint)
    except OmxError as e:             # every engine failure: .status (-6), .code ("OMX_E_FORMAT"), .message, .hint
        ...

Each class is also the builtin a caller would catch without knowing this module (`ArgError` is a `ValueError`,
`FileError` a `FileNotFoundError`, `BudgetError` a `MemoryError` and the `ValueError` a budget refusal was before F-234,
`VersionError` (LeRobot before v3) a `NotImplementedError` and the `ValueError` it was ...), so `except ValueError` /
`FileNotFoundError` / `RuntimeError` written before F-234 keeps catching what it caught, with one exception
(D-W234-6): `FormatError` is a `ValueError`, no longer the `RuntimeError` (`EngineError`) a malformed file was.
`str(e)` is "<CODE>: <message>", then the hint on its own line. Nothing here imports numpy, torch or the C library.
"""
from __future__ import annotations

from .. import _errors as _core          # each class is also omxcore's own: `except omxcore.OmxError` catches robot errors too

STATUS = {0: "OMX_OK", -1: "OMX_E_ARG", -2: "OMX_E_HANDLE", -3: "OMX_E_STATE", -4: "OMX_E_NO_GPU", -5: "OMX_E_IO",
          -6: "OMX_E_FORMAT", -7: "OMX_E_UNSUPPORTED", -8: "OMX_E_FAILED", -9: "OMX_E_BUDGET", -10: "OMX_E_MISMATCH",
          -11: "OMX_E_PLUGIN"}


class OmxError(_core.OmxError):
    """Every engine failure. `.status` the C status (negative), `.code` its name, `.message` without the code, `.hint` the
    fix when it is obvious ("" otherwise).

    >>> try:
    ...     robot.open("/no/such/folder")
    ... except robot.OmxError as e:          # every engine failure; here a FileError, also a FileNotFoundError
    ...     print(e.status, e.code, type(e).__name__, isinstance(e, FileNotFoundError))
    ...     print(e.to_json()["error"]["code"])
    -5 OMX_E_IO FileError True
    OMX_E_IO
    """
    status = -8

    def __init__(self, *args: object, hint: str = "", status: int | None = None):
        # OmxError(message, hint=..., status=...); EngineError(status, message), the pre-F-234 form, still works
        if len(args) >= 2 and isinstance(args[0], int):
            status, args = args[0], args[1:]
        self.message = str(args[0]) if args else ""
        self.hint = hint or ""
        if status is not None:
            self.status = int(status)
        super().__init__(self.message, hint=self.hint, status=status)

    @property
    def code(self) -> str:
        """The C status's name: "OMX_E_ARG", "OMX_E_IO", ..."""
        return STATUS.get(self.status, str(self.status))

    def __str__(self) -> str:
        return f"{self.code}: {self.message}" + (f"\nhint: {self.hint}" if self.hint else "")

    def to_json(self) -> dict:
        """The `{"error": {...}}` object `python -m omxcore.robot --json` (and `mx robot`) print."""
        return {"error": {"code": self.code, "message": self.message, "hint": self.hint}}


class ArgError(OmxError, _core.ArgError, ValueError):
    """OMX_E_ARG: a bad argument (a range, a size, NULL data, a NaN, a time past the end, SQL the engine refuses).

    >>> robot.MomentIndex()
    Traceback (most recent call last):
    omxcore.robot.errors.ArgError: OMX_E_ARG: Index(dim=...) or Index(embedder=...): the vectors' width is needed
    >>> issubclass(robot.ArgError, ValueError)
    True
    """
    status = -1


class ClosedError(OmxError, _core.ClosedError, ValueError):
    """OMX_E_HANDLE: a method of a closed object (Python never passes NULL otherwise).

    >>> idx = robot.MomentIndex(dim=4)
    >>> idx.close()
    >>> len(idx)
    Traceback (most recent call last):
    omxcore.robot.errors.ClosedError: OMX_E_HANDLE: this Index is closed
    """
    status = -2


class StateError(OmxError, _core.StateError, RuntimeError):
    """OMX_E_STATE: the object is not ready for the call (an index not built, not on the GPU).

    >>> try:
    ...     robot.open("lerobot/svla_so100_pickplace").search(like=3)      # no index attached: NoIndexError
    ... except robot.StateError as e:
    ...     print(e.code, isinstance(e, RuntimeError))
    OMX_E_STATE True
    """
    status = -3


class NoIndexError(StateError):
    """OMX_E_STATE: a dataset with no index attached was asked to search.

    >>> robot.open("lerobot/svla_so100_pickplace").search(like=3)
    Traceback (most recent call last):
    omxcore.robot.errors.NoIndexError: OMX_E_STATE: lerobot/svla_so100_pickplace: no index attached
    hint: ds.use_index(path) (an index saved by `python -m omxcore.robot embed`)
    """


class NoGPUError(OmxError, _core.NoGPUError, RuntimeError):
    """OMX_E_NO_GPU: a GPU or NVDEC was asked for and this machine (or build) has none.

    Raised by `ds.decode(..., device="cuda")` on a machine without a GPU (the hint names the CPU decoder plugin):

    >>> e = robot.NoGPUError("device `cuda:0`: this machine has no GPU the engine can use")
    >>> e.code, isinstance(e, RuntimeError)
    ('OMX_E_NO_GPU', True)
    """
    status = -4


class FileError(OmxError, _core.FileError, FileNotFoundError):
    """OMX_E_IO: a file or folder is missing or unreadable.

    >>> robot.open("/no/such/folder")
    Traceback (most recent call last):
    omxcore.robot.errors.FileError: OMX_E_IO: `/no/such/folder` is not a folder (nor a Hugging Face repo id `org/name`)
    """
    status = -5


class FormatError(OmxError, _core.FormatError, ValueError):
    """OMX_E_FORMAT: a malformed or truncated file (MP4, JSON, Parquet), an inconsistent dataset.

    >>> import os
    >>> os.makedirs("bad/meta"); _ = open("bad/meta/info.json", "w").write("{")
    >>> robot.open("bad")
    Traceback (most recent call last):
    omxcore.robot.errors.FormatError: OMX_E_FORMAT: `bad/meta/info.json`: JSON: expected a member name at byte 1
    """
    status = -6


class UnsupportedError(OmxError, _core.UnsupportedError, NotImplementedError):
    """OMX_E_UNSUPPORTED: valid input the engine does not handle yet (a codec other than AV1, LeRobot before v3).

    >>> robot.open("lerobot/svla_so100_pickplace", device="cuda:1")
    Traceback (most recent call last):
    omxcore.robot.errors.UnsupportedError: OMX_E_UNSUPPORTED: device `cuda:1`: the engine runs on its first GPU only ...
    """
    status = -7


class VersionError(UnsupportedError, ValueError):
    """OMX_E_UNSUPPORTED: a LeRobot dataset of another version than v3 (also the ValueError the Python reader raised before
    F-234).

    >>> import json, os
    >>> os.makedirs("v2/meta"); _ = open("v2/meta/info.json", "w").write(json.dumps({"codebase_version": "v2.1", "fps": 30}))
    >>> robot.open("v2")
    Traceback (most recent call last):
    omxcore.robot.errors.VersionError: OMX_E_UNSUPPORTED: `v2`: LeRobot v2.1 is not v3
    hint: convert it with LeRobot's v2.1 -> v3.0 script (lerobot.datasets.v30.convert_dataset_v21_to_v30)
    """


class InternalError(OmxError, _core.InternalError, RuntimeError):
    """OMX_E_FAILED: the engine raised past its checks; the message says why.

    >>> e = robot.InternalError("out of memory for the dictionaries")
    >>> str(e), isinstance(e, RuntimeError)
    ('OMX_E_FAILED: out of memory for the dictionaries', True)
    """
    status = -8


class BudgetError(OmxError, _core.BudgetError, MemoryError, ValueError):
    """OMX_E_BUDGET: the call does not fit the GPU memory that can be used now (also the ValueError it was before F-234). `.needed` / `.available` bytes and
    `.max_frames` (how many frames of this size one call can surely ask for; 0 when not even one fits), -1 when unknown.

    >>> small = robot.open("lerobot/svla_so100_pickplace", gpu_budget="1M")
    >>> try:
    ...     small.decode(3, [0.0, 0.5])
    ... except robot.BudgetError as e:
    ...     print(e.needed, e.available, e.max_frames)
    1843200 1048576 1
    """
    status = -9

    def __init__(self, *args: object, needed: int = -1, available: int = -1, max_frames: int = -1, **kw: object):
        super().__init__(*args, **kw)
        self.needed, self.available, self.max_frames = int(needed), int(available), int(max_frames)


class EmbedderMismatch(OmxError, _core.EmbedderMismatch, ValueError):
    """OMX_E_MISMATCH: an embedder other than the one an index records, or vectors of another width.

    >>> robot.MomentIndex(dim=4).search(vector=[1.0, 0.0, 0.0], k=1)
    Traceback (most recent call last):
    omxcore.robot.errors.EmbedderMismatch: OMX_E_MISMATCH: a query vector of shape (3,); the index holds 4-wide vectors
    """
    status = -10


class PluginError(OmxError, _core.PluginError, LookupError):
    """OMX_E_PLUGIN: a plugin not found, of another ABI, or breaking its contract.

    >>> try:
    ...     robot.plugins.get("embedder", "no_such_plugin")
    ... except robot.PluginError as e:          # PluginNotFoundError here
    ...     print(e.code, type(e).__name__)
    OMX_E_PLUGIN PluginNotFoundError
    """
    status = -11


class PluginNotFoundError(PluginError, ModuleNotFoundError):
    """No plugin of that name (also the ModuleNotFoundError it was before F-234).

    >>> robot.plugins.get("embedder", "no_such_plugin")
    Traceback (most recent call last):
    omxcore.robot.errors.PluginNotFoundError: OMX_E_PLUGIN: no embedder plugin `no_such_plugin`: ...
    """


class PluginContractError(PluginError, TypeError):
    """A plugin that does not meet its contract (also the TypeError it was before F-234).

    >>> robot.plugins.check_embedder(object())
    Traceback (most recent call last):
    omxcore.robot.errors.PluginContractError: OMX_E_PLUGIN: embedder <object object at ...> has no `model_id` ...
    """


MismatchError = EmbedderMismatch
EngineError = OmxError                   # the name before F-234, kept for one release

BY_STATUS = {-1: ArgError, -2: ClosedError, -3: StateError, -4: NoGPUError, -5: FileError, -6: FormatError,
             -7: UnsupportedError, -8: InternalError, -9: BudgetError, -10: EmbedderMismatch, -11: PluginError}


def from_status(status: int, message: str, hint: str = "", **budget) -> OmxError:
    """The exception for a C status (an unknown negative status is an InternalError that keeps the number)."""
    cls = BY_STATUS.get(int(status))
    if cls is None:
        return InternalError(message, hint=hint, status=int(status))
    if cls is BudgetError:
        return BudgetError(message, hint=hint, **budget)
    return cls(message, hint=hint)


def as_omx(e: BaseException) -> OmxError:
    """Any exception as an OmxError, for an edge that must answer with a code (the CLI): an OmxError as it is; else by
    builtin type (FileExistsError -> OMX_E_ARG, as C says for export's output folder that is not empty; FileNotFoundError /
    OSError -> OMX_E_IO, NotImplementedError -> UNSUPPORTED, ValueError / KeyError -> ARG, anything else OMX_E_FAILED with
    the type's name)."""
    if isinstance(e, OmxError):
        return e
    if isinstance(e, _core.OmxError):                    # omxcore's own: the same code, message and hint
        budget = {k: getattr(e, k) for k in ("needed", "available", "max_frames")} if isinstance(e, _core.BudgetError) else {}
        return from_status(e.status, e.message, e.hint, **budget)
    msg = str(e) if not isinstance(e, KeyError) else (str(e.args[0]) if e.args else "")
    if isinstance(e, FileExistsError):
        return ArgError(msg)
    if isinstance(e, OSError):
        return FileError(msg or type(e).__name__)
    if isinstance(e, NotImplementedError):
        return UnsupportedError(msg)
    if isinstance(e, (ValueError, KeyError)):
        return ArgError(msg)
    return InternalError(f"{type(e).__name__}: {msg}")


__all__ = ["OmxError", "ArgError", "ClosedError", "StateError", "NoIndexError", "NoGPUError", "FileError", "FormatError",
           "UnsupportedError", "VersionError", "InternalError", "BudgetError", "EmbedderMismatch", "MismatchError", "PluginError",
           "PluginNotFoundError", "PluginContractError", "EngineError", "STATUS", "from_status", "as_omx"]
