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

STATUS = {0: "OMX_OK", -1: "OMX_E_ARG", -2: "OMX_E_HANDLE", -3: "OMX_E_STATE", -4: "OMX_E_NO_GPU", -5: "OMX_E_IO",
          -6: "OMX_E_FORMAT", -7: "OMX_E_UNSUPPORTED", -8: "OMX_E_FAILED", -9: "OMX_E_BUDGET", -10: "OMX_E_MISMATCH",
          -11: "OMX_E_PLUGIN"}


class OmxError(Exception):
    """Every engine failure. `.status` the C status (negative), `.code` its name, `.message` without the code, `.hint` the
    fix when it is obvious ("" otherwise)."""
    status = -8

    def __init__(self, *args, hint: str = "", status: int | None = None):
        # OmxError(message, hint=..., status=...); EngineError(status, message), the pre-F-234 form, still works
        if len(args) >= 2 and isinstance(args[0], int):
            status, args = args[0], args[1:]
        self.message = str(args[0]) if args else ""
        self.hint = hint or ""
        if status is not None:
            self.status = int(status)
        super().__init__(self.message)

    @property
    def code(self) -> str:
        return STATUS.get(self.status, str(self.status))

    def __str__(self):
        return f"{self.code}: {self.message}" + (f"\nhint: {self.hint}" if self.hint else "")

    def to_json(self) -> dict:
        """The `{"error": {...}}` object `python -m omxcore.robot --json` (and `mx robot`) print."""
        return {"error": {"code": self.code, "message": self.message, "hint": self.hint}}


class ArgError(OmxError, ValueError):
    """OMX_E_ARG: a bad argument (a range, a size, NULL data, a NaN, a time past the end, SQL the engine refuses)."""
    status = -1


class ClosedError(OmxError, ValueError):
    """OMX_E_HANDLE: a method of a closed object (Python never passes NULL otherwise)."""
    status = -2


class StateError(OmxError, RuntimeError):
    """OMX_E_STATE: the object is not ready for the call (an index not built, not on the GPU)."""
    status = -3


class NoIndexError(StateError):
    """OMX_E_STATE: a dataset with no index attached was asked to search."""


class NoGPUError(OmxError, RuntimeError):
    """OMX_E_NO_GPU: a GPU or NVDEC was asked for and this machine (or build) has none."""
    status = -4


class FileError(OmxError, FileNotFoundError):
    """OMX_E_IO: a file or folder is missing or unreadable."""
    status = -5


class FormatError(OmxError, ValueError):
    """OMX_E_FORMAT: a malformed or truncated file (MP4, JSON, Parquet), an inconsistent dataset."""
    status = -6


class UnsupportedError(OmxError, NotImplementedError):
    """OMX_E_UNSUPPORTED: valid input the engine does not handle yet (a codec other than AV1, LeRobot before v3)."""
    status = -7


class VersionError(UnsupportedError, ValueError):
    """OMX_E_UNSUPPORTED: a LeRobot dataset of another version than v3 (also the ValueError the Python reader raised before
    F-234)."""


class InternalError(OmxError, RuntimeError):
    """OMX_E_FAILED: the engine raised past its checks; the message says why."""
    status = -8


class BudgetError(OmxError, MemoryError, ValueError):
    """OMX_E_BUDGET: the call does not fit the GPU memory that can be used now (also the ValueError it was before F-234). `.needed` / `.available` bytes and
    `.max_frames` (how many frames of this size one call can surely ask for; 0 when not even one fits), -1 when unknown."""
    status = -9

    def __init__(self, *args, needed: int = -1, available: int = -1, max_frames: int = -1, **kw):
        super().__init__(*args, **kw)
        self.needed, self.available, self.max_frames = int(needed), int(available), int(max_frames)


class EmbedderMismatch(OmxError, ValueError):
    """OMX_E_MISMATCH: an embedder other than the one an index records, or vectors of another width."""
    status = -10


class PluginError(OmxError, LookupError):
    """OMX_E_PLUGIN: a plugin not found, of another ABI, or breaking its contract."""
    status = -11


class PluginNotFoundError(PluginError, ModuleNotFoundError):
    """No plugin of that name (also the ModuleNotFoundError it was before F-234)."""


class PluginContractError(PluginError, TypeError):
    """A plugin that does not meet its contract (also the TypeError it was before F-234)."""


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
