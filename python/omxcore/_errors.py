"""omxcore._errors: zero-dependency exception hierarchy mirroring the C status codes (include/omxcore.h)."""
from __future__ import annotations

STATUS = {
    0: "OMX_OK",
    -1: "OMX_E_ARG",
    -2: "OMX_E_HANDLE",
    -3: "OMX_E_STATE",
    -4: "OMX_E_NO_GPU",
    -5: "OMX_E_IO",
    -6: "OMX_E_FORMAT",
    -7: "OMX_E_UNSUPPORTED",
    -8: "OMX_E_FAILED",
    -9: "OMX_E_BUDGET",
    -10: "OMX_E_MISMATCH",
    -11: "OMX_E_PLUGIN",
}


class OmxError(Exception):
    """Base exception for all omxcore engine failures."""

    status: int = -8

    def __init__(self, message: str = "", *, hint: str = "", status: int | None = None):
        self.message = str(message)
        self.hint = hint or ""
        if status is not None:
            self.status = int(status)
        super().__init__(self.message)

    @property
    def code(self) -> str:
        return STATUS.get(self.status, str(self.status))

    def __str__(self) -> str:
        return f"{self.code}: {self.message}" + (f"\nhint: {self.hint}" if self.hint else "")


class ArgError(OmxError, ValueError):
    status = -1


class ClosedError(OmxError, ValueError):
    status = -2


class StateError(OmxError, RuntimeError):
    status = -3


class NoGPUError(OmxError, RuntimeError):
    status = -4


class FileError(OmxError, FileNotFoundError):
    status = -5


class FormatError(OmxError, ValueError):
    status = -6


class UnsupportedError(OmxError, NotImplementedError):
    status = -7


class InternalError(OmxError, RuntimeError):
    status = -8


class BudgetError(OmxError, MemoryError, ValueError):
    status = -9

    def __init__(
        self,
        message: str = "",
        *,
        hint: str = "",
        needed: int = -1,
        available: int = -1,
        max_frames: int = -1,
        status: int | None = None,
    ):
        self.needed = int(needed)
        self.available = int(available)
        self.max_frames = int(max_frames)
        super().__init__(message, hint=hint, status=status)


class EmbedderMismatch(OmxError, ValueError):
    status = -10


class PluginError(OmxError, LookupError):
    status = -11


_BY_STATUS: dict[int, type[OmxError]] = {
    -1: ArgError,
    -2: ClosedError,
    -3: StateError,
    -4: NoGPUError,
    -5: FileError,
    -6: FormatError,
    -7: UnsupportedError,
    -8: InternalError,
    -9: BudgetError,
    -10: EmbedderMismatch,
    -11: PluginError,
}


def from_status(
    status: int,
    message: str,
    hint: str = "",
    budget: tuple[int, int, int] | None = None,
) -> OmxError:
    cls = _BY_STATUS.get(int(status), OmxError)
    if cls is BudgetError and budget is not None:
        return BudgetError(
            message,
            hint=hint,
            needed=budget[0],
            available=budget[1],
            max_frames=budget[2],
            status=status,
        )
    return cls(message, hint=hint, status=status)
