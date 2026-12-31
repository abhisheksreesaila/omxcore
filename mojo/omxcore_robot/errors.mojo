"""omxcore.robot.errors: the coded error model, which lives in the core (omxcore/errors.mojo) since vector.mojo raises through it too (F-264)."""
from omxcore.errors import (
    OMX_OK, OMX_E_ARG, OMX_E_HANDLE, OMX_E_STATE, OMX_E_NO_GPU, OMX_E_IO, OMX_E_FORMAT, OMX_E_UNSUPPORTED, OMX_E_FAILED,
    OMX_E_BUDGET, OMX_E_MISMATCH, OMX_E_PLUGIN, OMX_E_LAST, HINT_MARK, BUDGET_MARK, Failure, code_name, one_line, coded, fail,
    budget_fail, budget_hint, code_of, within, failure, sql_failure,
)
