"""V1-006 packaging, licensing, wheel audit, and release-artifact checks for omxcore 1.0."""
from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_pyproject_metadata_is_zero_dependency_omxcore_v1():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    proj = data["project"]
    assert proj["name"] == "omxcore"
    assert proj["version"] == "1.0.0"
    assert proj["dependencies"] == []
    assert proj["license"] == "MIT"
    assert set(proj["license-files"]) == {"LICENSE", "THIRD_PARTY_NOTICES.md"}
    opt = proj["optional-dependencies"]
    for extra in ("arrow", "polars", "pandas", "robot", "dev"):
        assert extra in opt and len(opt[extra]) > 0
    st = data["tool"]["setuptools"]
    assert st["package-dir"] == {"": "python"}
    assert set(st["packages"]) == {"omxcore", "omxcore.robot"}


def test_license_and_third_party_notices_present():
    assert (ROOT / "LICENSE").is_file()
    notices = (ROOT / "THIRD_PARTY_NOTICES.md").read_text()
    assert (ROOT / "LICENSE").read_text().startswith("MIT License")
    assert "MIT License" in notices
    # Modular's own source in llm-ctx/ keeps its licence and its text
    assert "Apache License v2.0 with LLVM" in notices
    assert "LLVM Exceptions" in (ROOT / "llm-ctx" / "LICENSE").read_text()
    assert "Modular MAX License" in notices
    for lib in (
        "libKGENCompilerRTShared",
        "libAsyncRTMojoBindings",
        "libMSupportGlobals",
        "libAsyncRTRuntimeGlobals",
    ):
        assert lib in notices
    assert "PyPI Distribution Gate" in notices


def test_publish_workflow_is_manual_dispatch_only_and_uses_build_wheel():
    text = (ROOT / ".github" / "workflows" / "publish.yml").read_text()
    assert "workflow_dispatch:" in text
    assert "\n  release:" not in text
    assert "confirm_modular_max_license" in text
    assert "ubuntu-22.04" in text
    assert "scripts/build_wheel.sh" in text
    assert "kernels_aot" not in text
    assert "manylinux_2_35_x86_64" in text
    assert "macosx_15_0_arm64" in text


def test_verify_wheel_passes_on_built_dist_wheel():
    whls = sorted((ROOT / "dist").glob("omxcore-1.0.0-py3-none-*.whl"))
    if not whls:
        pytest.skip("no built wheel in dist/; run scripts/build_wheel.sh")
    for whl in whls:
        r = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "verify_wheel.py"), str(whl)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r.returncode == 0, r.stdout + r.stderr
        assert "PASS:" in r.stdout


def test_mx_cli_and_mojoc_release_artifacts_work(tmp_path: Path):
    mx = ROOT / "build" / "mx"
    mojoc = ROOT / "build" / "omxcore.mojoc"
    if not mx.is_file() or not mojoc.is_file():
        pytest.skip("build/mx or build/omxcore.mojoc not built in this checkout")
    assert mojoc.stat().st_size > 100_000, "build/omxcore.mojoc unexpectedly small"
    r = subprocess.run(
        [str(mx), "sql", "--device", "cpu", "SELECT 21 * 2 AS ans"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "42" in r.stdout
