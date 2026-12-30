"""V1-006 packaging, licensing, wheel audit, and release-artifact checks for omxcore 1.0."""
from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import omxcore

ROOT = Path(__file__).resolve().parent.parent


def test_pyproject_metadata_is_zero_dependency_omxcore_v1():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    proj = data["project"]
    assert proj["name"] == "omxcore"
    assert proj["version"] == omxcore.__version__ and f"## [{omxcore.__version__}]" in (ROOT / "CHANGELOG.md").read_text()
    assert proj["dependencies"] == []
    assert proj["license"] == "MIT AND LicenseRef-Modular-MAX-License"      # the wheels carry Modular's libraries too
    assert set(proj["license-files"]) == {"LICENSE", "THIRD_PARTY_NOTICES.md", "licenses/*.txt"}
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
        "libLLVMSupport",
        "libMDriver",
        "libMDriverCompilation",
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
    # nothing is uploaded before the finished Mac wheel has answered queries on a GPU, on the oldest macOS we name and a newer one
    assert text.count("needs: [build-linux-wheel, build-macos-wheel, test-macos-wheel]") == 2
    assert "os: [macos-15, macos-26]" in text and "scripts/smoke_wheel.py\" --need-gpu" in text


def test_readme_links_work_on_pypi():
    """PyPI shows README.md on its own page, where a relative link leads nowhere."""
    text = (ROOT / "README.md").read_text()
    links = re.findall(r"\]\(([^)\s]+)\)", text)
    assert len(links) > 10 and [x for x in links if not x.startswith(("https://", "#"))] == []
    for path in re.findall(r"github\.com/abhisheksreesaila/omxcore/(?:blob|tree)/main/([^)#\s]+)", text):
        assert (ROOT / path).exists(), path


def test_licence_gate_passes_here_and_refuses_older_or_edited_terms():
    sys.path.insert(0, str(ROOT / "scripts"))
    from check_runtime_license import TEXT, problems

    lock, text = (ROOT / "pixi.lock").read_text(), TEXT.read_bytes()
    assert problems(lock, text, [text, text]) == []
    assert problems(lock.replace("mojo-compiler-1.3.0", "mojo-compiler-1.2.0"), text, [])
    assert problems(lock.replace("mojo-compiler-1.3.0", "mojo-compiler-1.3.0.dev1"), text, [])
    assert problems("", text, [])
    nightly = "\n- conda: https://conda.modular.com/max-nightly/osx-arm64/mojo-compiler-1.4.0.dev2026122705-0.conda"
    assert problems(lock + nightly, text, [])                     # one stray pin on one platform is enough
    assert problems(lock, text + b"x", [])
    assert problems(lock, text, [text, text.replace(b"royalty-free", b"paid")])
    flow = (ROOT / ".github" / "workflows" / "publish.yml").read_text()
    assert flow.count("python3 scripts/check_runtime_license.py") == 2


def test_verify_wheel_passes_on_built_dist_wheel():
    whls = sorted((ROOT / "dist").glob(f"omxcore-{omxcore.__version__}-py3-none-*.whl"))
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
