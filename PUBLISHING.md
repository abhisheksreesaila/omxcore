# Publishing omxcore

Releases are built and uploaded by GitHub (`.github/workflows/publish.yml`), started by hand. No tokens: PyPI trusts the workflow.

## Once

On PyPI, **Account > Publishing > Add a new pending publisher**: project `omxcore`, owner `abhisheksreesaila`, repository `omxcore`, workflow
`publish.yml`, environment `pypi`. The same on TestPyPI with the environment `testpypi`. On GitHub, the environment `pypi` has the owner as its required
reviewer.

## Each release

1. The version in `pyproject.toml`, `omxcore.__version__` and `CHANGELOG.md` agree.
2. `pixi run test`, `pixi run mojo-test` and `pixi run bash scripts/check_mac_link.sh` pass, and native, apple-gpu and tests are green on GitHub.
3. Build only, for both platforms. Each wheel is checked (`scripts/verify_wheel.py`), then installed in an empty environment, where the first example must
   print what the site shows:
   ```sh
   gh workflow run publish.yml -f target=build-only
   ```
4. Try the Linux wheel on a machine with a GPU, and with `CUDA_VISIBLE_DEVICES=` (no GPU).
5. TestPyPI, then PyPI: (TestPyPI has no publisher for this project yet, 2026-12-31: until the owner adds one, only PyPI)
   ```sh
   gh workflow run publish.yml -f target=testpypi -f confirm_modular_max_license=true
   gh workflow run publish.yml -f target=pypi -f confirm_modular_max_license=true
   ```
6. In a new environment, `pip install omxcore` and run `examples/start/first_query.py`. Then tag: `git tag v<version>`, and a GitHub release with
   the changelog entry.
7. After the release has its two wheels: add them to `docs/site/wheels/index.html` with their sha256 (`tests/test_start_examples.py` is red from the version bump
   until then; 1.0.1 was left out), push `main`, then STABLE.md and the issue for the app.

A version can't be replaced on PyPI, only yanked: a mistake means a new version.

## The licence gate

The wheels carry Modular's runtime libraries. Mojo 1.3.0 / MAX 26.8.0 is the first release whose own terms (MAX License, 21 October 2026, section 1.2)
allow that in an application, with a copy of the terms. `scripts/check_runtime_license.py` fails when `pixi.lock` pins an older Mojo, when
our copy of the terms was edited, or, on the build machine, when a newer release ships different terms: then someone reads them first.
