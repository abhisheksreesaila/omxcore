#!/usr/bin/env bash
# Run a lesson on a fresh Colab machine with the omxcore that PyPI serves, and save its outputs into notebooks/<name>.ipynb.
# Usage:  scripts/colab_notebook.sh 01_start_here [GPU]        GPU: T4, L4 ...; left out, a CPU machine. The machine is always stopped.
# WHEEL=path/omxcore-...whl tries a build that is not on PyPI yet; that run goes to ~/.cache/omxcore-learn/<name>.trial-<GPU>.ipynb, never into the lesson.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"; name="$1"; gpu="${2:-}"; s="lesson-${name%%_*}-$$"
[[ "$name" =~ ^[0-9a-z_]+$ && -f "$root/notebooks/$name.ipynb" ]] || { echo "no notebook $name"; exit 2; }
[[ -z "${WHEEL:-}" || -f "$WHEEL" ]] || { echo "no wheel $WHEEL"; exit 2; }
(cd "$root" && pixi run python scripts/build_notebooks.py --check)      # never run an old copy of the lesson
mkdir -p "$HOME/.cache/omxcore-learn"; tmp="$(mktemp -d "$HOME/.cache/omxcore-learn/run.XXXXXX")"
trap 'timeout 60 colab stop -s "$s" 2>&1 | tail -1 || true; rm -r "$tmp"' EXIT
timeout 240 colab new -s "$s" ${gpu:+--gpu "$gpu"} | tee "$tmp/new"
grep -q READY "$tmp/new" || { echo "no machine"; exit 1; }
timeout 60 colab upload -s "$s" "$root/notebooks/$name.ipynb" "/content/$name.ipynb"
wheel="${WHEEL:+$(basename "$WHEEL")}"; [[ -z "$wheel" ]] || timeout 120 colab upload -s "$s" "$WHEEL" "/content/$wheel"
cat > "$tmp/run.py" <<PY
import re, subprocess, time
if "$wheel":                                             # the lesson's install line then takes this file
    lesson = open("/content/$name.ipynb").read()
    changed = re.sub(r'(%pip install -q )(omxcore\\b|\\\\"omxcore[^"]*")', r"\\1/content/$wheel", lesson)
    assert changed != lesson, "no install line found"
    open("/content/$name.ipynb", "w").write(changed)
t = time.time()
r = subprocess.run(["jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace", "--ExecutePreprocessor.timeout=300", "$name.ipynb"], cwd="/content", capture_output=True, text=True)
print(r.stderr[-3000:] if r.returncode else ""); print("LESSON", "OK" if r.returncode == 0 else "FAILED", round(time.time() - t), "seconds")
PY
timeout 500 colab exec -s "$s" --timeout 0 -f "$tmp/run.py" | tee "$tmp/log"
grep -q "LESSON OK" "$tmp/log"
timeout 60 colab download -s "$s" "/content/$name.ipynb" "$tmp/out.ipynb"
if [[ -n "$wheel" ]]; then out="$HOME/.cache/omxcore-learn/$name.trial-${gpu:-cpu}.ipynb"; else out="$root/notebooks/$name.ipynb"; fi
cp "$tmp/out.ipynb" "$out"; echo "saved $out"
