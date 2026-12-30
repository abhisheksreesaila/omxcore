#!/usr/bin/env bash
# Run a lesson on a fresh Colab machine with the omxcore that PyPI serves, and save its outputs into notebooks/<name>.ipynb.
# Usage:  scripts/colab_notebook.sh 01_start_here [GPU]        GPU: T4, L4 ...; left out, a CPU machine. The machine is always stopped.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"; name="$1"; gpu="${2:-}"; s="lesson-${name%%_*}-$$"
[[ "$name" =~ ^[0-9a-z_]+$ && -f "$root/notebooks/$name.ipynb" ]] || { echo "no notebook $name"; exit 2; }
(cd "$root" && pixi run python scripts/build_notebooks.py --check)      # never run an old copy of the lesson
mkdir -p "$HOME/.cache/omxcore-learn"; tmp="$(mktemp -d "$HOME/.cache/omxcore-learn/run.XXXXXX")"
trap 'timeout 60 colab stop -s "$s" 2>&1 | tail -1 || true; rm -r "$tmp"' EXIT
timeout 240 colab new -s "$s" ${gpu:+--gpu "$gpu"} | tee "$tmp/new"
grep -q READY "$tmp/new" || { echo "no machine"; exit 1; }
timeout 60 colab upload -s "$s" "$root/notebooks/$name.ipynb" "/content/$name.ipynb"
cat > "$tmp/run.py" <<PY
import subprocess, time
t = time.time()
r = subprocess.run(["jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace", "--ExecutePreprocessor.timeout=300", "$name.ipynb"], cwd="/content", capture_output=True, text=True)
print(r.stderr[-3000:] if r.returncode else ""); print("LESSON", "OK" if r.returncode == 0 else "FAILED", round(time.time() - t), "seconds")
PY
timeout 500 colab exec -s "$s" --timeout 0 -f "$tmp/run.py" | tee "$tmp/log"
grep -q "LESSON OK" "$tmp/log"
timeout 60 colab download -s "$s" "/content/$name.ipynb" "$tmp/out.ipynb"
cp "$tmp/out.ipynb" "$root/notebooks/$name.ipynb"
