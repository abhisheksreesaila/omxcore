"""Build notebooks/<name>.ipynb from notebooks/src/<name>.py.

    python scripts/build_notebooks.py            # write them, without outputs
    python scripts/build_notebooks.py --check    # exit 1 if a notebook's cells differ from its source (the test runs this)

A source is plain Python: `# %% [markdown]` starts a text cell (its lines are comments), `# %%` a code cell. `#! ` in a code cell is a
notebook-only line (`#! %pip install omxcore`). The outputs saved in an .ipynb come from a run on Colab (scripts/colab_notebook.sh) and
are kept as long as the cells stay the same.
"""
import re
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parent.parent / "notebooks"
COLAB = "https://colab.research.google.com/github/abhisheksreesaila/omxcore/blob/main/notebooks/"


def cells(src: str, name: str):
    out = []
    for part in re.split(r"^# %%", src, flags=re.M)[1:]:
        head, _, body = part.partition("\n")
        if "[markdown]" in head:
            text = "\n".join(re.sub(r"^# ?", "", line) for line in body.strip().splitlines())
            out.append(nbformat.v4.new_markdown_cell(text.replace("COLAB_BUTTON", f"[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)]({COLAB}{name}.ipynb)")))
        else:
            out.append(nbformat.v4.new_code_cell(re.sub(r"^#! ", "", body.strip(), flags=re.M)))
    for i, c in enumerate(out):
        c["id"] = f"{name[:2]}-{i:02}"
    return out


def build(src: Path):
    nb = nbformat.v4.new_notebook(cells=cells(src.read_text(), src.stem))
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"},
                   "colab": {"provenance": []}, **({"accelerator": "GPU"} if "gpu" in src.stem else {})}
    return nb


def same_cells(a, b) -> bool:
    return [(c.cell_type, c.source) for c in a.cells] == [(c.cell_type, c.source) for c in b.cells]


def main() -> int:
    stale = []
    for src in sorted((ROOT / "src").glob("*.py")):
        out, nb = ROOT / f"{src.stem}.ipynb", build(src)
        if out.exists() and same_cells(nbformat.read(out, 4), nb):
            continue
        stale.append(out.name)
        if "--check" not in sys.argv:
            nbformat.write(nb, out)
            print("wrote", out.name)
    if "--check" in sys.argv and stale:
        print("out of date:", *stale)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
