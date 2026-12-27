"""Fill the robotics pages of the docs site (docs/site/robotics*.html) from the files they show (W9).

Nothing on those pages is typed twice. Each page is hand-written prose with generated regions:

- `<pre class="code" data-src="PATH">...</pre>`: the whole file PATH (an example, a plugin, a recorded output), HTML-escaped,
  comments wrapped in `<span class="c">`. With `data-from="TEXT"` / `data-to="TEXT"`, the lines from the first one holding
  TEXT through the first later one holding the other (an excerpt of a tested file).
- `<!-- gen:c-api -->...<!-- /gen:c-api -->`: the C reference, every section of include/omxcore_robot.h in order, its
  declarations verbatim and its comments as prose, an anchor per function.
- `<!-- gen:planned -->...<!-- /gen:planned -->`: the C names docs/design/robot-api.md 2.3 marks `planned:` (not built yet).
- `<!-- gen:codes -->...<!-- /gen:codes -->`: the status codes: value and meaning from the header, the Python exception from
  robot/errors.py, and what to do (WHAT_TO_DO below, one entry a code; tests/test_site_robotics.py checks the keys).

    pixi run python scripts/build_robotics_docs.py          # rewrite the pages
    pixi run python scripts/build_robotics_docs.py --check  # exit 1 naming each page that is out of date (the test runs this)

The outputs under examples/robot/output/ are recorded runs; tests/test_robot_examples.py checks a fresh run against them
(`--record` there rewrites them).
"""
from __future__ import annotations

import html
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "docs" / "site"
HEADER = ROOT / "include" / "omxcore_robot.h"
CORE_HEADER = ROOT / "include" / "omxcore.h"
PAGES = [SITE / "start.html", *sorted(SITE.glob("robotics*.html"))]


def read_combined_header() -> str:
    """Read include/omxcore_robot.h with `#include "omxcore.h"` expanded inline."""
    text = HEADER.read_text()
    if CORE_HEADER.exists():
        text = text.replace('#include "omxcore.h"', CORE_HEADER.read_text())
    return text

# What a caller does about each code. One entry a status code the header defines (the test checks both ways).
WHAT_TO_DO = {
    "OMX_OK": "Nothing: the call worked.",
    "OMX_E_ARG": "Fix the argument the message names (a range, a buffer size, an episode or camera the dataset lacks, SQL the "
                 "engine refuses). Retrying the same call fails the same way.",
    "OMX_E_HANDLE": "A NULL handle in C, a closed object in Python: open it again, and free each handle exactly once.",
    "OMX_E_STATE": "Do the missing step first: build the index (omx_vec_build), attach one (ds.use_index / ds.embed), or record "
                   "the embedder before adding rows.",
    "OMX_E_NO_GPU": "Ask for the CPU (device \"cpu\"), or decode with a CPU decoder plugin (plugins/dav1d) on a machine "
                    "without NVDEC.",
    "OMX_E_IO": "Check the path: missing, unreadable, or a Hugging Face repo id not in the cache (download it once from Python "
                "or with huggingface-cli; C and mx never download).",
    "OMX_E_FORMAT": "The file or dataset is malformed, truncated or inconsistent (or a path in it points outside its folder): "
                    "the message names the file, table or column. Re-download or regenerate it.",
    "OMX_E_UNSUPPORTED": "Valid input the engine does not handle yet (H.264 video, LeRobot before v3, exporting another reader's "
                         "data): see the planned list below.",
    "OMX_E_FAILED": "The engine raised past its checks: the message says why. Report it with the message if it is not your "
                    "input.",
    "OMX_E_BUDGET": "Ask for fewer frames a call (omx_last_error_budget / BudgetError.max_frames says how many fit), or raise "
                    "the GPU budget.",
    "OMX_E_MISMATCH": "Search or add with the model the index records (omx_index_embedder), or build a new index for the new "
                      "model.",
    "OMX_E_PLUGIN": "Build or install the plugin (bash plugins/<name>/build.sh), check the registry's refusals "
                    "(mx robot plugins), or fix the contract the message names.",
}


def esc(s: str) -> str:
    return html.escape(s, quote=False)


# ---- code blocks ------------------------------------------------------------------------------------------------------

def highlight(text: str, lang: str) -> str:
    """Escape `text` and wrap its comments in <span class="c"> (C: /* */ and //; Python and shell: # to the end of the line,
    outside quotes). Removing the tags and unescaping gives `text` back exactly."""
    out, i, n = [], 0, len(text)
    quote = None
    while i < n:
        ch = text[i]
        if quote:
            if ch == "\\" and i + 1 < n:
                out.append(esc(text[i:i + 2])); i += 2; continue
            if ch == quote or ch == "\n":
                quote = None
            out.append(esc(ch)); i += 1; continue
        if lang == "c" and text.startswith("/*", i):
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append(f'<span class="c">{esc(text[i:j])}</span>'); i = j; continue
        if lang == "c" and text.startswith("//", i):
            j = text.find("\n", i); j = n if j < 0 else j
            out.append(f'<span class="c">{esc(text[i:j])}</span>'); i = j; continue
        if lang in ("py", "sh") and ch == "#" and not (lang == "sh" and i > 0 and text[i - 1] in "$\\{"):
            j = text.find("\n", i); j = n if j < 0 else j
            out.append(f'<span class="c">{esc(text[i:j])}</span>'); i = j; continue
        if ch in "\"'" and not (lang == "c" and ch == "'" and False):
            quote = ch
        out.append(esc(ch)); i += 1
    return "".join(out)


def lang_of(path: str) -> str:
    suffix = Path(path).suffix
    return {".c": "c", ".h": "c", ".py": "py", ".sh": "sh", ".toml": "sh"}.get(suffix, "txt")


def excerpt(text: str, start: str | None, end: str | None) -> str:
    """The lines from the first holding `start` through the first later one holding `end` (whole file when both are None)."""
    if start is None and end is None:
        return text
    lines = text.splitlines(keepends=True)
    a = next((i for i, ln in enumerate(lines) if start is None or start in ln), None)
    if a is None:
        raise SystemExit(f"excerpt start {start!r} not found")
    b = next((i for i in range(a, len(lines)) if end is None or end in lines[i]), None)
    if b is None:
        raise SystemExit(f"excerpt end {end!r} not found after {start!r}")
    return "".join(lines[a:b + 1])


PRE = re.compile(r'(<pre class="code[^"]*"(?P<attrs>(?:[^>"]|"[^"]*")*)>)(?P<body>.*?)(</pre>)', re.S)   # a quoted value may hold ">"
ATTR = re.compile(r'data-(src|from|to)="([^"]*)"')


def source_of(attrs: str) -> tuple[str, str | None, str | None]:
    a = {k: html.unescape(v) for k, v in ATTR.findall(attrs)}
    if "src" not in a:
        raise SystemExit(f"a <pre class=\"code\"> without data-src: {attrs}")
    return a["src"], a.get("from"), a.get("to")


def fill_code(page: str) -> str:
    def one(m):
        src, start, end = source_of(m.group("attrs"))
        path = ROOT / src
        if not path.is_file():
            raise SystemExit(f"data-src names a missing file: {src}")
        text = excerpt(path.read_text(), start, end)
        body = highlight(text, lang_of(src) if "/output/" not in src else "txt")
        return m.group(1) + body + m.group(4)
    return PRE.sub(one, page)


# ---- the header -------------------------------------------------------------------------------------------------------

FUNC = re.compile(r"\b(omx_[a-z0-9_]+)\s*\(")
DECL_START = re.compile(r"^(?:const\s+)?(?:struct\s+)?[A-Za-z_][\w ]*?[\s*]+\**(omx_[a-z0-9_]+)\s*\(")


def header_functions(text: str) -> list[str]:
    """Every function the header declares (a prototype at the start of a line: `type omx_name(`), in order."""
    out = []
    for ln in text.splitlines():
        m = DECL_START.match(ln)
        if m and not ln.lstrip().startswith(("#", "/*", "*")):
            out.append(m.group(1))
    return out


def header_codes(text: str) -> list[tuple[str, int, str]]:
    """(name, value, meaning) of every status code: `#define OMX_OK 0` and the `OMX_E_*` defines with their comments."""
    out = []
    for m in re.finditer(r"^#define\s+(OMX_OK|OMX_E_[A-Z_]+)\s+(-?\d+)\s*(?:/\*\s*(.*?)\s*\*/)?\s*$", text, re.M):
        out.append((m.group(1), int(m.group(2)), m.group(3) or "success"))
    return out


def sections(text: str) -> list[tuple[str, str]]:
    """(title, body) of the header: the preamble ("Conventions") then each `/* ---- title ---- */` section to the next."""
    lines = text.splitlines(keepends=True)
    marks = [i for i, ln in enumerate(lines) if ln.startswith("/* ----")]
    out = [("Conventions", "".join(lines[:marks[0]]))]
    for k, i in enumerate(marks):
        j = marks[k + 1] if k + 1 < len(marks) else len(lines)
        out.append((section_title(lines[i]), "".join(lines[i:j])))
    return out


def section_title(line: str) -> str:
    """The title of a `/* ---- title ---- */` line: up to the ruler, the comment's end, a "(N bytes)" or the first sentence's end,
    without the ticket that added it."""
    t = line.strip()[len("/* ----"):]
    t = re.split(r"-{3,}|\*/", t)[0]
    t = re.split(r"\s\(\d+ bytes\)|\.\s", t)[0]
    return strip_tickets(t).strip().rstrip(".") or "section"


TICKET = r"F-\d{3}[a-z]?"


def strip_tickets(t: str) -> str:
    """Prose without the header's ticket numbers ("(F-238)", ", F-239:", "ABI 2 (F-234):"): they are the project's history, not
    something a reader of the reference can look up. The declarations keep them (they are the header verbatim)."""
    t = re.sub(rf"saved before {TICKET}", "saved by an older build", t)
    t = re.sub(rf"\s*\({TICKET}\)", "", t)                     # " (F-238)"
    t = re.sub(rf"\(({TICKET})[;,:]\s*", "(", t)                # "(F-238; ..." / "(F-238: ..."
    t = re.sub(rf"[,;]\s*{TICKET}(?=[:;,)])", "", t)             # ", F-239: sample" / "plugin, F-240)"
    t = re.sub(rf"\b{TICKET}:\s*", "", t)                       # "F-237: the plugin's name"
    t = re.sub(rf"\s*\b{TICKET}\b", "", t)
    return re.sub(r"\(\s*\)", "", t)


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def chunks(body: str) -> list[str]:
    """A section split at blank lines that are outside any comment or brace (each chunk: a comment, declarations, or both)."""
    out, cur, depth, in_comment = [], [], 0, False
    for ln in body.splitlines(keepends=True):
        if not ln.strip() and depth == 0 and not in_comment:
            if cur:
                out.append("".join(cur)); cur = []
            continue
        cur.append(ln)
        code = re.sub(r"/\*.*?\*/", "", ln)
        if in_comment:
            if "*/" in ln:
                in_comment = False
                code = ln.split("*/", 1)[1]
            else:
                continue
        if "/*" in code and "*/" not in code.split("/*", 1)[1]:
            in_comment = True
            code = code.split("/*", 1)[0]
        depth += code.count("{") - code.count("}")
    if cur:
        out.append("".join(cur))
    return out


def leading_comment(chunk: str) -> tuple[str | None, str]:
    """(the block comment a chunk opens with, when it ends a line and is a whole comment, else None; the rest of the chunk).
    The comment is the documentation of what follows it, set as prose above the declarations."""
    s = chunk.lstrip("\n")
    if not s.startswith("/*"):
        return None, chunk
    end = s.find("*/")
    if end < 0:
        return None, chunk
    nl = s.find("\n", end)
    if s[end + 2:nl if nl >= 0 else len(s)].strip():
        return None, chunk                         # code after the comment on its line: keep the chunk whole
    return s[:end + 2], (s[nl + 1:] if nl >= 0 else "")


def comment_only(chunk: str) -> str | None:
    """The text of a chunk that is one block comment and nothing else, else None."""
    s = chunk.strip()
    if not (s.startswith("/*") and s.endswith("*/") and s.count("*/") == 1):
        return None
    return s


def prose(comment: str) -> str:
    """A block comment as HTML paragraphs: ` * ` stripped, lines joined, `- ` / `N. ` lines as list items, and a run of
    lines aligned in columns (three spaces inside the text) kept as written."""
    body = strip_tickets(comment.strip()[2:-2])
    lines = [re.sub(r"^\s*\* ?", "", ln) if ln.lstrip().startswith("*") else ln for ln in body.splitlines()]
    while lines and not lines[0].strip():
        lines.pop(0)
    if lines and lines[0].lstrip().startswith("---- "):
        lines[0] = lines[0].lstrip()     # a section's title line: the title is the heading, the rest stays
        rest = re.sub(r"-{3,}", "", lines[0][len("---- "):]).strip()
        title = section_title("/* ---- " + lines[0][len("---- "):])
        lines[0] = rest[len(title):].lstrip(" .") if rest.startswith(title) else rest
    paras, cur = [], []
    for ln in lines + [""]:
        if not ln.strip():
            if cur:
                paras.append(cur); cur = []
        else:
            cur.append(ln)
    aligned = lambda ln: re.search(r"\S {3,}\S", ln) is not None
    split = []                               # only a run of lines aligned in columns stays as written; prose around it wraps
    for p in paras:
        if not any(aligned(ln) for ln in p):
            split.append(p); continue
        runs, cur, cur_al = [], [], None
        for ln in p:
            a = aligned(ln) or (cur_al and ln.startswith(" "))      # an indented continuation stays with its table row
            if cur and a != cur_al:
                runs.append((cur_al, cur)); cur = []
            cur.append(ln); cur_al = a
        runs.append((cur_al, cur))
        split.extend(("pre", r) if al else r for al, r in runs)
    out = []
    for p in split:
        if isinstance(p, tuple):
            out.append(f'<pre class="hdoc">{esc(chr(10).join(p[1]))}</pre>')
            continue
        items, cur = [], []
        for ln in p:
            if re.match(r"^\s*(- |\d+\. )", ln) and cur:
                items.append(cur); cur = []
            cur.append(ln.strip())
        items.append(cur)
        texts = [" ".join(it) for it in items]
        if len(texts) > 1 and all(re.match(r"^(- |\d+\. )", t) for t in texts[1:]):
            head = texts[0]
            lis = texts[1:] if re.match(r"^(- |\d+\. )", head) is None else texts
            lead = "" if lis is texts else f"<p>{code_words(head)}</p>"
            out.append(lead + "<ul>" + "".join(f"<li>{code_words(re.sub(r'^(- |\d+\. )', '', t))}</li>" for t in lis) + "</ul>")
        else:
            out.append("".join(f"<p>{code_words(t)}</p>" for t in texts))
    return "\n".join(out)


def code_words(t: str, base: str = "") -> str:
    """Escape prose and set the header's names (omx_*, OMX_*) in <code>; a function the header declares links to its entry in
    the C reference (`base`: "" on that page, "robotics-c-api.html" elsewhere)."""
    t = esc(t)
    urls = []
    def keep_url(m):                         # a URL becomes a link, kept out of the name rules below
        urls.append(m.group(0)); return f"\x00{len(urls) - 1}\x00"
    t = re.sub(r"https?://[^\s<>\"]*[^\s<>\".,;:)]", keep_url, t)
    # a shell command in the prose ("Linking: cc app.c -I include ..."): code, up to the sentence's end
    t = re.sub(r"(?<![\w-])cc\s.*?(?=\.\s+[A-Z]|\.?$)", lambda m: f"<code>{m.group(0)}</code>", t)
    funcs = set(header_functions(HEADER.read_text()))
    t = re.sub(r"\b(omx_[a-z0-9_]+)\b(?=\()",
               lambda m: f'<a href="{base}#{m.group(1)}"><code>{m.group(1)}</code></a>' if m.group(1) in funcs
               else f"<code>{m.group(1)}</code>", t)
    t = re.sub(r"(?<![#\w>])\b(OMX_[A-Z0-9_]+)\b", r"<code>\1</code>", t)
    return re.sub(r"\x00(\d+)\x00", lambda m: f'<a href="{urls[int(m.group(1))]}">{urls[int(m.group(1))]}</a>', t)


def c_reference(text: str) -> str:
    secs = sections(text)
    funcs = header_functions(text)
    by_sec = []
    for title, body in secs:
        by_sec.append((title, [f for f in header_functions(body)]))
    toc = "".join(
        f'<details class="toc"><summary><a href="#h-{slug(t)}">{esc(t)}</a> <span class="label">{len(fs)}</span></summary>'
        f'<p class="mono">{" ".join(f"<a href=\"#{f}\">{f}</a>" for f in fs)}</p></details>'
        for t, fs in by_sec if fs)
    parts = [f'<p class="note">{len(funcs)} functions and {len(header_codes(text))} status codes in '
             f'<code>include/omxcore_robot.h</code>, ABI {abi(text)}, section by section; every line of the header is here.</p>',
             f'<div class="toc-list">{toc}</div>']
    for title, body in secs:
        parts.append(f'<section class="hsec" id="h-{slug(title)}"><h2>{esc(title)}</h2>')
        for ch in chunks(body):
            lead, ch = leading_comment(ch)
            ids = [f for f in dict.fromkeys(header_functions(ch))]
            parts.append("".join(f'<span class="anchor" id="{f}"></span>' for f in ids))
            if lead is not None:
                parts.append(f'<div class="hprose">{prose(lead)}</div>')
            if not ch.strip():
                continue
            parts.append(f'<pre class="decl" data-header>{highlight(ch, "c")}</pre>')
        parts.append("</section>")
    return "\n".join(parts)


def abi(text: str) -> str:
    m = re.search(r"#define OMX_ROBOT_ABI_VERSION (\d+)", text)
    return m.group(1) if m else "?"


def python_exceptions() -> dict[str, str]:
    """status name -> "ArgError (ValueError)": the class of robot/errors.py made directly from OmxError whose docstring opens
    with that code, and the builtins it also is."""
    src = (ROOT / "python" / "omxcore" / "robot" / "errors.py").read_text()
    out = {}
    for m in re.finditer(r'^class (\w+)\(OmxError, _core\.\1, ([\w, ]+)\):\s*\n\s*"""(OMX_E_[A-Z_]+):', src, re.M):
        out.setdefault(m.group(3), f"{m.group(1)} ({m.group(2)})")
    return out


def codes_table(text: str) -> str:
    py = python_exceptions()
    rows = []
    for name, value, meaning in header_codes(text):
        rows.append(f'<tr id="{name}"><td class="mono">{name}</td><td class="r">{value}</td><td class="mono">{esc(py.get(name, "") or "")}</td>'
                    f"<td>{code_words(strip_tickets(meaning), 'robotics-c-api.html')}</td><td>{code_words(WHAT_TO_DO.get(name, ''), 'robotics-c-api.html')}</td></tr>")
    return ('<div class="tablewrap"><table class="tbl codes"><tr><th>code</th><th class="r">value</th><th>Python</th>'
            "<th>meaning (the header)</th><th>what to do</th></tr>" + "".join(rows) + "</table></div>")


def planned_list() -> str:
    """The C names docs/design/robot-api.md 2.3 marks `planned:` (designed, not in the header yet), row by row, read the way
    scripts/check_robot_surface.py reads them (which fails once one lands in the header)."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import check_robot_surface as surface
    items = []
    for r in surface.table_rows(surface.DESIGN.read_text()):
        _, planned = surface.c_names(r["c"])
        if planned:
            items.append(f"<li><b>{esc(r['verb'])}</b>: " + ", ".join(f"<code>{esc(n)}</code>" for n in planned) + "</li>")
    return '<ul class="planned">' + "".join(items) + "</ul>"


def fill_regions(page: str, text: str) -> str:
    gens = {"c-api": lambda: c_reference(text), "codes": lambda: codes_table(text), "planned": planned_list}
    for name, make in gens.items():
        pat = re.compile(rf"(<!-- gen:{name} -->)(.*?)(<!-- /gen:{name} -->)", re.S)
        page = pat.sub(lambda m: m.group(1) + "\n" + make() + "\n" + m.group(3), page)
    return page


def build(page: str) -> str:
    return fill_regions(fill_code(page), read_combined_header())


def main(argv: list[str]) -> int:
    check = "--check" in argv
    stale = []
    for p in PAGES:
        old = p.read_text()
        new = build(old)
        if new != old:
            stale.append(p)
            if not check:
                p.write_text(new)
    if check and stale:
        print("out of date (run: pixi run python scripts/build_robotics_docs.py): " + ", ".join(str(p.relative_to(ROOT)) for p in stale))
        return 1
    if not check:
        print(f"{len(stale)} of {len(PAGES)} robotics pages rewritten")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
