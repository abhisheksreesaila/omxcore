"""W9: the robotics section of the docs site (docs/site/robotics*.html).

- every page exists, is reached from the site's nav (robotics.html) and the front page, and every page links every other;
- every code block is a tested file: a `<pre class="code" data-src=...>` shows that file (or a run of its lines) exactly, and
  each source is one a named test builds or runs; the recorded outputs are the ones tests/test_robot_examples.py checks;
- the pages are what scripts/build_robotics_docs.py makes from those files and the header (`--check`);
- the C reference holds every function and status code of include/omxcore_robot.h and nothing else, its declarations verbatim;
- no internal link is broken, anchors included; the Reading-mode fonts are self-hosted;
- every page fits a 375 px and a 360 px phone without horizontal scrolling (headless chromium in a phone-wide iframe, skipped
  without it); prose names no tickets; the quick start's line count and mx robot's error output are as the pages say.
"""
import html
import os
import re
import shutil
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "docs" / "site"
NAMES = ["robotics.html", "robotics-quickstart.html", "robotics-plugins.html", "robotics-c-api.html", "robotics-limits.html"]
PAGES = [SITE / n for n in NAMES]
SHOWS_CODE = [SITE / "start.html", *PAGES]            # held to the same rule: every block is a tested file, every link resolves

# every file a page may show, and the test that builds or runs it (that test must name it)
TESTED = {
    "examples/start/install.sh": "tests/test_start_examples.py",
    "examples/start/install_robot.sh": "tests/test_start_examples.py",
    "examples/start/first_query.py": "tests/test_start_examples.py",
    "examples/start/output/first_query.py.txt": "tests/test_start_examples.py",
    "examples/start/agent_prompt.txt": "tests/test_start_examples.py",
    "examples/robot/first_run.py": "tests/test_start_examples.py",
    "examples/robot/output/first_run.py.txt": "tests/test_start_examples.py",
    "examples/robot/quickstart.py": "tests/test_robot_examples.py",
    "examples/robot/quickstart.c": "tests/test_robot_examples.py",
    "examples/robot/quickstart.sh": "tests/test_robot_examples.py",
    "examples/robot/sql.py": "tests/test_robot_examples.py",
    "examples/robot/sql.sh": "tests/test_robot_examples.py",
    "examples/robot/output/quickstart.py.txt": "tests/test_robot_examples.py",
    "examples/robot/output/quickstart.c.txt": "tests/test_robot_examples.py",
    "examples/robot/output/quickstart.sh.txt": "tests/test_robot_examples.py",
    "examples/robot/output/sql.py.txt": "tests/test_robot_examples.py",
    "examples/robot/output/sql.sh.txt": "tests/test_robot_examples.py",
    "include/omxcore_robot.h": "tests/test_robot_capi.py",
    "plugins/meancolor/meancolor.c": "tests/test_robot_embed.py",
    "plugins/meancolor/build.sh": "tests/test_robot_embed.py",
    "plugins/dav1d/dav1d_plugin.c": "tests/test_robot_decoders.py",
    "plugins/aloha_hdf5/omx_aloha_hdf5/__init__.py": "tests/test_robot_aloha_hdf5.py",
    "plugins/aloha_hdf5/pyproject.toml": "tests/test_site_robotics.py",   # its entry point: test_the_shown_entry_point_loads
    "tests/test_robot_embed.py": "tests/test_robot_embed.py",
    "tests/test_robot_aloha_hdf5.py": "tests/test_robot_aloha_hdf5.py",
}


class _Page(HTMLParser):
    """Links, ids, and every <pre> (its attributes and its text with the tags removed)."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.links, self.ids, self.pres = [], set(), []
        self._pre = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if a.get("id"):
            self.ids.add(a["id"])
        if tag == "a" and a.get("href"):
            self.links.append(a["href"])
        if tag in ("link", "script", "img") and (a.get("href") or a.get("src")):
            self.links.append(a.get("href") or a.get("src"))
        if tag == "pre":
            self._pre = (a, [])

    def handle_endtag(self, tag):
        if tag == "pre" and self._pre:
            self.pres.append((self._pre[0], "".join(self._pre[1])))
            self._pre = None

    def handle_data(self, data):
        if self._pre:
            self._pre[1].append(data)


def parse(path: Path) -> _Page:
    p = _Page()
    p.feed(path.read_text())
    return p


def _lines_run(text: str, part: str) -> bool:
    """`part` is a run of whole lines of `text`."""
    lines, want = text.splitlines(keepends=True), part.splitlines(keepends=True)
    return any(lines[i:i + len(want)] == want for i in range(len(lines) - len(want) + 1))


def test_every_page_exists_and_is_linked():
    for p in PAGES:
        assert p.is_file(), p.name
    js = (ROOT / "scripts" / "site_shell.py").read_text()
    assert '["robotics.html", "Robotics"' in js, "the nav lists the section"
    assert '"robotics.html"' in (SITE / "index.html").read_text() and (SITE / "img" / "robotics.png").is_file()
    for p in PAGES:
        links = {h.split("#")[0] for h in parse(p).links}
        assert set(NAMES) - {p.name} <= links, f"{p.name} does not link {sorted(set(NAMES) - {p.name} - links)}"


@pytest.mark.parametrize("page", SHOWS_CODE, ids=lambda p: p.name)
def test_internal_links_and_anchors_resolve(page):
    for href in parse(page).links:
        if re.match(r"^(https?:|mailto:|data:)", href):
            continue
        path, _, frag = href.partition("#")
        target = page if not path else ((ROOT if path.startswith("visualize/") else page.parent) / path).resolve()   # pages.yml copies visualize/ in
        assert target.exists(), f"{page.name} links to missing {href}"
        if frag and target.suffix == ".html":
            assert frag in parse(target).ids, f"{page.name} links to {href}: no id {frag!r} there"


@pytest.mark.parametrize("page", SHOWS_CODE, ids=lambda p: p.name)
def test_every_code_block_is_a_tested_file(page):
    pres = parse(page).pres
    assert pres or page.name == "robotics-limits.html", page.name
    for attrs, text in pres:
        cls = set((attrs.get("class") or "").split())
        if "code" in cls:
            src = attrs.get("data-src")
            assert src, f"{page.name}: a code block names no source file"
            assert src in TESTED, f"{page.name}: {src} is not a file a test builds or runs (add it to TESTED with that test)"
            test = ROOT / TESTED[src]
            names = {Path(src).name.split(".")[0], Path(src).parent.name}
            assert test.is_file() and any(n in test.read_text() for n in names), f"{TESTED[src]} does not name {src}"
            body = (ROOT / src).read_text()
            if "data-from" in attrs or "data-to" in attrs:
                assert text.strip() and _lines_run(body, text), f"{page.name}: the block from {src} is not a run of its lines"
            else:
                assert text == body, f"{page.name}: the block showing {src} is not that file (run scripts/build_robotics_docs.py)"
        elif cls & {"decl", "hdoc"}:
            assert page.name == "robotics-c-api.html", f"{page.name}: header text outside the C reference"
        elif "tree" in cls:
            assert page.name == "robotics.html"
        else:
            raise AssertionError(f"{page.name}: a <pre> that is neither a tested file nor generated: {attrs}")


def test_the_dataset_tree_names_real_files():
    """The folder drawing on the concepts page names files a cached LeRobot v3 dataset has (skipped without one)."""
    snaps = sorted(Path.home().glob(".cache/huggingface/hub/datasets--lerobot--svla_so100_pickplace/snapshots/*"))
    if not snaps:
        pytest.skip("lerobot/svla_so100_pickplace is not in the Hugging Face cache")
    tree = next(t for a, t in parse(SITE / "robotics.html").pres if "tree" in (a.get("class") or ""))
    for line in tree.splitlines():
        assert (snaps[-1] / line.split()[0]).exists(), line


def test_pages_are_up_to_date_with_their_sources():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_robotics_docs.py"), "--check"], capture_output=True,
                       text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr


def _header():
    sys.path.insert(0, str(ROOT / "scripts"))
    import check_robot_surface as surface                      # the surface check's own reading of the header
    import build_robotics_docs as gen
    text = gen.read_combined_header()
    funcs, types = surface.header_names(text)
    funcs -= types                                              # omx_status: a typedef the surface check also lists
    codes = dict(re.findall(r"^#define\s+(OMX_OK|OMX_E_[A-Z_]+)\s+(-?\d+)", text, re.M))
    return text, funcs, codes


def test_c_reference_matches_the_header():
    text, funcs, codes = _header()
    page = parse(SITE / "robotics-c-api.html")
    anchored = {i for i in page.ids if i.startswith("omx_")}
    assert anchored == funcs, f"on the page, not in the header: {sorted(anchored - funcs)}; missing: {sorted(funcs - anchored)}"
    decls = [t for a, t in page.pres if "decl" in (a.get("class") or "")]
    for d in decls:
        assert d in text, f"a declaration on the page is not the header's text:\n{d[:300]}"
    shown = "".join(decls)
    for f in funcs:
        assert re.search(rf"\b{f}\s*\(", shown), f"{f}'s declaration is not on the page"
    m = re.search(r"(\d+) functions and (\d+) status codes", (SITE / "robotics-c-api.html").read_text())
    assert m and int(m.group(1)) == len(funcs) and int(m.group(2)) == len(codes)


def test_the_codes_table_matches_the_header_and_python():
    text, _, codes = _header()
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_robotics_docs as gen
    assert set(gen.WHAT_TO_DO) == set(codes), "one 'what to do' a status code, no more"
    page = (SITE / "robotics-limits.html").read_text()
    rows = dict(re.findall(r'<tr id="(OMX_[A-Z_]+)"><td class="mono">\1</td><td class="r">(-?\d+)</td>', page))
    assert rows == codes
    from omxcore.robot import errors
    for name, value in codes.items():
        if name == "OMX_OK":
            continue
        cls = errors.from_status(int(value), "x").__class__
        assert re.search(rf'<tr id="{name}">.*?<td class="mono">{cls.__name__} ', page), (name, cls.__name__)
    # every code the other pages name exists
    for p in PAGES:
        for code in set(re.findall(r"\bOMX_E_[A-Z_]+\b", p.read_text())) - {"OMX_E_UNKNOWN"}:
            assert code in codes, f"{p.name} names {code}, which the header does not define"


def test_the_shown_entry_point_loads():
    """plugins/aloha_hdf5/pyproject.toml's entry point (shown on the plugin page) names a factory that makes the reader."""
    text = (ROOT / "plugins" / "aloha_hdf5" / "pyproject.toml").read_text()
    m = re.search(r'^\[project\.entry-points\."omxcore\.plugins"\]\s*\n(\w+) = "([\w.]+):(\w+)"', text, re.M)
    assert m, "no omxcore.plugins entry point"
    sys.path.insert(0, str(ROOT / "plugins" / "aloha_hdf5"))
    mod = __import__(m.group(2))
    obj = getattr(mod, m.group(3))()
    assert (obj.kind, obj.name) == ("reader", m.group(1)) and "own_frames" in obj.caps


def test_reading_styles_load_after_the_site_and_fonts_are_self_hosted():
    """Type comes from paper-skin.css (its fonts are checked in test_docs_site.py); reading.css holds only the robotics pages' own parts."""
    css = (SITE / "reading" / "reading.css").read_text()
    assert "url(" not in css and "@font-face" not in css and "googleapis" not in css
    for p in PAGES:
        t = p.read_text()
        assert '"reading/reading.css"' in t and t.index('"site.css"') < t.index('"reading/reading.css"'), p.name
        assert "oq-paper" in re.search(r"<html[^>]*>", t).group(0), p.name


def _chromium():
    for name in ("chromium", "chromium-browser", "google-chrome"):
        if shutil.which(name):
            return shutil.which(name)
    return None


# Headless chromium will not make a window narrower than 500 px (a 375 px --window-size measured at 500), so the page is
# loaded in an iframe of the phone's width inside a wider host page; the probe in the page reports its own innerWidth and
# scrollWidth to the host, and the test checks the frame really was that wide.
_PROBE = ("<script>addEventListener('load', () => (document.fonts ? document.fonts.ready : Promise.resolve()).then(() => "
          "setTimeout(() => parent.postMessage('W=' + document.documentElement.scrollWidth + ' I=' + innerWidth, '*'), 300)));"
          "</script></body>")


def _measure(exe: str, page: Path, width: int, tmp_path: Path) -> tuple[int, int]:
    host = tmp_path / f"host-{width}.html"
    host.write_text(f'<!doctype html><html><body style="margin:0"><iframe src="{page.name}" style="border:0;width:{width}px;'
                    'height:800px"></iframe><script>addEventListener("message", e => { document.title = e.data; });'
                    "</script></body></html>")
    r = subprocess.run([exe, "--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars", "--window-size=1024,900",
                        "--virtual-time-budget=8000", "--dump-dom", host.as_uri()], capture_output=True, text=True, timeout=120)
    m = re.search(r"<title>W=(\d+) I=(\d+)</title>", r.stdout)
    if m is None:
        pytest.skip(f"chromium gave no measurement: {r.stderr[-300:]}")
    return int(m.group(1)), int(m.group(2))


@pytest.mark.parametrize("name", NAMES)
def test_fits_a_phone(name, tmp_path):
    """At 375 px and 360 px the page is no wider than the window (wide code scrolls inside its own block)."""
    exe = _chromium()
    if exe is None:
        pytest.skip("no chromium for a headless render")
    for entry in SITE.iterdir():                                   # the site beside a copy of the page that measures itself
        if entry.name != name:
            (tmp_path / entry.name).symlink_to(entry)
    (tmp_path / name).write_text((SITE / name).read_text().replace("</body>", _PROBE))
    for width in (375, 360):
        scroll, inner = _measure(exe, tmp_path / name, width, tmp_path)
        assert inner == width, f"the frame measured {inner} px, not {width} (the test is not measuring a phone)"
        assert scroll <= inner, f"{name} is {scroll} px wide in a {inner} px window"


def _text_outside_pre(page: Path) -> str:
    """The page's text with <pre> blocks, scripts and tags removed (what a reader reads as prose and headings)."""
    t = re.sub(r"<(pre|script|style)\b.*?</\1>", " ", page.read_text(), flags=re.S)
    return html.unescape(re.sub(r"<[^>]+>", " ", t))


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_no_ticket_numbers_in_prose(page):
    """Ticket numbers (F-238) are the project's history: headings and prose leave them out (the header's declarations, shown
    verbatim in <pre>, keep theirs)."""
    found = re.findall(r"\bF-\d{3}[a-z]?\b", _text_outside_pre(page))
    assert not found, f"{page.name} names tickets in its prose: {sorted(set(found))}"
    assert not re.search(r'id="h-[\w-]*-f-\d{3}', page.read_text()), f"{page.name}: an anchor named after a ticket"


def test_the_line_count_is_the_quick_starts():
    """'Eleven lines' (the quick start page's title, the concepts page) is the count of quickstart.py's lines from the open to
    the export."""
    lines = (ROOT / "examples" / "robot" / "quickstart.py").read_text().splitlines()
    a = next(i for i, ln in enumerate(lines) if ln.startswith("ds = robot.open("))
    b = next(i for i, ln in enumerate(lines) if "ds.export(" in ln)
    words = {11: "eleven"}
    n = b - a + 1
    assert n in words, f"the quick start is {n} lines: name the number on the pages and here"
    for name in ("robotics-quickstart.html", "robotics.html"):
        counts = re.findall(r"\b(\w+) lines\b", _text_outside_pre(SITE / name), flags=re.I)
        assert counts and all(c.lower() == words[n] for c in counts), (name, counts, n)


def test_the_pages_say_how_mx_robot_reports_errors():
    """The quick start and the limits page describe mx robot's errors the way build/mx behaves: one line on stderr and exit 1;
    with --json the error object on stdout and nothing on stderr; exit 2 for a usage error."""
    claim = ('An error is one line on stderr (mx robot: error: <message> (hint: …)) and exit 1; with --json it is '
             '{"error": {"code", "message", "hint"}} on stdout instead, and nothing on stderr. Exit 2 is a usage error')
    for name in ("robotics-quickstart.html", "robotics-limits.html"):
        text = re.sub(r"\s+", " ", _text_outside_pre(SITE / name)).replace(" )", ")").replace("( ", "(")
        text = re.sub(r" ([.;:,])", r"\1", text)
        assert claim in text, f"{name} does not describe mx robot's errors as it behaves"
    mx = ROOT / "build" / "mx"
    if not mx.is_file():
        pytest.skip("no build/mx (pixi run robot-quickstart-build)")
    import json
    missing = str(ROOT / "build" / "no-such-dataset")
    r = subprocess.run([str(mx), "robot", "describe", missing], capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and r.stdout == "" and len(r.stderr.strip().splitlines()) == 1, (r.returncode, r.stdout, r.stderr)
    assert r.stderr.startswith("mx robot: error: "), r.stderr
    r = subprocess.run([str(mx), "robot", "describe", missing, "--json"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and r.stderr == "", (r.returncode, r.stderr)
    assert set(json.loads(r.stdout)["error"]) == {"code", "message", "hint"}, r.stdout
    r = subprocess.run([str(mx), "robot", "no-such-verb"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 2, (r.returncode, r.stderr)
