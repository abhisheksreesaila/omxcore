"""The docs site in docs/site/ (F-047..F-052): every page loads the shared CSS and JS, opens with a
"how to read this" box, and every local link, script, image and data file it names exists."""
from html.parser import HTMLParser
from pathlib import Path
import json
import re
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "docs" / "site"
PAGES = sorted(SITE.glob("*.html"))
# Every page people read is on editorial paper (owner, 2026-12-22 and 23). The cover is set by paper.css alone; the docs keep the omxqua
# components and wear paper-skin.css. Only the slides stay dark: they are presented, not read.
PAPER = [SITE / "index.html"]
DOCS = [p for p in PAGES if p not in PAPER]
SHELL = [p for p in DOCS if p.name != "deck.html"]   # the pages scripts/site_shell.py frames


class _Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.refs, self.classes, self.theme = [], [], None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "html":
            self.theme = a.get("data-theme")
        for key in ("href", "src"):
            if a.get(key):
                self.refs.append(a[key])
        self.classes += (a.get("class") or "").split()


def _parse(path):
    p = _Page()
    p.feed(path.read_text())
    return p


def _local(ref):
    return not re.match(r"^(https?:|mailto:|#|data:)", ref)


def test_site_has_index_and_shared_assets():
    assert (SITE / "index.html").is_file()
    assert (SITE / "site.css").is_file() and (SITE / "site.js").is_file()
    css = (SITE / "site.css").read_text()
    for series, token in (("--mx", "--oq-accent"), ("--dk", "--oq-data-4"), ("--pl", "--oq-data-1")):
        assert re.search(re.escape(series) + r":\s*var\(" + re.escape(token) + r"\)", css), \
            f"{series} (a chart series) must read the omxqua token {token}"


def test_bench_link_reaches_benchmark_files():
    assert (SITE / "bench" / "m2s-engine.csv").is_file()


LANDING = {"story.html", "deck.html"}   # the story and its slides: their own frame instead of the docs top bar, the same tokens (below)


@pytest.mark.parametrize("page", [p for p in DOCS if p.name not in LANDING], ids=lambda p: p.name)
def test_page_shell(page):
    p = _parse(page)
    assert p.theme == "light", "paper is the default for pages people read; night is the reader's choice (site.js)"
    assert "site.css" in p.refs and "site.js" in p.refs
    assert "read" in p.classes, 'every page opens with a "how to read this" box'


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_local_links_exist(page):
    for ref in filter(_local, _parse(page).refs):
        base = ROOT if ref.startswith("visualize/") else page.parent   # the visualizer is copied in at deploy (below)
        target = (base / ref.split("#")[0].split("?")[0]).resolve()
        assert target.exists(), f"{page.name} links to missing {ref}"


def test_nav_pages_exist():
    listed = re.findall(r'\["([\w-]+\.html)"', (ROOT / "scripts" / "site_shell.py").read_text())
    assert len(listed) >= 8
    for href in listed:
        assert (SITE / href).is_file(), f"nav lists missing page {href}"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_data_files_named_in_pages_exist(page):
    text = page.read_text()
    for name in re.findall(r'bench/([\w.-]+\.(?:csv|json))', text):
        assert (SITE / "bench" / name).is_file(), f"{page.name} reads missing bench/{name}"


def test_pages_workflow_copies_bench_files():
    wf = (ROOT / ".github" / "workflows" / "pages.yml").read_text()
    assert "docs/site" in wf and "-L" in wf, "deploy must dereference the bench link"


def test_csv_files_the_pages_read_have_no_quotes():
    """site.js loadCSV splits on bare commas; a quoted field with a comma would be torn apart."""
    bench = ROOT / "docs" / "bench"
    names = set()
    for f in [*SITE.glob("*.html"), *SITE.glob("*.js"), *(SITE / "js").glob("*.js")]:
        names |= {Path(n).name for n in re.findall(r"bench/([\w.-]+\.csv)", f.read_text())}
    assert len(names) >= 10
    for n in sorted(names):
        assert (bench / n).is_file(), n
        assert '"' not in (bench / n).read_text(), f"{n} has a quote: site.js loadCSV cannot parse quoted fields"


def test_pages_workflow_publishes_the_kernel_visualizer():
    """The footer links visualize/omxcore_pipeline.html; it lives outside docs/site and is copied in at deploy."""
    wf = (ROOT / ".github" / "workflows" / "pages.yml").read_text()
    assert "cp -r visualize _site/visualize" in wf
    assert (ROOT / "visualize" / "omxcore_pipeline.html").is_file()
    assert all("visualize/omxcore_pipeline.html" in p.read_text() for p in SHELL)


OMXQUA = ["omxqua/src/fonts.css", "omxqua/src/tokens.css", "omxqua/src/components.css", "omxqua/src/omxqua.js"]


def test_vendored_omxqua_is_complete():
    """omxqua ships with the site (bin/omxqua-sync docs/site/ --ref v0.1.4): nothing loads from a CDN."""
    for ref in OMXQUA:
        assert (SITE / ref).is_file(), ref
    assert (SITE / "omxqua" / "VERSION").read_text().startswith("ref: v0.1.4")
    for font in re.findall(r"url\(\.\./fonts/([\w.-]+)\)", (SITE / "omxqua/src/fonts.css").read_text()):
        assert (SITE / "omxqua/fonts" / font).is_file(), font


@pytest.mark.parametrize("page", DOCS, ids=lambda p: p.name)
def test_every_page_loads_omxqua_in_order_with_the_dev_family(page):
    """The four files in the documented order, root classes oq-root + oq-family-dev + oq-app-core (+ oq-paper, oq-light and px-core for the pages
    people read, night for the slides), no font service and no omxqua CDN."""
    text = page.read_text()
    at = [text.index(f'"{ref}"') for ref in OMXQUA]
    assert at == sorted(at), f"{page.name}: omxqua files out of order"
    root = re.search(r"<html[^>]*class=\"([^\"]*)\"", text).group(1).split()
    assert {"oq-root", "oq-family-dev", "oq-app-core"} <= set(root), root   # omxcore blue (brand.css), replacing teal (2026-10-20)
    if page.name == "deck.html":
        assert "oq-night" in root and "oq-paper" not in root
    else:
        assert {"oq-paper", "oq-light", "px-core"} <= set(root) and "oq-night" not in root, root
        assert text.index('"brand.css"') < text.index('"paper-skin.css"') < text.index('"site.css"'), page.name
    assert "googleapis" not in text and "jsdelivr.net/gh/" not in text, page.name
    assert "Space+Mono" not in text


COLOUR = re.compile(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(\s*\d|\bhsla?\(")


def _style_and_script(text):
    """The CSS and JS of a page (not its links like href="#journey")."""
    parts = re.findall(r"<style>(.*?)</style>", text, re.S) + re.findall(r"<script>(.*?)</script>", text, re.S)
    parts += re.findall(r'style="([^"]*)"', text)
    return "\n".join(parts)


@pytest.mark.parametrize("path", [*PAGES, SITE / "site.css", SITE / "site.js", SITE / "js" / "bench.js", SITE / "js" / "race.js"], ids=lambda p: p.name)
def test_no_page_defines_its_own_colour(path):
    """Every colour is an omxqua --oq-* token. A literal hex, rgb() or hsl() in a page's CSS or JS would be a second palette
    (charts read tokens through cssVar; they never carry a colour of their own); no gradients, blur or glass either."""
    text = path.read_text()
    code = _style_and_script(text) if path.suffix == ".html" else text
    code = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
    assert not COLOUR.findall(code), f"{path.name}: {COLOUR.findall(code)}"
    for banned in ("gradient(", "backdrop-filter", "blur("):
        assert banned not in code, f"{path.name}: {banned}"


def test_every_link_that_looks_like_a_button_springs():
    """omxqua.js squashes `button, a.cta, a.more, [data-press], ...` on press; a link styled as a button or a card is none
    of those, so it must carry data-press or it doesn't spring (owner, 2026-10-20: "the buttons aren't bouncy")."""
    pages = [*PAGES, SITE / "site.js"]
    for page in pages:
        for tag in re.findall(r"<a\b[^>]*>", page.read_text()):
            cls = re.search(r'class="([^"]*)"', tag)
            if cls and {"btn", "card", "pill", "dk-brand"} & set(cls.group(1).split()):
                assert "data-press" in tag, f"{page.name}: {tag}"


@pytest.mark.parametrize("page", DOCS, ids=lambda p: p.name)
def test_every_page_wears_the_omxcore_brand(page):
    """omxcore's brand from omxlabs.tech: brand.css (the blue and the chip mark) after omxqua's components and before
    site.css, and the chip favicon."""
    text = page.read_text()
    assert text.index('"omxqua/src/components.css"') < text.index('"brand.css"') < text.index('"site.css"' if page.name != "deck.html" else '"site.js"')
    assert '<link rel="icon" href="favicon-core.svg" type="image/svg+xml">' in text
    assert (SITE / "favicon-core.svg").is_file()


def test_brand_blue_and_mark_come_from_omxlabs():
    css = (SITE / "brand.css").read_text()
    assert "--ox-core: #4aa8ff" in css and ".oq-night.oq-app-core { --oq-accent: var(--ox-core); --oq-on-accent: #0b0b0d; }" in css
    assert "prefers-reduced-motion" in css
    assert 'class="lm lm-core"' in (SITE / "deck.html").read_text()


@pytest.mark.parametrize("page", PAPER, ids=lambda p: p.name)
def test_paper_page_shell(page):
    """A paper page takes its whole look from paper.css, says how to read its chart, carries the chip favicon and names its author."""
    text, p = page.read_text(), _parse(page)
    assert [r for r in p.refs if r.endswith(".css")] == ["paper.css"]
    assert 'class="px-core"' in text and "how-to-read" in p.classes
    assert '<link rel="icon" href="favicon-core.svg" type="image/svg+xml">' in text
    assert 'href="https://profile.omxlabs.tech/"' in text
    assert "<style" not in text and "googleapis" not in text and "jsdelivr" not in text


def test_paper_css_ships_its_fonts_and_one_palette():
    css = re.sub(r"/\*.*?\*/", "", (SITE / "paper.css").read_text(), flags=re.S)
    fonts = re.findall(r"url\(([^)]+)\)", css)
    assert len(fonts) == 4 and all((SITE / f).is_file() for f in fonts)
    rules = re.sub(r":root\{[^}]*\}|\.px-\w+\{--accent:[^}]*\}", "", css)
    assert not re.findall(r"#[0-9a-fA-F]{3,8}\b", rules.replace("#fff", "")), "colours belong in :root"


def test_front_page_numbers_match_the_benchmarks():
    """Every time quoted on the front page is the one in the benchmark file the chart reads."""
    text = (SITE / "index.html").read_text()
    m4, rtx = (json.loads((SITE / f"bench/2026-12-16-wave7c/{n}-sf10-inmem.json").read_text()) for n in ("m4", "rtx3090"))
    server = json.loads((SITE / "bench/2026-12-14-wave6/g4-sf100-inmem.json").read_text())
    for d in (m4, rtx, server):
        row = f"<td>{d['sum_duck_ms'] / 1000:.2f} s</td><td>{d['sum_auto_ms'] / 1000:.2f} s</td><td>{d['sum_duck_ms'] / d['sum_auto_ms']:.1f}×</td>"
        assert row in text, row
        assert row.startswith("<td>") and f"{6 * d['sf']} million rows</small></td>{row}" in text, "each row names its size"
        assert d["gpu_wins"] == d["auto_wins"] == d["n_queries"] == 22
    assert m4["cpu_wins"] == rtx["cpu_wins"] == 22
    gpu_faster = [sum(q["gpu"] < q["cpu"] for q in d["queries"].values()) for d in (m4, rtx)]
    assert gpu_faster == [17, 22]
    assert "faster chip on 17 of them" in text and "faster on the other five" in text and "faster on all 22" in text
    assert f"to the GPU takes {m4['sum_gpu_ms'] / 1000:.2f} seconds" in text and f"decide takes {m4['sum_auto_ms'] / 1000:.2f}" in text
    q13 = m4["queries"]["Q13"]
    assert f"took {q13['auto']:.0f} ms when omxcore decided" in text and round(q13["cpu"], -1) == round(q13["gpu"], -1) == 220 and "alone took about 220" in text
    assert .45 < (q13["auto"] - q13["gpu"]) / (m4["sum_auto_ms"] - m4["sum_gpu_ms"]) < .55, "half of the gap"
    status = (SITE / "bench" / "STATUS.md").read_text()
    h100 = next(line for line in status.splitlines() if line.startswith("| **Colab H100**"))
    assert h100.split("|")[6].strip().startswith("**20 / 22**") and "it won 20 of the 22" in text


def test_paper_skin_ships_its_fonts_and_reads_well_in_both_themes():
    """The docs' palette (omxqua src/paper-skin.css): its fonts exist, and words and the accent are 4.5:1 on both papers, light and night."""
    css = (SITE / "paper-skin.css").read_text()
    fonts = re.findall(r"url\(([^)]+)\)", css)
    assert len(fonts) == 2 and all((SITE / f).is_file() for f in fonts)

    def lum(h):
        v = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        return sum(k * (c / 12.92 if c <= .03928 else ((c + .055) / 1.055) ** 2.4) for k, c in zip((.2126, .7152, .0722), v))
    accent = re.search(r"px-core \{ --paper-accent: (#\w{6}); --paper-accent-dark: (#\w{6})", css).groups()
    for theme, acc in (("oq-light", accent[0]), ("oq-night", accent[1])):
        rule = re.search(r"\.oq-paper\." + theme + r" \{([^}]*)\}", css).group(1)
        tok = dict(re.findall(r"--oq-([\w-]+): (#\w{6})", rule))
        for bg in ("surface-0", "surface-1"):
            for fg in (tok["ink"], tok["ink-2"], acc):
                a, b = sorted((lum(fg), lum(tok[bg])), reverse=True)
                assert (a + .05) / (b + .05) >= 4.5, (theme, fg, bg)


def test_the_shell_is_plain_html_on_every_page():
    """The masthead, the pages, the author and the Modular line read without JavaScript, and are the same everywhere."""
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "site_shell.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert len(SHELL) >= 13
    for page in SHELL:
        text = page.read_text()
        for want in ('class="pmast"', 'class="ppages"', 'href="https://profile.omxlabs.tech/"', "not affiliated with or endorsed by Modular"):
            assert text.count(want) == 1, (page.name, want)
        assert len(re.findall(r"<footer\b", text)) == 1, f"{page.name}: one footer"
        assert re.findall(r"<main\b[^>]*>", text)[0].count('id="main"') == 1, f"{page.name}: the skip link lands on the content"


def test_nothing_is_hidden_until_it_is_scrolled_to():
    for page in SHELL:
        assert not re.search(r'class="[^"]*\b(settle|rv|rise)\b', page.read_text()), page.name


def test_a_phone_keeps_the_masthead_links():
    css = (SITE / "paper-skin.css").read_text()
    assert not re.search(r"\.pmast nav \{[^}]*display: none", css)


def test_the_docs_theme_never_reaches_the_slides():
    js = (SITE / "site.js").read_text()
    assert 'PAPER && localStorage.getItem("mx-theme")' in js and "if (PAPER) localStorage.setItem" in js
    assert "oq-paper" not in re.search(r"<html[^>]*>", (SITE / "deck.html").read_text()).group()
