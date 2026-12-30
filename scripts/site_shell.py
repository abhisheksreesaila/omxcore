"""Write the masthead, the row of pages and the footer into every docs page, as plain HTML that reads without JavaScript.

    python scripts/site_shell.py          # rewrite docs/site/*.html in place
    python scripts/site_shell.py --check  # exit 1 naming each page that is out of date (the test runs this)

The pages are listed once, here. index.html (the cover) and deck.html (the slides) have their own frame.
"""
import re
import sys
from pathlib import Path

SITE = Path(__file__).resolve().parent.parent / "docs" / "site"
REPO = "https://github.com/abhisheksreesaila/omxcore"
PAGES = [
    ["learn.html", "Learn"],         # learn-*.html light this item too
    ["start.html", "Get started"],
    ["story.html", "The story"],
    ["engine.html", "Engine"],
    ["gpu-jit.html", "GPU JIT"],
    ["robotics.html", "Robotics"],   # robotics-*.html light this item too
    ["benchmarks.html", "Benchmarks"],
    ["auto-mode.html", "CPU or GPU"],
    ["internals.html", "Internals"],
    ["how-it-got-fast.html", "How it got fast"],
]
STORY = [["#journey", "Journey"], ["#mojo", "Why Mojo"], ["#agents", "Agents"], ["#unique", "Numbers"], ["#read", "Docs"]]

FOOT = (f'<footer class="pfoot"><div class="row"><a href="https://profile.omxlabs.tech/">Abhishek Sreesaila</a><a href="index.html">omxcore</a>'
        f'<a href="story.html">The story</a><a href="visualize/omxcore_pipeline.html">Kernel visualizer</a>'   # copied in by pages.yml, and by omxlabs/tools/sync_suite.py
        f'<a href="{REPO}/blob/main/docs/reference.md">Python API</a><a href="llms.txt">For agents</a><a href="{REPO}/blob/main/docs/omxcore-mojo-api.md">Mojo API</a>'
        f'<a href="{REPO}/blob/main/CHANGELOG.md">Changelog</a><a href="{REPO}">GitHub</a></div>'
        '<p>omxcore is open source under the MIT licence. Mojo is a trademark of Modular Inc. omxlabs is independent and not affiliated with or endorsed by Modular.</p></footer>')
NOSCRIPT = ('<noscript><style>.status { display: none; }</style><p class="read">The charts and tables on this page are drawn by JavaScript. '
            f'Their numbers are plain files in <a href="{REPO}/tree/main/docs/bench">docs/bench</a>.</p></noscript>')


def head(name: str, text: str) -> str:
    story = name == "story.html"
    items = "".join(f'<a href="{h}"{" aria-current=" + chr(34) + "page" + chr(34) if h == name or name.startswith(h[:-5] + "-") and not story else ""}>{t}</a>'
                    for h, t in (STORY if story else PAGES))
    needs_js = "bench/" in text and re.search(r'class="status"|js/residency\.js', text) or name == "internals.html"
    note = NOSCRIPT if name != "internals.html" else '<noscript><p class="read">The layer diagram in section 1 is drawn by JavaScript. The rest of the page reads without it.</p></noscript>'
    return (f'<a class="pskip" href="#main">Skip to content</a>\n<header class="pmast"><a class="pbrand" href="https://omxlabs.tech/">omxlabs</a>'
            f'<nav aria-label="omxcore"><a href="index.html">omxcore</a>{"<a href=" + chr(34) + "engine.html" + chr(34) + ">Docs</a>" if story else ""}<a href="{REPO}">GitHub</a></nav>'
            '<button type="button" id="theme-btn" aria-label="Night colours" aria-pressed="false" hidden>Night</button><a class="pcta" href="start.html">Get started</a></header>\n'
            f'<nav class="ppages" aria-label="{"On this page" if story else "omxcore docs"}">{items}</nav>' + ("\n" + note if needs_js else ""))


def block(kind: str, body: str) -> str:
    return f"<!-- shell:{kind} (scripts/site_shell.py) -->\n{body}\n<!-- /shell:{kind} -->"


def build(name: str, text: str) -> str:
    bare = re.sub(r"\n?<!-- shell:(\w+) .*?<!-- /shell:\1 -->", "", text, flags=re.S)
    assert bare.count('<div class="screen">') == 1, name
    out = bare.replace('<div class="screen">', '<div class="screen">\n' + block("head", head(name, bare)), 1)
    end = re.compile(r"</div>(?=\s*(?:<script|</body>))").search(out, out.index("</main>")).start()   # the .screen's own end
    return out[:end] + "\n" + block("foot", FOOT) + out[end:]


def main(argv: list[str]) -> int:
    stale = []
    for p in sorted(SITE.glob("*.html")):
        text = p.read_text()
        if '<div class="screen">' not in text:
            continue
        new = build(p.name, text)
        if new != text:
            stale.append(p.name)
            if "--check" not in argv:
                p.write_text(new)
    print(("out of date: " if "--check" in argv else "wrote: ") + ", ".join(stale) if stale else "every page has the current masthead and footer")
    return 1 if stale and "--check" in argv else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
