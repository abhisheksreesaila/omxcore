if (location.hostname === "abhisheksreesaila.github.io") { location.replace("https://omxlabs.tech" + location.pathname + location.search + location.hash); }
// omxcore docs site: the paper masthead and footer, the light / night choice shared by every page, tooltip, small SVG and CSV helpers.
// Every page includes this file (in <head>) and wraps its content as <div class="screen"><main class="main">…</main></div>.
// Pages are listed once, here. A page can set window.SHELL_ITEMS = [{href: "#journey", label: "Journey"}, …] to list its own sections instead (the story does).
const PAGES = [
  ["story.html", "The story"],
  ["engine.html", "Engine"],
  ["gpu-jit.html", "GPU JIT"],
  ["robotics.html", "Robotics"],   // robotics-*.html light this item too
  ["benchmarks.html", "Benchmarks"],
  ["auto-mode.html", "CPU or GPU"],
  ["internals.html", "Internals"],
  ["how-it-got-fast.html", "How it got fast"],
];
const REPO = "https://github.com/abhisheksreesaila/omxcore";

// ---------- light / night: each page opens as its data-theme says (paper for reading, night for the slides); the reader's choice is kept for every page ("mx-theme") ----------
function applyTheme(t) {
  const r = document.documentElement;
  r.classList.toggle("oq-night", t !== "light"); r.classList.toggle("oq-light", t === "light");
  r.dataset.theme = t === "light" ? "light" : "dark";
}
applyTheme(localStorage.getItem("mx-theme") || document.documentElement.dataset.theme);

function toggleTheme() {
  const t = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  applyTheme(t);
  localStorage.setItem("mx-theme", t);
  syncThemeButton();
  document.dispatchEvent(new Event("themechange"));
}
function syncThemeButton() {
  const btn = document.getElementById("theme-btn");
  if (!btn) return;
  const dark = document.documentElement.dataset.theme === "dark";
  btn.setAttribute("aria-pressed", dark);
  btn.textContent = dark ? "Light" : "Night";
}

// ---------- the shell: the paper masthead, the pages of these docs in a row, and the footer ----------
function shellItems() {
  if (window.SHELL_ITEMS) return window.SHELL_ITEMS.map((it) => ({ ...it, on: false }));
  const here = location.pathname.split("/").pop() || "index.html";
  const inSection = (href) => href === here || here.startsWith(href.replace(/\.html$/, "-"));   // robotics-plugins.html is under robotics.html
  return PAGES.map(([href, label]) => ({ href, label, on: inSection(href) }));
}

function renderShell() {
  const screen = document.querySelector(".screen"), main = document.querySelector("main");
  if (!screen || document.querySelector(".pmast")) return;
  const sections = !!window.SHELL_ITEMS;
  main.id ||= "main";
  screen.insertAdjacentHTML("afterbegin",
    `<a class="pskip" href="#${main.id}">Skip to content</a>` +
    `<header class="pmast"><a class="pbrand" href="https://omxlabs.tech/">omxlabs</a>` +
    `<nav aria-label="omxcore"><a href="index.html">omxcore</a>${sections ? '<a href="engine.html">Docs</a>' : ""}<a href="${REPO}">GitHub</a></nav>` +
    `<button type="button" id="theme-btn" aria-label="Night colours" aria-pressed="false"></button><a class="pcta" href="index.html#try">Try it</a></header>` +
    `<nav class="ppages" aria-label="${sections ? "On this page" : "omxcore docs"}">` +
    shellItems().map((it) => `<a href="${it.href}"${it.on ? ' aria-current="page"' : ""}>${it.label}</a>`).join("") + `</nav>`);
  const row = screen.querySelector(".ppages"), on = row.querySelector("[aria-current]");
  if (on) row.scrollLeft = on.offsetLeft - row.offsetLeft - 20;   // on a phone the row scrolls: start at this page
  syncThemeButton();
  document.getElementById("theme-btn").onclick = toggleTheme;
  screen.insertAdjacentHTML("beforeend", `<div class="pfoot" role="contentinfo"><div class="row">` +
    `<a href="https://profile.omxlabs.tech/">Abhishek Sreesaila</a><a href="index.html">omxcore</a><a href="story.html">The story</a>` +
    `<a href="visualize/omxcore_pipeline.html">Kernel visualizer</a><a href="${REPO}/blob/main/docs/reference.md">API</a>` +   // copied in by pages.yml, and by omxlabs/tools/sync_suite.py
    `<a href="${REPO}/blob/main/docs/omxcore-mojo-api.md">Mojo API</a><a href="${REPO}/blob/main/CHANGELOG.md">Changelog</a><a href="${REPO}">GitHub</a></div>` +
    `<p>omxcore is open source under Apache-2.0. Mojo is a trademark of Modular Inc. omxlabs is independent and not affiliated with or endorsed by Modular.</p></div>`);
}

// colour token as a value (charts are SVG and need real colours)
const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

// the omxqua ink or surface that reads best (WCAG contrast) on a data colour, for a label drawn over a bar
function textOn(fill) {
  const cx = (textOn.cx ||= document.createElement("canvas").getContext("2d", { willReadFrequently: true }));
  const lum = (c) => { cx.clearRect(0, 0, 1, 1); cx.fillStyle = c; cx.fillRect(0, 0, 1, 1); const d = cx.getImageData(0, 0, 1, 1).data;
    return [0, 1, 2].map((i) => { const v = d[i] / 255; return v <= .03928 ? v / 12.92 : Math.pow((v + .055) / 1.055, 2.4); }).reduce((a, v, i) => a + v * [.2126, .7152, .0722][i], 0); };
  const ratio = (a, b) => (Math.max(a, b) + .05) / (Math.min(a, b) + .05), f = lum(fill), ink = cssVar("--oq-ink"), paper = cssVar("--oq-surface-1");
  return ratio(f, lum(ink)) >= ratio(f, lum(paper)) ? ink : paper;
}

const tipEl = () => document.querySelector(".tip") || document.body.appendChild(Object.assign(document.createElement("div"), { className: "tip", hidden: true }));
function hover(el, html) {
  el.addEventListener("mousemove", (e) => {
    const t = tipEl();
    t.innerHTML = typeof html === "function" ? html() : html;
    t.hidden = false;
    t.style.left = Math.min(e.clientX + 14, innerWidth - t.offsetWidth - 8) + "px";
    t.style.top = e.clientY + 14 + "px";
  });
  el.addEventListener("mouseleave", () => (tipEl().hidden = true));
}

const SVGNS = "http://www.w3.org/2000/svg";
function svg(tag, attrs = {}, text) {
  const e = document.createElementNS(SVGNS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text !== undefined) e.textContent = text;
  return e;
}

// minimal CSV parser: header row, comma separated, no quoted fields (tests/test_docs_site.py checks that no CSV a page reads has a quote)
async function loadCSV(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  const [head, ...rows] = (await res.text()).trim().split(/\r?\n/);
  const cols = head.split(",");
  return rows.map((line) => Object.fromEntries(line.split(",").map((v, i) => [cols[i], v])));
}

async function loadJSON(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  return res.json();
}

// show a load error where the chart would be, with the file that failed
function showError(el, path, err) {
  el.innerHTML = `<div class="status err">Couldn't load <a href="${path}">${path}</a> (${err.message}). ` +
    `The source files are in <a href="${REPO}/tree/main/docs/bench">docs/bench</a>.</div>`;
}

const fmtMs = (ms) => (ms >= 1000 ? (ms / 1000).toFixed(2) + " s" : Math.round(ms) + " ms");

document.addEventListener("DOMContentLoaded", renderShell);
