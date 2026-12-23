if (location.hostname === "abhisheksreesaila.github.io") { location.replace("https://omxlabs.tech" + location.pathname + location.search + location.hash); }
// omxcore docs site: the light / night choice shared by every page, tooltip, small SVG and CSV helpers.
// The masthead, the row of pages and the footer are plain HTML in each page, written by scripts/site_shell.py.
const REPO = "https://github.com/abhisheksreesaila/omxcore";

// ---------- light / night: each page opens as its data-theme says (paper for reading, night for the slides); the reader's choice is kept for every page ("mx-theme") ----------
function applyTheme(t) {
  const r = document.documentElement;
  r.classList.toggle("oq-night", t !== "light"); r.classList.toggle("oq-light", t === "light");
  r.dataset.theme = t === "light" ? "light" : "dark";
}
const PAPER = document.documentElement.classList.contains("oq-paper");   // the slides are not: they stay as made, whatever the docs wear
applyTheme((PAPER && localStorage.getItem("mx-theme")) || document.documentElement.dataset.theme);

function toggleTheme() {
  const t = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  applyTheme(t);
  if (PAPER) localStorage.setItem("mx-theme", t);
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

function wireShell() {
  const row = document.querySelector(".ppages"), on = row?.querySelector("[aria-current]"), btn = document.getElementById("theme-btn");
  if (!row) return;
  if (on) row.scrollLeft = on.offsetLeft - row.offsetLeft - 20;   // on a phone the row scrolls: start at this page
  btn.hidden = false;
  syncThemeButton();
  btn.onclick = toggleTheme;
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

document.addEventListener("DOMContentLoaded", wireShell);
