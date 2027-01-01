// The front page's chart: the 22 TPC-H questions on the GPU, the CPU and DuckDB, read from the published benchmark files.
(() => {
  const FILES = { m4: "bench/2026-12-31-reproduce/m4-sf10.json", l4: "bench/2026-12-31-reproduce/l4-sf10.json" };
  const NAMES = ["Pricing summary", "Cheapest supplier", "Shipping priority", "Order priority", "Local supplier volume", "Forecasting revenue change", "Volume shipping", "National market share", "Profit by product type", "Returned items", "Important stock", "Shipping modes", "Customer distribution", "Promotion effect", "Top supplier", "Parts and suppliers", "Small-quantity orders", "Large-volume customers", "Discounted revenue", "Potential promotions", "Suppliers who kept orders waiting", "Global sales opportunity"];
  const svg = document.querySelector(".plot"), box = document.querySelector(".scrub"), read = document.querySelector(".read");
  const title = read.querySelector("b"), detail = read.querySelector("span"), tabs = [...document.querySelectorAll("[data-m]")];
  const ROW = 21, N = 22, H = N * ROW + 26, data = {};
  let machine = "m4", picked = 0, width = 0, rows = [];
  const el = (name, attrs, parent = svg) => {
    const e = document.createElementNS("http://www.w3.org/2000/svg", name);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    return parent.appendChild(e);
  };
  const x = ms => 34 + (width - 46) * Math.log10(ms) / 3.2;   // 1 ms to 1.6 s
  const ms = v => v < 10 ? v.toFixed(1) : String(Math.round(v));
  function draw() {
    width = box.clientWidth; rows = [];
    svg.replaceChildren(); svg.setAttribute("viewBox", `0 0 ${width} ${H}`);
    for (const [t, label] of [[1, "1 ms"], [10, "10 ms"], [100, "100 ms"], [1000, "1 s"]]) {
      el("line", { x1: x(t), x2: x(t), y1: 0, y2: N * ROW, class: "bar" });
      el("text", { x: x(t), y: N * ROW + 18, "text-anchor": "middle" }).textContent = label;
    }
    for (let i = 0; i < N; i++) {
      const y = i * ROW + ROW / 2;
      const hit = el("rect", { x: 0, y: i * ROW, width, height: ROW, rx: 4, class: "hit" });
      el("text", { x: 4, y: y + 4 }).textContent = i + 1;
      rows.push({ hit, line: el("line", { y1: y, y2: y, class: "span" }), d: el("circle", { cy: y, r: 4.5, class: "d" }), c: el("circle", { cy: y, class: "c" }), g: el("circle", { cy: y, class: "g" }) });
    }
    place();
  }
  function place() {
    data[machine].forEach(({ duck, cpu, gpu }, i) => {
      const r = rows[i];
      r.d.setAttribute("cx", x(duck)); r.c.setAttribute("cx", x(cpu)); r.g.setAttribute("cx", x(gpu));
      const best = Math.min(duck, cpu, gpu);
      r.d.setAttribute("r", duck === best ? 6.5 : 4.5); r.c.setAttribute("r", cpu === best && duck > best ? 6.5 : 4); r.g.setAttribute("r", gpu === best && Math.min(duck, cpu) > best ? 6.5 : 4);
      r.line.setAttribute("x1", x(Math.min(cpu, gpu))); r.line.setAttribute("x2", x(duck));
      r.hit.setAttribute("class", i === picked ? "hot" : "hit");
    });
    const { duck, cpu, gpu } = data[machine][picked];
    title.textContent = `${picked + 1}. ${NAMES[picked]}: ${duck <= Math.min(cpu, gpu) ? "DuckDB" : gpu < cpu ? "omxcore with the GPU" : "omxcore on the CPU"} is fastest`;
    detail.textContent = `With the GPU ${ms(gpu)} ms, CPU ${ms(cpu)} ms, DuckDB ${ms(duck)} ms`;
    box.setAttribute("aria-valuenow", picked + 1);
    box.setAttribute("aria-valuetext", title.textContent + ". " + detail.textContent);
  }
  const pick = i => { i = Math.max(0, Math.min(N - 1, i)); if (i !== picked) { picked = i; place(); } };
  const at = e => { const b = svg.getBoundingClientRect(), i = Math.floor((e.clientY - b.top) / b.height * H / ROW); if (i < N) pick(i); };
  Promise.all(Object.entries(FILES).map(async ([k, f]) => {
    const r = await fetch(f);
    if (!r.ok) throw Error(f);
    const q = (await r.json()).queries;
    data[k] = NAMES.map((_, i) => q["Q" + (i + 1)]);
  })).then(() => {
    // Keys are announced by the slider itself; a tap or a change of machine goes to a live region that is always in the page.
    const live = document.querySelector("#race-live"), say = () => { live.textContent = box.getAttribute("aria-valuetext"); };
    svg.onclick = e => { at(e); say(); };
    svg.onpointermove = e => { if (e.pointerType === "mouse") at(e); };
    box.onkeydown = e => {
      const to = { ArrowDown: picked + 1, ArrowRight: picked + 1, ArrowUp: picked - 1, ArrowLeft: picked - 1, Home: 0, End: N - 1 }[e.key];
      if (to !== undefined) { e.preventDefault(); pick(to); }
    };
    tabs.forEach(b => b.onclick = () => { machine = b.dataset.m; tabs.forEach(t => t.setAttribute("aria-pressed", String(t === b))); place(); say(); });
    draw();
    new ResizeObserver(() => { if (box.clientWidth !== width) draw(); }).observe(box);
  }).catch(() => { box.hidden = true; document.querySelector(".race .top").hidden = true; title.textContent = "The chart couldn’t load."; detail.textContent = "The timings are linked below."; });
})();
