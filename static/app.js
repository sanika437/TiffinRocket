const $ = (id) => document.getElementById(id);
const pretty = (t) => t.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const ICONS = { cold_food: "🥶", rude_staff: "😠", late_delivery: "🛵", price: "₹", app_issue: "📱", wrong_item: "📦", other: "•" };
const COLORS = { negative: "#d64545", neutral: "#d9a62e", positive: "#2e9a5f", blue: "#2563eb" };
const themeChip = (t) => `<span class="chip">${ICONS[t] || "•"} ${pretty(t)}</span>`;
const pill = (s) => `<span class="pill ${s}">${s}</span>`;

let trend = [];        // one entry per week, from /api/trend
let reviewsCall = 0;   // lets us ignore slow, out-of-date review requests

async function api(url, options) {
  const res = await fetch(url, options);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Request failed");
  return data;
}

// ---------- small drawing helpers ----------
function sparkline(values, color) {
  const max = Math.max(...values), min = Math.min(...values), span = max - min || 1;
  const pts = values.map((v, i) => `${(i / Math.max(values.length - 1, 1)) * 100},${34 - ((v - min) / span) * 30}`).join(" ");
  return `<svg viewBox="0 0 100 36" aria-hidden="true"><polyline points="${pts}" fill="none" stroke="${color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
}

function delta(current, previous, { goodWhenUp, unit = "%", points = false }) {
  if (previous === undefined || previous === null) return `<div class="delta">first week</div>`;
  const change = points ? current - previous : previous ? ((current - previous) / previous) * 100 : 0;
  const rounded = Math.round(change);
  if (rounded === 0) return `<div class="delta">– 0${points ? " pts" : "%"} vs last week</div>`;
  const good = goodWhenUp === null ? "" : (rounded > 0) === goodWhenUp ? "good" : "bad";
  return `<div class="delta ${good}">${rounded > 0 ? "▲" : "▼"} ${Math.abs(rounded)}${points ? " pts" : "%"} vs last week</div>`;
}

function kpi(label, value, series, color, deltaHtml) {
  return `<div class="kpi"><div class="label">${label}</div><div class="value">${value}</div>${deltaHtml}${sparkline(series, color)}</div>`;
}

function trendChart(weeks, currentIndex) {
  const W = 700, H = 240, left = 44, right = 24, top = 24, bottom = 36;
  const values = weeks.map((w) => w.negative);
  const lo = Math.max(0, Math.floor(Math.min(...values) * 0.8)), hi = Math.ceil(Math.max(...values) * 1.05) || 1;
  const x = (i) => left + (i / Math.max(weeks.length - 1, 1)) * (W - left - right);
  const y = (v) => top + (1 - (v - lo) / (hi - lo || 1)) * (H - top - bottom);
  const line = weeks.map((w, i) => `${x(i)},${y(w.negative)}`).join(" ");
  const area = `${x(0)},${H - bottom} ${line} ${x(weeks.length - 1)},${H - bottom}`;
  const grid = [lo, Math.round((lo + hi) / 2), hi].map((v) => `<line x1="${left}" x2="${W - right}" y1="${y(v)}" y2="${y(v)}" stroke="#e3e9f3"/><text class="axis" x="${left - 8}" y="${y(v) + 4}" text-anchor="end">${v}</text>`).join("");
  const dots = weeks.map((w, i) => `<g><circle cx="${x(i)}" cy="${y(w.negative)}" r="${i === currentIndex ? 6 : 4}" fill="#2563eb" stroke="#fff" stroke-width="2"><title>Week ${i + 1}: ${w.negative} negative reviews</title></circle>
      <text class="axis" x="${x(i)}" y="${y(w.negative) - 12}" text-anchor="middle" font-weight="600">${w.negative}</text>
      <text class="axis" x="${x(i)}" y="${H - 12}" text-anchor="middle">W${i + 1}</text></g>`).join("");
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Negative reviews per week">${grid}<polygon points="${area}" fill="#2563eb" opacity=".1"/>
    <polyline points="${line}" fill="none" stroke="#2563eb" stroke-width="3" stroke-linejoin="round"/>${dots}</svg>`;
}

function donut(s) {
  const total = (s.negative || 0) + (s.neutral || 0) + (s.positive || 0);
  const r = 56, c = 2 * Math.PI * r;
  let offset = 0;
  const arcs = ["negative", "neutral", "positive"].map((k) => {
    const len = total ? ((s[k] || 0) / total) * c : 0;
    const arc = `<circle cx="75" cy="75" r="${r}" fill="none" stroke="${COLORS[k]}" stroke-width="22" stroke-dasharray="${len} ${c - len}" stroke-dashoffset="${-offset}" transform="rotate(-90 75 75)"/>`;
    offset += len;
    return arc;
  }).join("");
  const legend = ["negative", "neutral", "positive"].map((k) => `<div><i style="background:${COLORS[k]}"></i>${pretty(k)}<b>${s[k] || 0}</b></div>`).join("");
  return `<svg viewBox="0 0 150 150" role="img" aria-label="Sentiment split">${arcs}<text x="75" y="84" text-anchor="middle" font-size="26" font-weight="700" fill="#0f1f3d">${total}</text></svg><div class="legend">${legend}</div>`;
}

// ---------- page sections ----------
function formatRange(week) {
  const [y, m, d] = week.split("-").map(Number);
  const start = new Date(y, m - 1, d), end = new Date(y, m - 1, d + 6);
  const f = (dt, year) => dt.toLocaleDateString("en-GB", { day: "numeric", month: "short", ...(year ? { year: "numeric" } : {}) });
  return `Week of ${f(start)} – ${f(end, true)}`;
}

async function loadReport() {
  const week = $("week").value, index = trend.findIndex((w) => w.week === week);
  const r = await api("/api/report?week=" + week);
  const cur = trend[index], prev = trend[index - 1];
  $("range").textContent = `${formatRange(week)} · Week ${index + 1}`;

  $("stats").innerHTML =
    kpi("Reviews", cur.total, trend.map((w) => w.total), COLORS.blue, delta(cur.total, prev?.total, { goodWhenUp: null })) +
    kpi("Negative", cur.negative, trend.map((w) => w.negative), COLORS.negative, delta(cur.negative, prev?.negative, { goodWhenUp: false })) +
    kpi("Positive", cur.positive, trend.map((w) => w.positive), COLORS.positive, delta(cur.positive, prev?.positive, { goodWhenUp: true })) +
    kpi("Negative rate", `${Math.round(cur.negative_rate)}%`, trend.map((w) => w.negative_rate), COLORS.blue,
      delta(cur.negative_rate, prev?.negative_rate, { goodWhenUp: false, points: true }));

  const negatives = cur.negative || 1;
  const maxCount = Math.max(1, ...r.top_problems.map((p) => p.count));
  $("top").innerHTML = r.top_problems.length
    ? r.top_problems.map((p, i) => `<div class="problem">
        <div class="rank"><span class="icon">${ICONS[p.theme] || "•"}</span>#${i + 1} problem</div>
        <h3>${pretty(p.theme)}</h3>
        <div class="big">${p.count} <small>reviews · ${Math.round((p.count / negatives) * 100)}% of complaints</small></div>
        <div class="meter"><div style="width:${(p.count / maxCount) * 100}%"></div></div>
        <q>${esc(p.example)}</q></div>`).join("")
    : `<p class="empty">No complaints this week 🎉</p>`;

  $("trend").innerHTML = trendChart(trend, index);
  $("donut").innerHTML = donut(r.sentiments);

  const entries = Object.entries(r.themes).filter(([t]) => t !== "other").sort((a, b) => b[1] - a[1]);
  const top = Math.max(1, ...entries.map((e) => e[1]));
  $("bars").innerHTML = entries.map(([t, n]) => `<div class="bar"><span>${ICONS[t] || ""} ${pretty(t)}</span>
      <div class="track"><div class="fill" style="width:${(n / top) * 100}%"></div></div><b>${n}</b></div>`).join("")
    || `<p class="empty">Nothing to show.</p>`;
}

async function loadReviews() {
  const call = ++reviewsCall;
  const p = new URLSearchParams({ week: $("week").value, q: $("q").value, theme: $("fTheme").value, sentiment: $("fSent").value });
  const r = await api("/api/reviews?" + p);
  if (call !== reviewsCall) return;  // a newer request is already on its way
  $("count").textContent = `Showing ${r.reviews.length} of ${r.total} reviews`;
  $("rows").innerHTML = r.reviews.map((x) => `<tr><td>${x.date.slice(5)}</td><td>${esc(x.text)}</td>
      <td>${themeChip(x.theme)}</td><td>${pill(x.sentiment)}</td></tr>`).join("")
    || `<tr><td colspan="4" class="empty">No reviews match.</td></tr>`;
}

async function tryClassifier() {
  const text = $("try").value.trim();
  if (!text) return;
  try {
    const [r] = await api("/api/classify", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ texts: [text] }) });
    $("tryOut").innerHTML = `${themeChip(r.theme)} ${pill(r.sentiment)}`;
  } catch (e) { $("tryOut").textContent = e.message; }
}

function highlightNav() {
  const ids = ["overview", "weekly", "themes", "classifier", "reviews"];
  const current = ids.filter((id) => $(id).getBoundingClientRect().top < 160).pop() || "overview";
  document.querySelectorAll("#nav a").forEach((a) => a.classList.toggle("active", a.getAttribute("href") === "#" + current));
}

function debounce(fn, ms) { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; }

async function start() {
  try {
    const [weeks, themes, t] = await Promise.all([api("/api/weeks"), api("/api/themes"), api("/api/trend")]);
    trend = t;
    $("nweeks").textContent = weeks.length;
    $("week").innerHTML = weeks.map((w, i) => `<option value="${w}">Week ${i + 1}</option>`).join("");
    $("week").value = weeks[weeks.length - 1];
    $("fTheme").innerHTML += themes.map((t) => `<option value="${t}">${pretty(t)}</option>`).join("");
    $("week").onchange = () => { loadReport(); loadReviews(); };
    $("fTheme").onchange = $("fSent").onchange = loadReviews;
    $("q").oninput = debounce(loadReviews, 200);
    $("tryBtn").onclick = tryClassifier;
    $("export").onclick = () => { window.location.href = "/api/export?week=" + $("week").value; };
    window.addEventListener("scroll", highlightNav, { passive: true });
    await Promise.all([loadReport(), loadReviews()]);
  } catch (e) {
    document.querySelector("main").innerHTML = `<p class="empty">Could not load the dashboard: ${esc(e.message)}</p>`;
  }
}
start();
