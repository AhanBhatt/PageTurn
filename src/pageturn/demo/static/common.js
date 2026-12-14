export const $ = id => document.getElementById(id);
export const PT = "pageturn-int8";
export const BF = "flashinfer-bf16";
export const presets = {
  page_boundary: "Page boundary",
  long_context: "8K context",
  capacity_512mib: "512 MiB capacity",
  capacity_legacy: "v1.0 · 512 MiB capacity",
};
export const label = { [PT]: "PageTurn INT8", [BF]: "FlashInfer BF16" };
export const count = x => x == null ? "—" : Number(x).toLocaleString("en-US");
export const ms = x => x == null || x === "" ? "—" : Number(x).toFixed(2) + " ms";
export const mib = x => x == null || x === "" ? "—" : Number(x / 1048576).toFixed(2) + " MiB";
export const version = bundle => bundle.environment ? "v1.1" : "v1.0";
export const steps = run => run.events.filter(e => e.event_type === "token_step");
export const escape = value => String(value ?? "—").replaceAll("&", "&amp;").replaceAll("<", "&lt;")
  .replaceAll(">", "&gt;").replaceAll('"', "&quot;");
export const metric = (name, value, title = "") =>
  `<div title="${escape(title)}"><dt>${escape(name)}</dt><dd>${escape(value)}</dd></div>`;

export function table(heads, rows) {
  const head = heads.map(h => `<th scope="col">${escape(h)}</th>`).join("");
  const body = rows.map(row => `<tr>${row.map((value, i) => i
    ? `<td>${escape(value)}</td>` : `<th scope="row">${escape(value)}</th>`).join("")}</tr>`).join("");
  return `<div class="scroll" tabindex="0"><table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
}

export async function api(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw Error(typeof data.detail === "string" ? data.detail : `Request failed (${response.status}).`);
  }
  return response.json();
}

const traces = new Map();
export async function trace(name) {
  if (!traces.has(name)) {
    const pair = await api("/api/trace/" + encodeURIComponent(name));
    if (!pair.runs?.[PT]?.events?.length || !pair.runs?.[BF]?.events?.length)
      throw Error("This recording has no paired cache events.");
    traces.set(name, pair);
  }
  return traces.get(name);
}

const glyphs = {
  compass: "M22 12A10 10 0 1 1 2 12 10 10 0 1 1 22 12ZM16.5 7.5 10 10l-2.5 6.5L14 14Z",
  compare: "M3 5H9V19H3ZM15 5H21V19H15ZM12 2V22",
  evidence: "M3 3V21H22M8 16V11M13 16V5M18 16V8",
  keys: "M2 5H22V19H2ZM6 9h.1M10 9h.1M14 9h.1M18 9h.1M6 12h.1M10 12h.1M14 12h.1M18 12h.1M8 15h8",
  film: "M3 4H21V20H3ZM7 4V20M17 4V20M3 9H7M3 15H7M17 9H21M17 15H21",
  signal: "M12 12h.1M8.5 8.5a5 5 0 0 0 0 7M15.5 8.5a5 5 0 0 1 0 7M5 5a10 10 0 0 0 0 14M19 5a10 10 0 0 1 0 14",
  play: "M7 4 20 12 7 20Z",
  pause: "M7 5H10V19H7ZM14 5H17V19H14Z",
  back: "M16 5 9 12 16 19",
  forward: "M8 5 15 12 8 19",
  previous: "M5 5V19M19 5 11 12 19 19",
  next: "M19 5V19M5 5 13 12 5 19",
  end: "M6 6 12 12 6 18M18 5V19",
  close: "M5 5 19 19M5 19 19 5",
};

export function icon(key) {
  return `<svg viewBox="0 0 24 24" aria-hidden="true" width="18" height="18" stroke="currentColor"
    stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"
    fill="${["play", "pause"].includes(key) ? "currentColor" : "none"}"><path d="${glyphs[key]}"/></svg>`;
}
