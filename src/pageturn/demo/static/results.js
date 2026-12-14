import { $, PT, BF, count, escape, label, metric, mib, ms, steps, table, trace, version } from "./common.js";

const model = { qwen: "Qwen2.5-1.5B-Instruct", smollm2: "SmolLM2-360M-Instruct" };
const pct = (value, digits = 1) => (value * 100).toFixed(digits) + "%";
const delta = (value, digits = 1) => (value > 0 ? "+" : "") + pct(value, digits);
const missing = "<p class='panel notice'>No measurements available for this workload.</p>";
const source = record => `<p class="muted">${escape(record.source)} · ENV-01 · Qwen2.5-1.5B-Instruct · ${escape(record.revision.slice(0, 8))}</p>`;

function capacity(record) {
  if (!record?.rows?.length) return missing;
  const rows = record.rows;
  const limit = Math.max(...rows.map(r => Number(r.admitted)));
  return `<article class="panel result">
      <div class="row"><h2>Requests admitted</h2><span class="tag">${escape(record.source)} · Equal cache budget</span></div>
      <p>Each request has 8,192 prompt tokens and 256 continuation steps. Each backend gets a 512 MiB cache budget.</p>
      ${rows.map(r => `<div class="admission">
        <strong>${escape(label[r.backend] || r.backend)}</strong>
        <div style="--n:${limit}">${Array.from({ length: limit }, (_, i) =>
          `<i class="${i >= r.admitted ? "empty" : r.backend === PT ? "ink" : "pale"}"></i>`).join("")}</div>
        <b>${count(r.admitted)}</b>
      </div>`).join("")}
      <p>Each block represents one request. Throughput here includes the benefit of admitting a larger batch.</p>
      ${table(["Backend", "Batch", "Live KV", "Arena", "Workspace", "Peak allocated", "Tokens/s", "Status"],
        rows.map(r => [label[r.backend], r.admitted, mib(r.live_cache_bytes), mib(r.reserved_cache_bytes),
          mib(r.workspace_bytes), mib(r.peak_torch_allocated_bytes),
          r.tokens_per_second ? Number(r.tokens_per_second).toFixed(2) : "—", r.status]))}
      <p class="muted">Peak allocated counts PyTorch allocations, including weights. Total device memory use can be higher.</p>
    </article>${source(record)}`;
}

function chart(a, b) {
  const max = Math.max(...[...a, ...b].map(e => e.live_cache_bytes)) * 1.05;
  const width = 960, height = 210;
  const x = i => width * i / Math.max(1, a.length - 1);
  const y = e => height * (1 - e.live_cache_bytes / max);
  const line = list => list.map((e, i) => `${x(i)},${y(e)}`).join(" ");
  const labels = [1, 0.75, 0.5, 0.25, 0].map(p =>
    `<span style="top:${(1 - p) * 100}%">${(max * p / 1048576).toFixed(max > 10 ** 7 ? 0 : 1)}</span>`);
  const markers = a.map((e, i) => e.committed_length % 64 === 0 ?
    `<line x1="${x(i)}" x2="${x(i)}" y1="0" y2="210" stroke="#c58116" stroke-dasharray="4 4"/>` : "");
  return `<div class="plot">
    <div class="axis">${labels.join("")}</div>
    <svg viewBox="0 0 960 210" preserveAspectRatio="none" role="img" aria-label="Recorded live KV in MiB by token step. Amber lines show INT8 seals.">
      ${markers.join("")}
      <polyline points="${line(b)}" stroke="#535b6b"/>
      <polyline points="${line(a)}" stroke="#204dcd"/>
      <line id="guide" x1="0" x2="0" y1="0" y2="210" stroke="#202936"/>
    </svg>
    <input type="range" aria-label="Paired decode step" min="1" max="${a.length}" id="paired-step" value="${a.length}">
    <div class="row"><span>Step 1</span><span>Step ${a.length}</span></div>
  </div>`;
}

let pairId = 0;
export async function compare(catalog) {
  const id = ++pairId;
  const choice = $("comparison").value;
  const root = $("paired");
  if (choice === "capacity_512mib" || choice === "capacity_legacy") {
    const fresh = choice === "capacity_512mib" && catalog.release?.["bench-capacity"];
    root.innerHTML = capacity(fresh || catalog.evidence["bench-capacity"]);
    return;
  }
  root.textContent = "Loading paired recordings…";
  const data = await trace(choice);
  if (id !== pairId) return;
  const a = steps(data.runs[PT]), b = steps(data.runs[BF]);
  if (!a.length || a.length !== b.length || a.some((e, i) => e.committed_length !== b[i].committed_length))
    throw Error("Recorded steps cannot be aligned by cached token count.");
  const rows = [PT, BF].map(key => {
    const r = data.runs[key];
    return [label[key], ms(r.ttft_ms), ms(r.median_step_ms), mib(r.memory.reserved_cache_bytes),
      mib(r.memory.workspace_bytes), mib(r.peak_allocated_bytes)];
  });
  root.innerHTML = `<article class="panel result">
    <div class="row"><h2>Live KV <span>MiB</span></h2>
      <div class="legend"><span><i class="ink"></i>PageTurn INT8</span>
        <span><i class="dark"></i>FlashInfer BF16</span><span><i class="amber"></i>Page seal</span></div>
    </div>
    <p>${version(data)} recording · ${model.qwen} · ${count(data.input_tokens)} prompt tokens · ${escape(data.mode)}</p>
    ${chart(a, b)}
    <dl class="metrics" id="pair-metrics"></dl>
  </article>
  <article class="panel result">
    <h2>Recorded runs <span>Sequential · same prompt</span></h2>
    ${table(["Backend", "First token", "Median decode", "Arena", "Workspace", "Peak allocated"], rows)}
    <p class="muted">Illustrative timings only. ${data.continuation_sha256 ? "Both use the same continuation." :
      "Greedy completions can diverge."} Live KV excludes free arena space, weights and workspace. Peak allocated is the PyTorch high-water mark.</p>
  </article><p class="muted">ENV-01 · ${escape(data.run_id)} · ${escape(data.revision.slice(0, 8))}</p>`;
  const slider = $("paired-step");
  function update() {
    const i = Number(slider.value) - 1;
    const left = a[i].live_cache_bytes, right = b[i].live_cache_bytes;
    slider.style.setProperty("--progress", 100 * i / (a.length - 1) + "%");
    $("guide").setAttribute("x1", 960 * i / (a.length - 1));
    $("guide").setAttribute("x2", 960 * i / (a.length - 1));
    $("pair-metrics").innerHTML =
      metric("Step", i + 1) + metric("Cached tokens", count(a[i].committed_length)) +
      metric("PageTurn INT8", mib(left), count(left) + " B") +
      metric("FlashInfer BF16", mib(right), count(right) + " B") +
      metric("Live KV change", delta(left / right - 1));
  }
  slider.oninput = update;
  update();
}

function heat(ratio) {
  if (!Number.isFinite(ratio)) return "<td>—</td>";
  const color = ratio <= 1 ? "cool" : "warm";
  const weight = Math.min(28, 5 + 75 * Math.abs(ratio - 1));
  return `<td class="heat ${color}" style="--weight:${weight}%">${delta(ratio - 1, 2)}</td>`;
}

function decode(record) {
  if (!record?.rows.length) return missing;
  const lengths = [...new Set(record.rows.map(r => Number(r.prompt_length)))].sort((a, b) => a - b);
  const batches = [...new Set(record.rows.map(r => r.batch))];
  const body = batches.map(batch => {
    const cells = lengths.map(length => {
      const rows = record.rows.filter(r => r.batch === batch && Number(r.prompt_length) === length);
      const time = backend => rows.find(r => r.backend === backend && r.status === "ok")?.median_step_ms;
      return heat(time(PT) / time(BF));
    });
    return `<tr><th scope="row">${count(batch)}</th>${cells.join("")}</tr>`;
  });
  return `<article class="panel result">
    <div class="row"><h2>Full-model decode</h2><span class="tag">${escape(record.source)} · Qwen2.5-1.5B</span></div>
    <p>Median step latency change for PageTurn INT8 relative to FlashInfer BF16. Negative values favor PageTurn.</p>
    <div class="scroll" tabindex="0"><table><thead><tr><th>Batch / Prompt</th>
      ${lengths.map(l => `<th>${count(l)}</th>`).join("")}</tr></thead><tbody>${body.join("")}</tbody></table></div>
    <p class="muted">${escape(record.rows[0].continuation_length)} teacher-forced steps · ${escape(record.rows[0].runs)} repetitions · Dashes mark unmeasured cases.</p>
  </article>
  <details class="panel"><summary>Latency, logical KV and allocation</summary>
  ${table(["Batch", "Prompt", "Backend", "Median", "Live KV", "Peak allocated", "Status"],
    record.rows.map(r => [r.batch, count(r.prompt_length), label[r.backend] || r.backend,
      ms(r.median_step_ms), mib(r.live_cache_bytes), mib(r.peak_torch_allocated_bytes), r.status]))}</details>
  ${source(record)}`;
}

function quality(record, ppl) {
  if (!record?.rows.length) return missing;
  const title = ppl ? "WikiText conditional continuation" : "RULER retrieval subset";
  const description = ppl ? "Lower perplexity is better. Change is relative to the BF16 control." :
    "Higher accuracy is better. Each row uses 64 examples.";
  const headers = ppl ? ["Context", "BF16", "INT8", "INT8 change", "FP8", "FP8 change"] :
    ["Task", "Budget", "BF16", "INT8", "FP8"];
  const rows = record.rows.map(row => {
    const extra = record.fp8?.find(r => ppl ? row.context_tokens === r.context_tokens :
      row.task === r.task && row.budget === r.budget);
    return ppl ? [count(row.context_tokens), Number(row.bf16_ppl).toFixed(3), Number(row.pageturn_ppl).toFixed(3),
      delta(row.relative_ppl_change, 3), extra ? Number(extra.fp8_ppl).toFixed(3) : "—",
      extra ? delta(extra.relative_ppl_change, 2) : "—"] :
      [row.task, count(row.budget), pct(row.bf16_accuracy), pct(row.pageturn_accuracy),
        extra ? pct(extra.fp8_accuracy) : "—"];
  });
  return `<article class="panel result"><h2>${title}</h2><p>${description}</p>${table(headers, rows)}
    ${source(record)}</article>`;
}

function current(cases) {
  const scope = $("scope").value, suite = $("suite").value;
  const rows = cases.filter(r => r.scope === scope && r.suite === suite);
  if (!rows.length) {
    $("matrix").innerHTML = missing;
    return;
  }
  const body = rows.map(r => {
    const times = r.mean_ms || {};
    const ctrl = r.fastest === "bf16-tc-16" ? "TC16" : r.fastest === "bf16-tc" ? "TC" : r.fastest === "bf16-core" ? "Core" : "—";
    const ci = r.ci?.length === 2 ? r.ci.map(n => delta(n - 1, 1)).join(" to ") : "—";
    const value = (x) => Number.isFinite(x) ? Number(x).toFixed(4) : "—";
    return `<tr><th scope="row">${count(r.batch)}</th><td>${count(r.visible)}</td>
      <td>${value(times[PT])}</td><td>${value(times[r.fastest])}</td><td>${ctrl}</td>
      <td>${value(times.fp8)}</td>${heat(r.ratio)}<td>${ci}</td></tr>`;
  }).join("");
  $("matrix").innerHTML = `<article class="panel result">
    <div class="row"><h2>${scope === "cache" ? "Complete cache step" : "Full-model decode"} <span>Mean ms / step</span></h2>
      <span class="tag">${escape(model[rows[0].model])}</span></div>
    <p>Change compares PageTurn INT8 with the fastest measured FlashInfer BF16 mode. Negative values favor PageTurn.</p>
    <div class="scroll" tabindex="0">
    <table><thead><tr><th>Batch</th><th>Visible</th><th>INT8</th><th>BF16</th><th>Mode</th><th>FP8</th>
      <th>Change</th><th>95% CI</th></tr></thead><tbody>${body}</tbody></table></div>
    <p class="muted">Visible tokens at the first step · TC uses tensor cores · TC16 fixes splits at 16 pages · FP8 uses FlashInfer E4M3FN · Dashes mark unavailable data.</p>
  </article>
  <details class="panel"><summary>Logical KV storage &amp; BF16 modes</summary>
    ${table(["Batch", "Visible", "INT8 KV", "BF16 KV", "FP8 KV", "BF16 Core", "BF16 TC", "BF16 TC16"],
      rows.map(r => [r.batch, count(r.visible), mib(r.logical_bytes?.[PT]), mib(r.logical_bytes?.[r.fastest]),
        mib(r.logical_bytes?.fp8), ms(r.mean_ms?.["bf16-core"]), ms(r.mean_ms?.["bf16-tc"]), ms(r.mean_ms?.["bf16-tc-16"])]))}
    <p>Live KV excludes weights, free space in the arena, and workspace. It measures a portion of total VRAM.</p>
  </details><p class="muted">v1.1 · ENV-01 · 64 steps per case</p>`;
}

export function evidence(catalog) {
  const dataset = $("dataset").value;
  const source = dataset.replace("release-", "");
  const root = $("evidence-content");
  const runs = dataset.startsWith("release-") ? catalog.release : catalog.evidence;
  if (source === "decode") {
    root.innerHTML = decode(runs["bench-decode"]);
  } else if (source === "quality") {
    root.innerHTML = `<p class="quality-intro">PageTurn INT8 and FlashInfer BF16 / FP8 · Qwen2.5-1.5B-Instruct</p>` +
      quality(runs["eval-conditional-ppl"], true) + quality(runs["eval-retrieval"], false);
  } else {
    root.innerHTML = `<div class="toolbar">
      <label>Scope <select id="scope"><option value="cache">Cache step</option>
        <option value="model">Full model</option></select></label>
      <label>Suite <select id="suite"><option value="held_out">Qwen · Held out</option>
        <option value="development">Qwen · Development</option>
        <option value="smollm2">SmolLM2</option></select></label>
      </div><div id="matrix"></div>`;
    $("suite").onchange = $("scope").onchange = () => current(catalog.cases);
    current(catalog.cases);
  }
}
