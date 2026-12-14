"use strict";
const $ = id => document.getElementById(id);
const PT = "pageturn-int8", FI = "flashinfer-bf16";
const ui = { view:"viewer", preset:"page_boundary", compare:"page_boundary", data:{}, index:0, job:null };
const format = value => Number(value).toLocaleString("en-US");
const ms = value => value == null ? "—" : Number(value).toFixed(2) + " ms";
const pct = (value, digits=1) => (100 * Number(value)).toFixed(digits) + "%";
const bytes = n => n == null ? "—" : n < 1024 ? n + " B" : n < 2**20 ?
    (n/1024).toFixed(1) + " KiB" : (n/2**20).toFixed(2) + " MiB";
const node = (name, text, css) => {
  const item = document.createElement(name);
  if (text != null) item.textContent = text;
  if (css) item.className = css;
  return item;
};
function details(items) {
  return Object.entries(items).map(([key, value]) => {
    const row = node("div", null, "row");
    row.append(node("dt", key),node("dd", value));
    return row;
  });
}
function error(message) {
  $("error").hidden = !message;
  $("error").textContent = message || "";
}
async function api(url, options) {
  const response = await fetch("/api/" + url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Request failed. Check your input.");
  return data;
}
function select(key, value) {
  for (const item of document.querySelectorAll("[data-" + key + "]"))
    item.classList.toggle("selected", item.dataset[key] === value);
}
function stop() {
  clearInterval(ui.timer);
  ui.timer = null;
  $("play").textContent = "▶  Play";
}
const stepsOf = run => run.events.filter(e => e.event_type === "token_step");
function plot(steps, seals, index) {
  const chart = $("chart"), width = 720;
  chart.replaceChildren();
  if (!steps.length) return;
  const scale = Math.max(...steps.map(e => e.step_latency_ms), 1);
  const x = i => i * width / Math.max(1, steps.length - 1);
  const y = e => 76 - 70 * e.step_latency_ms / scale;
  function shape(tag, attrs) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attrs)) el.setAttribute(key,value);
    chart.append(el);
  }
  for (const h of [6,41,76]) shape("path", {d:"M0 " + h + " H720",stroke:"#2c3a3c"});
  shape("polyline", {points:steps.map((e,i) => x(i)+","+y(e)).join(" "),stroke:"#9da6ff",fill:"none","stroke-width":2});
  for (const e of seals) {
    shape("path", {d:"M"+x(e.step)+" 0 V78",stroke:"#448874","stroke-dasharray":"3 4"});
    shape("circle", {cx:x(e.step),cy:y(e),r:4,fill:"#6de3c4"});
  }
  shape("path", {d:"M"+x(index)+" 0 V80",stroke:"#fff","stroke-width":2});
}
function render() {
  const live = ui.preset === "live";
  const bundle = live ? ui.live : ui.data[ui.preset];
  const name = $("backend").value, isPT = name === PT;
  const run = bundle?.runs[name] || {events:[]};
  const steps = stepsOf(run), seals = run.events.filter(e => e.event_type === "page_sealed");
  const idx = Math.min(Math.max(0, ui.index), Math.max(steps.length - 1, 0)), entry = steps[idx];
  const now = entry || run.events.at(-1);
  const atSeal = seals.some(e => e.step === idx);
  const finished = idx === steps.length - 1 && run.events.at(-1)?.event_type === "pages_released";
  const tail = now?.tail_length || 0, count = now?.physical_page_ids || [];
  $("status").textContent = live ? (run.status || "Ready") : "Recorded";
  $("source").textContent = live ? "Interactive · local GPU" :
    bundle ? "Recorded · " + bundle.revision.slice(0,7) : "No trace loaded";
  $("input").textContent = live ? "" : bundle?.prompt || "";
  $("custom").hidden = !live;
  $("format").textContent = isPT ? "INT8 + BF16" : "BF16";
  $("metrics").replaceChildren(...[
    [now ? format(now.committed_length) : "—","Cached tokens"],
    [now ? format(count.length) : "—", isPT ? "Sealed pages" : "BF16 pages"],
    [bytes(now?.live_cache_bytes),"Live cache"],
  ].map(([value,label]) => {
    const item = node("div", null, "metric");
    item.append(node("b",value), node("span",label));
    return item;
  }));
  const reserved = now?.reserved_page_count || 0;
  $("page-count").textContent = reserved + " reserved";
  const map = $("map");
  map.classList.toggle("dense", reserved > 8);
  const oldLength = map.children.length;
  const oldMapped = Number(map.dataset.used || 0);
  const blocks = Array.from({length:reserved},(_,i) => {
    const used = i < count.length;
    const tile = node("div",null,"block " + (used ? (isPT ? "sealed" : "bf16") : "empty"));
    tile.append(node("small","L" + i),node("span",used ? "P" + count[i] : "—"));
    tile.title = "Logical page " + i + (used ? " → physical page " + count[i] : " · unpublished");
    return tile;
  });
  map.replaceChildren(...blocks);
  map.dataset.used = count.length;
  if (oldLength !== reserved || oldMapped !== count.length)
    map.scrollTop = Math.max(0, (blocks[count.length-1]?.offsetTop || 0) - (blocks[0]?.offsetTop || 0) - Math.max(0,map.clientHeight-38));
  $("tail-name").textContent = isPT ? "Mutable BF16 tail" : "Current BF16 page";
  $("tail-count").textContent = tail + " / 64";
  $("tail").replaceChildren(...Array.from({length:64},(_,i)=>node("i",null,i<tail?"valid":"")));
  $("message").textContent = !entry ? "Start a run to inspect the cache." : atSeal ?
    "Page sealed after attention. The next token reads its INT8 values." :
    isPT ? "The current token attends to its live BF16 tail before sealing." :
    "FlashInfer reads the current BF16 page directly from the same arena.";
  $("latency").textContent = ms(entry?.step_latency_ms);
  $("timeline").max = Math.max(steps.length - 1, 1);
  $("timeline").value = idx;
  $("position").textContent = (steps.length ? idx + 1 : 0) + " / " + steps.length;
  for (const id of ["play","timeline","end"]) $(id).disabled = steps.length < 2 || !!ui.job;
  $("next").disabled = !seals.length || !!ui.job;
  $("next").textContent = seals.some(e => e.step > idx) ? "Next seal ↗" : "First seal ↶";
  $("next").hidden = !isPT;
  plot(steps, seals, idx);
  const forced = bundle?.mode === "teacher-forced replay";
  $("output-label").textContent = forced ? "Teacher-forced predictions" : "Model output";
  $("output").textContent = forced ?
    "Predicted token IDs\n" + steps.slice(Math.max(0,idx-17),idx+1).map(e=>e.sampled_token_id).join("  ") :
    entry?.output || "";
  $("output").scrollTop = $("output").scrollHeight;
  $("details").replaceChildren(...details({
    "Time to first token":ms(run.ttft_ms),"Median decode":ms(run.median_step_ms),
    "Reserved cache":bytes(now?.reserved_cache_bytes),
    "After release":finished ? bytes(run.events.at(-1).live_cache_bytes) : "—"
  }));
  $("note").textContent = live ? "Greedy generation stops at EOS. Live timings include trace capture." :
    bundle ? format(bundle.input_tokens) + " prompt tokens · " + bundle.mode +
    " · EOS disabled. Trace timings include instrumentation." : "Capture the paired presets to enable replay.";
}
function seek(index) { ui.index = index; render(); }
function play() {
  if (ui.timer) return stop();
  if (ui.index >= +$("timeline").max) seek(0);
  $("play").textContent = "Ⅱ  Pause";
  ui.timer = setInterval(() => {
    seek(ui.index+1);
    if (ui.index >= +$("timeline").max) stop();
  }, 125);
}
function jump() {
  const bundle = ui.preset === "live" ? ui.live : ui.data[ui.preset];
  const seals = bundle.runs[PT].events.filter(e => e.event_type === "page_sealed");
  stop();
  seek((seals.find(e => e.step > ui.index) || seals[0]).step);
}
async function startJob() {
  if (ui.job) return api("jobs/"+ui.job,{method:"DELETE"});
  stop();
  error("");
  const name = $("backend").value;
  const params = {prompt:$("prompt").value, max_new_tokens:+$("limit").value, backend:name};
  $("run").disabled = true;
  try {
    const {id} = await api("jobs",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(params)});
    ui.job = id;
    const run = {status:"loading", events:[]};
    ui.live = {runs:{[name]:run}};
    $("run").textContent = "Stop";
    $("backend").disabled = true;
    $("run").disabled = false;
    while (true) {
      const update = await api("jobs/"+id+"?offset="+run.events.length);
      const events = run.events.concat(update.events);
      Object.assign(run,update,{events});
      if (ui.view === "viewer" && ui.preset === "live") seek(Math.max(stepsOf(run).length-1,0));
      if (run.error) throw new Error(run.error);
      if (!["loading","running"].includes(run.status)) break;
      await new Promise(resolve=>setTimeout(resolve,140));
    }
  } finally {
    ui.job = null;
    $("run").textContent = "Generate ↗";
    $("backend").disabled = $("run").disabled = false;
    if (ui.view === "viewer") render();
  }
}
function compare() {
  const target = $("comparison"), key = ui.compare;
  const capacity = key === "capacity_512mib";
  const bundle = capacity ? ui.catalog.evidence["bench-capacity"] : ui.data[key];
  target.replaceChildren();
  if (!bundle) {
    target.append(node("p",capacity?"No completed 512 MiB admission run.":"No paired traces recorded.","panel"));
    return;
  }
  const pair = node("div",null,"pair"), metric = [];
  target.append(pair);
  for (const name of [PT,FI]) {
    const panel = node("article",null,"panel");
    panel.append(node("h2",name===PT?"PageTurn INT8":"FlashInfer BF16"));
    pair.append(panel);
    const row = capacity ? bundle.rows.find(r=>r.backend===name) : bundle.runs[name];
    if (!row || capacity && row.status !== "ok") {
      panel.append(node("p",row?.status || "No result","note"));
      continue;
    }
    const events = capacity ? [] : stepsOf(row);
    const last = events.at(-1);
    const live = capacity ? +row.live_cache_bytes : last.live_cache_bytes;
    metric.push(capacity ? +row.admitted : live);
    const fraction = capacity ? row.admitted/8 : live/bundle.runs[FI].memory.live_cache_bytes;
    const bar = node("div",null,"meter"), fill = node("i");
    fill.style.width = Math.min(100,100*fraction)+"%";
    bar.append(fill);
    const list = node("dl");
    list.append(...details({
      ...(capacity ? {"Pages reserved":row.reserved_request_pages, "Live cache":bytes(+row.live_cache_bytes),
        "Aggregate outputs / s":Number(row.tokens_per_second).toFixed(1)} :
        {"Cached tokens":format(last.committed_length), "Decode seals":row.events.filter(e=>e.event_type==="page_sealed").length}),
      "Pool reservation":bytes(capacity ? +row.reserved_cache_bytes : last.reserved_cache_bytes),
      "Attention workspace":bytes(capacity ? +row.workspace_bytes : row.memory.workspace_bytes),
      "Peak PyTorch allocation":bytes(capacity ? +row.peak_torch_allocated_bytes : row.peak_allocated_bytes),
      "Time to first token":ms(row.ttft_ms), "Median decode":ms(row.median_step_ms)
    }));
    panel.append(node("div",capacity ? row.admitted+" / 8" : bytes(live),"big"),
      node("p",capacity?"Requests admitted":"Live cache at final input","note"), bar, list);
  }
  const about = node("aside",null,"panel");
  if (metric.length === 2) {
    about.append(node("h2",capacity ? (metric[0]-metric[1])+" additional requests within 512 MiB" :
      pct(1-metric[0]/metric[1])+" less live cache at the final step"));
  }
  about.append(node("p",capacity ?
    "Each request reserves 8,192 input tokens and 256 outputs. The two backends ran sequentially at their own admitted batch sizes. The cache budget includes physically allocated tails and metadata. Attention workspace is separate." :
    "The same "+format(bundle.input_tokens)+" prompt tokens were replayed on one GPU in separate runs. " +
    (key==="long_context" ? "Both backends replay the same continuation." : "Each model picks its own continuation.") +
    " These measurements include tracing. Use Evidence for repeated timings.","note"));
  target.append(about);
}
function evidence() {
  const root = $("evidence");
  root.replaceChildren();
  function table(key,title,headers,makeRows,description,field="rows") {
    const section = node("article",null,"panel"), data = ui.catalog.evidence[key];
    if (field === "fp8" && !data?.fp8) return;
    root.append(section);
    section.append(node("h2",title));
    if (!data) {
      section.append(node("p","No completed release measurement in this checkout.","note"));
      return;
    }
    const holder = node("div",null,"table"), grid = node("table");
    const tr = node("tr");
    for (const h of headers) tr.append(node("th",h));
    grid.createTHead().append(tr);
    const body = grid.createTBody();
    for (const cells of makeRows(data[field])) {
      const row = node("tr");
      for (const cell of cells) {
        const td = Array.isArray(cell) ? node("td",cell[0],cell[1]) : node("td",cell);
        if (Array.isArray(cell) && cell[2]) td.style.background = cell[2];
        row.append(td);
      }
      body.append(row);
    }
    holder.append(grid);
    section.append(holder,node("p",description+" · "+data.revision.slice(0,7),"note"));
  }
  const delta = (n,good) => [(n>0?"+":"")+pct(n,3),good?"gain":"loss"];
  table("bench-decode","Median decode latency",["Context","Batch 1","Batch 2","Batch 4","Batch 8"],rows=>{
    const contexts = [...new Set(rows.map(r=>+r.prompt_length))].sort((a,b)=>a-b);
    return contexts.map(context=>[format(context),...[1,2,4,8].map(batch=>{
      const both = [PT,FI].map(backend=>rows.find(r=>+r.batch===batch && +r.prompt_length===context && r.backend===backend));
      if (!both[0] && !both[1]) return "—";
      if (both.some(r=>!r || r.status!=="ok"))
        return both.map(r=>r?.status==="ok" ? ms(r.median_step_ms) : r?.status || "missing").join(" / ");
      const ratio = both[1].median_step_ms/both[0].median_step_ms, gain = ratio>=1;
      return [both.map(r=>Number(r.median_step_ms).toFixed(2)).join(" / "),gain?"gain":"loss",
        "rgba("+(gain?"81,210,171":"234,133,96")+","+Math.min(.3,.04+Math.abs(1-ratio))+")"];
    })]);
  },"PageTurn / FlashInfer BF16 in milliseconds. Green means lower PageTurn latency. Orange means higher latency. Dashes mark unplanned cases. At 16,384 prompt tokens the next 255 steps use the non-split fallback");
  table("bench-decode","Memory at final input",["Case","Live INT8 + tail","Live BF16","Reduction","Peak PT","Peak FI"],rows=>
    rows.filter(r=>r.backend===PT).map(a=>{
      const b = rows.find(r=>r.case_id===a.case_id && r.backend===FI);
      if (a.status!=="ok" || b?.status!=="ok") return [a.case_id,a.status,b?.status||"missing","—","—","—"];
      return [a.case_id,bytes(+a.live_cache_bytes),bytes(+b.live_cache_bytes),pct(1-a.live_cache_bytes/b.live_cache_bytes),
        bytes(+a.peak_torch_allocated_bytes),bytes(+b.peak_torch_allocated_bytes)];
    }),"Peak columns include model weights, cache and PyTorch workspace allocations");
  table("eval-conditional-ppl","WikiText conditional perplexity",["Context","Windows","BF16","PageTurn","Change","Paired 95% CI"],rows=>
    rows.map(r=>[format(r.context_tokens),r.windows,(+r.bf16_ppl).toFixed(3),(+r.pageturn_ppl).toFixed(3),
      delta(+r.relative_ppl_change,+r.relative_ppl_change<=.02),pct(r.paired_ci_low,3)+" to "+pct(r.paired_ci_high,3)]),
      "Held-out WikiText-2 raw windows with 256 continuation tokens each. Orange marks a relative increase above 2%");
  table("eval-retrieval","RULER retrieval",["Task","Budget","BF16","PageTurn","Lost","Gained","Net failures","Paired 95% CI","Baseline"],rows=>
    rows.map(r=>[r.task,format(r.budget),pct(r.bf16_accuracy),pct(r.pageturn_accuracy),r.bf16_only,r.pageturn_only,
      [r.bf16_only-r.pageturn_only,r.bf16_only-r.pageturn_only>2?"loss":"gain"],
      pct(r.paired_ci_low)+" to "+pct(r.paired_ci_high),
      +r.bf16_accuracy < .7 ? ["Below 70%","loss"] : "≥ 70%"]),
      "64 paired prompts per cell, Qwen chat formatting and the official substring metric. Orange marks over two net additional failures or a weak BF16 baseline");
  table("eval-conditional-ppl","Optional FP8 · conditional perplexity",["Context","BF16","E4M3FN","Change","Paired 95% CI"],rows=>
    rows.map(r=>[format(r.context_tokens),(+r.bf16_ppl).toFixed(3),(+r.fp8_ppl).toFixed(3),
      delta(+r.relative_ppl_change,+r.relative_ppl_change<=.02),pct(r.paired_ci_low,2)+" to "+pct(r.paired_ci_high,2)]),
      "FlashInfer E4M3FN with fixed K and V scales. Orange marks an increase over 2%","fp8");
  table("eval-retrieval","Optional FP8 · RULER retrieval",["Task","Budget","BF16","E4M3FN","Lost","Gained","Net failures","Paired 95% CI"],rows=>
    rows.map(r=>[r.task,format(r.budget),pct(r.bf16_accuracy),pct(r.fp8_accuracy),r.bf16_only,r.fp8_only,
      [r.bf16_only-r.fp8_only,r.bf16_only-r.fp8_only>2?"loss":"gain"],pct(r.paired_ci_low,2)+" to "+pct(r.paired_ci_high,2)]),
      "The same 64 prompts in each cell. Orange marks more than two additional failures","fp8");
}
async function navigate(view) {
  stop();
  error("");
  ui.view = view;
  select("view",view);
  for (const where of ["viewer","compare","evidence"]) $(where).hidden = where !== view;
  $("title").textContent = {viewer:"Inside the KV cache",compare:"Two ways to store history",evidence:"Measured results"}[view];
  if (view === "viewer") return render();
  $("source").textContent = "Recorded runs · single GPU";
  ui.catalog = await api("catalog");
  if (ui.view === "compare") compare();
  if (ui.view === "evidence") evidence();
}
function preset(name) {
  stop();
  error("");
  ui.preset = name;
  select("preset",name);
  seek(name==="live" ? Math.max(0, stepsOf(ui.live?.runs[$("backend").value] || {events:[]}).length-1) : name==="page_boundary" ? 39 : 100);
}
async function init() {
  ui.catalog = await api("catalog");
  if (ui.catalog.gpu) $("gpu").textContent = ui.catalog.gpu.replace("NVIDIA GeForce ","") + " · SM" + ui.catalog.sm;
  for (const key of ui.catalog.presets) ui.data[key] = await api("trace/"+key);
  for (const el of document.querySelectorAll("[data-view]")) el.onclick = ()=>navigate(el.dataset.view).catch(e=>error(e.message));
  for (const el of document.querySelectorAll("[data-preset]")) {
    el.disabled = el.dataset.preset !== "live" && !ui.data[el.dataset.preset];
    el.onclick = ()=>preset(el.dataset.preset);
  }
  for (const el of document.querySelectorAll("[data-compare]")) {
    el.onclick = ()=>{ ui.compare = el.dataset.compare; select("compare",ui.compare); compare(); };
  }
  $("play").onclick = play;
  $("end").onclick = ()=>{ stop(); seek(+$("timeline").max); };
  $("timeline").oninput = e=>{stop(); seek(+e.target.value);};
  $("next").onclick = jump;
  $("backend").onchange = ()=>{stop(); render();};
  $("run").onclick = ()=>startJob().catch(e=>error(e.message));
  preset(ui.catalog.presets[0] || "live");
}
init().catch(e=>error(e.message));
