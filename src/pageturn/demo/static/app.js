import { $, PT, api, count, escape, icon, metric, mib, ms, presets, table, trace, version } from "./common.js";
import { drawMap } from "./map.js";
import { compare, evidence } from "./results.js";

const views = ["explore", "compare", "evidence"];
const status = {
  request_admitted: "Request admitted", prefill_complete: "Prefill complete",
  token_step: "Token appended", page_sealed: "Page sealed",
  request_completed: "Request complete", request_cancelled: "Cancelled", pages_released: "Pages released",
};
let catalog, bundle, run, cursor = 0, frames = [], boundaries = [];
let timer, mode = "recorded", liveJob, pending = false, serial = 0;

function message(id, text) {
  $(id).textContent = text || "";
  $(id).hidden = !text;
}

function failure(error) {
  message("busy");
  message("error", error.message || String(error));
}

function stop() {
  clearTimeout(timer);
  timer = null;
  $("play").innerHTML = icon("play");
  $("play").setAttribute("aria-label", "Play");
  $("play").title = "Play (Space)";
}

// A token_step is already post-seal. Present the following page_sealed
// annotation in the same frame, retaining the token ID and decoded text.
function indexEvents(events) {
  let output = "";
  frames = [];
  boundaries = [];
  for (const event of events) {
    output = event.output ?? output;
    if (event.event_type === "page_sealed") {
      const last = frames.at(-1);
      if (last?.event_type === "token_step" && last.step === event.step) {
        frames[frames.length - 1] = { ...last, ...event };
        continue;
      }
    }
    if (event.event_type === "token_step" && event.committed_length % 64 === 0)
      boundaries.push(frames.length);
    frames.push({ ...event, output });
  }
  const max = Math.max(1, frames.length - 1);
  $("timeline").max = max;
  $("markers").innerHTML = boundaries.map(i =>
    `<span style="left:${100 * i / max}%" title="${count(frames[i].committed_length)} cached tokens"></span>`
  ).join("");
}

function details() {
  const e = frames[cursor];
  if (!e || !$("details").parentElement.open) return;
  const rows = e.physical_page_ids.map((id, i) => [i, id,
    e.backend === PT || i < e.physical_page_ids.length - 1 ? 64 : e.tail_length]);
  $("details").innerHTML = `<dl class="metrics">
    ${metric("Reserved pages", count(e.reserved_page_count))}
    ${metric("Cache arena", count(e.reserved_cache_bytes) + " B")}
    ${metric("Live KV", count(e.live_cache_bytes) + " B")}
    ${metric("Active splits", count(e.active_split_count))}
    ${metric("Sampled token ID", count(e.sampled_token_id))}
    ${metric("Median decode", ms(run.median_step_ms))}
    </dl>
    <p>${e.backend === PT ? "The BF16 tail occupies its own slot. A full tail becomes an INT8 page after attention." :
      "FlashInfer stores every page in BF16. The final mapped page includes the current token."}
      Only committed mappings appear here. The cache arena remains allocated when a request ends.</p>
    ${rows.length ? table(["Logical page", "Physical page", "Tokens"], rows) : "<p>No mapped pages.</p>"}
    <p class="mono">${escape(e.event_type)} · Run ${escape(e.run_id)} · Config ${escape(e.config_hash)}</p>`;
}

function show(index, animate = false) {
  cursor = Math.max(0, Math.min(index, frames.length - 1));
  const e = frames[cursor];
  if (!e) return;
  const timeline = $("timeline");
  timeline.value = cursor;
  timeline.style.setProperty("--progress", (100 * cursor / timeline.max) + "%");
  timeline.setAttribute("aria-valuetext",
    `${status[e.event_type]}, ${count(e.committed_length)} cached tokens, step ${e.step + 1}`);
  const seal = e.event_type === "page_sealed";
  $("event").textContent = status[e.event_type] + (seal ? ` · L${e.logical_page} → P${e.physical_page}` : "");
  $("event").classList.toggle("seal", seal);
  $("marker-key").textContent = e.backend === PT ? "Page seal" : "Page full";
  $("position").textContent = `Step ${count(e.step + 1)} / ${count(bundle.steps)}`;
  for (const id of ["timeline", "play", "speed", "end", "prev", "next", "prevBoundary", "nextBoundary"])
    $(id).disabled = pending || frames.length < 2;
  $("prev").disabled ||= cursor === 0;
  $("next").disabled ||= cursor === frames.length - 1;
  $("end").disabled ||= $("next").disabled;
  $("prevBoundary").disabled ||= !boundaries.some(i => i < cursor);
  $("nextBoundary").disabled ||= !boundaries.some(i => i > cursor);
  drawMap(e, animate);
  $("metrics").innerHTML =
    metric("Cached tokens", count(e.committed_length)) +
    (e.backend === PT ? metric("Sealed pages", count(e.sealed_page_count)) :
      metric("Mapped pages", count(e.physical_page_ids.length))) +
    metric(e.backend === PT ? "BF16 tail" : "Last page", count(e.tail_length) + " / 64") +
    metric("Live KV", mib(e.live_cache_bytes), count(e.live_cache_bytes) + " bytes") +
    metric("Step latency", ms(e.step_latency_ms)) +
    metric("First token", ms(run.ttft_ms), "Time to first token for this run");
  const teacher = Boolean(bundle.continuation_sha256);
  $("output-title").textContent = teacher ? "Teacher-forced replay" : "Generated text";
  const output = $("output");
  output.textContent = teacher ? "The recorded continuation supplies the next token. " +
    (e.sampled_token_id == null ? "" : "Model prediction ID " + count(e.sampled_token_id) + ".") :
    e.output || "Waiting for the first prediction…";
  if (document.activeElement !== output) output.scrollTop = animate ? output.scrollHeight : 0;
  $("scroll-hint").hidden = output.scrollHeight <= output.clientHeight;
  details();
}

function seek(target) {
  if (pending) return;
  stop();
  show(target, true);
}

function jump(direction) {
  const to = direction < 0 ? boundaries.findLast(i => i < cursor) : boundaries.find(i => i > cursor);
  if (to !== undefined) seek(to);
}

function play() {
  if (timer) return stop();
  if (pending || frames.length < 2) return;
  if (cursor === frames.length - 1) show(0, true);
  $("play").innerHTML = icon("pause");
  $("play").setAttribute("aria-label", "Pause");
  $("play").title = "Pause (Space)";
  function schedule() {
    if (cursor === frames.length - 1) return stop();
    const delay = frames[cursor].event_type === "token_step" ? 100 : 510;
    timer = setTimeout(() => {
      show(cursor + 1, true);
      schedule();
    }, delay / Number($("speed").value));
  }
  schedule();
}

function reset() {
  stop();
  frames = [];
  $("slabs").replaceChildren();
  $("atlas").hidden = $("generation").hidden = true;
  message("notice");
  message("error");
}

function display(index, animate) {
  $("atlas").hidden = $("generation").hidden = false;
  $("input").textContent = bundle.prompt;
  $("input-title").textContent = bundle.continuation_sha256 ? "Input source" : "Input prompt";
  $("provenance").textContent = mode === "recorded" ?
    `${version(bundle)} · ${bundle.mode} · ${bundle.revision.slice(0, 8)} · ${bundle.run_id} · Illustrative timing only` :
    "Local run · " + bundle.run_id + " · Interactive timings include instrumentation.";
  indexEvents(run.events);
  show(index, animate);
}

async function replay(samePosition = false) {
  const request = ++serial;
  const target = cursor;
  reset();
  const name = $("preset").value;
  if (!name) {
    message("notice", "No recordings found. Choose Live GPU or record a paired trace.");
    return;
  }
  message("notice", "Loading trace…");
  try {
    const data = await trace(name);
    if (request !== serial) return;
    bundle = data;
    run = data.runs[$("backend").value];
    $("workload").textContent = `${version(data)} · Qwen2.5-1.5B · ${count(data.input_tokens)} prompt + ${data.steps} steps`;
    message("notice");
    // Begin paused on a useful snapshot with both mapped pages and a partial tail.
    display(samePosition ? target : Math.min(107, data.steps), false);
  } catch (error) {
    if (request === serial) failure(error);
  }
}

function selectMode(next) {
  if (pending) return;
  serial++;
  reset();
  mode = next;
  const live = mode === "live";
  $("recorded").setAttribute("aria-pressed", String(!live));
  $("live").setAttribute("aria-pressed", String(live));
  $("model-field").hidden = $("request").hidden = !live;
  $("preset-field").hidden = live;
  $("workload").textContent = live ? "Local worker · one request at a time" : "";
  if (live) {
    message("notice", "Ready for a live run. The first request loads the model.");
    $("environment").textContent = "Local worker";
  } else {
    $("environment").textContent = catalog.environment;
    replay();
  }
}

function lock(active) {
  pending = active;
  for (const id of ["live", "recorded", "backend", "model", "limit", "prompt"])
    $(id).disabled = active;
  $("generate").hidden = active;
  $("cancel").hidden = !active;
  $("cancel").disabled = active && !liveJob;
}

async function cancel() {
  if (!liveJob) return;
  $("cancel").disabled = true;
  message("notice", "Cancellation requested. Waiting for the worker to release pages…");
  try {
    await api("/api/jobs/" + liveJob, { method: "DELETE" });
  } catch (error) {
    $("cancel").disabled = false;
    failure(error);
  }
}

async function generate(event) {
  event.preventDefault();
  if (pending || mode !== "live") return;
  reset();
  const body = {
    backend: $("backend").value, model: $("model").value,
    prompt: $("prompt").value, max_new_tokens: Number($("limit").value),
  };
  const events = [];
  lock(true);
  message("notice", "Starting live request…");
  try {
    const handle = await api("/api/jobs", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    liveJob = handle.id;
    $("cancel").disabled = false;
    bundle = { prompt: body.prompt, steps: body.max_new_tokens, run_id: liveJob };
    while (true) {
      const result = await api(`/api/jobs/${liveJob}?offset=${events.length}`);
      const active = ["loading", "running"].includes(result.status);
      run = { ...result, events };
      // Polls can contain several real commits. Preserve their order and seal annotations.
      const before = events.length;
      events.push(...result.events);
      if (events.length > before) {
        const begin = frames.length;
        indexEvents(events);
        const end = frames.length;
        for (let i = Math.max(0, Math.min(begin, end - 1)); i < end; i++) {
          if (i === begin || !begin) display(i, true);
          else show(i, true);
          if (frames[i].event_type === "page_sealed" || i < end - 1)
            await new Promise(resolve => setTimeout(resolve, frames[i].event_type === "page_sealed" ? 150 : 18));
        }
      }
      if (!active) {
        if (result.status === "failed") throw Error(result.error || "Live run failed.");
        message("notice", result.status === "cancelled" ? "Run cancelled. Replay the recorded steps below." :
          "Live run complete. Replay this run below.");
        break;
      }
      if (!$("cancel").disabled)
        message("notice", result.status === "loading" ? "Loading model on the local GPU…" : "Generating on the local GPU…");
      await new Promise(resolve => setTimeout(resolve, 70));
    }
  } catch (error) {
    message("notice");
    failure(error);
  } finally {
    liveJob = null;
    lock(false);
    if (frames.length) {
      bundle.steps = frames.at(-1).step + 1;
      show(frames.length - 1);
    }
  }
}

function navigate() {
  const id = location.hash.slice(1);
  const selected = views.includes(id) ? id : "explore";
  if (!catalog) return;
  stop();
  message("error");
  for (const view of views) {
    $(view).hidden = view !== selected;
    const link = document.querySelector(`nav a[href="#${view}"]`);
    if (view === selected) {
      link.setAttribute("aria-current", "page");
      document.title = "PageTurn · " + link.textContent;
    } else link.removeAttribute("aria-current");
  }
  $("environment").textContent = mode === "live" && selected === "explore" ? "Local worker" : catalog.environment;
  if (selected === "compare") compare(catalog).catch(failure);
  if (selected === "evidence") evidence(catalog);
  window.scrollTo(0, 0);
}

function shortcuts(event) {
  if (event.altKey || event.ctrlKey || event.metaKey || $("shortcuts").open ||
    event.target.matches("input, textarea, select, [contenteditable]")) return;
  if (event.key === "?") return $("shortcuts").showModal();
  if ($("explore").hidden || !frames.length || pending) return;
  if (event.key === " " && event.target.closest("button,a,summary")) return;
  const action = {
    " ": play, Home: () => seek(0), End: () => seek(frames.length - 1),
    ArrowLeft: () => event.shiftKey ? jump(-1) : seek(cursor - 1),
    ArrowRight: () => event.shiftKey ? jump(1) : seek(cursor + 1),
  }[event.key];
  if (action) {
    event.preventDefault();
    action();
  }
}

async function init() {
  for (const el of document.querySelectorAll("[data-icon]"))
    el.insertAdjacentHTML("afterbegin", icon(el.dataset.icon));
  $("help").onclick = () => $("shortcuts").showModal();
  document.addEventListener("keydown", shortcuts);
  document.addEventListener("visibilitychange", () => { if (document.hidden) stop(); });
  catalog = await api("/api/catalog");
  const options = names => names.map(name => new Option(presets[name], name));
  $("preset").replaceChildren(...options(catalog.presets));
  $("comparison").replaceChildren(...options([...catalog.presets, "capacity_512mib"]));
  if (catalog.release?.["bench-capacity"])
    $("comparison").add(new Option(presets.capacity_legacy, "capacity_legacy"));
  if (catalog.release?.["bench-decode"])
    $("dataset").add(new Option("v1.1 · Decode", "release-decode"), 1);
  if (catalog.release?.["eval-conditional-ppl"] && catalog.release?.["eval-retrieval"])
    $("dataset").add(new Option("v1.1 · Quality", "release-quality"), 1);
  if (!catalog.cases.length) $("dataset").value = "decode";
  $("live").onclick = () => selectMode("live");
  $("recorded").onclick = () => selectMode("recorded");
  $("preset").onchange = () => replay();
  $("model").onchange = () => selectMode("live");
  $("backend").onchange = () => mode === "live" ? selectMode("live") : replay(true);
  $("play").onclick = play;
  $("timeline").oninput = event => seek(Number(event.target.value));
  $("prev").onclick = () => seek(cursor - 1);
  $("next").onclick = () => seek(cursor + 1);
  $("prevBoundary").onclick = () => jump(-1);
  $("nextBoundary").onclick = () => jump(1);
  $("end").onclick = () => seek(frames.length - 1);
  $("details").parentElement.ontoggle = details;
  $("request").onsubmit = generate;
  $("cancel").onclick = cancel;
  $("comparison").onchange = () => compare(catalog).catch(failure);
  $("dataset").onchange = () => evidence(catalog);
  window.addEventListener("hashchange", navigate);
  message("busy");
  navigate();
  await replay();
}

init().catch(failure);
