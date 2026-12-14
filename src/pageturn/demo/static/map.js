import { $, PT, count } from "./common.js";

const motion = matchMedia("(prefers-reduced-motion: reduce)");
const pad = x => String(x).padStart(2, "0");

// An 8 × 8 projection, one diamond per committed token in this logical page.
function slab() {
  const element = document.createElement("div");
  element.className = "slab";
  element.setAttribute("role", "listitem");
  const cells = Array.from({ length: 64 }, (_, index) => {
    const a = index % 8, b = Math.floor(index / 8);
    return `<path d="M${116 + (a - b) * 13.5} ${8 + (a + b) * 7}l13.5 7 -13.5 7 -13.5 -7Z"/>`;
  });
  element.innerHTML = `<svg viewBox="0 0 232 145" aria-hidden="true">
    <path class="shadow" d="M8 78 116 22 224 78 116 134Z"/>
    <g class="sides"><path d="M8 64 116 120V130L8 74Z"/><path d="M116 120 224 64V74L116 130Z"/></g>
    <g class="cells">${cells.join("")}</g>
    <path class="rim" d="M8 64 116 8 224 64 116 120Z"/>
  </svg><strong></strong><small></small>`;
  return element;
}

function pages(event) {
  const tail = event.tail_length;
  const compressed = event.backend === PT;
  const total = event.reserved_page_count;
  const ids = event.physical_page_ids;
  const shown = compressed ? 3 : 4;
  const start = Math.max(0, ids.length - shown);
  const result = [];
  for (let i = start; i < Math.min(start + shown, total); i++) {
    const mapped = i < ids.length;
    const live = mapped && !compressed && i === ids.length - 1;
    const text = mapped ? `L${pad(i)} → P${pad(ids[i])}` : `L${pad(i)}`;
    const used = !mapped ? 0 : live ? tail : 64;
    result.push({
      index: i,
      state: !mapped ? "reserved" : compressed ? "packed" : "float",
      used, text,
      caption: !mapped ? "Reserved" : compressed ? "Sealed · INT8" : `${used} / 64 · BF16`,
    });
  }
  if (compressed && event.event_type !== "pages_released") {
    result.push({
      index: "tail", state: "float", used: tail, text: "BF16 tail",
      caption: `${tail} / 64 tokens`,
    });
  }
  return { result, start, total };
}

function paint(element, page, animate, seal) {
  const { index, used, state, text, caption } = page;
  const fresh = element.dataset.index !== String(index);
  const countChanged = Number(element.dataset.used) !== used;
  const sealed = seal && index === seal.logical_page;
  const stateChanged = element.dataset.state !== state;
  if (!fresh && !stateChanged && !countChanged && !sealed) return;
  element.dataset.index = String(index);
  element.dataset.used = String(used);
  element.dataset.state = state;
  element.querySelector("strong").textContent = text;
  element.querySelector("small").textContent = caption;
  element.setAttribute("aria-label", text.replace("L", "Logical page ").replace(" → P", ", physical page ") +
    ", " + caption);
  const svg = element.querySelector("svg");
  const cells = element.querySelector(".cells").children;
  for (let i = 0; i < 64; i++) {
    cells[i].classList.toggle("occupied", i < used);
  }
  if (!animate || motion.matches) return;
  if (sealed || fresh) {
    svg.animate([
      { transform: "translateY(-8px)", opacity: 0.4 },
      { transform: "translateY(0)", opacity: 1 },
    ], { duration: 190, easing: "ease-out" });
  }
  if (sealed) {
    element.querySelector(".rim").animate([
      { stroke: "#bc6400", strokeWidth: "5px" }, { stroke: "#efa126", strokeWidth: "3px" }, {},
    ], { duration: 470 });
  } else if (countChanged && used && state === "float") {
    cells[used - 1].animate([{ fill: "#194ada" }, {}], { duration: 250 });
  }
}

export function drawMap(event, animate) {
  const holder = $("slabs");
  const { result, start, total } = pages(event);
  const seal = event.event_type === "page_sealed" ? event : null;
  $("sealed-key").hidden = event.backend !== PT;
  $("window").textContent = total > result.length - Number(event.backend === PT)
    ? `L${pad(start)}–L${pad(start + result.length - 1 - Number(event.backend === PT))} of ${count(total)} reserved`
    : `${count(total)} reserved ${total === 1 ? "page" : "pages"}`;
  holder.classList.toggle("released", result.length === 0);
  if (!result.length) {
    if (animate && !motion.matches && holder.firstElementChild?.classList.contains("slab")) {
      const ghost = holder.cloneNode(true);
      ghost.removeAttribute("id");
      ghost.setAttribute("aria-hidden", "true");
      ghost.className = "ghost";
      holder.before(ghost);
      const release = ghost.animate([{}, { opacity: 0, transform: "translateY(10px)" }], { duration: 180 });
      release.onfinish = () => ghost.remove();
    }
    holder.innerHTML = "<p>All pages released<br><small>Live cache returned to zero</small></p>";
    return;
  }
  if (holder.childElementCount !== result.length || holder.firstElementChild.tagName === "P") {
    holder.replaceChildren(...result.map(slab));
  }
  result.forEach((page, i) => paint(holder.children[i], page, animate, seal));
}
