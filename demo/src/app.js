import { openBlood } from "./blood.js";
import { toInput } from "./input.js";
import { judge, lettersRead } from "./letters.js";

const $ = (id) => document.getElementById(id);
const body = document.body;
const PAUSE_MS = 1600;
const REPLAY_MS = 1600;
const IMAGE_LIMIT_MS = 20000;
const KEPT = 3;
const NO_MODEL = "This browser can’t run the model. Here is one it read earlier.";

let page;
let meta;
let labels;
let unread;
let reader;
let current;
let timer;
let busy = false;
const past = [];

async function get(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return response;
}

const json = async (path) => (await get(path)).json();
const picture = async (path) =>
  (await get(path, { signal: AbortSignal.timeout(IMAGE_LIMIT_MS) })).blob();

async function counted(path, count) {
  const response = await get(path);
  const chunks = [];
  const stream = response.body.getReader();
  for (let part = await stream.read(); !part.done; part = await stream.read()) {
    chunks.push(part.value);
    count(part.value.length);
  }
  return new Uint8Array(await new Blob(chunks).arrayBuffer());
}

function button(label, enabled) {
  const next = $("next");
  const focused = document.activeElement === next;
  next.textContent = label;
  next.disabled = !enabled;
  if (enabled && focused) next.focus();
}

function say(state, verdict) {
  body.dataset.state = state;
  $("verdict").textContent = verdict;
}

function sayQuietly(state, verdict) {
  const hidden = document.createElement("span");
  hidden.ariaHidden = "true";
  hidden.textContent = verdict;
  body.dataset.state = state;
  $("verdict").replaceChildren(hidden);
}

function progress(share) {
  const percent = Math.min(100, Math.round(share * 100));
  body.style.setProperty("--done", `${percent}%`);
  $("bar").setAttribute("aria-valuenow", percent);
}

function place(letter) {
  const item = document.createElement("li");
  item.style.setProperty("--x", `${letter.at * 100}%`);
  const shown = document.createElement("b");
  shown.textContent = letter.c;
  item.append(shown);
  $("read").append(item);
}

function mark(truth, read) {
  const result = judge(read, truth);
  [...$("read").children].forEach((item, i) => {
    item.className = result.off[i] ? "off" : "ok";
  });
  $("cap").alt = `Generated captcha: ${truth}`;
  return result;
}

function replayFinishedRead(letters) {
  $("read").replaceChildren();
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
    letters.forEach(place);
    return;
  }
  return new Promise((done) => {
    const began = performance.now();
    let placed = 0;
    const frame = (now) => {
      const passed = Math.max(0, Math.min(1, (now - began) / REPLAY_MS));
      body.style.setProperty("--at", `${passed * 100}%`);
      while (placed < letters.length && letters[placed].at <= passed) place(letters[placed++]);
      if (passed < 1) requestAnimationFrame(frame);
      else done();
    };
    requestAnimationFrame(frame);
  });
}

function remember(captcha) {
  past.unshift(captcha);
  for (const old of past.splice(KEPT)) URL.revokeObjectURL(old.url);
  $("past").replaceChildren(
    ...past.map(({ url, truth, read, right }) => {
      const item = document.createElement("li");
      item.className = "mini";
      const image = new Image(240, 80);
      image.src = url;
      image.alt = `Generated captcha: ${truth}`;
      const shown = document.createElement("b");
      if (right) shown.textContent = `${read} ✓`;
      else {
        const struck = document.createElement("s");
        struck.textContent = read || "nothing";
        shown.append(struck, " ✗");
      }
      item.append(image, shown);
      return item;
    }),
  );
  $("before").hidden = false;
}

async function draw() {
  if (!unread.length) unread = Object.keys(labels);
  const at = Math.floor(Math.random() * unread.length);
  const blob = await picture(`captchas/${unread[at]}`);
  const [name] = unread.splice(at, 1);
  return { truth: labels[name], blob, url: URL.createObjectURL(blob) };
}

async function readOne() {
  if (!reader || busy) return;
  busy = true;
  clearTimeout(timer);
  button("Reading", false);
  let succeeded = false;
  try {
    const captcha = current.read === undefined ? current : await draw();
    const letters = lettersRead(reader.run(await toInput(captcha.blob, meta.input)), meta.alphabet);
    if (current !== captcha) remember(current);
    current = captcha;
    $("cap").src = captcha.url;
    $("cap").alt = "Generated captcha";
    body.style.setProperty("--at", "0%");
    sayQuietly("reading", "Reading");
    await replayFinishedRead(letters);
    captcha.read = letters.map((l) => l.c).join("");
    const result = mark(captcha.truth, captcha.read);
    captcha.right = result.right;
    say(result.right ? "right" : "wrong", result.verdict);
    succeeded = true;
  } catch {
    $("auto").checked = false;
    $("read").replaceChildren();
    say("failed", "Could not read this captcha.");
  }
  busy = false;
  button(succeeded ? "Read another" : "Try again", true);
  if (succeeded && $("auto").checked) timer = setTimeout(readOne, PAUSE_MS);
}

function showSaved() {
  const { letters, truth } = page.first;
  $("read").replaceChildren();
  letters.forEach(place);
  mark(truth, letters.map((l) => l.c).join(""));
  say("no", NO_MODEL);
}

async function download() {
  let received = 0;
  const count = (bytes) => {
    received += bytes;
    progress(received / page.bytes);
  };
  const [wasm, model, description, truths, blob] = await Promise.all([
    counted("blood/engine.wasm", count),
    counted("model/model-int8.ctcr", count),
    json("model/model.json"),
    json("captchas/labels.json"),
    picture("first.png"),
  ]);
  return { wasm, model, description, truths, blob };
}

const capable = () =>
  typeof WebAssembly === "object" &&
  typeof OffscreenCanvas === "function" &&
  typeof createImageBitmap === "function";

async function load() {
  say("loading", "Loading the model");
  button("Loading", false);
  progress(0);
  let files;
  try {
    page = await json("page.json");
    if (!capable()) return showSaved();
    files = await download();
  } catch {
    say("failed", "Could not load the model.");
    button("Try again", true);
    return;
  }
  const { wasm, model, description, truths, blob } = files;
  try {
    meta = description;
    await toInput(blob, meta.input);
    reader = await openBlood(wasm, model);
  } catch {
    return showSaved();
  }
  labels = truths;
  unread = Object.keys(labels).filter((name) => name !== page.first.name);
  current = { truth: page.first.truth, blob, url: URL.createObjectURL(blob) };
  say("ready", "Ready.");
  button("Read this one", true);
  if ($("auto").checked) readOne();
}

$("next").addEventListener("click", () => (reader ? readOne() : load()));
$("auto").addEventListener("change", () => {
  clearTimeout(timer);
  if ($("auto").checked) readOne();
});
load();
