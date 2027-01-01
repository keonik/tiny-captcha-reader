import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { brotliCompressSync } from "node:zlib";
import * as playwright from "playwright";
import { serve } from "../bench/serve.mjs";

const [kind = "chromium", shots] = process.argv.slice(2);
const root = fileURLToPath(new URL("..", import.meta.url));
const dist = join(root, "demo/dist");
const POOL_SEED = 7_654_321;
const TRAINING_SEED = 20_260_101;
const WRONG_IN_TEST_SPLIT = Number(process.env.WRONG_INDEX ?? -1);
const NEAR = 0.025;
const sizes = {
  "phone-320": { viewport: { width: 320, height: 640 }, deviceScaleFactor: 2, hasTouch: true, isMobile: true },
  "phone-390": { viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, hasTouch: true, isMobile: true },
  desktop: { viewport: { width: 1280, height: 860 } },
};

const drawn = (seed, indices, save) =>
  JSON.parse(
    execFileSync(
      "uv",
      ["run", "python", "demo/spans.py", String(seed), "test", indices.join(","), ...(save ? [save] : [])],
      { cwd: root },
    ),
  );
const pool = Object.keys(JSON.parse(readFileSync(join(dist, "captchas/labels.json"), "utf8")));
const truths = drawn(POOL_SEED, pool.map((name) => Number.parseInt(name, 10)));
const labels = JSON.parse(readFileSync(join(dist, "captchas/labels.json"), "utf8"));
const redrawnDifferently = pool.filter((name) => truths[name].label !== labels[name]);
if (redrawnDifferently.length) throw new Error(`positions are for other captchas: ${redrawnDifferently[0]}`);
const scratch = mkdtempSync(join(tmpdir(), "captcha-smoke-"));
const misread = WRONG_IN_TEST_SPLIT < 0 ? [] : Object.entries(drawn(TRAINING_SEED, [WRONG_IN_TEST_SPLIT], scratch));
const [[wrongName, wrong] = []] = misread;
const wrongImage = wrongName && readFileSync(join(scratch, wrongName));
if (!wrong) console.log("wrong read not tried: set WRONG_INDEX to a test captcha this model misreads");

const server = await serve(dist);
const browser = await playwright[kind].launch(kind === "chromium" ? { channel: "chromium" } : {});
const problems = [];
const check = (ok, what) => ok || problems.push(what);
if (shots) mkdirSync(shots, { recursive: true });

async function open(label, options, { before, aborting = false } = {}) {
  const context = await browser.newContext(options);
  const page = await context.newPage();
  const requests = [];
  page.on("console", (m) => m.type() === "error" && !aborting && problems.push(`${label}: ${m.text()}`));
  page.on("pageerror", (e) => problems.push(`${label}: ${e.message}`));
  page.on("request", (r) => {
    const url = r.url();
    if (url.startsWith(server.url)) requests.push(new URL(url).pathname.slice(1) || "index.html");
    else if (!/^(blob|data):/.test(url)) problems.push(`${label}: left for ${url}`);
  });
  await page.exposeFunction("violated", (what) => problems.push(`${label}: policy refused ${what}`));
  await page.addInitScript(() =>
    addEventListener("securitypolicyviolation", (e) =>
      window.violated(`${e.violatedDirective} ${e.blockedURI} ${e.sourceFile}:${e.lineNumber}`),
    ),
  );
  await page.addInitScript(() =>
    addEventListener("DOMContentLoaded", () =>
      new MutationObserver(() => {
        const live = !document.querySelector("#next").disabled;
        if (document.body.dataset.state === "reading" && live) window.liveDuringReplay = true;
      }).observe(document.body, { attributes: true, childList: true, subtree: true }),
    ),
  );
  await before?.(page);
  await page.goto(server.url);
  return { context, page, requests };
}

const state = (page, ...names) =>
  page.waitForFunction((n) => n.includes(document.body.dataset.state), names, { timeout: 60000 });
const done = (page) => state(page, "right", "wrong");
const text = (page, selector) => page.textContent(selector);
const fetchedCaptchas = (requests) => requests.filter((r) => /captchas\/.*\.png$/.test(r)).length;

async function look(page, label) {
  const { wide, outside, crowded } = await page.evaluate(() => {
    const width = document.documentElement.clientWidth;
    const boxes = [...document.querySelectorAll("#read li b")].map((b) => b.getBoundingClientRect());
    return {
      wide: document.documentElement.scrollWidth - width,
      outside: boxes.some((b) => b.left < 0 || b.right > width),
      crowded: boxes.some((b, i) => i && b.left < boxes[i - 1].right - 1),
    };
  });
  check(wide <= 0, `${label}: ${wide}px wider than the screen`);
  check(!outside, `${label}: a letter is off the screen`);
  check(!crowded, `${label}: letters overlap`);
  if (!shots) return;
  await page.waitForTimeout(100);
  const found = problems.length;
  await page.screenshot({ path: join(shots, `${label}.png`) });
  await page.waitForTimeout(100);
  problems.length = found;
}

const buttonTop = (page) =>
  page.evaluate(() => Math.round(document.querySelector("#next").getBoundingClientRect().top + scrollY));
const stayed = (tops, label) =>
  check(new Set(Object.values(tops)).size === 1, `${label}: the button moved ${JSON.stringify(tops)}`);
const nothingLeft = async (page, label) =>
  check((await page.locator("#read li").count()) === 0, `${label}: letters left after a failed read`);

const shownCentres = (page) =>
  page.evaluate(() => {
    const cap = document.querySelector("#cap").getBoundingClientRect();
    return [...document.querySelectorAll("#read li")].map((li) => {
      const box = li.getBoundingClientRect();
      return (box.left + box.width / 2 - cap.left) / cap.width;
    });
  });

async function underItsLetters(page, label, { spans }) {
  const centres = await shownCentres(page);
  if (centres.length !== spans.length) return;
  centres.forEach((x, i) => {
    const [from, to] = spans[i];
    check(x > from - NEAR && x < to + NEAR, `${label}: letter ${i + 1} at ${x.toFixed(3)}, drawn ${from.toFixed(3)} to ${to.toFixed(3)}`);
  });
}

async function states(label, options) {
  let release;
  const held = new Promise((go) => (release = go));
  let lastName;
  const { context, page, requests } = await open(label, options, {
    before: async (page) => {
      await page.route("**/model-int8.ctcr", async (route) => {
        await held;
        await route.continue();
      });
      await page.route("**/captchas/*.png", (route) => {
        lastName = route.request().url().split("/").at(-1);
        return route.continue();
      });
    },
  });
  await state(page, "loading");
  await page.waitForTimeout(300);
  check(await page.isDisabled("#next"), `${label}: button live while loading`);
  await look(page, `${label}-loading`);
  const tops = { loading: await buttonTop(page) };
  release();
  await state(page, "ready");
  check((await page.getAttribute("#cap", "alt")) === "Generated captcha", `${label}: alt gives the answer early`);
  await look(page, `${label}-ready`);
  tops.ready = await buttonTop(page);

  await page.click("#next");
  await state(page, "reading");
  await page.locator("#read li").nth(1).waitFor();
  tops.reading = await buttonTop(page);
  await look(page, `${label}-reading`);
  await done(page);
  tops.read = await buttonTop(page);
  stayed(tops, label);
  check(!(await page.evaluate(() => window.liveDuringReplay)), `${label}: button live during the replay`);
  const first = JSON.parse(readFileSync(join(dist, "page.json"), "utf8")).first;
  await underItsLetters(page, `${label} ${first.name}`, truths[first.name]);

  for (let i = 0; i < 3; i++) {
    await page.click("#next");
    await state(page, "reading");
    await done(page);
    await underItsLetters(page, `${label} ${lastName}`, truths[lastName]);
  }
  await look(page, `${label}-right`);
  check((await page.locator("#past li:visible").count()) === 3, `${label}: not three earlier reads`);
  check(requests.length > 0, `${label}: nothing fetched`);
  await context.close();
}

async function wrongRead(label, options) {
  let swap = false;
  const { context, page } = await open(label, options, {
    before: async (page) => {
      await page.route("**/captchas/labels.json", (route) =>
        route.fulfill({ json: Object.fromEntries(pool.map((name) => [name, wrong.label])) }),
      );
      await page.route("**/captchas/*.png", (route) =>
        swap ? route.fulfill({ body: wrongImage, contentType: "image/png" }) : route.continue(),
      );
    },
  });
  await state(page, "ready");
  await page.click("#next");
  await done(page);
  swap = true;
  await page.click("#next");
  await state(page, "reading");
  await done(page);
  check((await page.getAttribute("body", "data-state")) === "wrong", `${label}: the misread captcha read right`);
  check((await page.locator("#read li.off").count()) > 0, `${label}: no letter marked wrong`);
  console.log(`${label}: ${await text(page, "#verdict")} (truth ${wrong.label})`);
  await look(page, `${label}-wrong`);
  swap = false;
  await page.click("#next");
  await state(page, "reading");
  await done(page);
  check((await page.locator("#past li s").count()) === 1, `${label}: the wrong read is not kept`);
  await context.close();
}

async function cannot(label, options) {
  const { context, page, requests } = await open(label, options, {
    before: (page) => page.addInitScript(() => delete globalThis.WebAssembly),
  });
  await state(page, "no");
  check((await page.locator("#read li").count()) === 5, `${label}: no saved read`);
  check(await page.locator("#next").isHidden(), `${label}: button shown without a model`);
  check(!requests.some((r) => r.endsWith(".ctcr")), `${label}: fetched a model it cannot run`);
  await look(page, `${label}-no`);
  await context.close();
}

async function behaviour() {
  const phone = sizes["phone-390"];
  {
    const { context, page, requests } = await open("twice", phone);
    await state(page, "ready");
    await page.click("#next");
    await done(page);
    const before = fetchedCaptchas(requests);
    await page.evaluate(() => {
      document.querySelector("#next").click();
      document.querySelector("#next").click();
    });
    await state(page, "reading");
    await done(page);
    await page.waitForTimeout(500);
    check(fetchedCaptchas(requests) === before + 1, "twice: two presses read more than one");

    await page.click("#auto");
    await state(page, "reading");
    await page.click("#auto");
    await done(page);
    const stopped = fetchedCaptchas(requests);
    await page.waitForTimeout(4500);
    check(fetchedCaptchas(requests) === stopped, "keep: went on after being switched off");
    check(await page.isEnabled("#next"), "keep: button left disabled");

    await page.click("#auto");
    await state(page, "reading");
    for (let i = 0; i < 6; i++) await page.click("#auto");
    const from = fetchedCaptchas(requests);
    await page.waitForTimeout(7000);
    const more = fetchedCaptchas(requests) - from;
    check(more >= 1 && more <= 3, `keep: ${more} reads in 7 s after flicking the switch`);
    await context.close();
  }
  {
    const { context, page } = await open("lost image", phone, { aborting: true });
    await state(page, "ready");
    await page.click("#next");
    await done(page);
    await page.route("**/captchas/*.png", (route) => route.abort());
    await page.click("#auto");
    await state(page, "failed");
    check((await text(page, "#verdict")) === "Could not read this captcha.", "lost image: wrong text");
    await nothingLeft(page, "lost image");
    check(!(await page.isChecked("#auto")), "lost image: still keeps reading");
    check((await text(page, "#next")) === "Try again", "lost image: no way to try again");
    await look(page, "lost-image");
    await page.unroute("**/captchas/*.png");
    await page.click("#next");
    await state(page, "reading");
    await done(page);
    await context.close();
  }
  {
    const { context, page } = await open("lost model", phone, {
      aborting: true,
      before: (page) => page.route("**/model-int8.ctcr", (route) => route.abort()),
    });
    await state(page, "failed");
    check((await text(page, "#verdict")) === "Could not load the model.", "lost model: wrong text");
    await nothingLeft(page, "lost model");
    await look(page, "lost-model");
    const tops = { failed: await buttonTop(page) };
    await page.unroute("**/model-int8.ctcr");
    await page.click("#next");
    await state(page, "ready");
    tops.ready = await buttonTop(page);
    stayed(tops, "lost model");
    await context.close();
  }
  {
    const { context, page } = await open("still", { ...phone, reducedMotion: "reduce" });
    await state(page, "ready");
    await page.click("#next");
    await done(page);
    check((await page.evaluate(() => document.body.style.getPropertyValue("--at"))) === "0%", "still: the line moved");
    check((await page.locator("#read li").count()) === 5, "still: letters missing");
    await context.close();
  }
  {
    const { context, page } = await open("blank", phone);
    await state(page, "ready");
    await page.click("#next");
    await done(page);
    const blank = await page.evaluate(async () => {
      const canvas = new OffscreenCanvas(240, 80);
      const paint = canvas.getContext("2d");
      paint.fillStyle = "#ddd";
      paint.fillRect(0, 0, 240, 80);
      const blob = await canvas.convertToBlob();
      return [...new Uint8Array(await blob.arrayBuffer())];
    });
    await page.route("**/captchas/*.png", (route) => route.fulfill({ body: Buffer.from(blank), contentType: "image/png" }));
    await page.click("#next");
    await state(page, "reading");
    await done(page);
    console.log(`blank picture: ${await text(page, "#verdict")}`);
    await context.close();
  }
}

for (const [size, options] of Object.entries(sizes)) {
  for (const scheme of ["light", "dark"]) {
    const label = `${size}-${scheme}`;
    await states(label, { ...options, colorScheme: scheme });
    if (wrong) await wrongRead(label, { ...options, colorScheme: scheme });
    await cannot(label, { ...options, colorScheme: scheme });
  }
}
await behaviour();

const { context, page, requests } = await open("size", sizes["phone-390"]);
await state(page, "ready");
await page.click("#next");
await done(page);
await context.close();
await browser.close();
server.close();

const total = (paths) =>
  paths
    .map((path) => {
      const body = readFileSync(join(dist, path));
      return [body.length, path.endsWith(".png") ? body.length : brotliCompressSync(body).length];
    })
    .reduce(([a, b], [c, d]) => [a + c, b + d], [0, 0])
    .map((n) => (n / 1000).toFixed(0));
const visit = [...new Set(requests)];
const [raw, packed] = total(visit);
console.log(`first visit with one read: ${visit.length} files, ${raw} kB, ${packed} kB brotli`);
const files = readdirSync(dist, { recursive: true }).filter((f) => statSync(join(dist, f)).isFile());
const [whole, wholePacked] = total(files);
console.log(`folder: ${files.length} files, ${whole} kB, ${wholePacked} kB brotli`);

if (problems.length) {
  console.log([...new Set(problems)].join("\n"));
  process.exit(1);
}
console.log(`${kind}: all states passed`);
