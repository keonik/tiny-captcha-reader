import { execFile } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { loadavg, tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";
import { brotliCompressSync, constants, gzipSync } from "node:zlib";
import * as playwright from "../demo/node_modules/playwright/index.mjs";
import { CONTENDERS } from "./page/contenders.js";
import { serve } from "./serve.mjs";

const site = new URL("site", import.meta.url).pathname;
const results = process.env.RESULTS ?? new URL("results/", import.meta.url).pathname;
const names = process.env.CONTENDERS?.split(",") ?? Object.keys(CONTENDERS);
const AT_20_MBIT = { bytesPerSecond: 2_500_000, latencyMs: 40 };
const [mode, kind = "chromium", ...rest] = process.argv.slice(2);
const sleep = (ms) => new Promise((done) => setTimeout(done, ms));

const LOAD_LIMIT = 6;
const DISTURBED_EXIT_CODE = 3;

function save(name, data) {
  const samples = Object.values(data.samples ?? {}).flat();
  const disturbed = samples.some((s) => Math.max(s.load, s.loadAfter) > LOAD_LIMIT);
  const file = disturbed ? `${name}-disturbed` : name;
  mkdirSync(results, { recursive: true });
  const path = join(results, `${file}.json`);
  writeFileSync(path, `${JSON.stringify(data, null, 1)}\n`, { flag: "wx" });
  console.log(`wrote ${path}`);
  if (disturbed) process.exitCode = DISTURBED_EXIT_CODE;
}

const launchOptions =
  kind === "chromium" ? { channel: "chromium", args: ["--enable-unsafe-webgpu"] } : {};

async function withBrowser(body) {
  const profile = mkdtempSync(join(tmpdir(), "tcr-profile-"));
  const context = await playwright[kind].launchPersistentContext(profile, launchOptions);
  try {
    return await body(context);
  } finally {
    await context.close();
    rmSync(profile, { recursive: true, force: true });
  }
}

async function load(page, url, name) {
  await page.goto(`${url}?c=${name}`);
  await page.waitForFunction(() => window.result, null, { timeout: 180_000 });
  const result = await page.evaluate(() => window.result);
  if (result.error) throw new Error(`${name}: ${result.error}`);
  return result;
}

async function rounds(count, body) {
  const out = Object.fromEntries(names.map((n) => [n, []]));
  for (let round = 0; round < count; round++) {
    const shift = (round * 5) % names.length;
    const order = [...names.slice(shift), ...names.slice(0, shift)];
    if (round % 2) order.reverse();
    for (const name of order) {
      const load = loadavg()[0];
      let sample;
      try {
        sample = await body(name);
      } catch (error) {
        sample = { error: error.message.split("\n")[0] };
        console.log(`${name}: ${sample.error}`);
      }
      out[name].push({ round, load, loadAfter: loadavg()[0], ...sample });
    }
    console.log(`round ${round + 1}/${count} done, load ${loadavg()[0].toFixed(1)}`);
  }
  return out;
}

function sizes() {
  const measure = (path) => {
    const body = readFileSync(join(site, path));
    return {
      raw: body.length,
      gzip: gzipSync(body, { level: 9 }).length,
      brotli: brotliCompressSync(body, { params: { [constants.BROTLI_PARAM_QUALITY]: 11 } }).length,
    };
  };
  const out = {};
  for (const name of names) {
    const c = CONTENDERS[name];
    const files = Object.fromEntries(c.files.map((f) => [f, measure(`engines/${c.dir}/${f}`)]));
    const engine = { raw: 0, gzip: 0, brotli: 0 };
    for (const file of Object.values(files)) for (const k in engine) engine[k] += file[k];
    out[name] = { engine, model: measure(`models/${c.model}`), files };
  }
  save("sizes", out);
}

async function answers() {
  const rows = (split) =>
    readFileSync(join(site, "../../data/full", `${split}.jsonl`), "utf8")
      .trim()
      .split("\n")
      .map((line) => JSON.parse(line).label);
  const labels = { test: rows("test"), test_unseen_font: rows("test_unseen_font") };
  const server = await serve(site);
  const out = { browser: kind, labels, reads: {} };
  for (const name of names) {
    try {
      await withBrowser(async (context) => {
        const page = await context.newPage();
        await load(page, server.url, name);
        out.reads[name] = {};
        for (const [split, truth] of Object.entries(labels)) {
          out.reads[name][split] = await page.evaluate(
            ([s, n]) => window.answers(s, n),
            [split, truth.length],
          );
        }
      });
      const right = out.reads[name].test.filter((r, i) => r === labels.test[i]).length;
      console.log(`${name}: ${right}/${labels.test.length}`);
    } catch (error) {
      out.reads[name] = { error: error.message.split("\n")[0] };
      console.log(`${name}: ${out.reads[name].error}`);
    }
  }
  server.close();
  save(`answers-${kind}`, out);
}

async function startup() {
  const [network = "local", count = "7"] = rest;
  const server = await serve(site, network === "paced" ? AT_20_MBIT : {});
  const version = await withBrowser(async (c) => c.browser()?.version() ?? "");
  const samples = await rounds(Number(count), (name) =>
    withBrowser(async (context) => {
      const page = await context.newPage();
      const cold = await load(page, server.url, name);
      await page.goto("about:blank");
      const warm = await load(page, server.url, name);
      return { cold: cold.firstMs, warm: warm.firstMs, coldReady: cold.readyMs };
    }),
  );
  server.close();
  const encodings = [...server.served];
  save(`startup-${kind}-${network}`, { browser: kind, version, network, encodings, samples });
}

async function speed() {
  const [count = "5", slowdown = "1"] = rest;
  const server = await serve(site);
  const samples = await rounds(Number(count), (name) =>
    withBrowser(async (context) => {
      const page = await context.newPage();
      if (slowdown !== "1") {
        const session = await context.newCDPSession(page);
        await session.send("Emulation.setCPUThrottlingRate", { rate: Number(slowdown) });
      }
      const first = await load(page, server.url, name);
      const times = await page.evaluate(() => window.time(20, 200));
      return { isolated: first.isolated, times };
    }),
  );
  server.close();
  const suffix = slowdown === "1" ? "" : `-cpu${slowdown}x`;
  save(`speed-${kind}${suffix}`, { browser: kind, slowdown: Number(slowdown), samples });
}

const run = promisify(execFile);
async function resident() {
  const { stdout } = await run("ps", ["-Ao", "pid=,ppid=,rss=,command="], { maxBuffer: 1 << 26 });
  const rows = stdout.split("\n").flatMap((line) => {
    const m = line.match(/^\s*(\d+)\s+(\d+)\s+(\d+)\s+(.*)$/);
    return m ? [{ pid: +m[1], ppid: +m[2], rss: +m[3] * 1024, command: m[4] }] : [];
  });
  const ours = new Set([process.pid]);
  for (let grew = true; grew; ) {
    grew = false;
    for (const r of rows) if (ours.has(r.ppid) && !ours.has(r.pid)) grew = !!ours.add(r.pid);
  }
  const mine = rows.filter(
    (r) =>
      r.pid !== process.pid &&
      (kind === "webkit" ? /ms-playwright\/webkit-/.test(r.command) : ours.has(r.pid)) &&
      !r.command.startsWith("ps "),
  );
  const sum = (list) => list.reduce((total, r) => total + r.rss, 0);
  const page = mine.filter((r) => /--type=renderer|WebKit\.WebContent|WebContent/.test(r.command));
  return { all: sum(mine), page: Math.max(0, ...page.map((r) => r.rss)) };
}

async function memory() {
  const [count = "5"] = rest;
  const server = await serve(site);
  const peak = (name) =>
    withBrowser(async (context) => {
      const page = await context.newPage();
      const top = { all: 0, page: 0 };
      let watching = true;
      const watch = (async () => {
        while (watching) {
          const now = await resident();
          top.all = Math.max(top.all, now.all);
          top.page = Math.max(top.page, now.page);
          await sleep(25);
        }
      })();
      if (name === "none") {
        await page.goto(`${server.url}?c=none`);
        await sleep(1500);
      } else {
        await load(page, server.url, name);
        await page.evaluate(() => window.time(0, 100));
      }
      watching = false;
      await watch;
      return top;
    });
  names.unshift("none");
  const samples = await rounds(Number(count), peak);
  server.close();
  save(`memory-${kind}`, { browser: kind, samples });
}

await { sizes, answers, startup, speed, memory }[mode]();
