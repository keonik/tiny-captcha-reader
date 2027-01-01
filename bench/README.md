# The browser benchmark

```bash
bench/ort-reduced.sh runs/full/browser /tmp/ort-reduced     # after engine/export.py
bench/tract/build.sh /tmp/tract
bench/build.sh runs/full data/full /tmp/ort-reduced/out /tmp/tract
node bench/requests.mjs chromium|webkit
node bench/run.mjs sizes
node bench/run.mjs answers chromium|webkit
node bench/run.mjs startup chromium|webkit local|paced [rounds]
node bench/run.mjs speed chromium|webkit [rounds] [cpu-slowdown]
node bench/run.mjs memory chromium|webkit [rounds]
```

`CONTENDERS=a,b` restricts any run. Raw data lands in `bench/results/`. `node bench/serve.mjs FOLDER
[PORT]` serves a folder on 127.0.0.1. `uv run python bench/verify.py --help` checks the Blood engine
against PyTorch.

Why it is built this way: [the wiki](../wiki/decision-browser-benchmark.md).
