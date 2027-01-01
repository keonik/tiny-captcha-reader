import json
from pathlib import Path

import numpy as np

from captcha_reader.eval.metrics import bootstrap_interval

RESULTS = Path(__file__).parent / "results"
ORDER = [
    "blood",
    "blood-int8",
    "tract",
    "tract-small",
    "tract-int8",
    "ort-reduced-1t",
    "ort-reduced-1t-int8",
    "ort-reduced-4t",
    "ort-1t",
    "ort-1t-int8",
    "ort-1t-int8-compute",
    "ort-4t",
    "ort-webgpu",
]
ORT_PRELOAD = [f"{name}-preload" for name in ORDER if name.startswith("ort-")]
STARTUP_ORDER = ORDER + ORT_PRELOAD
RERUNS = {
    "speed-chromium": "speed-chromium-31-2354",
    "speed-webkit": "speed-webkit-31-1423",
    "speed-chromium-cpu4x": "fair-*",
    "startup-chromium-local": "startup-chromium-31-2329",
    "startup-chromium-paced": "fair-*",
    "startup-webkit-paced": "fair-*",
    "memory-chromium": "memory-31-2333",
    "memory-webkit": "memory-31-2333",
}


def load(name: str, first: bool = False) -> dict:
    if first:
        found = [(RESULTS / f"{name}.json", False), (RESULTS / f"{name}-disturbed.json", True)]
    else:
        pattern = f"later/{RERUNS.get(name, '-')}/{name}.json"
        found = [(path, False) for path in sorted(RESULTS.glob(pattern), reverse=True)]
        if name in ("sizes", "answers-chromium", "answers-webkit"):
            found = [(RESULTS / f"{name}.json", False)]
    for path, disturbed in found:
        if path.exists():
            return json.loads(path.read_text()) | {"disturbed": disturbed, "missing": False}
    return {"samples": {}, "disturbed": False, "missing": True}


def label(text: str, name: str, first: bool) -> str:
    data = load(name, first)
    if data["missing"]:
        return f"{text} (no clean run)"
    if first:
        return f"{text} (first run, {'disturbed' if data['disturbed'] else 'clean'})"
    return f"{text} (rerun)"


def table(title: str, head: list[str], rows: list[list[str]]) -> str:
    lines = [f"### {title}", "", "| " + " | ".join(head) + " |"]
    lines.append("| " + " | ".join(["---"] + ["---:"] * (len(head) - 1)) + " |")
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def kb(n: float) -> str:
    return f"{n / 1000:,.0f}"


def spread(values: list[float], digits: int = 1) -> str:
    if not values:
        return "failed"
    low, mid, high = (np.percentile(values, q) for q in (0, 50, 100))
    return f"{mid:.{digits}f} ({low:.{digits}f}-{high:.{digits}f})"


def sizes() -> str:
    data = load("sizes")
    rows = []
    for name in ORDER:
        row = data[name]
        engine, model = row["engine"], row["model"]
        cells = [kb(part[key]) for part in (engine, model) for key in ("raw", "gzip", "brotli")]
        rows.append([name, *cells, kb(engine["brotli"] + model["brotli"])])
    head = ["contender", "engine raw", "gzip", "brotli", "model raw", "gzip", "brotli", "both, br"]
    return table("Size, kB, compressed offline (not timed)", head, rows)


def startup(first: bool = False) -> str:
    columns = [
        (kind, network, phase)
        for kind in ("chromium", "webkit")
        for network in ("local", "paced")
        for phase in ("cold", "warm")
    ]
    rows = []
    for name in ORDER if first else STARTUP_ORDER:
        cells = [name]
        for kind, network, phase in columns:
            samples = load(f"startup-{kind}-{network}", first)["samples"].get(name, [])
            values = [s[phase] for s in samples if phase in s]
            cells.append(spread(values, 0) if values else "-")
        rows.append(cells)
    head = ["contender"]
    head += [label(f"{k} {n} {p}", f"startup-{k}-{n}", first) for k, n, p in columns]
    return table("Navigation to first answer, ms: median (min-max)", head, rows)


def speed(first: bool = False) -> str:
    files = ["speed-chromium", "speed-webkit", "speed-chromium-cpu4x"]
    rows = []
    for name in ORDER:
        cells = [name]
        for file in files:
            samples = load(file, first)["samples"].get(name)
            if samples is None:
                cells.append("-")
                continue
            digits = 0 if file == "speed-webkit" else 1
            rounds = [float(np.median(s["times"])) for s in samples if "times" in s]
            cells.append(spread(rounds, digits))
        rows.append(cells)
    titles = ["Chromium", "WebKit", "Chromium, CPU 4x slower"]
    head = ["contender", *(label(t, f, first) for t, f in zip(titles, files, strict=True))]
    return table(
        "Time per image, ms: median of each round's median (min-max of rounds)", head, rows
    )


def memory(first: bool = False) -> str:
    rows = []
    data = {kind: load(f"memory-{kind}", first)["samples"] for kind in ("chromium", "webkit")}
    for name in ORDER:
        cells = [name]
        for samples in data.values():
            for scope in ("page", "all"):
                base = [s[scope] for s in samples.get("none", []) if scope in s]
                peaks = [s[scope] for s in samples.get(name, []) if scope in s]
                above = [(peak - np.median(base)) / 1e6 for peak in peaks]
                cells.append(spread(above, 0))
        rows.append(cells)
    head = ["contender"]
    for kind, title in (("chromium", "Chromium"), ("webkit", "WebKit")):
        scopes = ("page process", "all processes")
        head += [label(f"{title} {scope}", f"memory-{kind}", first) for scope in scopes]
    return table("Peak resident memory above an empty page, MB: median (min-max)", head, rows)


def accuracy() -> str:
    runs = {kind: load(f"answers-{kind}") for kind in ("chromium", "webkit")}
    rows = []
    for name in ORDER:
        cells = [name]
        for data in runs.values():
            reads = data["reads"][name]
            for split, labels in data["labels"].items():
                if split not in reads:
                    cells.append("failed")
                    continue
                right = np.array([a == b for a, b in zip(reads[split], labels, strict=True)])
                low, high = bootstrap_interval(right)
                cells.append(f"{right.mean():.1%} ({low:.1%}-{high:.1%})")
        rows.append(cells)
    head = ["contender", "Chromium test", "unseen font", "WebKit test", "unseen font"]
    return table("Exact match with 95% bootstrap interval (not timed)", head, rows)


def report() -> str:
    parts = [part() for part in (sizes, startup, speed, memory, accuracy)]
    parts.append(
        "## First runs\n\n"
        "Kept as measured. The server sent gzip and compressed each file on its first request,\n"
        "and ONNX Runtime fetched its files one after another.\n"
        "Browser tests ran beside the first WebKit start-up run, whatever its label says.\n"
    )
    parts += [part(first=True) for part in (startup, speed, memory)]
    return "\n".join(parts)


if __name__ == "__main__":
    print(report())
