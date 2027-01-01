# Wiki

Decisions and reasons that the code can't say. Conventions:
[the wiki skill](https://github.com/keonik/skills/blob/main/skills/wiki/SKILL.md).

[Knowledge map](knowledge-map.md): which doc answers which question.

## Decisions

- [decision-ci-and-checks](decision-ci-and-checks.md): CI runs on GitHub-hosted macOS; the check script holds itself to four threads.
- [decision-mps-training](decision-mps-training.md): Training works around MPS and other accelerator gaps with reflection padding and a CPU CTC loss.
- [decision-onnx-export](decision-onnx-export.md): ONNX export uses the TorchScript-based exporter at opset 17, the combination that was checked.
- [decision-browser-engine](decision-browser-engine.md): How the Blood engine is shaped, and what it leaves out.
- [decision-browser-benchmark](decision-browser-benchmark.md): What keeps the engine comparison fair.
- [decision-public-demo](decision-public-demo.md): What the public demo page ships, and why.
