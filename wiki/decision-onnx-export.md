---
type: decision
summary: "ONNX export uses the TorchScript-based exporter at opset 17, the combination that was checked."
status: active
date: 2026-12-30
---

# ONNX exporter and opset

- As of 2026-12-30 at `keonik/tiny-captcha-reader@149b7d4`, `export_onnx` uses the TorchScript-based
  exporter (`dynamo=False`) at opset 17, because that combination is what has been checked here.
  Check another one before switching to it.
