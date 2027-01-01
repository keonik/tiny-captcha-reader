import { copyFileSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { pngToInput } from "../examples/bun/preprocess";
import { openBlood } from "./src/blood.js";
import { lettersRead } from "./src/letters.js";

const [dist] = process.argv.slice(2);
const at = (path) => join(dist, path);
const json = (path) => JSON.parse(readFileSync(at(path), "utf8"));
const { alphabet, input } = json("model/model.json");
const labels = json("captchas/labels.json");
const name = Object.keys(labels).sort()[0];

const reader = await openBlood(
  readFileSync(at("blood/engine.wasm")),
  readFileSync(at("model/model-int8.ctcr")),
);
const logits = reader.run(pngToInput(readFileSync(at(`captchas/${name}`)), input));

copyFileSync(at(`captchas/${name}`), at("first.png"));
const bytes = statSync(at("blood/engine.wasm")).size + statSync(at("model/model-int8.ctcr")).size;
const first = { name, truth: labels[name], letters: lettersRead(logits, alphabet) };
writeFileSync(at("page.json"), JSON.stringify({ bytes, first }));
