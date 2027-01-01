# Browser demo

A static page that reads captchas drawn by this repo's generator, with the engine written in Blood
and the model's 8-bit weights. There is no upload.

```bash
demo/build.sh runs/full            # a run trained with configs/train/full.yaml
node bench/serve.mjs demo/dist     # http://127.0.0.1:8000
```

## The model it ships

`demo/dist` holds a trained model (`model/model-int8.ctcr`), shipped under Apache-2.0, and the page
offers it for download. The model learned only from this repo's generator. It cannot read what that
generator did not draw: other sites' captchas, photographs, handwriting, lower case, punctuation or
any length but five characters. In a font it never trained on it reads about 87 in 100 exactly.

## What the page does

It reads a captcha and then replays that finished read slowly: a line crosses the picture and each
letter lands below the slice of the model's output where it was read, so a letter can sit a little to
one side of its glyph. With reduced motion the result appears at once. It shows no time per read. A
browser that cannot run the model sees one saved read, made by the shipped engine and model at build
time (`demo/page.mjs`).

## The folder

`demo/dist` is the whole site. It uses relative paths, loads nothing from outside itself and is not
committed. It holds the page, the engine (`blood/`), the model (`model/`), 200 generated captchas
with their labels (`captchas/`), the saved read (`first.png`, `page.json`) and the licences. A browser
fetches each captcha only when it reads it.

To host it:

- serve `.wasm` as `application/wasm`, compressed;
- a site with its own Content Security Policy needs `'wasm-unsafe-eval'` in `script-src`, and `blob:`
  in `img-src`.

```bash
node demo/smoke.mjs chromium                  # or webkit; add a folder to keep screenshots
WRONG_INDEX=193 node demo/smoke.mjs chromium  # also the wrong read
```

It drives every state at 320 and 390 px and on a desktop, light and dark, checks that letters stand
under their glyphs, and fails on a request that leaves the folder or a Content Security Policy
violation. `WRONG_INDEX` is a `test` captcha of seed 20260101 that the model in `demo/dist` misreads;
193 is one for the published model, and another training run will need another.

[bench/](../bench/README.md) compares this engine with others.
