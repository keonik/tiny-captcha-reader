# Dataset format

```
data/<name>/
  dataset.yaml
  train.jsonl   val.jsonl   test.jsonl
  images/...
```

`dataset.yaml`:

```yaml
format: 1
alphabet: "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
length: { min: 5, max: 5 }
case_sensitive: false
```

Each split file has one JSON object per line, with exactly these two keys:

```json
{"image": "images/train/000001.png", "label": "K7Q2M"}
```

- Paths are relative to the dataset folder. Absolute paths and `..` are rejected.
- The split files are fixed lists. Nothing re-splits them at train time.
- With `case_sensitive: false`, the alphabet and labels are upper-cased on load.
- The model has one class per character of `alphabet`, plus the CTC blank.
- A fourth split file, `test_unseen_font.jsonl`, is checked when present and can be scored with
  `eval --split test_unseen_font`.

## Images

PNG or JPEG, 8 bits per channel: gray, gray with alpha, RGB or RGBA. Palette and 16-bit PNGs are
rejected. Alpha is dropped, not composited, so flatten transparent images onto a background first.
The Bun example reads PNG only.

Images must be at least as large as the model's input (64 x 192, height by width, by default).
They are shrunk to the input by area averaging, without keeping the aspect ratio.

## Validation

`captcha-reader validate data/<name>` exits non-zero on any error below, and `train` runs the same
checks first. Pass `--input-size HxW` if your train config changes the input.

| error | what to do |
| --- | --- |
| `missing file`, `undecodable image` | fix or remove the row |
| `absolute path`, `path contains '..'` | keep images inside the dataset folder |
| `malformed row` | one `{"image": ..., "label": ...}` object per line |
| `unknown format` | use `format: 1` |
| `characters outside the alphabet` | add them to `alphabet`, or fix the label |
| `length is outside` | widen `length`, or fix the label |
| `needs N time steps` | the model emits input width / 4 characters at most; repeats cost one extra |
| `same image as ..., in two splits` | keep each image in one split |
| `same image as ..., different label` | one of the labels is wrong |
| `is smaller than the ... input` | use larger images, or a smaller `input_size` |
| `unsupported PNG kind` | re-save as 8-bit RGB |

Duplicates are found by comparing decoded pixels, so a re-saved copy is still a duplicate.
Near-duplicates, such as two crops of one screenshot, are not found.

Warnings cover characters missing from `train` or `test`, very uneven character counts, a test
split under 500 images, and aspect ratios far from the input's. The command also prints counts, a
length histogram and a sha256 per split.
