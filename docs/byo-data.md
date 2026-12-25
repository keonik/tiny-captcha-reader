# Bring your own data

Read [responsible-use.md](responsible-use.md) first. Use images from systems you own or may test.

## Lay out the folder

The layout is in [dataset-format.md](dataset-format.md). Set `alphabet` to every character your
captchas can show, not only those in your sample, and `length` to the shortest and longest label.

`examples/convert.py` builds the folder from images with the label in the file name, or from a CSV:

```bash
uv run python examples/convert.py filenames my-images/ --out data/mine
uv run python examples/convert.py csv labels.csv --out data/mine
uv run captcha-reader validate data/mine
uv run captcha-reader train --config configs/train/quick.yaml --data data/mine --out runs/mine
```

Swapping datasets changes no code.

## Label the test set by hand

The test set is the only thing that tells you whether the reader works.

- Label it yourself, without seeing any model's guess. A shown guess pulls your answer towards it.
- If you cannot read an image, discard it. Do not guess. Note how many you discarded.
- Keep every test image out of training, including re-saved copies and near-duplicates.
- For collected data, split by capture date: train on the earlier period, test on the later one.

## How many images

This guidance comes from one task, so treat it as a starting point and measure.

- **Test:** at least 500. At 500 the 95% interval on accuracy is up to about 4.4 points either
  way, and at 1,000 about 3.1.
- **Train:** thousands. The demo uses 40,000 generated images, which are free; hand-labelled ones
  are not, so consider writing a generator that resembles your captchas and training on that first.
  Any tool that writes the dataset format works.
- **Val:** a few hundred. It picks the best epoch and nothing else.

## What to tune first

1. **The data.** Read the misses (`eval --sheet`). Wrong labels and missing characters show up
   there.
2. **Steps.** A small training set needs more `epochs` to reach the same number of samples.
3. **Augmentation.** Set `channel_swap: false` if colour carries meaning. Turn on `lines` if your
   images have strokes that your training data lacks.
4. **Input size.** For long labels or small characters, raise `input_size` (height a multiple of
   16, width a multiple of 4). The model emits at most width / 4 characters.
5. **Model size.** `width_mult` and `hidden`, last.

Compare runs on `val`. Look at `test` when you have finished choosing.
