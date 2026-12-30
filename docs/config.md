# Settings

Two YAML files drive a run: a generate config ([demo.yaml](../configs/generate/demo.yaml)) and a train
config ([quick.yaml](../configs/train/quick.yaml)). An unknown key, or a missing key that has no
default, is an error.

## Generate config

Paths in `fonts` and `unseen_fonts` are relative to the folder that holds the config file, not to
where you run the command.

A two-value setting is `[low, high]`, and a value is drawn from that range. Whole-number ranges
include both ends.

| setting | unit and meaning | default |
| --- | --- | --- |
| `seed` | whole number; the same seed and config give the same images | required |
| `canvas` | `{width, height}` of each image in pixels, each at least 16 | required |
| `alphabet` | the characters labels are drawn from, without repeats | required |
| `length` | `{min, max}` characters per label | required |
| `length_weights` | relative weight of each length from `min` to `max` | all equal |
| `fonts` | font files for `train`, `val` and `test`; one is picked per character | required |
| `unseen_fonts` | font files for `test_unseen_font` only | none |
| `splits` | number of images in `train`, `val`, `test` and `test_unseen_font` | the first three are required; `test_unseen_font` is 0 |
| `font_size` | font size in pixels, drawn per character | required |
| `spacing` | pixels between neighbouring characters; negative overlaps them. A label too wide for the canvas is squeezed to fit | required |
| `rotation` | degrees; each character turns by up to this much either way | required |
| `warp.amplitude` | pixels; the furthest the sine warp shifts a row or column | required |
| `warp.period` | pixels; the wavelength of the warp, above 0 | required |
| `lines` | number of curved lines per image | required |
| `line_width` | pixels | required |
| `dots` | single-pixel dots, as a fraction of the image's pixel count (`0.01` is 1%) | required |
| `blur` | Gaussian blur radius in pixels | required |
| `background` | 0 to 255, drawn per colour channel for the two ends of a gradient | required |
| `text` | 0 to 255, drawn per colour channel for each character | required |
| `line_colour` | 0 to 255, drawn per colour channel for each line and each dot | required |

`generate --train-size N` overrides `splits.train`.

## Train config

| setting | unit and meaning | default |
| --- | --- | --- |
| `epochs` | passes over `train` | required |
| `input_size` | `[height, width]` in pixels, in that order; height a multiple of 16, width a multiple of 4. Images must be at least this large | `[64, 192]` |
| `width_mult` | multiplier on the convolution channel counts | 1.0 |
| `hidden` | channels in the sequence layers | 128 |
| `batch` | images per step; images left over after the last full batch are skipped that epoch | 128 |
| `lr` | peak learning rate of the one-cycle schedule | 0.002 |
| `weight_decay` | AdamW weight decay | 0.01 |
| `warmup` | fraction of all steps spent raising the learning rate, between 0 and 1 | 0.15 |
| `grad_clip` | largest total gradient norm | 5.0 |
| `seed` | seeds the weights, the shuffling and the augmentation | 0 |
| `device` | `auto`, `cpu`, `mps` or `cuda`; `auto` takes CUDA, then MPS, then the CPU | `auto` |
| `workers` | processes that decode images, used for a split of more than 512 images | 4 |
| `augment.affine` | on or off: small random rotation, scale, shear and shift | on |
| `augment.brightness` | on or off: random gain and offset | on |
| `augment.noise` | on or off: random Gaussian noise | on |
| `augment.channel_swap` | on or off: shuffles the colour channels of about half the batches | off |
| `augment.lines` | on or off: draws one or two thin stray lines on about 30% of images | off |
