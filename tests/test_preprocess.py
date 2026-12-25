import numpy as np
import pytest

from captcha_reader.data.images import ImageError
from captcha_reader.data.preprocess import area_weights, normalise, resize_area
from captcha_reader.model.ctc import decode, encode


@pytest.mark.parametrize(("src", "dst"), [(240, 192), (80, 64), (777, 192), (64, 64)])
def test_area_weights_sum_to_one(src, dst):
    _, weights = area_weights(src, dst)
    np.testing.assert_allclose(weights.sum(1), 1)


def test_a_flat_image_stays_flat():
    out = resize_area(np.full((80, 240, 3), 200, np.uint8), 64, 192)
    assert out.shape == (64, 192, 3) and set(out.ravel()) == {200}


def test_smaller_images_are_rejected():
    with pytest.raises(ImageError, match="smaller"):
        resize_area(np.zeros((40, 240, 3), np.uint8), 64, 192)


def test_normalise():
    pixels = np.zeros((1, 4, 8, 3), np.uint8)
    pixels[..., 0] = 255
    x = normalise(pixels)
    assert x.shape == (1, 3, 4, 8) and x.dtype == np.float32
    assert x[0, 0, 0, 0] == 1 and x[0, 1, 0, 0] == -1


def test_greedy_decoding_collapses_repeats_and_drops_blanks():
    frames = [1, 1, 0, 1, 2, 2, 0, 3]
    logits = np.full((1, len(frames), 4), -10.0)
    logits[0, np.arange(len(frames)), frames] = 10
    (read,) = decode(logits, "ABC")
    assert read.text == "AABC"
    assert read.confidence > 0.99 and read.min_char_confidence > 0.99
    assert encode("CAB", "ABC") == [3, 1, 2]
