import numpy as np
import pytest
from PIL import Image

import data


@pytest.fixture
def root(tmp_path):
    rng = np.random.default_rng(0)
    for folder in data.FOLDERS.values():
        (tmp_path / folder).mkdir()
        for name in ("a", "b"):
            Image.fromarray(rng.integers(0, 256, (90, 80), dtype=np.uint8)).save(tmp_path / folder / f"{name}.png")
    return tmp_path


def test_rows_line_up_and_repeat(root):
    features, labels, sizes = data.load(root)
    assert list(features) == ["Clean", *data.DAMAGE]
    assert all(x.shape == (6, 128 * 128) for x in features.values())
    assert labels.tolist() == [0, 0, 1, 1, 2, 2] and sizes.tolist() == [[80, 90]] * 6
    again, _, _ = data.load(root)
    for name, x in features.items():
        assert np.array_equal(x, again[name])
        # each damaged row is closer to its own original than to any other
        distance = ((x[:, None] - features["Clean"][None]) ** 2).sum(-1)
        assert distance.argmin(1).tolist() == list(range(6))


def test_missing_data_says_what_to_do(tmp_path):
    with pytest.raises(FileNotFoundError, match="get_data.sh"):
        data.load(tmp_path)
