"""Load the images and apply the five kinds of damage."""
import io
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

DATA = Path(__file__).with_name("data")
FOLDERS = {"Word": "word_pdfs_png", "Google Docs": "google_docs_pdfs_png", "Python": "python_pdfs_png"}
CLASSES = list(FOLDERS)
SIZE = (128, 128)


def gaussian_noise(img, rng):
    pixels = np.asarray(img, dtype=np.float32)
    return Image.fromarray(np.clip(pixels + rng.normal(0, rng.uniform(5, 20), pixels.shape), 0, 255).astype(np.uint8))


def jpeg(img, rng):
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=int(rng.integers(20, 81)))
    return Image.open(buffer).convert("L")


def low_resolution(img, rng):
    """Shrink from 300 DPI to 150 or 72, then stretch back."""
    scale = rng.choice([150, 72]) / 300
    small = img.resize([max(1, int(side * scale)) for side in img.size], Image.LANCZOS)
    return small.resize(img.size, Image.LANCZOS)


def crop(img, rng):
    """Cut 1 to 3% from every edge, then stretch back."""
    share = rng.uniform(0.01, 0.03)
    w, h = img.size
    dx, dy = max(1, int(w * share)), max(1, int(h * share))
    return img.crop((dx, dy, w - dx, h - dy)).resize((w, h), Image.LANCZOS)


def four_bit(img, rng):
    return Image.fromarray((np.asarray(img) >> 4) << 4)


DAMAGE = {"Noise": gaussian_noise, "JPEG": jpeg, "Low resolution": low_resolution, "Crop": crop, "4-bit color": four_bit}


def to_features(img):
    return np.asarray(img.resize(SIZE, Image.LANCZOS), dtype=np.float32).ravel()


def load(root=DATA):
    """Return features for each condition, the labels, and the original image sizes.

    Row i is the same document in every condition, so a split made on rows keeps every
    damaged copy of a training image out of the test set.
    """
    features = {name: [] for name in ["Clean", *DAMAGE]}
    labels, sizes = [], []
    for label, folder in enumerate(FOLDERS.values()):
        paths = sorted((Path(root) / folder).glob("*.png"))
        if not paths:
            raise FileNotFoundError(f"No images in {Path(root) / folder}. Run ./get_data.sh first.")
        for path in paths:
            img = Image.open(path).convert("L")
            features["Clean"].append(to_features(img))
            for name, damage in DAMAGE.items():
                # the seed depends only on the file and the damage, so results can be repeated
                rng = np.random.default_rng(zlib.crc32(f"{folder}/{path.name}/{name}".encode()))
                features[name].append(to_features(damage(img, rng)))
            labels.append(label)
            sizes.append(img.size)
    return {k: np.stack(v) for k, v in features.items()}, np.array(labels), np.array(sizes, dtype=float)
