from __future__ import annotations

import time
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image
from skimage.color import rgb2gray
from skimage.feature import hog

from .data import ImageRecord


def load_resized_rgb(image_path: Path, image_size: tuple[int, int]) -> np.ndarray:
    image = Image.open(image_path).convert("RGB")
    image = image.resize(image_size)
    return np.asarray(image, dtype=np.float32) / 255.0


def color_histogram(image_array: np.ndarray, bins: int = 16) -> np.ndarray:
    histograms = []
    for channel in range(3):
        histogram, _ = np.histogram(image_array[:, :, channel], bins=bins, range=(0.0, 1.0), density=True)
        histograms.append(histogram)
    return np.concatenate(histograms)


def hog_descriptor(image_array: np.ndarray) -> np.ndarray:
    grayscale = rgb2gray(image_array)
    return hog(
        grayscale,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )


def extract_feature_vector(image_path: Path, image_size: tuple[int, int] = (128, 128), bins: int = 16) -> np.ndarray:
    image_array = load_resized_rgb(image_path, image_size=image_size)
    return np.concatenate([color_histogram(image_array, bins=bins), hog_descriptor(image_array)])


def build_feature_matrix(records: Sequence[ImageRecord], image_size: tuple[int, int] = (128, 128), bins: int = 16):
    started_at = time.perf_counter()
    features = [extract_feature_vector(record.path, image_size=image_size, bins=bins) for record in records]
    labels = [record.label for record in records]
    elapsed = time.perf_counter() - started_at
    return np.vstack(features), np.asarray(labels), elapsed
