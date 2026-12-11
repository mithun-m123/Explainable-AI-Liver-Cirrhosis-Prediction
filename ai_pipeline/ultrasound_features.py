"""Feature extraction for the liver-fibrosis ultrasound classifier."""

import cv2
import numpy as np


def extract_features(image: np.ndarray) -> np.ndarray:
    """Extract the 742 HOG, texture, histogram, and intensity features."""
    if image is None or image.size == 0:
        raise ValueError("The ultrasound image is empty.")

    if image.ndim == 2:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.ndim == 3 and image.shape[2] == 4:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    elif image.ndim == 3 and image.shape[2] == 3:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        raise ValueError(f"Unsupported ultrasound image shape: {image.shape}.")

    image_rgb = cv2.resize(image_rgb, (128, 128), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

    resized = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(resized, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(resized, cv2.CV_32F, 0, 1, ksize=3)
    magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    hog_features = []
    cell_size = 8
    for row in range(0, resized.shape[0], cell_size):
        for column in range(0, resized.shape[1], cell_size):
            cell_magnitude = magnitude[row:row + cell_size, column:column + cell_size]
            cell_angle = angle[row:row + cell_size, column:column + cell_size] % 180
            histogram = np.zeros(9, dtype=np.float32)
            for bin_index in range(9):
                mask = (cell_angle >= bin_index * 20) & (cell_angle < (bin_index + 1) * 20)
                histogram[bin_index] = cell_magnitude[mask].sum()
            total = histogram.sum()
            if total > 0:
                histogram /= total
            hog_features.extend(histogram)

    gray_float = gray.astype(np.float32)
    mean = float(gray_float.mean())
    std = float(gray_float.std())
    normalized = (gray_float - mean) / (std + 1e-8)
    texture_features = np.asarray([
        mean,
        std,
        float(np.mean(normalized ** 3)),
        float(np.mean(normalized ** 4)),
        float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        float(np.mean(np.diff(gray_float, axis=1) ** 2) + np.mean(np.diff(gray_float, axis=0) ** 2)),
    ], dtype=np.float32)

    color_histogram = []
    for channel in range(3):
        histogram, _ = np.histogram(image_rgb[:, :, channel], bins=32, range=(0, 256))
        histogram = histogram.astype(np.float32)
        histogram /= histogram.sum() + 1e-8
        color_histogram.extend(histogram)

    gray_small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    intensity_histogram, _ = np.histogram(gray_small.ravel(), bins=64, range=(0, 256))
    intensity_histogram = intensity_histogram.astype(np.float32)
    intensity_histogram /= intensity_histogram.sum() + 1e-8

    features = np.concatenate([
        np.asarray(hog_features, dtype=np.float32),
        texture_features,
        np.asarray(color_histogram, dtype=np.float32),
        intensity_histogram,
    ])
    if features.shape != (742,):
        raise RuntimeError(f"Expected 742 image features, produced {features.size}.")
    return features
