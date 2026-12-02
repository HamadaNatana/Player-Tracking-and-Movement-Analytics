"""Shared jersey-color utilities extracted unchanged from Kazi's sequence fitter."""

import cv2
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

TORSO_X = (0.2, 0.8)  # fraction of box width kept for the torso crop
TORSO_Y = (0.15, 0.55)  # fraction of box height kept (below head, above shorts)
GRASS_HUE = (35, 85)  # OpenCV hue range treated as grass
GRASS_MIN_SATURATION = 50
MIN_PIXELS = 20  # fewer non-grass pixels than this: use the whole crop
MIN_ROWS = 40  # fewer player colors than this in a sequence: skip it


def torso_crop(image, box):
    """Return the torso region of a pixel box (x1, y1, x2, y2), or None if too small."""
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    left = max(0, int(round(x1 + TORSO_X[0] * width)))
    right = min(image.shape[1], int(round(x1 + TORSO_X[1] * width)))
    top = max(0, int(round(y1 + TORSO_Y[0] * height)))
    bottom = min(image.shape[0], int(round(y1 + TORSO_Y[1] * height)))
    if right - left < 4 or bottom - top < 4:
        return None
    return image[top:bottom, left:right]


def crop_color(crop, grass_filter=True):
    """Median Lab color of a crop (OpenCV 8-bit Lab), ignoring grass-colored pixels."""
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    if grass_filter:
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
        grass = ((hsv[:, 0] >= GRASS_HUE[0]) & (hsv[:, 0] <= GRASS_HUE[1])
                 & (hsv[:, 1] >= GRASS_MIN_SATURATION))
        if (~grass).sum() >= MIN_PIXELS:
            lab = lab[~grass]
    return np.median(lab, axis=0)


def fit_teams(colors, trim):
    """Fit k=2 K-Means, drop the farthest `trim` fraction of rows, refit.

    Returns None if the sequence has too few or too uniform colors. Team 0 is the
    darker center (lower L) so labels stay the same from run to run.
    """
    if len(colors) < MIN_ROWS or len(np.unique(colors, axis=0)) < 2:
        return None
    model = KMeans(n_clusters=2, n_init=10, random_state=0).fit(colors)
    kept = colors
    if trim > 0:
        distance = np.linalg.norm(colors - model.cluster_centers_[model.labels_], axis=1)
        mask = distance <= np.quantile(distance, 1 - trim)
        if mask.sum() >= MIN_ROWS:
            kept = colors[mask]
            model = KMeans(n_clusters=2, init=model.cluster_centers_, n_init=1).fit(kept)
    if len(set(model.labels_)) < 2:
        return None
    order = np.argsort(model.cluster_centers_[:, 0])
    labels = np.argsort(order)[model.labels_]
    return {
        "centers": model.cluster_centers_[order],
        "kept": kept,
        "labels": labels,
        "silhouette": float(silhouette_score(kept, labels)),
    }


def nearest_team(colors, centers):
    """Team 0 or 1 for each color: whichever center is closer."""
    return np.linalg.norm(colors[:, None, :] - centers[None, :, :], axis=2).argmin(axis=1)
