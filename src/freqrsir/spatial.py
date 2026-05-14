from __future__ import division

import math
import os

import cv2
import numpy as np
import pandas as pd
from PIL import Image


def _safe_hist(values, bins, value_range):
    hist, _ = np.histogram(values, bins=bins, range=value_range)
    hist = hist.astype(np.float64)
    total = hist.sum()
    if total > 0:
        hist /= total
    return hist


def _skew(values):
    values = values.astype(np.float64).reshape(-1)
    mean = values.mean()
    std = values.std()
    if std < 1e-12:
        return 0.0
    return float(np.mean(((values - mean) / std) ** 3))


def _lbp_hist(gray_u8):
    center = gray_u8[1:-1, 1:-1]
    codes = np.zeros(center.shape, dtype=np.uint8)
    neighbors = [
        gray_u8[:-2, :-2],
        gray_u8[:-2, 1:-1],
        gray_u8[:-2, 2:],
        gray_u8[1:-1, 2:],
        gray_u8[2:, 2:],
        gray_u8[2:, 1:-1],
        gray_u8[2:, :-2],
        gray_u8[1:-1, :-2],
    ]
    for i, nb in enumerate(neighbors):
        codes |= ((nb >= center).astype(np.uint8) << i)
    hist = _safe_hist(codes, 16, (0, 256))
    return hist


def _hog_lite(gray_f32, cells=4, bins=9):
    gx = cv2.Sobel(gray_f32, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f32, cv2.CV_32F, 0, 1, ksize=3)
    mag, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    angle = np.mod(angle, 180.0)
    h, w = gray_f32.shape
    cell_h = h // cells
    cell_w = w // cells
    feats = []
    for cy in range(cells):
        for cx in range(cells):
            y0 = cy * cell_h
            x0 = cx * cell_w
            y1 = h if cy == cells - 1 else (cy + 1) * cell_h
            x1 = w if cx == cells - 1 else (cx + 1) * cell_w
            a = angle[y0:y1, x0:x1].reshape(-1)
            m = mag[y0:y1, x0:x1].reshape(-1)
            hist, _ = np.histogram(a, bins=bins, range=(0, 180), weights=m)
            hist = hist.astype(np.float64)
            norm = np.linalg.norm(hist)
            if norm > 0:
                hist /= norm
            feats.extend(hist.tolist())
    return np.asarray(feats, dtype=np.float64)


def extract_spatial_features(path, image_size=128):
    img = Image.open(path).convert("RGB")
    img = img.resize((image_size, image_size), Image.BILINEAR)
    rgb = np.asarray(img, dtype=np.uint8)
    rgb_f = rgb.astype(np.float32) / 255.0
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray_f = gray.astype(np.float32) / 255.0
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    features = {}

    for idx, name in enumerate(["r", "g", "b"]):
        channel = rgb_f[:, :, idx]
        features["sp_color_{}_mean".format(name)] = float(channel.mean())
        features["sp_color_{}_std".format(name)] = float(channel.std())
        features["sp_color_{}_skew".format(name)] = _skew(channel)

    for idx, name in enumerate(["h", "s", "v"]):
        channel = hsv[:, :, idx]
        ranges = (0, 180) if name == "h" else (0, 256)
        bins = 12 if name == "h" else 8
        hist = _safe_hist(channel, bins, ranges)
        for i, value in enumerate(hist):
            features["sp_hsv_{}_{:02d}".format(name, i)] = float(value)

    gray_hist = _safe_hist(gray, 16, (0, 256))
    for i, value in enumerate(gray_hist):
        features["sp_gray_hist_{:02d}".format(i)] = float(value)

    lbp = _lbp_hist(gray)
    for i, value in enumerate(lbp):
        features["sp_lbp_{:02d}".format(i)] = float(value)

    hog = _hog_lite(gray_f, cells=4, bins=9)
    for i, value in enumerate(hog):
        features["sp_hog_{:03d}".format(i)] = float(value)

    edges = cv2.Canny(gray, 80, 160)
    features["sp_edge_density"] = float((edges > 0).mean())
    features["sp_gray_mean"] = float(gray_f.mean())
    features["sp_gray_std"] = float(gray_f.std())
    features["sp_gray_entropy"] = float(-np.sum(gray_hist * np.log2(gray_hist + 1e-12)) / math.log(16, 2))

    return features


def build_spatial_feature_table(freq_features, output_csv, image_size=128, max_images=0):
    meta_cols = ["path", "file", "class_id", "class_index", "class_name"]
    rows = []
    frame = freq_features[meta_cols].copy()
    if max_images and max_images > 0 and max_images < len(frame):
        frame = (
            frame.groupby("class_name", group_keys=False)
            .apply(lambda x: x.sample(min(len(x), max(1, max_images // frame["class_name"].nunique())), random_state=42))
            .reset_index(drop=True)
        )

    for idx, rec in enumerate(frame.to_dict("records"), 1):
        row = dict(rec)
        row.update(extract_spatial_features(rec["path"], image_size=image_size))
        rows.append(row)
        if idx % 500 == 0 or idx == len(frame):
            print("Spatial features {}/{}".format(idx, len(frame)))

    out = pd.DataFrame(rows)
    parent = os.path.dirname(output_csv)
    if parent and not os.path.isdir(parent):
        os.makedirs(parent)
    out.to_csv(output_csv, index=False, encoding="utf-8-sig")
    return out
