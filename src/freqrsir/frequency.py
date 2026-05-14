from __future__ import division

import math

import numpy as np
from PIL import Image
from scipy.fftpack import dct


def load_gray_image(path, image_size=256):
    img = Image.open(path).convert("L")
    img = img.resize((image_size, image_size), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr


def safe_normalize(values, eps=1e-12):
    values = np.asarray(values, dtype=np.float64)
    total = float(values.sum())
    if total <= eps:
        return np.zeros_like(values, dtype=np.float64)
    return values / total


def fft_log_amplitude(gray):
    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    amp = np.log1p(np.abs(spectrum))
    return amp.astype(np.float32)


def dct_energy_map(gray):
    coeff = dct(dct(gray.T, norm="ortho").T, norm="ortho")
    return np.log1p(np.abs(coeff)).astype(np.float32)


def haar_subbands(gray):
    h, w = gray.shape
    h2 = h - (h % 2)
    w2 = w - (w % 2)
    x = gray[:h2, :w2]
    a = x[0::2, 0::2]
    b = x[0::2, 1::2]
    c = x[1::2, 0::2]
    d = x[1::2, 1::2]
    ll = (a + b + c + d) / 4.0
    lh = (a - b + c - d) / 4.0
    hl = (a + b - c - d) / 4.0
    hh = (a - b - c + d) / 4.0
    return ll, lh, hl, hh


def radial_profile(power_map, bins=32, centered=True):
    h, w = power_map.shape
    if centered:
        cy = (h - 1) / 2.0
        cx = (w - 1) / 2.0
    else:
        cy = 0.0
        cx = 0.0
    y, x = np.indices((h, w))
    radius = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    radius = radius / (radius.max() + 1e-12)
    edges = np.linspace(0.0, 1.0, bins + 1)
    profile = np.zeros(bins, dtype=np.float64)
    for i in range(bins):
        mask = (radius >= edges[i]) & (radius < edges[i + 1])
        if np.any(mask):
            profile[i] = float(power_map[mask].mean())
    return profile


def band_energy_ratios(power_map, centered=True):
    h, w = power_map.shape
    if centered:
        cy = (h - 1) / 2.0
        cx = (w - 1) / 2.0
    else:
        cy = 0.0
        cx = 0.0
    y, x = np.indices((h, w))
    radius = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    radius = radius / (radius.max() + 1e-12)
    energy = np.maximum(power_map.astype(np.float64), 0.0)
    total = float(energy.sum()) + 1e-12
    low = float(energy[radius < 0.20].sum()) / total
    mid = float(energy[(radius >= 0.20) & (radius < 0.50)].sum()) / total
    high = float(energy[radius >= 0.50].sum()) / total
    return low, mid, high


def spectral_entropy(profile):
    p = safe_normalize(profile)
    entropy = -float(np.sum(p * np.log2(p + 1e-12)))
    max_entropy = math.log(max(len(p), 2), 2)
    return entropy / max_entropy


def spectral_centroid_spread(profile):
    p = safe_normalize(profile)
    idx = np.linspace(0.0, 1.0, len(p))
    centroid = float((idx * p).sum())
    spread = float(np.sqrt(((idx - centroid) ** 2 * p).sum()))
    cdf = np.cumsum(p)
    rolloff_idx = int(np.searchsorted(cdf, 0.85))
    rolloff = float(idx[min(rolloff_idx, len(idx) - 1)])
    return centroid, spread, rolloff


def directional_anisotropy(power_map):
    h, w = power_map.shape
    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0
    y, x = np.indices((h, w))
    angle = np.arctan2(y - cy, x - cx)
    energy = np.maximum(power_map.astype(np.float64), 0.0)
    total = float(energy.sum()) + 1e-12
    c = float((energy * np.cos(2 * angle)).sum()) / total
    s = float((energy * np.sin(2 * angle)).sum()) / total
    return float(np.sqrt(c * c + s * s))


def extract_frequency_features(path, image_size=256, radial_bins=32):
    gray = load_gray_image(path, image_size)
    fft_map = fft_log_amplitude(gray)
    dct_map = dct_energy_map(gray)
    ll, lh, hl, hh = haar_subbands(gray)

    features = {}
    radial_vectors = {}

    for prefix, power_map, centered in [
        ("fft", fft_map, True),
        ("dct", dct_map, False),
    ]:
        profile = radial_profile(power_map, bins=radial_bins, centered=centered)
        radial_vectors[prefix] = profile
        low, mid, high = band_energy_ratios(power_map, centered=centered)
        centroid, spread, rolloff = spectral_centroid_spread(profile)
        features[prefix + "_low_ratio"] = low
        features[prefix + "_mid_ratio"] = mid
        features[prefix + "_high_ratio"] = high
        features[prefix + "_entropy"] = spectral_entropy(profile)
        features[prefix + "_centroid"] = centroid
        features[prefix + "_spread"] = spread
        features[prefix + "_rolloff85"] = rolloff
        if prefix == "fft":
            features[prefix + "_anisotropy"] = directional_anisotropy(power_map)

    wave_energies = np.array(
        [
            float(np.mean(ll ** 2)),
            float(np.mean(lh ** 2)),
            float(np.mean(hl ** 2)),
            float(np.mean(hh ** 2)),
        ],
        dtype=np.float64,
    )
    wave_ratios = safe_normalize(wave_energies)
    features["haar_ll_ratio"] = float(wave_ratios[0])
    features["haar_lh_ratio"] = float(wave_ratios[1])
    features["haar_hl_ratio"] = float(wave_ratios[2])
    features["haar_hh_ratio"] = float(wave_ratios[3])
    features["haar_detail_ratio"] = float(wave_ratios[1:].sum())

    return features, radial_vectors, fft_map, dct_map

