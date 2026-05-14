from __future__ import division

import os

import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler

from freqrsir.analysis import META_COLUMNS, feature_columns


def inject_symmetric_noise(features, noise_rate, seed=42):
    rng = np.random.RandomState(seed)
    out = features.copy()
    classes = sorted(out["class_name"].unique())
    out["true_label"] = out["class_name"]
    out["noisy_label"] = out["class_name"]
    out["is_noisy"] = 0

    noisy_indices = []
    for cls in classes:
        cls_idx = out.index[out["class_name"] == cls].values
        n_noisy = int(round(len(cls_idx) * noise_rate))
        if n_noisy <= 0:
            continue
        chosen = rng.choice(cls_idx, size=n_noisy, replace=False)
        other_classes = [c for c in classes if c != cls]
        replacement = rng.choice(other_classes, size=n_noisy, replace=True)
        out.loc[chosen, "noisy_label"] = replacement
        out.loc[chosen, "is_noisy"] = 1
        noisy_indices.extend(chosen.tolist())
    out["noise_rate"] = noise_rate
    out["seed"] = seed
    out["noise_type"] = "symmetric"
    return out


def inject_asymmetric_noise(features, noise_rate, mapping, seed=42, noise_type="semantic_asymmetric"):
    rng = np.random.RandomState(seed)
    out = features.copy()
    classes = set(out["class_name"].unique())
    out["true_label"] = out["class_name"]
    out["noisy_label"] = out["class_name"]
    out["is_noisy"] = 0

    for source, target in mapping.items():
        if source not in classes or target not in classes or source == target:
            continue
        cls_idx = out.index[out["class_name"] == source].values
        n_noisy = int(round(len(cls_idx) * noise_rate))
        if n_noisy <= 0:
            continue
        chosen = rng.choice(cls_idx, size=n_noisy, replace=False)
        out.loc[chosen, "noisy_label"] = target
        out.loc[chosen, "is_noisy"] = 1

    out["noise_rate"] = noise_rate
    out["seed"] = seed
    out["noise_type"] = noise_type
    return out


def _build_prototypes(x, labels):
    labels = np.asarray(labels)
    classes = sorted(pd.Series(labels).unique())
    prototypes = []
    for cls in classes:
        prototypes.append(x[labels == cls].mean(axis=0))
    return classes, np.vstack(prototypes)


def _default_detector_columns(noisy_frame):
    cols = feature_columns(noisy_frame)
    return [
        c
        for c in cols
        if c
        not in (
            "true_label",
            "noisy_label",
            "is_noisy",
            "noise_rate",
            "noise_type",
            "seed",
            "assigned_distance",
            "nearest_distance",
            "margin_score",
            "z_score",
            "suspicious_score",
            "method",
        )
    ]


def score_with_prototypes(noisy_frame, feature_cols=None):
    if feature_cols is None:
        feature_cols = _default_detector_columns(noisy_frame)
    feature_cols = list(feature_cols)
    scaler = StandardScaler()
    x = scaler.fit_transform(noisy_frame[feature_cols].values)
    labels = noisy_frame["noisy_label"].values
    classes, prototypes = _build_prototypes(x, labels)
    dist = pairwise_distances(x, prototypes, metric="euclidean")
    class_to_pos = {cls: i for i, cls in enumerate(classes)}
    assigned_pos = np.array([class_to_pos[label] for label in labels], dtype=np.int64)
    assigned_distance = dist[np.arange(len(dist)), assigned_pos]
    masked = dist.copy()
    masked[np.arange(len(dist)), assigned_pos] = np.inf
    nearest_distance = masked.min(axis=1)
    margin_score = assigned_distance - nearest_distance

    scored = noisy_frame.copy()
    scored["assigned_distance"] = assigned_distance
    scored["nearest_distance"] = nearest_distance
    scored["margin_score"] = margin_score

    z_parts = []
    for label, sub in scored.groupby("noisy_label"):
        mean = sub["assigned_distance"].mean()
        std = sub["assigned_distance"].std()
        if not np.isfinite(std) or std < 1e-12:
            std = 1.0
        z_parts.append((sub["assigned_distance"] - mean) / std)
    scored["z_score"] = pd.concat(z_parts).sort_index()
    scored["suspicious_score"] = scored["margin_score"] + scored["z_score"]
    return scored


def score_with_weighted_groups(noisy_frame, feature_cols, group_weights):
    feature_cols = list(feature_cols)
    scaler = StandardScaler()
    x = scaler.fit_transform(noisy_frame[feature_cols].values)
    col_to_pos = {col: i for i, col in enumerate(feature_cols)}
    for cols, weight in group_weights:
        positions = [col_to_pos[col] for col in cols if col in col_to_pos]
        if positions:
            x[:, positions] *= float(weight)

    labels = noisy_frame["noisy_label"].values
    classes, prototypes = _build_prototypes(x, labels)
    dist = pairwise_distances(x, prototypes, metric="euclidean")
    class_to_pos = {cls: i for i, cls in enumerate(classes)}
    assigned_pos = np.array([class_to_pos[label] for label in labels], dtype=np.int64)
    assigned_distance = dist[np.arange(len(dist)), assigned_pos]
    masked = dist.copy()
    masked[np.arange(len(dist)), assigned_pos] = np.inf
    nearest_distance = masked.min(axis=1)
    margin_score = assigned_distance - nearest_distance

    scored = noisy_frame.copy()
    scored["assigned_distance"] = assigned_distance
    scored["nearest_distance"] = nearest_distance
    scored["margin_score"] = margin_score

    z_parts = []
    for label, sub in scored.groupby("noisy_label"):
        mean = sub["assigned_distance"].mean()
        std = sub["assigned_distance"].std()
        if not np.isfinite(std) or std < 1e-12:
            std = 1.0
        z_parts.append((sub["assigned_distance"] - mean) / std)
    scored["z_score"] = pd.concat(z_parts).sort_index()
    scored["suspicious_score"] = scored["margin_score"] + scored["z_score"]
    return scored


def score_with_frequency_prototypes(noisy_frame):
    return score_with_prototypes(noisy_frame)


def evaluate_detection(scored):
    y_true = scored["is_noisy"].astype(int).values
    score = scored["suspicious_score"].values
    total_noisy = int(y_true.sum())
    if total_noisy <= 0:
        raise ValueError("No noisy samples to evaluate.")

    order = np.argsort(-score)
    pred = np.zeros(len(scored), dtype=np.int64)
    pred[order[:total_noisy]] = 1
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    precision = tp / float(tp + fp + 1e-12)
    recall = tp / float(tp + fn + 1e-12)
    f1 = 2.0 * precision * recall / float(precision + recall + 1e-12)

    pr_precision, pr_recall, _ = precision_recall_curve(y_true, score)
    pr_auc = auc(pr_recall, pr_precision)
    try:
        roc_auc = roc_auc_score(y_true, score)
    except Exception:
        roc_auc = np.nan

    return {
        "method": str(scored["method"].iloc[0]) if "method" in scored.columns else "frequency",
        "noise_type": str(scored["noise_type"].iloc[0]) if "noise_type" in scored.columns else "symmetric",
        "noise_rate": float(scored["noise_rate"].iloc[0]),
        "seed": int(scored["seed"].iloc[0]),
        "num_images": int(len(scored)),
        "num_noisy": total_noisy,
        "precision_at_noise_rate": precision,
        "recall_at_noise_rate": recall,
        "f1_at_noise_rate": f1,
        "pr_auc": float(pr_auc),
        "roc_auc": float(roc_auc),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def save_noise_outputs(output_dir, metrics, scored_frames):
    if not os.path.isdir(output_dir):
        os.makedirs(output_dir)
    metrics_frame = pd.DataFrame(metrics)
    metrics_path = os.path.join(output_dir, "noise_detection_metrics.csv")
    metrics_frame.to_csv(metrics_path, index=False, encoding="utf-8-sig")

    mean_metrics = (
        metrics_frame.groupby("noise_rate")
        [
            [
                "precision_at_noise_rate",
                "recall_at_noise_rate",
                "f1_at_noise_rate",
                "pr_auc",
                "roc_auc",
            ]
        ]
        .mean()
        .reset_index()
    )
    mean_path = os.path.join(output_dir, "noise_detection_summary.csv")
    mean_metrics.to_csv(mean_path, index=False, encoding="utf-8-sig")

    all_scores = pd.concat(scored_frames, ignore_index=True)
    scores_path = os.path.join(output_dir, "noise_detection_scores.csv")
    all_scores.to_csv(scores_path, index=False, encoding="utf-8-sig")
    return {
        "metrics": metrics_path,
        "summary": mean_path,
        "scores": scores_path,
    }
