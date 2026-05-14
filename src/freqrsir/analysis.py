from __future__ import division

import os

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler


META_COLUMNS = ["path", "file", "class_id", "class_index", "class_name"]


def display_label(class_id, class_name):
    if str(class_id) == str(class_name):
        return str(class_name)
    return "{}:{}".format(class_id, class_name)


def feature_columns(frame):
    return [c for c in frame.columns if c not in META_COLUMNS]


def build_class_summary(features):
    cols = feature_columns(features)
    grouped = features.groupby(["class_id", "class_name"])[cols]
    means = grouped.mean().reset_index()
    stds = grouped.std().reset_index()
    counts = features.groupby(["class_id", "class_name"]).size().reset_index(name="count")
    summary = counts.merge(means, on=["class_id", "class_name"])
    stds = stds.rename(columns={c: c + "_std" for c in cols})
    summary = summary.merge(stds, on=["class_id", "class_name"])
    return summary


def class_distance_matrix(features):
    cols = feature_columns(features)
    class_means = features.groupby(["class_id", "class_name"])[cols].mean().reset_index()
    x = class_means[cols].values
    x = StandardScaler().fit_transform(x)
    dist = pairwise_distances(x, metric="euclidean")
    labels = [
        display_label(row.class_id, row.class_name)
        for row in class_means[["class_id", "class_name"]].itertuples(index=False)
    ]
    matrix = pd.DataFrame(dist, index=labels, columns=labels)
    return matrix, class_means


def nearest_pairs(distance_matrix, top_k=80):
    rows = []
    labels = list(distance_matrix.index)
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            rows.append(
                {
                    "class_a": labels[i],
                    "class_b": labels[j],
                    "distance": float(distance_matrix.iloc[i, j]),
                }
            )
    rows = sorted(rows, key=lambda x: x["distance"])
    return pd.DataFrame(rows[:top_k])


def farthest_pairs(distance_matrix, top_k=40):
    rows = []
    labels = list(distance_matrix.index)
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            rows.append(
                {
                    "class_a": labels[i],
                    "class_b": labels[j],
                    "distance": float(distance_matrix.iloc[i, j]),
                }
            )
    rows = sorted(rows, key=lambda x: x["distance"], reverse=True)
    return pd.DataFrame(rows[:top_k])


def pca_projection(features):
    cols = feature_columns(features)
    x = StandardScaler().fit_transform(features[cols].values)
    pca = PCA(n_components=2, random_state=42)
    xy = pca.fit_transform(x)
    out = features[["class_id", "class_name", "file", "path"]].copy()
    out["pc1"] = xy[:, 0]
    out["pc2"] = xy[:, 1]
    out["explained_pc1"] = pca.explained_variance_ratio_[0]
    out["explained_pc2"] = pca.explained_variance_ratio_[1]
    return out


def save_tables(output_dir, features):
    if not os.path.isdir(output_dir):
        os.makedirs(output_dir)
    features_path = os.path.join(output_dir, "features.csv")
    features.to_csv(features_path, index=False, encoding="utf-8-sig")

    summary = build_class_summary(features)
    summary_path = os.path.join(output_dir, "class_summary.csv")
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    distances, class_means = class_distance_matrix(features)
    distances_path = os.path.join(output_dir, "class_distance_matrix.csv")
    distances.to_csv(distances_path, encoding="utf-8-sig")

    near = nearest_pairs(distances)
    near_path = os.path.join(output_dir, "nearest_class_pairs.csv")
    near.to_csv(near_path, index=False, encoding="utf-8-sig")

    far = farthest_pairs(distances)
    far_path = os.path.join(output_dir, "farthest_class_pairs.csv")
    far.to_csv(far_path, index=False, encoding="utf-8-sig")

    pca = pca_projection(features)
    pca_path = os.path.join(output_dir, "pca_projection.csv")
    pca.to_csv(pca_path, index=False, encoding="utf-8-sig")

    return {
        "features": features_path,
        "summary": summary_path,
        "distances": distances_path,
        "nearest": near_path,
        "farthest": far_path,
        "pca": pca_path,
    }
