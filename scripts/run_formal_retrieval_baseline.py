from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL_DIR = PROJECT_DIR / "outputs" / "formal_protocol" / "resisc45_v1"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "outputs" / "formal_retrieval_baseline" / "resisc45_v1"
DEFAULT_FEATURES = {
    "frequency_basic": PROJECT_DIR / "outputs" / "first_round_full" / "features.csv",
    "frequency_radial": PROJECT_DIR / "outputs" / "first_round_full" / "radial_profiles.csv",
    "spatial": PROJECT_DIR / "outputs" / "third_round_joint" / "spatial_features.csv",
}
K_VALUES = [1, 5, 10, 20]
META_COLUMNS = {"path", "file", "class_id", "class_index", "class_name", "path_norm"}


def normalize_path(value: object) -> str:
    return str(value).replace("\\", "/").lower()


def read_protocol(protocol_dir: Path) -> dict[str, pd.DataFrame]:
    frames = {}
    for split_name in ["train_clean", "query", "gallery"]:
        path = protocol_dir / f"{split_name}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing protocol file: {path}")
        frame = pd.read_csv(path)
        frame["path_norm"] = frame["path"].map(normalize_path)
        frames[split_name] = frame
    return frames


def feature_columns(frame: pd.DataFrame, prefixes: tuple[str, ...]) -> list[str]:
    cols = []
    for col in frame.columns:
        if col in META_COLUMNS:
            continue
        if prefixes and not col.startswith(prefixes):
            continue
        if pd.api.types.is_numeric_dtype(frame[col]):
            cols.append(col)
    return cols


def load_feature_file(path: Path, prefixes: tuple[str, ...]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing feature file: {path}")
    frame = pd.read_csv(path)
    frame["path_norm"] = frame["path"].map(normalize_path)
    cols = feature_columns(frame, prefixes)
    if not cols:
        raise ValueError(f"No numeric feature columns found in {path}")
    out = frame[["path_norm", *cols]].copy()
    duplicated = out["path_norm"].duplicated().sum()
    if duplicated:
        raise ValueError(f"Feature file has duplicated paths: {path}, duplicated={duplicated}")
    return out.set_index("path_norm")


def build_feature_tables() -> dict[str, pd.DataFrame]:
    basic = load_feature_file(
        DEFAULT_FEATURES["frequency_basic"],
        prefixes=("fft_", "dct_", "haar_"),
    )
    radial = load_feature_file(
        DEFAULT_FEATURES["frequency_radial"],
        prefixes=("fft_radial_", "dct_radial_"),
    )
    spatial = load_feature_file(
        DEFAULT_FEATURES["spatial"],
        prefixes=("sp_",),
    )

    frequency_all = basic.join(radial, how="inner")
    spatial_frequency = spatial.join(frequency_all, how="inner")

    return {
        "Frequency-basic": basic,
        "Frequency-radial": radial,
        "Frequency-all": frequency_all,
        "Spatial": spatial,
        "Spatial+Frequency": spatial_frequency,
    }


def align_features(feature_frame: pd.DataFrame, split_frame: pd.DataFrame, split_name: str) -> np.ndarray:
    paths = split_frame["path_norm"].tolist()
    missing = [p for p in paths if p not in feature_frame.index]
    if missing:
        preview = ", ".join(missing[:3])
        raise ValueError(f"{split_name} has {len(missing)} paths missing features, examples: {preview}")
    arr = feature_frame.loc[paths].to_numpy(dtype=np.float32, copy=True)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def standardize_from_train(
    x_train: np.ndarray,
    x_query: np.ndarray,
    x_gallery: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    mean = x_train.mean(axis=0, keepdims=True)
    std = x_train.std(axis=0, keepdims=True)
    std[std < 1e-8] = 1.0
    q = (x_query - mean) / std
    g = (x_gallery - mean) / std
    return np.nan_to_num(q, nan=0.0).astype(np.float32), np.nan_to_num(g, nan=0.0).astype(np.float32)


def evaluate_retrieval(
    x_query: np.ndarray,
    query_labels: np.ndarray,
    x_gallery: np.ndarray,
    gallery_labels: np.ndarray,
    batch_size: int,
) -> tuple[dict[str, float], pd.DataFrame]:
    gallery_label_counts = pd.Series(gallery_labels).value_counts().to_dict()
    gallery_norm = np.sum(x_gallery * x_gallery, axis=1, dtype=np.float32)

    rows = []
    for start in range(0, len(x_query), batch_size):
        stop = min(start + batch_size, len(x_query))
        q_batch = x_query[start:stop]
        q_norm = np.sum(q_batch * q_batch, axis=1, dtype=np.float32)[:, None]
        dist = q_norm + gallery_norm[None, :] - 2.0 * (q_batch @ x_gallery.T)
        dist = np.maximum(dist, 0.0)
        order = np.argsort(dist, axis=1)

        for local_idx, sorted_idx in enumerate(order):
            query_idx = start + local_idx
            label = query_labels[query_idx]
            sorted_labels = gallery_labels[sorted_idx]
            relevant = sorted_labels == label
            total_relevant = int(gallery_label_counts.get(label, 0))
            if total_relevant == 0:
                ap = 0.0
            else:
                relevant_ranks = np.flatnonzero(relevant) + 1
                precision_at_hits = np.arange(1, len(relevant_ranks) + 1, dtype=np.float32) / relevant_ranks
                ap = float(precision_at_hits.sum() / total_relevant)

            row = {
                "query_index": query_idx,
                "query_label": label,
                "ap": ap,
                "top1_label": sorted_labels[0],
                "top1_correct": int(sorted_labels[0] == label),
            }
            for k in K_VALUES:
                hits = int(relevant[:k].sum())
                row[f"p@{k}"] = hits / float(k)
                row[f"r@{k}"] = hits / float(total_relevant) if total_relevant else 0.0
            rows.append(row)

    per_query = pd.DataFrame(rows)
    summary = {
        "query_count": int(len(x_query)),
        "gallery_count": int(len(x_gallery)),
        "mAP": float(per_query["ap"].mean()),
        "Top1": float(per_query["top1_correct"].mean()),
    }
    for k in K_VALUES:
        summary[f"P@{k}"] = float(per_query[f"p@{k}"].mean())
        summary[f"R@{k}"] = float(per_query[f"r@{k}"].mean())
    return summary, per_query


def make_per_class_metrics(method: str, per_query: pd.DataFrame) -> pd.DataFrame:
    metric_cols = ["ap", "top1_correct", *[f"p@{k}" for k in K_VALUES], *[f"r@{k}" for k in K_VALUES]]
    out = per_query.groupby("query_label", as_index=False)[metric_cols].mean()
    out = out.rename(columns={"query_label": "class_name", "ap": "mAP", "top1_correct": "Top1"})
    out.insert(0, "method", method)
    return out


def make_error_pairs(method: str, per_query: pd.DataFrame) -> pd.DataFrame:
    wrong = per_query[per_query["top1_correct"] == 0]
    if wrong.empty:
        return pd.DataFrame(columns=["method", "query_label", "top1_label", "count"])
    out = (
        wrong.groupby(["query_label", "top1_label"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
        .sort_values("count", ascending=False)
        .head(30)
    )
    out.insert(0, "method", method)
    return out


def format_float(value: float) -> str:
    return f"{value:.4f}"


def table_html(frame: pd.DataFrame, max_rows: int | None = None) -> str:
    view = frame if max_rows is None else frame.head(max_rows)
    return view.to_html(index=False, escape=True, float_format=lambda x: f"{x:.4f}")


def build_report(
    output_dir: Path,
    metrics: pd.DataFrame,
    per_class: pd.DataFrame,
    error_pairs: pd.DataFrame,
    protocol_meta: dict[str, object],
) -> None:
    metrics_view = metrics.copy()
    chart_rows = metrics_view.sort_values("mAP", ascending=False)
    max_map = max(float(chart_rows["mAP"].max()), 1e-8)
    bars = []
    for _, row in chart_rows.iterrows():
        width = 100.0 * float(row["mAP"]) / max_map
        bars.append(
            f'<div class="bar-row"><span>{html.escape(str(row["method"]))}</span>'
            f'<div class="bar-track"><div class="bar" style="width:{width:.2f}%"></div></div>'
            f'<strong>{float(row["mAP"]):.4f}</strong></div>'
        )

    best_method = str(chart_rows.iloc[0]["method"])
    best_map = float(chart_rows.iloc[0]["mAP"])
    html_text = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>正式检索 baseline 结果</title>
  <style>
    body {{ margin: 0; font-family: "Microsoft YaHei", Arial, sans-serif; color: #1f2937; background: #f8fafc; }}
    main {{ max-width: 1180px; margin: 0 auto; padding: 32px 24px 56px; }}
    h1 {{ margin: 0 0 8px; font-size: 30px; }}
    h2 {{ margin-top: 34px; font-size: 22px; border-left: 5px solid #2563eb; padding-left: 10px; }}
    p {{ line-height: 1.75; }}
    .note {{ background: #ffffff; border: 1px solid #dbe4f0; border-radius: 8px; padding: 16px 18px; }}
    table {{ border-collapse: collapse; width: 100%; background: #ffffff; margin-top: 12px; font-size: 14px; }}
    th, td {{ border: 1px solid #d7e0ea; padding: 8px 10px; text-align: left; }}
    th {{ background: #eaf2fb; }}
    .bar-row {{ display: grid; grid-template-columns: 180px 1fr 80px; gap: 12px; align-items: center; margin: 10px 0; }}
    .bar-track {{ height: 18px; background: #e5e7eb; border-radius: 4px; overflow: hidden; }}
    .bar {{ height: 100%; background: #2563eb; }}
    .small {{ color: #64748b; font-size: 13px; }}
  </style>
</head>
<body>
<main>
  <h1>RESISC45 正式检索 Baseline</h1>
  <p class="small">本报告基于已固定的 train/query/gallery 协议和已提取的传统空间域、频率域特征，未使用深度学习训练。</p>

  <section class="note">
    <p><strong>实验目的：</strong>先固定正式检索评价链路，得到传统特征下界。后续深度学习模型、噪声鲁棒训练和本文方法都将沿用同一套 query/gallery 指标计算方式。</p>
    <p><strong>协议：</strong>训练集 {protocol_meta["train_count"]} 张，查询集 {protocol_meta["query_count"]} 张，图库集 {protocol_meta["gallery_count"]} 张，类别数 {protocol_meta["class_count"]}。特征标准化参数仅由训练集估计，query/gallery 不参与标准化参数拟合。</p>
    <p><strong>当前最好方法：</strong>{html.escape(best_method)}，mAP = {best_map:.4f}。</p>
  </section>

  <h2>总体结果</h2>
  {table_html(metrics_view)}

  <h2>mAP 对比图</h2>
  <div class="note">
    {''.join(bars)}
  </div>

  <h2>各类别结果</h2>
  <p>下表展示每个方法在各类别 query 上的平均检索表现，用于后续分析哪些地物类别容易混淆。</p>
  {table_html(per_class, max_rows=80)}

  <h2>Top-1 主要混淆对</h2>
  <p>当检索第一名类别错误时，统计 query 类别被错误检索成哪个类别。该表可帮助定位后续方法需要重点改进的类别对。</p>
  {table_html(error_pairs, max_rows=80)}
</main>
</body>
</html>
"""
    (output_dir / "report.html").write_text(html_text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run formal query-gallery retrieval baselines.")
    parser.add_argument("--protocol-dir", type=Path, default=DEFAULT_PROTOCOL_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    protocol = read_protocol(args.protocol_dir)
    feature_tables = build_feature_tables()

    query_labels = protocol["query"]["true_label"].to_numpy()
    gallery_labels = protocol["gallery"]["true_label"].to_numpy()
    metrics_rows = []
    per_class_parts = []
    error_pair_parts = []

    for method, feature_frame in feature_tables.items():
        print(f"[baseline] {method}: {feature_frame.shape[1]} dims", flush=True)
        x_train = align_features(feature_frame, protocol["train_clean"], "train")
        x_query = align_features(feature_frame, protocol["query"], "query")
        x_gallery = align_features(feature_frame, protocol["gallery"], "gallery")
        x_query, x_gallery = standardize_from_train(x_train, x_query, x_gallery)
        summary, per_query = evaluate_retrieval(
            x_query=x_query,
            query_labels=query_labels,
            x_gallery=x_gallery,
            gallery_labels=gallery_labels,
            batch_size=args.batch_size,
        )
        summary = {"method": method, "feature_dim": int(feature_frame.shape[1]), **summary}
        metrics_rows.append(summary)
        per_query.insert(0, "method", method)
        per_query.to_csv(args.output_dir / f"per_query_{method.lower().replace('+', '_plus_')}.csv", index=False)
        per_class_parts.append(make_per_class_metrics(method, per_query))
        error_pair_parts.append(make_error_pairs(method, per_query))

    metrics = pd.DataFrame(metrics_rows).sort_values("mAP", ascending=False).reset_index(drop=True)
    per_class = pd.concat(per_class_parts, ignore_index=True)
    error_pairs = pd.concat(error_pair_parts, ignore_index=True) if error_pair_parts else pd.DataFrame()

    metrics.to_csv(args.output_dir / "retrieval_metrics.csv", index=False)
    per_class.to_csv(args.output_dir / "retrieval_per_class.csv", index=False)
    error_pairs.to_csv(args.output_dir / "top1_error_pairs.csv", index=False)

    protocol_meta = {
        "protocol_dir": str(args.protocol_dir),
        "train_count": int(len(protocol["train_clean"])),
        "query_count": int(len(protocol["query"])),
        "gallery_count": int(len(protocol["gallery"])),
        "class_count": int(protocol["query"]["true_label"].nunique()),
        "k_values": K_VALUES,
        "standardization": "fit on train_clean only",
        "distance": "squared Euclidean distance on z-scored features",
    }
    (args.output_dir / "run_config.json").write_text(
        json.dumps(protocol_meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    build_report(args.output_dir, metrics, per_class, error_pairs, protocol_meta)
    print(f"[done] outputs saved to {args.output_dir}", flush=True)
    print(metrics.to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
