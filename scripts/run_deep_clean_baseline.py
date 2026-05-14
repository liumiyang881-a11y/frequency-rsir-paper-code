from __future__ import annotations

import argparse
import html
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision.models import ResNet18_Weights, ResNet50_Weights


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL_DIR = PROJECT_DIR / "outputs" / "formal_protocol" / "resisc45_v1"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "outputs" / "deep_clean_baseline" / "resisc45_v1"
K_VALUES = [1, 5, 10, 20]


def normalize_path(value: object) -> str:
    return str(value).replace("\\", "/")


class ImagePathDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform):
        self.paths = [normalize_path(p) for p in frame["path"].tolist()]
        self.labels = frame["true_label"].tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        path = self.paths[index]
        with Image.open(path) as img:
            image = img.convert("RGB")
        return self.transform(image), self.labels[index], path


def build_model(model_name: str, weights_version: str) -> tuple[nn.Module, object, int, str]:
    if model_name == "resnet18":
        weights = ResNet18_Weights.IMAGENET1K_V1
        model = models.resnet18(weights=weights)
        feature_dim = model.fc.in_features
        weights_name = weights.name
    elif model_name == "resnet50":
        weights = ResNet50_Weights.IMAGENET1K_V2 if weights_version == "v2" else ResNet50_Weights.IMAGENET1K_V1
        model = models.resnet50(weights=weights)
        feature_dim = model.fc.in_features
        weights_name = weights.name
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    model.fc = nn.Identity()
    model.eval()
    return model, weights.transforms(), feature_dim, weights_name


@torch.inference_mode()
def extract_features(
    model: nn.Module,
    frame: pd.DataFrame,
    transform,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    split_name: str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    dataset = ImagePathDataset(frame, transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )
    features = []
    labels = []
    paths = []
    started = time.time()
    for batch_idx, (images, batch_labels, batch_paths) in enumerate(loader, start=1):
        images = images.to(device)
        feats = model(images).detach().cpu().numpy().astype(np.float32)
        features.append(feats)
        labels.extend(list(batch_labels))
        paths.extend(list(batch_paths))
        if batch_idx == 1 or batch_idx % 10 == 0 or batch_idx == len(loader):
            done = min(batch_idx * batch_size, len(dataset))
            elapsed = time.time() - started
            print(f"[{split_name}] {done}/{len(dataset)} images, elapsed={elapsed:.1f}s", flush=True)
    return np.vstack(features), np.asarray(labels, dtype=object), paths


def l2_normalize(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    norm[norm < 1e-12] = 1.0
    return (x / norm).astype(np.float32)


def evaluate_retrieval(
    x_query: np.ndarray,
    query_labels: np.ndarray,
    x_gallery: np.ndarray,
    gallery_labels: np.ndarray,
    batch_size: int,
) -> tuple[dict[str, float], pd.DataFrame]:
    gallery_label_counts = pd.Series(gallery_labels).value_counts().to_dict()
    rows = []
    for start in range(0, len(x_query), batch_size):
        stop = min(start + batch_size, len(x_query))
        sims = x_query[start:stop] @ x_gallery.T
        order = np.argsort(-sims, axis=1)
        for local_idx, sorted_idx in enumerate(order):
            query_idx = start + local_idx
            label = query_labels[query_idx]
            sorted_labels = gallery_labels[sorted_idx]
            relevant = sorted_labels == label
            total_relevant = int(gallery_label_counts.get(label, 0))
            relevant_ranks = np.flatnonzero(relevant) + 1
            if total_relevant and len(relevant_ranks):
                precision_at_hits = np.arange(1, len(relevant_ranks) + 1, dtype=np.float32) / relevant_ranks
                ap = float(precision_at_hits.sum() / total_relevant)
            else:
                ap = 0.0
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
        .head(50)
    )
    out.insert(0, "method", method)
    return out


def table_html(frame: pd.DataFrame, max_rows: int | None = None) -> str:
    view = frame if max_rows is None else frame.head(max_rows)
    return view.to_html(index=False, escape=True, float_format=lambda x: f"{x:.4f}")


def build_report(
    output_dir: Path,
    metrics: pd.DataFrame,
    per_class: pd.DataFrame,
    error_pairs: pd.DataFrame,
    config: dict[str, object],
) -> None:
    best = metrics.iloc[0]
    html_text = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>深度特征 Clean Baseline</title>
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
    .small {{ color: #64748b; font-size: 13px; }}
  </style>
</head>
<body>
<main>
  <h1>RESISC45 深度特征 Clean Baseline</h1>
  <p class="small">本报告使用 ImageNet 预训练 CNN 作为固定特征提取器，不进行遥感数据集训练；query/gallery 协议与正式检索 baseline 一致。</p>
  <section class="note">
    <p><strong>模型：</strong>{html.escape(str(config["model"]))}；<strong>特征维度：</strong>{config["feature_dim"]}；<strong>相似度：</strong>L2 归一化特征的余弦相似度。</p>
    <p><strong>数据：</strong>query {config["query_count"]} 张，gallery {config["gallery_count"]} 张，类别数 {config["class_count"]}。</p>
    <p><strong>当前结果：</strong>{html.escape(str(best["method"]))}，mAP = {float(best["mAP"]):.4f}，P@1 = {float(best["P@1"]):.4f}。</p>
  </section>
  <h2>总体结果</h2>
  {table_html(metrics)}
  <h2>各类别结果</h2>
  {table_html(per_class, max_rows=80)}
  <h2>Top-1 主要混淆对</h2>
  {table_html(error_pairs, max_rows=80)}
</main>
</body>
</html>
"""
    (output_dir / "report.html").write_text(html_text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ImageNet-pretrained clean deep retrieval baseline.")
    parser.add_argument("--protocol-dir", type=Path, default=DEFAULT_PROTOCOL_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model", choices=["resnet18", "resnet50"], default="resnet50")
    parser.add_argument("--weights-version", choices=["v1", "v2"], default="v2")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    query = pd.read_csv(args.protocol_dir / "query.csv")
    gallery = pd.read_csv(args.protocol_dir / "gallery.csv")
    class_count = int(query["true_label"].nunique())

    model, transform, feature_dim, weights_name = build_model(args.model, args.weights_version)
    device = torch.device(args.device if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    model.to(device)

    feature_path = args.output_dir / f"{args.model}_features.npz"
    if feature_path.exists() and not args.force:
        print(f"[cache] loading {feature_path}", flush=True)
        cache = np.load(feature_path, allow_pickle=True)
        x_query = cache["query_features"]
        y_query = cache["query_labels"]
        query_paths = cache["query_paths"].tolist()
        x_gallery = cache["gallery_features"]
        y_gallery = cache["gallery_labels"]
        gallery_paths = cache["gallery_paths"].tolist()
    else:
        print(f"[extract] model={args.model}, device={device}", flush=True)
        x_query, y_query, query_paths = extract_features(
            model, query, transform, args.batch_size, args.num_workers, device, "query"
        )
        x_gallery, y_gallery, gallery_paths = extract_features(
            model, gallery, transform, args.batch_size, args.num_workers, device, "gallery"
        )
        np.savez_compressed(
            feature_path,
            query_features=x_query,
            query_labels=y_query,
            query_paths=np.asarray(query_paths, dtype=object),
            gallery_features=x_gallery,
            gallery_labels=y_gallery,
            gallery_paths=np.asarray(gallery_paths, dtype=object),
        )
        print(f"[cache] saved {feature_path}", flush=True)

    x_query = l2_normalize(x_query)
    x_gallery = l2_normalize(x_gallery)
    summary, per_query = evaluate_retrieval(x_query, y_query, x_gallery, y_gallery, args.eval_batch_size)

    method = f"{args.model.upper()}-ImageNet-{weights_name}"
    metrics = pd.DataFrame([{ "method": method, "feature_dim": feature_dim, **summary }])
    per_query.insert(0, "method", method)
    per_class = make_per_class_metrics(method, per_query)
    error_pairs = make_error_pairs(method, per_query)

    metrics.to_csv(args.output_dir / "retrieval_metrics.csv", index=False)
    per_query.to_csv(args.output_dir / "per_query.csv", index=False)
    per_class.to_csv(args.output_dir / "retrieval_per_class.csv", index=False)
    error_pairs.to_csv(args.output_dir / "top1_error_pairs.csv", index=False)

    config = {
        "model": args.model,
        "weights_name": weights_name,
        "feature_dim": feature_dim,
        "protocol_dir": str(args.protocol_dir),
        "query_count": int(len(query)),
        "gallery_count": int(len(gallery)),
        "class_count": class_count,
        "device": str(device),
        "batch_size": args.batch_size,
        "similarity": "cosine similarity after L2 normalization",
        "weights": "ImageNet pretrained weights from torchvision",
    }
    (args.output_dir / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    build_report(args.output_dir, metrics, per_class, error_pairs, config)
    print(f"[done] outputs saved to {args.output_dir}", flush=True)
    print(metrics.to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
