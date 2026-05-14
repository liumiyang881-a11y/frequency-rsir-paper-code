from __future__ import annotations

import argparse
import html
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights, ResNet50_Weights, ResNet101_Weights


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL_DIR = PROJECT_DIR / "outputs" / "formal_protocol" / "resisc45_v1"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "outputs" / "clean_finetune_baseline" / "resisc45_v1_resnet18_layer4"
K_VALUES = [1, 5, 10, 20]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def normalize_path(value: object) -> str:
    return str(value).replace("\\", "/")


class RetrievalImageDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform, label_column: str = "true_class_id"):
        self.paths = [normalize_path(p) for p in frame["path"].tolist()]
        self.class_names = frame["true_label"].tolist()
        self.targets = frame[label_column].astype(int).tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        path = self.paths[index]
        with Image.open(path) as img:
            image = img.convert("RGB")
        return self.transform(image), self.targets[index], self.class_names[index], path


def build_transforms(input_size: int = 224):
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(input_size, scale=(0.70, 1.00)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            normalize,
        ]
    )
    return train_transform, eval_transform


def build_resnet(model_name: str, num_classes: int, weights_version: str):
    if model_name == "resnet18":
        weights = ResNet18_Weights.IMAGENET1K_V1
        model = models.resnet18(weights=weights)
    elif model_name == "resnet50":
        weights = ResNet50_Weights.IMAGENET1K_V2 if weights_version == "v2" else ResNet50_Weights.IMAGENET1K_V1
        model = models.resnet50(weights=weights)
    elif model_name == "resnet101":
        weights = ResNet101_Weights.IMAGENET1K_V2 if weights_version == "v2" else ResNet101_Weights.IMAGENET1K_V1
        model = models.resnet101(weights=weights)
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    feature_dim = model.fc.in_features
    model.fc = nn.Linear(feature_dim, num_classes)
    return model, feature_dim, weights.name


def configure_trainable_layers(model: nn.Module, train_mode: str) -> None:
    for param in model.parameters():
        param.requires_grad = False
    if train_mode == "fc":
        modules = [model.fc]
    elif train_mode == "layer4":
        modules = [model.layer4, model.fc]
    elif train_mode == "layer3_layer4":
        modules = [model.layer3, model.layer4, model.fc]
    elif train_mode == "full":
        modules = [model]
    else:
        raise ValueError(f"Unsupported train mode: {train_mode}")
    for module in modules:
        for param in module.parameters():
            param.requires_grad = True


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion,
    optimizer,
    device: torch.device,
    epoch: int,
) -> dict[str, float]:
    model.train()
    started = time.time()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    for batch_idx, (images, targets, _, _) in enumerate(loader, start=1):
        images = images.to(device)
        targets = targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        batch_size = int(targets.numel())
        total_loss += float(loss.item()) * batch_size
        total_correct += int((logits.argmax(dim=1) == targets).sum().item())
        total_count += batch_size
        if batch_idx == 1 or batch_idx % 20 == 0 or batch_idx == len(loader):
            elapsed = time.time() - started
            print(
                f"[train] epoch={epoch} batch={batch_idx}/{len(loader)} "
                f"loss={total_loss / total_count:.4f} acc={total_correct / total_count:.4f} elapsed={elapsed:.1f}s",
                flush=True,
            )
    return {
        "epoch": epoch,
        "train_loss": total_loss / total_count,
        "train_acc": total_correct / total_count,
        "elapsed_sec": time.time() - started,
    }


class FeatureModel(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.backbone = nn.Sequential(
            model.conv1,
            model.bn1,
            model.relu,
            model.maxpool,
            model.layer1,
            model.layer2,
            model.layer3,
            model.layer4,
            model.avgpool,
        )

    def forward(self, x):
        x = self.backbone(x)
        return torch.flatten(x, 1)


@torch.inference_mode()
def extract_features(
    model: nn.Module,
    frame: pd.DataFrame,
    transform,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    split_name: str,
):
    feature_model = FeatureModel(model).to(device)
    feature_model.eval()
    dataset = RetrievalImageDataset(frame, transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    features = []
    class_names = []
    paths = []
    started = time.time()
    for batch_idx, (images, _, names, batch_paths) in enumerate(loader, start=1):
        images = images.to(device)
        feats = feature_model(images).detach().cpu().numpy().astype(np.float32)
        features.append(feats)
        class_names.extend(list(names))
        paths.extend(list(batch_paths))
        if batch_idx == 1 or batch_idx % 10 == 0 or batch_idx == len(loader):
            done = min(batch_idx * batch_size, len(dataset))
            print(f"[extract:{split_name}] {done}/{len(dataset)} elapsed={time.time() - started:.1f}s", flush=True)
    return np.vstack(features), np.asarray(class_names, dtype=object), paths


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
):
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
            ranks = np.flatnonzero(relevant) + 1
            if total_relevant and len(ranks):
                precision_at_hits = np.arange(1, len(ranks) + 1, dtype=np.float32) / ranks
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


def build_report(output_dir: Path, metrics: pd.DataFrame, train_log: pd.DataFrame, per_class: pd.DataFrame, error_pairs: pd.DataFrame, config: dict) -> None:
    row = metrics.iloc[0]
    html_text = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>Clean Supervised Fine-tuning Baseline</title>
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
  <h1>RESISC45 Clean Supervised Fine-tuning Baseline</h1>
  <p class="small">本报告使用干净训练集进行监督微调，随后使用微调后模型的倒数第二层特征进行 query/gallery 检索。</p>
  <section class="note">
    <p><strong>模型：</strong>{html.escape(str(config["model"]))}；<strong>训练方式：</strong>{html.escape(str(config["train_mode"]))}；<strong>epoch：</strong>{config["epochs"]}；<strong>特征维度：</strong>{config["feature_dim"]}。</p>
    <p><strong>检索结果：</strong>{html.escape(str(row["method"]))}，mAP = {float(row["mAP"]):.4f}，P@1 = {float(row["P@1"]):.4f}。</p>
  </section>
  <h2>总体结果</h2>
  {table_html(metrics)}
  <h2>训练日志</h2>
  {table_html(train_log)}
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
    parser = argparse.ArgumentParser(description="Run clean supervised fine-tuning retrieval baseline.")
    parser.add_argument("--protocol-dir", type=Path, default=DEFAULT_PROTOCOL_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model", choices=["resnet18", "resnet50", "resnet101"], default="resnet18")
    parser.add_argument("--weights-version", choices=["v1", "v2"], default="v2")
    parser.add_argument("--train-mode", choices=["fc", "layer4", "layer3_layer4", "full"], default="layer4")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(args.protocol_dir / "train_clean.csv")
    query = pd.read_csv(args.protocol_dir / "query.csv")
    gallery = pd.read_csv(args.protocol_dir / "gallery.csv")
    num_classes = int(train["true_class_id"].nunique())

    train_transform, eval_transform = build_transforms()
    train_dataset = RetrievalImageDataset(train, train_transform)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)

    device = torch.device(args.device if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    model, feature_dim, weights_name = build_resnet(args.model, num_classes, args.weights_version)
    configure_trainable_layers(model, args.train_mode)
    model.to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()

    logs = []
    for epoch in range(1, args.epochs + 1):
        logs.append(train_one_epoch(model, train_loader, criterion, optimizer, device, epoch))
    train_log = pd.DataFrame(logs)

    checkpoint_path = args.output_dir / "checkpoint.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "args": vars(args),
            "feature_dim": feature_dim,
            "weights_name": weights_name,
            "train_log": logs,
        },
        checkpoint_path,
    )

    x_query, y_query, query_paths = extract_features(model, query, eval_transform, args.eval_batch_size, args.num_workers, device, "query")
    x_gallery, y_gallery, gallery_paths = extract_features(model, gallery, eval_transform, args.eval_batch_size, args.num_workers, device, "gallery")
    np.savez_compressed(
        args.output_dir / "finetuned_features.npz",
        query_features=x_query,
        query_labels=y_query,
        query_paths=np.asarray(query_paths, dtype=object),
        gallery_features=x_gallery,
        gallery_labels=y_gallery,
        gallery_paths=np.asarray(gallery_paths, dtype=object),
    )

    summary, per_query = evaluate_retrieval(
        l2_normalize(x_query),
        y_query,
        l2_normalize(x_gallery),
        y_gallery,
        args.eval_batch_size,
    )
    method = f"{args.model.upper()}-{weights_name}-clean-ft-{args.train_mode}-e{args.epochs}"
    metrics = pd.DataFrame([{"method": method, "feature_dim": feature_dim, **summary}])
    per_query.insert(0, "method", method)
    per_class = make_per_class_metrics(method, per_query)
    error_pairs = make_error_pairs(method, per_query)

    metrics.to_csv(args.output_dir / "retrieval_metrics.csv", index=False)
    per_query.to_csv(args.output_dir / "per_query.csv", index=False)
    per_class.to_csv(args.output_dir / "retrieval_per_class.csv", index=False)
    error_pairs.to_csv(args.output_dir / "top1_error_pairs.csv", index=False)
    train_log.to_csv(args.output_dir / "train_log.csv", index=False)
    config = {
        "model": args.model,
        "weights_name": weights_name,
        "train_mode": args.train_mode,
        "epochs": args.epochs,
        "feature_dim": feature_dim,
        "num_classes": num_classes,
        "train_count": int(len(train)),
        "query_count": int(len(query)),
        "gallery_count": int(len(gallery)),
        "device": str(device),
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
    }
    (args.output_dir / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    build_report(args.output_dir, metrics, train_log, per_class, error_pairs, config)
    print(f"[done] outputs saved to {args.output_dir}", flush=True)
    print(metrics.to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
