from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from freqrsir.mappings import SEMANTIC_ASYMMETRIC_MAPPING


DEFAULT_DATASET = PROJECT_DIR.parent / "data" / "RESISC45_images"
DEFAULT_OUTPUT = PROJECT_DIR / "outputs" / "formal_protocol" / "resisc45_v1"
RATES = [0.1, 0.2, 0.3, 0.4, 0.5]


def normalize_path(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/")


def scan_dataset(dataset_dir: Path) -> pd.DataFrame:
    class_dirs = sorted([p for p in dataset_dir.iterdir() if p.is_dir()], key=lambda p: p.name)
    rows = []
    for class_id, class_dir in enumerate(class_dirs):
        images = sorted(
            [
                p
                for p in class_dir.iterdir()
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
            ],
            key=lambda p: p.name,
        )
        for image_index, path in enumerate(images):
            rows.append(
                {
                    "path": normalize_path(path),
                    "file": path.name,
                    "class_name": class_dir.name,
                    "class_id": class_id,
                    "image_index": image_index,
                }
            )
    return pd.DataFrame(rows)


def make_split(frame: pd.DataFrame, seed: int, train_per_class: int, query_per_class: int, gallery_per_class: int) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    parts = []
    required = train_per_class + query_per_class + gallery_per_class
    for class_name, sub in frame.groupby("class_name", sort=True):
        if len(sub) < required:
            raise ValueError(f"class {class_name} has {len(sub)} images, but {required} are required")
        indices = sub.index.values.copy()
        rng.shuffle(indices)
        train_idx = indices[:train_per_class]
        query_idx = indices[train_per_class : train_per_class + query_per_class]
        gallery_idx = indices[train_per_class + query_per_class : required]
        for split_name, split_idx in [
            ("train", train_idx),
            ("query", query_idx),
            ("gallery", gallery_idx),
        ]:
            temp = frame.loc[split_idx].copy()
            temp["split"] = split_name
            parts.append(temp)
    out = pd.concat(parts, ignore_index=True)
    out = out.sort_values(["split", "class_id", "file"]).reset_index(drop=True)
    return out


def add_clean_label_columns(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["true_label"] = out["class_name"]
    out["true_class_id"] = out["class_id"]
    out["noisy_label"] = out["class_name"]
    out["noisy_class_id"] = out["class_id"]
    out["is_noisy"] = 0
    out["noise_type"] = "clean"
    out["noise_rate"] = 0.0
    return out


def inject_symmetric(train: pd.DataFrame, rate: float, seed: int, class_to_id: dict[str, int]) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    out = add_clean_label_columns(train)
    classes = sorted(class_to_id)
    for class_name, sub in out.groupby("class_name", sort=True):
        n_noisy = int(round(len(sub) * rate))
        if n_noisy == 0:
            continue
        chosen = rng.choice(sub.index.values, size=n_noisy, replace=False)
        replacements = rng.choice([c for c in classes if c != class_name], size=n_noisy, replace=True)
        out.loc[chosen, "noisy_label"] = replacements
        out.loc[chosen, "noisy_class_id"] = [class_to_id[c] for c in replacements]
        out.loc[chosen, "is_noisy"] = 1
    out["noise_type"] = "symmetric"
    out["noise_rate"] = rate
    return out


def inject_semantic(train: pd.DataFrame, rate: float, seed: int, class_to_id: dict[str, int]) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    out = add_clean_label_columns(train)
    available = set(class_to_id)
    for source, target in sorted(SEMANTIC_ASYMMETRIC_MAPPING.items()):
        if source not in available or target not in available:
            continue
        sub = out[out["class_name"] == source]
        n_noisy = int(round(len(sub) * rate))
        if n_noisy == 0:
            continue
        chosen = rng.choice(sub.index.values, size=n_noisy, replace=False)
        out.loc[chosen, "noisy_label"] = target
        out.loc[chosen, "noisy_class_id"] = class_to_id[target]
        out.loc[chosen, "is_noisy"] = 1
    out["noise_type"] = "semantic_asymmetric"
    out["noise_rate"] = rate
    return out


def save_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default=str(DEFAULT_DATASET))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--train-per-class", type=int, default=420)
    parser.add_argument("--query-per-class", type=int, default=140)
    parser.add_argument("--gallery-per-class", type=int, default=140)
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    noise_dir = output_dir / "noise"
    noise_dir.mkdir(parents=True, exist_ok=True)

    frame = scan_dataset(dataset_dir)
    if frame.empty:
        raise RuntimeError(f"no images found in {dataset_dir}")

    split = make_split(
        frame,
        seed=args.seed,
        train_per_class=args.train_per_class,
        query_per_class=args.query_per_class,
        gallery_per_class=args.gallery_per_class,
    )

    class_table = (
        split[["class_id", "class_name"]]
        .drop_duplicates()
        .sort_values("class_id")
        .reset_index(drop=True)
    )
    class_to_id = dict(zip(class_table["class_name"], class_table["class_id"]))

    train = split[split["split"] == "train"].copy()
    query = split[split["split"] == "query"].copy()
    gallery = split[split["split"] == "gallery"].copy()

    save_csv(split, output_dir / "all_splits.csv")
    save_csv(add_clean_label_columns(train), output_dir / "train_clean.csv")
    save_csv(add_clean_label_columns(query), output_dir / "query.csv")
    save_csv(add_clean_label_columns(gallery), output_dir / "gallery.csv")
    save_csv(class_table, output_dir / "class_mapping.csv")

    summary_rows = []
    for split_name, sub in split.groupby("split", sort=True):
        for class_name, class_sub in sub.groupby("class_name", sort=True):
            summary_rows.append(
                {
                    "split": split_name,
                    "class_name": class_name,
                    "class_id": int(class_sub["class_id"].iloc[0]),
                    "count": int(len(class_sub)),
                }
            )
    save_csv(pd.DataFrame(summary_rows), output_dir / "split_summary.csv")

    noise_summary_rows = []
    for rate in RATES:
        for noise_type, noisy in [
            ("symmetric", inject_symmetric(train, rate, args.seed + int(rate * 1000), class_to_id)),
            ("semantic_asymmetric", inject_semantic(train, rate, args.seed + int(rate * 1000), class_to_id)),
        ]:
            path = noise_dir / f"train_{noise_type}_{rate:.1f}.csv"
            save_csv(noisy, path)
            noise_summary_rows.append(
                {
                    "noise_type": noise_type,
                    "noise_rate": rate,
                    "num_train": int(len(noisy)),
                    "num_noisy": int(noisy["is_noisy"].sum()),
                    "actual_noise_rate": float(noisy["is_noisy"].mean()),
                    "file": normalize_path(path),
                }
            )
    save_csv(pd.DataFrame(noise_summary_rows), output_dir / "noise_summary.csv")

    config = {
        "dataset_dir": normalize_path(dataset_dir),
        "output_dir": normalize_path(output_dir),
        "seed": args.seed,
        "train_per_class": args.train_per_class,
        "query_per_class": args.query_per_class,
        "gallery_per_class": args.gallery_per_class,
        "num_classes": int(class_table.shape[0]),
        "num_images": int(split.shape[0]),
        "noise_rates": RATES,
        "noise_types": ["symmetric", "semantic_asymmetric"],
    }
    (output_dir / "protocol_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    print(output_dir)


if __name__ == "__main__":
    main()
