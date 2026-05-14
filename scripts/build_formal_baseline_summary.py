from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
TRADITIONAL_DIR = PROJECT_DIR / "outputs" / "formal_retrieval_baseline" / "resisc45_v1"
DEEP_DIRS = [
    PROJECT_DIR / "outputs" / "deep_clean_baseline" / "resisc45_v1",
    PROJECT_DIR / "outputs" / "deep_clean_baseline" / "resisc45_v1_resnet50",
]
FINETUNE_DIRS = [
    PROJECT_DIR / "outputs" / "clean_finetune_baseline" / "resisc45_v1_resnet18_layer4_e1",
    PROJECT_DIR / "outputs" / "clean_finetune_baseline" / "resisc45_v1_resnet101_layer4_e3",
]
OUTPUT_DIR = PROJECT_DIR / "outputs" / "formal_baseline_summary" / "resisc45_v1"


def load_metrics(path: Path, family: str, note: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame.insert(0, "family", family)
    frame["note"] = note
    return frame


def table_html(frame: pd.DataFrame) -> str:
    return frame.to_html(index=False, escape=True, float_format=lambda x: f"{x:.4f}")


def build_report(metrics: pd.DataFrame, output_dir: Path) -> None:
    best = metrics.iloc[0]
    rows = []
    max_map = max(float(metrics["mAP"].max()), 1e-8)
    for _, row in metrics.iterrows():
        width = 100.0 * float(row["mAP"]) / max_map
        rows.append(
            f'<div class="bar-row"><span>{html.escape(str(row["method"]))}</span>'
            f'<div class="bar-track"><div class="bar" style="width:{width:.2f}%"></div></div>'
            f'<strong>{float(row["mAP"]):.4f}</strong></div>'
        )

    html_text = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>正式 Baseline 汇总</title>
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
    .bar-row {{ display: grid; grid-template-columns: 190px 1fr 80px; gap: 12px; align-items: center; margin: 10px 0; }}
    .bar-track {{ height: 18px; background: #e5e7eb; border-radius: 4px; overflow: hidden; }}
    .bar {{ height: 100%; background: #2563eb; }}
    .small {{ color: #64748b; font-size: 13px; }}
  </style>
</head>
<body>
<main>
  <h1>RESISC45 正式 Baseline 汇总</h1>
  <p class="small">本页汇总当前已经真实运行完成的正式检索 baseline。所有方法使用同一套 query/gallery 协议：query 6300 张，gallery 6300 张。</p>
  <section class="note">
    <p><strong>当前最好：</strong>{html.escape(str(best["method"]))}，mAP = {float(best["mAP"]):.4f}，P@1 = {float(best["P@1"]):.4f}。</p>
    <p><strong>解释：</strong>传统特征用于给出轻量下界；ImageNet 预训练 ResNet18 是第一版深度 clean baseline，尚未使用遥感训练集 fine-tuning，也未加入标签噪声鲁棒机制。</p>
  </section>
  <h2>总体指标</h2>
  {table_html(metrics)}
  <h2>mAP 对比</h2>
  <div class="note">
    {''.join(rows)}
  </div>
</main>
</body>
</html>
"""
    (output_dir / "report.html").write_text(html_text, encoding="utf-8")


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    parts = [
        load_metrics(
            TRADITIONAL_DIR / "retrieval_metrics.csv",
            "traditional",
            "手工空间/频率特征；不使用深度学习训练",
        ),
    ]
    for deep_dir in DEEP_DIRS:
        metrics_path = deep_dir / "retrieval_metrics.csv"
        if metrics_path.exists():
            parts.append(
                load_metrics(
                    metrics_path,
                    "deep_clean",
                    "ImageNet 预训练 CNN 固定特征；不在遥感数据上训练",
                )
            )
    for finetune_dir in FINETUNE_DIRS:
        metrics_path = finetune_dir / "retrieval_metrics.csv"
        if metrics_path.exists():
            parts.append(
                load_metrics(
                    metrics_path,
                    "clean_finetune",
                    "使用干净训练集监督微调；检索使用微调后倒数第二层特征",
                )
            )
    metrics = pd.concat(parts, ignore_index=True)
    preferred_cols = [
        "family",
        "method",
        "feature_dim",
        "query_count",
        "gallery_count",
        "mAP",
        "Top1",
        "P@1",
        "P@5",
        "P@10",
        "P@20",
        "R@1",
        "R@5",
        "R@10",
        "R@20",
        "note",
    ]
    metrics = metrics[preferred_cols].sort_values("mAP", ascending=False).reset_index(drop=True)
    metrics.to_csv(OUTPUT_DIR / "baseline_summary_metrics.csv", index=False)
    config = {
        "traditional_dir": str(TRADITIONAL_DIR),
        "deep_dirs": [str(path) for path in DEEP_DIRS],
        "finetune_dirs": [str(path) for path in FINETUNE_DIRS],
        "output_dir": str(OUTPUT_DIR),
        "query_count": 6300,
        "gallery_count": 6300,
    }
    (OUTPUT_DIR / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    build_report(metrics, OUTPUT_DIR)
    print(f"[done] outputs saved to {OUTPUT_DIR}")
    print(metrics[["family", "method", "mAP", "P@1", "P@5", "P@10"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
