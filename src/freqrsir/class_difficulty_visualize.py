from __future__ import division

import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def ensure_dir(path):
    if not os.path.isdir(path):
        os.makedirs(path)


def save_class_recall_bar(class_summary_csv, output_path, method="joint", top_n=15):
    df = pd.read_csv(class_summary_csv)
    sub = df[df["method"] == method].copy()
    avg = sub.groupby("true_label")["class_recall_at_k"].mean().sort_values()
    hard = avg.head(top_n)
    easy = avg.tail(top_n).sort_values(ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    hard.sort_values().plot(kind="barh", ax=axes[0], color="#d1495b")
    axes[0].set_title("最难检测的类别")
    axes[0].set_xlabel("类别级 Recall@K")
    easy.sort_values().plot(kind="barh", ax=axes[1], color="#2a9d8f")
    axes[1].set_title("最容易检测的类别")
    axes[1].set_xlabel("类别级 Recall@K")
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle("非对称噪声下空间+频率联合方法的类别难度")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_mapping_recall_heatmap(class_summary_csv, output_path, method="joint"):
    df = pd.read_csv(class_summary_csv)
    sub = df[df["method"] == method].copy()
    pivot = sub.pivot_table(index="true_label", columns="noise_rate", values="class_recall_at_k", aggfunc="mean")
    pivot = pivot.loc[pivot.mean(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(8, 12))
    im = ax.imshow(pivot.values, cmap="YlGnBu", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(["{:.0f}%".format(x * 100) for x in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=8)
    ax.set_xlabel("噪声率")
    ax.set_title("各类别在不同非对称噪声率下的 Recall@K")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def build_class_difficulty_report(output_dir, config, class_summary_csv, pair_summary_csv, metrics_csv, figure_paths):
    class_summary = pd.read_csv(class_summary_csv)
    pair_summary = pd.read_csv(pair_summary_csv)
    metrics = pd.read_csv(metrics_csv)
    joint = class_summary[class_summary["method"] == "joint"]
    avg_class = (
        joint.groupby(["true_label", "target_label"])[["class_recall_at_k", "noisy_score_mean", "clean_score_mean", "score_gap"]]
        .mean()
        .reset_index()
    )
    hard = avg_class.sort_values("class_recall_at_k").head(15)
    easy = avg_class.sort_values("class_recall_at_k", ascending=False).head(15)
    method_avg = metrics.groupby("method")[["precision_at_noise_rate", "recall_at_noise_rate", "f1_at_noise_rate", "pr_auc", "roc_auc"]].mean().reset_index()

    def rel(path):
        return os.path.relpath(path, output_dir).replace("\\", "/")

    html = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>第七轮类别难度分析报告</title>
  <style>
    body {{ font-family: Arial, "Microsoft YaHei", "SimHei", sans-serif; margin: 32px; color: #1f2933; line-height: 1.55; }}
    h1, h2 {{ color: #102a43; }}
    .note {{ background: #f0f4f8; border-left: 4px solid #3e7cb1; padding: 12px 16px; margin: 16px 0; }}
    img {{ max-width: 100%; border: 1px solid #d9e2ec; margin: 10px 0 24px; }}
    table {{ border-collapse: collapse; font-size: 13px; margin: 10px 0 28px; }}
    th, td {{ border: 1px solid #bcccdc; padding: 6px 8px; text-align: left; }}
    th {{ background: #eef2f7; }}
    code {{ background: #f0f4f8; padding: 2px 4px; }}
  </style>
</head>
<body>
  <h1>第七轮类别难度分析报告</h1>
  <div class="note">
    <b>实验目的：</b>在语义相似非对称噪声下，统计每个类别的噪声样本被检测出来的难易程度，找出后续论文中需要重点分析的困难类别和典型错标对。
  </div>
  <h2>实验配置</h2>
  <ul>
    <li>频率特征文件：<code>{features_csv}</code></li>
    <li>空间特征文件：<code>{spatial_csv}</code></li>
    <li>噪声率：<code>{noise_rates}</code></li>
    <li>随机种子：<code>{seeds}</code></li>
  </ul>
  <h2>方法平均指标</h2>
  {method_avg}
  <h2>空间+频率联合方法下最难检测的类别</h2>
  {hard_table}
  <h2>空间+频率联合方法下最容易检测的类别</h2>
  {easy_table}
  <h2>类别难度柱状图</h2>
  <img src="{bar}">
  <h2>类别-噪声率 Recall@K 热力图</h2>
  <img src="{heatmap}">
  <h2>类别级完整统计</h2>
  {class_summary}
  <h2>错标对完整统计</h2>
  {pair_summary}
</body>
</html>
""".format(
        features_csv=config["features_csv"],
        spatial_csv=config["spatial_csv"],
        noise_rates=", ".join(str(x) for x in config["noise_rates"]),
        seeds=", ".join(str(x) for x in config["seeds"]),
        method_avg=method_avg.to_html(index=False),
        hard_table=hard.to_html(index=False),
        easy_table=easy.to_html(index=False),
        bar=rel(figure_paths["bar"]),
        heatmap=rel(figure_paths["heatmap"]),
        class_summary=class_summary.to_html(index=False),
        pair_summary=pair_summary.to_html(index=False),
    )
    report_path = os.path.join(output_dir, "report.html")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(html)
    return report_path
