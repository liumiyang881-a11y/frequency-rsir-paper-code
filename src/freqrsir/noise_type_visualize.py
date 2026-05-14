from __future__ import division

import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


METHOD_LABELS = {
    "frequency": "仅频率",
    "spatial": "仅空间",
    "joint": "空间+频率",
}

NOISE_LABELS = {
    "symmetric": "对称随机噪声",
    "semantic_asymmetric": "语义相似非对称噪声",
}


def ensure_dir(path):
    if not os.path.isdir(path):
        os.makedirs(path)


def method_label(method):
    return METHOD_LABELS.get(method, method)


def noise_label(noise_type):
    return NOISE_LABELS.get(noise_type, noise_type)


def save_noise_type_curve(summary_csv, output_path):
    df = pd.read_csv(summary_csv)
    noise_types = list(df["noise_type"].drop_duplicates())
    fig, axes = plt.subplots(1, len(noise_types), figsize=(6 * len(noise_types), 5), sharey=True)
    if len(noise_types) == 1:
        axes = [axes]
    for ax, noise_type in zip(axes, noise_types):
        sub_noise = df[df["noise_type"] == noise_type]
        for method, sub in sub_noise.groupby("method"):
            sub = sub.sort_values("noise_rate")
            ax.plot(sub["noise_rate"], sub["f1_at_noise_rate"], marker="o", linewidth=1.8, label=method_label(method))
        ax.set_title(noise_label(noise_type))
        ax.set_xlabel("噪声率")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("F1@K")
    axes[-1].legend()
    fig.suptitle("不同噪声类型下的噪声检测表现")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_noise_type_bar(summary_csv, output_path):
    df = pd.read_csv(summary_csv)
    avg = df.groupby(["noise_type", "method"])["f1_at_noise_rate"].mean().reset_index()
    labels = []
    values = []
    colors = []
    color_map = {"frequency": "#3e7cb1", "spatial": "#f4a261", "joint": "#2a9d8f"}
    for noise_type in avg["noise_type"].drop_duplicates():
        sub = avg[avg["noise_type"] == noise_type]
        for _, row in sub.iterrows():
            labels.append("{}\n{}".format(noise_label(noise_type), method_label(row["method"])))
            values.append(row["f1_at_noise_rate"])
            colors.append(color_map.get(row["method"], "#6c757d"))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(range(len(values)), values, color=colors)
    ax.set_xticks(range(len(values)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("平均 F1@K")
    ax.set_title("不同噪声类型下三种特征方案的平均表现")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def build_noise_type_report(output_dir, config, summary_csv, metrics_csv, mapping_csv, figure_paths):
    summary = pd.read_csv(summary_csv)
    metrics = pd.read_csv(metrics_csv)
    mapping = pd.read_csv(mapping_csv)
    avg = summary.groupby(["noise_type", "method"])[
        ["precision_at_noise_rate", "recall_at_noise_rate", "f1_at_noise_rate", "pr_auc", "roc_auc"]
    ].mean().reset_index()
    avg["noise_type_zh"] = avg["noise_type"].map(noise_label)
    avg["method_zh"] = avg["method"].map(method_label)
    show_summary = summary.copy()
    show_summary["noise_type_zh"] = show_summary["noise_type"].map(noise_label)
    show_summary["method_zh"] = show_summary["method"].map(method_label)

    def rel(path):
        return os.path.relpath(path, output_dir).replace("\\", "/")

    html = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>第六轮噪声类型消融实验报告</title>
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
  <h1>第六轮噪声类型消融实验报告</h1>
  <div class="note">
    <b>实验目的：</b>比较对称随机噪声与更符合遥感场景的语义相似非对称噪声，验证频率、空间、空间+频率联合方法在不同错标类型下是否稳定有效。
  </div>
  <h2>实验配置</h2>
  <ul>
    <li>频率特征文件：<code>{features_csv}</code></li>
    <li>空间特征文件：<code>{spatial_csv}</code></li>
    <li>噪声率：<code>{noise_rates}</code></li>
    <li>随机种子：<code>{seeds}</code></li>
  </ul>
  <h2>平均指标汇总</h2>
  {avg_table}
  <h2>不同噪声类型下的 F1@K 曲线</h2>
  <img src="{curve}">
  <h2>不同噪声类型的平均 F1@K</h2>
  <img src="{bar}">
  <h2>完整指标</h2>
  {summary_table}
  <h2>非对称噪声类别映射</h2>
  {mapping_table}
  <h2>不同随机种子的原始结果</h2>
  {metrics_table}
</body>
</html>
""".format(
        features_csv=config["features_csv"],
        spatial_csv=config["spatial_csv"],
        noise_rates=", ".join(str(x) for x in config["noise_rates"]),
        seeds=", ".join(str(x) for x in config["seeds"]),
        avg_table=avg.to_html(index=False),
        curve=rel(figure_paths["curve"]),
        bar=rel(figure_paths["bar"]),
        summary_table=show_summary.to_html(index=False),
        mapping_table=mapping.to_html(index=False),
        metrics_table=metrics.to_html(index=False),
    )
    report_path = os.path.join(output_dir, "report.html")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(html)
    return report_path
