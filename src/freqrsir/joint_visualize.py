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


def save_method_curve(summary_csv, output_path, metric="f1_at_noise_rate"):
    df = pd.read_csv(summary_csv)
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = {
        "frequency": "仅频率特征",
        "spatial": "仅空间特征",
        "joint": "空间+频率联合",
    }
    for method, sub in df.groupby("method"):
        sub = sub.sort_values("noise_rate")
        ax.plot(sub["noise_rate"], sub[metric], marker="o", label=labels.get(method, method))
    ax.set_xlabel("注入的对称标签噪声率")
    ax.set_ylabel(metric)
    ax.set_ylim(0, 1)
    ax.set_title("第三轮：不同特征组合的噪声检测对比")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_method_bar(summary_csv, output_path):
    df = pd.read_csv(summary_csv)
    pivot = df.pivot(index="noise_rate", columns="method", values="f1_at_noise_rate")
    pivot = pivot[["frequency", "spatial", "joint"]]
    ax = pivot.plot(kind="bar", figsize=(9, 5), color=["#3e7cb1", "#f4a261", "#2a9d8f"])
    ax.set_xlabel("注入的对称标签噪声率")
    ax.set_ylabel("F1@K")
    ax.set_title("F1@K 对比")
    ax.set_ylim(0, 1)
    ax.legend(["仅频率特征", "仅空间特征", "空间+频率联合"])
    ax.grid(axis="y", alpha=0.25)
    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def build_joint_report(output_dir, config, summary_csv, metrics_csv, figure_paths):
    summary = pd.read_csv(summary_csv)
    metrics = pd.read_csv(metrics_csv)
    improvement = summary.pivot(index="noise_rate", columns="method", values="f1_at_noise_rate").reset_index()
    if "joint" in improvement.columns and "frequency" in improvement.columns:
        improvement["joint_minus_frequency"] = improvement["joint"] - improvement["frequency"]
    if "joint" in improvement.columns and "spatial" in improvement.columns:
        improvement["joint_minus_spatial"] = improvement["joint"] - improvement["spatial"]

    def rel(path):
        return os.path.relpath(path, output_dir).replace("\\", "/")

    html = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>第三轮空间-频率联合噪声检测报告</title>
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
  <h1>第三轮空间-频率联合噪声检测报告</h1>
  <div class="note">
    <b>实验目的：</b>比较仅频率特征、仅传统空间特征、空间+频率联合特征三种设置在人工标签噪声检测任务上的表现，验证频率域是否能够补充空间域信息。
  </div>
  <h2>实验配置</h2>
  <ul>
    <li>频率特征文件：<code>{features_csv}</code></li>
    <li>空间特征文件：<code>{spatial_csv}</code></li>
    <li>噪声率：<code>{noise_rates}</code></li>
    <li>随机种子：<code>{seeds}</code></li>
  </ul>
  <h2>平均指标汇总</h2>
  {summary_table}
  <h2>F1@K 曲线</h2>
  <img src="{curve}">
  <h2>F1@K 柱状对比</h2>
  <img src="{bar}">
  <h2>联合特征相对提升</h2>
  {improvement_table}
  <h2>不同随机种子的原始结果</h2>
  {metrics_table}
</body>
</html>
""".format(
        features_csv=config["features_csv"],
        spatial_csv=config["spatial_csv"],
        noise_rates=", ".join(str(x) for x in config["noise_rates"]),
        seeds=", ".join(str(x) for x in config["seeds"]),
        summary_table=summary.to_html(index=False),
        curve=rel(figure_paths["curve"]),
        bar=rel(figure_paths["bar"]),
        improvement_table=improvement.to_html(index=False),
        metrics_table=metrics.to_html(index=False),
    )
    report_path = os.path.join(output_dir, "report.html")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(html)
    return report_path
