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


def save_weight_curve(summary_csv, output_path, metric="f1_at_noise_rate"):
    df = pd.read_csv(summary_csv)
    fig, ax = plt.subplots(figsize=(10, 6))
    for method, sub in df.groupby("method"):
        sub = sub.sort_values("noise_rate")
        ax.plot(sub["noise_rate"], sub[metric], marker="o", linewidth=1.6, label=method)
    ax.set_xlabel("注入的对称标签噪声率")
    ax.set_ylabel(metric)
    ax.set_ylim(0, 1)
    ax.set_title("空间-频率组权重消融：不同权重下的 F1@K")
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_average_weight_bar(summary_csv, output_path):
    df = pd.read_csv(summary_csv)
    avg = df.groupby("method")["f1_at_noise_rate"].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(10, 5))
    avg.plot(kind="bar", ax=ax, color="#2a9d8f")
    ax.set_ylabel("平均 F1@K")
    ax.set_xlabel("空间-频率权重设置")
    ax.set_title("不同权重设置的平均表现")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def build_weight_report(output_dir, config, summary_csv, metrics_csv, figure_paths):
    summary = pd.read_csv(summary_csv)
    metrics = pd.read_csv(metrics_csv)
    avg = summary.groupby("method")[
        ["precision_at_noise_rate", "recall_at_noise_rate", "f1_at_noise_rate", "pr_auc", "roc_auc"]
    ].mean().reset_index().sort_values("f1_at_noise_rate", ascending=False)
    best_method = avg.iloc[0]["method"]

    def rel(path):
        return os.path.relpath(path, output_dir).replace("\\", "/")

    html = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>第四轮空间-频率权重消融实验报告</title>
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
  <h1>第四轮空间-频率权重消融实验报告</h1>
  <div class="note">
    <b>实验目的：</b>验证第三轮中“空间+频率联合有效”并不是简单拼接的偶然结果，进一步分析频率特征在联合原型距离中的合理权重范围。
  </div>
  <h2>实验配置</h2>
  <ul>
    <li>频率特征文件：<code>{features_csv}</code></li>
    <li>空间特征文件：<code>{spatial_csv}</code></li>
    <li>噪声率：<code>{noise_rates}</code></li>
    <li>随机种子：<code>{seeds}</code></li>
    <li>权重设置：<code>{methods}</code></li>
  </ul>
  <h2>核心结论</h2>
  <p>按所有噪声率和随机种子的平均 F1@K 计算，当前最优权重设置为：<b>{best_method}</b>。</p>
  <h2>不同权重的平均指标</h2>
  {avg_table}
  <h2>不同噪声率下的完整指标</h2>
  {summary_table}
  <h2>F1@K 曲线</h2>
  <img src="{curve}">
  <h2>平均 F1@K 柱状图</h2>
  <img src="{bar}">
  <h2>不同随机种子的原始结果</h2>
  {metrics_table}
</body>
</html>
""".format(
        features_csv=config["features_csv"],
        spatial_csv=config["spatial_csv"],
        noise_rates=", ".join(str(x) for x in config["noise_rates"]),
        seeds=", ".join(str(x) for x in config["seeds"]),
        methods=", ".join(config["methods"]),
        best_method=best_method,
        avg_table=avg.to_html(index=False),
        summary_table=summary.to_html(index=False),
        curve=rel(figure_paths["curve"]),
        bar=rel(figure_paths["bar"]),
        metrics_table=metrics.to_html(index=False),
    )
    report_path = os.path.join(output_dir, "report.html")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(html)
    return report_path
