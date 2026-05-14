from __future__ import division

import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


METHOD_LABELS = {
    "fft_stats": "FFT统计",
    "dct_stats": "DCT统计",
    "haar": "Haar小波",
    "fft_dct_stats": "FFT+DCT统计",
    "all_basic": "全部基础频率统计",
    "band_energy": "低/中/高频能量",
    "spectral_shape": "频谱形状统计",
    "fft_radial": "FFT径向频谱",
    "dct_radial": "DCT径向频谱",
    "all_radial": "全部径向频谱",
    "all_basic_radial": "基础统计+径向频谱",
}


def ensure_dir(path):
    if not os.path.isdir(path):
        os.makedirs(path)


def label(method):
    return METHOD_LABELS.get(method, method)


def save_ablation_curve(summary_csv, output_path, metric="f1_at_noise_rate"):
    df = pd.read_csv(summary_csv)
    fig, ax = plt.subplots(figsize=(11, 6))
    ordered = (
        df.groupby("method")[metric]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )
    for method in ordered:
        sub = df[df["method"] == method].sort_values("noise_rate")
        ax.plot(sub["noise_rate"], sub[metric], marker="o", linewidth=1.4, label=label(method))
    ax.set_xlabel("注入的对称标签噪声率")
    ax.set_ylabel(metric)
    ax.set_ylim(0, 1)
    ax.set_title("频率特征内部消融：不同频率特征组的 F1@K")
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_average_bar(summary_csv, output_path):
    df = pd.read_csv(summary_csv)
    avg = df.groupby("method")["f1_at_noise_rate"].mean().sort_values(ascending=False)
    avg.index = [label(x) for x in avg.index]
    fig, ax = plt.subplots(figsize=(11, 5))
    avg.plot(kind="bar", ax=ax, color="#3e7cb1")
    ax.set_ylabel("平均 F1@K")
    ax.set_xlabel("频率特征组")
    ax.set_title("不同频率特征组的平均噪声检测能力")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_noise_rate_heatmap(summary_csv, output_path):
    df = pd.read_csv(summary_csv)
    pivot = df.pivot(index="method", columns="noise_rate", values="f1_at_noise_rate")
    pivot = pivot.loc[pivot.mean(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(pivot.values, cmap="YlGnBu", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(["{:.0f}%".format(x * 100) for x in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([label(x) for x in pivot.index], fontsize=9)
    ax.set_xlabel("噪声率")
    ax.set_title("各频率特征组在不同噪声率下的 F1@K")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, "{:.3f}".format(pivot.values[i, j]), ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def build_freq_ablation_report(output_dir, config, summary_csv, metrics_csv, figure_paths):
    summary = pd.read_csv(summary_csv)
    metrics = pd.read_csv(metrics_csv)
    avg = summary.groupby("method")[
        ["precision_at_noise_rate", "recall_at_noise_rate", "f1_at_noise_rate", "pr_auc", "roc_auc"]
    ].mean().reset_index()
    avg["method_zh"] = avg["method"].map(label)
    avg = avg.sort_values("f1_at_noise_rate", ascending=False)
    summary_show = summary.copy()
    summary_show["method_zh"] = summary_show["method"].map(label)
    summary_show = summary_show[
        [
            "method_zh",
            "method",
            "noise_rate",
            "feature_count",
            "precision_at_noise_rate",
            "recall_at_noise_rate",
            "f1_at_noise_rate",
            "pr_auc",
            "roc_auc",
        ]
    ]
    best = avg.iloc[0]

    def rel(path):
        return os.path.relpath(path, output_dir).replace("\\", "/")

    html = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>第五轮频率特征内部消融实验报告</title>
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
  <h1>第五轮频率特征内部消融实验报告</h1>
  <div class="note">
    <b>实验目的：</b>拆分频率域特征，比较 FFT、DCT、Haar、能量比例、频谱形状和径向频谱对标签噪声检测的贡献，避免最终方法变成“无依据地堆特征”。
  </div>
  <h2>实验配置</h2>
  <ul>
    <li>基础频率特征：<code>{features_csv}</code></li>
    <li>径向频谱特征：<code>{radial_csv}</code></li>
    <li>噪声率：<code>{noise_rates}</code></li>
    <li>随机种子：<code>{seeds}</code></li>
  </ul>
  <h2>核心结论</h2>
  <p>按所有噪声率和随机种子的平均 F1@K 计算，当前最优频率特征组为：<b>{best_method_zh}</b>（内部名称：<code>{best_method}</code>）。</p>
  <h2>不同频率特征组的平均指标</h2>
  {avg_table}
  <h2>不同噪声率下的完整指标</h2>
  {summary_table}
  <h2>F1@K 曲线</h2>
  <img src="{curve}">
  <h2>平均 F1@K 柱状图</h2>
  <img src="{bar}">
  <h2>F1@K 热力图</h2>
  <img src="{heatmap}">
  <h2>不同随机种子的原始结果</h2>
  {metrics_table}
</body>
</html>
""".format(
        features_csv=config["features_csv"],
        radial_csv=config["radial_csv"],
        noise_rates=", ".join(str(x) for x in config["noise_rates"]),
        seeds=", ".join(str(x) for x in config["seeds"]),
        best_method_zh=label(best["method"]),
        best_method=best["method"],
        avg_table=avg.to_html(index=False),
        summary_table=summary_show.to_html(index=False),
        curve=rel(figure_paths["curve"]),
        bar=rel(figure_paths["bar"]),
        heatmap=rel(figure_paths["heatmap"]),
        metrics_table=metrics.to_html(index=False),
    )
    report_path = os.path.join(output_dir, "report.html")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(html)
    return report_path
