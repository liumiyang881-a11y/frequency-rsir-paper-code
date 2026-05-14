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


def save_metric_curve(summary_csv, output_path):
    df = pd.read_csv(summary_csv)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df["noise_rate"], df["precision_at_noise_rate"], marker="o", label="Precision@K")
    ax.plot(df["noise_rate"], df["recall_at_noise_rate"], marker="o", label="Recall@K")
    ax.plot(df["noise_rate"], df["f1_at_noise_rate"], marker="o", label="F1@K")
    ax.plot(df["noise_rate"], df["pr_auc"], marker="o", label="PR-AUC")
    ax.set_xlabel("注入的对称标签噪声率")
    ax.set_ylabel("指标值")
    ax.set_ylim(0, 1)
    ax.set_title("频率原型标签噪声检测效果")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_score_histograms(scores_csv, output_path, max_rates=5):
    df = pd.read_csv(scores_csv)
    rates = sorted(df["noise_rate"].unique())[:max_rates]
    fig, axes = plt.subplots(len(rates), 1, figsize=(8, max(3, len(rates) * 2.4)))
    if len(rates) == 1:
        axes = [axes]
    for ax, rate in zip(axes, rates):
        sub = df[df["noise_rate"] == rate]
        clean = sub[sub["is_noisy"] == 0]["suspicious_score"]
        noisy = sub[sub["is_noisy"] == 1]["suspicious_score"]
        ax.hist(clean, bins=45, alpha=0.60, density=True, label="干净样本", color="#3e7cb1")
        ax.hist(noisy, bins=45, alpha=0.60, density=True, label="噪声样本", color="#d1495b")
        ax.set_title("噪声率 {:.0f}%".format(rate * 100))
        ax.set_xlabel("噪声可疑分数")
        ax.set_ylabel("密度")
        ax.grid(alpha=0.2)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_class_noise_table(scores_csv, output_path):
    df = pd.read_csv(scores_csv)
    rows = []
    for (rate, seed, label), sub in df.groupby(["noise_rate", "seed", "true_label"]):
        noisy = sub[sub["is_noisy"] == 1]
        clean = sub[sub["is_noisy"] == 0]
        rows.append(
            {
                "noise_rate": rate,
                "seed": seed,
                "class_name": label,
                "num_noisy": len(noisy),
                "clean_score_mean": clean["suspicious_score"].mean(),
                "noisy_score_mean": noisy["suspicious_score"].mean(),
                "score_gap": noisy["suspicious_score"].mean() - clean["suspicious_score"].mean(),
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(output_path, index=False, encoding="utf-8-sig")
    return output_path


def build_noise_report(output_dir, config, paths, figure_paths, class_table_path):
    summary = pd.read_csv(paths["summary"])
    metrics = pd.read_csv(paths["metrics"])
    class_table = pd.read_csv(class_table_path)
    top_class_gap = (
        class_table.groupby("class_name")["score_gap"]
        .mean()
        .sort_values(ascending=False)
        .head(15)
        .reset_index()
    )
    hard_class_gap = (
        class_table.groupby("class_name")["score_gap"]
        .mean()
        .sort_values(ascending=True)
        .head(15)
        .reset_index()
    )

    def rel(path):
        return os.path.relpath(path, output_dir).replace("\\", "/")

    html = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>频率原型标签噪声检测报告</title>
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
  <h1>频率原型标签噪声检测报告</h1>
  <div class="note">
    <b>实验设置：</b>在 RESISC45 标签中注入对称标签噪声。检测器只使用被污染后的标签和频率域特征，基于噪声标签建立类别频率原型，并按照频率不一致分数对样本进行排序。
  </div>
  <h2>实验配置</h2>
  <ul>
    <li>频率特征文件：<code>{features_csv}</code></li>
    <li>噪声率：<code>{noise_rates}</code></li>
    <li>随机种子：<code>{seeds}</code></li>
  </ul>
  <h2>平均指标汇总</h2>
  {summary_table}
  <h2>指标曲线</h2>
  <img src="{metric_curve}">
  <h2>干净样本与噪声样本的分数分布</h2>
  <img src="{score_hist}">
  <h2>不同随机种子的原始指标</h2>
  {metrics_table}
  <h2>频率噪声分离更明显的类别</h2>
  {top_class_gap}
  <h2>频率噪声分离较弱的类别</h2>
  {hard_class_gap}
</body>
</html>
""".format(
        features_csv=config["features_csv"],
        noise_rates=", ".join(str(x) for x in config["noise_rates"]),
        seeds=", ".join(str(x) for x in config["seeds"]),
        summary_table=summary.to_html(index=False),
        metrics_table=metrics.to_html(index=False),
        metric_curve=rel(figure_paths["metric_curve"]),
        score_hist=rel(figure_paths["score_hist"]),
        top_class_gap=top_class_gap.to_html(index=False),
        hard_class_gap=hard_class_gap.to_html(index=False),
    )
    report_path = os.path.join(output_dir, "report.html")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(html)
    return report_path
