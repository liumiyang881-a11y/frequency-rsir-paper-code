from __future__ import division

import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def ensure_dir(path):
    if not os.path.isdir(path):
        os.makedirs(path)


def short_label(label):
    text = str(label)
    if len(text) > 18:
        return text[:15] + "..."
    return text


def display_label(class_id, class_name):
    if str(class_id) == str(class_name):
        return str(class_name)
    return "{}:{}".format(class_id, class_name)


def save_sample_grid(records, output_path, classes=12):
    chosen = []
    seen = set()
    for rec in records:
        if rec["class_id"] not in seen:
            seen.add(rec["class_id"])
            chosen.append(rec)
        if len(chosen) >= classes:
            break
    if not chosen:
        return
    cols = 4
    rows = int(np.ceil(len(chosen) / float(cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.0, rows * 3.2))
    axes = np.asarray(axes).reshape(-1)
    for ax in axes:
        ax.axis("off")
    for ax, rec in zip(axes, chosen):
        img = Image.open(rec["path"]).convert("RGB").resize((180, 180), Image.BILINEAR)
        ax.imshow(img)
        ax.set_title(display_label(rec["class_id"], rec["class_name"]), fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_distance_heatmap(distance_csv, output_path):
    dist = pd.read_csv(distance_csv, index_col=0)
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(dist.values, cmap="viridis")
    labels = [short_label(x) for x in dist.index]
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=6)
    ax.set_yticklabels(labels, fontsize=6)
    ax.set_title("频率特征空间中的类别距离矩阵")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_pca_plot(pca_csv, output_path):
    pca = pd.read_csv(pca_csv)
    fig, ax = plt.subplots(figsize=(10, 8))
    class_ids = sorted(pca["class_id"].unique())
    cmap = plt.get_cmap("tab20")
    for idx, class_id in enumerate(class_ids):
        sub = pca[pca["class_id"] == class_id]
        ax.scatter(sub["pc1"], sub["pc2"], s=12, alpha=0.65, color=cmap(idx % 20), label=class_id)
    ev1 = pca["explained_pc1"].iloc[0] * 100.0
    ev2 = pca["explained_pc2"].iloc[0] * 100.0
    ax.set_xlabel("主成分1 ({:.1f}%)".format(ev1))
    ax.set_ylabel("主成分2 ({:.1f}%)".format(ev2))
    ax.set_title("图像级频率特征 PCA 可视化")
    ax.grid(alpha=0.25)
    ax.legend(ncol=3, fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_band_bar(summary_csv, output_path):
    df = pd.read_csv(summary_csv)
    labels = [display_label(a, b) for a, b in zip(df["class_id"], df["class_name"])]
    x = np.arange(len(df))
    width = 0.28
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(x - width, df["fft_low_ratio"], width, label="FFT 低频")
    ax.bar(x, df["fft_mid_ratio"], width, label="FFT 中频")
    ax.bar(x + width, df["fft_high_ratio"], width, label="FFT 高频")
    ax.set_xticks(x)
    ax.set_xticklabels([short_label(v) for v in labels], rotation=90, fontsize=6)
    ax.set_ylim(0, 1)
    ax.set_title("各类别 FFT 低/中/高频能量占比")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_radial_profiles(radial_csv, output_path, max_classes=16):
    df = pd.read_csv(radial_csv)
    class_ids = sorted(df["class_id"].unique())[:max_classes]
    bins = [c for c in df.columns if c.startswith("fft_radial_")]
    fig, ax = plt.subplots(figsize=(10, 6))
    for class_id in class_ids:
        sub = df[df["class_id"] == class_id]
        profile = sub[bins].mean(axis=0).values
        profile = profile / (profile.sum() + 1e-12)
        name = sub["class_name"].iloc[0]
        ax.plot(np.arange(len(profile)), profile, label=display_label(class_id, name), linewidth=1.5)
    ax.set_title("各类别平均 FFT 径向频谱曲线")
    ax.set_xlabel("径向频率区间")
    ax.set_ylabel("归一化能量")
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_mean_spectrum(mean_spectra, output_path, max_classes=12):
    items = list(mean_spectra.items())[:max_classes]
    if not items:
        return
    cols = 4
    rows = int(np.ceil(len(items) / float(cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.1, rows * 3.1))
    axes = np.asarray(axes).reshape(-1)
    for ax in axes:
        ax.axis("off")
    for ax, (label, spec) in zip(axes, items):
        ax.imshow(spec, cmap="magma")
        ax.set_title(short_label(label), fontsize=8)
        ax.axis("off")
    fig.suptitle("各类别平均 FFT 对数振幅谱", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def build_report(output_dir, config, table_paths, figure_paths):
    nearest = pd.read_csv(table_paths["nearest"]).head(15)
    farthest = pd.read_csv(table_paths["farthest"]).head(10)
    summary = pd.read_csv(table_paths["summary"])
    html_near = nearest.to_html(index=False)
    html_far = farthest.to_html(index=False)
    summary_cols = [
        "class_id",
        "class_name",
        "count",
        "fft_low_ratio",
        "fft_mid_ratio",
        "fft_high_ratio",
        "fft_entropy",
        "dct_entropy",
        "haar_detail_ratio",
    ]
    html_summary = summary[summary_cols].head(60).to_html(index=False)

    def rel(path):
        return os.path.relpath(path, output_dir).replace("\\", "/")

    html = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>频率域遥感图像第一轮实验报告</title>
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
  <h1>频率域遥感图像第一轮实验报告</h1>
  <div class="note">
    <b>实验目的：</b>本轮实验暂不训练深度模型，而是先验证不同遥感类别在频率域是否存在可量化差异，为后续噪声标签发现和遥感图像检索实验提供依据。
  </div>
  <h2>实验配置</h2>
  <ul>
    <li>数据集路径：<code>{dataset_dir}</code></li>
    <li>图像尺寸：<code>{image_size}</code></li>
    <li>径向频谱分箱数：<code>{radial_bins}</code></li>
    <li>每类最大样本数：<code>{max_per_class}</code></li>
  </ul>
  <h2>如何理解本报告</h2>
  <p>本轮特征包含 FFT、DCT 和 Haar 三类频率描述。每张图像被表示为低频/中频/高频能量占比、频谱熵、频谱中心、频谱扩散、rolloff、方向各向异性和 Haar 细节能量比例。类别之间的差异通过“类别平均频率特征”的标准化欧氏距离衡量。</p>
  <h2>样本预览</h2>
  <img src="{sample_grid}">
  <h2>平均 FFT 频谱</h2>
  <p>如果不同类别在能量集中区域、纹理方向性或高频强度上存在明显差别，说明频率域特征可以作为类别指纹。</p>
  <img src="{mean_spectrum}">
  <h2>频率特征 PCA</h2>
  <p>同类点越聚集、不同类别越分散，说明频率统计特征对类别越有区分能力。</p>
  <img src="{pca}">
  <h2>类别距离矩阵</h2>
  <p>颜色越亮表示两个类别在频率特征空间中的差异越大；颜色越暗表示两个类别在频率域越相似。</p>
  <img src="{distance_heatmap}">
  <h2>FFT 低/中/高频能量占比</h2>
  <img src="{band_bar}">
  <h2>径向频谱曲线</h2>
  <img src="{radial_profiles}">
  <h2>频率域最相似的类别对</h2>
  {nearest_table}
  <h2>频率域差异最大的类别对</h2>
  {farthest_table}
  <h2>类别统计摘要</h2>
  {summary_table}
</body>
</html>
""".format(
        dataset_dir=config["dataset_dir"],
        image_size=config["image_size"],
        radial_bins=config["radial_bins"],
        max_per_class=config["max_per_class"],
        sample_grid=rel(figure_paths["sample_grid"]),
        mean_spectrum=rel(figure_paths["mean_spectrum"]),
        pca=rel(figure_paths["pca"]),
        distance_heatmap=rel(figure_paths["distance_heatmap"]),
        band_bar=rel(figure_paths["band_bar"]),
        radial_profiles=rel(figure_paths["radial_profiles"]),
        nearest_table=html_near,
        farthest_table=html_far,
        summary_table=html_summary,
    )
    report_path = os.path.join(output_dir, "report.html")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(html)
    return report_path
