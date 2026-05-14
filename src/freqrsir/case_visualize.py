from __future__ import division

import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from freqrsir.frequency import fft_log_amplitude, load_gray_image

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def ensure_dir(path):
    if not os.path.isdir(path):
        os.makedirs(path)


def normalize_curve(values):
    values = np.asarray(values, dtype=np.float64)
    total = values.sum()
    if total <= 1e-12:
        return values
    return values / total


def save_case_figure(case, radial_row, true_mean, target_mean, output_path):
    img = Image.open(case["path"]).convert("RGB")
    gray = load_gray_image(case["path"], image_size=256)
    spec = fft_log_amplitude(gray)
    radial_cols = [c for c in radial_row.index if c.startswith("fft_radial_")]
    sample_curve = normalize_curve(radial_row[radial_cols].values)
    true_curve = normalize_curve(true_mean[radial_cols].values)
    target_curve = normalize_curve(target_mean[radial_cols].values)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(img)
    axes[0].axis("off")
    axes[0].set_title("原图")

    axes[1].imshow(spec, cmap="magma")
    axes[1].axis("off")
    axes[1].set_title("FFT 对数振幅谱")

    x = np.arange(len(sample_curve))
    axes[2].plot(x, sample_curve, label="样本", linewidth=2)
    axes[2].plot(x, true_curve, label="真实类均值: {}".format(case["true_label"]), linewidth=1.5)
    axes[2].plot(x, target_curve, label="噪声类均值: {}".format(case["noisy_label"]), linewidth=1.5)
    axes[2].set_title("FFT 径向频谱对比")
    axes[2].set_xlabel("径向频率区间")
    axes[2].set_ylabel("归一化能量")
    axes[2].grid(alpha=0.25)
    axes[2].legend(fontsize=7)

    title = "{} | {} -> {} | score={:.3f} | {}".format(
        "检测成功" if int(case["hit_noisy"]) == 1 else "检测失败",
        case["true_label"],
        case["noisy_label"],
        float(case["suspicious_score"]),
        case["file"],
    )
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def build_case_report(output_dir, config, selected_cases_csv, figure_paths, manifest_path):
    cases = pd.read_csv(selected_cases_csv)
    hard = cases[cases["difficulty_group"] == "hard"]
    easy = cases[cases["difficulty_group"] == "easy"]

    def rel(path):
        return os.path.relpath(path, output_dir).replace("\\", "/")

    images_html = []
    for _, row in cases.iterrows():
        images_html.append(
            '<h3>{}：{} -> {}，{}</h3><img src="{}">'.format(
                "困难错标对" if row["difficulty_group"] == "hard" else "容易错标对",
                row["true_label"],
                row["noisy_label"],
                "检测成功" if int(row["hit_noisy"]) == 1 else "检测失败",
                rel(row["figure_path"]),
            )
        )
    html = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>最后一轮先行实验：典型样本可视化</title>
  <style>
    body {{ font-family: Arial, "Microsoft YaHei", "SimHei", sans-serif; margin: 32px; color: #1f2933; line-height: 1.55; }}
    h1, h2, h3 {{ color: #102a43; }}
    .note {{ background: #f0f4f8; border-left: 4px solid #3e7cb1; padding: 12px 16px; margin: 16px 0; }}
    img {{ max-width: 100%; border: 1px solid #d9e2ec; margin: 10px 0 24px; }}
    table {{ border-collapse: collapse; font-size: 13px; margin: 10px 0 28px; }}
    th, td {{ border: 1px solid #bcccdc; padding: 6px 8px; text-align: left; }}
    th {{ background: #eef2f7; }}
    code {{ background: #f0f4f8; padding: 2px 4px; }}
  </style>
</head>
<body>
  <h1>最后一轮先行实验：典型样本可视化</h1>
  <div class="note">
    <b>实验说明：</b>本报告中的样本来自真实图像、真实非对称噪声注入和真实模型分数。案例不是手工编造，而是从第七轮类别难度统计中选出的困难/容易错标对，并在固定设置下重新计算图像级 Top-K 命中结果。
  </div>
  <h2>固定设置</h2>
  <ul>
    <li>噪声类型：语义相似非对称噪声</li>
    <li>噪声率：<code>{noise_rate}</code></li>
    <li>随机种子：<code>{seed}</code></li>
    <li>方法：<code>空间+频率联合特征</code></li>
    <li>文件清单：<code>{manifest}</code></li>
  </ul>
  <h2>已选择案例表</h2>
  {cases_table}
  <h2>困难错标对案例</h2>
  {hard_table}
  <h2>容易错标对案例</h2>
  {easy_table}
  <h2>案例图</h2>
  {images}
</body>
</html>
""".format(
        noise_rate=config["noise_rate"],
        seed=config["seed"],
        manifest=os.path.relpath(manifest_path, output_dir).replace("\\", "/"),
        cases_table=cases.to_html(index=False),
        hard_table=hard.to_html(index=False),
        easy_table=easy.to_html(index=False),
        images="\n".join(images_html),
    )
    report_path = os.path.join(output_dir, "report.html")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(html)
    return report_path
