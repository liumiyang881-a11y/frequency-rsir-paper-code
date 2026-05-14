# 新论文正式实验协议 v1

## 目标

建立一套完全属于本论文的新实验协议，用于验证：

```text
频率域信息能否通过空间-频率一致性机制提升带噪声标签条件下的遥感图像检索性能。
```

旧项目只作为数据组织和指标参考，不作为复现实验目标，不直接使用历史结果作为新论文主结果。

## 数据集

第一阶段使用已经整理好的本地 `NWPU-RESISC45 / RESISC45` 图像集：

```text
E:\Download\txq\txq\rsir_relabel\data\RESISC45_images
```

数据规模：

- 45 类
- 每类 700 张图像
- 共 31,500 张图像

## 检索划分

采用类内平衡划分，每个类别独立随机打乱，保证训练集、查询集和检索库互不重叠：

- train：每类 420 张，用于模型训练和噪声标签注入
- query：每类 140 张，用于检索查询
- gallery：每类 140 张，用于检索库

总计：

- train：18,900 张
- query：6,300 张
- gallery：6,300 张

随机种子：

```text
2026
```

## 标签噪声协议

噪声只注入训练集，不污染 query 和 gallery。

保留两类噪声：

1. 对称随机标签噪声

被选中的训练样本会被随机替换成任意一个其他类别。

2. 语义相似非对称标签噪声

被选中的训练样本会被替换成预先指定的相似类别，例如：

```text
airport -> runway
lake -> river
dense_residential -> medium_residential
tennis_court -> basketball_court
```

噪声率：

```text
0.1, 0.2, 0.3, 0.4, 0.5
```

每个噪声文件都保留：

- 真实标签 `true_label`
- 噪声标签 `noisy_label`
- 是否噪声 `is_noisy`
- 噪声类型 `noise_type`
- 噪声率 `noise_rate`

## 检索评价指标

正式检索实验使用：

- `mAP`
- `Precision@1`
- `Precision@5`
- `Precision@10`
- `Precision@20`
- `Recall@1`
- `Recall@5`
- `Recall@10`
- `Recall@20`
- `ANMRR`

先行实验里的 `Precision@K / Recall@K / F1 / PR-AUC / ROC-AUC` 继续用于噪声发现模块分析，但不能替代正式检索指标。

## 第一批 baseline

第一批只做必要 baseline，目标是把正式流程跑通：

- Traditional spatial feature retrieval
- Frequency radial spectrum retrieval
- Spatial + frequency feature retrieval
- ResNet-50 pretrained feature retrieval
- ResNet-50 CE trained under clean labels
- ResNet-50 CE trained under noisy labels

随后再加入：

- Triplet Loss
- Contrastive Loss 或 SupCon
- NCE+RCE / NCE+MAE 等鲁棒损失
- 本文方法：Spatial-Frequency Consistency Reweighting

## 本论文方法主线

建议主方法命名：

```text
SF-CR: Spatial-Frequency Consistency Reweighting
```

核心流程：

```text
image
-> spatial feature
-> frequency radial spectrum
-> spatial prototype consistency
-> frequency prototype consistency
-> spatial-frequency conflict score
-> sample reliability weight
-> weighted retrieval learning
```

## 高质量论文要求

必须做到：

- 所有数据划分固定随机种子，可复现。
- query/gallery 不参与训练，避免数据泄漏。
- 噪声只注入训练集，评估集保持干净。
- 每个结果保留配置、命令、输出文件和生成时间。
- 主结果至少覆盖干净标签、对称噪声和语义相似非对称噪声。
- 每个结论必须有对应表格或图支撑。

