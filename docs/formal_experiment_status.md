# 正式实验当前状态

## 2026-05-06：正式协议 v1 已生成

本阶段完成了新论文自己的 `RESISC45` 检索实验协议，不复用师姐旧项目结果。

协议目录：

```text
outputs/formal_protocol/resisc45_v1
```

核心文件：

- `all_splits.csv`：全部图像的正式划分
- `train_clean.csv`：干净训练集
- `query.csv`：查询集
- `gallery.csv`：检索库
- `class_mapping.csv`：类别编号映射
- `split_summary.csv`：划分统计
- `noise_summary.csv`：噪声标签统计
- `noise/train_symmetric_*.csv`：对称随机噪声训练标签
- `noise/train_semantic_asymmetric_*.csv`：语义相似非对称噪声训练标签
- `protocol_config.json`：协议配置

## 协议核验结果

数据集：

- 45 类
- 31,500 张图像
- 每类 700 张

划分：

- train：18,900 张，每类 420 张
- query：6,300 张，每类 140 张
- gallery：6,300 张，每类 140 张

一致性检查：

- train 与 query 重叠：0
- train 与 gallery 重叠：0
- query 与 gallery 重叠：0
- 三个集合均覆盖 45 个类别

噪声标签检查：

- 噪声类型：`symmetric`、`semantic_asymmetric`
- 噪声率：0.1、0.2、0.3、0.4、0.5
- 噪声只注入训练集
- 所有噪声样本均被改成非原类别
- 每个类别的噪声数量完全均衡

## 下一步

下一步进入正式 baseline：

1. 先实现不依赖深度学习训练的检索评估脚本。
2. 使用当前已经提取过的传统空间特征和频率特征，按新的 `query/gallery` 协议计算正式检索指标。
3. 输出第一张正式检索 baseline 表：

```text
frequency radial spectrum
traditional spatial feature
spatial + frequency feature
```

评价指标：

```text
mAP, P@1, P@5, P@10, P@20, R@1, R@5, R@10, R@20
```

这一阶段的目标是先把正式检索评估闭环跑通。深度学习 baseline 和 SF-CR 方法在后续阶段接入。

