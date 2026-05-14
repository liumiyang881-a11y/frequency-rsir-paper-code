# 频率域噪声鲁棒遥感图像检索论文三个月推进计划

## 1. 论文主线定位

老师大纲中的核心方向可以收束为：

**利用空间域语义特征与频率域统计特征的一致性，识别并抑制遥感图像检索训练中的噪声标签，从而提升带噪声标签条件下的检索性能。**

当前建议把论文方法暂定为：

- `SF-Net`: Spatial-Frequency Joint Learning for Label-Noise Robust RSIR
- 或 `DSND`: Dual-Spectrum Noise Discovery for Robust Remote Sensing Image Retrieval

从三个月落地角度看，主线应优先放在 `Dual-Spectrum Noise Discovery + Adaptive Weighted Metric Learning`。`Frequency-based Hard Attention` 可以作为增强模块或后续扩展，不建议一开始就作为唯一核心，因为硬注意力涉及阈值、可导性、误删目标等额外风险。

## 2. 已完成基础

目前已经完成的先行实验可以对应到老师大纲中的前置验证部分：

- 已完成 RESISC45 全数据频率统计分析，证明不同类别存在频域差异。
- 已完成频率原型噪声检测，证明频率域能提供错标识别信号。
- 已完成空间特征、频率特征、空间+频率联合特征对比，证明联合特征优于单独特征。
- 已完成空间-频率权重消融，证明频率分支适合作为空间特征的补充约束。
- 已完成频率内部消融，证明径向频谱比简单低/中/高频统计更有效。
- 已完成对称随机噪声与语义相似非对称噪声对比，证明语义相似错标更难。
- 已完成类别难度和典型案例可视化，可用于论文动机图和困难样本分析。

这些结果不应作为最终主实验的全部，而应作为论文的动机、模块设计依据和部分消融实验基础。

## 3. 三个月阶段安排

### 第 1-2 周：正式实验协议与代码骨架

目标：把先行验证转成正式 RSIR 实验框架。

任务：

- 明确最终任务为遥感图像检索，不再只做噪声检测。
- 确定数据集优先级：`NWPU-RESISC45` 为主，补充 `AID` 或 `UCMD` 作为第二数据集。
- 统一数据划分：训练集、查询集、检索库。
- 统一噪声设置：对称随机噪声 `10%, 20%, 30%, 40%, 50%`，语义相似非对称噪声至少 `20%, 30%, 40%`。
- 统一检索指标：`mAP`, `Precision@K`, `Recall@K`, `Recall@1/5/10`。
- 搭建深度特征检索 baseline：ResNet-50 预训练特征 + 最近邻检索。

产出：

- 正式实验配置文件。
- 数据集划分脚本。
- baseline 检索评估脚本。
- 第一版 `mAP/P@K/R@K` 结果表。

### 第 3-5 周：深度检索 Baseline

目标：补齐论文审稿人一定会问的深度学习对比。

任务：

- 实现或复用 ResNet-50 backbone。
- 跑干净标签与带噪声标签下的深度检索 baseline。
- 至少比较以下训练目标：
  - Cross-Entropy classification feature baseline
  - Triplet Loss
  - Contrastive Loss 或 SupCon
  - ArcFace/CosFace 中选择一个
- 对比已有鲁棒学习方法：
  - CE
  - MAE
  - RCE
  - NCE+RCE 或 NCE+MAE

产出：

- 主 baseline 表。
- 不同噪声率下的深度检索性能曲线。
- 清楚记录每个实验的命令、配置和输出。

### 第 6-8 周：实现正式方法 DSND/SF-Net

目标：从“先行实验中的原型检测”升级为正式论文方法。

核心模块：

1. 空间原型 `P_s`

使用深度 backbone 提取空间特征，按类别维护空间原型。

2. 频率原型 `P_f`

使用 FFT/DCT 径向频谱或轻量频率分支，按类别维护频率原型。

3. S-F 一致性分数

计算样本与当前标签类别在空间域、频率域中的一致性，并加入空间-频率冲突项：

```text
W_i = sigmoid(alpha * C_s + beta * C_f - gamma * |C_s - C_f|)
```

4. 动态加权检索损失

将 `W_i` 作用到 Triplet Loss、Contrastive Loss 或 SupCon Loss 上，降低疑似错标样本的训练权重。

优先实现版本：

- 频率分支先使用 1D 径向频谱，原因是天然旋转鲁棒、计算稳定、与先行实验结论一致。
- 暂不强依赖硬注意力，先把噪声发现和动态加权做扎实。

产出：

- DSND/SF-Net 第一版方法代码。
- 与 baseline 的主结果对比。
- S-F 分数分布图、噪声检测直方图。

### 第 9-10 周：消融实验与增强模块

目标：把方法证明完整。

必须做的消融：

- 无频率分支：`w/o Frequency Indicator`
- 无空间-频率冲突项：`w/o Conflict Penalty`
- 固定权重 vs 动态权重：`fixed alpha,beta,gamma` vs `adaptive`
- 低/中/高频统计 vs 径向频谱
- 对称随机噪声 vs 语义相似非对称噪声

可选增强：

- Frequency-based Soft Attention
- 谱残差显著性图
- `F_out = F * (1 + lambda * M)` 的软增强方式

注意：

硬注意力不建议直接做二值 mask 作为主方法。老师大纲里也指出它有误删目标的风险，因此更稳妥的版本是软增强，不彻底清零背景。

产出：

- 消融实验表。
- 参数敏感性分析。
- 注意力/显著性可视化。
- 检索 Top-K 可视化。

### 第 11-12 周：论文写作与补实验

目标：形成可提交给老师修改的完整初稿。

写作顺序：

- Introduction：用先行实验和典型案例说明标签噪声与频率域动机。
- Related Work：RSIR、Noisy Label Learning、Frequency Domain Learning。
- Method：SF-Net/DSND、S-F Consistency、Adaptive Weighted Metric Learning。
- Experiments：数据集、噪声设置、baseline、主结果、消融、可视化。
- Conclusion：总结、局限性、未来方向。

必须完成图表：

- 方法框架图。
- 动机图：空间相似但频谱不同的样本。
- 主结果表：不同数据集、不同噪声率。
- 消融表。
- 参数敏感性图。
- Top-K 检索结果图。
- t-SNE 或 UMAP 特征分布图。

## 4. 当前最优下一步

现在应优先做 **正式 RSIR 检索实验协议与 baseline**，不要继续扩展传统先行实验。

下一步建议按以下顺序执行：

1. 整理现有旧项目代码，确认是否已有 `UCMD/NWPU` 的训练与检索评估脚本。
2. 先跑 ResNet-50 预训练特征的无训练检索 baseline，验证 `mAP/P@K/R@K` 评估流程。
3. 再跑带噪声标签训练的 CE/Triplet baseline。
4. 最后把频率原型和 S-F 权重接入训练损失。

这样能保证每一步结果都能进入论文，而不是停留在零散探索。

## 5. 风险与取舍

- 三个月内不建议同时做 ResNet、Swin、CLIP、硬注意力、动态权重和多数据集全套实验。优先保证主线完整。
- 如果训练资源有限，第一版正式方法用 ResNet-50 更稳；Swin/ViT 可作为补充对比。
- 如果第二数据集进展慢，优先保证 `NWPU-RESISC45` 上结果完整，再补一个较小数据集 `UCMD` 或 `AID`。
- 如果硬注意力效果不稳定，不要强行作为核心创新点；论文核心可以落在 `空间-频率一致性噪声发现 + 动态加权检索损失`。

