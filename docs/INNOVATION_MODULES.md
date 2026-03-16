# Endo-DET Innovation Modules

本文档概述 Endo-DET 中三个核心模块的仓库实现位置与作用：

- **ALDF**：Adaptive Lesion-Discriminative Filtering
- **GLIM-Neck**：Global-Local Illumination-Modulated Neck
- **LUCID**：Lesion-aware Unified Calibration and Illumination-robust Discrimination


## 1. ALDF

**实现位置**
- `engine/extra_module/custom_nn/transformer/aldf.py`
- `engine/deim/hybrid_encoder_endo_det.py`

**作用**
- 在编码阶段突出病灶区域响应
- 抑制非病灶区域带来的注意力冗余
- 使用稀疏选择策略降低注意力计算开销


## 2. GLIM-Neck

**实现位置**
- `engine/extra_module/custom_nn/neck_module/glim_neck.py`

**当前提供的组件**
- `GlobalContextPyramidAggregator`
- `GlobalContextTransformerHead`
- `ResolutionAlignmentPoolFusion`
- `FIGatedDualInjection`
- `AdaptiveGlobalContextModule`

**作用**
- 强化跨尺度融合
- 提升不同内镜模态下的照明鲁棒性
- 将全局上下文与局部细节进行协同建模


## 3. LUCID

**实现位置**
- `engine/extra_module/custom_nn/module/lucid_block.py`
- `engine/deim/hybrid_encoder_endo_det.py`

**作用**
- 将边界敏感纹理与高层语义进行联合校准
- 抑制器械、高光、阴影等干扰因素
- 在多尺度输出特征上执行轻量级层内增强


## 4. 官方训练配置

建议从以下配置开始：

- `configs/endo_det/endo_det_hgnetv2_n_custom.yml`

该配置默认使用：
- HGNetv2-B0 backbone
- ALDF 编码增强
- FPN/PAN 多尺度融合
- LUCID 输出校准

GLIM-Neck 组件代码已经包含在仓库中，便于复现实验或扩展你的自定义结构。
