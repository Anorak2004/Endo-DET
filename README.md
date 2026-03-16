# Endo-DET

官方开源代码：**Endo-DET: A Domain-Specific Detection Framework for Multi-Class Endoscopic Disease Detection**

- **论文**: Journal of Imaging, 2026, 12(3), 112
- **DOI**: [10.3390/jimaging12030112](https://doi.org/10.3390/jimaging12030112)
- **核心目标**: 面向多类别消化内镜病灶检测的领域专用实时检测框架


## ✨ 方法概览

Endo-DET 基于 DETR 系检测框架，并针对内镜场景的三类核心问题进行专门设计：

- **ALDF**：Adaptive Lesion-Discriminative Filtering  
  在编码阶段强化病灶相关区域，抑制非病灶冗余特征。
- **GLIM-Neck**：Global-Local Illumination-Modulated Neck  
  用于提升跨模态、跨尺度条件下的照明鲁棒特征融合能力。
- **LUCID**：Lesion-aware Unified Calibration and Illumination-robust Discrimination  
  强化边界敏感纹理与全局语义的联合建模，抑制器械与高光干扰。

根据论文摘要，Endo-DET 在 **EDD2020、Kvasir-SEG、PolypGen2021、CVC-ClinicDB** 上相对 DEIM 基线均取得稳定提升，并保持实时推理能力。


## 📁 仓库中与 Endo-DET 直接相关的实现

- `engine/extra_module/custom_nn/transformer/aldf.py`  
  ALDF 模块实现。
- `engine/extra_module/custom_nn/neck_module/glim_neck.py`  
  GLIM-Neck 组件实现。
- `engine/extra_module/custom_nn/module/lucid_block.py`  
  LUCID 模块实现。
- `engine/deim/hybrid_encoder_endo_det.py`  
  Endo-DET 编码/多尺度融合实现入口。
- `configs/endo_det/endo_det_hgnetv2_n_custom.yml`  
  Endo-DET 自定义数据集训练配置。
- `docs/INNOVATION_MODULES.md`  
  Endo-DET 三个核心模块说明。


## 🚀 环境安装

建议在仓库根目录执行：

```bash
conda create -n endodet python=3.11 -y
conda activate endodet
uv pip install -r requirements.txt
```


## 🧪 数据准备

本仓库不包含论文数据集本体。请将你的标注整理为 **COCO detection** 格式，然后修改：

- `configs/dataset/custom_detection.yml`

重点检查：

- `num_classes`
- `train_dataloader.dataset.img_folder`
- `train_dataloader.dataset.ann_file`
- `val_dataloader.dataset.img_folder`
- `val_dataloader.dataset.ann_file`


## 🏋️ 训练

```bash
torchrun --nproc_per_node=4 train.py \
  -c configs/endo_det/endo_det_hgnetv2_n_custom.yml \
  --use-amp \
  --seed 0
```


## ✅ 评估

```bash
torchrun --nproc_per_node=4 train.py \
  -c configs/endo_det/endo_det_hgnetv2_n_custom.yml \
  --test-only \
  -r path/to/checkpoint.pth
```


## 🧩 说明

- 该仓库聚焦 **Endo-DET** 论文相关实现与训练配置。
- 已移除与原始上游项目展示、模型宣传、无关示意图等内容，避免与 Endo-DET 开源发布混淆。
- 底层训练框架继承自 DEIM / D-FINE / RT-DETR 的公开实现，并在此基础上加入 Endo-DET 的领域专用模块。


## 🙏 Acknowledgement

本仓库在公开研究代码基础上继续开发，主要参考：

- [DEIM](https://github.com/ShihuaHuang95/DEIM)
- [D-FINE](https://github.com/Peterande/D-FINE)
- [RT-DETR](https://github.com/lyuwenyu/RT-DETR)

如你在研究中使用了这些上游工作，也请一并引用原始论文与代码仓库。


## 📚 Citation

如果本仓库对你的研究有帮助，请优先引用 Endo-DET 论文：

```bibtex
@article{lu2026endodet,
  title   = {Endo-DET: A Domain-Specific Detection Framework for Multi-Class Endoscopic Disease Detection},
  author  = {Lu, Yijie and Zhao, Yixiang and Yu, Qiang and Shao, Wei and Shen, Renbin},
  journal = {Journal of Imaging},
  volume  = {12},
  number  = {3},
  pages   = {112},
  year    = {2026},
  doi     = {10.3390/jimaging12030112}
}
```
