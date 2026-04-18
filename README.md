# zsfly | 零样本学习框架

通用零样本学习（Zero-Shot Learning）研究框架，支持视觉-语义嵌入对齐的跨类别泛化识别。

## 功能特性

- 属性嵌入与视觉特征对齐
- 广义零样本学习（GZSL）评估
- 多数据集支持（AWA2 / CUB / SUN）
- 可视化嵌入空间分析

## 快速开始

```bash
pip install -r requirements.txt

cd zs_fly/
python train.py --dataset AWA2 --config configs/default.yaml
python evaluate.py --split gzsl
```

## 目录结构

```
zsfly/
└── zs_fly/
    ├── models/     # ZSL 模型
    ├── configs/    # 实验配置
    └── train.py    # 训练脚本
```
