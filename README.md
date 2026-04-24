# BioReg-CL：基于生物启发正则化的持续学习

## 项目简介

本项目提出一种具有明确生物学背景的新型正则化方法，并将其应用于持续学习（Continual Learning）场景。该方法受神经科学中突触可塑性调控机制启发，在缓解灾难性遗忘的同时保持对新任务的学习能力。

**核心特点：**
- 具有明确的生物学解释性（区别于纯工程启发式方法）
- 在 Class-Incremental Learning (CIL) 场景中展现出竞争力
- 方法简洁，易于与现有框架集成
- 兼具期刊（生物学背景）和会议（工程性能）投稿潜力

---

## 项目结构

```
BioReg-CL/
├── configs/           # 实验配置文件（YAML格式）
├── datasets/          # 数据集加载与预处理
├── models/            # 骨干网络定义（ResNet, ViT等）
├── methods/           # 持续学习方法实现
│   ├── bioreg.py      # 本文提出的生物启发正则化方法
│   ├── ewc.py         # Elastic Weight Consolidation
│   ├── si.py          # Synaptic Intelligence
│   ├── lwf.py         # Learning without Forgetting
│   └── mas.py         # Memory Aware Synapses
├── utils/             # 工具函数（日志、可视化、指标计算）
├── scripts/           # 运行脚本（训练、评估、批量实验）
├── results/           # 实验结果输出
├── logs/              # 训练日志
├── docs/              # 文档与调研报告
│   └── survey.md      # 持续学习调研报告
└── README.md          # 本文件
```

---

## 环境配置

```bash
conda create -n bioreg python=3.10
conda activate bioreg
pip install -r requirements.txt
```

### 依赖要求

```
torch>=2.1.0
torchvision>=0.16.0
timm>=0.9.0
avalanche-lib>=0.5.0
wandb>=0.16.0
numpy>=1.24.0
scipy>=1.11.0
matplotlib>=3.7.0
seaborn>=0.12.0
pyyaml>=6.0
tqdm>=4.65.0
```

---

## 支持的实验设置

### 场景类型

| 场景 | 说明 | 是否需要 Task ID |
|------|------|:-:|
| Task-Incremental (TIL) | 推理时已知任务标识 | 是 |
| Class-Incremental (CIL) | 推理时未知任务标识，最具挑战性 | 否 |
| Domain-Incremental (DIL) | 相同类别、不同域分布 | 否 |

### 数据集

| 数据集 | 类别数 | 分割方式 | 备注 |
|--------|--------|----------|------|
| Split-CIFAR10 | 10 | 5 tasks × 2 classes | 入门验证 |
| Split-CIFAR100 | 100 | 10 tasks × 10 classes | 标准基准 |
| Split-TinyImageNet | 200 | 10 tasks × 20 classes | 中等规模 |
| Split-ImageNet-R | 200 | 10 tasks × 20 classes | 分布外鲁棒性 |
| 5-Dataset | 5 datasets | 5 tasks | 跨域评估 |
| CORe50 | 50 | NI/NC/NIC三种模式 | 真实物体识别 |
| CLEAR | 10 | 时序自然演变 | 真实世界长期演变 |

### 骨干网络

| 骨干网络 | 参数量 | 适用场景 |
|----------|--------|----------|
| ResNet-18 | ~11M | 从头训练基准 |
| ResNet-32 | ~0.5M | 轻量级验证 |
| ViT-B/16 (预训练) | ~86M | 基于预训练模型的CL |
| ViT-B/16-IN21K | ~86M | 强预训练基准 |

---

## 快速开始

### 1. 运行基线方法

```bash
# EWC on Split-CIFAR100
python main.py --config configs/ewc_cifar100.yaml

# SI on Split-CIFAR100
python main.py --config configs/si_cifar100.yaml
```

### 2. 运行本文方法

```bash
# BioReg on Split-CIFAR100
python main.py --config configs/bioreg_cifar100.yaml

# BioReg + Replay (混合策略)
python main.py --config configs/bioreg_replay_cifar100.yaml
```

### 3. 批量实验与评估

```bash
# 运行所有方法对比实验
bash scripts/run_all_baselines.sh

# 生成结果表格和可视化
python scripts/analyze_results.py --results_dir results/
```

---

## 评估指标

| 指标 | 公式描述 | 含义 |
|------|----------|------|
| **Average Accuracy (AA)** | 所有任务完成后的平均准确率 | 综合性能 |
| **Average Forgetting (AF)** | 各任务最大准确率与最终准确率之差的均值 | 遗忘程度 |
| **Forward Transfer (FWT)** | 新任务初始准确率的提升 | 正向迁移 |
| **Backward Transfer (BWT)** | 旧任务准确率的变化 | 反向迁移/遗忘 |
| **Last Accuracy (LA)** | 最后一个任务训练后的整体准确率 | 最终性能 |

---

## 基线方法说明

| 方法 | 类别 | 核心思想 | 代表论文 |
|------|------|----------|----------|
| **Fine-tuning** | 下界 | 直接微调，不做任何遗忘缓解 | - |
| **Joint Training** | 上界 | 所有任务数据联合训练 | - |
| **EWC** | 正则化 | Fisher信息矩阵约束重要参数 | Kirkpatrick et al., PNAS 2017 |
| **SI** | 正则化 | 在线估计参数重要性 | Zenke et al., ICML 2017 |
| **MAS** | 正则化 | 基于输出敏感度的参数重要性 | Aljundi et al., ECCV 2018 |
| **LwF** | 蒸馏 | 知识蒸馏保持旧任务输出 | Li & Hoiem, TPAMI 2018 |
| **iCaRL** | 回放+蒸馏 | 类均值分类器 + 范例回放 | Rebuffi et al., CVPR 2017 |
| **ER** | 回放 | 经验回放 | Chaudhry et al., 2019 |
| **DER++** | 回放 | 暗经验回放 | Buzzega et al., NeurIPS 2020 |
| **L2P** | 提示 | 学习提示池 | Wang et al., CVPR 2022 |
| **DualPrompt** | 提示 | 通用+特定提示 | Wang et al., ECCV 2022 |
| **CODA-Prompt** | 提示 | 注意力加权提示组合 | Smith et al., CVPR 2023 |
| **EASE** | 适配器 | 可扩展适配器 | Zhou et al., CVPR 2024 |
| **RanPAC** | 无训练 | 随机投影+类原型累积 | McDonnell et al., NeurIPS 2023 |

---

## 实验计划

### 第一阶段：核心验证（期刊投稿）
1. 在标准基准上对比经典正则化方法（EWC, SI, MAS）
2. 生物学机理分析与可视化
3. 参数敏感性分析
4. 遗忘动态曲线分析

### 第二阶段：工程优化与刷榜（会议投稿）
1. 扩展到大规模数据集（ImageNet-R, 5-Dataset）
2. 与预训练模型结合（ViT + BioReg）
3. 混合策略探索（BioReg + Replay, BioReg + Prompt）
4. 在线持续学习场景验证
5. 与SOTA方法全面对比

### 第三阶段：深入分析
1. 理论分析（收敛性、泛化界）
2. 消融实验设计
3. 计算效率分析
4. 跨域迁移能力评估

---

## 许可证

MIT License

---

## 致谢

本项目基于以下开源框架：
- [Avalanche](https://github.com/ContinualAI/avalanche)
- [Mammoth](https://github.com/aimagelab/mammoth)
- [PyCIL](https://github.com/G-U-N/PyCIL)
- [PILOT](https://github.com/LAMDA-CL/LAMDA-PILOT)
