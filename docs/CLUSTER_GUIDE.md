# BioReg-CL 集群运行指南

> 本文档面向在 GPU 集群上复现和扩展实验的协作者（或 AI Agent）。
> 目标：`git clone` 后 30 分钟内跑通第一个实验。

---

## 〇、项目一句话定位

**用一种具有明确神经科学背景的正则化方法（Bio-CS：Mexican Hat 驱动的权重竞争稀疏性）改善持续学习中的灾难性遗忘。**

短期目标：ICLR 2027 投稿（10月截止）。
长期目标：扩展到知识编辑、LLM 持续对齐等 LLM 时代新范式。

---

## 一、项目架构速览

```
BioReg-CL/
├── main.py              # 统一入口（端到端训练 + 评估）
├── configs/*.yaml       # 所有超参数（方法、数据、训练配置）
├── methods/             # 7种CL方法实现
│   ├── base.py          # 基类（训练循环、评估、日志）
│   ├── bioreg.py        # ★ 核心方法：可配 fisher/path_integral/sensitivity
│   ├── ewc.py           # EWC baseline
│   ├── si.py            # SI baseline
│   ├── mas.py           # MAS baseline
│   ├── lwf.py           # LwF baseline（知识蒸馏）
│   ├── der.py           # DER++ baseline（暗经验回放）
│   └── builder.py       # 方法工厂，YAML 中 method.name 映射到此
├── datasets/
│   ├── split_cifar.py   # Split-CIFAR10/100（自动下载）
│   └── builder.py       # 数据集工厂
├── models/
│   ├── resnet_cifar.py  # CIFAR 专用 ResNet-32
│   └── builder.py       # 模型工厂（支持 resnet32, vit 等）
├── utils/
│   ├── metrics.py       # AA/LA/AF/BWT/FWT + 准确率矩阵
│   └── visualization.py # 热力图、遗忘曲线
├── external_ref/        # 合作方 ANN 仓库核心代码（只读参考）
│   ├── regularizers/    # Bio-CS, EWC, SI, MAS, 分层管理器
│   ├── models/          # 2层/4层 MLP
│   └── experiments/     # 预提取特征实验脚本
└── docs/
    ├── survey.md         # 调研报告（中文，440行，含核实引用）
    ├── code_diff_analysis.md  # 合作方代码 Bug 分析
    └── CLUSTER_GUIDE.md  # ← 本文档
```

### 关键设计决策

1. **YAML 驱动**：所有超参数都在 `configs/*.yaml` 中，命令行可 `--overrides` 覆盖
2. **端到端训练**：与合作方（ANN）的预提取特征不同，我们训练完整 backbone
3. **评估模式**：`--eval_mode cil`（累积测试集）或 `til`（各任务独立测试集）
4. **方法注册**：在 `methods/builder.py` 的 `METHOD_REGISTRY` 中注册，新方法只需继承 `BaseContinualLearner`

---

## 二、环境配置（5 分钟）

```bash
# 1. 克隆
git clone https://github.com/ydchen0806/BioReg-CL.git
cd BioReg-CL
git checkout ydchen  # 开发分支

# 2. 环境
conda create -n bioreg python=3.10 -y
conda activate bioreg

# 3. 依赖
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121  # 按集群 CUDA 版本调整
pip install -r requirements.txt

# 4. 验证
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, Devices: {torch.cuda.device_count()}')"
```

---

## 三、数据集准备

### 3.1 自动下载（推荐，首次运行自动触发）

| 数据集 | 大小 | 类别 | 分割 | 自动下载 |
|--------|------|------|------|----------|
| **CIFAR-10** | 170 MB | 10 | 5 tasks × 2 classes | torchvision 自动 |
| **CIFAR-100** | 170 MB | 100 | 10 tasks × 10 classes | torchvision 自动 |

这两个数据集通过 `torchvision.datasets.CIFAR100(root='./data', download=True)` 自动下载到 `./data/` 目录。**无需手动操作。**

### 3.2 手动下载（扩展实验需要）

#### Tiny-ImageNet（200类，64×64）

```bash
# 下载
mkdir -p data && cd data
wget http://cs231n.stanford.edu/tiny-imagenet-200.zip
unzip tiny-imagenet-200.zip

# 重组 validation 目录（原始格式不兼容 ImageFolder）
cd tiny-imagenet-200/val
cat val_annotations.txt | awk '{print $1, $2}' | while read img cls; do
    mkdir -p $cls
    mv images/$img $cls/
done
rm -rf images
cd ../../..
```

文件结构：`data/tiny-imagenet-200/{train,val}/nXXXXXXXX/*.JPEG`

#### ImageNet-R（200类，多种渲染风格）

```bash
cd data
# 从官方源下载（约 1.2 GB）
wget https://people.eecs.berkeley.edu/~hendrycks/imagenet-r.tar
tar xf imagenet-r.tar
```

文件结构：`data/imagenet-r/nXXXXXXXX/*.jpg`

#### 5-Datasets（SVHN, MNIST, CIFAR-10, notMNIST, FashionMNIST）

```python
# 所有子数据集均可通过 torchvision 自动下载
import torchvision.datasets as dsets
dsets.SVHN(root='./data', download=True)
dsets.FashionMNIST(root='./data', download=True)
# notMNIST 需要从 https://www.kaggle.com/datasets/lubaroli/notmnist 下载
```

#### CORe50（增量物体识别）

```bash
cd data
wget http://bias.csr.unibo.it/maltoni/download/core50/core50_128x128.zip
unzip core50_128x128.zip
```

#### 预提取特征（合作方实验复现用）

合作方使用预提取的 ResNet-18 特征（HDF5格式），用于快速 MLP 实验：

```bash
# 生成方法（在有 CIFAR-100 原始数据的机器上运行）
python scripts/extract_features.py --backbone resnet18 --dataset cifar100 --output data/cifar100_resnet18_features.h5
```

**注意**：`scripts/extract_features.py` 需要自行编写，核心是将 torchvision 预训练 ResNet-18 的 avgpool 输出（512维）保存为 HDF5。

### 3.3 集群共享数据目录

如果集群有共享数据目录（如 `/data/shared/`），建议软链接：

```bash
ln -s /data/shared/cifar-100-python data/cifar-100-python
ln -s /data/shared/tiny-imagenet-200 data/tiny-imagenet-200
```

---

## 四、跑通第一个实验（5 分钟）

### 4.1 单方法运行

```bash
# EWC on Split-CIFAR100, CIL 评估
python main.py --config configs/ewc_cifar100.yaml --eval_mode cil --seed 42

# BioReg（核心方法），TIL 评估
python main.py --config configs/bioreg_cifar100.yaml --eval_mode til --seed 42

# 命令行覆盖超参
python main.py --config configs/bioreg_cifar100.yaml --overrides method.lambda_reg=2.0 training.epochs=30
```

### 4.2 全 baseline 批量运行（Slurm）

```bash
#!/bin/bash
#SBATCH --job-name=bioreg-baselines
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-5

METHODS=(bioreg ewc si mas lwf derpp)
SEEDS=(42 123 456)
METHOD=${METHODS[$SLURM_ARRAY_TASK_ID]}

source activate bioreg

for SEED in "${SEEDS[@]}"; do
    echo "Running ${METHOD} seed=${SEED}..."
    python main.py \
        --config configs/${METHOD}_cifar100.yaml \
        --eval_mode cil \
        --seed $SEED \
        --output_dir results/${METHOD}/seed_${SEED}
done
```

保存为 `scripts/run_baselines.slurm`，提交：`sbatch scripts/run_baselines.slurm`

### 4.3 预期结果

| 方法 | Split-CIFAR100 CIL AA | 预期时间 (单卡 3090) |
|------|:-----:|:----:|
| EWC | ~16% | ~25 min |
| SI | ~6% | ~25 min |
| MAS | ~12% | ~30 min |
| LwF | ~7% | ~30 min |
| DER++ (buf=2000) | ~35% | ~40 min |
| **BioReg (fisher)** | **待验证** | ~30 min |

> CIL + 从头训练是正则化方法的"地狱模式"，准确率低是正常的。

---

## 五、核心思路与实验路线

### 5.1 Bio-CS 原理

Bio-CS 使用 **Mexican Hat 函数** 作用于分类器（或隐层）的权重向量之间：

$$P_{ij} = A_\text{inh} \exp\left(-\frac{d_{ij}^2}{2\sigma_\text{inh}^2}\right) - A_\text{exc} \exp\left(-\frac{d_{ij}^2}{2\sigma_\text{exc}^2}\right) + (A_\text{exc} - A_\text{inh})$$

其中 $d_{ij} = \sqrt{1 - \cos(\mathbf{w}_i, \mathbf{w}_j)}$。

**生物学对应**：侧向抑制（lateral inhibition），使得相邻神经元的感受野差异化，减少冗余表征，从而在有限容量下为新任务保留空间。

### 5.2 我们的 BioReg 框架

在 Bio-CS 基础上，BioReg 框架集成了更多生物启发机制：

| 组件 | 生物原型 | 计算实现 | 配置键 |
|------|----------|----------|--------|
| 重要性估计 | 突触强度 | Fisher / Path Integral / Sensitivity | `importance_mode` |
| 稳态缩放 | 突触缩放 | 层级 L2 归一化 | `homeostatic_scaling` |
| 元可塑性 | BCM 理论 | 累积巩固计数 → 自适应门控 | `metaplasticity` |

### 5.3 三阶段实验路线

#### 阶段一：核心验证（5月-6月）→ 期刊投稿
- Split-CIFAR100 + Permuted MNIST 从头训练
- 对比 EWC/SI/MAS/LwF/DER++
- Bio-CS 生物学可解释性分析
- 网络容量 vs Bio-CS 效果的非线性关系

#### 阶段二：工程刷榜（6月-8月）→ ICLR 2027
- 扩展到 Split-TinyImageNet、Split-ImageNet-R
- 预训练 ViT-B/16 + PECL 设定（参考 EWC-LoRA, ICLR 2026）
- 分层正则化策略（Hidden EWC + Classifier Bio-CS）
- 消融实验 + 计算效率对比

#### 阶段三：新范式扩展（8月-9月）→ 论文亮点
- 知识编辑（Knowledge Editing）场景验证
- LLM 持续微调实验
- 参考 HSE（Hippocampal-like Sequential Editing, NeurIPS 2025）

---

## 六、合作方代码（ANN）说明

合作方仓库 [TangXiaobing1/ANN](https://github.com/TangXiaobing1/ANN) 的核心代码已放在 `external_ref/` 中。

### 你（ydchen0806）有 push 权限

可以直接在 ANN 仓库创建分支：

```bash
cd /tmp && git clone https://github.com/TangXiaobing1/ANN.git
cd ANN
git checkout -b ydchen
git push -u origin ydchen
```

### 与我们的关键差异

| 维度 | ANN | BioReg-CL |
|------|-----|-----------|
| 训练方式 | 预提取 ResNet-18 特征 → MLP | 端到端训练 ResNet-32 / ViT |
| 任务划分 | 20 superclass × 5 classes | 10 tasks × 10 classes（标准） |
| Bio-CS 位置 | 仅 Classifier 层 | 全参数或分层可配 |
| 评估协议 | 训练时有 logit 掩码（非标准 CIL） | 标准 CIL/TIL |

### 已发现的 Bug

详见 `docs/code_diff_analysis.md`：

1. **SI 路径积分**：用任务起点总变化代替每步增量 → SI 结果异常
2. **EWC Fisher 归一化**：按 batch 数而非样本数 → λ 含义不一致
3. **MAS sum vs mean**：影响梯度量级

### 可借鉴之处

1. **分层正则化**（`LayerWiseRegularizer`）：Hidden 用 EWC/MAS + Classifier 用 Bio-CS
2. **Bio-CS 动态切片**：只对已见类别权重施加排斥力
3. **余弦分类器**：L2 归一化 + 温度缩放
4. **网络容量实验设计**：不同 hidden_dim 下的非线性效果
5. **突触能量追踪**（`SynapticEnergyTracker`）：量化训练中权重变化的能量消耗

---

## 七、知识编辑 & LLM 时代新方向

### 7.1 为什么要做知识编辑？

传统 CL 关注"学新不忘旧"，而**知识编辑（Knowledge Editing）**关注"精准修改特定知识而不破坏其他知识"。两者共享**局部性（locality）**和**稳定性（stability）**的核心挑战。

Bio-CS 的**侧向抑制机制**天然适合知识编辑场景：通过权重向量间的竞争稀疏性，实现对目标知识的精准编辑而不影响无关参数。

### 7.2 可拓展实验方向

| 方向 | 方法 | Benchmark | 参考文献 |
|------|------|-----------|----------|
| LLM 知识编辑 | ROME / MEMIT + Bio-CS 正则化 | KnowEdit, UniEdit | Meng et al. (NeurIPS 2022), NeurIPS 2025 |
| LLM 持续对齐 | CPPO + Bio-CS | TRACE | arxiv 2603.12658 |
| 仿生序列编辑 | HSE (Hippocampal-like) | 自定义 | NeurIPS 2025 |
| PECL | EWC-LoRA + Bio-CS 分层 | Split-ImageNet-R | ICLR 2026 |
| 多模态 CL | DAGR + Bio-CS | 多模态 benchmark | ICLR 2026 |
| 谱正则化 | Spectral Reg + Bio-CS 组合 | Split-CIFAR100 | ICLR 2025 |

### 7.3 快速启动知识编辑实验

```bash
# 安装 EasyEdit（知识编辑工具库）
pip install git+https://github.com/zjunlp/EasyEdit.git

# 使用 Bio-CS 正则化约束 ROME 编辑
# 核心思路：在 ROME 的 rank-1 update 中加入 Bio-CS penalty
# 确保编辑向量与已有知识向量保持竞争稀疏性
```

---

## 八、最新参考文献（2024-2026）

### 必须对比的 baseline

| 方法 | 年份 | 会议 | 论文标题 | 说明 |
|------|------|------|----------|------|
| EWC-LoRA | 2026 | ICLR | Revisiting Weight Regularization for Low-Rank CL | 正则化 + PECL，直接可比 |
| Spectral Reg | 2025 | ICLR | Learning Continually by Spectral Regularization | 谱正则化，新型正则化 |
| DAGR | 2026 | ICLR | Dynamic Alignment for Multimodal CL | 多模态图正则化 |
| CODA-Prompt | 2023 | CVPR | CODA-Prompt: COntinual Decomposed Attention-based Prompting | PTM prompt 方法 |
| EASE | 2024 | CVPR | Expandable Subspace Ensemble for CIL | PTM adapter 方法 |
| RanPAC | 2024 | ICLR | RanPAC: Random Projections and Pre-trained Models for CL | 训练-free 方法 |

### 综述 & Survey

| 标题 | 年份 | 来源 |
|------|------|------|
| Continual Learning in LLMs: Methods, Challenges, and Opportunities | 2026 | arXiv 2603.12658 |
| Recent Advances of Foundation Language Models-based CL: A Survey | 2025 | ACM Computing Surveys |
| Knowledge Editing for LLMs: A Survey | 2024 | ACM Computing Surveys |
| Must-read Papers on Knowledge Editing for LLMs | 持续更新 | github.com/zjunlp/KnowledgeEditingPapers |
| LLM Continual Learning Survey | 持续更新 | github.com/Wang-ML-Lab/llm-continual-learning-survey |

---

## 九、常见问题排查

### Q1: CUDA OOM

```bash
# 减小 batch_size
python main.py --config configs/bioreg_cifar100.yaml --overrides training.batch_size=32

# 或使用梯度累积（需在 base.py 中实现）
```

### Q2: 数据集下载失败

```bash
# 手动下载 CIFAR-100
wget https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz -P data/
tar xzf data/cifar-100-python.tar.gz -C data/
```

### Q3: W&B 未配置

```bash
# 离线模式
export WANDB_MODE=offline
python main.py --config configs/bioreg_cifar100.yaml --wandb
```

### Q4: 多 GPU 运行

当前框架为单 GPU 设计。多 GPU 支持需在 `base.py` 中添加 `DistributedDataParallel` 包装。

### Q5: 结果对不上合作方数据

合作方使用**预提取特征 + Adam + lr=5e-5 + 训练时 logit 掩码**，与我们的端到端 SGD 设定不可直接比较。如需复现合作方结果，使用 `external_ref/experiments/2layer_mlp_study.py`。

---

## 十、开发规范

### 添加新方法

1. 继承 `BaseContinualLearner`，实现 `training_step`、`after_task`
2. 在 `methods/builder.py` 的 `METHOD_REGISTRY` 中注册
3. 在 `configs/` 中创建对应 YAML
4. 在本文档"预期结果"表格中添加一行

### 分支管理

- `master`：稳定版本，只接受经过验证的代码
- `ydchen`：开发分支，日常推送
- 功能分支命名：`feat/knowledge-editing`，`fix/si-bug` 等

### 提交规范

```
<type>: <description>

feat: add cosine classifier support
fix: correct SI path integral computation
exp: run full ablation on Split-TinyImageNet
docs: update CLUSTER_GUIDE with KE section
```

---

*最后更新：2026-04-24*
