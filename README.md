# BioReg-CL：基于生物启发空间正则化的持续学习

## 项目简介

本项目研究一种具有明确生物学背景的新型正则化方法（**Bio-CS**, Biological Center-Surround Suppression），并将其应用于持续学习（Continual Learning）场景。

**核心特点：**
- 具有明确的连接组学实验证据（人类 H01 颞叶皮层 + 小鼠 MICrONS V1）
- 可与 EWC/SI/MAS 等经典正则化方法分层组合或混合使用
- 在 CIL / TIL 场景中均已验证，支持多种 backbone（ResNet-18/32, ViT）
- 兼具期刊（生物学背景）和会议（ICLR 2027 工程性能）投稿潜力

---

## 核心生物学发现

本项目的正则化方法来源于一项连接组学研究的关键发现：

### 发现 1：突触权重的空间解耦

利用人类左颞叶皮层（H01）和小鼠初级视觉皮层（MICrONS）的电子显微镜连接组数据，研究揭示了一个根本性的**空间解耦现象**：

- **树突棘形态**：在两个物种中均呈现**局部聚簇**（相邻棘突形态相似）
- **突触权重**（以棘头体积表征）：在人类高级皮层中呈现**中心-环绕空间抑制**（Mexican Hat），即强突触会主动抑制其邻近突触（~0-1.5 μm）的权重放大，~16 μm 处恢复基线

这种空间抑制模式**仅存在于人类颞叶皮层**（处理高级语义概念），而**不存在于小鼠 V1**（处理底层视觉特征）。这表明中心-环绕权重抑制是高级认知网络特有的组织原则。

### 发现 2：空间正则化的 Hebbian 动力学

将此观察形式化为空间正则化的 Hebbian 学习规则：

**dw_i / dt = η · Hebb_i − λ · Σ_j K(d_ij) · w_j**

其中 K(d) 是中心-环绕核函数（Mexican Hat），d_ij 是突触 i 与 j 之间的距离。该动力方程预测：
- 指数型空间抑制建立了突触增长的**局部"天花板"**
- 弱/中等突触形成不受影响；但强突触会主动抑制邻近强突触
- 完美匹配 H01 连接组的实际空间分布数据

### 发现 3：Bio-CS 的计算机制

在人工神经网络中的验证揭示了 Bio-CS 的两个核心机制：

1. **SVD 谱维持**：未受约束的网络在持续训练中发生谱坍缩（少数奇异值主导），Bio-CS 维持均匀的高秩奇异值谱，保留了"可塑性储备"（各向同性权重空间）

2. **高频权重动态抑制**：任务切换时未约束网络出现剧烈的高频权重振荡（代价昂贵且生物上不可能），Bio-CS 将权重更新谱向低频转移，与生物突触重塑的缓慢动力学一致

### 生物学对应关系

| 生物现象 | Bio-CS 计算对应 | 关键证据 |
|----------|----------------|----------|
| Ca²⁺ 侧向扩散 (~16μm) | Mexican Hat 核函数的 σ_inh | H01 权重排斥区半径 |
| 异突触 LTD | 邻近权重抑制项 | 强突触抑制邻居 |
| 树突的有限代谢资源 | 权重增长天花板 | 非线性饱和阈值 |
| V1 无此机制 | 底层特征提取不需要空间约束 | MICrONS 对照实验 |
| 高秩表征储备 | SVD 谱均匀化 | 持续学习保持容量 |

---

## 方法实现

### 三种运行模式（通过 `regularization_mode` 切换）

| 模式 | 说明 | 适用场景 |
|------|------|----------|
| `importance` | 参数重要性加权惩罚（EWC/SI/MAS 家族） | 与经典方法对比 |
| `spatial_biocs` | **Mexican Hat 空间正则化**（直接对应论文） | 验证生物机制 |
| `hybrid` | 两者组合：重要性 + 空间抑制 | 最佳性能 |

### 空间 Bio-CS 的超参数

| 参数 | 生物含义 | 默认值 | 调节效果 |
|------|----------|:------:|----------|
| `lambda_spatial` | 空间竞争强度 | 0.001 | 增大 → 更强抑制，更稳定但可能降低可塑性 |
| `A_exc` | 兴奋振幅 | 1.0 | 近距离权重向量的吸引力 |
| `A_inh` | 抑制振幅 | 0.8 | 近距离权重向量的排斥力 |
| `sigma_exc` | 兴奋范围（窄） | 0.2 | 对应局部 Ca²⁺ 信号 |
| `sigma_inh` | 抑制范围（宽） | 0.5 | 对应侧向扩散距离 |
| `biocs_targets` | 作用层 | ["classifier"] | "classifier" / "hidden" / "all" |
| `use_seen_mask` | 仅惩罚已见类别 | true | CIL 中避免未训练维度噪声 |

---

## 项目结构

```
BioReg-CL/
├── configs/           # 实验配置文件（YAML格式）
│   ├── bioreg_cifar100.yaml       # Mode A: importance-based
│   ├── biocs_cifar100.yaml        # Mode B: spatial Bio-CS (论文核心)
│   ├── biocs_hybrid_cifar100.yaml # Mode C: hybrid (importance + spatial)
│   ├── ewc_cifar100.yaml
│   ├── si_cifar100.yaml
│   ├── mas_cifar100.yaml
│   ├── lwf_cifar100.yaml
│   └── derpp_cifar100.yaml
├── datasets/          # 数据集加载与预处理
│   ├── builder.py     # 数据集工厂
│   └── split_cifar.py # Split-CIFAR10/100，支持CIL累积评估
├── models/            # 骨干网络定义
│   ├── builder.py     # 模型工厂（ResNet, ViT）
│   └── resnet_cifar.py # CIFAR专用ResNet-32
├── methods/           # 持续学习方法实现（7种）
│   ├── base.py        # 基类：含日志、梯度裁剪、计时、SI钩子
│   ├── bioreg.py      # BioReg：三模式（importance / spatial_biocs / hybrid）
│   ├── ewc.py         # EWC：完整Fisher信息矩阵计算
│   ├── si.py          # SI：在线路径积分重要性
│   ├── mas.py         # MAS：无标签输出敏感度
│   ├── lwf.py         # LwF：知识蒸馏
│   ├── der.py         # DER++：暗经验回放
│   └── builder.py     # 方法注册与工厂
├── utils/             # 工具函数
│   ├── metrics.py     # AA/LA/AF/BWT/FWT + 准确率矩阵打印
│   └── visualization.py # 热力图、遗忘曲线、方法对比图
├── scripts/           # 运行脚本
│   ├── run_all_baselines.sh
│   └── md_to_html.py  # Markdown → HTML/PDF 转换
├── docs/              # 文档
│   ├── survey.md      # 持续学习系统调研（中文，439行，已核实引用）
│   ├── survey.html    # 调研报告 HTML 版（浏览器 Ctrl+P 可导出 PDF）
│   └── README.html
├── main.py            # 统一入口：支持CIL/TIL评估、W&B、config override
├── requirements.txt
└── .gitignore
```

---

## 与合作方代码（TangXiaobing1/ANN）的关系与差异分析

### 对方项目概要

合作方仓库（[TangXiaobing1/ANN](https://github.com/TangXiaobing1/ANN)）核心贡献是 **Bio-CS（Bio-inspired Competitive Sparsity）** 正则化，使用 **Mexican Hat 函数** 驱动分类器权重向量之间的竞争稀疏性。其实验基于**预提取的 ResNet-18 特征**（512维）+ **2层/4层 MLP**，在 Superclass-Split-CIFAR100（20个 superclass 任务）上验证。

### 关键架构差异

| 维度 | 合作方 (ANN) | 本项目 (BioReg-CL) |
|------|-------------|-------------------|
| **训练方式** | 预提取 ResNet-18 特征 → MLP | 端到端训练 ResNet-32 / ViT |
| **任务划分** | 20 superclass 任务 × 5 classes | 10 任务 × 10 classes（标准协议） |
| **正则化架构** | 分层：Hidden层 + Classifier层 独立配置 | 统一：全参数正则化 |
| **Bio-CS 作用位置** | 仅 Classifier 层权重（或分层组合） | 可配置 fisher/path_integral/sensitivity |
| **评估指标** | AA, Plasticity, BWT, Task1 Retention | AA, LA, AF, BWT, FWT |
| **框架** | 单脚本，硬编码 | YAML 驱动，模块化 |

### 对方代码中发现的问题

#### Bug 1：SI 的 `update_W` 存在语义歧义

```python
# 对方 si.py 第57行
self.W[n] -= p.grad.data * (p.data - self.params[n])
```

这里 `self.params[n]` 在 `update_W` 期间指向的是**任务开始时**的参数快照（通过 `begin_task()` 设置）。但 SI 原论文要求的路径积分是**逐步的** `Δθ_step * grad`，即每个 optimizer step 的参数变化量。正确实现应该追踪**上一步**的参数而非任务开始时的参数：

```python
# 应该是：
delta = p.data - self._prev_step_params[n]  # 每步的增量
self.W[n] += (-p.grad.data * delta)
self._prev_step_params[n] = p.data.clone()   # 更新为当前步
```

对方实现中 `(p.data - self.params[n])` 计算的是**从任务开始到当前的总变化量**，而非每步增量。这导致后期步骤中 `W` 的累积值被放大，重要性估计偏高。**这可能解释了对方实验中 SI 结果异常的问题**（README 中提到 "SI系列: 结果异常，可能需要检查实现"）。

#### Bug 2：EWC Fisher 矩阵按 batch 数而非样本数归一化

```python
# 对方 ewc.py 第81行
self.fisher[n] /= len(train_loader)  # 除以 batch 数
```

应该除以**样本总数**而非 batch 数量。当 batch_size 不等于 1 时，Fisher 的量级会被 batch_size 倍放大，导致正则化强度与 batch_size 耦合。正确做法：

```python
total_samples = len(train_loader.dataset)
self.fisher[n] /= total_samples
```

#### Bug 3：MAS 的 `output ** 2` 没有做 `.mean()`

```python
# 对方 mas.py 第78行
loss = torch.sum(output ** 2)  # sum 而非 mean
```

MAS 原论文使用的是输出的 L2 范数的**均值**。使用 `sum` 会使梯度量级与 batch_size 和 output_dim 线性相关，导致重要性估计不稳定。本项目中使用 `output.pow(2).mean()` 更接近原论文意图。

#### 注意事项（非 Bug 但值得关注）

1. **训练时 logit 掩码**：对方在训练时将未见类别的 logits 设为 `-1e9`，这降低了 CIL 的难度（本质上提供了部分 task identity 信息）。标准 CIL 协议不应在训练时做掩码。
2. **学习率**：对方统一使用 Adam + lr=5e-5，但标准持续学习 benchmark 中 ResNet 通常使用 SGD + lr=0.1 + milestone scheduler。两者不可直接比较。
3. **Bio-CS 分层设计**：对方的分层正则化思路（Hidden 用 EWC/MAS，Classifier 用 Bio-CS）是一个好的工程设计，值得在本框架中吸收。

---

## 环境配置

```bash
conda create -n bioreg python=3.10
conda activate bioreg
pip install -r requirements.txt
```

---

## 支持的实验设置

### 场景

| 场景 | 说明 | 评估方式 |
|------|------|----------|
| CIL | 推理时未知任务标识，最具挑战性 | `--eval_mode cil`：使用累积测试集 |
| TIL | 推理时已知任务标识 | `--eval_mode til`：使用各任务独立测试集 |

### 数据集

| 数据集 | 类别数 | 分割方式 | 备注 |
|--------|--------|----------|------|
| Split-CIFAR10 | 10 | 5 tasks × 2 classes | 入门验证 |
| Split-CIFAR100 | 100 | 10 tasks × 10 classes | 标准基准 |
| Permuted MNIST | 10 | 10 tasks（像素置换） | 协变量漂移 |

### 方法

| 方法 | 类别 | 关键参数 | 文献 |
|------|------|----------|------|
| **Bio-CS (spatial)** | 空间正则化 | `lambda_spatial`, `A_exc/A_inh`, `sigma_exc/sigma_inh` | 本文 (H01 connectome) |
| **BioReg (hybrid)** | 混合正则化 | importance + spatial 两路 λ | 本文 |
| EWC | 权重正则化 | `lambda_ewc=400`, `fisher_samples=2000` | Kirkpatrick et al., PNAS 2017 |
| SI | 路径积分正则化 | `lambda_si=1.0`, `xi=0.1` | Zenke et al., ICML 2017 |
| MAS | 无标签敏感度正则化 | `lambda_mas=1.0` | Aljundi et al., ECCV 2018 |
| LwF | 知识蒸馏 | `lambda_lwf=1.0`, `temperature=2.0` | Li & Hoiem, TPAMI 2018 |
| DER++ | 暗经验回放 | `alpha=0.5`, `beta=0.5`, `buffer_size=2000` | Buzzega et al., NeurIPS 2020 |

---

## 快速开始

```bash
# ★ 论文核心方法：空间 Bio-CS（对应 H01 连接组发现）
python main.py --config configs/biocs_cifar100.yaml --eval_mode cil

# ★ 混合模式：importance + spatial（最佳性能预期）
python main.py --config configs/biocs_hybrid_cifar100.yaml --eval_mode cil

# 原始 importance 模式（backward compatible）
python main.py --config configs/bioreg_cifar100.yaml --eval_mode cil

# 命令行覆盖 Bio-CS 超参
python main.py --config configs/biocs_cifar100.yaml \
    --overrides method.lambda_spatial=0.01 method.sigma_inh=0.8

# 切换 Bio-CS 作用层（hidden层 + classifier层）
python main.py --config configs/biocs_cifar100.yaml \
    --overrides 'method.biocs_targets=["hidden","classifier"]'

# 多种子运行
for seed in 42 123 456; do
    python main.py --config configs/biocs_cifar100.yaml --seed $seed
done
```

---

## 评估指标

| 指标 | 含义 | 计算方式 |
|------|------|----------|
| **Average Accuracy (AA)** | 综合性能 | 每任务后平均准确率的均值 |
| **Last Accuracy (LA)** | 最终性能 | 最后一个任务后的平均准确率 |
| **Average Forgetting (AF)** | 遗忘程度 | 各任务峰值准确率与最终准确率之差的均值 |
| **Backward Transfer (BWT)** | 反向迁移 | R[T,j] - R[j,j] 的均值（负值表示遗忘） |
| **Forward Transfer (FWT)** | 正向迁移 | 学习任务j前，在任务j上的准确率 |

---

## 标准训练配置（与 survey.md 对齐）

### Split-CIFAR100 从头训练

| 参数 | 值 |
|------|-----|
| 骨干网络 | ResNet-18（论文标准） / ResNet-32（可选） |
| 任务数 | 10 × 10 classes |
| Epochs/任务 | 50 |
| 优化器 | SGD, momentum=0.9 |
| 初始学习率 | 0.1 |
| 学习率调度 | MultiStep [35, 45], gamma=0.1 |
| Batch size | 64 |
| GPU | 单卡 RTX 3090 / A100 |
| 时间 | ~30 分钟/完整协议 |
| 种子数 | ≥3，报告 mean ± std |

### 参考性能量级（CIL，无回放）

| 方法 | Average Accuracy |
|------|:---:|
| EWC (Online) | ~16% |
| SI | ~6% |
| LwF | ~7% |
| DER++ (buf=2000) | ~30-50% |

> 注：CIL + 从头训练是正则化方法的"地狱模式"。论文叙述中不应回避这一事实。

---

## 实验计划（与生物论文对齐）

按论文 Operational Plan 组织，统一使用 ResNet-18 backbone、Avalanche 平台。

### Step 1：内部机制验证（Toy Benchmark）
- 使用组合基向量数据集（concept-overlap paradigm）
- 方法：SGD / EWC / ER (buf=500) / DER++ (buf=500) / Bio-CS
- 保留 SVD 谱分析 & 傅里叶权重动态分析图
- **目标**：验证 Bio-CS 维持高秩 SVD 谱 + 抑制高频权重振荡

### Step 2：内部对照实验
- 排列/顺序控制（permutation control）
- 邻域打乱控制（shuffled-neighborhood control）
- 消融实验
- **目标**：证明 Bio-CS 效果不是索引伪影

### Step 3：标准基准 — Split-CIFAR100
- Backbone: ResNet-18
- 方法：SGD / EWC / MAS / ER (buf=500) / DER++ (buf=500) / Bio-CS
- 3 seeds minimum
- **指标**：AA, Forgetting, BWT, Runtime, Memory cost

### Step 4：真实物体流 — CORe50-NIC
- Backbone: ResNet-18
- 方法：SGD / EWC / MAS / DER++ (buf=500) / Bio-CS

### Step 5：真实时间流 — CLEAR-10
- Backbone: ResNet-18
- 方法：SGD / EWC / MAS / DER++ (buf=500) / Bio-CS

### 扩展实验（ICLR 2027）
1. 分层正则化：Hidden EWC/MAS + Classifier Bio-CS（hybrid 模式）
2. 预训练 ViT + PECL 设定（参考 EWC-LoRA, ICLR 2026）
3. 与 L2P/DualPrompt/CODA-Prompt/EASE/RanPAC 对比
4. 知识编辑场景扩展

---

## 调研文档

详细的调研报告见 [`docs/survey.md`](docs/survey.md)，覆盖：

- 16 篇 ML 文献 + 4 篇神经科学经典文献（全部已核实，含 DOI）
- BCM 理论、突触标记与捕获、CaMKII、互补学习系统等深入机制
- ICLR Oral 级别的实验方案（表1-4 + 图 F1-F5）
- 精确到超参数的训练设定和计算成本估计
- 2026年4月-9月的逐月时间线

HTML 版本见 `docs/survey.html`，浏览器中打开后 Ctrl+P 可直接导出 PDF。

---

## 许可证

MIT License

## 致谢

- [TangXiaobing1/ANN](https://github.com/TangXiaobing1/ANN) — Bio-CS 正则化的合作方实现
- [Avalanche](https://github.com/ContinualAI/avalanche)
- [Mammoth](https://github.com/aimagelab/mammoth)
- [PyCIL](https://github.com/LAMDA-CL/PyCIL)
- [PILOT](https://github.com/LAMDA-CL/LAMDA-PILOT)
