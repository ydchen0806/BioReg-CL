# 合作方代码（ANN）与本项目（BioReg-CL）差异分析

> 对方仓库：https://github.com/TangXiaobing1/ANN
> 分析日期：2026-04-24
> 分析者：ydchen

---

## 一、架构层面差异

### 1.1 训练范式

| | ANN | BioReg-CL |
|--|-----|-----------|
| 特征提取 | **预提取** ResNet-18 特征（512维），冻结特征器 | **端到端**训练 ResNet-32 / ViT |
| 可学习部分 | 仅 2层/4层 MLP (约 61万参数) | 整个网络（约 46万参数 ResNet-32） |
| 优势 | 实验快速，消融方便 | 更贴近真实CL场景，特征也会遗忘 |

**影响**：预提取特征意味着**特征层的灾难性遗忘被完全消除**。ANN 的实验只验证了分类器层的遗忘问题，而非完整的 CL 场景。这对于期刊投稿是合理的（聚焦 Bio-CS 机制），但对于 ICLR 投稿需要端到端训练的验证。

### 1.2 任务划分

| | ANN | BioReg-CL |
|--|-----|-----------|
| 划分方式 | 20 superclass 任务 × 5 classes | 10 任务 × 10 classes |
| 任务数 | 20 | 10 |
| 每任务类别数 | 5 | 10 |
| 标准程度 | 非标准（使用 CIFAR-100 的 coarse label） | 标准协议 |

### 1.3 分层正则化架构

ANN 的**核心设计亮点**是 `LayerWiseRegularizer`：

```
Hidden层: EWC / MAS / SI / Bio-CS / None    ← 独立选择
Classifier层: EWC / MAS / SI / Bio-CS / None  ← 独立选择
```

这使得实验可以精确消融 Bio-CS 在不同层的贡献。这种思路值得在 BioReg-CL 中借鉴。

---

## 二、Bug 分析

### Bug 1：SI 路径积分计算错误（严重）

**位置**：`regularizers/si.py` 第 47-57 行

**问题**：`update_W()` 计算的增量使用 `(p.data - self.params[n])`，其中 `self.params[n]` 是**任务开始时**的参数快照。

```python
# 对方实现
def update_W(self):
    for n, p in self.model.named_parameters():
        if p.requires_grad and p.grad is not None:
            if p.grad is not None:
                self.W[n] -= p.grad.data * (p.data - self.params[n])
```

**原论文要求**（Zenke et al., ICML 2017, Equation 4）：

$$\omega_k = \sum_{\text{step}} \frac{\partial L}{\partial \theta_k} \cdot \Delta \theta_k^{\text{step}}$$

其中 $\Delta \theta_k^{\text{step}} = \theta_k^{(t)} - \theta_k^{(t-1)}$ 是**单步增量**。

**对方实现的效果**：计算的是 $\theta_k^{(t)} - \theta_k^{(0)}$（从任务开始到当前的累积变化），而非每步增量。这导致：
1. 后期步骤 W 值被系统性放大
2. 重要性估计偏高，正则化过强
3. 对方 README 中 SI 结果异常（"SI系列: 结果异常"）可直接归因于此

**正确实现**（BioReg-CL 中的做法）：
```python
def _accumulate_w(self):
    for n, p in self.model.named_parameters():
        if p.requires_grad and n in self._prev_step_params:
            delta = p.data - self._prev_step_params[n]
            self._w[n] += (-p.grad.data * delta)
            self._prev_step_params[n] = p.data.clone()
```

### Bug 2：EWC Fisher 归一化不正确（中等）

**位置**：`regularizers/ewc.py` 第 79-81 行

```python
# 对方实现
for n in self.fisher:
    self.fisher[n] /= len(train_loader)  # ← 按 batch 数归一化
```

**问题**：应该按**样本总数**归一化。当 batch_size=256 时，Fisher 值会被放大 256 倍。

**后果**：lambda_ewc=5000 的实际效果等价于标准实现中的 lambda_ewc=5000×256=1,280,000，正则化极度过强，但如果调参时已经 compensate 了这个偏差，实际效果可能无明显异常（只是 lambda 含义不可跨实验对比）。

**正确写法**：
```python
total_samples = len(train_loader.dataset)
for n in self.fisher:
    self.fisher[n] /= total_samples
```

### Bug 3：MAS 重要性度量与原论文不一致（轻微）

**位置**：`regularizers/mas.py` 第 77-78 行

```python
# 对方实现
loss = torch.sum(output ** 2)  # sum
```

**原论文**（Aljundi et al., ECCV 2018, Equation 2）使用的是 $\frac{1}{N}\sum_i \|F(\mathbf{x}_i)\|_2^2$。使用 `sum` 使得梯度量级与 batch_size 和 output_dim 线性耦合。

**影响**：同样会导致 lambda_mas 的含义与标准实现不一致。如果独立调参，效果可能不受影响。

---

## 三、设计差异（非 Bug，但影响实验公平性）

### 3.1 训练时 Logit 掩码

对方在训练时对未见类别的 logits 设为 -1e9：

```python
# 2layer_mlp_study.py 第 174-178 行
if seen_class_mask is not None:
    masked_logits = logits.clone()
    masked_logits[:, ~seen_class_mask] = -1e9
    loss = F.cross_entropy(masked_logits, labels)
```

**影响**：这等价于在训练时提供了部分 task identity 信息。标准 CIL 协议在训练时**不应**做 logit 掩码。这会使得 CIL 准确率偏高，与标准 benchmark 不可比。

### 3.2 优化器与学习率

| | ANN | BioReg-CL | 标准做法 |
|--|-----|-----------|---------|
| 优化器 | Adam | SGD + momentum | SGD + momentum |
| 学习率 | 5e-5 | 0.1 | 0.1 |
| Scheduler | 无 | MultiStep [35,45] | MultiStep / Cosine |

对方使用 Adam + 低学习率，适合预提取特征场景但无法与端到端训练直接对比。

### 3.3 Bio-CS 动态切片

对方的一个**好的设计**：Bio-CS 作用于 Classifier 层时，只对**已见类别**的权重向量施加排斥力：

```python
if seen_class_mask is not None:
    classifier_weight = classifier_weight[seen_class_mask, :]
```

这避免了未训练维度的噪声污染。BioReg-CL 可以参考这个策略。

---

## 四、值得整合的设计

1. **分层正则化**：Hidden 用 EWC/MAS，Classifier 用 Bio-CS 的组合策略
2. **Bio-CS 动态切片**：只对已见类别施加 Bio-CS
3. **网络容量实验**：不同 hidden_dim 下 Bio-CS 效果的非线性关系
4. **余弦分类器**：L2 归一化 + 温度缩放，可能对 CIL 有帮助
5. **4层 MLP 架构**：对比不同深度下 Bio-CS 的效果

---

## 五、下一步整合计划

1. 在 BioReg-CL 的 `methods/bioreg.py` 中增加分层正则化配置选项
2. 将 Bio-CS 的 Mexican Hat 函数作为独立模块，可插拔地与 EWC/SI/MAS 组合
3. 添加预提取特征 + MLP 的简化实验流程（用于快速消融）
4. 在标准 Split-CIFAR100 上修复 SI bug 后重新验证对方的关键结论

---

*本分析文档已纳入 `docs/` 目录，作为代码审查记录留存。*
