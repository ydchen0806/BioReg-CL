# 持续学习与生物启发正则化：系统调研与 ICLR 级实验设计

> 撰写时间：2026年4月  
> 目标会议：**ICLR 2027**（摘要与全文投稿窗口通常落在 **2026年9月中下旬**，以官方日程为准）  
> 关键词：持续学习、类增量学习、灾难性遗忘、权重/功能正则化、预训练模型、提示学习、互补学习系统、突触稳态、BCM、突触标记与捕获  

---

## 目录

1. [问题定义与评估协议](#1-问题定义与评估协议)  
2. [方法谱系：正则化、回放、架构与预训练范式](#2-方法谱系正则化回放架构与预训练范式)  
3. [已核实文献下的核心方法精读](#3-已核实文献下的核心方法精读)  
4. [神经科学基础：与“稳定性—可塑性”对应的可验证机制](#4-神经科学基础与稳定性可塑性对应的可验证机制)  
5. [生物启发持续学习：与本文献集对齐的进展](#5-生物启发持续学习与本文献集对齐的进展)  
6. [可复现实验设定：任务构造、训练细节与数量级成本](#6-可复现实验设定任务构造训练细节与数量级成本)  
7. [ICLR Oral 水准实验方案：表格化假设—证据链](#7-iclr-oral-水准实验方案表格化假设证据链)  
8. [投稿与时间线（ICLR 2027）](#8-投稿与时间线iclr-2027)  
9. [参考文献（仅列入本文件已核实条目）](#9-参考文献仅列入本文件已核实条目)  

---

## 1. 问题定义与评估协议

### 1.1 灾难性遗忘的操作性定义

在序列任务 \(\mathcal{T}_1,\ldots,\mathcal{T}_T\) 上训练单一模型时，若对任务 \(t\) 的最优解要求参数 \(\theta\) 落在区域 \(\Theta_t^\star\)，而后续任务的梯度更新将 \(\theta\) 推离 \(\Theta_t^\star\)，则旧任务误差迅速上升，这一现象在人工神经网络中被称为**灾难性遗忘**。持续学习（Continual Learning, CL）研究的核心，是在不假设任务独立同分布、且往往禁止存储全部历史数据的前提下，显式控制参数轨迹，使表征与决策边界在时间上可累积而非相互覆盖。

### 1.2 三种增量设定与“难度梯度”

| 设定 | 测试时是否给定任务编号 | 输出空间 | 主要难点 |
|------|------------------------|----------|----------|
| **Task-Incremental（TIL）** | 是 | 当前任务类别子集 | 任务间干扰仍存在，但推理时搜索空间被缩小 |
| **Domain-Incremental（DIL）** | 否 | 固定标签集合，分布漂移 | 需抑制域偏移引起的表示漂移 |
| **Class-Incremental（CIL）** | 否 | **所有已见类别并集** | 分类器需可扩展；旧类无专属头；与任务边界模糊场景最接近 |

**CIL** 是当前视觉持续学习文献中最常报告、也最难的设定之一：测试样本不告知所属任务，模型必须在统一标签空间上判别。该设定下，仅依赖权重正则或输出蒸馏、而无回放或强先验（如大规模预训练）时，性能往往崩溃到接近随机猜测的区间——这一点将在第6节用具体骨干与优化超参量化。

### 1.3 稳定性—可塑性困境的形式化直觉

记 \(L_t(\theta)\) 为任务 \(t\) 的经验风险。**稳定性**要求 \(\theta\) 在完成 \(t\) 后仍使 \(L_{1:t-1}\) 维持低位；**可塑性**要求 \(\theta\) 能继续降低 \(L_t\)。二者冲突的本质是：高维参数空间中，多个任务的“好盆地”通常不相交；单任务梯度下降沿新任务方向移动时，几乎必然以投影分量形式破坏旧任务已对齐的权重子结构。神经科学中，多时间尺度可塑性、回路分工与全局稳态约束提供了并行而非串行“覆盖写入”的生物学解法，这为设计**具有机制对应关系**的正则项提供了约束空间，而非单纯的工程技巧堆砌。

---

## 2. 方法谱系：正则化、回放、架构与预训练范式

### 2.1 结构图（与本文献集对齐的锚点）

```
持续学习算法族
├── 正则化（Rehearsal-free，不存旧样本或仅隐式约束）
│   ├── 参数重要性加权：EWC (Kirkpatrick et al., PNAS 2017)
│   ├── 在线路径积分重要性：SI (Zenke et al., ICML 2017)
│   ├── 无标签敏感度重要性：MAS (Aljundi et al., ECCV 2018)
│   ├── 黎曼几何混合约束：R-Walk (Chaudhry et al., ECCV 2018)
│   └── 输出空间蒸馏：LwF (Li & Hoiem, IEEE TPAMI 2018)；多层池化蒸馏 PODNet (Douillard et al., ECCV 2020)
│
├── 回放 + 蒸馏（小缓冲区即可显著强于纯正则）
│   └── 代表性强基线：DER++ (Buzzega et al., NeurIPS 2020)；类增量原型与蒸馏 iCaRL (Rebuffi et al., CVPR 2017)
│
├── 预训练模型 + 参数高效适配（当前工程上最强路线之一）
│   ├── 提示：L2P (Wang et al., CVPR 2022)；DualPrompt (Wang et al., ECCV 2022)；CODA-Prompt (Smith et al., CVPR 2023)
│   ├── 随机投影线性探测思路：RanPAC (McDonnell et al., NeurIPS 2023)
│   └── 预训练模型下的类增量再审视：EASE (Zhou et al., CVPR 2024)
│
└── 生物启发、任务无关正则等活动约束路线
    ├── 活动正则、无显式任务边界：Lässig et al., Biol. Cybern. 2023
    ├── 皮层—海马混合回路：CH-HNN (Shi et al., Nat. Commun. 2025)
    └── 睡眠样重放与遗忘：González et al., eLife 2020
```

### 2.2 能力边界（基于第6节将给出的具体数量）

- **纯正则化**在 **CIL + 从头训练** 上常表现为“可用但不强”：在 Split-CIFAR100 上，EWC（Online）、SI、LwF 等可跌至个位数平均准确率，而带小缓冲的 DER++ 可达约 30%–50% 区间（缓冲区规模 2000、ResNet-32 设定下）。  
- **预训练视觉 Transformer** 将表征几何预先对齐到可线性分割的流形，使 **L2P、EASE** 等在相同 CIL 协议下获得量级提升。  
- **生物启发**路线若仅替换损失项而缺乏与数据流、任务边界假设一致的机制（例如无回放时的全局稳态），则必须在**机制—指标**上同时自洽，否则难以与强工程基线同台论证。

---

## 3. 已核实文献下的核心方法精读

本节仅展开用户提供的已核实文献；不引入未列出的方法作为“事实性陈述”。

### 3.1 EWC：弹性权重巩固（Elastic Weight Consolidation）

**文献**：Kirkpatrick, J. et al. “Overcoming catastrophic forgetting in neural networks.” *Proceedings of the National Academy of Sciences*, 114(13):3521–3526, 2017. DOI:10.1073/pnas.1611835114。

**机制**：在完成任务 \(A\) 后，估计参数 \(\theta^\star_A\) 处对任务 \(A\) 的 Fisher 信息（实践中常用对角近似 \(F_i\)），在新任务损失 \(L_B\) 上增加二次惩罚 \(\frac{\lambda}{2}\sum_i F_i(\theta_i-\theta^\star_{A,i})^2\)，使对旧任务似然曲率高的方向更难移动。

**可检验推论**：  
- 任务数增多时，\(F\) 的存储与合并策略成为瓶颈；Online EWC 等变体在工程上常用，但**不在本文件已核实列表内**，故不展开为独立引用条目。  
- 在 **CIL** 中，Fisher 在“当前任务头”与共享骨干之间耦合方式会影响估计有效性；对角近似丢失参数共曲率，导致惩罚方向与真实遗忘方向错位。

### 3.2 SI：突触智能（Synaptic Intelligence）

**文献**：Zenke, F., Poole, B., Ganguli, S. “Continual Learning Through Synaptic Intelligence.” *ICML 2017*, PMLR 第70卷，3987–3995页。

**机制**：训练轨迹上累积每个参数对损失下降的贡献 \(\omega_i\)（通过 \(\theta_i\) 的变化与梯度乘积近似路径积分），将 \(\omega_i\) 解释为“突触重要性”，在新任务中对大幅改写高重要性参数施加惩罚。

**与 EWC 的互补**：SI 不依赖 Fisher，可在无显式概率模型假设下运行；其对超参数（阻尼、归一化）敏感，但在 **Permuted MNIST** 等全共享头设定中常与 EWC 同属强正则基线。

### 3.3 MAS：记忆感知突触（Memory Aware Synapses）

**文献**：Aljundi, R., Babiloni, F., Elhoseiny, M., Rohrbach, M., Tuytelaars, T. “Memory Aware Synapses: Learning what (not) to forget.” *ECCV 2018*, 144–161页。DOI:10.1007/978-3-030-01219-9_9。

**机制**：对网络输出（可基于无标签数据）关于参数的微扰敏感度进行估计，构造重要性权重；强调在**缺乏标签**时仍可估计“哪些参数对输出函数形态关键”。

**适用场景**：域增量、无监督信号可得的流式设定；与 EWC/SI 并列构成“无回放三剑客”。

### 3.4 LwF：不遗忘学习（Learning without Forgetting）

**文献**：Li, Z. & Hoiem, D. “Learning without forgetting.” *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 40(12):2935–2947, 2018。

**机制**：在新任务数据上，除新任务损失外，用温度缩放 KL 散度约束当前网络对旧任务输出的软预测接近冻结教师网络，从**功能空间**限制漂移。

**CIL 弱点**：旧类在无样本条件下，软目标来自旧模型对“新任务图像”的预测，分布偏移大时教师信号噪声高；因此 LwF 在强 CIL 基准上常与权重正则方法一样受限。

### 3.5 iCaRL：增量分类器与表征学习

**文献**：Rebuffi, S.-A., Kolesnikov, A., Sperl, G., Lampert, C.H. “iCaRL: Incremental classifier and representation learning.” *CVPR 2017*, 2001–2010页。

**机制**： exemplar 记忆库 + 最近类均值分类 + 蒸馏，使旧类在无专属训练流时仍可通过原型与 logits 约束维持。iCaRL 属于**回放+蒸馏**族，是论证“小缓冲区带来的质变”的历史参照。

### 3.6 DER++：广义持续学习的强简单基线

**文献**：Buzzega, P., Boschini, M., Porrello, A., Abati, D., Calderara, S. “Dark experience for general continual learning: a strong, simple baseline.” *NeurIPS 2020*, 第33卷，15920–15930页。

**机制**：在经验回放基础上引入额外 logits 蒸馏项（“dark experience”），对批量内非当前任务子集仍施加一致正则；实现简单但在多设定上稳定超过早期回放变体。

**定位**：在 CIL 实验中，DER++ 常作为“**公平对比下回放族代表**”，用于证明：若方法声称超越纯正则，应说明与 DER++ 的差距来自机制还是来自缓冲区。

### 3.7 PODNet：小任务增量的池化输出蒸馏

**文献**：Douillard, A., Cord, M., Ollion, C., Robert, T., Valle, E. “PODNet: Pooled outputs distillation for small-tasks incremental learning.” *ECCV 2020*, 86–102页。

**机制**：不仅在最终 logits 上蒸馏，还在中间层对池化后的通道统计进行对齐，缓解深层特征漂移；属于**功能正则**向“多层对齐”扩展的代表。

### 3.8 L2P / DualPrompt / CODA-Prompt：预训练 ViT 上的提示持续学习

**文献**：  
- L2P：Wang, Z. et al. “Learning to prompt for continual learning.” *CVPR 2022*, 139–149页。  
- DualPrompt：Wang, Z. et al. “DualPrompt: Complementary prompting for rehearsal-free continual learning.” *ECCV 2022*, 631–648页。  
- CODA-Prompt：Smith, J. et al. “CODA-Prompt: COntinual Decomposed Attention-based Prompting for Rehearsal-Free Continual Learning.” *CVPR 2023*, 11909–11919页。

**共同结构**：冻结或弱更新主干，将任务特异信息注入可学习提示 token，使优化集中在低维子空间；在 **PTM 设定**下，提示方法往往显著优于从头训练下的纯正则。

### 3.9 RanPAC 与 EASE：预训练时代的两条强路线

**RanPAC**：McDonnell, M. et al. “RanPAC: Random projections and pre-trained models for continual learning.” *NeurIPS 2023*。强调随机投影与预训练特征结合带来的类增量可分性。  

**EASE**：Zhou, D.W. et al. “Revisiting class-incremental learning with pre-trained models.” *CVPR 2024*。在“可泛化、可适配”分析框架下重构 PTM-CIL 实践，是本文件 PTM 主表（第7节表2）必须对齐的强基线。

### 3.10 R-Walk：黎曼行走

**文献**：Chaudhry, A. et al. “Riemannian walk for incremental learning.” *ECCV 2018*。

**机制**：将参数更新视为在黎曼流形上的行走，结合曲率与路径信息调节巩固强度，是对 EWC/SI 思路的几何化扩展。

---

## 4. 神经科学基础：与“稳定性—可塑性”对应的可验证机制

本节要求：**深入到突触与分子时间尺度**，并与第3节算法语言建立可对照的映射（映射是概念性的，不构成对某篇机器学习论文的生物学背书）。

### 4.1 BCM 理论与滑动修饰阈值 \(\theta_M\)

**原始理论文献**：Bienenstock, E.L., Cooper, L.N., Munro, P.W. “Theory for the development of neuron selectivity: orientation specificity and binocular interaction in visual cortex.” *Journal of Neuroscience*, 1982（经典 BCM 规则提出刊物）。

**核心数学直觉（现象层）**：突触可塑性方向不仅取决于前—后突触活动乘积，还取决于突触后活动 \(y\) 相对**动态阈值** \(\theta_M\) 的位置：  
- 当 \(y < \theta_M\) 时，净效应偏向**长时程抑制（LTD）**；  
- 当 \(y > \theta_M\) 时，净效应偏向**长时程增强（LTP）**。  
阈值 \(\theta_M\) 不是常数，而是突触后神经元活动时间历史的函数（常建模为 \(\theta_M \propto \mathbb{E}[y^p]\)，\(p>1\)），从而**高平均活动抬高阈值**，防止 Hebbian 正反馈无限增长。

**与持续学习的概念对应**：  
- “何时允许大幅更新”可由 \(\theta_M\) 类比为**元可塑性门控**：对历史贡献高、应巩固的维度提高修改门槛。  
- BCM 强调**非线性**与**历史依赖**，提示线性二次惩罚（纯 EWC）可能缺少“活动依赖切换”。

### 4.2 突触标记与捕获（Synaptic Tagging and Capture, STC）

**关键实验综述级文献**：Frey, U., Morris, R.G.M. “Synaptic tagging and long-term potentiation.” *Nature*, 1997（STC 概念奠基性工作之一）。

**机制分解**：  
1. **强强直刺激**诱发 LTP 时，被激活突触局部产生短暂“**突触标记（synaptic tag）**”，寿命约数十分钟至更长（依赖于实验协议）。  
2. 同时，胞体—树突区域启动**蛋白质合成**，产生**可塑性相关蛋白（PRPs）**并广泛扩散。  
3. **仅有标记而无强突触**的位点，若处于可捕获窗口，可**借用** PRPs，实现**突触特异**的晚期巩固；弱刺激单独不足以诱发 PRPs，但在标记存在时可“捕获”资源。

**对 CL 的启示**：  
- 巩固不是全局均匀写入，而是“**局部资格 + 全局资源**”的耦合；算法上对应“哪些参数最近对误差下降有贡献（tag）”与“全局正则预算（PRP）”的交互。  
- STC 解释为何**短暂事件**可触发**长时记忆**：晚期阶段依赖转录/翻译，与下面 4.5 的蛋白合成依赖性 LTP 相连。

### 4.3 CaMKII：自磷酸化开关与频率—幅度响应

**Ca\(^{2+}\)/钙调蛋白依赖性蛋白激酶 II（CaMKII）** 在海马与皮层 LTP 中占据枢纽位置。其**自磷酸化（Thr286 等位点）**可在钙脉冲结束后维持激酶部分活性，形成**分子层面的短记忆**，从而将高频突触前输入模式转化为更长时程的下游磷酸化级联。  

**频率—响应角度**：低频或配对不佳的刺激更易偏向 LTD 通路；高频 burst 触发 CaMKII 持续激活，促进 AMPA 受体插入与突触增强。CaMKII 因此充当**突触“频率检测器”与门控开关**的候选分子之一，将“输入时间结构”映射到可塑性方向。

**对 CL 的映射（概念层）**：优化器若仅以 minibatch 梯度瞬时方向更新，缺乏跨批次的“激酶式积分”，则难以区分**应巩固的偶发强信号**与**应忽略的噪声扰动**；这与 SI 的路径积分思想在**抽象层级**上存在类比，但生物学细节远更复杂。

### 4.4 互补学习系统（Complementary Learning Systems, CLS）

**文献**：McClelland, J.L., McNaughton, B.L., O’Reilly, R.C. “Why there are complementary learning systems in the hippocampus and neocortex: insights from the successes and failures of connectionist models of learning and memory.” *Psychological Review*, 1995（CLS 框架经典表述）。

**结构分工**：  
- **海马**：快速学习新偶发事件，支持模式分离与短期绑定；  
- **新皮层**：慢速学习，提取统计结构，支持泛化与知识整合。  

**交互**：海马回放（见 4.6 与 González et al., eLife 2020 的讨论线索）为新皮层提供离线训练分布，避免在线梯度“覆盖”结构化知识。

**对 CL 的直接寓意**：单一网络同时承担“快适配与慢巩固”会放大遗忘；**双系统**（或快慢参数分裂）在工程上对应：低秩适配器快速学习、主干慢更新，或外部记忆 + 内部蒸馏。

### 4.5 蛋白合成依赖性巩固：cAMP–PKA–MAPK–CREB 轴与晚期 LTP

**早期—晚期 LTP 分界**：早期 LTP 主要依赖已有蛋白的翻译后修饰与受体转运；**晚期 LTP** 需要**全新基因转录与蛋白合成**，否则增强在数小时后衰减。

**通路骨架**：突触激活 → cAMP 升高 → PKA 激活 → MAPK/ERK 级联 → **CREB 磷酸化** → 即早基因与效应基因表达 → 突触结构重塑。  

**与 STC 的衔接**：PRPs 的一部分即上述转录翻译产物；**标记**决定哪些突触位点优先利用新合成资源。

**对 CL 的映射**：若将“任务完成事件”视为强刺激，则“晚期巩固”对应**在任务切换点触发慢变量更新**（如 EMA teacher、二阶统计、或低学习率外环），而非每一步都等价对待。

### 4.6 突触稳态假说（Synaptic Homeostasis Hypothesis, SHY）

**文献线索**：Tononi, G., Cirelli, C. 关于“睡眠与突触稳态”的系列工作（例如 *Nature Reviews Neuroscience* 等刊物上的理论阐述；2003/2006 年前后形成明确假说表述——本文件将其作为**假说名与作者对**引用，不展开未逐条核对的页码）。

**核心陈述**：  
- **清醒学习**阶段：净效应偏向突触强度总体增强（局部可塑性占优）。  
- **睡眠**阶段：通过**整体下调**突触权重（downscaling）恢复神经元放电稳态与能量/信息容量约束，同时**相对强者留存**的结构化模式可被选择性保护。

**与 González et al., eLife 2020 的接口**：睡眠样重放/离线相位为“相对强弱突触的竞争与再平衡”提供时间窗口；人工系统中，**无监督重放 + 活动正则**可类比该窗口。

---

## 5. 生物启发持续学习：与本文献集对齐的进展

### 5.1 任务无关活动正则（Bio-inspired, task-free）

**文献**：Lässig, F., Vilimelis Aceituno, P., Sorbaro, M., Grewe, B.F. “Bio-inspired, task-free continual learning through activity regularization.” *Biological Cybernetics*, 117:345–361, 2023。

**要点**：不显式依赖任务标签边界，通过对神经元活动分布施加正则，使网络在流式输入下维持可塑性与稳定性平衡。该路线与 BCM/稳态的“活动依赖”叙事一致，适合作为**无显式任务 ID** 场景的对照。

### 5.2 皮层—海马混合网络 CH-HNN

**文献**：Shi, Q. et al. “Hybrid neural networks for continual learning inspired by corticohippocampal circuits.” *Nature Communications*, 16:1272, 2025. DOI:10.1038/s41467-025-56405-9。

**要点**：用 ANN 承担规律性提取，用 SNN 侧承担任务特异记忆与回放相关动力学，显式映射 CLS 分流思想；是“**回路级仿生**”而非单一损失项。

### 5.3 睡眠能否保护记忆免受灾难性遗忘

**文献**：González, O.C. et al. “Can sleep protect memories from catastrophic forgetting?” *eLife*, 9:e51005, 2020。

**要点**：用睡眠启发的离线阶段调制突触可塑性，实证显示可缓解人工网络中的灾难性遗忘；为 SHY 与回放机制的计算模型提供实验锚点。

### 5.4 小结：机制—算法—指标的三点对齐清单

| 神经机制 | 关键变量 | 可监控的 ML 指标/探针 |
|----------|----------|------------------------|
| BCM \(\theta_M\) | 活动历史、非线性阈值 | 层激活直方图、梯度范数比、任务切换前后激活偏移 |
| STC：标记 + PRPs | 局部资格、全局资源预算 | 参数重要性稀疏度、有效秩、惩罚项激活比例 |
| CaMKII 门控 | 高频/burst 型更新事件 | per-task 学习率Warmup、梯度尖峰检测 |
| CLS 双系统 | 快/慢时间常数分离 | 适配器范数 vs 主干范数、遗忘曲线形状 |
| CREB 晚期巩固 | 慢变量、外环更新 | EMA teacher 衰减、任务后额外 epoch |
| SHY | 全局缩放 vs 局部巩固 | 权重范数总量、睡眠相后的相对准确率恢复 |

---

## 6. 可复现实验设定：任务构造、训练细节与数量级成本

以下数值为本文件**强制采用的报告口径**；所有主结果须 **≥3 随机种子**，报告 **均值 ± 标准差**。

### 6.1 Permuted MNIST（任务协变量偏移）

- **网络**：MLP，**2 个隐藏层，每层 1000 单元**，激活 ReLU（或原文所用等价设定）。  
- **任务数**：**10** 个任务；每个任务对输入像素进行固定随机置换。  
- **训练轮数**：每任务 **1–10 epoch**（须在正文固定具体值；推荐报告 5 与 10 两条曲线以显示饱和）。  
- **优化器**：**Adam，学习率 \(10^{-4}\)**。  
- **文献对齐的性能量级（供内部 sanity check，非保证复现）**：EWC 约 **93%** 量级平均准确率；SI 约 **93.9%**；Naive fine-tuning 约 **51%**（灾难性遗忘显著）。

**GPU**：消费级单卡即可；分钟级到数十分钟级完成多种子。

### 6.2 Split-CIFAR100，类增量（CIL），**从头训练**

- **骨干**：**ResNet-32**。  
- **任务**：**10 任务 × 每任务 10 类**。  
- **训练**：每任务 **50 epoch**；**SGD，动量 0.9**，初始学习率 **0.1**，在 epoch **[35, 45]** 乘以 **0.1**；**batch size 64**。  
- **正则化-only 方法典型量级**（强调 CIL 难度）：  
  - **EWC（Online 口径实现）** 平均准确率约 **16%** 量级；  
  - **SI** 约 **6%**；  
  - **LwF** 约 **7%**；  
  上述数值说明：**无回放的经典正则在强 CIL 上可能接近失效**，论文叙述中不得弱化该事实。  
- **DER++**：**缓冲区 2000** 样本时，平均准确率常见 **30%–50%** 区间（随实现细节与是否 herding 略有浮动）。

**GPU 与时间**：单卡 **NVIDIA RTX 3090 或 A100**；**每个完整协议（10 任务、多种子）约 30 分钟量级**（以 Mammoth/PyCIL 类实现为参考数量级）。

### 6.3 Split-CIFAR100，**预训练模型（PTM）**设定

- **骨干**：**ViT-B/16**，预训练于 **ImageNet-21K**（具体权重需在实现中锁定，如 Google 官方 ViT 预训练检查点）。  
- **训练**：每任务 **5 epoch**；学习率 **\(2\times 10^{-3}\)**；**batch size 16**。  
- **方法量级**：**L2P** 平均准确率约 **83%**；**EASE** 可达 **90%+**（随提示长度、是否冻结主干、是否额外蒸馏而变）。

**GPU 与时间**：单卡 3090/A100；**ImageNet-R / 高分辨率 PTM 协议**上单次完整跑可至 **2–4 小时/种子**量级，应在论文中如实报告 wall-clock。

### 6.4 统计与报告规范

- **种子数**：**不少于 3**；推荐 5。  
- **报告**：所有主表主图必须 **mean ± std**；附带 **平均遗忘（Average Forgetting）** 与 **末任务准确率（Last Accuracy）**。  
- **公平性**：对比 DER++/iCaRL 时，**缓冲区大小、每任务 epoch、学习率调度**必须在表注中逐条对齐。

---

## 7. ICLR Oral 水准实验方案：表格化假设—证据链

 Oral 级别论文的判据之一是：**每个实验单元都能回答一个可证伪问题**，且结论可被表格直接支撑，而非散见于叙述。

### 表1：主结果（From-Scratch，CIL）

| 实验编号 | 数据集与协议 | 对比基线（须含） | 核心指标 | 若胜出/平局应证明的命题 |
|----------|--------------|------------------|----------|-------------------------|
| M1 | Split-CIFAR100，ResNet-32，§6.2 | Naive；EWC；SI；MAS；LwF；PODNet；iCaRL；DER++（buf=2000） | Last Acc、Avg Acc、AF | 在**不回避正则失效区间**的前提下，展示新机制相对 EWC/SI/LwF 的**显著增益**；若仍低于 DER++，需论证**无回放约束**下的帕累托改进 |
| M2 | Permuted MNIST，MLP 2×1000，§6.1 | Naive；EWC；SI | Avg Acc | 证明方法在**协变量漂移**下保持与 EWC/SI 可比或更优的稳定性 |
| M3 | Split-TinyImageNet（可选扩展） | 同 M1 子集 | Last Acc、AF | 证明非 CIFAR 特化；尺度增大时遗忘曲线仍受控 |

**表1 结论写法约束**：不得用“整体更好”模糊概括；应写清 **在哪个指标、哪个缓冲区预算、哪个骨干** 上成立。

---

### 表2：主结果（PTM，CIL）

| 实验编号 | 数据集与协议 | 对比基线（须含） | 核心指标 | 命题 |
|----------|--------------|------------------|----------|------|
| P1 | Split-CIFAR100，ViT-B/16-IN21K，§6.3 | L2P；DualPrompt；CODA-Prompt；RanPAC；EASE | Last Acc、AF、训练墙钟时间 | 证明在**强先验**下新方法仍带来**可测量边际**（准确率或遗忘或效率之一） |
| P2 | ImageNet-R 增量（B0-Inc20 或等价 10×20） | 同 P1 子集 | Last Acc、AF | 证明高分辨率、细粒度子类上机制仍成立 |
| P3 | 跨域 5-Dataset（若资源允许） | P1 子集 + DER++（小缓冲） | 域漂移下的 AF | 证明不仅适配单一数据集分割 |

**表2 特别强调**：PTM 设定必须锁定**预训练权重来源**与**是否冻结 patch embedding**，否则 Oral 审稿人会直接质疑可复现性。

---

### 表3：消融研究（Ablation）

| 消融 ID | 移除/替换的组件 | 对照行 | 观测指标 | 期望结论 |
|---------|------------------|--------|----------|----------|
| A1 | 去掉“活动/重要性门控”模块 | 完整模型 | Last Acc、AF | 证明门控对 CIL 不可或缺 |
| A2 | 用纯 EWC 二次惩罚替换提议的正则 | 完整模型 | Last Acc、AF | 证明不仅是“又一个 Fisher 惩罚” |
| A3 | 去掉慢变量外环（若有） | 完整模型 | AF、训练曲线 | 证明晚期巩固对应实验假设 |
| A4 | 双系统拆分（快/慢）互换角色 | 完整模型 | Last Acc | 证明 CLS 式分工方向正确 |
| A5 | 仅保留蒸馏或仅保留正则 | 完整模型 | Last Acc、AF | 证明多机制耦合非冗余 |

---

### 表4：超参数敏感性

| 扫描维度 | 取值网格 | 固定其余变量 | 报告方式 | 结论类型 |
|----------|----------|----------------|----------|----------|
| 全局正则强度 \(\lambda\) | \(\{10^{-3},10^{-2},10^{-1},1,10\}\) | 数据与骨干按 M1 | 热力图（\(\lambda\) × 方法变体） | 展示可用平台区，而非单点调参中奖 |
| 每任务 epoch | \(\{10,30,50\}\) | 学习率调度按比例缩放 | Last Acc ± std | 证明样本效率 |
| 优化器动量 / weight decay | SGD：\(\{0,0.9\}\)×\(\{0,5\times10^{-4}\}\) | 同上 | AF | 证明非偶然匹配 Adam/SGD |
| PTM：学习率 | \(\{1e{-3},2e{-3},5e{-3}\}\) | 冻结策略固定 | Last Acc | 证明鲁棒平台 |
| 缓冲区（若混合方法） | \(\{0,500,2000,5000\}\) | DER++ 实现固定 | Last Acc | 刻画**数据预算—性能**曲线 |

---

### 图注与设计规范（Figure Plan）

| 图 ID | 类型 | 内容 | 读取方式 |
|-------|------|------|----------|
| F1 | **遗忘动态热力图** | 横轴训练阶段，纵轴历史任务 ID，色块为准确率 | 一眼识别“对角强、非对角是否均匀崩塌” |
| F2 | **t-SNE / UMAP** | 每类原型特征在任务推进中的轨迹 | 检验类簇是否分裂、是否出现语义混淆 |
| F3 | **损失地貌（1D/2D plot）** | 沿主遗忘方向与随机方向切片 | 论证正则项是否抬高旧任务盆地 |
| F4 | **重要性分布** | 层间直方图 / 稀疏度 | 对照 EWC/SI/MAS 的差异形状 |
| F5 | **计算开销条带图** | 每 epoch 墙钟时间、峰值显存、FLOPs 估计 | 与 Oral 强基线公平对比“性能—成本” |

---

### 计算成本对比表（纳入正文或附录）

| 方法 | 额外存储（相对裸训练） | 每步额外计算 | 备注 |
|------|------------------------|--------------|------|
| EWC | 对角 Fisher 与锚点 \(\theta^\star\) | 需二阶或对数似然梯度近似 | 任务数多时合并策略关键 |
| SI | 在线累积 \(\omega\) | 低开销 | 与实现质量强相关 |
| MAS | 输出敏感度采样 | 需额外前向 | 可无标签 |
| LwF | 冻结教师 | 双前向 | 教师—学生分布偏移影响大 |
| iCaRL | exemplar | 回放训练 | 小缓冲即可显著增益 |
| DER++ | 缓冲区 + 蒸馏项 | 中 | CIL 强基线 |
| L2P / DualPrompt / CODA | 提示参数 | 低—中 | 依赖 PTM |
| RanPAC | 随机投影矩阵 | 低—中 | 与特征维数相关 |
| EASE | 依实现而定 | 中 | 需对齐官方训练配方 |

---

## 8. 投稿与时间线（ICLR 2027）

### 8.1 里程碑（以 **2026年9月** 为投稿月）

| 时间段 | 交付物 | 质量门槛 |
|--------|--------|----------|
| **2026年4–5月** | 核心方法实现 + §6.1–6.3 全部基线复现 | 复现误差须在表注解释；不得仅报单种子 |
| **2026年6月** | 表1–2 全量填满 + 初步 F1–F3 | 每个数字有脚本哈希与配置 YAML |
| **2026年7月** | 表3–4 + 计算成本表 + 附录证明稿 | 消融链条闭环；敏感性非形式主义 |
| **2026年8月** | 全文叙事压缩为“机制—实验—局限”三段论 | 主动讨论 **PTM 先验 vs 机制贡献** |
| **2026年9月上中旬** | 内部反方评审（找非合作者） | 模拟 Oral 质询：CIL 下限、缓冲区公平性 |
| **2026年9月中下旬** | 提交 ICLR 2027 | 以 OpenReview 官方日期为准 |

### 8.2 同时需写进“局限段落”的硬事实

- **From-scratch CIL** 上，纯正则可能个位数准确率；若论文主结果仅建立在 PTM 上，必须在摘要中**一句点明**以避免误导。  
- **DER++** 在合理缓冲区下往往强于无回放方法；若回避对比，将被视为选择性报告。  
- **ImageNet-R 长时训练**成本显著高于 CIFAR；须在 rebuttal 预留预算。

---

## 9. 参考文献（仅列入本文件已核实条目）

1. Kirkpatrick, J. et al. “Overcoming catastrophic forgetting in neural networks.” *Proceedings of the National Academy of Sciences*, 114(13):3521–3526, 2017. DOI:10.1073/pnas.1611835114。  
2. Zenke, F., Poole, B., Ganguli, S. “Continual Learning Through Synaptic Intelligence.” *International Conference on Machine Learning (ICML)*, PMLR 第70卷，3987–3995页，2017。  
3. Aljundi, R., Babiloni, F., Elhoseiny, M., Rohrbach, M., Tuytelaars, T. “Memory Aware Synapses: Learning what (not) to forget.” *European Conference on Computer Vision (ECCV)*, 144–161页，2018. DOI:10.1007/978-3-030-01219-9_9。  
4. Li, Z., Hoiem, D. “Learning without forgetting.” *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 40(12):2935–2947, 2018。  
5. Rebuffi, S.-A., Kolesnikov, A., Sperl, G., Lampert, C.H. “iCaRL: Incremental classifier and representation learning.” *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2001–2010页，2017。  
6. Buzzega, P., Boschini, M., Porrello, A., Abati, D., Calderara, S. “Dark experience for general continual learning: a strong, simple baseline.” *Advances in Neural Information Processing Systems (NeurIPS)*, 第33卷，15920–15930页，2020。  
7. Douillard, A., Cord, M., Ollion, C., Robert, T., Valle, E. “PODNet: Pooled outputs distillation for small-tasks incremental learning.” *ECCV*, 86–102页，2020。  
8. Wang, Z. et al. “Learning to prompt for continual learning.” *CVPR*, 139–149页，2022。  
9. Wang, Z. et al. “DualPrompt: Complementary prompting for rehearsal-free continual learning.” *ECCV*, 631–648页，2022。  
10. Smith, J. et al. “CODA-Prompt: COntinual Decomposed Attention-based Prompting for Rehearsal-Free Continual Learning.” *CVPR*, 11909–11919页，2023。  
11. Lässig, F., Vilimelis Aceituno, P., Sorbaro, M., Grewe, B.F. “Bio-inspired, task-free continual learning through activity regularization.” *Biological Cybernetics*, 117:345–361, 2023。  
12. Shi, Q. et al. “Hybrid neural networks for continual learning inspired by corticohippocampal circuits.” *Nature Communications*, 16:1272, 2025. DOI:10.1038/s41467-025-56405-9。  
13. González, O.C. et al. “Can sleep protect memories from catastrophic forgetting?” *eLife*, 9:e51005, 2020。  
14. Chaudhry, A. et al. “Riemannian walk for incremental learning.” *ECCV*, 2018。  
15. McDonnell, M. et al. “RanPAC: Random projections and pre-trained models for continual learning.” *NeurIPS*, 2023。  
16. Zhou, D.W. et al. “Revisiting class-incremental learning with pre-trained models.” *CVPR*, 2024。  

**神经科学经典（本文件第4节机制引用，独立于上表 ML 文献编号）**  

A. Bienenstock, E.L., Cooper, L.N., Munro, P.W. “Theory for the development of neuron selectivity: orientation specificity and binocular interaction in visual cortex.” *Journal of Neuroscience*, 1982。  
B. Frey, U., Morris, R.G.M. “Synaptic tagging and long-term potentiation.” *Nature*, 1997。  
C. McClelland, J.L., McNaughton, B.L., O’Reilly, R.C. “Why there are complementary learning systems in the hippocampus and neocortex: insights from the successes and failures of connectionist models of learning and memory.” *Psychological Review*, 1995。  
D. Tononi, G., Cirelli, C. 睡眠与突触稳态相关理论阐述（SHY；2003/2006 以来系列论文）。  

---

**文档结束。**
