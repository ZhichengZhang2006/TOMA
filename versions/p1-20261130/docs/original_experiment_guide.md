# DUO-Task：面向水下目标感知的轻量化任务适配模型

版本：2026-11-26  
基础模型：Multiband-UIE / ORM-UIE V2  
主任务：DUO 水下目标检测  
原则：不再以人眼增强质量作为主要优化目标；保留原模型约 0.115M 参数的轻量前端，将其改造成检测任务驱动的输入适配器。

## 0. 数据准备：目前只需要 DUO

**第一阶段不要求额外下载其他数据集。**需要本地 DUO 原始图像和边界框标注。DUO 通常包含 7,782 张图像、74,515 个实例、4 类目标：holothurian、echinus、scallop、starfish；常见公开划分为 6,671 train / 1,111 test。类别分布不均衡，echinus 约 50,156 个，scallop 约 1,924 个。以你手头压缩包的实际标注与 split 文件为准，不要覆盖或重排官方 test。

建议目录（COCO JSON 或 YOLO TXT 均可，先检查实际格式）：

```text
DUO/
  images/
    train/  ...
    test/   ...
  annotations/
    instances_train.json   # 若为 COCO
    instances_test.json
  labels/                  # 若为 YOLO，则每张图对应 txt
  splits/                  # 若有官方划分清单，保留
```

若数据仅提供 train/test：从 6,671 张 train 中按图像来源/近重复组划分 train/val（建议 90/10）；官方 1,111 test 完全封存。若压缩包有官方 val，则直接使用。DUO 已经去除部分近重复图像，但仍建议对文件名、感知哈希和相邻帧做检查，避免同一场景近重复图像跨 train/val/test。

**DUO 能支持：**四类目标检测、不同尺度目标 AP、类别不平衡、合成水下退化鲁棒性、DUO 内部伪域泛化。  
**DUO 不能单独支持：**真实跨数据集泛化、跨海域泛化的强结论、关键点定位/匹配（没有关键点标注）、视频跟踪（没有可用时序身份标注）。后续论文若要声称这些能力，需要再引入 RUOD/URPC/UODD、真实视频或关键点数据；当前阶段不需要。

建议先确认标注类别顺序，并统一为：`0 holothurian, 1 echinus, 2 scallop, 3 starfish`。若本地类别顺序不同，必须在数据加载时映射，不要只改 names。

## 1. 研究定位与三个创新点

研究主题建议定为：**Task-Oriented Underwater Visual Perception with Lightweight Object-Aware Multiband Adaptation**。

核心问题：水下图像中，背景散射、颜色偏移和弱纹理会改变检测特征；传统增强以像素/视觉质量为目标，可能增强背景噪声、改变目标边界。我们要让轻量多频带模块直接服务于检测损失与目标区域，而不是追求人眼观感。

### 创新点一：检测任务驱动的多频带输入适配器（Task-Driven Multiband Adapter, TDMA）

**保留现有 Multiband-UIE 的 PixelUnshuffle(4)、轻量卷积主干、低分辨率系数预测、颜色残差和 2/4/8 尺度频带思想。**但移除对清晰参考图的依赖，将前端输出作为 detector 的可学习输入适配：

\[
Z=G(I)\odot I+O(I),\qquad
Y=Z+\sum_{k=1}^{3}q_k\odot A_k(I)B_k(Z).
\]

其中 G/O 是有界的颜色/亮度校正，A_k 是逐位置 RGB 跨通道频带校正矩阵，q_k 是任务区域路由图。训练时由检测分类、框回归损失反向指导适配器；不使用 PSNR/SSIM 作为主优化目标。增加轻量残差幅度正则，避免模型生成检测器捷径纹理。

**与既有工作的区别：**不是独立的 image enhancement preprocessor，也不引入大型 transformer/Mamba。它是可插拔、低参数、由 detector loss 端到端训练的输入端任务适配器。必须与原模型、普通颜色校正、无任务监督增强做严格对照。

### 创新点二：框监督的前景—频率协同路由（Box-Supervised Foreground-Frequency Routing, BFFR）

DUO 中目标通常较小，且 scallop 等类别样本少。模型预测一张低成本空间路由图 q(x,y)，训练时使用 GT box 生成高斯中心/软框区域目标；q 控制不同频带的修正幅度：

\[
\tilde B_k=B_k+q_k(x,y)\,\Delta B_k.
\]

路由不是直接屏蔽背景，而是**只控制新增修正量**，原始观测仍然保留，避免目标漏检时被硬门控抹除。训练中对小目标使用尺度相关高斯半径，对稀有类别使用有效样本数/平方根频率权重。推理阶段只使用网络预测的 q，不需要 GT 框。

借鉴 CVPR 2026 FALCON-SFOD 的 object-focused feature regularization、PaQ-DETR 的 quality-aware supervision，但不使用 OV-SAM、CLIP 或 DETR query bank。与它们的区别在于：以 DUO 的 bbox 监督产生廉价路由图，并把路由直接作用于原有 RGB 多频带校正系数；重点验证对 small-object AP、背景误检和定位质量的影响。

### 创新点三：单源 DUO 的反事实水下域一致性训练（Counterfactual Underwater Domain Consistency, CUDC）

只使用 DUO 的有标签图像，生成同一场景的弱/强水下外观视图：通道相关衰减、空间缓变 veiling light、轻度散射模糊、gamma/照明变化、噪声。两视图不做几何变换，保证 GT box 坐标一致。用相同 detector 对两视图预测，加入：

1. GT box 内的多尺度特征一致性；
2. 置信度筛选后的类别分布一致性；
3. 匹配框的 IoU/中心偏移一致性；
4. 保留原始标注监督，避免一致性把错误预测互相强化。

可借鉴 AAAI 2026 Single-Domain Generalized Object Detection 的渐进特征扰动思想，以及 ICML 2026 DCR 的语义一致性与反事实扰动思路；不迁移其 LSTM/liquid ODE、对抗域判别器或复杂闭环。我们的改造是水下光学因素可控、GT box 锚定、双视图检测输出一致性，且增强器/适配器不增加部署时的第二分支。

**边界：**单一 DUO 只能验证 DUO 内部的合成退化鲁棒性和伪域留出，不足以证明真实跨数据集泛化。论文中应称 single-source robustness / synthetic-domain generalization，除非补充真实外部数据。

## 2. 2026 顶会工作研读与迁移边界

| 论文 | 2026 venue | 可借鉴点 | 本方案不照搬的部分 |
|---|---|---|---|
| DA-Mamba: Domain-Aware SSM for Domain Adaptive Object Detection | CVPR 2026 | 图像级全局上下文与目标级局部上下文互补；域适配要看前景区域 | 不增加 Mamba/SSM 双分支、CLIP prototype、源-目标对抗域判别器；DUO 单数据集没有真实 source-target 对 |
| PaQ-DETR: Pattern and Quality-Aware Dynamic Queries | CVPR 2026 | 质量感知正样本分配、定位与分类置信度共同决定监督质量 | 不引入 query bank / DETR decoder；只把 quality-aware 原则用于小目标辅助监督或 assigner ablation |
| FALCON-SFOD: Foundation Priors Enhance Object Focus | CVPR 2026 | 适配时要先让特征聚焦前景，抑制背景高置信激活 | 不依赖 OV-SAM mask 或大型 foundation model；以 DUO box 监督学习轻量路由图 |
| HSA-DINO: Parameter-Efficient Semantic Augmentation for OVOD | CVPR 2026 | 参数高效的任务适配与局部语义提示 | DUO 是固定四类闭集，不需要 VLM/text encoder/open-vocabulary pipeline |
| Once for All / DoSL | CVPR 2026 Findings | style perturbation + domain-invariant representation 的端到端训练 | 不使用语言域 prompt/大模型；用物理可解释的水下风格扰动与 box-conditioned consistency |
| SCoA: Style-Conditioned Adaptation | ICML 2026 | 单源域中保留不同 style 模式，并按样本条件化适配 | 不用 VFM token bank；将 style code 压缩为低维退化描述，调节原轻量适配器 |
| DCR: Domain Adaptive Object Detection via Dynamic Causal Refinement | ICML 2026 | 用语义一致性筛掉域扰动中的伪相关因素 | 不照搬完整因果闭环；以同图双视图检测一致性、GT box 特征锚定实现 |
| Liquid Temporal Feature Evolution for Single-Domain Generalized OD | AAAI 2026 | 从单源数据构造渐进退化路径，而非只做一次随机颜色抖动 | 不加 LSTM/liquid ODE；用两视图、可控退化强度 curriculum |
| WaterGen | ECCV 2026 | 场景内容与水介质条件分离，支持可控合成水下外观 | 不训练 diffusion generator；先用可控轻量 renderer 对 DUO 做数据增强 |

ICCV 是奇数年举办的会议，2026 年没有 ICCV 主会论文集；NeurIPS 2026 截至本方案日期尚未形成可核验的正式 proceedings 条目，因此不把未正式发表的预印本冒充已发表顶会成果。ECCV 2026 的 WaterGen 可作为场景/介质解耦数据生成的参考。文献检索截止 2026-11-26。

## 3. 模型结构与部署预算

```mermaid
flowchart TD
    I[DUO RGB image] --> A[TDMA: existing 0.115M compact backbone]
    A --> C[bounded color gain / offset]
    A --> R[2/4/8 multiband residual coefficients]
    A --> Q[foreground-frequency routing map]
    C --> Z[task-adapted RGB]
    R --> F[multiband correction]
    Q --> F
    Z --> Y[adapted image Y]
    F --> Y
    Y --> D[YOLO11n detector]
    D --> P3[P3/P4/P5 features and predictions]
    P3 --> L[box/class detection loss]
    Q --> LQ[box heatmap supervision]
    V[second optical view of same DUO image] --> A2[shared TDMA]
    A2 --> D2[shared detector]
    D2 --> LC[box-region feature + prediction consistency]
    L --> T[total training loss]
    LQ --> T
    LC --> T
```

建议 detector 主基线使用 YOLO11n（或你已有的同一版本 YOLO nano 模型），输入 640 起步，另测 960/1280。DUO 原图分辨率较高且小目标较多，不允许把输入统一压到 256。TDMA 作为 detector 前端，训练期可微、推理期只执行一次。

预算：TDMA 参数目标 ≤0.15M（尽量与原 0.115M 接近）；总参数必须报告 `detector + TDMA`，不能只报告 adapter。检测器保持 nano 级别，比较纯 detector 与 detector+adapter 的实际 FPS、P95 latency、峰值显存。

## 4. 实验计划：按优先级执行

### Phase 0：数据核验与基线（必须先做）

1. 核对 DUO 图像、标注、类别 ID、split、图像重复与损坏文件。
2. 若只有官方 train/test，则从 train 内分 10% 做 validation，test 封存。
3. 统一训练输入 640；先跑 960 作为小目标敏感性对照，不先做超大网格。
4. 训练 YOLO11n baseline，记录 mAP50、mAP50:95、AP50、AP75、APs/APm/APl、每类 AP、Recall、参数量、FLOPs、FPS。
5. 保存训练配置、数据哈希、模型权重、随机种子与预测结果。

### Phase 1：只验证创新点一

| ID | 模型 | 目的 |
|---|---|---|
| B0 | YOLO11n | detector baseline |
| B1 | YOLO11n + 原 Multiband 前端，冻结前端 | 判断预训练增强输出直接接检测是否有效 |
| B2 | YOLO11n + 原 Multiband，端到端检测损失微调 | 判断 task-driven adaptation 是否有效 |
| B3 | YOLO11n + TDMA（无 box routing） | 验证仿射颜色/频带参数是否更适合检测 |

B2/B3 不使用清晰参考图像，不优化 PSNR。若 B3 不优于 B2，先保留原模型权重与算子，不进入更多模块堆叠。

### Phase 2：验证创新点二

| ID | 配置 | 消融目的 |
|---|---|---|
| C0 | B3，无 q 路由 | 基线 |
| C1 | q 只监督 box heatmap，不参与频带调制 | 判断辅助目标本身的作用 |
| C2 | q 参与频带残差调制，无 box loss | 判断路由结构本身的作用 |
| C3 | q + box heatmap supervision | 完整 BFFR |
| C4 | C3 + class-balanced / scale-aware heatmap | 检查长尾与小目标收益 |

必须报告 APs、每类 AP（尤其 scallop）、背景误检、定位误差。对 box heatmap 的监督只用于训练，推理不输入 GT box。

### Phase 3：验证创新点三

| ID | 配置 | 目的 |
|---|---|---|
| D0 | C3/C4，常规增强 | 基线 |
| D1 | 仅 channel attenuation + veiling light | 颜色/散射反事实 |
| D2 | D1 + blur + noise | 混合退化 |
| D3 | D2 + GT-box region feature consistency | 目标特征稳定 |
| D4 | D3 + confidence-filtered prediction consistency | 完整 CUDC |
| D5 | D4 + progressive severity curriculum | 渐进域变化 |

同一图像的两种视图必须使用相同几何坐标；不要把强 Mosaic/随机裁剪作为 consistency pair。教师/学生若使用 EMA，EMA teacher 仅训练期存在，推理不增加成本。

### Phase 4：有限的结构/训练探索

只对最优模型做：
- 频带：原池化差分 vs Haar；先比较，不预设 Haar 更好。
- 预测头：原 30 通道系数头 vs TDMA 颜色/频带/q 头。
- detector 输入尺寸：640/960；看 APs 增益与延迟。
- class balance：无权重、sqrt inverse frequency、effective-number weighting。
- task assigner：原 detector assigner vs quality-aware positive reweighting；不要同时改 backbone/neck/head/assigner。

不建议第一阶段引入 Mamba、Transformer、CLIP、SAM、扩散模型或完整域判别器。这些会模糊轻量化贡献并提高实现风险。

## 5. 训练目标

总损失：

\[
\mathcal L=\mathcal L_{det}+\lambda_q\mathcal L_{boxmap}
+\lambda_f\mathcal L_{feat-cons}
+\lambda_p\mathcal L_{pred-cons}
+\lambda_r\mathcal L_{adapter-reg}.
\]

- `L_det`：使用 detector 官方分类、框回归、DFL/objectness 等原生损失，不重写主检测器损失。
- `L_boxmap`：q 与 GT box 高斯热图的 BCE/Focal loss。
- `L_feat-cons`：同一图两种水下外观视图，在 GT box 区域的归一化 P3 特征一致性。
- `L_pred-cons`：匹配高置信预测的类别分布与框中心/尺寸一致性；低置信、冲突匹配不参与。
- `L_adapter-reg`：轻量残差能量/颜色增益约束，防止 task adapter 生成大幅非自然变化。

初始训练先只使用 `L_det + 0.2 L_boxmap + 0.01 L_adapter-reg`；第二阶段再加入一致性损失，初始系数 `lambda_f=0.05, lambda_p=0.05`，只作为起点。使用共享 adapter 最后一层的梯度范数 EMA 调节辅助损失权重；若辅助梯度持续压制 detector loss，关闭该辅助项，不继续堆损失。

## 6. 训练与评估设置

- 硬件：优先使用现有 A100 40GB；不需要额外硬件。
- 优化器：沿用 detector 官方配置，adapter 可用相同 optimizer 的独立 param group，学习率先设 detector lr 的 0.5–1.0 倍。
- Batch：按 detector 640/960 输入与显存确定；所有对照固定 batch/effective batch。
- 训练轮数：以验证集收敛为准；同一消融训练预算一致。
- 随机种子：探索 42；最终胜出配置至少 3 seeds（42/123/2026）。
- EMA：检测器可按官方默认；若做双视图 teacher consistency，单独记录 EMA teacher。
- 推理：adapter+detector 一次前向；训练期双视图/teacher 不计入推理。

主指标：mAP50:95、AP50、AP75、APs、APm、APl、每类 AP、Recall、Precision。诊断指标：每图误检数、漏检数、置信度校准（ECE/可靠性图可选）、box center error、不同退化强度分组 AP。效率：adapter 参数、detector 参数、总参数、总 FLOPs、吞吐、P50/P95 latency、峰值显存。

成功标准（研发门槛而非承诺）：相较同 detector baseline，DUO test mAP50:95 有稳定提升；APs 和 scallop AP 不恶化；三种子趋势一致；总延迟增加控制在 10–20% 以内。若仅 AP50 提升而 AP75/APs 下降，不判定为有效定位改进。

## 7. 论文实验边界

1. 只有 DUO 时，论文主结论限定为 DUO benchmark 上的 underwater object detection。
2. 合成退化一致性只能支持 synthetic corruption robustness，不能替代真实跨数据集验证。
3. DUO 没有关键点标注，不在本阶段声称关键点检测提升。
4. 不能把 image enhancement 的 PSNR/SSIM 作为核心贡献；可作为附录诊断指标。
5. 所有最终模型需在封存 test 上只评估一次或按预注册协议评估；test 不用于选模、阈值调参或伪域构造。

## 8. 需要用户本地准备/后续提供的内容

**现在只需要本地 DUO。**开始接入代码时，请准备：

- DUO 根目录路径；
- annotation 格式（COCO JSON 或 YOLO TXT）；
- 当前 train/test split 文件；
- 类别 ID 到四类名称的映射；
- 你希望采用的 detector 版本（建议先 YOLO11n，或沿用已有 YOLO nano 配置）。

若要我把代码适配成可直接运行的完整训练工程，下一步需要你上传 DUO 的目录结构截图/`data.yaml`/COCO JSON 标注文件（不必先上传全部图像），以及你当前 detector 代码版本。额外数据集暂时不是开工前提。

## 9. 参考文献（2026）

1. DA-Mamba, CVPR 2026: https://openaccess.thecvf.com/content/CVPR2026/html/Li_DA-Mamba_Learning_Domain-Aware_State_Space_Model_for_Global-Local_Alignment_in_CVPR_2026_paper.html
2. PaQ-DETR, CVPR 2026: https://openaccess.thecvf.com/content/CVPR2026/html/Kang_PaQ-DETR_Learning_Pattern_and_Quality-Aware_Dynamic_Queries_for_Object_Detection_CVPR_2026_paper.html
3. FALCON-SFOD, CVPR 2026: https://openaccess.thecvf.com/content/CVPR2026/html/VCR_Foundation_Model_Priors_Enhance_Object_Focus_in_Feature_Space_for_CVPR_2026_paper.html
4. HSA-DINO, CVPR 2026: https://openaccess.thecvf.com/content/CVPR2026/html/Cao_Parameter-Efficient_Semantic_Augmentation_for_Enhancing_Open-Vocabulary_Object_Detection_CVPR_2026_paper.html
5. Once for All / DoSL, CVPR 2026 Findings: https://openaccess.thecvf.com/content/CVPR2026F/html/Zhang_Once_for_All_An_End-to-End_Paradigm_for_VLM-Based_Domain-Generalized_Object_CVPRF_2026_paper.html
6. SCoA, ICML 2026: https://proceedings.mlr.press/v306/jiang26ay.html
7. DCR, ICML 2026: https://proceedings.mlr.press/v306/ma26n.html
8. Liquid Temporal Feature Evolution, AAAI 2026: https://ojs.aaai.org/index.php/AAAI/article/view/38306
9. WaterGen, ECCV 2026: https://arxiv.org/abs/2606.31147
10. DUO dataset record: https://figshare.com/articles/dataset/DUO_zip/25370527
