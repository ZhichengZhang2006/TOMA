# TOMA P3 v0.1.1 · 学习独立的水下检测预处理器

P2 完整模型 R6 的选模验证 AP 为 62.61%，同协议原图 R0 为 63.28%。P3 检验一个具体假设：让检测反馈决定每张训练图需要哪些颜色或细节修正，再让独立检测器在增强图上学习，能否提高官方测试 AP。

## 论文依据

Lin 等《Downstream Task-Inspired Underwater Image Enhancement: A Perception-Aware Study From Dataset Construction to Network Design》第 III–V 节从 SUIM 训练集构建 TI-UIED，以任务网络投票挑选图像参考（含原图），利用任务特征距离训练增强器，最终在原图与增强图上分别训练下游模型。论文在 RUOD 用 Faster R-CNN、SSD、DINO 报告 COCO AP，也在 SUIM、LIACi、UIIS 上做分割。论文方法含任务先验网络、可更新的感知网络及局部混合。本实验借用参考选择、任务特征监督、独立检测器重训三项设计，范围为 DUO 检测。论文项目 https://github.com/oucailab/DTIUIE 。

## 实际运行流程

1. **rank** 仅读取 DUO 5,676 张训练图及检测框。原图、灰世界校色、局部对比度、Gamma、校色加局部细节共五个候选。冻结历史 P2 R0 和 R2，在 640 letterbox 上分别打分。对每个真值框取类别置信度乘 IoU 的最大值，先对类内框平均，再对出现的类别平均，减去背景最强 20 个预测平均置信度的 0.1 倍。两位评分器平均分最高的候选作为伪参考，并列优先原图。两者都在同一训练集训练过，候选得分只能用于监督。
2. **fit** 从零学习一个局部门控增强器。在 16×16 网格上根据 RGB、通道均值和局部残差预测五个权重，插值、softmax 后混合五个候选。推理只需 RGB。256×256，batch 16，AdamW 1e-4，余弦退火，100 epoch，末轮冻结。目标为伪参考 RGB L1 加 0.1 倍冻结 R0 浅层骨干特征 L1。本文版本没有实现原论文的 TA-CTB 和在线更新感知网络。
3. **export / detect** 固定增强器，将原始分辨率图像输出为 PNG。沿用 P2 的 COCO YOLO11n 初始化、640 输入、seed 42、AdamW、100 epoch、5,676/631/1,111 划分与选模方式，在增强训练图上重新训练检测器。原图组复用同一训练预算的 R0。P3 改成逐图 NMS，保障同批后续图均得到处理，选模阶段与历史原图组的这一差异需要披露。
4. **compare** 两个最佳 EMA checkpoint 都用相同的逐图 NMS 对各自的验证图和官方测试图计分。主指标为 test COCO bbox AP50–95，同时报告 AP50/75、APs/m/l、四类 AP 和 AR100。先看配对差值。单种子正差支持本配置的初步收益。测试 AP 零差或负差不支持改善总体 AP。不会用伪参考得分替代检测结果。

在 school-gpu 的 /home/user/Dete-UIE/p3 运行 `bash queue.sh 0`。依赖与 P2 一致，需 P2 R0/R2 best.pt、原始 DUO 和冻结划分。原始码通过同目录的 P2 模块导入。所有产物位于 /home/user/Dete-UIE/runs/p3-v0.1.0。references.jsonl 保存逐图候选得分和选择。enhancer.pt 保存增强器与优化器。detector/ 保存重新训练的检测器。raw_test.json、enhanced_test.json 是最终成绩。读取对应产物后再报告实测。
