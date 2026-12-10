# P1：DUO-Task 完整模型（2026-11-30 测试快照）

## 要解决什么问题

DUO 是四类水下目标检测数据。该版本将轻量输入适配器与 YOLO11n 联合训练，以检测框监督适配器输出。没有配对清晰图监督。

## 代码与模块

`src/prepare_data.py` 核查 COCO 标注、去除与 test 近似的训练候选并创建 YOLO 数据副本；`src/duo_task_modules.py` 实现 TDMA、框中心热图路由和反事实扰动/一致性函数；`src/duo_model.py` 将适配器、YOLO 检测器和辅助损失接在一起；`src/duo_trainer.py` 管训练日程与梯度权重；`src/run_experiment.py` 启动训练；`src/evaluation.py` 运行测试。`src/check_modules.py` 是接口自检；`src/Watch-DUO.ps1` 显示训练进度。`docs/original_module_code.md` 与 `docs/original_experiment_guide.md` 是最初提供的设计材料；执行以 `src/` 的实际代码和 `config/` 中的实际协议为准。

- **TDMA**：像素重排与轻量卷积预测 RGB 增益/偏移，以及 2/4/8 像素尺度频带的跨通道修正。参数 115,490，输出从近似恒等开始。
- **BFFR**：从 GT 框生成尺度相关热图，监督前景路由；路由控制学习到的细节修正，推理时由网络自身预测。
- **CUDC**：共享框几何的弱/强外观视图都做原生检测监督；在 GT 区域约束 P3 特征和通过置信度/IoU 筛选的预测。P1 每 64 微批测梯度并动态限制辅助项。

## 数据和训练

原始 DUO train/test 为 6,671/1,111 图。DCT 感知哈希连通组隔离 364 张与 test 近似的 train 候选，其余分 5,676 train、631 val；test 为原始 1,111 图。四类依次是海参、海胆、扇贝、海星。输入 640；100 epoch；seed 42；AdamW lr 0.001；3 轮预热、余弦衰减；微批 4、名义有效批 8；第 1–5 轮检测/热图/残差正则，第 6–15 轮渐进加入 CUDC，第 16–100 轮完整目标。前 13 轮在 RTX 5070 Laptop 上运行，之后在 `school-gpu` 的 A100、`CDF_FFT` 环境续训，训练卷积 BF16、验证测试 FP32。确切配置见 `config/full_protocol.json` 与 `config/args.yaml`。

## 已完成结果：DUO 官方 test，COCO bbox

| 指标 | 数值 |
|---|---:|
| AP50–95 / AP50 / AP75 | 53.63% / 75.05% / 61.06% |
| AP_small / AP_medium / AP_large | 45.56% / 56.61% / 50.58% |
| AR@100 | 67.27% |
| 海参 / 海胆 / 扇贝 / 海星 AP | 49.71% / 65.08% / 34.14% / 65.60% |

由 val 选出的 best 为 epoch 99。融合后模型 2,698,422 参数，框架估算 9.83 GFLOPs；A100 FP32 单图前向 P50 10.14 ms，不含 I/O 和 NMS。`results/full_test.json` 保存未四舍五入的值；`results/results.csv` 是逐轮训练记录；`results/module_diagnostics.jsonl` 是模块诊断；`results/experiment_report.md` 给出详细实验报告。测试用置信度 0.001、NMS IoU 0.7、导出最多 300 框；COCO maxDets=[1,10,100]。

## 如何复现与读懂限制

按 `src/prepare_data.py` 准备原始 `/home/user/UnderWaterDataset/DUO`，依 `config/full_protocol.json` 安装 PyTorch 2.1.0+cu118、Ultralytics 8.3.237 等依赖，取得 SHA-256 为 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` 的 YOLO11n COCO 权重，再运行 `src/run_experiment.py`。服务器原始项目在 `/home/user/Dete-UIE`，历史最佳 checkpoint 在 `/home/user/Dete-UIE/runs/full/weights/best.pt`。本仓库只归档自有代码与文本证据，不包含数据和权重。

**证据边界**：P1 完整系统训练与测试已完成，但没有同协议纯检测器基线或消融；不能把 53.63% 解释为模块增益。更多细节见 `results/experiment_report.md`。
