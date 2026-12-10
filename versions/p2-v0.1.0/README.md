# P2：统一检测协议（历史代码 tag `p2-v0.1.0`）

## 与 P1 的关系

P2 冻结 P1 的 5,676/631 train/val 划分，统一从同一 COCO YOLO11n 权重开始训练各配置。P2 将辅助损失权重固定为热图 0.2、特征 0.05、预测 0.05、残差正则 0.01，采用统一 COCO 验证 AP 选模。这是新的可比较协议，不是 P1 的逐位复现。

## 配置矩阵

| 配置 | TDMA | BFFR | 双视图检测 | 特征/预测一致性 | 100 epoch 完成 |
|---|:---:|:---:|:---:|:---:|:---:|
| R0 原检测器 | | | | | 是 |
| R1 | | | ✓ | | 否，代码支持 |
| R2 强训练配方 | | | ✓ | ✓ | 是 |
| R3 | ✓ | | | | 否，代码支持 |
| R4 | ✓ | ✓ | | | 否，代码支持 |
| R5 | ✓ | ✓ | ✓ | | 否，代码支持 |
| R6 完整系统 | ✓ | ✓ | ✓ | ✓ | 是 |

`src/p2_model.py` 控制配置组合；`src/duo_model.py` 和 `src/duo_task_modules.py` 保存完整模型与模块实现；`src/protocol.py` 固定数据、COCO 评估和 NMS；`src/train_p2.py` 训练；`src/diagnose_p2.py` 分析 P1 旧检查点；`src/evaluate_p2.py` 运行独立复评、合成退化和效率测试；`src/summarize_p2.py` 做质量门禁；`src/queue_p2.sh` 串行执行。`docs/experiment_plan.md` 说明为什么优先 R0/R2/R6。

## 固定训练设置

DUO train/val/test 为 5,676/631/1,111，当前仅使用前两项。640 输入、100 epoch、seed 42、微批 4、有效批 8、AdamW lr 0.001、3 轮预热、余弦衰减、EMA、梯度裁剪 10。每 epoch 5,680 基础图像曝光、710 次更新，总计 71,000 次更新；双视图从 epoch 6 启动。卷积 BF16 训练，FP32 验证。环境为 `school-gpu`、A100、`CDF_FFT`、PyTorch 2.1.0+cu118、Ultralytics 8.3.237。`config/split_manifest.csv` 是图像 ID/SHA；`results/*/protocol_core.json` 记录每组环境与非划分配置。

## 已完成：选模期间的 631 张验证集 COCO AP

| 配置 | best epoch | AP50–95 | AP50 | AP_small | 扇贝 AP |
|---|---:|---:|---:|---:|---:|
| R0 | 97 | 63.28% | 82.33% | 48.48% | 40.46% |
| R2 | 100 | 61.67% | 81.94% | 55.46% | 41.84% |
| R6 | 93 | 62.61% | 82.52% | 54.87% | 42.43% |

三组各完成 100 epoch、71,000 次更新。主 AP 上 R6 比 R0 低 0.67 个百分点，R2 比 R0 低 1.61 个百分点；小目标 AP 和扇贝 AP 的局部提高不能替代总体 AP 结论。P2 尚无官方 test 分数，多种子也尚未完成。数值来自 `results/*/best_metrics.json` 与逐 epoch `history.json`。

## 独立复评质量门禁失败

`evaluate_p2.py` 对 best checkpoint 重新验证时，R0/R2/R6 的干净集 AP 分别为 62.01%/57.05%/59.93%，与选模期间的 63.28%/61.67%/62.61% 不一致。`results/*/evaluate.log` 分别出现 366/751/690 次 `NMS time limit` 警告。`summarize_p2.py` 因此于 2026-12-07（北京时间）拒绝生成 `primary_summary.json`。原始 `posteval_robustness.json` 与 `posteval_efficiency.json` 仅为待审计记录，**不能据此宣称合成退化鲁棒性优势**。选模记录未见相同 NMS 警告；仍应在修复后独立复核。每组 `train.log` 和 `evaluate.log` 都保留在各自结果目录。

P1 best 的 D0–D4 输入干预诊断存于 `results/legacy_val_diagnostics.json`，是固定旧检查点诊断，不能当成重新训练的消融收益。

## 数据与权重位置

服务器原始目录 `/home/user/Dete-UIE/p2`，数据 `/home/user/UnderWaterDataset/DUO`，原始运行 `/home/user/Dete-UIE/runs/p2`。P2 R0/R2/R6 best checkpoint 均在各自运行目录；SHA-256 依次为 `177b1873dc8f5c525bb9733d826d7b873b007a18389f7b90c0e86e3bab18bb33`、`926dc3b91dcb0ad916d2812635b64919f54dca2a10d33261b87172a6700179e8`、`e66ced8dffd3f676232017da23117fe921a933c656e6aed4608ab5e73b1e6daf`。原始源码提交 `3562d9b3a649da678f9ab8f1e12a7aa012180715`。GitHub 不含数据、checkpoint 或第三方依赖；运行需要按历史环境准备这些文件。
