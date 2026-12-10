# 项目接手说明

先读根目录 `README.md`、`VERSIONS.md`，再进入目标版本的 `README.md`。P1 与 P2 协议不同。P2 的 R0/R2/R6 是配置，所有三组均完成 100 epoch，但汇总门禁失败，原因是独立复评 AP 与选模 AP 不一致；复评日志有大量 NMS 超时。不要把 `posteval_robustness.json` 当成已通过质量门禁的比较结果，也不要将 P1 test 和 P2 val 相减。若修正评估，保存新文件及校正说明，不覆盖本仓库的历史证据。数据与 checkpoint 不在 Git 中，服务器路径和哈希见版本 README。
