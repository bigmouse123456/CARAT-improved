# U2 实验源码

| 实验 | 训练入口 |
|---|---|
| 原始序列端到端：C0 对照与 M1 检索 + M3 完整模态 EMA 对齐 | [Seed 1](e2e_m1m3_u2_s1_20261129_run1/experiment.py) · [Seed 2](e2e_m1m3_u2_s2_20261129_run1/experiment.py) · [Seed 3](e2e_m1m3_u2_s3_20261129_run1/experiment.py) |
| 冻结前端，解冻投影与解码层 | [run_unfreeze_ende.py](hyper_p1_u2_unfreeze_ende_s1_20261129_run1/run_unfreeze_ende.py) |
| Deep M1/M3：可学习检索、Top-K 注意力和投影头 MI-CL | [run_deep_m1m3.py](hyper_p1_u2_deep_m1m3_s1_20261129_run1/run_deep_m1m3.py) |
| 参考实现 | [三种子消融](hyper_p1_u2_paper_ablation_3seed_20261129_run1/source_code/run_p1_paper_ablation.py) · [Full MICL](hyper_p1_u2_micl_s1_20261129_run1/source_code/run_p1_micl.py) |

本目录是纯源码发布。模型和训练入口保留实验实现；`plan.json` 与启动器使用可调整的路径和设备。`PYTHON` 可指定解释器，默认 `python3`；示例配置中的 `0` 是本地 CUDA 设备序号。

复现时，在本地工作副本中把仓库顶层 `source_code/` 的通用模块补到两个参考实验的 `source_code/` 中，并保留各自目录已提供的同名文件。按本地环境提供数据、Seed-1 C0 checkpoint 与对应 `c0-reference/plan.json`；冻结前端系列还需特征缓存及 `zero-cache`。各入口和 `manifest.py` 中引用的历史哈希、参考指标须由已有运行提供或重新生成，本仓库不包含这些运行产物。

完成资源准备、配置路径和设备后，在端到端实验目录执行 `python3 manifest.py --seal`，再执行 `bash launch.sh --verify-only` 和 `bash launch.sh --preflight`。两项通过后使用 `bash launch.sh --train`。仅下载源码不足以通过数据与参考指标校验。
