# CARAT · HyperDirectAlpha V5b

基于 chengzju/CARAT 的模态缺失多标签情感识别实验。此目录保存 V5b 三种子正式实验的代码与结果；单种子消融属于独立实验。

- `source_code/models/hyper_direct_alpha_v5b.py`：模型实现。
- `source_code/run_hyper_direct_v5b.py`：训练、验证与配对测试入口。
- `plan.json`、`launch_hyper_direct_v5b.py`：原实验配置与启动脚本。
- `RESULTS_ANALYSIS.md`、`paired-test.csv`、`seed*/hyper_direct_v5b/test-results.json`：报告及测试结果。

此仓库不含训练数据、缓存和权重。在另一台机器运行前，请先准备完整 LSR、zero-cache、C0 权重和所需参考实验，核对配置及脚本中的源机绝对路径和 GPU 配置。源码指纹可在本目录用 `sha256sum -c source-sha256.txt` 核对。
