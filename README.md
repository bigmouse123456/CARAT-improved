# P1 均匀缺失协议修复（2026-11-29）

后续 U2 实验的模型、训练代码和便携配置见 [`experiments/`](experiments/README.md)。最新扩展是 Seed-1 Deep M1/M3；原始序列端到端配对实验包含 Seed 1、2、3。

本目录中的源码已升级为 `fixed6_shared_mixed_v2`。已有训练结果属于升级前的历史运行，未修改、未重新选模或重训。

## 选模

- 所有组统一使用 TA、TV、AV、T、A、V 六条件均值。
- 混合选模分布独立于训练组：50% 完整、35% 均匀单缺失、15% 均匀双缺失；固定验证 seed=4119。
- 权重不变：0.50 × mixed_missing Micro-F1 + 0.40 × fixed6 Micro-F1 + 0.10 × fixed6 Macro-F1。
- `validation` 是共享分布选模指标；`validation_in_distribution` 仅记录各自训练分布下的验证结果。
- 新训练的 history/selection 记录协议版本、分布、阈值及样本顺序/掩码哈希。历史记录不补写新协议标签。
- 统一协议与旧 U2 分布完全一致；旧 U1 的选择策略不同，不能当作修复后同协议比较结果。

## 校验和运行

`source_manifest.py` 覆盖本目录根级 Python、source_code 全部 Python/JSON、experiment_tools Python/JSON 和 c0-reference JSON，以及 plan.json。校验同时检查哈希和文件清单完整性，漏列或新增源码也会报错。数据、缓存、原始 C0 和 best.pt 仍由各自校验逻辑验证。

先运行对应启动器的 `--verify-only`。它重新执行 CPU 回归检查，不依赖旧 preflight JSON，不创建模型、不占用 GPU、不启动训练；实际训练启动时仍检查指定卡的 UUID 并执行 GPU preflight。

默认 runtime 为 `{ "resource_guard": false, "active_fraction": 1.0, "memory_fraction": null }`。默认正常进程优先级，不设置 nice/ionice，不等待空闲资源、不暂停进程、不限制显存或占空比；只保留同一实验目录的防重复启动锁，允许不同实验共享 GPU。

仅在用户明确要求时使用 `--resource-guard`、`--active-fraction FRACTION`、`--memory-fraction FRACTION`，或设置 plan.json 的 runtime 对应字段。修改源码或配置后，显式运行 `python source_manifest.py --write` 更新清单，再运行 `--verify-only`；验证命令不会自动更新清单。

## 版本与历史保护

11 月 27 日原始源码及配置备份：`../protocol_fix_backups/uniform_missing_before_protocol_v2_20261129/`。

11 月 29 日扩展实验正在运行，因此修复放在独立目录 `../hyper_p1_u2_paper_ablation_3seed_20261129_protocol_v2/`。原运行目录和进程没有被改动、停止或重启；该修复副本没有启动训练。

卡 0 的 U2 冒烟与 best.pt 复评结果：`../hyper_p1_u2_gpu0_verification_20261129_run1/RESULTS.md`。复评全部指标与旧 U2/C0 记录一致，最大差值为 0；没有权重更新。

历史目录已有 seed 结果和运行日志，不应用同一目录重新训练。后续复现需建立新结果目录，复制修复后的源码/配置与必要的参考文件和缓存链接，并更新哈希清单。
