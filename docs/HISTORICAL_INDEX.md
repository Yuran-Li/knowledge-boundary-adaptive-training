# 历史研究索引与源码恢复

查结果先看[研究进度与证据](experiments.md)，查旧代码先恢复下方的完整快照。历史阶段共用相对路径、同名模块和动态加载器，单独复制一个训练器会丢失上下文。现行五法从根目录 `./kbatctl` 进入。

## 只在新目录恢复

清理基准和本地分支 `archive/pre-cleanup-20261229` 均指向 `7e53bc67b78bbe46cc9bc2feffbefb09f05a6998`，固定标签 `kbat-pre-cleanup-20261229` 对应 tree `2c944e9026ffacfb4e04e38cd97c100f56641396`。完整源码共 517 个跟踪文件。标签和 bundle 由本地保管，普通浅快照不保证带有归档引用。

在持有此标签的仓库可只读查询 `git ls-tree -r kbat-pre-cleanup-20261229 -- experiments`。独立恢复时，将 `ARCHIVE` 指向私有归档目录，在有写权限的工作区执行下列命令。

```bash
set -eu
tag=kbat-pre-cleanup-20261229
bundle="${ARCHIVE:?}/$tag.bundle"
(cd "$ARCHIVE" && sha256sum -c SHA256SUMS)
dest=$(mktemp -d "$PWD/kbat-history.XXXXXXXX")
git -C "$dest" init -q
git -C "$dest" bundle verify "$bundle"
git -C "$dest" fetch "$bundle" "refs/tags/$tag:refs/tags/$tag" \
  refs/heads/archive/pre-cleanup-20261229:refs/heads/archive/pre-cleanup-20261229
git -C "$dest" checkout -q --detach "$tag"
test "$(git -C "$dest" rev-parse HEAD)" = 7e53bc67b78bbe46cc9bc2feffbefb09f05a6998
test "$(git -C "$dest" rev-parse HEAD^{tree})" = 2c944e9026ffacfb4e04e38cd97c100f56641396
git -C "$dest" fsck --full
```

`TRACKED.csv` 给出原路径、Git 模式、文件权限和内容摘要。原始运行可能早于清理基准，复现实验还须核对该次 run 的提交、父断点和清单。数据、模型、运行数据库、缓存、第三方环境与论文材料由各自保管位置提供。见[环境映射](environment.md)、[许可及发行包](dependencies.md)、[历史恢复](recovery.md)。不要把旧树加入当前 Python 搜索路径。

## 按问题定位

下表所有源码相对于恢复副本。`E` 为 `experiments/numina15_boundary_r2`，`G` 为 `E/guidance_learning_pilot`。除标出 E 或根目录的条目外，阶段目录均相对 G。结果列中的“同目录”指 `KBAT_HISTORY` 下相同相对位置，`R` 指 `KBAT_RUNS`。位置用于寻找证据，不能据此推断运行成功。

|阶段与目的|目录及首读入口|主要外置输入|结果或回执位置|
|---|---|---|---|
|Numina 早期分层与 RLVR、SFT|`E/scripts/{phase0.py,k8.py,train.sh}`|Numina 1.5 清单、Qwen、CURE、评分包|`E/results`、各臂日志与训练清单|
|独立验证、失败类型与池化归因|`E/scripts/evaluate_independent.py`、`E/posthoc/deep_analysis.py`、`E/pooled_analysis/analyze.py`|K8 预测、独立答卷、权重|`E/posthoc`、`E/pooled_analysis` 的表和报告|
|SFT 的 KL 对照|`E/sft_kl_0p1/run.py`、`report.py`|训练快照、留出集|同目录的报告与评估回执|
|提示恢复与配对引导扩展|`G/sample.py`、`G/analysis.py`、`E/guidance_extension_v2/run.sh`|历史 Zero、配对提示及既有响应|`G/GUIDANCE_LEARNING_PILOT_REPORT.md`、扩展目录|
|1C 扩大表征|`expanded_characterization/run.sh`|扩展样本及提示条件|同目录 `PHASE1C_EXPANDED_REPORT.md`|
|2 比较 461 题的学习收益|`phase2_learning_comparison_461/launch_train.sh`、`launch_eval.sh`|共同题、关系与完整解、Omni|同目录 `PHASE2_LEARNING_COMPARISON_REPORT.md`|
|3 原语 OPSD|`phase3_primitive_opsd/run_training.sh`|原语及共同题子集|同目录 `PHASE3_PRIMITIVE_OPSD_REPORT.md`|
|4A 预测监督收益|`phase4a_supervision_predictability/reproduce.sh`|前阶段逐题结果与特征|同目录 `PHASE4A_SUPERVISION_PREDICTABILITY_REPORT.md`|
|4B 衡量边界变化|`phase4b_boundary_dynamics/reproduce.sh`|Mixed 训练、Zero 留出、外部框架|同目录 `PHASE4B_BOUNDARY_DYNAMICS_REPORT.md`|
|5A 分叉与升级、SFT 审计|`phase5a_kbat/reproduce.sh`、`offline_escalation/analyze.py`、`sft_audit/reproduction.sh`|分层题、Shared R1 及轨迹|同目录 `completion.json` 和两个子目录报告|
|5B 移除 SFT 对照|`phase5b_no_sft/launch_train.sh`、`compare.py`|5A 冻结清单与 Shared R1|同目录 `completion.json`、`formal/C`|
|5C 重放 SFT 机制|`phase5c_sft_mechanism/reproduce.sh`|5A 批次、前态与示范|同目录 `PHASE5C_SFT_MECHANISM_REPORT.md`|
|5D 错误一致性|`phase5d_error_consistency/reproduce.sh`|历史预测、A/C 回执|同目录 `PHASE5D_ERROR_CONSISTENCY_REPORT.md`|
|6 效率重建与补测设计|`phase6_efficiency/analyze.py`、`profiler/prepare.py`|运行时间戳、批次|同目录 `TRAINING_EFFICIENCY_REPORT.md`、`profiling_plan.md`，补测结果待核实|
|6A 转移诊断|`phase6a_transition_diagnostic/diagnostic.py`|A/C 分叉、日志与 5D|同目录 `main_table.csv`|
|6A D2 引导信用|`phase6a_guidance_credit/reproduce.sh`、`recovery/guard.py`|R1、5A 冻结缓存、C2|同目录 `formal`、`evaluation` 与分析回执|
|6B E2 熵自适应|根 `tools/e2.sh` → `phase6b_eaft/driver.py`|R1、冻结题序与评分资源|`R/e2-eaft-r2-20261217`|
|6A/B 联合比较与机制诊断|`phase6ab_joint/reproduce.sh`、`phase6b_mechanism/reproduce.sh`|已封存各臂独评与轨迹|`R/phase6ab-joint-20261218`、`R/phase6b-mechanism-20261218`|
|7A G2 辅助 SFT|根 `tools/g2.sh` → `phase7a_auxiliary/driver_g2.py`|R1、校准记录和对照|`R/g2-aux-opsd-r2-20261218/outputs`|
|7B 截断恢复诊断|根 `tools/phase7b.sh` → `phase7b_truncation/run.py`|封存轨迹与评分数据|`R/phase7b-truncation-recovery-20261218/results`|

## 同时恢复的工具

- 根 `tools/record_run.py`、`tools/check_cpu.sh`、`tools/selfcheck.py` 服务于以上工作树。D2 保护与边界信号分别用 `tests/test_d2_guard.py`、`tests/test_boundary_signals.py`，在恢复根用 `python -m unittest discover -s tests -p 'test_d2_guard.py'` 及对应文件名运行。旧 `src/generation.py`、`datasets`、`boundary`、`recovery_matrix`、`selection.py` 随整树保留。
- `configs/kbat1024/data.lock.json` 的 `sources.*.implementation` 记录历史实现摘要。9 个归档源码路径可用原树核实，当前验收仍读取原锁。现行 `scripts/grade_worker.py` 和 `src/graders` 仍在当前树。
- 400 接续先看[训练边界](training.md)，旧参数表在原根 `README-v1.1.md`、`docs/quick-reference.md`。早期命令在 `docs/legacy-readme.md`。v1 整合报告、当时的差异和就绪判断从原 `docs/integration/PROJECT_INTEGRATION_REPORT.md` 进入。正式部署遵循当前版本随附说明。
