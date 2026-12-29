> **历史协议**　涉及 Numina、461、Phase 0–7、旧 `tools/` 或旧 `src/` 的源码和命令，均以[独立恢复的原树](HISTORICAL_INDEX.md)为根。当前五法操作见[首页](../README.md)。

> 本页为历史协议说明。固定 1024 基线的使用方式见 [首页](../README.md) 与 [方法说明](baselines.md)。

# 本地环境与外部边界

## 资源映射

本机使用 Git 忽略的 `configs/paths.local.env`。先检查已有文件，缺失时按 `configs/paths.example.env` 填写，只加载受信任的 shell 配置。私有绝对路径、题目、答案、模型、日志、断点和本地修订表留在仓库外或忽略的本机配置中。不要把归档目录加入 Python 模块路径。

下表的 `E` 代表 `experiments/numina15_boundary_r2`，`G` 代表 `E/guidance_learning_pilot`。相对位置以 `KBAT_HISTORY` 为根，实际代码从当前仓库或新运行工作树加载。研究状态和对照定义见 [实验与证据](experiments.md)。

|变量|资源与定位方式|
|---|---|
|`KBAT_ROOT`、`KBAT_PYTHON`|当前工作树及主解释器。正式运行时 `KBAT_ROOT`、`KBAT_RUN_DIR` 同指独立工作树|
|`KBAT_HISTORY`|保留原项目目录层次的只读资源根，应包含 `E`、`results/` 等。不能只指向 G|
|`KBAT_MODEL`|Qwen3-4B-Instruct-2507 本地快照，revision `cdbee75f17c01a7cc42f958dc650907174af0554`。模型分片和 tokenizer 摘要见 `G/phase2_learning_comparison_461/experiment_config.yaml`|
|`KBAT_DATA`|文件 `E/manifests/training.jsonl`，NuminaMath-1.5 train revision `1b05109f9e5c1ad06c0663519502416c30b300f8`，2,000 题。SHA-256 `401e52ccb32a250fe8f450505aa1cb8444fc99902cdfda9950ae642a0b802f4b`|
|`KBAT_SHARED_R1`|完整 `G/phase5a_kbat/formal/shared/round1.pt`，摘要见 [分叉记录](experiments.md#可核实的分叉)。保留同级 `round1_adapter/`、`batches/` 及 5A 回执|
|`KBAT_VERIFIER`、`KBAT_VERIFY_PYTHON`|原 `E/verifier_080/` 对应发行包目录及隔离解释器。原目录可能为链接，跨机准备实际内容|
|`KBAT_ROSTER`、`KBAT_OMNI`|原 `results/section1_multistudent_800_v1/roster.jsonl` 和 Omni-MATH revision `40ba231d8f16e29ecd40e6407e2c8640145a8f62` 的 `test.jsonl`。按花名册只取 Val，参见 `G/phase4b_boundary_dynamics/evaluate4b.py` 的 roster|
|`KBAT_OMNI_GRADER`|原 `results/section1_qwen_validation_v1/partial_review_v1/runtime_config.json` 或可信本机副本，须能解析 `grader_config.math_verify_python`。另需下节两份参考答案修订资源|
|`KBAT_RUNS`|新的可写输出根，位于两个代码树之外。每次运行使用全新 `<run_id>/`，内含 `run.json` 和独立 `workspace/`，不向历史位置写入|

### 从 A2 定位后续实验的输入

以下路径相对历史 G。训练恢复读取完整父状态。独立评估使用对应 adapter 与冻结缓存。历史训练回答不作为新臂的当前学生 rollout。

|用途|必需位置或核对方式|
|---|---|
|父状态身份|比对 `phase5a_kbat/formal/A/fork.json`、`phase5a_kbat/completion.json` 与 `KBAT_SHARED_R1` 的实际 SHA-256。断点包含 LoRA、AdamW、四个 rank 的 RNG、逐题历史、保留池、游标、训练顺序及清单和配置标识|
|冻结输入|按 `phase5a_kbat/freeze.json` 验证 `pilot_training_manifest.jsonl`、`cache/{encoded,bank,order}.json`。R2 取 `order.json` 索引 1，须与父状态一致。初始适配器指纹查 `phase2_learning_comparison_461/smoke_verified.json`|
|轮末状态|A/B 用 `phase5a_kbat/formal/{A,B}/round{2,3}.pt`，C 用 `phase5b_no_sft/formal/C/round{2,3}.pt`。对应推理目录为同级 `roundN_adapter/`|
|独立评估|5A 的 `evaluation/{R1,A2,A3,B2,B3}/`、5B 的 `evaluation/{C2,C3}/`。各域按分片读取同名 `.jsonl` 和 `.grades`，保留题号、样本序号、种子与未知评分。Zero 用 2042–2049，Mixed 和 All-correct 用 32000–32003，Omni 用 31000–31007。D2 补采规则仅用于对应协议|
|Initial 来源|5A 的 `eval_sources.json` 列出归档来源。Zero 取 `expanded_characterization/expanded_rollouts.jsonl` 的 C0，Mixed 和 All-correct 取 `phase4b_boundary_dynamics/evaluation/0/{mixed,high}/`，Omni 取 `phase2_learning_comparison_461/evaluation/Initial/omni/`。构建 bank 还用到该 Initial 下的 `numina/`|
|汇总与配对|5A 和 5B 各有 `independent_question_metrics.csv`。八检查点统一比较取 5B 的 `summary.csv` 和 `paired_bootstrap.csv`。新对照按相同题和种子对齐|

在仓库根用 `bash -n configs/paths.local.env` 检查语法，用 `git check-ignore -v configs/paths.local.env` 确认忽略规则，然后运行 `bash tools/check_cpu.sh`。该脚本验证本地模块来源、配置、清单、顺序、评分器和合成测试。它只检查父断点存在性，另需单独核对完整摘要和内部状态。CPU 自检不验证 GPU、分布式恢复或新臂训练。

历史辅助分析的路径适配有限。`phase6a_transition_diagnostic/diagnostic.py` 和 `phase6_efficiency/analyze.py` 仍从相邻目录读历史产物，仅配置 `KBAT_HISTORY` 不足以直接重跑这些入口。

## 解释器快照

2026-12-17 的只读检查采用解释器版本、distribution metadata、torch/version.py 与本地 Git 记录。CUDA 列为 PyTorch 构建版本。未探测驱动、GPU 或内核可用性。

|当前解释器用途|Python|PyTorch|CUDA|vLLM|FlashAttention|Transformers|PEFT|Math-Verify|Ray|verl|
|---|---|---|---|---|---|---|---|---|---|---|
|主训练与分析|3.12.9|2.6.0|12.4|0.8.4|未发现独立包|5.13.0|0.15.2|0.9.0|2.52.0|未发现|
|隔离评分解释器|3.10.20|2.6.0|12.4|0.8.2|2.7.4.post1|4.51.3|0.19.1|0.9.0|2.56.0|0.2.0.dev0|
|旧 CURE 环境|3.11.16|2.6.0+cu124|12.4|0.8.5.post1|2.7.4.post1|4.54.0|0.15.1|0.9.0|2.47.0|0.5.0.dev0|

历史 Phase 2 的配置记录 torch 2.6.0、transformers 5.13.0、PEFT 0.15.2、safetensors 0.8.0、vLLM 0.8.4。不能据此推定所有旧实验都使用相同环境。Phase 2/3 的 sampler 内含 tokenizer 属性和 cachetools 方法名兼容处理。其余训练逻辑主要为本项目的 PyTorch 分布式训练器。分析还用到 NumPy、pandas、SciPy、scikit-learn、Matplotlib、PyYAML、tokenizers 等。没有安装或封装环境。

## 两条评分路径

- Numina 的 reward.py 以独立解释器的 `-IB` 模式运行 verify_worker.py。该 worker 显式从 KBAT_VERIFIER 加载 Math-Verify 0.8.0、latex2sympy2-extended 1.10.2、ANTLR runtime 4.13.2、SymPy 1.14.0、mpmath 1.3.0，仍检查版本。目录为原实验保存的独立第三方发行包，未纳入 Git。解释器本身的 0.9.0 不可替代它。原 15 例预检的例外是 wrong_alternatives_unboxed，原脚本对此返回 1，未调整评分器或预期。
- Omni 通过 src/graders/math_grade.py 与 src/recovery_matrix/math_regrade.py 调用另一套冻结逻辑。KBAT_REFERENCE_FIXES 为原常量表的私有 JSON，导入时校验摘要。KBAT_REFERENCE_REVIEW 指向已有修订文件。KBAT_ROSTER、KBAT_OMNI、KBAT_OMNI_GRADER 分别提供原 Validation 花名册入口、指定版本快照及相应运行配置。运行配置里记录的评分解释器也须存在。没有将题目或答案收入源码。
- KBAT_HISTORY 只作为原布局的资源根。KBAT_MODEL 是已有模型快照，KBAT_DATA 指定训练清单，KBAT_SHARED_R1 指向完整父断点，KBAT_RUNS 必须位于代码树和历史树以外。KBAT_FLAGS 与 KBAT_SMOKE_ID 保存本地历史核验所需标识。不要把这些路径加入 PYTHONPATH。教师地址留空，凭据不由仓库管理。

## 第三方工作树

两个次级环境均有 editable 的 verl。评分解释器指向 Policy-As-GenVerifier（HEAD `a3a9282de62f38b27609871e9f44606ddc25a6e9`），旧训练环境指向 CURE（HEAD `a8e6f0be9dab7ceaaec67a41d84239365eef65c2`）。两者各有六处受跟踪修改，均有 Apache-2.0 许可文件。没有复制外部框架工作树或其本地修改，具体文件与哈希见私有审计。派生配置、补丁生成器和许可见 [第三方说明](dependencies.md)。

CURE 的工作区变动涉及 recipe/cure 的奖励、评估及运行脚本，另有 ray_trainer_cure.py、cure_utils.py。Phase 4B 还从该外部树建立私有 runtime，修改末批保留、成员断言和微批拆分。已核验两组历史前后摘要，ray_trainer_cure.py 为 `0e40829d0c3e` → `0ed6020655a1`，dp_actor.py 为 `e815f8e6cb4c` → `2ecd954563d2`。只保留项目原有的补丁生成脚本，未验证外部源码的再分发权或在新路径重建出的哈希。不可用上游干净版本静默替换。

旧版标准训练引用归档命令、验证器审批哈希与已解析的配置。路径适配后部分代码文件摘要自然变化。要重放旧协议，需另行验证新路径和原始审批链，禁止跳过检查或改写原凭据。当前没有执行这些入口。
