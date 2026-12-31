# KBAT · 知识边界自适应训练

## 先区分科研候选和正式入口

[算法与公式](docs/ISDPO_IMPLEMENTATION.md) · [训练编排和服务边界](docs/ARCHITECTURE.md) · [服务器运维与恢复](SERVER_OPERATIONS.md) · [服务器部署](docs/integration/VAST_DEPLOYMENT_GUIDE.md) · [评估与分析](docs/evaluation.md) · [备份恢复](docs/integration/VERIFIED_BACKUP_RESUME.md) · [历史兼容](docs/HISTORICAL_INDEX.md)

**五法统一候选** 从 [Trainer.run](src/kbat/unified/trainer.py) 阅读。Qwen 候选入口默认使用 4+4，可显式启用 Hybrid 8+8，默认生产命令不变。先在干净快照设置只读资产路径 KBAT_DATA_ROOT，再执行以下 CPU 命令。输出目录须独立。合并候选代码不改变正式后端。真实运行需另行授权。

```bash
CUDA_VISIBLE_DEVICES='' python -IB scripts/candidate.py plan
CUDA_VISIBLE_DEVICES='' python -IB scripts/unified.py --method isdpo-kbat --run check --store /tmp/kbat-check-01 --through 64
```

独立性能选项在 [快速阅读地图](docs/READ_CODE_FIRST.md) 首节。无标志时保留 4+4、并发 16 和原题号分片，外评按单引擎执行。重排训练题会影响 Dropout，禁用于严等价对照。窗口 B 的 [准入机制](docs/integration/runtime-efficiency/DESIGN.md) 保持默认关闭。

统一候选默认一轮。使用 `./kbatctl candidate plan --platform vast --method m1 --epochs 2` 预览两轮 128 批。多轮共享封存首批，后续在线生成，按有效更新次数统一衰减学习率。见[多轮训练与独立外评](SERVER_OPERATIONS.md#多轮训练与独立外评)中的分层题序、签收、暂停和恢复命令。

### 选择 S0、S3 或 Hybrid

在 [统一候选入口](SERVER_OPERATIONS.md#统一候选的显式入口) 所需的环境和只读资产已配置后，以下 Bash 示例预览 Vast 上的 M1 Hybrid 计划。每次只选一种调度，使用新的运行身份、训练目录和镜像目录。S0 用空数组，S3 只去掉 `--hybrid`。

```bash
schedule=(--hybrid --placement weighted --rollout-order length)
common=(--platform vast --method m1 --suite level1 --wave 16 --telemetry
        --run "$RUN" --instance "$INSTANCE" --generation "$GEN" --through 4)
CUDA_VISIBLE_DEVICES='' ./kbatctl candidate plan "${common[@]}" "${schedule[@]}"
```

获准后在八张独占设备上沿用同一计划执行。S0 省略 `--ack-dropout-drift`。I 系列另需 `--isd-layer` 和对应的封存历史，详见[启动检查](SERVER_OPERATIONS.md#启动检查)。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 ./kbatctl candidate train \
  "${common[@]}" "${schedule[@]}" --ack-dropout-drift --history "$HISTORY" \
  --ledger "$LEDGER" \
  --timeout-seconds "$SECONDS_LIMIT" --execute
```

默认工作区为 `/workspace/k/runs/$RUN/$GEN/train`，本地镜像为 `/workspace/k/backup/runs/$RUN/$GEN`。需要 Lab 自动签收时按[Hybrid 与滚动备份](SERVER_OPERATIONS.md#hybrid-与滚动备份)生成私有配置并启动 Lab 拉取器，镜像改用既有 SFTP 只读区。默认 full 不清理。相同运行恢复时须复用原账本、目录和策略。

所有采用标准 Lab 备份的正式实验默认增量归档训练日志。按原流程启动一次 `./kbatctl backup start --config "$C"` 即可，无需单独同步日志或再开服务。请在 Lab 主仓库用 `./kbatctl backup status --config "$C"` 查看 `training_archive`。训练交接和日志独立核验成功后显示 `TRAINING_VERIFIED`。尚未外评的运行仍为 `trained`，不会自动启动外评。

三个入口的相对路径相同，例如 `qwen3-4b/grpo/$RUN/$INSTANCE/$GEN/`。训练完成后，`ckpt` 下查看各轮及最终 Student、`final/state.pt`，`results` 下查看 `answers.csv`、逐批判分及提交记录，`logs` 下查看 `training/train.log`、`training/telemetry/` 和统一入口的 `history.json`。详见[日志与训练归档](SERVER_OPERATIONS.md#日志与训练归档)。

Hybrid 在相同八卡间切换生成和训练，依赖 vLLM 0.8.4 V1 的 KV 显存管理接口。训练分片和生成顺序会影响随机流及采样轨迹。续训必须保持原源码、拓扑与调度。八卡短测覆盖 M1 连续训练和恢复、I-SDPO-KBAT 封存首批更新，尚未验证 64 批稳定性或 I 系列后续在线批次。

**原静态候选**　正式后端和原有锁不变。独立 [scientific.py](scripts/scientific.py) 可预览五法身份，并对两版 I-SDPO 执行一个合成 CPU 批次。候选未接入正式调度、旧检查点或 GPU。命令及前提见[运行手册](docs/OPERATIONS_GUIDE.md)。

模型独立解一道题时，八次尝试有时对错混合，有时全部失败。KBAT 研究如何据此选择监督信号，以及新获得的能力能否巩固、原有能力能否保留。[实验记录](docs/experiments.md)区分训练题收益与独立留出表现。

[文档导航](docs/README.md) · [科研路线](docs/RESEARCH_GUIDE.md) · [按函数读源码](docs/CODE_MAP.md) · [运行手册](docs/OPERATIONS_GUIDE.md) · [历史实验](docs/HISTORICAL_INDEX.md)

## 模型与五种方法

固定 1,024 题，每批 16 题，每题 8 答，单轮 64 批。五法共享 Native-Minimal 和 Router B/1。判分故障优先跳过，全对跳过，已有明确正负时只使用已判答案。只有八答都明确为错才进入下表的全错列，其余未决组跳过。

|方法 ID|混合题|确定全错时的学习信号|
|---|---|---|
|`grpo`|标准 GRPO|跳过|
|`m1`|标准 GRPO|冻结 B0 读完整解，反向 KL，逐项上限 0.06|
|`m1-f`|标准 GRPO|同一教师，正向 KL，逐项上限 0.06|
|`isdpo`|原版 GRPO，仅中心化|EMA 教师读完整解，双向 KL 各半，无逐项上限|
|`isdpo-kbat`|标准 GRPO|保留原版 I-SDPO 全错分支|

Lab 的 `qwen3-4b` 支持五法，`gemma3-4b-it` 支持前三法。Vast 配置只开放 Qwen。两个 I-SDPO 绑定 Level 1，`initial` 为基线外评对照。研究蒸馏差异时优先比较四个标准 GRPO 方法。查[方法矩阵](docs/integration/METHOD_COMPONENT_MATRIX.md)与[公式](docs/RESEARCH_CODE_GUIDE.md)。

## 科研资产入口

Lab 使用同级的 `kbat-main`、`kbat-dev`、`kbat-artifacts`。启用 Lab 备份后，拉取器自动初始化 `ckpt/`、`results/`、`logs/`。旧归档可用 `./kbatctl views --init` 初始化入口。映射和数据留在 Git 外。阅读[目录与归档视图](SERVER_OPERATIONS.md#目录与归档视图)及[checkpoint 策略](SERVER_OPERATIONS.md#统一候选的-checkpoint-保留策略)。新候选可显式选择 rolling、milestone 或 full。旧任务保留原有恢复与审计要求，不自动清理。

## 从哪里启动，如何知道实际用了什么

入口是根目录 [kbatctl](kbatctl)。在已配置私有资产的干净 Lab 检出中，以下命令查看配置、计划和训练预览。`train` 默认预览，正式执行的独占设备条件和参数见[日常指南](docs/integration/DAILY_RESEARCH_GUIDE.md)。

```bash
./kbatctl config --model qwen3-4b --method isdpo-kbat
./kbatctl plan --model qwen3-4b --method isdpo-kbat --suite level1
./kbatctl train --model qwen3-4b --method isdpo-kbat --suite level1
```

先核对计划的 `config.recipe`、`components`、`budget`、`order` 和 `scientific_id`，再查实际任务清单、运行快照和回执。部分内核含固定常数，配置字段与执行点需对读[源码审计第 8 节](docs/RESEARCH_AUDIT.md)。原三基线兼容入口 `scripts/kbat.py` 的[用法](docs/OPERATIONS_GUIDE.md)单独保留。

## 评估、部署和恢复

- **评估**　在生产该模型的快照下用 `./kbatctl eval --manifest "$M" --suite level1` 预览基线计划，`M` 指向模型清单。执行参数见[日常指南第 6 节](docs/integration/DAILY_RESEARCH_GUIDE.md)。I-SDPO 使用专属 Level 1 链。分母与缓存见[外评协议](docs/evaluation.md)。
- **新服务器**　先核对同提交 full 包、独立摘要与目标目录，再按[部署指南](docs/integration/VAST_DEPLOYMENT_GUIDE.md)执行 `./kbatctl deploy` 的 CPU 阶段。源码快照不含环境和私有资产。
- **备份和断点**　训练端配置导出目录、实例与代次，Lab 端通过 `./kbatctl backup` 自动增量拉取。核验后用 `./kbatctl recover` 在隔离目录恢复。详见[备份与接管](docs/integration/VERIFIED_BACKUP_RESUME.md)。

## 日常开发与已知限制

Lab 开发 → 针对性测试 → 合并 main → 推送 GitHub → Vast 同步源码 → 按授权运行实验。见[开发与源码同步](docs/DEVELOPMENT_WORKFLOW.md)。普通修改按影响范围验收。只有涉及底层训练、恢复、运行环境或性能的变化，才按需重验相应阶段。无需每次跑完整 G0–G4。

- 默认正式入口为 `./kbatctl train`，默认预览。统一候选用 `./kbatctl candidate plan` 预览，实际运行入口是 `./kbatctl candidate train`。两者的运行目录、凭证及恢复身份不可混用。
- 统一候选的 I-SDPO 评分资源跨目录时按原始清单、相对角色、真实路径和内容校验。独立 Student 外评单卡、多卡可以复用匹配的外评模型预检，仍核对引擎、权重、卡数、依赖和实时设备。训练探针不能替代 Student 外评凭证。这两项修复已有针对性 CPU 回归，真实设备复用效果待验证。
- 六基准工程样本用 `./kbatctl candidate plan --suite level2 --model-manifest "$M" --g3-fixed` 查看。要求完整 Student 清单，六题各八答、双视图。实际抽样验收使用独立检出和输出目录，不签发完整 Level 2 结果。
- **G2 已知限制**。固定输入下恢复状态逐位一致（PASS），GPU 下一步更新逐位一致性未通过（FAIL）。不中断的重复计算也在学生反传阶段出现差异。未发现明确的恢复特有系统性偏差或科研算法实现错误。从头训练具备运行能力，尚未证明长期统计等价。保留原标准，不能将代码合并视为严格等价续训通过。见[恢复核验](tests/unified/fixed_replay.py)及[数值诊断](tests/unified/fixed_numeric.py)。

## 新方法和旧实验

新方法从[开发流程](docs/DEVELOPMENT_WORKFLOW.md)和[扩展指南](docs/integration/HOW_TO_ADD_NEW_METHOD.md)开始。先确定对照和唯一研究变量，在统一候选检查注册、锁与验证覆盖。原后端用于复现和差分，新方法无需同步开发两套旧循环。早期 Numina、461、Phase 0–7 及跨代使用说明均从[历史索引](docs/HISTORICAL_INDEX.md)定位与恢复。
