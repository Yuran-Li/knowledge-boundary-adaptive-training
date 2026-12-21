# 历史版本使用与接管说明

以下保留 kbat-v1.0 的 README。当前统一入口和研究参数请看[项目首页](../README.md)。

# Knowledge Boundary Adaptive Training

Knowledge Boundary Adaptive Training（KBAT）是工作名称。项目研究如何利用模型的自主解题行为与对外部数学指导的响应，分配监督并调节其强度，改善能力获取、巩固和保留。项目使用 Qwen3-4B-Instruct-2507。Verified Zero 400 的训练和评估入口见下文。早期实验分别在 NuminaMath-1.5 的 2,000 道冻结训练题和 Omni-MATH Validation 上评估独立解题表现。论文方法名和最终贡献待定。

## Verified Zero 400 一体化入口

训练和 Benchmark 共用 [`scripts/kbat.py`](../scripts/kbat.py)。**训练端保存的 `model.json` 可以直接传给 `eval --models`**。评估套件由 `--suite` 独立选择，训练结束后不会自动启动评估。本节命令在仓库根目录用 Bash 执行，全程离线使用 CPU。旧版 Shared R1、R2 和 D2 的说明保留在[研究接管](#研究接管)及后续章节。

### 准备环境和数据

使用 Python 3.12.9、Linux `libseccomp.so.2` 和[已锁定的离线依赖](../docs/evaluation.md#依赖和授权边界)。数据、模型、评分器和历史缓存均在 Git 之外。**已有完整私有安装可直接跳到联合验收。** 新工作树先将 `PRIVATE_ROOT` 指向可信的完整安装根目录，将 `BASE` 指向与 [基座配置](../configs/base.json) 匹配的本地 Qwen3-4B-Instruct-2507 快照，再运行一次恢复命令。

```bash
python -IB scripts/restore_private.py --source "$PRIVATE_ROOT" --base "$BASE"
```

| 本地目录 | 代码如何使用 |
| --- | --- |
| `data/train/verified_zero_400/v1/` | [train.dataset](../src/kbat/train.py) 校验 `manifest.json`，从 `train.jsonl` 读取 id、题目和核准专家解，按 `order.json` 取批次。`answers.jsonl` 只核对摘要，训练方法看不到答案字段。 |
| `data/benchmarks/<基准>/v1/` | [protocol.roster](../src/kbat/evaluation/protocol.py) 读取固定题单、提示 token、抽样种子和判分目标。目标只用于评分。 |
| `models/` | `location.json` 指向本机基座。`formal400/` 保存封存模型的来源记录和 B1、B2 适配器，`opsd461/` 单独保存旧版模型。 |
| `cache/eval/`、`third_party/` | `formal`、`math` 和 `omni` 的 v1 缓存只读。新增回答与评分写入 `live.sqlite`。两版 Math-Verify 分开安装和校验。 |

从原始归档重建时，依次按[训练数据导入](../docs/training.md#首次准备和恢复)和[评估资源导入](../docs/evaluation.md)操作。正常训练与评估只读项目内已发布的版本。若同一版本摘要不符，保留原件并核对来源，修订时发布新版本。

### 一键联合验收

在已提交且干净的工作树中执行。脚本会打印本次报告路径。

```bash
bash scripts/verify_train_eval.sh --cpu
```

[验收脚本](../scripts/verify.py)先核对真实训练输入、批次和两臂计划，再让独立评估进程直接读取训练端导出的清单，检查两条链路。

- **新清单交接**使用合成损失，在 CPU 上对一组 rank 1 的 LoRA 参数执行一步 AdamW 更新，再由正式保存接口写出 `model.json`。评估端在隔离缓存中验证新权重不会命中 B1，移动目录并改显示名后仍能命中同一权重，删除一个槽后只缺该槽。
- **历史模型复核**由训练端从封存的 B0 基座和 B1、B2 终态导出三份清单。评估端核验实际文件与训练来源，逐槽复核 `formal400` 的 3 × 21,120 条回答并重新聚合，要求生成缺口和冲突均为零。未知判分另计。`full` 只检查扩展评估计划和缓存覆盖。

查看 `runs/integration/<本次目录>/摘要.md` 和 `verification.json`。退出码为 0 且状态为 `CPU_PASS` 表示联合验收通过。若为 `INCOMPLETE` 或 `FAIL`，先查 `error` 和 `commands`，修复后重新运行。`GPU_RUNTIME=NOT_RUN` 表示真实设备加载、正式训练、在线生成和分布式恢复仍待单独授权验证。

### 训练代码与配置

```bash
python -IB scripts/kbat.py audit
python -IB scripts/kbat.py plan --arm B1
python -IB scripts/kbat.py plan --arm B2
python -IB scripts/kbat.py plan --arm B1 --delta configs/train/topology.json
```

`audit` 用本地 tokenizer 复查正式输入和有效 token。`plan` 展开配置，将研究变量差异列在 `logical`，将设备布局差异列在 `hardware`。加 `--out` 指定新的 JSON 文件可同时保存同名 `.diff.md`。两臂从同一 LoRA 初始化出发，按固定顺序训练 400 题两轮，全局批量 8，共 100 次更新。

| 配方 | 学生输入和监督 | 在线采样 | 学习率 |
| --- | --- | --- | --- |
| [B1 · full_opsd](../configs/train/B1.json) | 学生只看题目。冻结基座关闭 LoRA 后作为教师，额外看到完整专家解。沿同一学生回答前缀计算全词表反向 KL，方向为学生到教师。 | 每题次 1 条，最多 4,096 token，共 800 条 | 5e-6 |
| [B2 · full_sft](../configs/train/B2.json) | 学生只看题目，交叉熵覆盖专家解正文、真实 EOS 和换行，排除提示与填充。 | 无 | 5e-5 |

两臂的学习率和采样方式也不同，比较时应按整套配方解释。这里的 B2 与历史 R2 B2 分属不同实验。

1. [methods.py](../src/kbat/methods.py) 的 `Method.encode` 分开构造学生提示和教师上下文或 SFT 目标，`Method.supervision` 返回监督序列与题权重。
2. [runtime.py](../src/kbat/runtime.py) 的 `loop` 按批取题，B1 用当前学生采样。[objectives.py](../src/kbat/objectives.py) 对齐预测位置，按 128 个 token 分块计算损失，先在题内归一化，再按题序汇总梯度。每个全局批只裁剪和执行一次 AdamW 更新。
3. [state.py](../src/kbat/state.py) 的 `verify_state` 核对运行标识、配置、步数和游标。`runtime.loop` 校验提交链和断点摘要，恢复适配器、优化器和随机状态。终态由 [train.save_model](../src/kbat/train.py) 保存适配器和评估清单。仅有评估清单无法恢复优化器，训练与恢复模板见[训练说明](../docs/training.md#未来获准后才执行)。

**只改教师指导时**，在 [methods.py](../src/kbat/methods.py) 新增只接收专家解的纯函数并注册到 `GUIDANCE`。在 [configs/train/](../configs/train/) 新增差异 JSON，`changes` 中填写新 `method_id` 和已注册的 `guidance`，`allow` 只列这两项。保留 B1 和 `pins.json` 原件。参照 [CPU 回归测试](../tests/cpu_regression.py) 在固定轨迹上检查学生提示、指导文本、监督位置和分母。用上面的 `plan --arm B1 --delta` 指向新文件，核对差异后提交并重跑联合验收。详见[配置示例](../docs/training.md#下一次只改教师指导)。

### 从模型清单到 Benchmark 报告

**复查封存模型**时，用 `export` 从已核验的历史终态生成清单。下面先预览 B1 的完整评估缺口，再复用三臂已有判分生成对照报告。每次使用新目录。

```bash
python -IB scripts/kbat.py versions
mkdir -p runs/integration
D=$(mktemp -d "$PWD/runs/integration/review.XXXXXXXX")
python -IB scripts/kbat.py export --out "$D/refs"
python -IB scripts/kbat.py eval --models "$D/refs/B1.json" --suite full --mode plan
python -IB scripts/kbat.py eval --models "$D/refs/"{B0,B1,B2}.json \
  --expect B0 B1 B2 --suite formal400 --mode report
```

**评估新模型**时，将 `MODEL` 设为训练输出 `runs/train/<run_id>/checkpoint-100-<时间戳>/model.json` 的实际路径，直接运行下面的命令。无需再次导出。`--expect` 仅用于按顺序核对已封存的基线身份。

```bash
python -IB scripts/kbat.py eval --models "$MODEL" --suite full --mode plan
```

- **模型身份**由 [handoff.py](../src/kbat/handoff.py) 的 `export` 和 `consume` 共同维护，格式为 `kbat.model/1`。`manifest_sha` 标识清单原文，`weight_id` 绑定基座和适配器文件。适配器路径相对清单解析，迁移时保留相对位置。摘要不符或 LoRA 损坏会停止评估。
- **套件与缓存**由 [protocol.py](../src/kbat/evaluation/protocol.py) 和 [cache.py](../src/kbat/evaluation/cache.py) 处理。一个槽对应一个模型、一道题的一次抽样。`formal400` 保留历史 MATH 先导题。`external` 包含 Omni、MATH500、AIME25 和 AIME26，每模型 17,920 槽。`full` 再加入 6,400 槽训练题再答。生成键绑定权重、提示、种子和解码配置。评分键另含回答、目标和规则版本，改判分规则可以复用原回答。
- **执行与报告**由 [runner.evaluate](../src/kbat/evaluation/runner.py) 调度。`plan` 预览缺口，`verify` 校验回答与终止状态并重新聚合，`report` 复用已有评分，`score` 只补缺失判分。查看 `runs/eval/<run_id>/summary.json`，对照报告另见 `report.md` 和 `contributions.json`。[metrics.py](../src/kbat/evaluation/metrics.py) 按共同可判题配对比较，训练题再答与外评分别报告。各基准的限制和评分口径见[评估说明](../docs/evaluation.md)。

### GPU 验收和正式运行

先确认设备分配和授权。所有工作树使用同一 `KBAT_DEVICE_LOCKS` 目录，`CUDA_VISIBLE_DEVICES` 显式列出获准使用的空闲物理卡号。启动前会检查两次占用和进程，任一检查失败都应等待资源释放。以下命令分别运行，每次使用全新的运行 ID。

**三步验收**保留 100 步配方、恒定学习率和原顺序，仅取前三批。将 `ARM` 设为 `B1` 或 `B2`，默认分别需要 4 张训练卡加 4 张采样卡、4 张训练卡。资源不足时，三个命令均传入同一份仅调整设备数的 `--delta`。先执行计划和前两步，确认进程正常退出、`commit-002.json` 已写入，再独立执行续训。

```bash
ID="smoke-${ARM:?请指定训练臂}-$(date -u +%Y%m%dT%H%M%S%NZ)"
python -IB scripts/kbat.py plan --smoke --arm "$ARM" &&
python -IB scripts/kbat.py train --smoke --arm "$ARM" --run "$ID" --approved-gpu &&
python -IB scripts/kbat.py resume --smoke --arm "$ARM" --run "$ID" --approved-gpu
```

检查 `runs/train/<ID>/` 中的 `reload.json`、`step-*.json`、`timing-*.json` 和 `checkpoint-3-*/model.json`。验收评估在下面所有 `eval` 命令上追加 `--smoke --sandbox "$NS"`，其中 `NS` 是 `runs/integration/` 下全新的绝对目录，三臂共用。只接受 B0 和三步验收清单，固定取 Verified400、Omni、MATH500 各前 4 题、前 2 个种子，不加载历史回答。核验每臂首次缺失 24 条，生成、补判后再次检查应命中 24 条。删除单条记录的测试仅可对该目录的独立副本执行。

**正式训练模板**会运行 100 步，仅供另行授权的实验使用。切换训练臂时重新设置设备列表。若要断点续训，保留原 ID、代码、配置与父清单，将 `train` 改为 `resume`。

```bash
# B1 需要 8 张卡
B1_ID="B1-$(date -u +%Y%m%dT%H%M%S%NZ)"
python -IB scripts/kbat.py train --arm B1 --run "$B1_ID" --approved-gpu
```

```bash
# B2 需要 4 张卡
B2_ID="B2-$(date -u +%Y%m%dT%H%M%S%NZ)"
python -IB scripts/kbat.py train --arm B2 --run "$B2_ID" --approved-gpu
```

**按缺口评估**先将 `MODEL` 指向一个训练端原始清单。下例默认使用正式全套件。预览仅用 CPU，记录输出的 `directory`，核对该目录下 `missing.json` 的运行 ID、权重指纹和缺失键。

```bash
EID="eval-$(date -u +%Y%m%dT%H%M%S%NZ)"
python -IB scripts/kbat.py eval --models "${MODEL:?请设置清单路径}" --suite full --mode plan --run "$EID"
```

仅在获准补齐缺口后，用一张空闲卡执行下一条。`APPROVED` 指向经过核对、保留同一 `run` 和 `weight_id` 且仅包含获准 `keys` 的 JSON 文件。若没有缺口，直接跳到 CPU 评分和汇总。程序会重新核对缓存，跳过已有结果和在途请求。

```bash
python -IB scripts/kbat.py eval --models "$MODEL" --suite full --mode resume \
  --run "$EID" --approval "${APPROVED:?请指定获准范围}" --approved-gpu
```

```bash
# 仅补判已有回答，已有评分时可直接执行最后一条
python -IB scripts/kbat.py eval --models "$MODEL" --suite full --mode score
python -IB scripts/kbat.py eval --models "$MODEL" --suite full --mode report
```

**新增训练配置**在 `configs/train/` 下增加差异文件，通过 `changes` 写变更，通过 `allow` 逐项声明允许变更的字段。仅调整拓扑可直接参照 [topology.json](../configs/train/topology.json)。改变指导或学习率时必须同时指定新的 `method_id`。先执行 `python -IB scripts/kbat.py plan --arm B1 --delta "$DELTA"` 检查差异，正式启动和续跑时传相同的 `--delta "$DELTA"`。新增损失函数或采样机制还需扩展代码并补数值回归，不能只改配置。

## 研究接管

1. 先读本页，再读 [实验与证据](../docs/experiments.md) 和 [环境与资源](../docs/environment.md)。**研究进度只维护在 `docs/experiments.md`**，包括研究问题、历史结果、对照关系、决策依据与后续计划。
2. 从 [Shared R1 分叉表](../docs/experiments.md#可核实的分叉) 确定父状态。研究巩固的 D2 对照 C2，研究直接监督的 E2 对照 A2。两者均从 Shared R1 出发。下方 D2 命令仅演示运行记账。
3. 通过 [只读状态定位](../docs/recovery.md#只读状态定位) 核对原项目 D2 的最新日志和完成回执。不要接管旧作业。新实验使用独立工作树和输出目录。

## 仓库范围

- 已提取训练入口、按题路由、LoRA 与优化器恢复、采样 worker、独立评分、主要分析和必要的共享测试。各阶段保留自己的文件层次。参见 [实验与证据](../docs/experiments.md) 和 [环境](../docs/environment.md)。
- CPU 可检查模块来源、路径、公式、训练组路由和合成评分。GPU、分布式恢复和完整历史报告未在该副本上实测。历史运行与本仓库的验证范围分开记录。
- 接管标签 `snapshot/pre-management` 仅标识本地源码快照。历史报告模板里的固定统计与结论仅供本人私有科研使用。不得公开，也不能把模板文字当作新实验的结果。

## 跨服务器开发

使用有私有仓库权限的 GitHub 账号登录。在新服务器上用 GitHub CLI 克隆。首次发布只同步 main，本机接管标签留在原服务器。

```bash
gh auth login --hostname github.com --git-protocol https --web
gh repo clone Yuran-Li/knowledge-boundary-adaptive-training
cd knowledge-boundary-adaptive-training
git status --short --branch
git rev-parse HEAD
```

仅在未运行实验的开发工作树内同步。先检查工作区，有本地改动时先妥善保存。以下命令中的新分支名可按任务替换。

```bash
git switch main
git fetch origin main
git merge --ff-only origin/main
git switch -c exp/guidance-weighted-grpo
```

每次记录基线 commit、数据版本、父断点和运行 ID。只提交任务文件，跨机器协作前核对目标仓库仍为私有。数据、凭据、模型及历史运行文件通过获授权的独立渠道准备。无权访问旧资源的机器只能做源码级开发。不要在正在运行的工作树中拉取代码或切换分支。

- [第三方来源及恢复](../docs/dependencies.md) 列出许可、外部框架和评分器锁定方式。
- [D2 异常恢复](../docs/recovery.md) 说明如何检查运行身份。普通训练、克隆和自检不会启动守护服务。

## 本机自检

本节仅检查历史 R2 环境。Verified Zero 400 请运行[一键联合验收](#一键联合验收)。

在仓库根运行以下命令。它不加载模型权重，不请求网络服务，也不提交任何作业。

```bash
bash tools/check_cpu.sh
```

新克隆可以把受信任的本地 env 文件路径作为第一个参数。移交到另一台机器时，在仓库外准备资源，并依照 `configs/paths.example.env` 填写未跟踪的 `configs/paths.local.env`。仅在受信任的 shell 配置上执行 source。脚本会清空 PYTHONPATH，使用离线模式、独立解释器和本地 tokenizer。它检查冻结清单的摘要，读取一条记录做原有模板单测，不打印题目。Numina 的合成评分预检原样保留了一个已知不匹配，检查器核对该不匹配集合并显式报告。

## 目录与调用边界

`experiments/numina15_boundary_r2/` 下的 `scripts/` 和 `configs/` 为上游候选抽样、K8、标准训练和验证器接口。其下 `guidance_learning_pilot/` 保存各阶段代码，`guidance_extension_v2/` 保存配对提示生成工具。共享的生成、数字答案类型、取框与判分在 `src/`，合成测试在 `tests/`。没有合并旧的同名脚本。

### 运行记录与工作树

E2 的独立工作树、CPU 封存、授权后接续及恢复见 [E2 工作树和接续](../docs/recovery.md#e2-工作树和接续)。下文仅展示 D2 的记录方式。

仅在获得运行授权并完成资源校验后使用以下准备示例。命令只记录元数据并创建独立的工作树，不执行末尾的命令参数。记录工具拒绝重复 ID、旧目录内的输出及带未提交修改的工作树创建请求。仅记账时，未提交修改会触发警告。第一步在干净开发仓库执行。

```bash
source configs/paths.local.env
unset PYTHONPATH PYTHONHOME
export RUN_ID=example-d2-001
"$KBAT_PYTHON" -IB tools/record_run.py --cpu --worktree --arm D2 --run-id "$RUN_ID" \
  --parent-sha256 e813f2d545a4337bb1d6c24461b6c9e14636da5df8cb179311e467dddcc3d38d -- bash reproduce.sh full
export KBAT_RUN_DIR="$KBAT_RUNS/$RUN_ID/workspace"
export KBAT_ROOT="$KBAT_RUN_DIR"
cd "$KBAT_RUN_DIR/experiments/numina15_boundary_r2/guidance_learning_pilot/phase6a_guidance_credit"
```

`--cpu` 跳过硬件 GPU 清单。正式记录时移除此参数，工具只查询可见设备清单，实际分配仍以调度日志为准。记录中的命令用白名单脱敏。配置捕获范围为所选主臂的 config.yaml，父断点标识取调用者提供的已验证摘要。工作树内的路径模板会展开成本机路径，这些本地差异绝不能回提交。保留原运行工作树和记录用于断点恢复，不要在其中另起新实验。

### 恢复条件

Shared R1 需要完整 round1.pt、匹配的初始化和分叉记录、各 rank 的 RNG、优化器、题目历史、池和顺序。仅有 LoRA 不能恢复。还需要冻结 2,000 题、编码及 bank、模型和 tokenizer、Phase 2 初始适配器核验、Validation 花名册及两套评分资源。D2 还要 R1 训练日志、隔离测试样例、C2 适配器、独立评估缓存及对应历史记录。脚本会照常校验，缺失时停止。运行命令及未迁移条件见实验文档。不要将已启动的旧作业切换到本目录。
