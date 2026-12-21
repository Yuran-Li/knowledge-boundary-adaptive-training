# Knowledge Boundary Adaptive Training

Knowledge Boundary Adaptive Training（KBAT）是工作名称。项目研究如何利用模型的自主解题行为与对外部数学指导的响应，分配监督并调节其强度，改善能力获取、巩固和保留。主线使用 Qwen3-4B-Instruct-2507，在 NuminaMath-1.5 的 2,000 道冻结训练题和 Omni-MATH Validation 上分别评估独立解题表现。论文方法名和最终贡献待定。

## 研究接管

1. 先读本页，再读 [实验与证据](docs/experiments.md) 和 [环境与资源](docs/environment.md)。**研究进度只维护在 `docs/experiments.md`**，包括研究问题、历史结果、对照关系、决策依据与后续计划。
2. 从 [Shared R1 分叉表](docs/experiments.md#可核实的分叉) 确定父状态。研究巩固的 D2 对照 C2，研究直接监督的 E2 对照 A2。两者均从 Shared R1 出发。下方 D2 命令仅演示运行记账。
3. 通过 [只读状态定位](docs/recovery.md#只读状态定位) 核对原项目 D2 的最新日志和完成回执。不要接管旧作业。新实验使用独立工作树和输出目录。

## 仓库范围

- 已提取训练入口、按题路由、LoRA 与优化器恢复、采样 worker、独立评分、主要分析和必要的共享测试。各阶段保留自己的文件层次。参见 [实验与证据](docs/experiments.md) 和 [环境](docs/environment.md)。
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

- [第三方来源及恢复](docs/dependencies.md) 列出许可、外部框架和评分器锁定方式。
- [D2 异常恢复](docs/recovery.md) 说明如何检查运行身份。普通训练、克隆和自检不会启动守护服务。

## 本机自检

在仓库根运行以下命令。它不加载模型权重，不请求网络服务，也不提交任何作业。

```bash
bash tools/check_cpu.sh
```

新克隆可以把受信任的本地 env 文件路径作为第一个参数。移交到另一台机器时，在仓库外准备资源，并依照 `configs/paths.example.env` 填写未跟踪的 `configs/paths.local.env`。仅在受信任的 shell 配置上执行 source。脚本会清空 PYTHONPATH，使用离线模式、独立解释器和本地 tokenizer。它检查冻结清单的摘要，读取一条记录做原有模板单测，不打印题目。Numina 的合成评分预检原样保留了一个已知不匹配，检查器核对该不匹配集合并显式报告。

## 目录与调用边界

`experiments/numina15_boundary_r2/` 下的 `scripts/` 和 `configs/` 为上游候选抽样、K8、标准训练和验证器接口。其下 `guidance_learning_pilot/` 保存各阶段代码，`guidance_extension_v2/` 保存配对提示生成工具。共享的生成、数字答案类型、取框与判分在 `src/`，合成测试在 `tests/`。没有合并旧的同名脚本。

### 运行记录与工作树

E2 的独立工作树、CPU 封存、授权后接续及恢复见 [E2 工作树和接续](docs/recovery.md#e2-工作树和接续)。下文仅展示 D2 的记录方式。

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

## Verified Zero 400 一体化入口

本地集成分支的[训练交接](docs/training.md)和[评估及缓存](docs/evaluation.md)使用项目内受忽略的版本快照。准备好私有安装后运行 `bash scripts/verify_train_eval.sh --cpu`。此入口与上文历史 R2 自检分开，CPU 通过不代表 GPU 已验收。
