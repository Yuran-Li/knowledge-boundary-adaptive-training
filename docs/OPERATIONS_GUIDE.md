# 运行与恢复入口

## 统一候选的磁盘验证

使用干净检出、核准解释器和只读 `KBAT_DATA_ROOT`。以下测试使用合成数据。镜像必须在运行目录之外，恢复目标必须是不存在的绝对路径。正式备份需要独立可靠存储，单机同盘两个目录仅验证协议。

```bash
export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
OUT=$(mktemp -d)
python -IB scripts/candidate.py plan
python -IB scripts/unified.py --method isdpo --run check --through 3 --store "$OUT/live" --backup "$OUT/mirror"
python -IB scripts/candidate.py restore --backup "$OUT/mirror" --store "$OUT/new"
python -IB scripts/unified.py --method isdpo --run check --through 64 --resume --store "$OUT/new" --backup "$OUT/new-mirror"
python -IB tests/numerical/independent_reference.py
python -IB tests/unified/process_recovery.py
```

默认恢复逐文件查 SHA、链、身份及最新状态，损坏即拒绝。主目录损坏但镜像完整时优先正常恢复。若镜像仅末代 `state.pt` 丢失或校验失败，可对 `restore` 显式追加 `--previous-if-corrupt`。仍须有前一代、完整索引、末代提交回执、父链和所需证据。禁止从健康头主动回退或连续跳代。保留原目录及镜像，恢复到另一新目录，续跑使用新镜像。旧的最终交接无效。重放保留原回答、claim、LP 和评分证据，设备禁止补发该批新生成。原提交的所有状态与回执须匹配才能提交，容器序列化字节可不同。漂移或未知在途请求必须停机核查。没有提供跨后端或跨源码恢复。

[真实设备入口](../scripts/candidate.py) 的 `train` 和 `eval` 各自要求独立授权、`--execute` 和分配的八张卡。训练指定 `--method --run --instance --generation`。新运行的 `--store` 和 `--backup` 可按[目录规范](../SERVER_OPERATIONS.md#hybrid-与滚动备份)自动解析，I 系列另需 `--history --isd-layer`，每次准入使用新的已核验私有压力层。恢复追加 `--resume`，保持原身份、历史绑定及策略。满程后由 `eval --store` 校验最终学生并单独评估。GPU 实际执行、Lab 跨机传输和生产切换待验收。

## 只在 Lab 检查静态候选

干净 Git 检出中，沿用已核准的 Python 和只读 KBAT_DATA_ROOT。不要使用 Python 优化模式。以下操作不生成真实回答、不写入正式运行区。

```bash
export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -IB scripts/scientific.py --method m1-f --backend baseline --parameters
python -IB scripts/scientific.py --method isdpo --backend legacy_dynamic
python -IB scripts/scientific.py --method isdpo --backend static_candidate --cpu-demo
python -IB scripts/scientific.py --method isdpo-kbat --backend static_candidate --cpu-demo
python -IB tests/numerical/static_diff.py
python -IB tests/integration/static_cpu.py
```

省略 `--cpu-demo` 只预览。候选演示用固定标签、模拟权重和模拟回答，只在内存中提交一批。旧后端选项仅查看身份。私有对照可另用 `python -IB tests/numerical/contracts.py "$REFERENCE"`，目录约定见[说明](../tests/regression/README.md)。下文生产命令不选择候选。

从本次任务的干净源码快照开始。Lab 需要核准的 Python、[外置资产](data.md)和独立输出目录。先查 `./kbatctl --help`，正式运行前保留计划与代码身份。预览不能证明设备、训练或恢复通过。

## 按任务选择操作

|任务|首个动作|核验依据|
|---|---|---|
|五法预览与回归|`./kbatctl plan --config configs/research/example.json`，再用 `./kbatctl cpu --platform lab`|[日常指南](integration/DAILY_RESEARCH_GUIDE.md)中的配方和回执|
|正式训练与评估|先看 `train --help` 和 `eval --help`，显式传独立 `--store`|[实验管理](integration/EXPERIMENT_MANAGEMENT.md)、[外评协议](evaluation.md)及生产模型的源码身份|
|首次部署|同版本 full、独立 SHA256SUMS 摘要、空目标和预核准主机，先 `deploy --cpu-only`|[部署手册](integration/VAST_DEPLOYMENT_GUIDE.md)、[Stage 1 边界](integration/STAGE1_CODEX_INSTRUCTIONS.md)与随包 FIRST_RENT.md|
|日常代码与迁移|`./kbatctl compat` 核对干净版本和冻结依赖|[开发流程](DEVELOPMENT_WORKFLOW.md)，源码升级和环境更新分开|
|启用增量备份|训练端配 `--export-root --instance --generation`，Lab 用 `backup test` 后 `backup start`|[备份手册](integration/VERIFIED_BACKUP_RESUME.md)的配置、状态和终态核验|
|中断后处理|先区分原任务 `resume` 与跨实例 `recover`，按手册检查身份与父链|在新目录重建，核对 RESTORED 及摘要，防止旧写入者继续提交|
|历史阶段|先[恢复旧树](HISTORICAL_INDEX.md)|[历史排查](recovery.md)只适用对应协议|

## 原三基线常用命令

下文保留原首页的 1024 兼容命令。只适用于完整 Lab 资产与三基线，五法统一入口见[首页](../README.md)。

在 Lab 使用已激活的环境和已设置的 KBAT_DATA_ROOT，保留 `-IB`。以下命令需要完整 Lab 发布层，Qwen 云端精简包不含 Gemma 资产。

```bash
test -d "${KBAT_DATA_ROOT:?请先设置 Lab 私有根}/data"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -IB scripts/kbat.py --help
python -IB scripts/kbat.py data list
python -IB scripts/kbat.py models list
python -IB scripts/kbat.py diff --model qwen3-4b
python -IB scripts/kbat.py train --model qwen3-4b --method m1 --plan
```

查看全部训练计划和验证输入。`plan` 不申请设备、不加锁、不写任务。省略 `--run-id` 查看固定历史运行及已签收槽数。加上新的 ID 可以查看新任务的目录和未提交预算。历史回执不替代新策略的在线回答。

```bash
for model in qwen3-4b gemma3-4b-it; do
  for method in grpo m1 m1-f; do
    python -IB scripts/kbat.py train --model "$model" --method "$method" --plan
  done
done
python -IB scripts/kbat.py data verify --suite all
python -IB scripts/kbat.py train --model gemma3-4b-it --method grpo --cache-only
```

### 交接已有模型与比较成绩

按固定运行 ID 导出，`--out` 是清单文件。导出器校验真实权重和训练配置，清单用相对位置引用 adapter，移动文件后应重新导出。目录相同、身份相同可以重入。以下命令只读已有成绩。

```bash
run=qwen1024-phase2-native-minimal-b-g8-8k-level1-v1
refs=runs/integration/refs-1024-v1/qwen3-4b
for method in initial m1 m1-f grpo; do
  python -IB scripts/kbat.py export --model qwen3-4b --method "$method" --run-id "$run" --out "$refs/$method.json"
done
python -IB scripts/kbat.py eval --model-manifest "$refs/m1.json" --suite level1 --plan
python -IB scripts/kbat.py eval --model-manifest "$refs/"{initial,m1,m1-f,grpo}.json --suite level2 --cache-only --no-rescore
```

Gemma 的运行 ID 为 `gemma3-4b-it-1024-p1-native-minimal-b-g8-8k-level1-v1`。完整示例和分母见 [外评](evaluation.md)。`summary` 用百分数表示成绩，`*_n` 是各指标有效题数，`*_total` 是正确抽数或覆盖题数。四个原封存模型一起传入时核对全部原表和 `pairs`。有缺口时先查 `models.*.missing`、`score_gaps`，不会把缺失当成零。

### 一键 CPU 回归

```bash
python -IB scripts/kbat.py verify --cpu
# 等价的仓库脚本
bash scripts/verify_train_eval.sh --cpu
```

运行一个即可。每次生成独立的 `runs/integration/1024-*/`，内含 `摘要.md`、`verification.json`、六份解析计划、八份真实清单、四份评估报告、导入和访问记录。会读取完整权重做 SHA-256 校验，耗时取决于私有盘。通过标识是 `CPU_PASS` 和 `GPU_RUNTIME=NOT_RUN`。缺证据或不一致会非零退出。此命令不运行模型、判卷或任何 GPU 预检。
