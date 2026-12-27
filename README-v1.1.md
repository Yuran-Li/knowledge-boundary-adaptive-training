> 历史协议，适用于 v1.1 的 400 题版本。当前 1024 入口见 [README](README.md)。需要复核原环境时，请在对应历史工作树运行。原 CPU 自检保留为 `python -IB scripts/verify.py`，其中含旧判分流程。

# Knowledge Boundary Adaptive Training

## 1. 项目简介

KBAT 研究如何根据模型独立解题与接受指导时的表现分配数学监督。当前统一入口支持 Qwen3-4B-Instruct-2507 的 **Full-solution OPSD（B1）** 和 **SFT（B2）**。两者共用训练数据与 LoRA 交接格式。先用 `plan` 算清预算，再训练，最后将生成的 `model.json` 原件交给独立评估器。

[常用命令速查](docs/quick-reference.md) · [训练配置示例](configs/train/study.json) · [评估配置示例](configs/eval/study.json) · [旧方法与入口审计](docs/training.md#入口审计)

## 2. Quick Start

在 VS Code 或 Codex 中打开 **`knowledge-boundary-adaptive-training` 项目根目录**。本机的 `main` 已包含 v1.1。本文的路径均相对本目录，所有命令均在这里用 Bash 执行。训练、评估与自检不需要进入其他工作树。

使用 Linux、`libseccomp.so.2`、Python 3.12.9 和[已核对的依赖版本](docs/evaluation.md#依赖和授权边界)。本机使用已准备的 Conda `base` 环境，其他机器请激活安装相同依赖的环境。

```bash
conda activate base
python -V
python -IB scripts/kbat.py --help
```

**本机已备齐私有资源，可直接运行下一节的 CPU 示例。** 基座快照由 `models/location.json` 定位，数据、adapter、评分器和历史缓存分别在 `data/`、`models/`、`third_party/` 和 `cache/eval/`。Git 不包含这些私有资源。仅在新机器首次安装时先设 `PRIVATE_ROOT` 为可信完整安装根目录，`BASE` 为符合 [configs/base.json](configs/base.json) 的本地快照目录，执行一次下列命令。

```bash
python -IB scripts/restore_private.py --source "${PRIVATE_ROOT:?指定已有安装}" --base "${BASE:?指定基座快照}"
```

**最短 CPU 示例**。训练 `plan` 的 `budget` 给出预算。评估 `plan` 预览 MATH500 首个种子的缓存覆盖，`report` 重算已有成绩。输出 JSON 中的 `directory` 指向各自的运行目录。

```bash
python -IB scripts/kbat.py plan --arm B1
python -IB scripts/kbat.py eval --initial --benchmarks MATH500 --samples 1 --mode plan
python -IB scripts/kbat.py eval --initial --benchmarks MATH500 --samples 1 --mode report
```

完整自检要求 Git 工作树干净。它会校验冻结数据、顺序和数值回归，让独立评估进程读取训练端新导出的 CPU 微型模型，并复核历史三臂共 63,360 个回答。查看 `runs/integration/<时间>/摘要.md` 和 `verification.json`，应为 `CPU_PASS`。CPU 自检不会加载 GPU 模型或生成新回答。

```bash
python -IB scripts/verify.py
```

## 3. Supported Methods

| 选择 | 定义 | 文件和状态 |
|---|---|---|
| B0 / `eval --initial` | 冻结的初始模型，只看题目 | [基座](configs/base.json)，用于评估和 B1 教师 |
| `--arm B1` | 当前学生在线采样，关闭 adapter 的教师看完整专家解，在学生回答位置计算全词表 reverse KL | [B1.json](configs/train/B1.json)，统一训练、恢复、评估 |
| `--arm B2` | 裸题条件下对专家解正文、EOS 和换行计算 CE | [B2.json](configs/train/B2.json)，统一训练、恢复、评估 |
| O461 | 历史 461 题 OPSD 终态 | `--adapter models/opsd461` 可评估，旧训练见[入口审计](docs/training.md#入口审计) |
| 历史 GRPO / RLVR、阶段性路由实验 | 旧 verl 或阶段专用训练流程 | [脚本和实际配置](docs/training.md#入口审计)，未注册成 `--arm`，不能直接用旧 .pt 续训 |

`kbat-v1.0` 的默认配方已完成真实 GPU 2+1 步 smoke 与独立评估。研究参数扩展以 CPU 回归和原 GPU 产物回放核验。未对每种参数组合或完整 100 步做 GPU 验证。

## 4. Training

**配置优先级从高到低**为显式 CLI、`--config` 指向的扁平 JSON、旧版 `--delta`、`--arm` 对应的冻结文件。JSON 用 `snake_case`，CLI 把下划线换成连字符。复制 [study.json](configs/train/study.json) 修改，或只写 `{"arm":"B2","learning_rate":0.00003,"epochs":1}`。不要编辑 B1/B2 和 pins，也不要把完整冻结文件传给 `--config`。改变科学参数时自动生成 `study/...` 方法 ID，亦可指定唯一 `--method-id`。一次对照尽量只改一个因素。

`plan`、`train`、`resume` 走同一解析逻辑。计划不申请设备、不加载模型权重。自定义数据、长度或指导会用本地 tokenizer 检查上下文。检查 `budget`、`logical` 和 `hardware`。用 `--out` 另存新文件及同名 `.diff.md`，避免放进未来的训练目录。

```bash
B1_ID="B1-$(date -u +%Y%m%dT%H%M%S%NZ)"
B2_ID="B2-$(date -u +%Y%m%dT%H%M%S%NZ)"
python -IB scripts/kbat.py plan --arm B1 --run "$B1_ID" --out "runs/plans/$B1_ID.json"
python -IB scripts/kbat.py plan --arm B2 --run "$B2_ID" --out "runs/plans/$B2_ID.json"
```

**以下 train、resume 和生成命令会使用 GPU**。在同一个 Bash 会话按需执行。先取得空闲设备分配，将 `B1_GPUS`、`B2_GPUS` 设为相应数量的物理卡号，逗号分隔，无空格，训练卡在前。本机统一使用本项目根目录下的 `runs/locks/`。其他设备分配环境可预先指定共用的 `KBAT_DEVICE_LOCKS`。程序检查可见范围、空闲状态和互斥锁。一次运行使用一个新 ID，已有目录会拒绝创建。

```bash
export KBAT_DEVICE_LOCKS="${KBAT_DEVICE_LOCKS:-$PWD/runs/locks}"
CUDA_VISIBLE_DEVICES="${B1_GPUS:?分配4张训练卡和4张采样卡}" python -IB scripts/kbat.py train --arm B1 --run "${B1_ID:?先生成计划}" --approved-gpu
```

```bash
CUDA_VISIBLE_DEVICES="${B2_GPUS:?分配4张训练卡}" python -IB scripts/kbat.py train --arm B2 --run "${B2_ID:?先生成计划}" --approved-gpu
```

## 5. Hyperparameters

表中给出研究配置键。示例参数接在 `plan --arm B1` 或 `plan --arm B2` 后，需要生效时原样带到 `train`。标为固定或推导的项目没有独立开关，未知选项、错误类型和不适用的组合会被拒绝。

| 参数名 | 默认值 | 实际含义 | 适用方法 | 修改示例 |
|---|---|---|---|---|
| model / parent | Qwen3-4B-Instruct-2507 / 无 | 基座 revision 固定，可另选兼容父 adapter | 两者 | `--parent "$MODEL"` |
| dataset | verified_zero_400/v1 | 训练集版本 | 两者 | `--dataset algebra/v1` |
| seed | 42 | 每轮连续洗牌的随机源，初始化固定 42 | 两者 | `--seed 43` |
| epochs / max_steps | 2 / 无上限 | 轮数和额外步数上限 | 两者 | `--epochs 3 --max-steps 80` |
| global_batch_size | 8 | 每次更新的独立题数 B | 两者 | `--global-batch-size 16` |
| micro_batch_size_per_gpu / gradient_accumulation_steps | 1 / 默认 2 | 每卡每次 1 条序列，每卡累计条数按下式推导 | 两者 | 固定 / 推导 |
| learning_rate | B1 5e-6，B2 5e-5 | AdamW 基准学习率 | 两者 | `--learning-rate 3e-6` |
| optimizer / weight_decay | AdamW / 0.01 | betas=(0.9,0.95)，eps=1e-8 | 两者 | 优化器固定，`--weight-decay 0.02` |
| warmup_steps / lr_scheduler | 0 / constant | 预热步数与调度方式 | 两者 | `--warmup-steps 5 --lr-scheduler linear` |
| max_grad_norm | 1.0 | 汇总梯度后裁剪一次 | 两者 | `--max-grad-norm 0.5` |
| LoRA rank / lora_alpha / dropout | 64 / 128 / 0 | 7 个投影层，基座 BF16，adapter FP32 | 两者 | 仅 `--lora-alpha 64` |
| max_prompt_length | 262144 的额外上限 | 裸题模板化后的 token 数，超限报错，不截断 | 两者 | `--max-prompt-length 2048` |
| max_new_tokens | 4096 | 每条学生回答上限，即在线 response length | B1 | `--max-new-tokens 2048` |
| group_size / rollout_seed | 1 / 100000 | 每道题的学生回答数 G，按步和槽递增种子 | B1 | `--group-size 2 --rollout-seed 200000` |
| temperature / top_p / top_k | 0.7 / 0.8 / 20 | 学生解码参数，蒸馏温度固定 1 | B1 | `--temperature 0.6 --top-p 0.9 --top-k 30` |
| train_gpus / rollout_gpus | B1 4+4，B2 4+0 | 训练并行度 D 与采样进程数 R，各可选 1、2、4，TP 固定 1 | 两者，B2 禁传采样参数 | `--train-gpus 2 --rollout-gpus 2` |
| rollout_batch_size | B×G/R，默认 2 | 单个采样进程每次提交的序列上限，不能超过分片 | B1 | `--rollout-batch-size 1` |
| guidance / normalization | full / token→trajectory→question | 教师指导仅注册 full，先做序列内 token 平均，再等权平均 | B1 指导，两者归一化 | `--guidance full`，归一化固定 |
| checkpoint_interval | 无额外间隔 | 每步滚动恢复状态，每轮保留状态，最终导出 adapter | 两者 | `--checkpoint-interval 10` 额外保留状态并导出 |
| run_name / output_dir | 运行 ID / runs/train | 展示名与父目录，指定 `--run` 时以该 ID 建目录 | 两者 | `--run-name lr3 --output-dir runs/train/studies` |

**训练预算怎么算**。N 是训练集题数，E 是轮数。每轮洗牌后每题出现一次，要求 N 能被 B 整除，B 能被 D 整除，1 ≤ B ≤ 32。每轮 N/B 步，总更新步数 S = min(E × N/B, max_steps)，没给上限就按完整轮次执行。训练题次为 S × B，一题跨轮出现多次。截断发生在整步边界。调度器也用 S 步，预热 W 必须小于 S。第 i 步从 1 开始，预热乘 i/W，之后 constant 乘 1，linear 乘 (S−i+1)/(S−W)。

| 场景（N=400，E=2，D=4） | 每步独立题 | 每步生成 / 监督序列 | 每卡累计 | 更新步数 | 题次 | 总 rollout |
|---|---:|---:|---:|---:|---:|---:|
| B1 默认 | 8 | 8 / 8 | 2 | 100 | 800 | 800 |
| B1，B=16 | 16 | 16 / 16 | 4 | 50 | 800 | 800 |
| B1，G=2 | 8 | 16 / 16 | 4 | 100 | 800 | 1600 |
| B2 默认 | 8 | 0 / 8 | 2 | 100 | 800 | 0 |

- OPSD 每步 B×G 条，要求 B×G ≤ 32 且能被 R 整除。每卡依次计算 B×G/D 条梯度，按序汇总，单优化器更新一次。提高 G 会增加采样、教师计算和反向开销，更新数不变。多卡共享梯度缓冲约需 (B×G+1)×504 MiB 的共享内存。学生提示加回答预算 ≤8192，教师上下文加回答预算 ≤262144。
- SFT 每卡 B/D 条专家序列，提示加完整目标 ≤262144，不截目标，不接受 `group_size` 或解码设置。旧 GRPO 的 G=4 用于组内优势估计，不能把 OPSD 的多回答等权平均解释为 GRPO。
- `--smoke` 单独固定前 2 步加恢复 1 步，`smoke_budget` 给出实际范围，保留正式 100 步调度定义。普通短训练使用 `--max-steps`。

## 6. Common Experiment Examples

每行可以单独预览。配置示例本身同时更改多个变量，适合熟悉接口。单因素对照建议从冻结臂开始。

```bash
python -IB scripts/kbat.py plan --arm B1 --learning-rate 3e-6
python -IB scripts/kbat.py plan --arm B1 --global-batch-size 16 --group-size 2 --epochs 3 --max-new-tokens 2048
python -IB scripts/kbat.py plan --arm B2 --global-batch-size 16
python -IB scripts/kbat.py plan --arm B1 --group-size 2
python -IB scripts/kbat.py plan --arm B2 --epochs 3 --max-steps 120
python -IB scripts/kbat.py plan --arm B1 --train-gpus 2 --rollout-gpus 2
python -IB scripts/kbat.py plan --arm B2 --train-gpus 1 --run-name sft-small
python -IB scripts/kbat.py plan --config configs/train/study.json --learning-rate 2e-6
```

**新数据集**。将已核准训练文件放在新的 `data/train/algebra/v1/train.jsonl`，每行恰有 `id`、`problem`、`verified_solution` 三个非空字符串，ID 唯一。禁止符号链接。按版本新增目录，保留原文件。内容摘要和批次顺序会写入计划。新数据的质量与评估集重叠需自行审查。

```bash
python -IB scripts/kbat.py plan --arm B2 --dataset algebra/v1 --epochs 1
```

**一次定义参数再训练**。以下三段共享 Bash 变量。第二段在已有设备分配时执行，第三段仅用于同一任务中断后的恢复。

```bash
RID="study-$(date -u +%Y%m%dT%H%M%S%NZ)"
args=(--config configs/train/study.json --run "$RID" --run-name lr2 --learning-rate 2e-6 --output-dir runs/train/studies)
python -IB scripts/kbat.py plan "${args[@]}" --out "runs/plans/$RID.json"
```

```bash
CUDA_VISIBLE_DEVICES="${B1_GPUS:?指定8张卡}" python -IB scripts/kbat.py train "${args[@]}" --approved-gpu
```

```bash
CUDA_VISIBLE_DEVICES="${B1_GPUS:?指定8张卡}" python -IB scripts/kbat.py resume "${args[@]}" --approved-gpu
```

`resume` 校验原计划、提交、数据、父清单与游标，恢复最近已提交步的参数、优化器、调度和 RNG。已完成的目录不可续写。要从兼容权重开始新实验，使用新 ID 和 `--parent "$MODEL"`，优化器重新初始化，rank、alpha 和目标层必须匹配。

## 7. Evaluation

`--initial` 选择 B0。`--models` 接一个或多个训练端原始清单。`--adapter` 可指向含清单的 checkpoint 目录，或已封存的 `models/formal400/B1`、`models/formal400/B2`、`models/opsd461`。不要只拷贝清单或传裸 PEFT 权重。下列操作均为 CPU，`report` 只重聚合已有评分，`plan` 预览缺口。

```bash
python -IB scripts/kbat.py eval --initial --benchmarks Omni MATH500 --samples 1 --mode report
python -IB scripts/kbat.py eval --initial --adapter models/formal400/B1 --config configs/eval/study.json --samples 1 --mode report
python -IB scripts/kbat.py eval --initial --benchmarks MATH500 --samples 2 --temperature 0.6 --top-p 0.9 --max-new-tokens 2048 --cache-namespace newdecode --mode plan
```

训练完成后用 `complete.json` 中的 `path` 取最终清单，或把 `MODEL` 直接设为任一 `checkpoint-*/model.json` 的路径。

```bash
MODEL=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["path"])' "runs/train/${B1_ID:?指定已完成的B1运行}/complete.json")
python -IB scripts/kbat.py eval --models "$MODEL" --suite full --mode plan
python -IB scripts/kbat.py eval --adapter "$(dirname "$MODEL")" --benchmarks MATH500 --samples 1 --mode report
```

| 选择 | 原生每题采样 K | 每条最大新 token |
|---|---:|---:|
| Verified400 | 16 | 4096 |
| Omni、MATH500、pilot | 8 | 16384 |
| AIME25、AIME26 | 32 | 16384 |
| Legacy | 8 | 4096 |

`--suite` 可选 [formal400](configs/eval/formal400.json)（默认，含 pilot）、[full](configs/eval/full.json)、[external](configs/eval/external.json)。也可改用 `--benchmarks`，两种选择互斥，pilot 和 MATH500 不能同时选择，Legacy 单独运行。默认 temperature=0.7、top_p=0.8、top_k=20。`--samples K` 取前 K 个固定种子，K 和 `--max-new-tokens` 不能超过所选各项的最小原生上限。K=1 时双抽指标不可用。评估单 GPU，TP=1。

**缓存与增量评估**。默认复用兼容封存回答和本地增量库。权重、提示 token、种子、抽次、模板、解码、引擎或长度变化会隔离相应槽。增加 K 只多请求新增种子。改变判分规则需新评分版本。想完全隔离历史回答就用全新的 `--cache-namespace 名称`，后续四个阶段都保持同名。`--output-dir` 只影响报告位置。

1. 单模型先建计划。检查 `missing.json` 中的 run、weight_id 和 keys。只将获准生成的键保留在独立 JSON 文件里，路径设为 `APPROVED`。无缺口直接跳到第 3 步。
2. 用同一计划 ID 执行 `resume`。它只对批准范围内当前仍缺失的槽申请生成。`EVAL_GPU` 填一张已分配的物理卡号。inflight、冲突或待复核的回答需核查，不能重发。
3. `score` 只补已有回答缺失的判分。`report` 用新报告目录重新统计。生成摘要中的缺口计数来自生成前扫描，以后续报告为准。

```bash
EID="eval-$(date -u +%Y%m%dT%H%M%S%NZ)"
ev=(--models "${MODEL:?指定原始清单}" --benchmarks MATH500 --samples 1 --output-dir runs/eval/studies)
python -IB scripts/kbat.py eval "${ev[@]}" --mode plan --run "$EID"
cat "runs/eval/studies/$EID/missing.json"
```

```bash
CUDA_VISIBLE_DEVICES="${EVAL_GPU:?指定1张卡}" python -IB scripts/kbat.py eval "${ev[@]}" --mode resume --run "$EID" --gpu-id "$EVAL_GPU" --approval "${APPROVED:?指定批准清单}" --approved-gpu
```

```bash
python -IB scripts/kbat.py eval "${ev[@]}" --mode score
python -IB scripts/kbat.py eval "${ev[@]}" --mode report
```

## 8. Results and Reproducibility

| 位置（可替换父目录） | 记录内容 |
|---|---|
| `runs/train/<ID>/` | `plan.json` 和 `experiment_config_diff.md` 记录基座、父身份、数据版本、文件摘要、预算与差异。`training.jsonl`、`step-*.json` 记录损失、学习率、梯度范数、用时和批次 |
| 同一训练目录 | `commit-*.json` 指向恢复状态，`state-*.pt` 轮转，`epoch-*.pt` 或 `saved-*.pt` 持久保留。`checkpoint-<步>-<时间>/model.json` 随 adapter 导出，`complete.json` 记录终态 |
| `runs/eval/<ID>/` | `config.json`、`models.json`、`reference-*.json`、`slots-*.jsonl`、`summary.json`，报告模式另有 `report.md` 和 `contributions.json` |
| 训练和评估各自目录 | `invocation-*.json` 记录 ID、名称、Git 提交、命令、配置原文、CLI 覆盖和解析结果。`status.json` 为最近状态，`events.jsonl` 追加事件。强制退出可能停在 running，核查进程与提交链 |
| `cache/eval/` | 封存库只读，新增回答与评分写 `live.sqlite`。独立库位于 `runs/integration/eval-cache/<名称>/` |

比较两个已评估的 checkpoint 时，给 `MODEL_A` 和 `MODEL_B` 指定两份原始清单，保持与生成时相同的套件、种子数、长度和缓存空间。

```bash
python -IB scripts/kbat.py eval --models "${MODEL_A:?清单A}" "${MODEL_B:?清单B}" --benchmarks MATH500 --samples 1 --mode report
```

先看 `summary.json` 的 hit、missing、score_only、unknown 和共同可判题数 n。n=0 时没有可比较的成绩。报告分别列全模型共同题及两两共同题。Avg 是逐题正确率均值，Pass 是至少答对一次的题占比。自然终止指标还要求真 EOS。两两差值为后一个模型减前一个模型。配对 bootstrap 按题重采样 10,000 次，区间不含重训波动。Verified400 反映训练题再答，Omni 曾用于研究决策，两者都应与其他外评分开解读。

## 9. Adding a New Method

以只改变 OPSD 教师指导为例，先记录父模型、对照、唯一变量与指标。

1. 在 [methods.py](src/kbat/methods.py) 写一个接收专家解并返回字符串的纯函数，加入 `GUIDANCE`。`Method.encode` 只将它注入教师上下文，学生和采样器只看裸题。`Method.supervision` 控制监督序列与权重。
2. 新建 `configs/train/my-guide.json`，内容如 `{"arm":"B1","method_id":"study/my-guide","guidance":"my_guide"}`，其中 `my_guide` 必须先注册。沿用第 6 节的 `--config` 流程。只改名称不会改变算法。
3. 若要改变 loss，先检查 [objectives.py](src/kbat/objectives.py) 的 `qloss`、`aligned`、`update_question` 和 `aggregate`。新增目标需要在 [methods.py](src/kbat/methods.py) 和 [budget.py](src/kbat/budget.py) 明确分派与校验，还要让 [runtime.py](src/kbat/runtime.py) 主进程和分片使用相同逻辑。新增训练臂还需扩展 [CLI](scripts/kbat.py)、[选项校验](src/kbat/options.py)、[配方加载](src/kbat/train.py) 及 pins。
4. 参考 [数值回归](tests/cpu_regression.py) 和 [预算回归](tests/research_options.py) 加入固定轨迹、学生输入隔离、mask、梯度分母、恢复和默认臂断言。先做下列 CPU 测试，提交后在干净工作树运行第 2 节一键验收。
5. 继续通过 `train.save_model` 与 [handoff.py](src/kbat/handoff.py) 输出 `kbat.model/1`。兼容基座和 adapter 的新方法可直接按第 7 节评估。新模型结构、教师、优化器、LoRA rank/dropout、TP、归一化、RL 奖励、KL 系数、优势估计和策略裁剪都需要改代码并补测试。

```bash
mkdir -p runs/integration
D=$(mktemp -d "$PWD/runs/integration/regression.XXXXXXXX")
python -IB scripts/isolated.py "$D/trace.json" tests/offline_cases.py "$D"
```

## 10. Repository Structure

- [scripts/kbat.py](scripts/kbat.py) 是入口。[configs/train](configs/train) 与 [configs/eval](configs/eval) 分开管理训练和评估。
- [src/kbat](src/kbat) 管理训练、设备、断点与模型交接。[evaluation](src/kbat/evaluation) 管理题单、缓存、生成、评分和统计。
- `data/train`、`data/benchmarks`、`models`、`third_party` 保存私有输入，`runs` 保存运行输出。历史流程在 [experiments](experiments)，回归测试在 [tests](tests)。

## 11. Advanced Documentation

[训练、迁移与历史方法](docs/training.md) · [评估协议和环境](docs/evaluation.md) · [研究进度与结果](docs/experiments.md) · [实验控制协议](docs/experiment_protocol.md) · [原版接管说明](docs/legacy-readme.md) · [D2/E2 恢复](docs/recovery.md) · [跨服务器迁移](docs/environment.md) · [Git worktree 与历史资源](docs/legacy-readme.md#运行记录与工作树)
