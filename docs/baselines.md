# 三条固定基线与一条训练链

[首页](../README.md) · [配置](../configs/kbat1024) · [数据](data.md) · [验收](acceptance1024.md)

## 从实跑到代码

合入前的 `main@e48c611` 已有 400 题的 B1/B2、模型清单、设备锁、分布式梯度归并和外评缓存。工程提交 `39e5d8e` 补齐 1024 的三层配批、G8 路由 B、Native-Minimal、两个底座的一致接口和正式六基准套件。没有把历史 `MZ512` 来源字段当成训练集，也没有沿用 400 的有监督损失。

| 签收证据 | 可追溯提交或来源 | 复用内容 |
|---|---|---|
| 数据构建 | `9c1a8e65` | 正式 loader、固定名单与保护回执 |
| Qwen Phase2 | `790bdd86` | 锁定初态、四训练 rank 和四采样进程、分片归约、每步提交与重启 |
| Gemma P1 | `326d221f` | 语言层权重、BOS 和停止、LoRA 初态、派发前同步、后端对齐及容量检查 |
| Qwen L2 | `0360759c` | 原请求、抽号、前缀、正式评分适配、完整 K 分母与配对 |
| P0 | `a17f3947` | 复用原始 8 抽计数与完整题集定义，保留既有过渡分析，不重新抽样 |
| Native-Minimal、AIME v2、KL 审计 | [来源锁](../configs/kbat1024/data.lock.json) 的 `supplemental`、`drivers` 与 `implementation` | 分离实际评分依赖、限幅与可观测字段 |

原两个快照共同的 `runtime`、`g8`、`phase1_routing` 和目标函数收敛到 [运行循环](../src/kbat/baseline/runtime.py)、[决策与分母](../src/kbat/baseline/routing.py)、[目标](../src/kbat/baseline/loss.py)、[状态](../src/kbat/baseline/state.py)。沿用主线的 `objectives.hidden/aligned/aggregate`、`devices.reserve`、`engine.create`、`handoff.export`。训练器不导入旧工作树。

## 如何阅读一份计划

```bash
python -IB scripts/kbat.py diff --model gemma3-4b-it
python -IB scripts/kbat.py train --model gemma3-4b-it --method m1-f --plan
python -IB scripts/kbat.py train --model qwen3-4b --method grpo --run-id replica-001 --status
```

稳定标识为 `kbat1024/v1/<model>/<method>`。`common.json` 与 `<model>.json` 的 `train`、`<method>.json` 互不覆盖，注册表添加原 `arm` 和 `method_id`。`config` 是实际配方，`fields` 标示来源。完整解析内容、`config_sha`、原生产 commit、文件和顺序都要与对应历史计划一致。`locks.json` 绑定源码和配置，`implementation` 记录该锁的摘要。运行 ID、路径和当前 commit 另存。`committed_slots` 只计已提交批次，运行中的未提交槽不推断为可复用。`uncommitted` 为剩余上界。

同一底座上，去掉两个身份字段，M1 与 M1-F 只差 `kl_direction`。GRPO-only 额外改变 `guidance` 与 `G_distill`，关闭特权支路。训练语义以配置源和下列公式为准。

- 一个 epoch 展示 1,024 道题，64 批，每批 16 个独立 prompt，每题 8 个回答，合计 128 槽，全程 8,192 槽。种子为 `100000 + 8*i + j`，i 是按 order 展开的全局零基题次，j 是组内零基抽号。4K 诊断只在同一原始 token 前缀上异步完成。
- 每个训练 rank 处理题位模 4 的同余组，每卡最多 4 题、32 个单答 microbatch。实际累积数由掩码决定，允许为零。每答对有效预测位置平均，保留真实 EOS 和触顶最后一词，排除提示与 padding。活跃题数 A、题内有效回答数 m 下每答系数为 `1/(A*m)`，四个 rank 梯度求和，不再除以卡数。所有 rank 同步后只做一次全局裁剪和一次 Fused AdamW 更新。
- 学习率按成功更新计，更新前为 `lr × (64 − 已更新数) / 64`。空批写入消费回执，参数、动量、调度器均保持。Gemma GRPO 的第 40 批正是这种情况。`steps` 是消费批次，模型清单另记 `baseline.updates`。
- 在线 8K 的本地奖励只认 1、0、U 未决和 F 技术故障。每槽最多三次尝试。系统性失败终止，独立 F 使该题跳过。无故障且存在正负时只对已判回答做 GRPO。1 对 6 错 1 未决使用 7 答，只有正或只有负且有未决则跳过。全对跳过，确定八错才进入蒸馏，GRPO-only 此时跳过。无部分蒸馏、格式奖励或人工队列。
- GRPO 使用样本标准差，`adv = (r − mean) / (std + 1e-6)`。旧策略取本次更新前同一次 actor 前向的 `lp.detach()`，参考取关闭 adapter 的 B0 裸题前向。对数比限制在 ±20，策略比裁剪 [0.8, 1.2]，负优势二次限制 3。参考项 `d = clamp(ref − lp, −20, 20)`，加 `0.001 × clamp(exp(d) − d − 1, −10, 10)`。不对 Mixed 另做蒸馏。
- 全错时冻结教师关闭 adapter、dropout 和梯度，输入裸题、`wrapper`、核准完整解和学生实际前缀。位置从提示末位对齐到当前回答词之前。取教师 logits Top-128，师生在同一支持集分别做 FP32 log-softmax。学生 p、教师 q，Reverse 逐词用 `p(log p − log q)`，Forward 用 `q(log q − log p)`。逐词只取 `min(贡献, 0.06)` 再求和，保留负项和反向 p 的梯度。限幅后总和可以为负。历史混合步只记录总梯度，无法拆分分支范数或冲突率。

## 底座与运行约束

Qwen3-4B-Instruct-2507 用原生模板，停止 ID 151645/151643。Gemma-3-4B-IT 使用 `093f9f38…` 文本权重映射、BOS 2、回合结束 106 和 EOS 1，检查 34 层的七个投影，禁止视觉层。两者分别锁定配置、权重分片、tokenizer、模板、LoRA 初始指纹和容量。Gemma 的原始 `logits_chunk` 继承 128，实跑预检指定 `effective_chunk=64` 和 wave 8。Qwen 分别为 128 和 16。Gemma 使用 SDPA、vLLM V1 eager、关闭 prefix caching，并在派发前额外核验同步。

生产解释器为 brandon Conda base `/data/yuranli/miniconda3/bin/python`，Python 3.12.9。两底座使用 torch 2.6.0、PEFT 0.15.2、vLLM 0.8.4。Qwen 使用 transformers 5.13.0 与 tokenizers 0.22.2。Gemma 真实执行前核验私有 overlay 的 transformers 4.51.3、tokenizers 0.21.4 和 huggingface-hub 0.30.2。`env` 与 `evidence/environment.json` 记录版本。训练奖励的独立 CPU 子进程只加载固定 math-verify 0.8.0 和 Native-Minimal 的获胜候选选项、别名适配。外评 math-verify 0.9.0 由另一个进程加载。依赖摘要见 [distribution 锁](../configs/eval/dependencies.json)。运行者不需要改动共享环境。

显式执行入口要求八张已分配设备，通过共享私有根的 `runs/locks` 对卡号和空闲状况复查。每次计算前重新做本底座容量预检、有限值、空 rank、空批、同步和至少 4 GiB 空余检查。Gemma 另做零、扰动、恢复及禁用 adapter 对齐。历史 PASS 不用于放行新作业。训练单组互斥，按 `runs/train/1024/<model>/<run-id>/<method>/` 保存 `plan.json`、`experiment_config_diff.md`、`online/`、自动奖励、`step-*`、`timing-*`、`state-*`、`commit-*` 和 `final/model.json`。恢复校验计划、提交链、adapter、Adam 动量、随机状态、采样游标和 LR。遇无结果的 claim 需核账，不自动重复派发。保留原实验服务器的资源准入要求。

## 新增方法时从哪里开始

统一从正式项目的本地 `main` 开发。需要固定本次基线时，以 `kbat-v2.0-cpu-verified` 为起点。先按 [实验协议](experiment_protocol.md) 记录父提交、数据版本、对照方法和预期差异。

以 M1 为父基线，先在新研究分支保存它的 `--plan` 输出，确定唯一变量。固定三臂拒绝覆盖。若未来获准增加第四臂，新增独立实验 ID 和显式差异 JSON，在 `core.py` 的实验注册处派生配方并为新 ID 单设锁和验证，不可让新实验假借封存 run 或跳过旧锁。修改教师信息看 `core.prompt_pair`，更换目标看 `loss.bounded_kl`，分流规则看 `routing.decision`。若只研究 KL 方向，已有 M1-F，无需写代码。

保留数据 loader、`runtime.loop`、`state`、`handoff.export` 和外评接口。在 `tests/regression1024.py` 增加合成断言，比较父子解析配置，确认只有预定差异。固定三臂必须继续通过 CPU 回归。当前没有开放任意超参覆盖或第四种算法，研究扩展需要新增注册与测试。
