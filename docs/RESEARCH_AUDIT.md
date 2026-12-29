# 五种方法的科研实现审计

**审阅对象**　审阅候选的生产路径和两套派生后端。W/ 定义见[导读](RESEARCH_CODE_GUIDE.md)。

## 阶段专用控制器的边界

预审发现 R3 只接受补评和剩余任务，导致通用 tests/v2_lab.py 对 grpo 查询预算时报错。发布候选沿用通用五法配置与 1、1、2、2 六批上限，独立保存执行状态，纳入超时、交接和隔离修复。旧补验专用入口与账本仅保留在私有审计目录。Lab 联合回归已在整合代码上通过。

## 十二个问题逐项回答

### 1. 是否真正共享同一个判分器？

**是，就训练判分实现而言。** 基线在 `src/kbat/baseline/worker.py:36–82` 直接调用 `baseline/native.py`。`research/isdpo/adapter.py:21–52` 把目标进程的 `n` 绑定到同一模块，校验源文件摘要与解析、验证参数，实际执行 `native → tag → relevant → surface → adapt`。两边都允许缓存，相同规则并不要求相同进程或同一份缓存。`baseline/protocol_guard.py:verify` 锁定输入与依赖。外评有独立评分路径。

### 2. 是否真正共享 Router B/1？

**是。** 基线直接导入 `src/kbat/router_b.py`。`research/isdpo/build.py:9–24` 把同一源码写到 `W/phase1_routing.py`，`adapter.py:overlay` 校验摘要。`variant.py:compose_worker` 对匹配版按全错与否选策略。`classify`、掩码和分母共用，`POLICIES` 控制全错动作、方向和优势。标签 U 不补零，含 F 的组整题跳过。全批 F 在判分层直接报错。

### 3. GRPO 是否已经统一模块化？

**算子已统一，保留两种配方。** `src/kbat/grpo.py:9 policy` 是唯一策略损失来源。`baseline/loss.py:update_question` 直接调用。`research/isdpo/variant.py:65–108` 将模块原文嵌入 `W/bikl.py`，由 `verify_mixed` 检查代码段摘要和文件身份。优势在 B/1 计算，最终归约仍由各后端承担。`policy_loss` 只返回策略项和未加权参考项，实际训练使用 `policy` 返回的总项。

### 4. 原始 I-SDPO 是否完整保留？

**保留原始科研配方和独立入口，工程代码经过适配。** `isdpo` 对应原版身份、中心化优势、无参考 KL、无负优势双重裁剪、完整解 EMA 双向蒸馏。`records.py:91–100` 锁定原版配置摘要，`build.py:install` 有旧计划及数值对照。判分进程、共享算子与部署绑定已变更。没有证据将此扩大为原工程逐字一致、历史训练完整重跑，或旧暂停断点可直接跨代次恢复。

### 5. I-SDPO-KBAT 与原版到底有哪些差异？

**科研配方差异只在混合题及方法身份。** `records.py:99–110` 和 `variant.py:129 matched_plan` 约束差异。匹配版用样本标准差加 $10^{-6}$、负优势上限 3、参考系数 0.001、对数比及参考估计截断，混合题多一次裸题 B0 前向。原版和匹配版的全错蒸馏一致。

**另外有执行差异。** `variant.py:compose_worker` 为 `W/g8.py:bind` 加入非首批提前返回，原版逐批检查历史复用资格。两者都要求首批共享。`adapter.py:patch_matched` 调整探针、审计、梯度统计与报告，评估身份及恢复身份分开。不能用旧 `arm` 字符串区分两者。

### 6. 是否存在重复训练主循环？

**有两套正式循环。** 三基线复用 `src/kbat/baseline/runtime.py:551 loop`。两种 I-SDPO 共用 `W/runtime.py:605 loop` 派生的 `W/stage0d_formal.py`。采样、判分回执、参数优化、同步和提交的控制流程有重复。I-SDPO 另有采样概率补算、EMA、梯度门控。短测版由 `portable/isd_adapt.py:limited` 派生，不再算一种科研算法。

### 7. 不同入口会不会调用不同的科研实现？

**会，取决于入口与方法。** `kbatctl → research/job.py:main` 为三基线转入 `scripts/kbat.py`，为 I-SDPO 转入 `research/target.py`。前者的现代参数与直接调用三基线一致。`src/kbat/baseline/cli.py:9 current` 及 `scripts/kbat.py:main` 的旧分支可转到历史实现。`smoke` 受单独预算和阶段身份约束，不能用可短测的方法清单代替五法注册表。

### 8. 是否存在写了但不直接生效的配置？

**有。** 应区分数值一致但由代码固定、运行时被更具体的字段覆盖、仅用于身份或记录三种情况。以下取实际读取点，未修改参数做训练试验。

|字段|决定行为的代码|审计判断|
|---|---|---|
|`grpo.ratio、low_var_kl、negative_dual_clip、eps_after_std`|`src/kbat/grpo.py:policy` 与 `router_b.py:decide`|数值写在算子中，配置用于锁定配方，改 JSON 不会自动传入算子|
|`G_distill`|`router_b.py:classify、decide` 和两边 `jobs`|八个 0 全选，纯 GRPO 全跳过。没有按该字段再抽若干答|
|`logits_chunk`、`rollout_concurrency`|`baseline/execution.py:prepare` 设置 `effective_chunk、wave`，`loss.py:63` 与 `engine.py:create` 读取环境|Qwen 为 128/16，Gemma 为 64/8。共同配置中的 128/16 不能直接外推至 Gemma|
|`isdpo-kbat.json` 中 `ema_new、is_max、entropy_beta`|`research/isdpo/build.py:27–38` 构建两种方法时均从 `isdpo.json` 注入|两份值一致，匹配版受相等校验约束，不能在匹配版单独调节|
|`sdpo_lambda=1`、`kl_direction`、`loss_k=128`|`W/bikl.py:combine` 与 `kernel.py:directions、target`|直接相加、显式等权、固定前 128 项。均非动态调参接口|
|`sampling` 与 `lora`|`baseline/runtime.py:setup、sampler`|关键值以常量传入，配置也参与身份或一致性检查|
|`K_screen`、`K_eval`|`loader.dataset`、`baseline/evaluation.py:evaluate`|前者描述历史筛题，外评抽数取各级别基准表。都不控制在线 G8|

`research/control.py:139 resolve` 仅放行名称、方法、底座、父标识和评估套件。`records.verify_bindings` 还拒绝科研变量的环境覆盖。上述发现并不说明当前锁定的数值已经漂移。

### 9. I-SDPO 是否确实没有逐词项 KL Clip？

**两版的 SDPO 均没有。** `kernel.py:21 terms` 对前 128 项重新归一后直接求双向和。`ratio` 的 2 限制 IS，`bikl.clip` 的 0.1 限制全局梯度，匹配版 `grpo.policy` 的参考项另有限制。只有基线 `loss.py:132 bounded_kl` 用 `raw.clamp_max(0.06)` 截蒸馏词表贡献。

### 10. 双向 KL 是否显式计算两个方向并等权相加？

**是。** `research/isdpo/kernel.py:5–11 directions` 分别计算 $F=D_{KL}(q\|p)$ 与 $R=D_{KL}(p\|q)$，取 $0.5F+0.5R$。另一个等价式只用于 `terms.compare` 的数值核验。两方向都使用教师选出的同一支持集。等权指方向系数，不保证两个方向的梯度范数相等。

### 11. RQ3 是否只需扩展教师知识分配模块？

**不足。** 仅在研究变量层面可以限定为教师输入。当前没有跨后端统一的分配接口。必须按父方法处理提示构造、注册、独立锁、实验身份、评估与恢复兼容性。如果分配需要看到采样结果，还要把构造位置从批前移到路由之后。详见[导读第 18 章](RESEARCH_CODE_GUIDE.md)。

### 12. 哪些历史代码已经不在正式执行路径？

- 外层 `src/kbat/train.py、runtime.py、methods.py` 的历史 B1/B2 路径不负责五法训练。还原树中的同名文件仍可能执行。
- 外层 `src/kbat/objectives.py:qloss、update_question` 的旧全词表目标不在当前三基线调用链，`hidden、aligned、aggregate、unpack` 仍被复用。`baseline/routing.py:phase1` 只是旧诊断词汇转换。
- [归档树](HISTORICAL_INDEX.md)里的历史运行脚本、`tests/frozen1024.py` 的对照公式不负责当前更新。`W/mz.py:plan` 仍提供计划来源，`W/runtime.py` 的 G8 分支用 `g8.jobs`，不能据此删除整个历史模块。
- 历史补验依赖指定旧权重及回执，不能用作新实验入口。当前受限路径由 [stage1](../research/stage1/stage1.py) 与 [smoke](../research/smoke.py) 管理。
