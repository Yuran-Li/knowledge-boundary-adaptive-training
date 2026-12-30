# 正式科研源码地图

**五法统一候选**　[入口](../scripts/candidate.py) → [launch.train](../src/kbat/unified/launch.py) → [Trainer.run](../src/kbat/unified/trainer.py) → [consume](../src/kbat/orchestration/iteration.py) → [Update.apply](../src/kbat/unified/update.py) → [算子与策略](../src/kbat/science/operators.py)。完整生命周期见[架构图解](ARCHITECTURE.md)。

**静态计算阅读顺序**　[配置来源](../research/scientific_config.py) → [配方与方法分派](../src/kbat/science/recipes.py) → [单批调用方](../src/kbat/orchestration/iteration.py) → [监督槽](../src/kbat/science/batch.py) → [教师与学生](../src/kbat/isdpo/objective.py) → [合成](../src/kbat/isdpo/reduction.py) → [拒绝条件](../src/kbat/isdpo/gate.py) → [权重更新](../src/kbat/unified/update.py) → [状态](../src/kbat/unified/state.py)。新旧映射见[两版导读](ISDPO_IMPLEMENTATION.md)。下表继续追踪正式入口。

在仓库根用 VS Code 打开。按行定位基于 `7e53bc6`，本轮未移动活动函数。术语和参数展开见[科研导读](RESEARCH_CODE_GUIDE.md)。从 [kbatctl](../kbatctl) 进入 [control.py](../research/control.py) 的 `resolve → dispatch`，经 `portable/cli.py → supervise.py → workflow.py`，由 [job.py](../research/job.py) 的 `main` 分派后端。

|环节|先读的执行点|追踪什么|
|---|---|---|
|配方与预算|[records.config](../research/records.py#L71) → `manifest`，再查 [bindings.check_files](../research/bindings.py#L12)|对照 `configs/research/methods.json` 和有效计划，区分模型、方法、套件与环境锁|
|数据与题序|[loader.dataset](../src/kbat/baseline/loader.py#L21)、[replay.py](../src/kbat/baseline/replay.py) 和 `configs/kbat1024/data.lock.json`|冻结清单、题序摘要和批次边界|
|训练循环|[runtime.loop](../src/kbat/baseline/runtime.py#L551) 或 [target.py](../research/target.py) → [isd_run.run](../portable/isd_run.py#L17) → `W/runtime.py` 派生循环|按方法区分三基线和两个 I-SDPO，记录版本与已提交步|
|采样与 LoRA|[sample](../src/kbat/baseline/runtime.py#L398) → `sampler`，对读 [worker_hook.sync](../research/worker_hook.py#L41)|学生裸题、每题八答、旧概率和适配器版本|
|Native-Minimal|[worker.py](../src/kbat/baseline/worker.py) → [native](../src/kbat/baseline/native.py#L42) → `tag/adapt`|区分正确、错误、未决和评分故障|
|Router B/1|[classify → decide → divisors](../src/kbat/router_b.py#L17) → [routing.jobs](../src/kbat/baseline/routing.py#L29)|动作、回答掩码、优势和两类分母|
|GRPO|[policy](../src/kbat/grpo.py#L9) 与 `reference_hidden`|标准与原版的优势缩放、比率和参考项|
|OPSD|[update_question](../src/kbat/baseline/loss.py#L36) → `bounded_kl`|教师前 128 项、方向与上限|
|I-SDPO|[build.compose](../research/isdpo/build.py#L9) → [variant.compose_worker](../research/isdpo/variant.py#L24) → [kernel.terms](../research/isdpo/kernel.py#L21)|确认注入的 Mixed 分支、双向 KL、熵和 IS|
|教师|[frozen_teacher](../src/kbat/baseline/loss.py#L32)、[kernel.target](../research/isdpo/kernel.py#L14) 与 `W/bikl.py`|完整解只给教师，检查冻结 B0 与 EMA 的区别|
|EMA|[ema_update](../research/isdpo/kernel.py#L46) 和 `W/runtime.py` 的成功更新分支|学生新权重占 0.05，检查跳过与恢复路径|
|梯度合成|[calculate](../src/kbat/baseline/runtime.py#L121) → [Fleet.run](../src/kbat/baseline/runtime.py#L264) → [opt.step](../src/kbat/baseline/runtime.py#L728)，对读 `W/g8.py`、`W/bikl.py`|区分按分支归一、各 rank 累加和优化器更新|
|外评|[control.evaluate](../research/control.py#L464) → [evaluation.evaluate](../src/kbat/baseline/evaluation.py#L166)，另查 [isd_device.evaluate](../portable/isd_device.py#L28)|基线模型清单、六基准协议和 I-SDPO 的独立 Level 1 绑定|
|断点|[bridge.stage](../research/bridge.py#L416) → [journal.spool](../research/journal.py#L292) → `verify`|权重、优化器、随机状态、EMA 及提交链|
|自动备份|[puller.pull](../research/puller.py#L229) → [continuity.materialize](../research/continuity.py#L30)|只接受核验代次和完整父链，隔离重建后查恢复回执|

**如何找 W**　从 [isd_assets.py](../portable/isd_assets.py) 的 `xdir(tree)` 找到离线还原的工程，`W` 代表其 `worktree/src/kbat/`。对照 `research/isdpo/build.py`、`adapter.py` 和 `variant.py` 的注入，再读生成的 `stage0d_formal.py`。外层 `src/kbat/runtime.py` 保留 400 兼容逻辑，不能代替 W。旧 Numina 入口见[历史索引](HISTORICAL_INDEX.md)。
