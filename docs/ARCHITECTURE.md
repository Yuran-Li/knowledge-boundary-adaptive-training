# 五种方法的统一训练候选

从 [scripts/candidate.py](../scripts/candidate.py) 的 `train` 分支进入 [launch.train](../src/kbat/unified/launch.py)，再读 [Trainer.run](../src/kbat/unified/trainer.py)。Qwen 1024 的五种方法共用一个候选循环。生产默认仍由 [kbatctl](../kbatctl) 分派到两套原后端。它们保留作复现、差分和回退，新方法只在统一候选开发。GPU 运行及生产切换均待验收。

## 沿一批数据跟读

|顺序|执行点|实际交接与约束|
|---|---|---|
|1|[resolve](../research/scientific_config.py) → [Recipe.resolve](../src/kbat/science/recipes.py) → [identity](../src/kbat/unified/state.py)|绑定方法、数据、底座、科研计划、运行策略、源码、套件与 run。运行策略不改科研身份|
|2|[launch.train](../src/kbat/unified/launch.py) → [Device.build、optimizer](../src/kbat/unified/device.py)|核验准入，I 系列另查已锁定私有压力层和历史。加载 PEFT 学生，四训练 rank 持有独立 RNG，四采样进程运行 vLLM。协调进程独占 fused AdamW|
|3|[Trainer.run、sync](../src/kbat/unified/trainer.py) → [Journal.load、State.restore](../src/kbat/unified/state.py)|独占目录锁，新建或显式恢复。同步当前 LoRA 并核对每个采样进程的版本、代、文件摘要与 ACK|
|4|[consume](../src/kbat/orchestration/iteration.py) → [inputs](../src/kbat/isdpo/inputs.py) → [Device](../src/kbat/unified/device.py)|每批 16 题 × 8 答，逐槽校验题序、种子和提示。按配方核验共享回答，其余先落 claim 再生成。状态不明的 claim 禁止重发|
|5|[score_batch](../src/kbat/baseline/scoring_client.py) → [reward.process](../src/kbat/baseline/reward.py) → [Routing.bind](../src/kbat/science/batch.py)|独立 CPU 评分，8K 主判分和 4K 诊断分开。核验原始标签、请求和有效回执，重算 B/1 掩码、优势、监督任务与分母。只给符合条件的 SDPO 首批共享槽补旧概率|
|6|[Update.apply](../src/kbat/unified/update.py) → [Device.execute](../src/kbat/unified/device.py) → [workers.calculate](../src/kbat/unified/workers.py) → [operators.strategy](../src/kbat/science/operators.py)|广播学生和可选 EMA，按逻辑 rank 恢复随机流并前反传。按槽排序、检查覆盖、归约、全局裁剪、门控和训练 rank 确认|
|7|[Update.apply](../src/kbat/unified/update.py) → [Trainer.batch](../src/kbat/unified/trainer.py)|有有效任务才推进 AdamW、可选 EMA 和 scheduler。空批仅推进消费游标。下一代 LoRA 完整落盘并全员 ACK 后才可提交|
|8|[Journal.commit、export](../src/kbat/unified/state.py) → [replicate](../src/kbat/unified/replica.py)|临时目录写状态和回执、fsync、原子更名、发布恢复清单，逐批导出至独立镜像。镜像失败即停，重启先补导出|
|9|[handoff](../src/kbat/unified/evaluation.py) → [Device.seal、evaluate](../src/kbat/unified/device.py) → [launch.evaluate](../src/kbat/unified/launch.py)|第 64 批后封存最终学生。训练只交接。独立 `eval` 复核模型、链和权重，执行生成、评分与统计。部分前缀不出完整结论|

## 科研算子的唯一来源

[operators.py](../src/kbat/science/operators.py) 组织 Frozen 和 Adaptive 两套计算策略，直接引用原函数。策略只负责各 rank 计算和归约。两者无数据循环、优化器步进、磁盘或进程管理。

|功能|实现位置|为什么保留|
|---|---|---|
|标准与原版 GRPO|[policy、reference_hidden](../src/kbat/grpo.py)|同一函数两套配方，受源码摘要与运行时文件路径约束|
|冻结教师、反向和正向 OPSD|[frozen_teacher、update_question、bounded_kl](../src/kbat/baseline/loss.py)|基线源码锁与旧后端共用。教师 Top-128 上逐项上截断 0.06|
|EMA 教师与 SDPO|[teacher_hidden、answer、calculate](../src/kbat/isdpo/objective.py) → [target、directions、terms、ema_update](../research/isdpo/kernel.py)|前者管张量与反传，后者为历史构建器逐字嵌入的数学内核。BiKL 无逐项上截断|
|梯度合成|[aggregate](../src/kbat/objectives.py)、[combine](../src/kbat/isdpo/reduction.py) 与 [admit](../src/kbat/isdpo/gate.py)|三基线按槽累加。两版 I 先对 SDPO 全局熵权归一再与 GRPO 合成，合成后裁剪|

历史 [build.compose](../research/isdpo/build.py)、[variant.compose_worker](../research/isdpo/variant.py)、[adapter](../research/isdpo/adapter.py)、[isd_adapt](../portable/isd_adapt.py) 仍生成隔离的旧工作层。统一训练不执行其训练 loop。I 系列设备准入仍依赖受核验的私有 stress 和 rawprob。待历史工作层独立封存、可重建且新路径通过 GPU 差分后，才能另行评估迁移锁定文件。迁移时须同时验证旧导入路径、构建产物、身份及源码摘要，不能靠改锁消除差异。

## 执行边界与验证

- [Runtime 与 TrainingRuntime](../src/kbat/orchestration/interfaces.py) 分别要求单批和整任务的能力。真实入口只构造 Device，检查模型设备和 fused 选项。`scripts/unified.py` 明确使用 [Offline](../src/kbat/unified/offline.py) 和合成数据。原 [Simulation](../src/kbat/orchestration/simulation.py) 用于单批测试。[step.update](../src/kbat/isdpo/step.py) 只把旧差分夹具适配到 Update。
- 默认 4+4、并发 16、原题号分片。[性能选项](READ_CODE_FIRST.md) 可独立选择。重分片会改变 Dropout，不能充当严格等价对照。3+5 与 Hybrid 仅有 CPU 试验。RQ3 未实施。
- [独立公式](../tests/numerical/independent_reference.py) 用双精度概率和中心差分校验前向、反向、对称 KL、权重与梯度。[逐批差分](../tests/unified/differential.py) 对照封存见证。[跨进程恢复](../tests/unified/process_recovery.py) 验证真实文件与事务。三者证明的范围不同。操作与拒绝条件见[运行手册](OPERATIONS_GUIDE.md)。
