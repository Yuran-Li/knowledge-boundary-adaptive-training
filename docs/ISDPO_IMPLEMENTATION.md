# 从一批回答读懂两版 I-SDPO

本文对应五法统一候选的静态科研计算层。可从 [consume](../src/kbat/orchestration/iteration.py) 逐行走到 [Update.apply](../src/kbat/unified/update.py)。阅读算法无需安装私有迁移包。运行计划解析仍需核准的只读资产。

## 01 两个实验究竟比较什么

|同一问题|`isdpo`|`isdpo-kbat`|
|---|---|---|
|Mixed|原版，优势只中心化，无参考 KL|标准版，样本标准差、负优势双裁剪、B0 参考 KL|
|八答全错|EMA 全解教师，双向 KL|同左|
|历史回答|每批按权重版本、题序与回执查复用资格|仅首批，后续请求当前策略回答|
|保存身份|[原版配置](../configs/research/isdpo.json)|[匹配版覆盖](../configs/research/isdpo-kbat.json)|

二者共享旧 arm 字符串 `I-SDPO-1024`。必须看 `method_id`、`scientific_id` 和后端。回答复用规则也有差异，不能把全部实验差异都归给优势公式。

## 02 从入口找到实际代码

正式 [job](../research/job.py) 分派 I-SDPO 后，由 [build.compose](../research/isdpo/build.py)、[variant.compose_worker](../research/isdpo/variant.py)、[adapter](../research/isdpo/adapter.py) 及 [isd_adapt](../portable/isd_adapt.py) 还原工作层。[isd_run.run](../portable/isd_run.py) 启动旧运行程序。生成的 `stage0d_formal.loop` 调 `g8.jobs → rawprob.missing → bikl.calculate → combine → gate`。对应静态代码依次为 [Routing.bind](../src/kbat/science/batch.py)、[old_probabilities](../src/kbat/isdpo/inputs.py)、[calculate](../src/kbat/isdpo/objective.py)、[combine](../src/kbat/isdpo/reduction.py)、[admit](../src/kbat/isdpo/gate.py)。受限验收使用 `stage0d_limited`，不作为正式入口。

## 03 从 128 个判分标签到监督位置

[Native-Minimal](../src/kbat/baseline/native.py)与[回执](../src/kbat/baseline/reward.py)提供判分语义。候选接收标签，核对版本、规则、请求、自动判分摘要，再逐项复算动作、掩码、优势和槽号。模拟器使用预设标签，不判卷。

读 [Recipe.route](../src/kbat/science/recipes.py) 与 [classify、decide、terms](../src/kbat/router_b.py)。每题 8 答。F 优先跳过整题，全对跳过。明确有对有错才进入 Mixed，仅保留 1 和 0。八个 0 全部进入 SDPO。七错一 U 等其余组跳过。例子 `10UUUUUU` 与 `00000000` 两题活跃时，前者两答各除 4，后者八答各除 16。

## 04 三种前向分别能看到什么

[encode](../src/kbat/isdpo/inputs.py) 依次渲染题目 $x$ 和题目加固定 wrapper 加完整 verified_solution 的 $h$。无截断，学生上下文上限 10240，教师提示上限 6144，教师总上限 262144，回答上限 8192。[hidden](../src/kbat/objectives.py) 按回答长度取预测位，首词由提示末位预测，保留真实停止词。

[teacher_hidden](../src/kbat/isdpo/objective.py) 在每个逻辑 rank 先保存学生，切 eval、无梯度、装入独立 EMA，读 $h$ 和同一回答，随后恢复学生。SDPO 另用更新前学生 eval 读 $x$ 取 IS 分子。匹配版 Mixed 用 [reference_hidden](../src/kbat/grpo.py) 禁用适配器，B0 只看 $x$。有梯度的学生前向均切 train，保留 LoRA dropout 0.05。

## 05 共用教师支持集的双向 KL

[原有纯内核 target、directions、terms](../research/isdpo/kernel.py) 由新旧两端共用。取教师 logits 最大的 128 个索引 $S$，学生只在同一组索引 gather。令 $q=softmax(t_S)$，$p=softmax(z_S)$，二者分别归一。

$$F=∑_i q_i(\log q_i-\log p_i),\quad R=∑_i p_i(\log p_i-\log q_i),\quad D=0.5F+0.5R.$$

两个方向显式计算。另用半个对称差和复核。无逐词表项 cap。首个含 SDPO 的批次额外记录 Top-100 与 Top-128 质量及 KL 差，Top-100 不参与反传。[OPSD 的 bounded_kl](../src/kbat/baseline/loss.py) 才使用逐项上限 0.06。

## 06 熵权与重要性修正

全词表教师分布 $Q$ 给出 $H=-∑Q_i\log Q_i$，$u=\exp(-H)$。令 $a$ 为更新前 eval 学生在真实回答词上的 logprob，$b$ 为行为模型未经采样过滤的 logprob。权重 $w=\exp(\min(a-b,\log 2))$。教师与权重都停止梯度，逐词未归一损失为 $uwD$。

[old_probabilities](../src/kbat/isdpo/inputs.py) 仅遍历 SDPO 槽。优先读绑定 key、adapter、提示与回答摘要的原始记录。仅首批未认领的共享槽可无梯度补算，按槽号模 4 分发。缺失、长度不符、非有限或来源不合法即拒绝。`prefill_logprobs` 展示对齐和 gather，真实 KV cache、RPC 与 LoRA 加载留在运行层。

## 07 先定分母，再合成梯度

[策略核](../src/kbat/grpo.py) 中 $A_i=r_i-\bar r$，标准版再除以样本标准差加 $10^{-6}$。同次前向 $l$ 对 `l.detach()` 计算比率，数值为 1，仍有梯度。两版都用 0.8–1.2 裁剪，标准版另用负优势 dual clip 3，加 $0.001\,clip(\exp(d)-d-1,-10,10)$，$d=clip(l_{B0}-l,-20,20)$。

[answer](../src/kbat/isdpo/objective.py) 分块求和除回答长度，再除有效回答数与全批活跃题数的乘积。反传经临时叶子回到学生隐藏态。[combine](../src/kbat/isdpo/reduction.py) 以槽号升序分别累加两支 fp32 梯度。令 $T_D$ 为全部 SDPO 回答的所有有效位置。

$$\bar u=\frac{∑_{t∈T_D}u_t}{|T_D|},\quad g=g_R+g_D/\bar u.$$

仅蒸馏分支除全局均值，系数 1。没有 SDPO 时均值取 1。禁止各支按自己的题数重算分母。[admit](../src/kbat/isdpo/gate.py) 检查分母、分支覆盖、加权损失、向量残差、平方范数、裁剪和告警。合成后全局范数裁到 0.1。警告与数值拒绝分别处理。

## 08 EMA 与实际更新数

[Update.apply](../src/kbat/unified/update.py) 在门控和运行层确认后执行 AdamW，再做 $e←0.95e+0.05θ_{new}$。初始 EMA 是独立学生副本。最后按 [schedule](../src/kbat/baseline/state.py) 将下一步学习率设为 $5·10^{-6}(64-U)/64$，$U$ 为已更新次数。全跳过仍记录消费批次，权重、EMA、优化器和学习率不动。

## 09 一轮训练由谁控制

[Trainer.run](../src/kbat/unified/trainer.py) 消费固定题序的 64 批。候选 [consume](../src/kbat/orchestration/iteration.py) 每次只处理一批。调用方传入经核验的题序、槽表、模型、优化器、游标与 [Runtime](../src/kbat/orchestration/interfaces.py)。同步权重 → 绑定历史 → 获取回答 → 验证回执 → 补旧概率 → 分片反传 → 合成与门控 → 更新 → 提交状态。训练按题号模 4 分片。生成种子为 $100000+128(s-1)+j$。只有同步、内容与版本检查通过后才能消费回答。CPU 示例权重标识是扁平参数摘要，不能充当正式文件摘要。

## 10 恢复的三条边界

[Cursor](../src/kbat/orchestration/state.py) 在内存中复制学生、初始权重、EMA、AdamW 矩、调度、CPU 随机状态、消费游标和门控历史。恢复核对后端、方法、配置、源码、摘要、版本和更新步数。[恢复测试](../tests/integration/static_cpu.py) 对照连续执行和跳过批后中断。正式历史链仍走 [inspect_resume](../portable/isd_run.py) 及原工作层的提交链、优化器与各 rank RNG 校验。统一候选使用独立 [Journal](../src/kbat/unified/state.py) 和 [镜像](../src/kbat/unified/replica.py)，落盘四流 RNG 和完整事务，拒绝跨后端恢复。参阅[跨进程验证](../tests/unified/process_recovery.py)。

## 11 Level 1 看哪一个模型

[catalog、authorize、guard](../src/kbat/isdpo/evaluation.py) 绑定消费完 64 批的最终学生 LoRA、方法及权重和清单摘要。Omni 500×2、MATH500 pilot 100×3、AIME25 和 AIME26 各 30×3，共 1480 个请求，每答上限 8192。按冻结哈希排序和 draw 交织，核对种子、槽和请求摘要。[协议](../src/kbat/evaluation/protocol.py) 形成请求。统一候选经 [launch.evaluate](../src/kbat/unified/launch.py) 分派，复用冻结的判卷和统计口径。

## 12 怎样复核候选

先读 [对照来源](../tests/regression/README.md)，再看 [独立差分](../tests/numerical/static_diff.py) 和 [输入与外评对照](../tests/numerical/contracts.py)。[运行手册](OPERATIONS_GUIDE.md) 给出明确选择后端的方法。CPU 的四逻辑分片共享同一进程，使用普通 AdamW 和合成模型。另用[独立双精度参考](../tests/numerical/independent_reference.py)检查公式与梯度。真实多卡随机流、fused AdamW、vLLM、设备恢复与监控仍待独立 GPU 验收和人工批准。
