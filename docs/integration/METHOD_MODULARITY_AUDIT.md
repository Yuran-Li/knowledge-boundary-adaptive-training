# 实现审计及扩展边界

证据基于 CODE_PROVENANCE 中的各个提交，行号以引入整合前的对应文件为准，新文件注明“新”。B 为正式 main 的 src/kbat/baseline，I 为 bec386b 的 src/kbat。0C、0D 未替换 main 的科研核心。Stage 1 在独立 smoke 副本派生提前退出，I 分支的代码来自 0D 的离线 Git 资源。下表的“可测”指独立 CPU 输入或只读回放。“锁”表示需新版本才可变，不表示有 CLI 开关。

|组件|定义与生产调用|参数和耦合|审计分类、替换与验证|
|---|---|---|---|
|Native-Minimal|B/scoring_client.py:12,35 → reward.py:55,117,139,161 → worker.py:14 → native.py:42,186。I 项目 train_score.py:23,49,66 → nm_worker|reward_pin、答案别名和 mv080。原有两套包装，保留各自缓存及隔离|DUPLICATED → 共享 native 计算，独测三路；冻结，不开放切换|
|Router B|B/routing.py:16,45,68；三套历史 g8.py 具体位置见专项报告|B、G8、方法名和 mask 交织|DUPLICATED → 新 router_b.py:17,44 独立可测，替换需新版本|
|GRPO|B/loss.py:10 policy_loss → update_question，I/bikl.py:21 rl → answer:69|B 有参考项、负优势 dual clip 和标准化；I 无三者。依赖 actor 旧值和有效组|PARTIALLY_MODULAR，函数可测，不能直接互换|
|OPSD|B/core.py:267 prompt_pair → routing.jobs → loss.update_question:18（旧）|全错用解答指导，反向或正向 KL。依赖 LoRA disabled B0|PARTIALLY_MODULAR，方向可用现成方法对照|
|Forward KL|B/loss.py:108 bounded_kl（新 :114），I/bikl.py:12 directions|B 走 q·(log q−log p)，I 的 forward 是 BiKL 一项|MODULAR，CPU 函数可测。不同聚合不能直接借用|
|Reverse KL|同上|B 走 p·(log p−log q)，I 并行计算|MODULAR，同上|
|I-SDPO|I/g8.py:45,59 → runtime.py:265,605 → bikl.calculate:96、combine:115、gate:212|配方、rawprob.py:16,54、EMA、分支梯度和状态联动，独立 Git 并非插件接口|PARTIALLY_MODULAR，现用受核验增量，不复制控制器|
|Bidirectional KL|I/bikl.py:12,31 → :86，现 research/isdpo/kernel.py:5 directions、:24 附近 terms|0.5F+0.5R，detach 教师，固定 128 支持集|MODULAR，数值、梯度可测；系数锁|
|Teacher|B/loss.py:31 内联，现 :18 frozen_teacher；I/methods.py:20 encode，bikl.py:96 calculate|B0 禁 adapter；I 临时加载 EMA、恢复原学生参数并逐值断言|PARTIALLY_MODULAR。无状态 B0 可替换，I 状态与 worker 绑定|
|EMA|I/bikl.py:62 ema_update → runtime.py:845–848，:971–994 保存，state.py:10 校验|0.95 旧 + 0.05 新，只随有效更新推进。冻结 alpha，恢复含 EMA 摘要、优化器、RNG|PARTIALLY_MODULAR，函数和小状态可测；关闭需新状态协议|
|Importance sampling|I/rawprob.py:54 missing → bikl.py:19 ratio、:31 terms、:69 answer|exp(旧学生 logp−rollout logp)，上限 2，detach；依赖同权重 prefill|PARTIALLY_MODULAR，CPU 改限测试，可选 IS 关闭未实现|
|Entropy weighting|I/bikl.py:24 target → :31 terms → :115 combine|全词表教师熵，exp(−H) 后全局 token 均值一次归一化，非逐题归一|PARTIALLY_MODULAR，CPU beta 测试，正式锁 1|
|Token selection|B/loss.py:18–70，I/bikl.py:69–95|按选中回答的完整 y，长度 n，含已有停止 token，无额外补齐和位置筛选|HARDCODED，不能消融，未实现可替换 token selector|
|Top-K support|B/loss.py:114 新，I/bikl.py:24 target|教师 128 索引，学生 gather，双方在同一支持重归一。I 的 100 仅诊断|B MODULAR、I HARDCODED；前者 CPU 可测 k，正式均锁。采样 top_k=20 另有含义|
|KL cap|B/loss.py:114–146 新 bounded_kl|符号贡献按项 clamp_max(0.06)，来自 common；I 无 cap|MODULAR，只开放 CPU 计算对照|
|Loss aggregation|B/runtime.py Fleet.run:264、loop:551；I/bikl.py:115、:212|共同分母。I 分支分别求和，SDPO 再除熵均值，不能误添 world-size 除数|PARTIALLY_MODULAR，分母独测，梯度拼装仍与各自实现耦合|
|Training schedule|B/state.py:4 schedule 和 runtime.py:636,736,759；I/state.py:4|按 updates 计，linear，64 是冻结分母；跳过不推进|HARDCODED 协议，可独测，不开放修改|
|Epoch control|B/loader.py:21–54、core.py:156–243、runtime.py:551；I/g8_loader.py:13–31，g8.py:22–43|order 全覆盖一次、epoch=1、64×16、8192 槽|HARDCODED；可读 epoch，未开放多轮|
|Historical supervision state|B/replay.py:253,268，I/step 与 graded，新增 research/records.py trajectory|有题 ID、在线轨迹和每批动作。原先没有跨轮状态机|NOT_IMPLEMENTED 跨轮决策；新增只读题级导出，CPU 可测|

## 多轮需求的边界

A. 固定科学条件包括数据分割、一次覆盖、样本顺序、每题 G8、seed、生成与外评协议、调度和历史缓存键。现有实现继续拒绝改变。

B. 下一版可用独立命名空间定义 epoch 的 roster、逐轮策略引用、是否继承 optimizer/EMA、各轮新生成和外评的身份、断点续跑游标和学习率总步数。此处只定义需要决策的接口，不选取任何值。

C. 现有 64/128/8192 和 commit-064 散在 core.plan、routing.bind、loader.dataset、runtime.loop、state.schedule、models.resolve、portable/checkpoint.validate、I 的 g8.bind、isd_verify.validate 及审计脚本。应在新协议下从不可变预算对象导出，旧回放器原样保留。不能只修改 epochs。

`history-state` 输出 problem、epoch、step、policy、router、before、after、rollout 键、reward、mask、action、supervision。可按 problem 联结未来轮次，缺失值不得推定。没有把历史状态喂给 B。按轮 checkpoint、独立外评和跨轮恢复尚未实现。
