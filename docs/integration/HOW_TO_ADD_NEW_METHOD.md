# 添加方法和修改算法

1. 从已核验的整合提交新建 exp 分支和独立工作树。复制研究定义与测试，禁止复制整套 controller 和历史数据。先写 experiment_config_diff.md，列出对照、预期变化、数据和父权重摘要、度量及潜在混杂。
2. 在新方法目录实现纯计算函数。B0 teacher 接口见 baseline/loss.py 的 frozen_teacher(model,h,y)，无梯度返回与回答逐 token 对齐的状态。KL 接口见 bounded_kl(student,teacher,forward,k,cap,stats)。保留 detachment、规范化、支持集和 clamp 的契约。修改 teacher 的指导文本还涉及 core.prompt_pair、编码和 prompt 哈希。引入有状态 teacher 必须增加 checkpoint、校验和恢复测试。
3. 判分器保持同一 guard。Router B/1 只消费当前八个标签。新路由另建模块和版本，例如在新适配器中为 ROUTERS 注册唯一键，传给 decide 的 router 参数。保持 Plan 的 action/mask/direction/advantage 接口。若需要历史输入，要定义新的策略上下文和 checkpoint，不改 B/1。
4. 增加版本化配方和 tests。现有四种冻结方法由 configs/research/methods.json 注册。普通使用者只在 example.json 选择已注册方法。新的研究实现需要在 research/records.py 增加显式解析与身份验证，在 research/job.py 选择执行适配器。涉及新 backend 时还需改 control.py 的执行、恢复和证据路由。这是至少 3 个已有接入点，没有通用零代码插件承诺。
5. 不给正式 baseline 的三臂历史字典补虚假历史。`core.cfg/recipe/plan`、`models.resolve`、`routing.jobs`、`baseline/cli.py` 对模型、arm 和历史回执有白名单。扩展相同 runtime 时，应另设研究版计划与注册和清单验证，复用受支持的底层函数。纯 Loss/Teacher 改动不需要改判分器、B 的分类函数、公共调度器。继续使用旧锁拒绝旧名漂移。
6. I-SDPO 的一处数学改动优先放新 kernel，使用 research/isdpo/build.py 的可追溯增量流程。当前 frozen builder 要求 19 项一致。带科研变化的变体需要自己的版本、可变字段名单和独立验证，不得删去原 19 项检查。0D 限制可改路径和 import，超出时须先审查依赖或适配层。
7. 复用标准 LoRA 导出时提供受核验的 base、tokenizer、template、final files、提交链和训练身份。通过独立 handoff 注册后用 evaluation.evaluate 与缓存身份复用统一外评。I 的独立 Level 1 适配器仍是特例，不能直接把其 snapshot.json 当 baseline 清单。

## 多轮的下一步

当前不接受 epoch 覆盖。先定义新协议的逐轮顺序、重新生成预算、优化器/EMA 和 scheduler 延续策略、每轮 checkpoint 与外评。使用 history-state 对齐 problem、epoch 和版本。修改点见 [审计末节](METHOD_MODULARITY_AUDIT.md)。这些决定属于后续研究，当前没有预选数值。

CPU 验证命令见 [验收记录](CPU_ACCEPTANCE.md)。增加方法时至少覆盖全跳过、部分未决、损失方向、数值和梯度、教师无梯度、断点、掩码、跨方法缓存隔离及同配置历史回放。必须证明非目标字段没有漂移。
