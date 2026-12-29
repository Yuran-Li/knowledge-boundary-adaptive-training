# 评审清单、CPU 结果与回滚

**结论为 CPU_PASS / GPU_RUNTIME_PENDING。** 验收优化独立于训练主循环。所有改动仅在 brandon 新克隆的 perf/runtime-efficiency，未关联推送目标。没有运行、部署、合并或发布 GPU 版本，也没有创建训练效率分支。本次不更改科研进度记录。

## 提交范围

|顺序|本地 commit|评审重点|
|---|---|---|
|基准|7e53bc67b78bbe46cc9bc2feffbefb09f05a6998|用户指定的 clean，原工作树未改|
|1|3b8675b1a76f5fa66a49e2022f4e379273f2dc06|分层策略、统一硬件适配器、CPU 证据复用、备份观察接口、入口接线、受限摘要 overlay 和初始 12 组测试|
|2|5d0b97a13852c5fd01c9d6ca9508e31463a20613|复核显存已用量，旧探针变更失效，严解析和 CPU 来源模拟，增至 14 组测试。依赖 1|
|文档|本文件所在提交|专项审计、时间分解、设计、预测、GPU 计划和回滚。文档可独立评阅|

1 和 2 共同构成可独立于训练主循环合并的运行时改动，建议成组审阅，按顺序选取。保留两套历史锁的字节和 protocol pin，不单独摘取 overlay 或只挑接线。无 src、portable、训练配方、评分、Router、KL、EMA、模型、调度、采样、评估或备份守护进程实现的变更。未来任何主循环性能补丁另开审阅，不能搭车。文档提交改变 Git 身份，后续实际发布须按其最终 commit 重核 CPU，不沿用本次本地 CPU 日志作为部署回执。

## CPU 证据

所有输出仅在新克隆忽略目录或相邻私有验证目录。测试以空 CUDA_VISIBLE_DEVICES、NVIDIA_VISIBLE_DEVICES=void、离线模式和单线程数学库运行。使用临时 HOME、TMPDIR 和低优先级串行回归，未安装依赖。既有归档只读，故障、备份、进程和锁均为合成对象。以下记录含实现提交和后续加固期间的回归。最终加固代码另跑完整单元和 Lab 联合回归。

|检查|实际结果与覆盖边界|
|---|---|
|tests/test_runtime_efficiency.py|14 组通过。无审批、错误摘要、越权、期限、7/14 天边界、双时钟、损坏/缺失、未释放、失败重探、变更中断、跨 Run ID、目录、五方法、smoke→formal→resume→eval、split 隔离、GPU UUID/PCI/映射、重启/容器/IPC/配额、库和工具变化、内存/显存/磁盘/共享内存、ECC/Xid、备份过期与暂停、锁冲突、跨进程互斥、文档复用与代码失效。硬件与传输调用替身，不签发生产票|
|unittest discover，test_*.py|最终 25/25 通过，原 11 和新增 14|
|kbatctl cpu --platform lab|最终实现提交 CPU_PASS。registry、Qwen 与 Gemma 六基线、历史回放和两级视图校验，41 项拒绝检查，6176 组、98816 视图。trained、generated、regraded 全为 0|
|tests/v2_numeric.py|五方法各 65536 个路由输入，float32，atol 2e-6，rtol 0，最大绝对差 7.450580596923828e-8，pin 值、梯度、matched、smoke_worker、rank_sum 差为 0。两份 I-SDPO 和 bounded 工作者为只读已归档的 integrated 测试夹具，经原测试核配方、Router 和内核哈希，未在 Lab 进行新 Vast 冷部署|
|tests/research_components.py|四组路由各 65536，Qwen 三基线各核 1024 题，合成打分 fixture 和 kernels 通过|
|tests/ada_admission.py、handoff_cpu.py|116 项调用，device_queries=0，交接与记账通过。额外离线核对发布 kit 的清单、十项工具路径和系统 Python 3.10 的目标模块导入顺序|
|tests/pre_rental_cpu.py|分段预算、合成双进程、64 步计划、状态链和恢复模拟通过，max_abs=0。不是模型训练|
|tests/continuity_cpu.py|五方法合成连续与恢复比较最大差 0，重复 payload 为 0。17 类故障覆盖 rank、写中断、optimizer 后崩溃、ACK、磁盘、半包、重连、损坏、缺父、配方、重复 daemon、过期写者、重放、终态缺失、评估在途、暂停/停止及危险路径。断点复用 777 bytes，受损点回退至 4，真实 SSH 为 REMOTE_PENDING|
|tests/compiler_cache_cpu.py|4 个 spawn 的对照及旧规则运行。当前 Lab 只支持 Landlock ABI 1，正确拒绝不支持的 REFER 正向路径。ABI≥2 正向验证仍待独立环境|
|tests/research_supervisor.py、deploy_cpu.py|成功、失败、超时、停止、再次申请与子进程清场符合预期。本地部署替身通过，未连接任何实例|

复核新增用例可在干净克隆以 CPU 屏蔽环境运行 `python -IB tests/test_runtime_efficiency.py`。本地验证目录内 cpu.sh 记录了本机解释器、原测试所需只读 fixture 和具体参数。run1 保存原有各组日志，final 为代码提交 5d0b97a 上的单元和联合回归，hard.log 为 14 组直接运行。连续性测试在 CPU autograd 中出现 PyTorch cudaGetDeviceCount 返回 304 的告警，设备屏蔽下未成功初始化 GPU。没有将此视为 GPU 验收。

**未验证**　实际 NVML/PCI、CUDA 内核、72 GiB、八卡 NCCL、真实磁盘及内存增长、长期健康事件覆盖、时钟连续性、冷热时间、备份中继认证及刷新、真实跨服务器恢复和科学等价 GPU 复验。测试不生成长期生产凭证。没有实测的收益不能写成生产提速。

## 回滚

1. 未批准时保持审批缺省。即使代码在场，也不会自动启用新的机器能力复用。在获批维护窗口确认无任务和备份交接后，可撤销独立批准、归档新证据、恢复兼容模式。不得对运行中的根、锁、checkpoint 或凭证做任何操作。
2. 如需源代码回滚，在后续集成分支依次 revert 提交 2 和 1，再执行原 CPU 和受控探针验收。若从未集成，只需不选择这组提交。文档可保留作审计。不得修改 frozen lock 来适配不同版本。
3. 已生成的实验快照、恢复链、原始回执和归档保持原版本。旧版只接受对应工具层和时效下的原票。过期或不匹配则按原流程重新验收。不能把新票退写成旧票，也不能跨版本恢复未匹配的模型状态。
