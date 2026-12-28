# 方法与运行架构

## 一套开发入口，两套执行适配器

`kbatctl → research/control.py → research/records.py` 解析同一份模型、配方、外评和平台配置，先验证身份，再创建按 commit 导出的 job/source。执行中的 supervisor、workflow、job 都从该副本启动。`portable/cli.launch` 负责非阻塞互斥，`supervise.py` 负责心跳、超时、后代 pidfd 清理和退出状态。`research/job.py` 先检查方案及分配。Vast 还要求原 0D 的硬件票据。所有正式操作显式双确认。

|边界|GRPO-only / M1 / M1-F|I-SDPO|
|---|---|---|
|模型、tokenizer、数据|baseline/core、loader、prompt_pair 和冻结模型身份|同一 Qwen、划分、顺序和提示摘要。I 的 g8_loader、methods.encode 适配历史布局|
|生成与同步|baseline/runtime 的 Fleet、sample、LoRA handoff|经 0D 恢复的 runtime、rawprob、engine，必须共享首批 128 条，并验证 LoRA prefill|
|判分、路由|baseline/native、worker、reward、routing 与 router_b|保留隔离控制器和缓存键，部署 overlay 导入同一 native；派生 g8 导入同字节 router_b|
|监督与状态|B0 投影、policy_loss、bounded_kl，state、final/model.json|EMA、BiKL、全局熵归一、raw IS、分支梯度和专属 state|
|评估|baseline/models.consume → evaluation.evaluate → live.dispatch → kbat/evaluation|正式控制链在 final student 上执行历史 Level 1 与审计，不能把 EMA 当学生或冒用 M1 清单|
|运行证据|统一实验 ID、配置、进度、分层归档和比较|同上，另有派生 revision、部署绑定、EMA 账本、128 条共享来源|

在 Lab，三基线使用生产 Conda。I-SDPO 要求独立的 fresh 恢复层，设备管理仍走 Lab 全局锁，实际 I worker 由该层解释器运行。Vast 使用同一份顶层代码和恢复层。Lab 原研究队列不属于此调度器。`research/stage1` 是稳定回退入口的逐字节副本，不将其 GPU 覆盖范围扩展到新源码。

## 冻结语义

每批 16 个独立问题，每题 8 个回答。每个 train rank 以一个回答为 microbatch，128/4=32 为每卡名义槽数，实际 job 数由 mask 决定。分母是有效题数乘题内有效回答数。没有把 32 当恒定有效回答数或额外累积参数。每批最多一次更新。全跳过时更新计数保持，schedule 以实际 updates 为游标、64 为总长度。1024×1=1024 题次，64 批，8192 个逻辑槽，I 首批共享，最多 8064 条新在线训练回答。`seed=42`，rollout 从 100000 起，temperature 1，top_p 0.95，采样 top_k 20，回答上限 8192，初始学习率 5e-6。更改上述值不属于冻结方法。

原 I 有方法核心、状态和专用验证，部分实现仍在 runtime、controller 和历史封装中。新方法不能假定四臂有同样的统计量、缓存或监督语义。详见 [源码审计](METHOD_MODULARITY_AUDIT.md)、[路由审计](ROUTER_B_AUDIT.md)、[矩阵](METHOD_COMPONENT_MATRIX.md)。
