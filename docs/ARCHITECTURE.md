# 科研核心、训练编排与运行服务

当前有两个正式训练后端和一条独立 CPU 候选路径。[正式入口](../kbatctl) 保持原分派。候选仅处理显式传入的单批数据，没有新增任务控制器。先读[算法导读](ISDPO_IMPLEMENTATION.md)，再按下表检查模块边界。

|职责|可读入口|交给外层的内容|
|---|---|---|
|计划与身份|[records.config](../research/records.py) → [resolve、provenance](../research/scientific_config.py) → [Recipe](../src/kbat/science/recipes.py)|资产和锁只在边缘解析。科研层接收已解析的值|
|数据与回答|[loader.dataset](../src/kbat/baseline/loader.py) · [inputs](../src/kbat/isdpo/inputs.py)|固定题序与槽，运行层负责文件、权重和推理|
|判分与路由|[native](../src/kbat/baseline/native.py) · [Router B/1](../src/kbat/router_b.py) · [Routing](../src/kbat/science/batch.py)|判卷进程提供回执，按标签复算监督位置|
|教师与损失|[共享 GRPO](../src/kbat/grpo.py) · [冻结 B0 和 OPSD](../src/kbat/baseline/loss.py) · [EMA 教师](../src/kbat/isdpo/objective.py) · [BiKL](../research/isdpo/kernel.py)|参数、提示、回答、旧概率均为显式输入|
|归约与门控|[reduction](../src/kbat/isdpo/reduction.py) → [gate](../src/kbat/isdpo/gate.py)|按槽合成与数值拒绝独立于跨进程确认|
|单批编排|[consume](../src/kbat/orchestration/iteration.py) → [update](../src/kbat/isdpo/step.py)|接收模型与优化器，门控后更新 AdamW、EMA、scheduler|
|运行与存储|[Runtime、RankExecutor](../src/kbat/orchestration/interfaces.py) · [Cursor](../src/kbat/orchestration/state.py)|同步、复用、取回答、评分、补算、确认、提交。CPU 实例见 [Simulation](../src/kbat/orchestration/simulation.py)|
|外评|[Level 1](../src/kbat/isdpo/evaluation.py) · [基线外评](../src/kbat/baseline/evaluation.py)|候选只构造和校验请求。服务端执行与汇总沿用旧路径|

## 依赖与命名

`scripts/scientific.py` 组合计划、源码核验、模型和适配器。数学层不启动服务，不解析运行目录，也不调用 SSH、Vast、vLLM 或设备准入。`research/isdpo/kernel.py` 只含 Torch 数学与常量，保留当前位置供历史构建器嵌入。`baseline/state.py` 的键与调度同样是纯函数。避免把受锁实现移出原路径或再抄一套。`methods.py` 仍是历史模块，新增配方从 `science.recipes` 导入。

正式三基线由 [baseline.execution](../src/kbat/baseline/execution.py) 进入 [baseline.runtime.loop](../src/kbat/baseline/runtime.py)。I-SDPO 仍由 [历史构建链](../research/isdpo/build.py) 和 [运行适配器](../portable/isd_run.py) 进入隔离工作层。根层 [runtime](../src/kbat/runtime.py) 和 [state](../src/kbat/state.py) 属于较早协议。正式部署、环境、验收、备份与恢复继续留在 `research/`、`portable/`，与 [job](../research/job.py) 的生产契约一起维护。旧代码中的混合职责仍可见。

## 后续接入同一个训练器时的边界

1. **Phase 5** 待窗口 B 的审计与设计交接。未来共享训练器可按题序驱动单批组件。I-SDPO 专有部分限于历史资格、教师输入、概率来源、权重与门控。先以现有两套循环独立对照空批、分母、随机流、版本与故障恢复，再评估统一。
2. **Phase 6** 模型和优化器由调用方初始化，Rollout 走同步与请求接口，多卡执行器接收分片与计算回调。后续调度、并行、吞吐与权重同步变更须保留槽序、逐 rank RNG、空闲确认和持久化屏障。当前只提供顺序 CPU 执行器，尚无真实 GPU 适配。
3. **Phase 7** RQ3 可从 `inputs.encode` 与 `Routing.bind` 观察教师知识如何交给有效回答。新增方法还需独立身份、数据与预算审计、损失和掩码对照、恢复与外评验证。本轮未增加科研变量。

生产默认切换、GPU 验收和迁移包发布均需另行批准。旧检查点始终回到产生它的运行快照。
