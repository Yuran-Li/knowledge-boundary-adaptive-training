# KBAT 双服务器研究工程交付

**本地 CPU 验收通过。GPU_RUNTIME_PENDING。禁止把本报告当作真实训练授权。**

整合工作树为正式仓库同级的 `kbat-research-integration`，分支 `integration/portable-research`。原 main 仍位于 `92ec4ff0b90fe65f2336efc46e64b637d283abff`。本地独立交付集合为 `kbat-integration-validation/KBAT-Research-v1`，可信版本从 REVISION 和 Git HEAD 交叉核对。无需上传任何开发工作树或整个验证目录。

研究者使用同一顶层提交管理四种方法和两个平台。三基线复用原生产 runtime，I-SDPO 以冻结研究源码加可重建增量运行。算法内核、判分和路由可审查，仍有两个独立的执行与状态协议。两平台共享 Native-Minimal 与 B/1 的实际计算实现。历史原始代码、受限 GPU smoke 和生产入口使用各自受锁的版本。不可把旧 smoke 当作新执行层的设备通过证明。

## 从这里开始

- [研究者日常指南](DAILY_RESEARCH_GUIDE.md) · [新增方法](HOW_TO_ADD_NEW_METHOD.md) · [方法架构](METHOD_ARCHITECTURE.md)
- [组件矩阵](METHOD_COMPONENT_MATRIX.md) · [模块化逐项审计](METHOD_MODULARITY_AUDIT.md) · [可消融边界](ABLATION_CAPABILITY.md)
- [Native-Minimal 与 Router B 核验](ROUTER_B_AUDIT.md) · [聚合历史证据](PROTOCOL_EVIDENCE.json) · [科研一致性](SCIENTIFIC_INVARIANCE_REPORT.md)
- [实验管理](EXPERIMENT_MANAGEMENT.md) · [历史结果复用](EXPERIMENT_COMPARABILITY.md) · [双机协作及回退](DUAL_SERVER_WORKFLOW.md)
- [代码来源](CODE_PROVENANCE.md) · [差异摘要](INTEGRATION_DIFF_REPORT.md) · [CPU 验收记录](CPU_ACCEPTANCE.md)
- [Vast 首次部署](VAST_DEPLOYMENT_GUIDE.md) · [真机验收计划](GPU_ACCEPTANCE_PLAN.md) · [合并条件](MERGE_READINESS.md)

## 边界

Gemma 现有 Lab 入口保留。云端尚不能在可安全传输条件下恢复原 Transformers testing_utils.py 的完整冻结身份，继续 BLOCKED。I-SDPO 使用 fresh 执行，与旧暂停检查点隔离。没有实现跨机自动续训、新算法、多轮 scheduler 或任意 seed。日常改动仅传代码和配置，新增依赖、模型或数据需重验对应层。所有本轮结论均为 CPU 工程证据，不包含任何新模型效果或统计等价性判断。
