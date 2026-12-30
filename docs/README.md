# 文档导航

优先查看[静态 I-SDPO](ISDPO_IMPLEMENTATION.md)和[科研与部署边界](ARCHITECTURE.md)。[独立 CPU 入口](OPERATIONS_GUIDE.md)不改变下表中的历史与正式执行路径。

|我想做什么|先打开|继续核对|
|---|---|---|
|理解一个批次|[科研路线](RESEARCH_GUIDE.md) · [30 分钟与五张图](READ_CODE_FIRST.md)|[源码地图](CODE_MAP.md) · [公式和完整调用链](RESEARCH_CODE_GUIDE.md)|
|比较方法|[五法配置](integration/METHOD_COMPONENT_MATRIX.md) · [路由](integration/ROUTER_B_AUDIT.md)|[源码审计](RESEARCH_AUDIT.md) · [可比性](integration/EXPERIMENT_COMPARABILITY.md)|
|确认训练条件|[数据和题序](data.md) · [三基线](baselines.md)|[实验协议](experiment_protocol.md) · [外评](evaluation.md)|
|查命令和回执|[运行手册](OPERATIONS_GUIDE.md) · [日常操作](integration/DAILY_RESEARCH_GUIDE.md)|[新机部署](integration/VAST_DEPLOYMENT_GUIDE.md) · [备份恢复](integration/VERIFIED_BACKUP_RESUME.md)|
|设计独立变更|[开发流程](DEVELOPMENT_WORKFLOW.md) · [新方法](integration/HOW_TO_ADD_NEW_METHOD.md)|[消融边界](integration/ABLATION_CAPABILITY.md) · [实现来源](integration/CODE_PROVENANCE.md)|
|查历史结果和旧版本|[唯一研究进度记录](experiments.md) · [归档索引](HISTORICAL_INDEX.md)|[400 接续](training.md) · [旧运行排查](recovery.md) · [资源映射](environment.md) · [许可](dependencies.md)|

`integration/` 中的验收记录、来源和差异说明具有版本边界。核对当前行为以运行提交、计划和回执为准。回到[首页](../README.md)。
