# 协作约定

- 每次任务先运行 `git rev-parse --show-toplevel`、`git branch --show-current`、`git rev-parse HEAD`、`git status --short --branch`。确认正在操作预期工作树。保护用户改动，只处理本任务文件。
- 每次新研究任务开始前依次阅读 [README.md](README.md)、[docs/experiments.md](docs/experiments.md)、[docs/environment.md](docs/environment.md)。研究进度以 `docs/experiments.md` 为唯一权威文档。查询运行状态时按 [docs/recovery.md](docs/recovery.md) 只读核对对应运行的日志和回执，标明核实时间。
- 分开记录历史事实、实验结果、研究判断、待验证假设和未来计划。证据不足写 `unknown`。报告生成脚本中的固定文字、分支名和示例命令都不能证明实验已执行或已获授权。
- 每个新实验明确父 checkpoint 及摘要、主对照、唯一预期改变的因素、评价指标和样本口径。记录代码 Git commit、数据版本、run_id 和实际运行环境（解释器、框架、评分器、硬件与分配）。计划阶段未确定的项标为待定，正式运行时按实际记录补齐。
- 区分历史 K8 分层、训练 G8 路由和独立评估，分开报告训练题获取与留出表现。每次正式实验完成后同步更新 `docs/experiments.md` 的进度、关键发现、研究判断和证据位置，包括负结果、缺失评分和影响解释的偏差。只写必要汇总与相对位置，不提交私有绝对路径或运行产物。
- 按方法或修复使用短分支，如 `exp/guidance-weighted-grpo`、`exp/eaft`、`perf/rollout`。每次实验只改一个因素。保留同名脚本的阶段边界。
- 以 CPU 合成测试为默认验证方式。测试通过后，只显式暂存任务文件，检查差异和敏感内容，独立提交并报告 SHA、验证范围及未验证项。
- 未经明确要求，不改基线、采样、评分器、训练语义或历史产物。不要触碰他人的作业，不发起正式训练、外部发布、远程推送、强推或历史重写。
- 数据、答案、轨迹、运行记录、凭据、模型和断点全部外置。旧资源只读。不要把旧项目加入模块搜索路径。不要把本地配置、数据或代码链接提交到仓库。
- 不在运行中的工作目录切分支或更新文件。并行开发使用独立 Git worktree，运行使用独立 run_id 和输出目录。禁止复用旧输出目录进行新实验。

## 实验控制与复现

- Codex 禁止临时编写或启用未经科研负责人确认的自动暂停、停止、接管和重启规则。监控默认只读，只能查询、记录、预测和告警。禁止因备份滞后、网络中断、监控失联、性能、规划余量或兼容凭证年龄停止训练。操作必须走已授权的控制入口。保留本地提交、数据完整性、单写互斥和实际资源安全检查。
- 换机前必须确认旧任务已退出或隔离，无法确认先等待人工决定。只沿选定的已验证恢复链继续，明确记录可能损失的计算，不可按结果择点重跑或把多代结果重复计入统计。

- 所有涉及模型训练、训练方法修改、实验设计和独立评估的任务，均须先阅读 [docs/experiment_protocol.md](docs/experiment_protocol.md)。
- 正式训练前，必须核对历史基线的真实实现及配置，优先复用已有且经过验证的代码，生成 `experiment_config_diff.md`，明确主动改变的研究变量、工程调整和潜在混杂因素。
- 不得擅自修改与研究目标无关的训练配置。具体实验参数以用户批准的当次任务书为准。

## KBAT 1024 正式科研入口

- 双服务器 Research v2 从已核验的 `clean` 提交派生，入口为 `./kbatctl`。复现原三基线时，main 的固定工程起点为 `kbat-v2.0-cpu-verified`。按 [首页](README.md) 从项目根目录调用 `scripts/kbat.py`，无需进入工程化工作树。
- 先读 [数据](docs/data.md)、[基线与扩展](docs/baselines.md) 和 [外评](docs/evaluation.md)。保留三条基线及其锁，为新方法单独注册并记录差异，复用生产训练循环和模型清单交接。
- 用 `python -IB scripts/kbat.py verify --cpu` 或 `bash scripts/verify_train_eval.sh --cpu` 运行 1024 联合回归。CPU 通过只证明离线验收范围，任何真实设备活动仍须单独授权。

## 历史协议 · Verified 400 研究接续

- 先读 docs/training.md 和 docs/evaluation.md。训练集固定从项目内 data/train/verified_zero_400/v1 读取，评估只使用本地版本和独立缓存。忽略目录保存私有快照，历史实验仅供显式迁移和溯源，不加入模块搜索路径。
- 选择 verified400/full_opsd 或 verified400/full_sft，写明对照、唯一研究变量和预计改动文件。优先只改 src/kbat/methods.py、差异配置和测试。改公共流程须解释原因并补基线兼容性测试。区分旧 461、历史 R2 B2 和 Verified 400 B2。
- 仅在明确接续 400 实验时使用对应历史版本的验收命令，先对照完整 plan 和差异表。只交接训练导出的原始 model.json 及独立评估配置，勿用显示名绑定模型。
