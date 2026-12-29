> **历史协议**　涉及 Numina、461、Phase 0–7、旧 `tools/` 或旧 `src/` 的源码和命令，均以[独立恢复的原树](HISTORICAL_INDEX.md)为根。当前五法操作见[首页](../README.md)。

# 实验状态查询与异常恢复

## 只读状态定位

原项目 D2 从 `$KBAT_HISTORY/experiments/numina15_boundary_r2/guidance_learning_pilot/phase6a_guidance_credit` 读取。新工作树的同名目录属于不同运行，先核对 `run_id`、工作树、`formal/D/fork.json` 和 `protocol.json`。进度快照及研究判断只维护在 [实验与证据](experiments.md#当前方向与进度)。

从开发仓库根加载已核实的本机配置后，可以只读查看原项目最近的记录。

```bash
source configs/paths.local.env
d2="${KBAT_HISTORY:?}/experiments/numina15_boundary_r2/guidance_learning_pilot/phase6a_guidance_credit"
tail -n 4 "$d2/logs/driver.log"
tail -n 3 "$d2/logs/formal-D.log"
if test -f "$d2/logs/eta.json"; then cat "$d2/logs/eta.json"; fi
```

|相对 D2 目录的文件|可确认的状态|
|---|---|
|`logs/driver.log`、`logs/formal-D.log`|排队、启动、阶段切换与已完成的批次。累计进度扣除 Shared R1 的 250 批才是本轮进度。核对时间和连续变化，静态日志不能证明进程存活|
|`logs/eta.json`|按近期批耗时估计训练结束时间，不含后续评估|
|`formal/D/latest.pt`、`periodic-*.pt`|当前断点与周期保存位置，文件存在性不能证明断点通过恢复校验|
|`formal/D/round2.pt`、`round2_adapter/`|R2 末状态与推理适配器，均在 `formal/D/` 下|
|`tests/training.json`|检查 `passed`、触发题和实际权重变化，确认训练审计结果|
|`evaluation/`|D2 独立采样及两臂补采。分别查看生成回执 `.timing` 与评分 `.grades`|
|`results.csv`、`REPORT.md`、`completion.json`|核对最终分析回执、摘要和缺失分母。`engineering_pass` 表示是否达到筛选门槛，分析完成也可能未达标|

文件缺失或记录停滞时，把尚不能确认的状态记为 `unknown`。不得据此启动、重启、接管或暂停旧作业。下面的守护工具只适用于本仓库创建的独立运行工作树。

## 独立工作树恢复工具

`experiments/numina15_boundary_r2/guidance_learning_pilot/phase6a_guidance_credit/recovery/guard.py` 是可选的运维工具。D2 训练和断点加载由 run5.py、trainer5.py、checkpoint5.py 负责，均不导入此工具。没有守护进程也能依靠原入口手动恢复。旧服务器上固定的 unit、状态文件、日志和 PAUSE 不会自动接入。

## 只读检查

在已由 record_run.py 创建的 D2 独立工作树中加载本机配置，按 README 将 KBAT_ROOT 和 KBAT_RUN_DIR 设为该工作树，进入 phase6a_guidance_credit。下面的命令只核对身份并打印从本机工作树路径推导的服务名。它不会启动服务、访问 GPU 或提交作业。

```bash
"$KBAT_PYTHON" -IB recovery/guard.py --unit-name
```

本地 CPU 单测可从开发仓库根目录直接执行。

```bash
python3 -IB tests/test_d2_guard.py
```

## 运行边界

- 只有另行授权正式运行时才可使用 `--attach`。它允许后续自动重启，不能用作状态查询。工具本身在前台运行。首次接管要求已在运行的同名临时 user service、正确的 WorkingDirectory、主进程工作目录和 run.lock、同一组显式路径变量、完整的协议和 CPU 预检文件。要求该 unit 启动的是本工作树的 `bash reproduce.sh full`，失败退出后能够被收集移除。使用受限 GPU 分配或非 systemd 调度时请由原调度器处理恢复。
- 必须保持 KBAT_RUNS、KBAT_ROOT、KBAT_RUN_DIR、外部资源变量和 PATH 一致。使用独立 run_id，保留工作树。不得将开发仓库或历史目录作为运行目录。授权前先检查既有状态。恢复器拒绝新建首个训练任务。
- 接管后只在确认原服务失败并退出、锁释放、代码和配置封存一致、进度未倒退、断点和已有 GPU 冒烟回执满足校验时重试。使用原入口和资源检查。无进展时等待 60、180、600 秒，累计最多 12 次。驱动、瞬时资源竞争和分布式连接等已分类故障可以重试。未知原因、人工停止、校验失败、损坏迹象和新的外部实例均停止自动恢复。未确认故障时禁止靠猜测重启。
- 监督记录在独立运行的 logs/recovery.json、logs/recovery.jsonl 和 incident 文件中。事件记录只记涉及的日志文件名，不复制正文。创建 `recovery/PAUSE` 会阻止后续恢复，不终止已有训练。删除 PAUSE 不会清除已有 stopped 或 blocked 记录。人工核查后再决定恢复方式。
- 本次只做合成数据、模拟服务接口和隔离工作树身份测试。未实测 systemd、GPU 重启、断点加载或分布式恢复。自检不接管正在运行的服务。

## E2 工作树和接续

从开发仓库根调用 `tools/e2.sh`。入口加载受保护的本机配置，清除外部 Python 路径，切入 `$KBAT_RUNS/<run_id>/workspace`。保持该工作树的 detached HEAD 和已解析配置不变。实验状态和 run_id 见[实验记录](experiments.md#验收与证据)。

已有封存时只读检查用 `bash tools/e2.sh "$RUN_ID" check`。仅首次准备新运行时才从干净提交执行以下 CPU 步骤，已有目录禁止重复登记。

```bash
source configs/paths.local.env
"$KBAT_PYTHON" -IB tools/record_run.py --cpu --worktree --arm E2 --run-id "${RUN_ID:?}" \
  --parent-sha256 e813f2d545a4337bb1d6c24461b6c9e14636da5df8cb179311e467dddcc3d38d \
  -- bash tools/e2.sh "$RUN_ID" full 0,1,2,3,4,5,6,7
bash tools/e2.sh "$RUN_ID" freeze
```

- 仅在明确授权且按共享预约顺序取得整机八卡使用权后执行 `bash tools/e2.sh "$RUN_ID" full 0,1,2,3,4,5,6,7`。前台命令持有同一运行的排他锁，需保持会话。它不申请外部预约，不继承 D2 的共享卡许可。仅查看进度时读取 `outputs/status.json` 和 `outputs/logs/`，不重复调用 full。
- 等待原 D2 训练审计及正常分析完成回执，核对适配器与评估产物摘要。发现恢复异常、待重启或 PAUSE 即停止。按 5A 空闲判据每 30 秒轮询，间隔 5 秒二次确认。临时目录重放历史 A2 第 251 批回答，核验四 rank、父指纹、真实损失、梯度、更新和重载，保留 smoke.json。正式训练另起进程从完整 R1 恢复，禁止使用重放回答或冒烟断点。
- 在 `outputs/formal/E/` 核对 fork.json、latest.pt、周期硬链接和批次指标。latest.pt 原子替换后才提交该批指标。异常后保留全部文件，经核查再用同一 full 命令恢复。已有原回答按适配器摘要、顺序和种子校验后复用，训练判分异常停机。断点回退、身份不符、已提交记录缺失或损坏时停止，禁止清空重跑。
- `outputs/training.json` 核对 250 批、2,000 题、16,000 条、路由、权重及更新。独立回答、评分及回执在 evaluation/E2 下。按题数据见 questions.json，配对结果见 results.csv 和 paired.json，中文摘要见 REPORT.md，GPU 进程分配时长和环境见 logs 下 cost、environment 文件，最终核对 completion.json。完成后按实际结果更新研究文档。

## G2 工作树和恢复

从开发仓库根执行，使用本机配置和本次独立的 G2 运行目录。校准与正式任务各自有独立的 worktree 和回执。不要在校准目录调用正式入口。已有运行禁止重新登记。若未来获准使用新的运行 ID，先从干净提交用与 E2 相同的 `tools/record_run.py --cpu --worktree` 流程登记，指定 `--arm G2`、完整父摘要及 `g2-aux-` 前缀，再只执行一次 `bash tools/g2.sh "$RUN_ID" freeze`。

- 只读核验用 `bash tools/g2.sh "$RUN_ID" check`。核对 run.json、工作树提交、代码来源、父状态、子配置、CPU 测试、冻结分组、历史缓存清单与环境。以 `outputs/protocol.json` 为准。训练进程只接收清单、训练历史和冻结参数，独立评估分组不参与路由。
- `bash tools/g2.sh "$RUN_ID" smoke 0,1,2,3` 临时重放 A2 首批，在四个 rank 从 R1 恢复，做一次临时联合更新并重载断点，留下 `outputs/smoke.json`。通过即退出。重复调用核对已有回执。正式阶段另起进程从原始 R1 或本运行最新断点加载。
- 正式授权和共享预约满足后，前台用 `bash tools/g2.sh "$RUN_ID" full 0,1,2,3,4,5,6,7`，或后台用 `bash tools/g2_service.sh "$RUN_ID" start`，二选一。后台使用 systemd 用户临时服务，需用户总线正常且启用 linger 才能退出登录后持续运行。不会跨机器重启自动登记。可用同组八卡参数单独执行 `train` 或 `eval`，后者要求完整训练。已有全部独立回答后 `bash tools/g2.sh "$RUN_ID" analysis` 仅补缺失的 G2 评分与统计。不会重训对照。
- 进度用 `bash tools/g2_service.sh "$RUN_ID" status`、`journalctl --user -u "kbat-$RUN_ID.service" -n 30` 和 `outputs/logs/` 查询。后台安全停止用 `bash tools/g2_service.sh "$RUN_ID" stop`，先设运行根目录 PAUSE，再只停本运行服务进程组。避免删除任何断点或作答。状态文件记录最后阶段，判断是否活跃还要看服务、进程和锁。
- 同一运行持排他锁。资源不足时等待，按角色检查可用显存和利用率，两次确认间隔 5 秒。仅对识别出的通信或设备争用暂态错误在 60、120 秒后各重试一次，重验协议。评分、身份、文件和数值异常停机排查。训练评分超时沿用冻结回退，无法解决时保留原回答。确认服务已停止、资源仍获准且问题消除后，手工移走本次 PAUSE，再用同一启动命令续跑。禁止更换协议或重建目录绕过错误。
- `outputs/formal/G/latest.pt` 原子替换是批次提交点，恢复时补齐 pending 指标或复用与当前适配器、顺序、种子一致的已保存回答。结束后核对 training.json、evaluation/G2、questions.json、results.csv、relation.csv、delta.csv、REPORT.md 和 completion.json。日志 cost 文件按子进程占卡时间计费，被强制中止的未结算时段须另核算。

## Phase 7B 固定前缀续写诊断

- 固定运行目录为 `$KBAT_RUNS/phase7b-truncation-recovery-20261218`。在开发仓库执行 `bash tools/phase7b.sh status` 只读查询，或加载本机配置后查看该目录的 `service.log`、`gpu-*.log`、`score.log`、`post.log`。按完成分片估算的时间会受题组、并行度及最后几个长回答影响，不能作为完成依据。服务名依次为 `kbat-phase7b-20261218`、`kbat-phase7b-score-20261218`、`kbat-phase7b-post-20261218`。systemd 用户瞬态服务可跨断连，退出后自动回收，不能跨重启。
- 只读核对 `preflight.json` 和 `gpu_protocol_index.json`，后者封存实际推理提交及清单摘要。旧 `gpu_protocol.json` 属于设备编号不兼容、未生成回答的首次启动。推理在独立的 `index-workspace`（8ed01f7）运行，评分在 `score-workspace`（dd0c278）运行，初始后处理在 `analysis-workspace`（ecec812）运行。冻结环境通过 `KBAT_LOCAL_ENV` 指向开发仓库受保护的配置文件。不同工作树不互相更新。
- `inputs/` 固化每个前缀、题号、原样本索引和续写种子。`smoke.json` 是八条真实冒烟的校验回执。正式执行直接复用冒烟输出。每个分片的提交点是 `suffix/<分片>.json`，按分片锁和原子禁止覆盖写入。`graded/<分片>.json` 关联续写摘要，保存各唯一长度的完整前缀评分。评分器用尽原有重试后标为未知，不可记错或自行放宽超时。推理和评分完成分别以 `inference.json`、`scoring.json` 的分片摘要集合为准。
- 若中断，先核实对应服务、进程、锁、工作树提交和文件摘要。只在仍获授权且相应回执缺失时，用原工作树、原配置、同一服务名接续对应的 `bash tools/phase7b.sh run` 或 `bash tools/phase7b.sh score`。推理按卡检查空闲显存至少为总量的 82% 加 4 GiB，设备编号用 PCI 顺序。不要删除分片、重建前缀、重复采样或改用最新提交绕过身份检查。非正常退出若留下没有结束时间的 `cost/` 记录，须先按日志核对实际占用，不能把估算当成已核实成本。
- 完成后的 CPU 检查为 `bash tools/phase7b.sh test` 和 `bash tools/phase7b.sh verify`。四条件统计、读回检查、作图及缺失敏感性依次对应 `analyze`、`verify`、`figures`、`sensitivity`，仅依赖已有响应与评分。主表已有回执时保留原文件。检查 `results/analysis.json`、`results/verified.json`、`results/figures/` 和最终交付清单。不得据诊断结果自动启动任何训练。
