# KBAT 服务器运维与实验生命周期

**操作原则**　训练机只向本地磁盘提交。Lab 从只读发布区主动拉取。监控没有实验控制分支。遇到备份告警，先保留实例和磁盘，检查最后可信批次，修复传输。只有操作者在已有授权范围内才能请求暂停或恢复。代码在独立候选分支，部署、GPU 验收和生产切换均未进行。

## 先看当前风险

|负责人想知道的事|在哪里看|如何判断|
|---|---|---|
|正在算、已退出还是状态未知|训练机 `status`、`recover probe`、`monitor --job`|以当前 attempt、监督进程、锁和退出回执为准。心跳过期只告警。候选 `monitor --store` 只报告持久化进度，不能推断进程已死|
|实例突然丢失会少多少进度|训练机 committed，Lab verified|相同运行和代次下，差值为尚未在 Lab 确认的批数。只有 Lab 时使用最后观测的发布批号，可能低估积压。断网后尤其要核对时间|
|能否在新目录恢复|`backup verify` 或 `recover plan`|核对身份、点、完整父链、摘要和在途项。只看到日志、文件数、下载进度或一份 LoRA 都不足以恢复|
|能否结束归档|`backup finalize`|必须成功返回 `LAB_VERIFIED`，保存输出中的 point、identity 和时间并核对预期运行。中间点、训练完成、外评前缀和陈旧状态都不能作为关机依据|

### 这次为什么停在第 18 批

首代 Lab 旧监控 `B0-01/watch.before-20261229.py` 第 15–23、48–56 行，用训练机 `observe.py` 返回的原生提交数减 Lab `VERIFIED.batch`。在未满 64 批、状态为 STARTING 或 RUNNING 且没有暂停标志时，第 51 行把差值 ≥ 8 写成了自动暂停条件。代码中的原因是 `two unverified 4-batch intervals`。同一脚本还检查磁盘、积压超过 4 批且停滞 300 秒、心跳过期。阈值来自这份仓库外脚本。

现场记录从 16 − 9 = 7 变为 **17 − 9 = 8**。此时导出只有 16 批，心跳年龄 18 秒。旧脚本第 25–31 行独占写 guard-event，经 SSH 发出 `kbatctl pause`，日志返回码 0。下一次采样已见暂停请求。[control.py](research/control.py) 写 PAUSE_REQUEST，[isd_device.py](portable/isd_device.py) 传递并校验路径，[isd_adapt.py](portable/isd_adapt.py) 的 pausable 在下一批入口返回。第 18 批已在途，最终在 18 批边界暂停，Lab 随后验证到 18。拉取器 [due](research/puller.py) 中的 4 批规则只决定同步时机。后修的 watch 和后续两代已把积压改为告警，仍保留磁盘预测控制。**现场原有监控没有被本次改动替换或停用**。

## 谁在什么地方工作

```mermaid
flowchart TD
  A[负责人核对计划、快照、主机和授权] --> B[Lab 部署预览及目标端准入]
  B --> C{选定执行入口}
  C -->|默认正式路径| D[独立监督进程与正式后端]
  C -->|显式 candidate| E[Unified Trainer]
  D --> F[原生批提交]
  E --> G[Journal.commit 原子提交]
  G --> H[Journal.export 与 Device.backup]
  F --> I[bridge.watch 和 journal.spool]
  H --> J[训练机本地发布 index.json]
  I --> K[训练机本地发布 HEAD]
  F -->|下一批| D
  G -->|本机导出成功后下一批| E
  J -.只读增量拉取.-> L[Lab puller]
  K -.只读增量拉取.-> L
  L --> M{对象、身份与状态校验}
  M -->|中断或失败| N[告警、保留旧点和分片、退避重试]
  N --> L
  M -->|通过| O[Lab VERIFIED 恢复点]
  D --> P[最终学生及完整外评]
  E --> P
  P --> Q[发布 archived]
  Q --> L
  O --> R{终态同步与复核}
  R -->|不完整| S[ARCHIVE_PENDING]
  R -->|完整且最新| T[LAB_VERIFIED]
  O --> U[人工选择恢复点和全新目录]
  K -->|同机固定 HEAD| U
  U --> V[隔离旧写者、独立授权、重新准入]
  V --> C
  J -.观测.-> W[monitor 只输出统计与告警]
  K -.观测.-> W
  O -.观测.-> W
```

- **科研层**　[iteration.consume](src/kbat/orchestration/iteration.py)、[科研算子](src/kbat/science/operators.py)、[Update](src/kbat/unified/update.py) 负责采样后的科研计算与更新。它们不读取服务器连接配置、备份进度或 Lab 心跳。
- **统一候选训练机**　[Trainer.run](src/kbat/unified/trainer.py) → [Journal.commit 与 export](src/kbat/unified/state.py) → [Device.backup](src/kbat/unified/device.py) → [replica.replicate](src/kbat/unified/replica.py)。先持久化状态与回执、原子更名，再发布 recovery.json。镜像在本机逐个校验并最后更新 index.json。此段仍有同步本地 I/O，磁盘故障会阻断。单独 [eval](src/kbat/unified/launch.py) 完成后才发布外评结果。CPU 模拟不会产生正式终态。
- **现有正式训练机**　[kbatctl](kbatctl) → [control.dispatch](research/control.py) → [监督进程](portable/supervise.py) 和 [job](research/job.py)。原生提交由独立 [bridge.watch/seal](research/bridge.py) 收齐配对评分后交给 [journal.spool](research/journal.py)。对象先落盘，再发布 COMPLETE 和 HEAD。导出滞后会记录 export-status，终态封存失败须处理。
- **Lab**　[continuity.py](research/continuity.py) 管理备份与恢复，[puller.py](research/puller.py) 负责身份固定、增量、断点分片、容量检查和重试。原生按首点、相隔 4 批、30 分钟或阶段切换提升恢复点，统一候选按新索引追赶。[unified_archive.py](research/unified_archive.py) 独立验证受限文件集合、字节摘要、事务及张量、在线证据和终态外评。`VERIFIED` 是原子更新的恢复指针。`LAB_VERIFIED` 是终态核验结果，没有这一名称的普通进度文件可替代核验。
- **管理边界**　[monitor.py](research/monitor.py) 只读，无 SSH 命令执行器、暂停、重启或接管接口。通过系统只读账号和文件权限隔离监控用户。能以训练用户执行任意 shell 的人仍有账户本身的权限，子命令不提供操作系统沙箱。服务器适配使用 [deploy.py](research/deploy.py)、[runtime_gate.py](research/runtime_gate.py) 和 [runtime_policy.py](research/runtime_policy.py)。

## 统一入口操作顺序

以下是将来获授权后的命令模板，变量均由当前服务器的部署记录和可信回执提供。使用干净的同一版本、核准解释器、私有目录和绝对路径。命令中的 `STORE` 是正式任务集合，`LIVE` 是单个候选训练目录，`PUB` 是独立本地发布目录。两种格式不能交叉恢复。

### 部署、预检和启动

```bash
./kbatctl deploy --target "$ALIAS" --bundle "$BUNDLE" --sha256 "$SHA"
./kbatctl preflight --help
./kbatctl plan --config configs/research/example.json
COMMON=(--platform vast --root "$ROOT" --kit "$KIT" --store "$STORE" --method "$METHOD" --instance "$INSTANCE" --generation "$GEN" --export-root "$EXPORT")
./kbatctl train "${COMMON[@]}"
```

deploy 默认预览，`--cpu-only` 才会实际远程安装。按[部署手册](docs/integration/VAST_DEPLOYMENT_GUIDE.md)完成 CPU 票据、目标预检和必要的独占设备验收。正式 train 预览后，只有已授权运行才能追加 `--execute-formal --confirm-exclusive-gpu`。三基线需要串接外评时加 `--include-eval`，I 系列走既有 Level 1。单独外评使用 `./kbatctl eval --help` 指定匹配的 manifest、方法和评估套件。不要对只到 trained 的旧链推断归档已完成。

### 两端观察与 Lab 备份

```bash
JOB="$STORE/jobs/$RUN"
./kbatctl status --store "$STORE" "$RUN"
./kbatctl progress --store "$STORE" "$RUN"
./kbatctl logs --store "$STORE" "$RUN"
./kbatctl monitor --job "$JOB" --follow --interval 60 >> "$OBSERVATIONS"
```

在 Lab 创建仓库外的私有 JSON 配置 `C`，权限 0600，目录 0700。字段为 `mode=sftp`、`host`、整数 `port`、`user`、`key` 与 `known_hosts` 的私有文件路径、只读视图的 `source`、Lab 的 `vault`、`run`、`instance`、`generation` 和独立核准的 `identity`。原生 identity 取正式启动回执的 identity_sha。候选必须额外指定 `format=unified-v1` 和对应 plan 的 publication_identity。只在离线演练中使用 `mode=local`。不要从待核验文件反向接受信任摘要。

```bash
./kbatctl backup start --config "$C"
./kbatctl backup test --config "$C"
./kbatctl backup status --config "$C"
./kbatctl monitor --config "$C" --follow --interval 60 >> "$LAB_LOG"
```

start 启动独立守护进程，首点之前 test 可能暂时失败。常规轮询约 60 秒，失败从 5 秒退避至最多 300 秒。SFTP 只允许固定主机指纹、无交互和续传，服务端应限制为只读 internal-sftp，禁用 shell、转发及 PTY。每个代次单独保存对象和状态。`backup pause/unpause/stop` 仅控制拉取器。失败后核对 retries、remaining、last_success、alerts 和 verified。不要删除 partial 或已验证对象。Lab 重启后检查 daemon 心跳及锁，再显式 start。新鲜启动凭证策略如已启用，`backup readiness --config "$C"` 只输出 Lab 观察，由独立核准的认证中继交给 [runtime_backup.receive](research/runtime_backup.py)。没有认证中继时不能假造健康回执。

监控可见两侧本地文件时能够合并 `--job --config`，或用 `--store "$LIVE" --publication "$PUB" --config "$C"`。不同服务器各自运行，按相同身份对照，避免为监控开放远程控制。监控每行输出 JSON，重定向到独立私有日志并由运维轮转。空间预测按最近最多三批中最大状态和同步权重之和估算，已知同盘发布再计一份，异盘分开报告。默认保留 64 GiB 的预测告警线可用 `--reserve-gib` 调整。估计不覆盖临时文件、配额、inode、评估缓存及其他作业增长。它只告警，不能替代真实磁盘准入。

### 明确暂停、同机恢复和换机

```bash
./kbatctl pause --store "$STORE" "$RUN"
./kbatctl recover probe --job "$JOB"
./kbatctl monitor --job "$JOB"
./kbatctl recover same-instance --job "$JOB" --point "$POINT" --identity "$ID"
./kbatctl recover same-instance --job "$JOB" --point "$POINT" --identity "$ID" --write --dest "$NEW"
./kbatctl recover permit --restore "$NEW" --receipt "$RECEIPT" --job "$JOB" --instance "$INSTANCE" --generation "$NEXT" --fence local --reason "$REASON" --write
```

正式 pause 只支持两种 I 系列。收到请求后等 PAUSED 和旧进程完全退出，不能把请求当成停机成功。MONITOR_ONLY 继续观察，UNKNOWN_BLOCKED 人工查明。只有 INACTIVE、无未知生成、原生末批与固定本机导出点一致时才能走同机路径。监控提供 point 和 identity，须对照可信启动记录和 HEAD。导出不完整时先查 `recover seal`，确认退出并获授权后才用 `--write`。同机路径只读本地数据，不经 Lab 下载，不启动模型，不重跑部署。可直接带 `--write` 作一次完整校验及独立副本重建，获得 receipt。空间不足时禁止覆盖旧目录。

permit 单独记录原因和新代次，未启动训练。使用新 `--store`、新 `--generation`、相同源码与科研身份，按原 train 命令追加 `--restore "$NEW" --receipt "$RECEIPT"`，先预览，再按授权执行。启动时重新检查旧写者。普通未启用 continuity 的正式任务才用 `resume`。已核准硬件缓存命中时复用 GPU 探测、NCCL 和共享内存验收。主机、启动代次、设备、环境、检查记录、有效期、可观测性和上次退出都受核对，实时资源、授权、身份及恢复安全检查仍执行。新运维源码会改变 gate_sha，旧审查文件不能直接沿用。

换机先隔离旧写者，重新核准主机指纹、账户权限、部署环境、空间和设备，更新目标别名、地址、端口、目录、实例和代次。旧机不可用时走 Lab `recover plan --config "$C"` 和 `recover restore --config "$C" --point "$POINT" --write --dest "$NEW"`。原生跨机交付使用独立 restore-only 身份及 `recover send`，在目标检查导入，按[接管手册](docs/integration/VERIFIED_BACKUP_RESUME.md)单独授权。统一候选只支持恢复到新的本地目录，不使用原生 send/permit 格式。新 Lab 配置首次启动前可执行 `backup seed --from-config "$C" --config "$NEXT_C" --write`。只复用旧代验证过的内容字节，不继承 VERIFIED 或控制状态，仍按新发布点独立校验。

### 统一候选的显式入口

```bash
LABELS=(--instance "$INSTANCE" --generation "$GEN")
GUARD=(--ledger "$LEDGER" --timeout-seconds "$SECONDS_LIMIT")
./kbatctl candidate plan --platform "$PLATFORM" --method "$METHOD" --run "$RUN" "${LABELS[@]}"
./kbatctl candidate train --platform "$PLATFORM" --method "$METHOD" --run "$RUN" --store "$LIVE" --backup "$PUB" "${LABELS[@]}" "${GUARD[@]}" --execute
./kbatctl candidate pause --store "$LIVE" --run "$RUN" --request
./kbatctl monitor --store "$LIVE" --publication "$PUB"
./kbatctl candidate eval --store "$LIVE" --backup "$PUB" "${LABELS[@]}" "${GUARD[@]}" --execute
```

上面 train 和 eval 是真实设备命令模板，分别要求授权和八张明确分配的设备。I 系列训练另加 `--history` 和 `--isd-layer`，参见[操作指南](docs/OPERATIONS_GUIDE.md)。真实候选必须成对传实例和代次，明确总时限，并预置权限 0700 的独立持久卷账本目录。训练与接管必须指向同一权威账本。CPU 演练仍可省略发布标签。暂停请求绑定 run 与源码，在下个批边界生效。已确认退出后以相同训练参数追加 `--resume`。已达到所请求批次且交接齐全时，验证后返回 PREFIX_ALREADY_COMMITTED。尚需计算时仍执行对应模型准入。若主目录损坏，可用 `candidate restore --backup "$PUB" --store "$NEW"` 恢复到新目录并另配新发布区。完整外评必须沿用训练的发布绑定。不同运行、源码、后端或配置不可混用。

当前设备入口要求平台与实际机器匹配，默认 lab。I 系列的历史根为冷恢复目录下的 `stage0c/isdpo/reference`，私有层取同一源码构建时产生的 `integrated/runs/research/` 下 I 方法协议目录。每次需要执行压力检查时使用无旧回执的新层。中途恢复保持完整压力准入。编译缓存损坏时保留旧目录，人工排除未决请求后用 `--fresh-compile-cache` 新开隔离缓存。不会自动重试生成。

只读 `candidate points --backup "$PUB"` 显示保留的历史索引，`candidate restore --point` 可以把完整前缀还原到空目录。旧点仅供审查，不能据此重发丢失的请求。接管前先停用旧写者并核对独立账本、最新签收点与新发布区，使用新代次和 `--retired-point` 指定经确认的原发布点。缺权威账本、存在未决意图或无法隔离旧写者时停止接管。不同故障域需要部署方证明，单独分区号无法证明这一点。

### 最终归档和费用

```bash
./kbatctl backup verify --config "$C"
./kbatctl backup finalize --config "$C"
```

verify 核验现有恢复点。finalize 强制同步并核验最后发布点，只有最新完整 archived 才成功。若拉取锁正被占用，等本次传输结束后重试。若只见 trained、缺少外评或发现损坏，保留源数据和实例，查明缺漏。不得用空文件、重写摘要或人工填状态结案。完成后单独按保留策略归档日志、回执、Lab 仓库和用于恢复的同版源码。关闭实例、删除卷、清理历史均须另行授权。

- 正式训练的分离监督进程、工作进程、本机导出器分别驻留到结束。Lab 拉取器应常驻到归档确认，monitor 可随时退出。已分离进程在操作系统保留会话的前提下不依赖 Codex 或 VS Code。候选 train、eval 和 monitor 默认前台运行，需事先使用获准的持久会话或作业管理器。断开前台终端可能终止它们。没有安装自动重启或开机服务。
- 网络慢、Lab 离线、积压 8 或 16 批、SSH 短断、单次失败和过期监控心跳只增加丢失风险。真实事务错误、写盘失败、校验损坏、并发写者、未知生成、设备或评分失败、LoRA ACK 缺失、授权暂停、明确停止或监督超时可阻断启动、推进或恢复。正式准入时的备份可用性检查仍生效。Stage 1 设备验收有自己的超时规则，不用于日常训练观察。
- 云端实例闲置、等待同步、暂停后保留实例，以及磁盘、快照、网络流量、跨机复制、真实预检、训练与评估都可能产生费用。暂停训练不会自动释放租用资源。只读监控不会申请新实例或开启 GPU 工作。
- 复核用 `CUDA_VISIBLE_DEVICES='' python -IB tests/server_operations.py`，仅在隔离的干净检出与核准 CPU 环境运行。测试使用本地临时目录和模拟断线。没有验证真实 SSH、SFTP 权限、云端容量、GPU 或真实六基准归档。
