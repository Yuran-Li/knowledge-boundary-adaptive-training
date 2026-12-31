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
- **Lab**　[continuity.py](research/continuity.py) 管理备份与恢复，[puller.py](research/puller.py) 负责身份固定、增量、断点分片、容量检查和重试。原生按首点、相隔 4 批、30 分钟或阶段切换提升恢复点，统一候选首点立即拉取，随后每增加 4 批或满 30 分钟追赶，trained 和 archived 强制同步。[unified_archive.py](research/unified_archive.py) 独立验证受限文件集合、字节摘要、事务及张量、在线证据和终态外评。`VERIFIED` 是原子更新的恢复指针。`LAB_VERIFIED` 是终态核验结果，没有这一名称的普通进度文件可替代核验。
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

新验收在源码仓库外使用独立、持久的本地目录。同一块盘可以分别容纳训练根、发布区与私有状态目录。显式指定 `--ledger`，同一实例各次启动沿用原目录，不能另建目录绕过锁。迁移包恢复后在包内 `code/<提交号>` 使用以下入口，`T` 指向恢复根。先进入已授权的持久会话（如 `tmux new -s kbat-g0`），再在会话内设置环境与参数。监督父进程负责限时与子进程清场，不保证前台 SSH 断开后仍存活。

```bash
export KBAT_PYTHON="$T/runtime/env/bin/python" KBAT_DATA_ROOT="$T/stage0c/private"
export GIT_OPTIONAL_LOCKS=0 HF_HUB_OFFLINE=1
LIVE="$T/runs/$RUN/$GEN/train"
PUB="$T/backup/runs/$RUN/$GEN"
LABELS=(--instance "$INSTANCE" --generation "$GEN")
GUARD=(--ledger "$LEDGER" --timeout-seconds "$SECONDS_LIMIT")
./kbatctl candidate plan --platform "$PLATFORM" --method "$METHOD" --run "$RUN" "${LABELS[@]}"
./kbatctl candidate train --platform "$PLATFORM" --method "$METHOD" --run "$RUN" --store "$LIVE" --backup "$PUB" "${LABELS[@]}" "${GUARD[@]}" --execute
./kbatctl candidate pause --store "$LIVE" --run "$RUN" --request
./kbatctl monitor --store "$LIVE" --publication "$PUB"
./kbatctl candidate eval --store "$LIVE" --backup "$PUB" "${LABELS[@]}" "${GUARD[@]}" --execute
```

以上 `candidate eval` 读取已完成训练的原交接套件。五法 Student 的六基准评估统一按[独立 Level 2 外评](docs/evaluation.md)使用 `--suite level2 --model-manifest`、独立输出和发布目录，保留多卡调度。两种 I 方法训练仍按 Level 1 交接。外评必须另获授权，`--through-slots` 只截取有序前缀，不能保证六个基准均被覆盖。

以上为设备操作模板，仅在获准后执行。实例、代次和监督总时限必须明确。可省略 --ledger，已有 runs/candidate-local 时复用，否则默认使用工作根的 runs/.ledger。它保存单写锁、本地事务和模型兼容凭据，需要本机持久目录、0700、当前用户所有、与训练及发布目录互不包含。三者可在同一盘。所有操作者须固定使用同一状态目录，禁止另开目录绕过互斥。该锁不跨机。训练与外评分开执行。训练完成、模型导出、外评完成、本地发布、Lab VERIFIED 和终态 LAB_VERIFIED 各有独立证据。

**禁止 Codex 临时引入未经负责人确认的自动暂停规则。** 监控默认只读，不能因低吞吐、时间经过、规划余量、备份落后、断网或心跳过期控制训练。必须通过已有授权接口请求实验控制。远端失联期间报告最后已验证批次和未备份量，最新状态不可见时标为未知。关闭编辑器前确认进程由持久会话或作业调度器托管，前台 SSH 退出可能导致挂断。

#### 候选训练的可选负载均衡

在 `candidate plan` 和 `candidate train` 中用相同的调度选项。两个开关都省略时仍按题号分训练卡、按槽号顺序生成。训练时使用非原始分片还须加 `--ack-dropout-drift`。

|对照|训练分片|生成顺序|
|---|---|---|
|S0|默认|默认|
|S1|`--placement weighted`|默认|
|S2|默认|`--rollout-order length`|
|S3|`--placement weighted`|`--rollout-order length`|

训练先完成整组评分和路由，再按有效回答的学生、教师和额外前向代价将整题分配给当前负载最轻的 rank。全局分母和逐槽归约顺序不变。重新分片会改变回答对应的 rank dropout 随机流。生成只调整每卡待发顺序，沿用原槽号、设备、种子、预算和权重版本。按训练前已冻结的训练集分层从 zero、mixed 到 all_correct 排序，同层优先提示超过 120 token 的题。未知分层的批次沿用原顺序，受锁资产校验仍须通过。vLLM 批内顺序可能影响逐 token 结果。

更改调度需新运行身份。恢复时沿用原选项与源码。不同运行时身份不能直接拼接轨迹或作为同一执行条件的配对科研结果。`--telemetry` 记录 `placement_compute`、`placement`、`rollout_order`、`rollout_priority` 等启用项，可用于核对分配和耗时。

#### 同卡 Hybrid 8+8（显式启用）

在 S3 的 plan 和 train 选项中增加 `--hybrid`。训练示例为 `--hybrid --placement weighted --rollout-order length --ack-dropout-drift --telemetry`。省略 `--rollout-order length` 可保持原始队列顺序。八个引擎按槽号模 8 分发，八个训练 rank 按整题负载分配，空分片仍参与屏障。冻结配方不变，实际拓扑以运行身份为准。跨拓扑续训不受支持。旧轨迹按原源码和原调度恢复，Lab 核验八流备份时也必须使用支持该拓扑的版本。

[显存切换](src/kbat/unified/residency.py) 只支持已验证的 vLLM 0.8.4 V1 分配器接口。两套冻结底座常驻，各引擎按 0.64 比例规划显存。在本批评分、路由和必要的旧策略 prefill 完成后，排空请求并清除前缀索引，仅解除 KV 页映射。训练侧完成全局更新并释放临时显存后恢复同一虚拟地址，按版本确认八份 LoRA，再提交及导出。只有初次启动和进程重启重建引擎。监控中 `lora_sync` 包含主卡释放临时显存和 `hybrid_wake`，各子项不可重复累加。

Hybrid wave16 的 I 系列可复用同一提交、同一环境和引擎配置已通过的基线探测，保留原始签名，仍须校验私有层并具备独立的压力测试凭据。五种方法共用训练入口。短程验证不代表 64 批稳定性或长期科研结果等价。

#### 启动检查

I 系列在本次启动刚完成压力测试时，进入训练前最多等待 15 秒让测试进程释放 GPU，每隔 0.5 秒复查，最多重试 30 次。仅等待刚结束的测试回执所列进程或无进程时的显存和利用率残留。外部或未知 PID、设备身份变化立即拒绝。超时按卡报告占用、PID 与原因。原有设备锁和两次空闲检查仍须通过。命中完整准入凭据时不额外等待，等待阶段不会重跑预检。

1. 首次部署核验包、资产、内存、设备、NCCL 和运行环境。部署硬件验收命令独立于候选训练。以 --offline-preflight 代替 --execute 可以在无设备时预留新 run、验证本地身份和空间。随后必须沿用原参数并加 --resume。设备授权允许时用 --execute --preflight-only 在实际模型准入后停止。
2. [launch.admit](src/kbat/unified/launch.py) 仅在缺少可信兼容回执、环境或相关配置变化、显式重建编译缓存时执行完整模型检查。默认 wave16 执行一次基线 gate，I 系列额外执行一次冻结 stress。I 需要 --history 指向冷恢复目录 stage0c/isdpo/reference，--isd-layer 指向按当前源码构建的私有协议目录。重做检查时需提供无旧 PREFLIGHT 的合格层。命中时仍校验层源码，跳过两项压力测试及其外评引擎。保留旧损坏缓存，核清未决请求后显式传 --fresh-compile-cache 生成独立命名空间，禁止自动重发生成。
3. 每次实际启动仍核对设备 UUID、驱动、型号、可见卡、内存、共享内存、资源配额、包和模型内容、科研输入及锁。当前启动环境和二进制摘要影响兼容性。冻结版 PyTorch 的 `PYTORCH_CUDA_ALLOC_CONF`、`PYTORCH_NO_CUDA_MEMORY_CACHING`、`PYTORCH_NO_HIP_MEMORY_CACHING`、`CUBLAS_WORKSPACE_CONFIG` 和 `CUDNN_FRONTEND_ATTN_DP_WORKSPACE_LIMIT` 均纳入模型回执身份。相关值变化后须有匹配证据，不能沿用旧环境回执。旧硬件入口的 24 小时窗口不用于模型压力测试复用。正常设备变化不能在原轨迹上静默接续。
4. 同机先确认旧进程退出，带原参数 --resume。先验证提交链、模型、优化器、RNG、身份和发布点，拒绝未决生成、冲突写者及损坏文件。正常续训原地读取，无整链搬迁。已达目标时复验交接与归档后快返，不派发外评。需要新批时才初始化训练模型、恢复状态与同步 LoRA。暂停请求到下一批边界生效。
5. [continuity.space](src/kbat/unified/continuity.py) 按文件系统分别计算下一批状态、适配器、诊断、并发写入、缺失镜像和 inode。临时文件改名不再计第二份完整状态。全程空间预测偏低只告警。下一批写入不安全才在批次边界返回 PAUSED_STORAGE，初始空间不足拒绝启动。运行中实际写盘失败停止提交，先核验最后完整点，禁止自动删除唯一资产。

授权总时限按每次 CLI 调用分别计算，含准入时间。到限或收到停止信号，监督进程会终止本任务子进程。跨命令的付费预算须按剩余总时间分配。写入不安全、提交或身份校验失败、单写冲突、未决生成、非有限数值、设备及关键进程故障、LoRA 确认失败会阻止推进。监控心跳、备份积压和规划告警均无自动停止权。

#### 接管与签收

- 本地导出失败须修复发布区并从已提交点续接。网络失败保留本地索引和 Lab 分片，拉取器独立重试。禁止用镜像代替 Lab 签收。终态执行 backup flush 和 backup verify，核对最终归档再释放实例。
- 用 candidate points --backup "$PUB" 只读定位完整前缀。candidate restore 可还原到空目录，独自不能授权回滚。原状态目录仍在时，只允许新代次用 --resume --retired-point "$POINT" 接管相同已确认点。若本地签收落后，必须由独立 Lab 证据证明是相邻、同源的已提交后继，或完整归档。
- 整机丢失时先确认旧任务已经停止或隔离。无法确认时等待人工决定。按上文 recover restore 只从 Lab 当前 VERIFIED 还原，将完整目录含隐藏回执交付新机，复核源码、run、历史和配置。使用新实例标签、新代次、新发布区、原训练参数，加 --resume --retired-point "$POINT" --accept-gap-through N。后者仅在本地状态已丢失且明确授权时使用，N 为可能到达的最远批次，不知时取 64。仅首次接管传该参数。recovery-gap-*.json 记录原身份、签收批次、可能缺口、未知请求和新代次。只从签收批次的下一批继续。跨机可能损失进度和重复计算，无远端排他保证。
- 登记唯一有效的后继代次，旧尾段仅留审计，不得汇入统计、按成绩选点或重放选定链中的批次。未派发槽可继续，已登记却缺少可信结果的请求必须先核账。

### 目录与归档视图

Lab 的稳定源码、功能工作树和数据分别使用同级的 `kbat-main`、`kbat-dev`、`kbat-artifacts`。通过 `KBAT_ARTIFACTS_ROOT` 指定其他资产位置。Vast 使用 `/workspace/k`，部署时给出 `--root`，候选运行可设置 `KBAT_DEPLOY_ROOT` 或 `--work-root`。同一代的所有进程须使用一致的目录和独占账本。

|用途|相对工作根的约定|
|---|---|
|环境与发布|沿用 runtime、releases/code、stage0c/private 的受检资产|
|候选工作区|默认 runs/RUN/GEN/train，开发指定 `--work-kind dev`，验收指定 validation|
|候选导出|backup/KIND/RUN/GEN。显式 `--store` 和 `--backup` 优先。恢复到新目录，禁止复用旧代|
|原正式入口|runs/records/jobs/RUN。smoke 使用 validation/records。提供实例和代次后导出到 backup/runs/RUN/INSTANCE/GEN|
|进程、日志和临时数据|沿用原 supervisor 的 Run 内 attempts。新工具用 `research.layout.paths` 按代与 attempt 规划 logs、tmp，测试结束只回收本次夹具|
|编译与准入|候选保留 train/.compile 私有目录。机器级 split 账本优先读取历史固定位置，新机固定在 /workspace/k/.kbat-split-admission，不能随工作根重置|

历史任务查询、暂停、接管请明确给出原 `--store`、`--ledger` 和发布路径。首次整包部署需要同盘暂存区与发布锁，沿用部署器的同级目录。手工开发目录、历史 smoke 重试目录以及 SFTP chroot 不随新默认值迁移。新任务不在 /workspace 顶层按日期复制工程。

合并后在 Lab 稳定检出执行。VAULT 指向某一代的本地独立归档，POINT 使用可信最终签收值。标签应来自真实配置，如日期、题量、输出预算和种子。链接仅供读取，不能阻止对目标的写入。

```bash
./kbatctl views --init
./kbatctl views --vault "$VAULT" --point "$POINT" --label "$LABEL"
```

查看 `ckpt/模型/方法/标签-RunID/final/`、`results/模型/方法/标签-RunID/objects.csv` 和 `logs/模型/方法/标签-RunID/identity.json`。批量答卷、概率等通过 CSV 中的逻辑文件名查找原对象。链接不能代替 recover，也不签发授权。未核清身份的早期散装实验继续原位保存。不要强制添加这些忽略入口到 Git。

### 统一候选的 checkpoint 保留策略

仅对新建的 `candidate plan` 和 `candidate train` 传相同的 `--checkpoint-config "$POLICY"`。省略时保持原身份与全量校验。原正式 I 系列仍由 `research/journal.py:needed` 和逐步审计读取每步 AdamW、EMA 与同步权重，不能追溯应用。配置文件使用一个 JSON 对象。

|策略|示例|含义|
|---|---|---|
|rolling|交付配置中选择 `{"policy":"rolling","keep_last":2,"lab_keep_last":2}`|每步提交，当前点包含完整训练状态及其下一次生成 LoRA。保留窗口按独立完整点计|
|milestone|`{"policy":"milestone","every":8,"steps":[3,17],"weights_only":true}`|额外保留指定步和周期步的 Student，设 false 也保留对应 state.pt|
|full|`{"policy":"full"}`|所有中间状态和 LoRA，适用于历史数值复算与动力学分析|

状态内容和逻辑 rank 数由统一训练后端定义，保留模块不转换拓扑。每次保存 Student 用于继续优化、AdamW 一二阶矩与步号用于延续更新、EMA 用于延续教师，RNG、版本和游标约束下一批。LoRA 是生成与外评消费的独立文件。工作区和镜像分别持久化。新清单 `kbat.retained/1` 对每个保留点声明完整依赖，保留所有 commit、判分、回答、概率、路由、梯度与诊断记录、配置身份和评估证据。缺失必需对象即失败。对淘汰步骤只能核对历史事务和摘要，不能恢复当时张量或声称逐步数值重放通过。普通归档签收不证明 GPU 更新逐位一致。

选择 best 时另加 `best` 对象，指定 `split="validation"`、独立数据的 `dataset_sha256`、`metric` 和 `direction="min"` 或 `"max"`。研究者须确保与测试集独立。外部验证方在下一次发布前、对应权重仍可用时，原子放入工作区 `validation-NNN.json`。字段为 step、有限 value、config（digest(best)）、identity（digest(运行身份)）、student（该步 commit.json 中的 version）。仅比较已提供观测，同分取最早步，计划末步仍无观测则拒绝签收。无需也不会触发额外外评。最佳模型不取代最终模型。

**分开管理保存、传输和释放。** 首个有效点、累计四批、有变化且超过 30 分钟、协议规定的收尾点触发 Lab 拉取。Lab 最近两次签收可能不相邻。滚动配置默认只改变恢复集合、传输内容及可回收范围，物理回收仍需显式授权。仅本机且从不启用 Lab 的任务才允许 `local_only:true`。启用 Lab 时，在初始策略中写入专用 `lab_public_key`（Ed25519 原始公钥的 64 位十六进制字符串）。缺少公钥不会允许云端释放。不要使用 SSH 身份作签名密钥。

```bash
# Lab，在私有目录中使用独立、仅本用户可读的 32 字节原始签名密钥
./kbatctl checkpoints --run "$RUN" --config "$C"
(umask 077; set -C; ./kbatctl checkpoints --run "$RUN" --config "$C" --sign "$SIGN_KEY" > "$ACK")
# Vast，经已核准渠道仅交付签名回执后，停写窗口中预览
./kbatctl checkpoints --run "$RUN" --store "$LIVE" --backup "$PUB" --ack "$ACK"
```

两侧默认预览。只有在另行批准后，向对应预览命令追加 `--apply "$POINT"`，精确指定预览的当前 point。先保护指定数量的可恢复点和活跃引用，再持久化退役标志，最后仅释放逐一核过摘要的大型张量。锁冲突、损坏、分片未完成、代次错误或回执过期会阻止回收。预览的 logical_bytes 不保证可用配额同量增加。


手工投递和自动回传不能并行操作同一运行。自动模式见下节。

Lab 当前点按原流程接管。对仍在窗口内的更早点可用 `./kbatctl recover restore --config "$C" --point "$OLD_POINT" --write --dest "$EMPTY"` 提取到全新路径，仅离线核对，不签发当前接管凭据。候选镜像用 `candidate points` 和 `candidate restore --point`，其索引摘要与 Lab point 不混用。历史完整配置继续使用旧恢复路径。

### Hybrid 与滚动备份

本节只适用于新运行。Lab 先初始化本次私有目录并启动一次拉取器。公开配置只包含保留策略和验签公钥。签名材料、SSH 身份、pull.json、plan.json 与 vault 都留在 Lab 仓库外。只读身份继续仅执行 SFTP。签收通过同一已验证主机的独立 SSH 操作别名返回，签名绑定实验身份、实例、代次、完整对象清单、恢复点和签发时间。Vast 只接受 30 分钟内的有效签名。两端都显式启用后，保留最近两个完整点和策略要求的额外对象。过期、分叉、签名或摘要错误时保留文件。无回执时保护未签收的后续状态，等待下次同步。终态要求归档完整且签收投递成功。仅有训练完成或普通暂停不会退出。

前提是同一发布版本已按源码同步流程部署。Lab 的 READER 是已有的 0600 私有 SFTP 配置，只取 mode、host、port、user、key、known_hosts。目标已配置只读 kbatpull 用户和 /workspace/kbat-pull 隔离根，需 Linux POSIX ACL。TARGET 是另一个受信 SSH 别名，具有执行本次签收命令的权限，使用同一主机指纹。请先指定 LAB、READER、TARGET、INSTANCE。LAB 指向包含 kbat-main、prf 和 kbat-runs 的目录。两端使用同一 RUN、INSTANCE、GEN 和 REV。以下示例为 I-SDPO-KBAT Hybrid，不要用旧 Run ID。

```bash
# Lab，保存本次标识。先确认 main 已发布且工作树干净
set -euo pipefail
cd "$LAB/kbat-main"
export KBAT_PYTHON="$LAB/prf/runtime/env/bin/python" KBAT_DATA_ROOT="$LAB/prf/stage0c/private"
RUN="isdpo-kbat-$(date -u +%Y%m%dT%H%M%SZ)"
GEN=g0
REV=$(git rev-parse HEAD)
D="$LAB/kbat-runs/$RUN/$GEN"
C="$D/pull.json"
./kbatctl checkpoints --run "$RUN" --prepare-rolling "$D" --reader "$READER" \
  --target "$TARGET" --instance "$INSTANCE" --generation "$GEN" --plan-args \
  --method isdpo-kbat --through 64 --suite level1 --hybrid --placement weighted \
  --rollout-order length --wave 16 --telemetry
W="/workspace/k/runs/$RUN/$GEN"
ssh -oStrictHostKeyChecking=yes -oForwardAgent=no "$TARGET" \
  "umask 077; mkdir -p /workspace/k/runs && mkdir /workspace/k/runs/$RUN && mkdir $W"
scp -oStrictHostKeyChecking=yes -oForwardAgent=no "$D/policy.json" "$TARGET:$W/policy.json"
sha256sum "$D/policy.json"
./kbatctl backup start --config "$C"
./kbatctl backup status --config "$C"
printf 'RUN=%q INSTANCE=%q GEN=%q REV=%q\n' "$RUN" "$INSTANCE" "$GEN" "$REV"
```

Vast 在独立后台执行器中运行。按上一步输出设定变量，先对比两侧 policy.json 摘要、计划的 publication_identity 和版本。LEDGER 使用本机原有共享账本，只有新机才取默认值。SECONDS_LIMIT 使用当次批复的秒数。生成私有层只在 B0 启动前执行一次。下面的执行命令需另有实验授权。

```bash
set -euo pipefail
T=/workspace/k
cd "$T/releases/code/$REV"
test "$(git rev-parse HEAD)" = "$REV"
export KBAT_PYTHON="$T/runtime/env/bin/python" KBAT_DATA_ROOT="$T/stage0c/private"
export GIT_OPTIONAL_LOCKS=0 HF_HUB_OFFLINE=1
W="$T/runs/$RUN/$GEN"
LIVE="$W/train"
PUB="/workspace/kbat-pull/$RUN/$GEN"
LEDGER=${LEDGER:-"$T/runs/.ledger"}
sha256sum "$W/policy.json"
COMMON=(--platform vast --run "$RUN" --instance "$INSTANCE" --generation "$GEN"
        --method isdpo-kbat --suite level1 --through 64 --wave 16 --telemetry
        --hybrid --placement weighted --rollout-order length --checkpoint-config "$W/policy.json")
CUDA_VISIBLE_DEVICES='' ./kbatctl candidate plan "${COMMON[@]}" > "$W/plan.json"
```

```bash
# 仅首次建立独立 I 系列工作层，保持原有协议检查
CUDA_VISIBLE_DEVICES='' /usr/bin/python3 -IB research/isdpo/build.py "$T" "$W/build" vast isdpo-kbat
LAYER="$W/build/integrated/runs/research/qwen1024-isdpo-bikl-g8-8k-level1-v1"
test -f "$LAYER/protocol.json"
mkdir -p "$T/logs/runs/$RUN/$GEN"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 ./kbatctl candidate train "${COMMON[@]}" \
  --history "$T/stage0c/isdpo/reference" --isd-layer "$LAYER" --ack-dropout-drift \
  --ledger "$LEDGER" --timeout-seconds "${SECONDS_LIMIT:?}" --execute \
  >> "$T/logs/runs/$RUN/$GEN/train.log" 2>&1
```

训练交接与正式外评是两个命令。只有确认训练已提交第 64 批、交接成功、外评另获授权时，才执行以下命令。安全暂停和恢复继续遵守[启动检查](#启动检查)。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 ./kbatctl candidate eval --store "$LIVE" --backup "$PUB" \
  --instance "$INSTANCE" --generation "$GEN" --ledger "$LEDGER" \
  --timeout-seconds "${EVAL_SECONDS_LIMIT:?}" --execute >> "$T/logs/runs/$RUN/$GEN/eval.log" 2>&1
```

Lab 用 `./kbatctl backup status --config "$C"` 对照 head、verified_head、receipt_head、gap 和 alerts。首个发布前允许暂时找不到镜像。重新连接后按原进程退避重试，签收失败不要求重复传输。Lab 中可用 `./kbatctl backup flush --config "$C"` 强制一次同步，`./kbatctl backup stop --config "$C"` 只停本次拉取。完成后用 `./kbatctl views --init --vault "$D/vault/$RUN/$INSTANCE/$GEN" --point "$POINT" --label "$RUN"` 登记已验证的归档。POINT 取最终 VERIFIED。logs 下的 loss、results 下的 answers.csv、objects.csv 和 ckpt 下的 final 都通过相同的模型、方法、标签导航。索引不是独立备份，禁止经链接编辑对象。

### 多轮训练与独立外评

统一候选的 `--epochs` 默认为 1，限定正整数。每轮 1,024 题，每批 16 题，每题 8 答，输出上限 8,192 tokens。省略 `--through` 即跑完整计划。该参数只截取全局批次前缀，不改变学习率分母。两轮共 128 批、16,384 个回答槽位。五法保留原配方。多轮首批必须匹配封存的 128 答，后续 16,256 答在线生成。首轮沿用冻结顺序。第 e 轮（e ≥ 2）按原始来源和分层在各池内用独立的 `Random(42 + e - 1)` 洗牌，保留每个位置的层别。两轮采样种子依次为 100000–108191 和 108192–116383。后续轮次继续递增，评分内容缓存分轮隔离。

学习率为 `5e-6 × (1 - u / (64 × epochs))`，u 只统计有效更新。无更新批次仍提交数据游标。跨轮不重置 Student、AdamW、EMA、随机流或历史。第 64 批只导出里程碑，第 65 批继续使用当前 Student。第 128 批完成训练交接。不要用两个独立单轮运行模拟两轮，也不要给已经开始的单轮运行追加轮数。

**Lab，每次只选一种方法。** 沿用上节的 LAB、READER、TARGET 和 INSTANCE。GRPO-only 设 `METHOD=grpo`，M1 设 `METHOD=m1`，原始 I-SDPO 设 `METHOD=isdpo`。每次生成新的 RUN，保存打印的赋值供 Vast 使用。下面命令需实验授权。

```bash
set -euo pipefail
umask 077
cd "$LAB/kbat-main"
export KBAT_PYTHON="$LAB/prf/runtime/env/bin/python" KBAT_DATA_ROOT="$LAB/prf/stage0c/private"
METHOD=grpo
RUN="$METHOD-e2-$(date -u +%Y%m%dT%H%M%SZ)"
GEN=g0
REV=$(git rev-parse HEAD)
D="$LAB/kbat-runs/$RUN/$GEN"
C="$D/pull.json"
./kbatctl checkpoints --run "$RUN" --prepare-milestone "$D" --reader "$READER" \
  --target "$TARGET" --instance "$INSTANCE" --generation "$GEN" --plan-args \
  --method "$METHOD" --suite level1 --epochs 2 --hybrid --placement weighted \
  --rollout-order length --wave 16 --telemetry
W="/workspace/k/runs/$RUN/$GEN"
ssh -oStrictHostKeyChecking=yes -oForwardAgent=no "$TARGET" \
  "umask 077; mkdir -p /workspace/k/runs && mkdir /workspace/k/runs/$RUN && mkdir $W"
scp -oStrictHostKeyChecking=yes -oForwardAgent=no "$D/policy.json" "$TARGET:$W/policy.json"
./kbatctl backup start --config "$C"
./kbatctl backup status --config "$C"
printf 'METHOD=%q RUN=%q GEN=%q INSTANCE=%q REV=%q POLICY_SHA=%q\n' \
  "$METHOD" "$RUN" "$GEN" "$INSTANCE" "$REV" "$(sha256sum "$D/policy.json" | cut -d' ' -f1)"
```

**Vast，启动和续训共用环境。** 在获准的持久会话粘贴 Lab 打印的赋值，指定原共享账本 LEDGER 和单次监督时限 SECONDS_LIMIT（秒）。保留同一发布版本及私有层。续训时重新载入以下定义，不重复执行 Lab 初始化。首次运行原始 I-SDPO 才会生成本次私有层。单次时限届满会强制收尾，不能用作安全暂停。

```bash
set -euo pipefail
umask 077
T=/workspace/k
cd "$T/releases/code/$REV"
test "$(git rev-parse HEAD)" = "$REV"
export KBAT_PYTHON="$T/runtime/env/bin/python" KBAT_DATA_ROOT="$T/stage0c/private"
export GIT_OPTIONAL_LOCKS=0 HF_HUB_OFFLINE=1
W="$T/runs/$RUN/$GEN"
LIVE="$W/train"
PUB="/workspace/kbat-pull/$RUN/$GEN"
LOG="$T/logs/runs/$RUN/$GEN"
test "$(sha256sum "$W/policy.json" | cut -d' ' -f1)" = "$POLICY_SHA"
COMMON=(--platform vast --run "$RUN" --instance "$INSTANCE" --generation "$GEN"
        --method "$METHOD" --suite level1 --epochs 2 --wave 16 --telemetry
        --hybrid --placement weighted --rollout-order length --checkpoint-config "$W/policy.json")
LAYER="$W/build/integrated/runs/research/qwen1024-isdpo-bikl-g8-8k-level1-v1"
run_candidate() {
  local extra=()
  if [[ "$METHOD" == isdpo ]]; then
    if [[ ! -e "$W/build" && $# == 0 ]]; then
      CUDA_VISIBLE_DEVICES='' /usr/bin/python3 -IB research/isdpo/build.py "$T" "$W/build" vast isdpo
    fi
    test -f "$LAYER/protocol.json"
    extra=(--isd-layer "$LAYER")
  fi
  mkdir -p "$LOG"
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 ./kbatctl candidate train "${COMMON[@]}" "${extra[@]}" \
    --history "$T/stage0c/isdpo/reference" --ack-dropout-drift --ledger "${LEDGER:?}" \
    --timeout-seconds "${SECONDS_LIMIT:?}" --execute "$@" >> "$LOG/train.log" 2>&1
}
```

首次执行前，核对下列预览与 Lab 的 plan.json 中 publication_identity 一致。

```bash
CUDA_VISIBLE_DEVICES='' ./kbatctl candidate plan "${COMMON[@]}"
run_candidate
```

**安全暂停与恢复。** 首批发布后在另一终端载入相同环境，按需逐条操作。请求可能在当前批次完成后才生效。等日志返回 PAUSED、监督进程退出并确认设备释放，再用于其他工作。暂停时保持 Lab 拉取器运行。续训从最新完整提交的下一批开始。如果计划终点已经交接，无需续训。跨主机接管仍遵守原签收、隔离和代次规则。

```bash
./kbatctl monitor --store "$LIVE" --publication "$PUB"
./kbatctl candidate pause --store "$LIVE" --run "$RUN" --request
tail -n 5 "$LOG/train.log"
# 仅在安全暂停后恢复
run_candidate --resume
```

**保留和外评。** 上述 milestone 配置在两端分别保护最近两个可靠恢复点。Vast 等待 Lab 签收后才回收旧的大型状态。回执延迟会增加磁盘占用，原有下一次写入空间保护仍有效。各轮末永久保留同目录下的 model.json、adapter_config.json、adapter_model.safetensors。第 n 批产生的 LoRA 用于第 n+1 批，因此第 64 和 128 批分别对应 `$LIVE/online/step-065` 和 `$LIVE/online/step-129`。最终完整状态在 `$LIVE/step-128/state.pt`，总交接在 `$LIVE/model.json`。保留全部科学记录。Lab 归档视图的 epoch-001 和 epoch-002 用于导航，外评读取经过验证的实体文件。

独立 Level 2 每次只选一个轮末，在训练目录外单独保存结果。训练运行原有 Level 1 评估与终态签收仍走上节对应的 eval 命令。独立 Level 2 不会关闭训练归档。下例先预览，外评另获授权才执行 GPU 命令。

```bash
STEP=64  # 第二轮改为 128
M=$(printf '%s/online/step-%03d/model.json' "$LIVE" "$((STEP+1))")
E="$W/level2-$STEP"
EB="$T/backup/runs/$RUN/$GEN/level2-$STEP"
CUDA_VISIBLE_DEVICES='' ./kbatctl candidate plan --platform vast --suite level2 --model-manifest "$M"
mkdir -p "$E" "$EB"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 ./kbatctl candidate eval --platform vast \
  --suite level2 --model-manifest "$M" --store "$E" --backup "$EB" --eval-gpus 8 \
  --instance "$INSTANCE" --generation "$GEN" --ledger "$LEDGER" \
  --timeout-seconds "${EVAL_SECONDS_LIMIT:?}" --execute
```

验证范围为 CPU 合成恢复、计划、评分与归档检查。长程 Hybrid、跨轮真实采样、独立外评生成及在线回执仍需实机验证。增加轮数前须核实容量、发布索引与归档安全上限。

### 最终归档和费用

```bash
./kbatctl backup verify --config "$C"
./kbatctl backup finalize --config "$C"
```

verify 核验现有恢复点。finalize 强制同步并核验最后发布点，只有最新完整 archived 才成功。若拉取锁正被占用，等本次传输结束后重试。若只见 trained、缺少外评或发现损坏，保留源数据和实例，查明缺漏。不得用空文件、重写摘要或人工填状态结案。完成后单独按保留策略归档日志、回执、Lab 仓库和用于恢复的同版源码。关闭实例、删除卷、清理历史均须另行授权。

- 正式训练的分离监督进程、工作进程、本机导出器分别驻留到结束。专属拉取器在计划末批正式归档签收、远端终态与本代最终点一致且无分片后，以 STOPPED / ARCHIVED 自动退出。手动 stop 在安全边界结束，记录 USER_STOP，异常退出记 FAILED。归档前的暂停或等待外评不会自动退出。重启仍须显式 start，monitor 可随时退出。已分离进程在操作系统保留会话的前提下不依赖 Codex 或 VS Code。候选 train、eval 和 monitor 默认前台运行，需事先使用获准的持久会话或作业管理器。断开前台终端可能终止它们。没有安装自动重启或开机服务。
- 网络慢、Lab 离线、积压 8 或 16 批、SSH 短断、单次失败和过期监控心跳只增加丢失风险。真实事务错误、写盘失败、校验损坏、并发写者、未知生成、设备或评分失败、LoRA ACK 缺失、授权暂停、明确停止或监督超时可阻断启动、推进或恢复。旧正式部署入口仍受原策略约束，统一候选不依赖 Lab 在线。Stage 1 设备验收有自己的超时规则，不用于日常训练观察。
- 云端实例闲置、等待同步、暂停后保留实例，以及磁盘、快照、网络流量、跨机复制、真实预检、训练与评估都可能产生费用。暂停训练不会自动释放租用资源。只读监控不会申请新实例或开启 GPU 工作。
- 复核用 `CUDA_VISIBLE_DEVICES='' python -IB tests/server_operations.py`，仅在隔离的干净检出与核准 CPU 环境运行。测试使用本地临时目录和模拟断线。没有验证真实 SSH、SFTP 权限、云端容量、GPU 或真实六基准归档。


## 日志与训练归档

使用现有 Lab 只读拉取配置和标准训练入口。所有方法、Epoch 和拓扑共用这一流程。带实例及代次的统一训练计划和执行默认启用已有 telemetry，原 `--telemetry` 写法仍有效。原正式入口归档 console、已有监控采样和 journal 中的训练记录。旧版训练及拉取器继续使用原快照，不要中途更新。

在 Lab 的主仓库执行以下命令。每个代次只启动一次已有拉取器，`C` 指向该代的私有 pull.json。

```bash
./kbatctl backup start --config "$C"
./kbatctl backup status --config "$C"
# 训练结束后可以离线复核已签收的最新恢复点和日志
./kbatctl backup verify --config "$C"
```

- 训练 supervisor 在本地对 train.log、原始事件和 NVML 文件分块。使用示例中的专属日志路径及追加重定向。支持数字后缀轮转，轮转文件须保留至被采集。截短或更换文件时保留旧流并在 `training/rotations/` 记录新流。两次采集之间已被外部删除的字节无法补回。
- 原 SFTP 读账号只增加同代 `training-logs/index.json` 和对应 SHA-256 分块的读权限。拉取器在 checkpoint 签收之后单独同步日志，断网后从已收分片继续。日志不计入 checkpoint 保留策略，不触发权重重传或自动暂停。缺失或损坏时核对 `log_sync.error`、训练端 stderr 和只读目录权限，保留源文件及分片，恢复连接后由原拉取器追赶。
- 打开 `logs/模型/方法/RunID/实例/代次/`。统一训练的 `training-index.json` 记录配置、种子、源码、各次启动及退出状态。`training/telemetry/` 按 step 和 stage 查看 generation、scoring_wait、batch、lora_sync、export、optimizer 及 gpu 等实际事件。时段可能重叠。暂停或换代后保留各代原始记录。查看 `history.json` 中的逐批损失和裁剪，以及同路径 `results` 下的 graded、updates、answers.csv 和对象索引。原正式入口按实际产生的文件提供 timing、step、plan 和采样。
- `training_archive=TRAINING_VERIFIED` 仅表示该训练点和日志核验完整。统一入口在未外评时保持 `phase=trained`、`terminal=ARCHIVE_PENDING`。后续外评单独授权，最终 `archived` 才能签发完整归档终态并按原规则退出。若有 `NAVIGATION_CONFLICT`，检查 Lab 忽略入口是否被其他目录占用，不覆盖用户文件。入口只用于浏览，恢复始终使用原始 vault 及正式命令。
