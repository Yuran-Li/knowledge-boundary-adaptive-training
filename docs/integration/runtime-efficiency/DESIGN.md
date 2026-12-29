# 分层验收与凭证复用设计

**状态为 GPU_RUNTIME_PENDING。** 只供独立评审。未创建生产批准文件，未配置任何机器、守护进程、凭证同步或远端调用。默认沿用 clean 的旧入口、原 24 小时票、预算、锁和失败语义。

## 开关和信任边界

独立批准由恢复根下 stage0c/runtime-review.json 表达。不存在时走兼容路径，存在但损坏、链接、越权、摘要过时或字段错误则拒绝。没有自动批准、从旧票升级或更改系统时钟的入口。必须先完成独立的人审、GPU 验证和部署审批。当前实现的信任根为受保护的本地账户、只读发布快照和外部审批流程。SHA-256 校验可发现意外变化，无法对抗同 UID 主动伪造、root 或整卷回滚。不能把字符串 review 当成数字签名。

|字段|含义|
|---|---|
|schema、review|固定 kbat.capability/1 和非空审阅记录标识|
|instance、container|经核实的实例与容器标识。连续性任务还须匹配实验的 instance。没有云 API 查询|
|gate_sha|runtime_policy.gate_sha() 根据当前受审模块计算，涵盖两端 gate、job、control、CPU 验收、备份观察及其依赖。摘要变化需重新审批|
|ttl_days|整数 1 至 14，按绝对天数计算。建议先验证 1，再试 7，最后 14。旧票不因配置增加而延长|
|growth_gib|非负整数，作为人工预估下限，与硬门槛取大值。导出与运行共盘时两份相加|
|permit_probes|必须明确为真，表示批准在已确认独占的目标任务内按需重验。不能替代原执行权限|

文件必须为当前 UID、0600、单链接、无路径跳转。拒绝重复 JSON 键与非有限常量。capabilities 目录为属主私有。所有动态文件都只属于目标本机。新策略依赖 integrated 的当前 ADA kit、固定 CPU 回执与批准后重新核过的当前版本 CPU 证据。旧版无 kit 的 resume 不能走新路径。禁用时只在无任务且获批的维护窗口撤下独立审批，按原层别重新确认原票状态。在重新启用前退休旧能力缓存并重新验收，防止跨停用期沿用。

## 第一层　机器及运行环境

- `runtime_gate.context` 取 boot ID、PID 1 起始 tick、主机名、kernel、ipc/mnt/pid/net/uts namespace、/dev/shm tmpfs mountinfo、cgroup 路径和内存上限、CPU affinity 与有效核数。加上实例与容器声明、0–7 有序 UUID/PCI/型号/容量/driver/SM、拓扑、端口和 4+4 映射。容器重建或重启、设备替换、IPC/配额/驱动变化引起 miss 或阻断。
- 双层工具必须匹配锁定清单。同时核验探针实际文件、Python、.ready、CUDA Runtime 12040、NCCL、ptxas、Python.h、软件版本、加载路径及 torch、nvidia、triton、vllm、xformers、transformers、peft 下 Python、动态库和可执行文件。vLLM 内嵌 FlashAttention 随包检查。当前实现做内容散列，尚未证明冷页缓存下的时延。未覆盖操作系统全部间接动态链接库，宿主镜像、驱动注入或装载来源不能证明时应停止复用并重新批准。环境一致性还依赖受控镜像。
- 正式、受限 smoke 和恢复在批准模式下统一调用 Stage 1 适配器。全新 smoke 仍跑原四道 gate，preflight 后记录稳定身份和双时钟，在同一输出下验证原 need、逐段 result、capacity.binding、gate.detail、成功退出、children_clean 与释放。只有本次原生证据完整才能产生 current-smoke，时间从重探针前算。split second 仍核原票，只作 split-original-only 并清除跨任务资格。
- 正式 miss 在受监管子进程内重做 72 GiB O_TMPFILE 双进程实际读写与分配校验、固定 inventory 探针的 PyTorch/扩展/IPC 和 Triton/FlashAttention 内核、八 rank BF16 反向与 NCCL all-reduce=36。各自 600/300/300 秒上限，仍服从 supervisor 总时限。探针间核设备 UUID 和端口，完成后重新观察，前后 key 不一致阻断。没有引入更短的模拟探针代替实测。
- 身份不含 Run ID、输出路径、方法或训练数据内容。代码批准摘要仍覆盖控制器，所以部分执行框架改动会保守触发重审。资产、配方与具体模型身份交给第二、三层逐次核实。不会因此授权任何新模型。

## 第二层　源码、部署和科学协议

|变化|处理范围|
|---|---|
|同 commit、相同已验组件|复核源、kit、固定回执、CPU profile、两份派生 revision 和运行库，核原证据摘要后可返回原始 CPU 证明|
|仅 docs 下或仓库顶层 Markdown|Git commit/content 仍必须精确匹配各自版本。相同执行依赖才可引用原 components。新证据保留 component_origin 和当前 source，不修改旧 verified.json|
|科研算法、配方、Router、I-SDPO 派生代码|既有 pin/协议约束先行。未授权变更拒绝，合法变化需完整 CPU、数值及相应科学复验|
|训练执行、测试、未知文件、其他文档格式|保守视为执行相关，重跑 CPU。若涉及 gate 依赖，同时重新审批并验机|
|硬件探针、运行库、工具链|核对封装和白名单，变化可能先要求匹配冷部署、重审或重跑 CPU，之后重新验证能力|
|部署、恢复、发布或更新工具|重查层配对和闭包，重新执行 CPU。平台层不匹配禁止热换|

`accept.dependency_scopes` 从 git ls-tree 的路径、模式和对象 ID 分组。重用只发生在全部非文档组、CPU profile、已验证 runtime、固定层、派生版本及原始组件摘要都相等时。拒绝用二手复用记录继续形成链条。证据丢失或不一致时 validate 回到组件实测。正式启动没有自动修改源码或安装环境的权限，缺少有效 CPU 证明时停止，待独立 CPU 流程完成。仍核 source.inspect、整树内容、无脏文件、依赖及历史锁，新增 runtime.lock.json 只覆盖明确列出的八文件，原 science 和 continuity 两套锁文件未改。

## 第三层　每次实时检查

1. 仍要求原始 GPU 分配、显式执行标志、supervisor token、任务锁和根控制锁。新路径限制 Vast，明确排除 brandon。额外在 gate 期间持有设备命名空间的 gpu.lock 共享锁及 0–7 的独占锁，非阻塞竞争失败。原训练/评估进程继续自行 reserve，不能把 gate 结束时的空闲当成随后一直空闲。主机独占仍需调度器保证，文件锁只约束协作进程。
2. 每次完整 preflight 复核模型和数据闭包、端口、可执行目录、驱动和 CUDA/PCI 映射。两次空闲观察相隔 5 秒，随后复核库存、利用率 0、无计算进程、设备映射及 memory.used <512 MiB。保持 SM89、同型号、driver ≥550.54.15、每卡总量 ≥45000 MiB，free ≥0.82×total+4096 MiB。原模型压力测试的最小余量不变。
3. 内存按系统和可见 cgroup 最小值，至少 104 GiB 可用、8 有效核、96 GiB shm 空闲、inode >32。smoke/正式磁盘下限 30/200 GiB。历史 64 份状态约 94.5 或 126 GiB，adapter 约 32 GiB。按整份额外导出预算取 128/160 GiB，保守估计且日志增长需另核。共盘最低合计 328/360 GiB，分盘分别检查，不承诺文件系统去重。跨挂载别名、用户配额或更长留存需提高人工下限或拒绝开跑。
4. 每次复核 Git/CPU 证明、科学 config 和 plan_sha，恢复保留来源、状态和张量验证，外评保留清单及权重校验。不能利用机器票绕过数据顺序、方法、scheduler、RNG、EMA、优化器、LoRA 版本、claim 或正式备份协议。
5. 启用 continuity 的正式任务额外查 export/IDENTITY、写权限和备份连通状态。Lab 端 runtime_backup.observe 使用现有固定 SFTP 身份读取本次 IDENTITY，检查 run、generation、instance、daemon 心跳≤45 秒、PID 存活、未暂停、可用空间和已存在 HEAD 的告警。首个 HEAD 前单独以实际 IDENTITY 读取验证通路。目标端 receive 只负责接收已认证观察并绑定当前 boot。gate 在观察期间及结束前核对 identity、export、双时钟和发送时间，限 60 秒。重验期间需要持续刷新。未声明 continuity 的普通任务无对应 export，保持原边界，不能视为已有在线备份。
6. **外部认证传递尚未部署**。observe/receive 是两个受信调用点，需单独审核消息鉴权、目标账户和自动刷新。现有 Lab 单向 puller 未改，不假定训练端能直接读取 Lab 心跳。未提供新鲜证据时拒绝带备份的正式任务。不得人工填写 connected 或手改时间。未安装或运行新的服务。

## 状态迁移和故障处理

`runtime_policy.admit` 在 supervisor 锁内再取本地排他锁。先移走当前文档并原子发布 CHECKING，再观测。只考虑刚移走的那份，崩溃后不从更老副本回滚。写入使用同目录临时文件、fsync、replace 和目录 fsync。验证 schema、摘要、三项结果、旧探针文件集合摘要、稳定身份及上次 attempt 的 capacity、状态、token、清场和八 UUID 释放结果。

- hit 沿用最初 issued 和原始期限。实际 age 取墙钟与 CLOCK_BOOTTIME 增量较大值，两者都要非负、相差≤5秒，须同时通过签发与上次访问时钟验证。到达较短期限即失效，不能滑动续期。时间跳变使旧票失效，新探针执行期间跳变则阻断。
- 旧票缺失、内容损坏、过期、错误身份、旧探针变化、上次任务失败、NCCL 子进程失败、清场不全或中断均不得 hit。允许的正式任务回退到重验。危险链接、审批错误、资源不足、代码或恢复身份不明则直接拒绝，不能用探针覆盖资格问题。
- ECC 计数异常、内核日志出现 Xid 或掉卡提示时拒绝并隔离调查。ECC 不支持、dmesg 无权限、日志截断时只允许本次完成重验后 ONE_SHOT，不签发可跨任务使用的 VERIFIED。若租用容器长期看不到完整内核日志，命中率可能为零。当前只识别被探针、主管状态和系统日志暴露的故障，不能保证捕获进程内部自行吞掉的 NCCL 告警。
- 容量报告附 runtime_admission，包含 decision、key、reusable、issued、checked、timings、elapsed，分段记录 preflight、identity_live 和 miss 时真实检查。它不代表 CPU、训练、备份或科学验收结果。历史结果和原三票不改写。
