# KBAT 重复验收与初始化专项审计

审计基准为发布版 clean `7e53bc67b78bbe46cc9bc2feffbefb09f05a6998`，tree `2c944e9026ffacfb4e04e38cd97c100f56641396`。仅使用 Lab 已归档的 R1–R4 和旧训练证据。探针包与主仓库的同名模块有差异，以下按执行时真正装入的文件判断。新路径均为 **GPU_RUNTIME_PENDING**。

**决策建议**　先评审机器凭证的兼容性和故障处理。能省掉的是原本需再跑的重验。第二笔更大的准备时间来自方法自身的压力测试和引擎创建，须独立验证。64 批的主要成本仍在逐批生成和更新。详见 [时间表](STARTUP_TIMINGS.md)、[设计](DESIGN.md)、[预测与验证](PLAN.md) 和 [回归及回滚](REVIEW.md)。

## 为什么旧 PASS 无法通用

1. `research/control.py::dispatch` 和 `research/smoke.py::child` 经 supervisor 进入固定快照 `research/job.py`，调用系统 Python 的 `research/target.py`。基准版 smoke 从指定 Stage 1 kit 取 portable，formal 和本地 resume 从恢复根 tools/portable 取 Stage 0D。两边都写同一个根下 stage0c/checks 的 shm、gpu、nccl 三条记录，读取时都要求与本次 preflight 的 binding 精确相等。
2. 逐文件复核 clean-after-r4/full/stage1/portable/hardware.py 和同包 kit/platform/kbat-stage0c.tar.gz 内 portable/hardware.py。前者的 package 字段是 foundation、hardware、memory_probe、supervise 以及 vendor 下 gpu_probe、probe_extra、preflight、target_preflight.sh 八文件的逐项摘要映射。后者是整个 PACKAGE.sha256 文件的摘要字符串。即使主机、GPU 和资产完全相同，两种序列化输入也不会相等。Stage 1 还实际运行 Triton、FlashAttention 等额外内核。仓库中的 research/project_kit.py、ada_kit.py、source.py 说明两层分别封装和配对。未找到把两个签发人设计成互通的证据。
3. 发布的 ADA kit 清单 SHA-256 为 `e1d6efc0c3b600d44f23cf61b5664bcf88c84719038859312f1a51f29e7e394c`。Stage 1 portable manifest 为 `117a22a7eb69d17d8f5b87022d110a81f56eb8567c2673e825e62edc677323bf`，Stage 0D 为 `4bcdba31aaead1600636d02700f42a6791b5f534628faaa71a1c0f68f6f71207`。保留全部 pin。不得复制、改期或重标旧记录。
4. `hardware.need` 要求三项分别存在、可读、kind 正确、状态 PASS、绑定正确，且各自 0 ≤ 当前墙钟减签发时间 ≤ 86400 秒。重做某项先写 PENDING，成功退出及相应释放检查后才签发。缺项、损坏、未来时间、过期、上次未完成或工具来源不同都可能阻断。旧 gate 的行为是拒绝，需另外重验。没有证据表明每次 formal 都会自动重跑三项。
5. 旧 binding 还含部署根绝对路径、boot ID、IPC/mount/PID/network namespace、设备顺序及 UUID/PCI/driver、软件版本、端口、工具链、资产与 runtime 身份。没有 Run ID、实验输出目录、科研臂或整合仓库 HEAD。GPU 型号、空闲与容量另查。容器环境通过部分 namespace 间接绑定，原凭证没有完整的拓扑、配额、ECC/Xid 连续性或双时钟证明。
6. `research/stage1/stage1.py::admission` 另有 target 容量报告，要求 0 ≤ age < 86400、schema/target/status/设备探测和清单、无错误、boot 与四个 namespace 相同，随后复核 UUID、driver 和资源。全新 smoke 还有一次性标记、独占锁、预算和分段账本。部署前 guard_report 独立检查资源及 Landlock。控制器默认 timeout 86400 属于运行上限。固定安装 CPU 回执和每提交 CPU 证据依赖内容与身份。没有找到用可靠性曲线或故障率推导 24 小时的材料，按既有保守规则保留兼容模式。

## 逐入口核对

|入口与主要源码|基准执行及重复工作|复用边界|
|---|---|---|
|首次部署，research/deploy.py、restore.sh、accept.py|目标容量和部署锁、传输及 SHA、恢复、固定 CPU、integrated CPU、两段 smoke 预览。新根首次缺固定回执才运行 kit/cpu.sh。预览不做真机训练|固定层、资产闭包、CPU profile 必须匹配。相同包重入可略过上传，仍调用 CPU 流程|
|增量，research/update.py、source.py|核清单和父版本、空闲、两把锁、文件和 Git，再选择 ACTIVE。更新流程与后续 compat、CPU、预览分开算|纯文档可复用已验组件，仍核新 Git 并为新版本留下证据。平台或冻结算法超出白名单直接拒绝|
|普通训练和连续多方法，control.dispatch、job.main|每次验证 config、Git、kit、固定回执、创建源码快照。连续性路径额外 compatible 与当前 commit CPU。target 再校验硬件并核三票。job 还查实际 inventory、运行环境并写 environment|同层同根有效票已可复用。不同方法独立 job、进程和引擎。当前变更没有共用模型实例|
|受限 smoke，stage1.transaction、smoke.bounded、portable/job.py|首次四个阶段各调用完整 preflight。各方法的 target 再调一次 preflight 和 need。bounded 做模型压力，reload 验 optimizer/RNG，eval 在缓存缺失时再准备。第二段按自身契约恢复|四道探针在一个首段 cohort 内共享。绝不借用硬件票解锁预算、补扣、额外训练或绕开 reload|
|本地 resume，portable/cli.py、control.check_request、job.py|先验非活动、同解释器、快照和计划。基线再 validate、verify_tensors，I-SDPO 校验原 revision、seal、prior_device，重新 stress|只允许复用机器能力。无匹配 kit 的旧任务继续原流程，不给旧快照强塞新票|
|跨代恢复，bridge、continuity、worker_hook、portable/isd_run.py|新 generation 核对 RESTORED、TAKEOVER、fence、来源、科学身份、平台及状态，恢复时继续检查 tensor、EMA、RNG、scheduler、LoRA ACK。连续性任务禁止走普通 resume|新机重新验机。旧 checkpoint、旧 CPU 票和新机硬件票不能互相替代|
|独立外评，control.evaluate、baseline/live.py|baseline 只接三基线，initial 只可历史读取。核生产者、权重和任务清单。有待生成任务时 prepare 先占八卡，然后缩为第一卡调用 generate。已有生成可只补计分。I-SDPO 使用独立 Level 1 入口，分阶段和自有并行|允许复用机器能力。保留权重、缓存键、协议、视图、去重、断点和交接。不能从旧八卡外评历史推断 clean baseline 已八路并发|
|Lab、直接底层命令、计划与查询|Lab 走原设备/CPU 分支。旧 portable CLI 仍用原封装。计划、状态、历史读取不签发运行能力|本改动只接 integrated Vast 入口，不越过其他入口的授权|

**变化范围**　换 Run ID、输出路径、方法或套件会重做 manifest/计划、快照、锁、资源、模型级准备与必要的恢复或外评验证。若只换输出目录，根不变，不应单独导致机器重验。换整合 commit 会影响 CPU、快照与恢复来源，只有触及原硬件依赖才直接影响旧机器 binding。换模型或数据需重新核资产、配方、兼容性与模型级验收，Vast 当前只接受已冻结的 Qwen 闭包。硬件可复用不代表新增底座已获准。连续开启新方法仍受控制锁串行化。

## 时间证据

单位为秒。Vast R1、R2、R3 是同一实例上不同轮次，样本数仅 3。分位数线性插值，不能用于长期 SLA。后三项重探针各自**已含**一次 preflight，阶段相加没有另乘四。阶段外的控制器开销不在合计内。

|阶段|R1|R2|R3|均值|中位|P90|P95|
|---|---:|---:|---:|---:|---:|---:|---:|
|preflight|15.460|15.661|15.560|15.560|15.560|15.641|15.651|
|72 GiB shm|348.960|348.312|348.392|348.555|348.392|348.846|348.903|
|GPU|34.390|34.494|37.207|35.364|34.494|36.664|36.936|
|NCCL|29.150|29.555|29.742|29.482|29.555|29.705|29.723|
|四段合计|427.960|428.022|430.901|428.961|428.022|430.325|430.613|
|仅后三段|412.500|412.361|415.341|413.401|412.500|414.773|415.057|

- shm 阶段约占四段均值的 81.3%。按平均 preflight 作代理，后三段净增量约 333.0、19.8、13.9，三次嵌套预检约 46.7。这只是相减估计，未分离 Python 启动、退出回收、校验和实写。每次设备预检有 5 秒固定观察间隔，另含资产复核、CUDA/NVML 映射、端口和资源查询。各自净时间未知。
- R1 GRPO supervisor 至内置预检 PASS 为 521，至批首为 765。一次训练 T 为 303.24。commit 到重载完成 198，含交接。独立评估在方法 1650 秒上限内未完成。R2 M1/M1-F 的 bounded 为 1053.49/1440.60，至 ready 约 765/776，另有 reload 173.15/173.89。R2 GRPO 仅补评，外层 680.75，内部 663.31。R2 三方法阶段扣除已知子段后的残差约 17.3–17.7，混有 gate 与管理开销。
- R2 M1 外评 551.27，其中到内置预检 PASS 399.73。M1-F 到该点 400.87，约 402.90 退出失败。原始失败调用没有逐字段快照，不能把交接失败单归因于某一利用率读数。R3 M1-F 补评 690.17。单样本 smoke 不能代替完整外评。
- R3 I-SDPO-KBAT 首段 1027.60，复用 128 回答，批内 89.11，续段 166.75 失败且没有进入第二批。R4 仅续段 1689.98，控制器 1708.74，未单列另外四段。恢复自同一实例的新进程，第二批 378208 tokens / 239.03 ≈ 1582 tokens/s，评分等待 20.01，更新 94.37，批内 357.56。801 个样本，峰值 RAM 186.27 GiB，shm 63.98 GiB。不能推断跨物理机或当前窗口运行表现。
- Lab clean-after-r4 的 cold.sh 569 为恢复和固定 CPU 合计。integrated.sh 的 new 169、delta 163 包含 compat、CPU、两段预览及五种计划与 dry-run。upgrade.sh 中 apply 为 25。均从 start/end 相减，未分项计时，不能把 163 全算成复用收益。

## 初始化与 64 批的联系

`baseline/execution.prepare → preflight.gate → exercise` 先验协议、snapshot、依赖和八卡，创建训练、采样、独立推理压力上下文，子进程结束后正式 runtime 重新建立常驻池。R2 VAST_PERF 归档中三基线在 ready 前各见 9 次加载与图捕获，对应 4 个采样预检、1 个外评预检、4 个常驻引擎。R2 总 engine 计数 M1 为 19、M1-F 为 18，包含 reload 和评估，不能全部当成可删除加载。无逐调用编译、Graph 捕获、底座读盘、净初始化秒数，也没有每批重新加载底座的证据。

R3 的续段失败在 Triton 缓存的跨目录 replace，Landlock 缺 REFER。R4 只让每次尝试的私有 .compiler 具备必要权限。继续隔离 attempt、工作目录和 Vault，不共享可写编译缓存。Graph 绑定进程及地址，不能把磁盘缓存等同于 Graph 复用。

Lab 完整 GRPO、M1、M1-F 训练分别 5.396、5.693、5.970 小时，后 63 批的生成均值 220.2、214.4、224.4，评分等待 6.34、7.29、7.15，更新 72.84、91.7、100.3。提交段约 2–3 秒量级，包含状态写入、哈希及元数据。原 I-SDPO 仅两批，不能给出完整 64 批实测。R1/R2 的四个在线批次生成时训练组为 0%，更新时生成组为 0%，约 2.1 秒间隔的阶段样本支持交替等待。Lab 只有显存监控。旧 Lab 完整训练按八卡分配的有效 token/GPU·h 约 367464、478546、493842。旧 Level 1 外评 1307、1286、1424 秒。不能用显存驻留率或单卡峰值替代八卡有效吞吐。

**证据定位**　Lab 私有归档按 stage1c-r1 至 r4 区分。分别用 STAGE1C_R1_REPORT.md、R2_STATS.json、VAST_PERF.json、R2 PERFORMANCE_AUDIT.md、R3_STATS.json、R4 independent.json 与 DIAGNOSIS.md。Lab 历史逐批口径沿用独立研究 PERFORMANCE_AUDIT.md 和 GPU_MEMORY_BUDGET.md。CSV 中阶段互有包含关系，空白不是零。输入文件摘要、计算脚本和日志保存在本地验证目录，未放入发布树。
