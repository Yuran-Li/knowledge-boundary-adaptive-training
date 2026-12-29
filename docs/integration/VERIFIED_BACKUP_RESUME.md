# Qwen 断点、Lab 主动备份和跨目录接管

范围为启用导出的新 Vast 正式实验。支持 grpo、m1、m1-f、isdpo-kbat、isdpo。冻结 4+4、64 批、每批 16 题、每题 8 答。两版 I-SDPO 不互相恢复。Gemma 云端仍 BLOCKED。普通 train 和 Stage 1 smoke 都不会自动启用此功能。任何 --execute-formal、真实 SSH 操作均需另行授权。本地通过的是 CPU 演练，GPU、实际 SSH 和跨主机均待验。

## 准备

沿用 [冷部署](VAST_DEPLOYMENT_GUIDE.md) 的预检、SHA256、恢复和 GPU 验收步骤，换为本次完整包。目标部署根须使用短路径。先验证两个位置可执行、支持 fsync、flock、同设备原子 rename、剩余配额与 inode。每个点保留完整父清单、事务证据及逐批评分。三基线的恢复集只展开末次状态及次批同步权重，历史哈希仍与原生回执核对。I-SDPO 两臂的冻结终审和 EMA 回放逐批检查完整状态，不能删去中间文件。按已观测 I-SDPO 每批约 2.66 GB，64 批约 171 GB，原始运行与导出各一份，B 还可能同时存放一份导入集。512 GB 标称盘不能保证最坏情况。建议独立卷或至少 750 GB 可用容量，先量实际用量。Lab 每条独立完整链预留至少 250 GB，按并行链累加。默认保留全部版本。禁止直接删除内容寻址对象。

Lab 独立使用自己的专用密钥、网络和无人值守账号。提前由管理员或实例所有人通过可信通道提供实际 SSH host、映射 port、主机公钥指纹，另行授权后在 Lab 本地为拉取和恢复各准备一对独立密钥。不要把私钥复制给 Mac、Vast 或提交到 Git。推荐受控的非交互专用密钥，仅允许来源 Lab，目标为只读 internal-sftp -R，禁止 shell、转发、PTY，导出路径以只读映射开放给专用账号。B 写入身份只可写新的隔离收件目录。若实例只有 root 密钥，先落实只读隔离，避免授予全机控制权。下列准备命令尚未执行。

~~~bash
umask 077
mkdir -p "$HOME/.kbat-secure"
cd "$HOME/.kbat-secure"
ssh-keygen -t ed25519 -f pull -C kbat-pull
ssh-keygen -t ed25519 -f deliver -C kbat-delivery
# 只登记各自的 .pub。专用身份须可在无交互、无 agent 情况下使用。
read -r -p '实例地址 ' HOST
read -r -p '实际端口 ' PORT
ssh-keyscan -p "$PORT" -t ed25519 "$HOST" > candidate
ssh-keygen -lf candidate
# 人工与可信通道指纹逐字核对，匹配后才允许安装到全新的独立文件
test ! -e hosts-A && install -m 600 candidate hosts-A
sftp -F /dev/null -b /dev/null -P "$PORT" -i "$PWD/pull" -oBatchMode=yes -oIdentitiesOnly=yes -oIdentityAgent=none -oStrictHostKeyChecking=yes -oUserKnownHostsFile="$PWD/hosts-A" -oGlobalKnownHostsFile=/dev/null "reader@$HOST"
~~~

更换机器重新核验地址、端口、指纹并使用 hosts-B。密钥创建与登记须遵循本地凭据政策。主机名、认证信息和地址不进入源码。Lab 依赖 OpenSSH sftp、prlimit 和已验证的 Python 环境。Mac 断电不影响已分离的 Lab 进程，但 Lab 关机、用户会话被系统清理、网络或计划维护会中断它。未安装开机服务。Lab 重启后查状态再运行 start，若需自启动另行审批用户级管理器和后台会话保留策略。

## Vast A

以下命令在未来获授权时执行。每次从新版源码根调用。Vast B 的公共变量同样设置。先执行目标端轻量检查和原有四道 GPU 准入，不能跳过。Lab 与两台机器需要使用同一 commit。不要复用旧运行目录。

~~~bash
D=/workspace/kbat-dist
T=/workspace/k
cd "$D/code/$(cat "$D/REVISION")"
export KBAT_PYTHON="$T/runtime/env/bin/python"
STORE=/workspace/jobs-a
EX=/workspace/published
METHOD=isdpo-kbat
COMMON=(--platform vast --root "$T" --kit "$D/stage1" --store "$STORE" --method "$METHOD" --instance vastA --generation g0 --export-root "$EX")
./kbatctl train "${COMMON[@]}"
# 仅在已获正式授权和独占分配后
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
./kbatctl train "${COMMON[@]}" --execute-formal --confirm-exclusive-gpu
~~~

预览 ID 不占位。使用实际 SUBMITTED 返回的 id、continuity.export、identity_sha，通过可信独立通道登记 Lab。基线需明确加 --include-eval 才串行运行外评，否则终态只到 trained。I-SDPO 自带 Level 1。若 SSH 断开重新登录，先运行下面的命令。MONITOR_ONLY 只监控。遇到 UNKNOWN_BLOCKED 先核验旧实例及其监督进程，不能自动接管。

~~~bash
read -r -p '实际 run ID ' RUN
JOB="$STORE/jobs/$RUN"
./kbatctl recover probe --job "$JOB"
./kbatctl status --store "$STORE" "$RUN"
./kbatctl logs --store "$STORE" "$RUN"
cat "$JOB/launch.json"
# 确认原任务完全退出后可以补封存
./kbatctl recover seal --job "$JOB"
./kbatctl recover seal --job "$JOB" --write
~~~

## Lab

在本次开发分支或离线副本内执行。将下列样例另存为 Git 外的权限 600 JSON 文件。替换所有占位符，端口为实际整数，source 使用只读 SFTP 视图内的绝对路径。身份摘要必须来自受信任的启动回执，不能从未知备份自签获取。

~~~json
{"mode":"sftp","host":"HOST_A","port":2222,"user":"reader","key":"/PRIVATE/pull","known_hosts":"/PRIVATE/hosts-A","source":"/exports/RUN/vastA/g0","vault":"/LAB/VAULT","run":"RUN","instance":"vastA","generation":"g0","identity":"PINNED_SHA256"}
~~~

~~~bash
export KBAT_PYTHON="$(command -v python)"
C="$HOME/.kbat-secure/pull-A.json"
./kbatctl backup --help
# test 会核对第一个 HEAD，首次完成前只能先用上面的 SFTP 认证测试
./kbatctl backup test --config "$C"
./kbatctl backup start --config "$C"
./kbatctl backup status --config "$C"
./kbatctl backup once --config "$C"
./kbatctl backup pause --config "$C"
./kbatctl backup unpause --config "$C"
./kbatctl backup flush --config "$C"
./kbatctl backup verify --config "$C"
./kbatctl backup list --config "$C"
./kbatctl backup gc --config "$C"
./kbatctl backup stop --config "$C"
~~~

每分钟轮询，首点、跨四批、30 分钟有新状态、暂停、退出和结束触发。科研记录独立增量拉取，五分钟日志和评估不再单独触发张量传输。首个成功点后按上次已核验批号加四计算，例如 1、5、9。落后时直达最新点。若 Lab 能用已校验状态重建逐字节相同的同步副本就省去下载，否则下载原对象。强制 flush 可提前取点。首次提交前暂无 HEAD，守护进程退避重试。暂停和停止在当次传输返回后生效。失败间隔从 5 秒增长到 300 秒。保留 .bad 文件供复核。报告 payload 为最近一次同步新增对象字节，不计控制报文和 SSH 开销。gc 只列出未被当前链引用的对象，不提供删除命令。若失败或断线，检查 alerts、observed、verified、gap、last_error、last_success、rate 和 eta，禁止自动终止实例。

## 同机 / 换机预览与传输

同机优先使用导出根 HEAD，Lab 使用 VERIFIED。批号一基，内部已消费批数 n 对应下一批索引 n，第一题位置 16n+1。第 40 批中断，同机已封存 39 批时从第 40 批、题序位置 625 继续。Lab 仅收到 36 批时从第 37 批、位置 577 继续，可能重算 37–39 和第 40 批部分工作。不能把 optimizer 更新次数当批号。若最新点损坏，plan 列回退原因，核对后显式加 --point 摘要。inflight 未解决先核账，不能擅改回执。

~~~bash
# 同机 A
read -r -p '可信 identity_sha ' IDENTITY
LOCAL=(--local --archive "$EX/$RUN/vastA/g0" --identity "$IDENTITY")
./kbatctl recover plan "${LOCAL[@]}"
./kbatctl recover restore "${LOCAL[@]}" --dest /workspace/recovery-a --write

# 换机时在 Lab 运行
./kbatctl recover plan --config "$C"
read -r -p '新的绝对输出路径 ' READY
./kbatctl recover restore --config "$C" --dest "$READY" --write
read -r -p '返回的 receipt 摘要 ' RECEIPT
W="$HOME/.kbat-secure/deliver-B.json"
./kbatctl recover send --config "$W" --restore "$READY" --receipt "$RECEIPT" --dest /incoming/restore
# 另获外传授权且 B 已完成独立预检、冷恢复、CPU 和设备验收后才执行
./kbatctl recover send --config "$W" --restore "$READY" --receipt "$RECEIPT" --dest /incoming/restore --write
~~~

B 的写入 JSON 仅用 mode=sftp、role=restore-only、host、port、user、key、known_hosts、source。source 必须等于 --dest。传输用独立 SFTP 写入新目录，采用返回的 uploaded_to 在 B 对应的本机路径。断传时保留未验目录，另选空目录重发。单独传递可信 receipt。不可执行备份中的代码。

## Vast B / 同机新目录

~~~bash
read -r -p '已导入目录绝对路径 ' IMPORT
read -r -p 'Lab 或同机恢复回执摘要 ' RECEIPT
NEW=(--restore "$IMPORT" --receipt "$RECEIPT" --instance vastB --generation g1)
./kbatctl recover check-import --restore "$IMPORT" --receipt "$RECEIPT"
# 将原因换成已核实的停机证据编号，禁止凭 SSH 超时填写
read -r -p '旧机停用证据与核验人 ' EVIDENCE
./kbatctl recover permit "${NEW[@]}" --fence retired --reason "$EVIDENCE" --write
RESUME=("${NEW[@]}" --platform vast --root "$T" --kit "$D/stage1" --method isdpo-kbat --store /workspace/jobs-b --export-root /workspace/export-b)
./kbatctl train "${RESUME[@]}"
# 独立续训授权以后
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
./kbatctl train "${RESUME[@]}" --execute-formal --confirm-exclusive-gpu
~~~

同机将 instance 改为 vastA，permit 使用 --fence local --job "$JOB" 并填写 --reason。失联无法证实停机时禁止 retired。只有明确接受分叉和重复计算风险后才可 --fence fork --accept-duplicate-risk。平台变更须重新通过所有设备验收，GPU 或驱动有变化要在 permit 加 --platform-review，关键库或配置改变会被阻断。沿用相同方法、套件和基线外评授权。启用新分代独立 Lab 配置，保留旧链，防止迟到数据覆盖。接管仅对同一份导入目录执行一次，没有跨云全局互斥。尚未验证实际 GPU 重载、SSH 认证、主机隔离和跨卡数值。

## 关闭标准

先停在已完成边界，确认旧任务状态、最后一批、模型交接和所需外评均完成，Lab 手动 flush 后 verify，核对来源、最终 weight_id 和目标点，确认 status 中 terminal 为 LAB_VERIFIED 且无告警。若校验回退、丢失尾部、存在未决请求、只到 trained 或处于分叉，保留原机并处理。工具没有云关机操作。

## 受限短测

仅供未来独占设备获授权后操作。Lab 先执行 `./kbatctl recover challenge --dest "$NONCE" --write`，将返回的 smoke_id 经受信通道传给目标机。每个 ID 仅用一次。Lab 保存挑战原文，不能预先交给目标机。此机制依赖独立受信的 Lab、手工核对摘要和受限传输账号，不能防御已控制双方系统的管理员。

~~~bash
# Vast，已恢复的 full 源码根。先设置部署根 T、完整包 D、Lab 给出的 ID。
A=(--platform vast --kit "$D/stage1" --root "$T" --store /workspace/short --smoke-id "$ID")
./kbatctl smoke "${A[@]}" --split-resume first
./kbatctl smoke "${A[@]}" --split-resume second
~~~

预览只读。真实命令另加 `--target-report /workspace/early.json --execute-smoke --confirm-exclusive-gpu`。第一段依次执行四道预检和 1、1、2、1 批。在 WAIT_LAB_VERIFIED 读取 status.json 的 lab 字段。Lab 专用配置中 run 为 ID，instance 为 vastA，generation 为 s1，identity 为 lab.identity，source 对应 short/exports。执行 flush、verify 后核对 point，再执行以下命令。

~~~bash
# Lab 受信的相同提交，READY 为新路径，W 为独立写入身份
./kbatctl recover certify --config "$C" --restore "$NONCE" --point "$POINT" --dest "$READY" --write
./kbatctl recover send --config "$W" --restore "$READY" --receipt "$R" --dest /incoming/return --write
# Vast，I 是 uploaded_to 对应的容器内路径，R 必须从 Lab 独立取得
./kbatctl smoke "${A[@]}" --split-resume second --lab-copy "$I" --lab-receipt "$R"
~~~

第二段重新检查设备、原任务退出、Lab 一次性证明、父清单及全部对象，在 short.return 的全新 worker 中仅允许第 2 批。首段、核验与等待共享 7200 秒。固定 /workspace/.kbat-split-admission 在启动前逐臂预扣，失败不退回。禁止删除、复制账本或更换目录重试。两次启动必须在同一实例、同一引导与挂载环境，部署根和首段输出为 /workspace 的不同直接子目录。第二段要求 Landlock ABI ≥2，旧目录不可读。只授予全新的 .compiler 子树跨目录 REFER，保留 Triton 原子替换。Lab ABI 1 可验证拒绝行为，不能直接执行该恢复段。不得将普通 smoke、split 和正式状态相互导入。查看两个目录下的 GPU_RUNTIME_RESULTS.json、evidence 和下一段的 resume-proof.json。未覆盖分支保留 NOT_COVERED。任何中断均停止审查，不自动新开实验。


使用一键部署后，请先按[部署指南](VAST_DEPLOYMENT_GUIDE.md)解析 D 和 T，示例中的 /workspace/kbat-dist 替换为该 D，容量回执使用 $STATE/capacity.json。连续性验证通过后仍需另行配置只读拉取身份、验证首份快照、演练恢复并独立授权正式启动。确认最后一个 VERIFIED 与最终科研归档都已异地保存后再人工决定停机。
