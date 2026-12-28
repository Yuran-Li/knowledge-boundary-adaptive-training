# Research v2 首次离线部署与后续增量

当前为本地 CPU 准备。以下上传、目标 GPU 和正式训练命令仅在后续获得相应授权后执行。第一次使用前先审查模型许可、私有数据、生成及结果的出境权限。

## 机器与轻量检查

采用交付层既有配置。SSH Docker，建议 `nvidia/cuda:12.4.1-devel-ubuntu22.04`，使用前核实实际 digest。Linux x86_64、glibc≥2.35、/usr/bin/python3≥3.10、git、zstd、rsync、gcc、binutils、libseccomp、libfribidi、Landlock、pidfd、flock、可执行磁盘与本机回环可用。8×L40S，SM89，驱动门槛 550.54.15，不允许已有计算进程。可用 CPU≥8 核，内存按可见 cgroup 与系统最小余量≥104 GiB，推荐 32 核和 256 GiB。/dev/shm 空闲≥96 GiB，推荐≥128 GiB，均须实际验证。传输前至少 150 GiB 空闲和 150000 inode。正式运行前另需至少 200 GiB 空闲，推荐 300 GB 或更多并实测。仅开放 SSH，不依赖 systemd 或嵌套 Docker。

```bash
# 未来从 Lab 端，仅先给目标发送轻量预检
D=/data/yuranli/LLM/2026.11/kbat-integration-validation/KBAT-Research-v2
read -r -p 'SSH alias > ' HOST
scp "$D/stage1/preflight.py" "$HOST:/workspace/kbat-preflight.py"
ssh "$HOST" '/usr/bin/python3 -IB /workspace/kbat-preflight.py --target --path /workspace --save /workspace/early.json'
```

检查 TARGET_CAPACITY_PASS。预检报告绑定设备、启动环境和命名空间，24 小时过期。检查失败不传大包。详细系统工具和故障处理见交付目录 `stage1/FINAL_VAST_DEPLOYMENT_GUIDE.md`。下文以新整合目录为准。

```bash
# Lab，源目录结尾的斜杠和隐藏 Git 对象均需保留
cd "$D"
sha256sum SHA256SUMS
rsync -a --no-owner --no-group --partial --info=progress2 ./ "$HOST:/workspace/kbat-dist/"
```

## 目标端从空目录恢复

```bash
set -euo pipefail
D=/workspace/kbat-dist
T=/workspace/k
cd "$D"
read -r -p 'Lab 可信 SHA256SUMS 摘要 > ' EXPECTED
printf '%s  SHA256SUMS\n' "$EXPECTED" | sha256sum -c -
sha256sum -c --quiet SHA256SUMS
REV=$(cat REVISION)
CODE="$D/code/$REV"
test "$(git -C "$CODE" rev-parse HEAD)" = "$REV"
test ! -e "$T"
bash "$CODE/research/restore.sh" "$D" "$T" 2>&1 | tee /workspace/kbat-restore.log
export KBAT_PYTHON="$T/runtime/env/bin/python"
cd "$CODE"
./kbatctl compat --platform vast --root "$T" --kit "$D/stage1"
./kbatctl plan --method isdpo-kbat --platform vast --root "$T"
./kbatctl smoke --platform vast --root "$T" --kit "$D/stage1" --store /workspace/s1-out
```

恢复目录为新的无软链接绝对路径，最长 56 字节。固定层内含源码快照和受限 I-SDPO 对象，整合源码在 code/REV。恢复脚本禁用外部 Git 配置。基线、模型、评分依赖、0D 和 Stage 1 冷恢复验收后，还要通过新代码独立测试及派生绑定，最终出现 CPU_PASS，GPU 仍为 GPU_RUNTIME_PENDING。若固定层首次验收失败保留现场，新建短路径复验。不得删除准入标志绕过单次限制。

## 更换源码

已恢复的同一层可用已核验的 Git checkout 替代 CODE。进入该目录，保持上面的 KBAT_PYTHON、D、T 设置。先执行 compat，再执行下列命令。

```bash
./kbatctl cpu --platform vast --root "$T" --kit "$D/stage1"
```

若已有 .stage1-cpu.json，会校验原始六项回执和当前资源，再实际复验整合源码与新增量。不会伪造一次新的冷恢复记录。兼容锁或软件层不符时停止，不在线安装。后续操作见 [GPU 计划](GPU_ACCEPTANCE_PLAN.md) 及 [双服务器工作流](DUAL_SERVER_WORKFLOW.md)。

## 交付层与身份核对

完整 v2 运行时只取固定 v1 的 snapshot、checked、guard_train 和 publish。离线测试另取原 start、close 两个子进程函数，保留退出码 0 和 17 及清理断言。控制器本体、队列与旧断点不随包传输。原 protocol.json、Native-Minimal、Router B、所有训练输入和另外 4,342 个 I-SDPO 条目未变。恢复器先验证历史协议，再将目标机器上的发布函数绑定到单独的 SHA。旧包独有的生产控制器 SHA 仍可用于审计。

增量包在本机用已验证的 v1 环境自带 zstd 重建相同归档，拒绝未核准的压缩器或输出 SHA。不修改原 v1 运行目录，原始回执与新版回执各自按工具版本验证。升级路径仍会见到 v1 已有的冻结源码，运行时只取同一组函数。需要部署目录也无历史控制器时，在另一空目录冷恢复升级后的新包。

在 Lab 复建时指定独立的新输出目录。两个脚本拒绝重复发布，固定层的重建使用 v1 已恢复的 runtime/env。

```bash
bash research/assets.sh "$V1/stage1" "$NEW" "$ROOT/runtime/env"
bash research/release.sh "$NEW"
/usr/bin/python3 -IB research/update.py make "$V1" "$NEW" "$DELTA"
```

## 已有精确 v1 的目标端更新

只传 `KBAT-Research-v1-to-v2`。新目录会在本机复制稳定层，另留至少 12 GB。旧包、恢复目录和新版 store 互不重叠。先确认无活动任务，使用独立的已恢复 fresh 环境。输入发布端记录的增量清单摘要。脚本完整核验版本、成员、散列、Git、路径、独占锁、旧实验状态和目录冲突。更新不删除任何旧文件。ACTIVE 是原子替换的文本路径，调用者每次从它选择版本。

```bash
set -euo pipefail
cd /workspace
OLD=/workspace/KBAT-Research-v1
P=/workspace/KBAT-Research-v1-to-v2
S=/workspace/releases
T=/workspace/k
read -r -p 'Trusted delta SHA256SUMS > ' H
(cd "$P" && printf '%s  SHA256SUMS\n' "$H" | sha256sum -c - && sha256sum -c --quiet SHA256SUMS)
bash "$P/apply.sh" "$OLD" "$S" "$T" "$H"
D=$(cat "$S/ACTIVE")
CODE="$D/code/$(cat "$D/REVISION")"
unset PYTHONPATH PYTHONHOME KBAT_DATA_ROOT
export CUDA_VISIBLE_DEVICES='' KBAT_PYTHON="$T/runtime/env/bin/python"
cd "$CODE"
./kbatctl cpu --platform vast --root "$T" --kit "$D/stage1"
./kbatctl smoke --platform vast --root "$T" --kit "$D/stage1" --store /workspace/v2-proof
```

手动回退时保持上面变量。回退只切换后续入口，不改变源码、实验或断点。回退前再次核验两份包。已有同版本目录仅允许在上次明确回退后逐文件复核并重新选择。

```bash
cd /workspace
bash "$P/rollback.sh" "$OLD" "$S" "$T" "$H"
test "$(cat "$S/ACTIVE")" = "$OLD"
```

仅使用本次 [Stage 1 指令](STAGE1_CODEX_INSTRUCTIONS.md)。stage1 子目录保留 v1 签收工具和历史说明。不要直接运行其 GPU 控制器。
