# 两台服务器的研发流程

## 独立科研候选的审阅

本分支仅供本地审核。按[职责边界](ARCHITECTURE.md)维护。先固定旧来源，再运行 [static_diff](../tests/numerical/static_diff.py)、[合成恢复](../tests/integration/static_cpu.py) 和[私有参考契约](../tests/numerical/contracts.py)。禁止用候选刷新旧基准。保留两套生产后端对照。待窗口 B 设计交接并获批准后，依次考虑统一训练器、性能优化、RQ3。下文是一般发布流程。

当前以 clean 供审阅，main 是长期稳定线。合并前保留两个分支的提交和差异。人工批准后重新核对远端引用、评估冲突、优先快进，独立复核后才能更新 main。新实验从批准后的 main 开分支。算法用 exp/，性能优化用 perf/，修复用 fix/。

## Lab 开发

使用全新的工作树，下面以代码审阅结束后的新算法为例。

~~~bash
git fetch --no-tags origin main
git worktree add -b exp/teacher-information ../teacher-information origin/main
cd ../teacher-information
export CUDA_VISIBLE_DEVICES=''
export KBAT_PYTHON="$(command -v python)"
read -r -p 'Lab 资产根 > ' KBAT_DATA_ROOT
export KBAT_DATA_ROOT
./kbatctl config --method isdpo-kbat
./kbatctl plan --method isdpo-kbat
./kbatctl cpu --platform lab
~~~

开发阶段先用小张量测试，用显式文件列表本地提交后再在干净检出运行联合回归。记录完整 commit、tree、配置、科研身份和数据指纹。审查实验变量时先看[科研代码导读](RESEARCH_CODE_GUIDE.md)，再对照[新方法清单](integration/HOW_TO_ADD_NEW_METHOD.md)。

## 按提交部署

[部署入口](integration/VAST_DEPLOYMENT_GUIDE.md)处理新主机。只更改源码时，已有 snapshot 与 update.py 可以复用。本版 delta 精确匹配上一份 AVX 双参考 full。只对版本清单和 code/ 增删改，不改变已核验的 stage1/。若已有其他版本，必须在 Lab 对该版的完整 SHA 和清单建立新基线并复验。禁止用任意目录替代。下面从当前仓库与私有旧包制作新快照，输出目录在 Git 外且必须全新。环境和模型只在 Lab 本地组装以核对发行身份。

~~~bash
set -euo pipefail
read -r -p '已核验 AVX 双参考包绝对路径 > ' OLD
read -r -p '新私有发布根绝对路径 > ' OUT
mkdir -m700 "$OUT"
mkdir -m700 "$OUT/full"
cp -R "$OLD/stage1" "$OUT/full/"
bash research/release.sh "$OUT/full"
python3 -IB research/update.py make "$OLD" "$OUT/full" "$OUT/delta"
sha256sum "$OUT/delta/SHA256SUMS"
~~~

仅在原环境、工具、模型、数据可用且已确认目标闲置时，传 delta/ 到新目录。接收端须先独立核对 delta/SHA256SUMS 的可信摘要，再校验子文件，才可执行 apply.sh。切换的是 releases/ACTIVE，原部署保留。命令见[部署指南](integration/VAST_DEPLOYMENT_GUIDE.md)。后续方法若新增依赖或改变工具层，应独立建立兼容性锁、冷恢复及负例测试。不要通过篡改旧摘要强行增量。目标端无需 GitHub 凭据或开发助手。

运行目录按 commit 划分，源码内容只读使用，禁止在活动检出 git pull。每个任务单独指定 --store、--export-root、--instance、--generation、--name，并保存提交、计划、启动命令、设备和备份核验回执。底座、不可变数据和环境可在逐项核验后一并共享。禁止共享可变实验日志、现场缓存、恢复凭证或预算。按 [恢复指南](integration/VERIFIED_BACKUP_RESUME.md) 为每个任务登记唯一 Lab 身份，旧 smoke 和历史 I-SDPO 不能接续正式方法。先核对目标主机、GPU 类型与空闲状态、版本、配方、数据、磁盘与归档，再申请正式任务启动。长任务交给目标机 supervisor。
