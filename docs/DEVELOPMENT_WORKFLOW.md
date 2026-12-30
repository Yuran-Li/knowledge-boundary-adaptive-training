# 两台服务器的研发流程

## 日常开发

Lab 上的 main 是长期主线。一个任务沿用一条工作分支，优先复用现有工作区。新算法用 exp/，优化用 perf/，修复用 fix/。只有需要并行、保护已有改动或进行版本对照时才另开工作树。不要在实验使用的源码目录拉取或切换分支。

1. 按[科研代码导读](RESEARCH_CODE_GUIDE.md)确认实际生效路径，记录对照和唯一研究变量。先检查 `git status -sb`、配置差异及计划。
2. 做与变化直接相关的测试。一般文档和参数调整不触发完整 G0–G4。底层训练计算、恢复状态、依赖和硬件变化需分别核对受影响的数值、连续性或运行兼容性。性能对照与正确性结论分开记录。
3. 明确暂存文件并核对 `git diff --cached --check`。获准后合并 main，确认远端身份、可见性、提交范围和敏感文件，普通推送 GitHub。不要提交运行产物、私有资产或凭据。

## 同实例仅同步源码

已核对 SSH 主机指纹、环境和资产兼容时，在 Lab 干净的 main 根目录执行。使用项目 Python 3.12，`TARGET` 为本机已受信任的 SSH 别名。

~~~bash
git status -sb
"${KBAT_PYTHON:-python3}" -IB research/sync_source.py "$TARGET"
~~~

[同步脚本](../research/sync_source.py)要求本地 HEAD 与 origin 实时 main 一致。它使用与 `./kbatctl snapshot` 相同的单提交导出，以及部署工具的 SSH 和 rsync，仅传源码快照和校验清单。默认复用 `/workspace/k`，其他恢复根用 `--root` 指定。在目标端验证摘要、Git 身份、导入和命令帮助。相同提交复核原目录，不覆盖。失败时保留现场，先查明原因。不会切换 ACTIVE、签发新的运行凭证、安装软件或启动实验。

在 Vast 进入脚本打印的 `<root>/releases/code/<完整 SHA>`，指定 `KBAT_PYTHON=<root>/runtime/env/bin/python` 和 `KBAT_DATA_ROOT=<root>/stage0c/private` 并 export。先检查正式或候选入口的计划。每次实验绑定该 SHA 与独立输出、备份及恢复身份。按入口要求检查数据、模型、运行凭证、设备独占、实时容量及异步备份。源码同步完成不等于已具备运行准入，不能沿用不匹配的旧凭证。回退时显式选择已核验的旧快照，不改写当前实验。

## 新主机和完整软件包升级

[部署入口](integration/VAST_DEPLOYMENT_GUIDE.md)处理新主机。只更改源码时，已有 snapshot 与 update.py 可以复用。旧版 delta 仅匹配其声明的精确基线。只对版本清单和 code/ 增删改，不改变已核验的 stage1/。若已有其他版本，必须在 Lab 对该版的完整 SHA 和清单建立新基线并复验。禁止用任意目录替代。下面从当前仓库与私有旧包制作新快照，输出目录在 Git 外且必须全新。环境和模型只在 Lab 本地组装以核对发行身份。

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
