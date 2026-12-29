> 当前 clean 的部署和分支约定见[开发工作流](../DEVELOPMENT_WORKFLOW.md)。下文保留早期方案。仅 Lab 访问私有 GitHub，Vast 使用不可变快照。

# 双服务器开发与回退

Research v2 以同一顶层 commit 及每臂独立的派生版本运行。已部署精确 v1 的首次升级用[离线更新和回滚](VAST_DEPLOYMENT_GUIDE.md)，不在活动 checkout 切换分支。修改冻结代码前建立新协议及独立测试，旧锁保留。

GitHub 私库只保存源码、配置、测试和聚合证据。环境、底座、训练/外评资产、历史回执、I-SDPO 受限 Git 包由部署层管理。两台服务器各有一个开发 checkout、外置的结果 store、固定运行快照。只有远程已获授权发布了该分支后，下面的 fetch 才能在另一台机器取得提交。使用 clean 分支时可执行 `git fetch --no-tags origin refs/heads/clean` 并核对 FETCH_HEAD。

## 更新或回退到固定提交

```bash
# 在任一干净开发仓库中执行。保持在同一个 shell
set -e
test -z "$(git status --porcelain -uall)"
git fetch origin
read -r -p '已审查的完整 commit > ' REV
test "$(git rev-parse --verify "$REV^{commit}")" = "$REV"
CHECK="$HOME/kbat-checkouts/$REV"
mkdir -p "$HOME/kbat-checkouts"
git worktree add --detach "$CHECK" "$REV"
cd "$CHECK"
./kbatctl compat
```

Vast 先设 `KBAT_PYTHON="$T/runtime/env/bin/python"` 并 export，再运行 `./kbatctl compat --platform vast --root "$T" --kit "$D/stage1"`、`./kbatctl cpu --platform vast --root "$T" --kit "$D/stage1"`。Lab 使用正式资产和 Python 3.12，运行 `./kbatctl cpu --platform lab`。兼容锁校验静态 import、评分器、平台/配置、恢复环境和输入摘要。动态加载或 ABI 变化仍须专项检查。新依赖、数据版或模型版不同须重验相应层。

```bash
git switch -c exp/new-loss
# 改完所选源码和测试后显式列出对应文件
git status -sb
git diff --check
# 以下路径是已有示例，只暂存本次真实改动
git add -- research/isdpo/kernel.py tests/research_components.py
git diff --cached --check
git diff --cached --stat
git commit -m 'Test versioned research kernel'
./kbatctl snapshot --dest "$HOME/kbat-checkouts/run-$(git rev-parse HEAD)"
```

发布和向 GitHub 发送代码须按权限另行决定。反向同步交换开发方与接收方角色。双方分叉后保留各自分支做审查，不能强推、强制检出或丢弃本地改动。需要快进时先清洁检查，再用 `git merge --ff-only` 指定已审查提交。运行中的 job 从 jobs/ID/source 启动，不切它的分支。回滚从旧提交另建快照或重新使用之前的干净 checkout，不倒退现有分支。snapshot 仅有一个提交，不含远端与完整历史，不用作唯一开发备份。

## 无 GitHub 也能增量更新

在源端设置 `DEST` 为本机新的导出路径，`./kbatctl snapshot --dest "$DEST"`，从该目录外生成校验清单。只传输新的源码目录及摘要，包含 .git 下仅该提交所需对象。接收端先校验，配置相同模型数据目录，再运行 compat 和 CPU 命令。首次运行新 commit 自动生成独立副本。无需传输固定 11.37 GB 层。

## 结果回到 Lab

```bash
# 未来获准后在 Vast 导出一条已完成任务
STORE=/workspace/results
read -r -p 'ID > ' ID
./kbatctl export "$ID" --store "$STORE" --tier 1 --dest "/workspace/export-$ID"
```

```bash
# 在 Lab。SSH 主机别名由研究者已有 SSH 配置提供
read -r -p 'SSH alias > ' HOST
read -r -p 'ID > ' ID
read -r -p '导出命令显示的 digest > ' SHA
DEST="$HOME/kbat-import/$ID"
mkdir -p "$HOME/kbat-import"
mkdir "$DEST"
rsync -a --partial "$HOST:/workspace/export-$ID/" "$DEST/"
printf '%s  %s\n' "$SHA" "$DEST/checks.json" | sha256sum -c -
./kbatctl import "$DEST" --store "$HOME/kbat-records"
./kbatctl status "$ID" --store "$HOME/kbat-records"
```

索引合并与大文件导入分开。需要 LoRA 和关键轨迹时改 tier 2，全量状态选 3。来源不明或校验冲突时保留双方原件。检查结果确已落盘后再由实例所有者决定下一步。
