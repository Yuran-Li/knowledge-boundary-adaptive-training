# 研究者日常操作

本页从 Research v2 分支根目录运行。统一比较第四臂用 `isdpo-kbat`。原 `isdpo` 仅用于复现，旧配置不会自动升级。两者要求 Qwen、Level 1 和 fresh 资源，正式运行时由各自的受锁后端交接模型并执行 Level 1。新臂可用 `./kbatctl history-state --model qwen3-4b --method isdpo-kbat --store "$STORE" --run-id "$ID" --dest "$HOME/trajectory.json"` 导出本次已提交轨迹。禁止把原版暂停记录作为新臂父状态。

本页从整合分支根目录运行。没有 GPU 授权时只用前两节和只读管理命令。冻结协议不支持通过命令行改 seed、学习率、组大小和轮数。参数变化属于新研究版本。默认正式入口仍是原 main，尚未合并本分支。

## 1. Lab 快速开始

```bash
cd /data/yuranli/LLM/2026.11/kbat-research-grpo-v2
export KBAT_PYTHON=/data/yuranli/miniconda3/bin/python
export KBAT_DATA_ROOT=/data/yuranli/LLM/2026.11/knowledge-boundary-adaptive-training
export CUDA_VISIBLE_DEVICES=''
STORE="$HOME/kbat-records"
./kbatctl --help
./kbatctl methods
./kbatctl models
./kbatctl config --method m1
./kbatctl plan --config configs/research/example.json
./kbatctl plan --method grpo
./kbatctl plan --method m1-f --model gemma3-4b-it
./kbatctl config --method isdpo
./kbatctl config --method isdpo-kbat
./kbatctl plan --method isdpo-kbat
./kbatctl cpu --platform lab
```

`config` 展开 recipe、components、budget、model_config 和 evaluation。`plan` 另给出 ID、源码、平台和可比性字段。`plan --save --store "$STORE"` 保存计划。三基线的实际训练不自动追加评估。I-SDPO 的完整控制链包含独立的 Level 1。

## 2. 新实验与新方法

```bash
mkdir -p "$HOME/kbat-configs"
cp -n configs/research/example.json "$HOME/kbat-configs/paper01.json"
./kbatctl plan --config "$HOME/kbat-configs/paper01.json" --method m1-f --name paper01 --save --store "$STORE"
./kbatctl train --method m1 --store "$STORE"
```

JSON 接受 model、method、suite、name、parent。同名 CLI 参数优先。parent 仅记录谱系。最后一条只预览。每次实际启动创建独立 ID，不复用同名输出。

改已有 Loss 请开新分支，建立新版本的计算函数、配方与测试。OPSD 从 `src/kbat/baseline/loss.py` 的 bounded_kl、frozen_teacher 读起。I-SDPO 从 `research/isdpo/kernel.py` 和 build.py 读起。epoch=1 同时绑定 order、步数、checkpoint、缓存和评估。增加轮数须先批准新协议，不能只改 JSON。详见 [如何加方法](HOW_TO_ADD_NEW_METHOD.md)、[组件矩阵](METHOD_COMPONENT_MATRIX.md)。

## 3. 未来获得独立正式授权后

以下命令只供未来执行，**会使用设备**。两台服务器各占完整八卡，禁止在同一组八卡并发。不要在已暂停的旧研究项目内运行。

```bash
# Lab，先确认调度器确已分配八卡
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
./kbatctl preflight --platform lab --confirm-exclusive-gpu
./kbatctl train --platform lab --method m1 --name lab-m1 --store "$STORE" --execute-formal --confirm-exclusive-gpu --timeout 86400
```

`--method grpo` 和 `--method m1-f` 分别选择 GRPO-only 和正向蒸馏。`--model gemma3-4b-it` 仅用于 Lab 三基线。Lab 的 I-SDPO 需先恢复 fresh 资源到短路径，额外传 `--root "$T" --kit "$D/stage1"`，不读取暂停工程下的运行目录。

```bash
# Vast，先按部署文档恢复、完成 CPU 和经授权的设备验收
D=/workspace/kbat-dist
T=/workspace/k
STORE=/workspace/results
export KBAT_PYTHON="$T/runtime/env/bin/python"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
./kbatctl train --platform vast --root "$T" --kit "$D/stage1" --method isdpo-kbat --name vast-isd --store "$STORE" --execute-formal --confirm-exclusive-gpu --timeout 86400
```

不依赖 systemd。输出包含 supervisor PID 和 ID。SSH 断开后由独立会话管理。若容器退出或平台终止实例，进程不会继续。只在持有独立资源的另一台机器上启动第二个方法。同一方法不同 seed 目前仅支持索引和比较，冻结执行拒绝改 seed。

## 4. 查进度、停止与恢复

```bash
./kbatctl list --store "$STORE"
read -r -p 'Experiment ID > ' ID
./kbatctl status "$ID" --store "$STORE"
./kbatctl progress "$ID" --store "$STORE"
./kbatctl logs "$ID" --store "$STORE" --follow
```

终止日志跟踪用 Ctrl+C。以下管理命令按需单独执行。

```bash
# I-SDPO 在下一个已提交边界请求暂停
./kbatctl pause "$ID" --store "$STORE"
# 另一个选择，停止本次监督树，不关闭云实例
./kbatctl stop "$ID" --store "$STORE"
```

```bash
# 仅对本地既有未完成 job。先预览，确认状态可恢复后另行获批
"$STORE/jobs/$ID/source/kbatctl" resume "$ID" --store "$STORE"
"$STORE/jobs/$ID/source/kbatctl" resume "$ID" --store "$STORE" --execute-formal --confirm-exclusive-gpu --timeout 86400
```

只有正式启动的 resume 会执行完整提交链和张量检查。存在未提交状态、身份漂移、无法证明完整性的 claim 或其他进程持锁时停止。没有自动重试。

## 5. 历史结果、比较与导出

```bash
# 在 Lab，KBAT_DATA_ROOT 指向正式资产
./kbatctl history --store "$STORE"
./kbatctl list --store "$STORE" --server lab --model qwen3-4b --status COMPLETE --seed 42
./kbatctl list --method isdpo --store "$STORE"
read -r -p '两个实验 ID（空格分隔）> ' A B
./kbatctl compare "$A" "$B" --vary method --store "$STORE"
./kbatctl history-state --model qwen3-4b --method m1 --dest "$STORE/m1-supervision.json"
```

用 `--protocol` 过滤同一科学协议，`--vary` 只声明有意改变的因素。先看 fields 中的 TRAIN、EVAL、MISSING 和 PLATFORM，再决定是否复用。`history-state` 不覆盖已有文件。云端回传见 [双机工作流](DUAL_SERVER_WORKFLOW.md)。

## 6. 评估 checkpoint

```bash
# 新基线。假设 ID 是 Qwen M1 的训练任务
P="$STORE/jobs/$ID/source"
M="$P/runs/train/1024/qwen3-4b/$ID/m1/final/model.json"
"$P/kbatctl" eval --manifest "$M" --suite level1 --store "$STORE"
# 已授权的独立评估才加两个执行参数。Vast 同时加 --platform vast --root "$T" --kit "$D/stage1"
"$P/kbatctl" eval --manifest "$M" --suite level1 --store "$STORE" --execute-formal --confirm-exclusive-gpu
```

`--suite level2` 切换外评。不能将 state-002.pt 或任意 adapter 直接伪装成完成的学生清单。仅支持已验证的 final 导出；I-SDPO 在受控链内走专用 Level 1。回放历史四臂和 Initial 模型可使用下方原入口。

```bash
# Lab，已封存 Initial，导出到全新目录
OFFLINE=$(mktemp -d)
RUN=$("$KBAT_PYTHON" -IB scripts/kbat.py models list --model qwen3-4b | "$KBAT_PYTHON" -c 'import json,sys;print(json.load(sys.stdin)["qwen3-4b"]["run_id"])')
"$KBAT_PYTHON" -IB scripts/kbat.py export --model qwen3-4b --method initial --run-id "$RUN" --out "$OFFLINE/initial.json"
./kbatctl eval --manifest "$OFFLINE/initial.json" --suite level1
```

查看完整 [实验清单说明](EXPERIMENT_MANAGEMENT.md) 和 [可比性分级](EXPERIMENT_COMPARABILITY.md)。
