# RQ3 Zero v2

在 `research/rq3-zero` 维护唯一运行源码 [code](code)。六臂复用已验证的统一训练循环投影和固定轨迹。F0 至 F4 使用教师 Top-128 Forward KL，F3-Clip 单独对有符号词项设 0.06 上限。全局梯度裁剪均为 0.1。教师披露范围和位置权重见 [协议](code/protocol.json)。短续写默认使用 reference，可在新计划中显式选择教师 KV。默认入口只做离线预检，不启动训练。

## 在干净提交装配

使用 [锁定环境](code/dependencies.json)。从仓库根执行，SHA 为验收的完整提交号，DATA 为独立保管的 v2 私有输入压缩包。R 指向已有私有目录下尚不存在的仓外绝对路径。装配按 Git 对象导出，校验协议和数据并执行 CPU 预检。切勿在运行目录拉取代码或替换正在使用的锁。

```bash
umask 077
python -IB research/rq3_zero/assemble.py --commit "$SHA" --data "$DATA" --root "$R"
python -IB "$R/code/entry.py" dry-run --pin "$PIN"
python -IB "$R/code/entry.py" self-test --pin "$PIN"
```

PIN 为从可信验收记录取得的 protocol.json 的 SHA-256。self-test 包含合成 G0、数值测试及六臂断点恢复，输出只写入 R/runs。正式模型单独按 [模型指纹](code/model.json) 绑定。真实 G0 需要目标主机、单卡、显式授权及时间预算。历史 3/5 前缀核查仍为 PARTIAL。

无仓库权限时，在 Lab 运行以下命令，只交付核验过的源码包及独立私有输入。目标端先核对双方摘要，再在新的私有 R 中分别解开两包，运行 `python -IB "$R/code/entry.py" preflight --pin "$PIN"`。不得传送 Git 配置或个人凭据。

```bash
python -IB research/rq3_zero/assemble.py --commit "$SHA" --archive "$ARCHIVE"
```

## 日志和回传

训练接入沿用[原 supervisor 和 Lab 拉取器](../../SERVER_OPERATIONS.md)，将控制台写入 train.log，调用 telemetry.enable(store / "telemetry")。合成事件的增量发布与回收见[本地回归](../../tests/test_rq3_zero.py)。本分支没有启用线上作业。对已封存的视图使用下列命令，清单位于视图外，RETURN_SHA 由签收方独立核实。文件校验不能代替训练验收。

```bash
python -IB "$R/code/return_index.py" index "$VIEW" "$MANIFEST"
python -IB "$R/code/return_index.py" verify "$VIEW" "$MANIFEST" "$RETURN_SHA"
```

## 短续写后端

`entry.py dry-run --probe-engine kv` 在 execution.json 列出六臂的有效模式。运行 `python -IB "$R/code/entry.py" kv-check --pin "$PIN"` 做 CPU 合成配对验证。实际训练由外部受管入口调用以下接口，沿用原来的 Engine 生命周期。

```python
plan = zero.Plan(R / "data", probe_engine="kv")
data = zero.Data(plan, arm)
engine = zero.Engine(data, net, store)
```

F0–F2 不执行短续写。F3、F4、F3-Clip 与 G0 对照共用 probe_kv.cached。缓存只属于当前教师分组，学生保留一次性后缀评分。首次前向与 reference 使用相同分组、右填充和末有效位置读取，同时获取缓存。后续增量查询屏蔽右填充间隙，按有效长度编码位置。BF16 增量计算仍可能改变近并列处的贪心选择。后端记入提交身份和 zero_update 事件。恢复须使用同一协议和模式。回退到 reference 需使用独立运行目录。旧调度器固定了协议和原路径回执标签，不能直接部署新包或沿用旧任务的回执。

仅在后续明确授权时，可在全新目标目录执行单卡 `probe-check`。沿用 G0 的目标、模型指纹和 1800 秒上限，授权参数改为 `--authorize PROBE_KV_PAIRED_STEP1`。它按逻辑 rank 选取前三步输入，在共同初态比较探针，并对同一个 F4 首步分别做一次内存更新。检查 paired_probes.json、paired_step.json 及 release.json。进程成功退出只说明测量完成，差异须单独审核。旧版 G0 授权仅允许零更新。

### 多卡 Zero 训练

显式入口为装配目录的 `code/train_zero.py`。默认单卡 reference。仅在新的训练任务获批后调用。保留四个逻辑 rank、各自的随机流、固定归约次序和一个 AdamW。每个物理设备一个进程，副卡只收发 LoRA 和逻辑梯度，不保存优化器或 checkpoint。按输入长度做确定性分配，双卡各两个 rank，三卡按预计最大负载最小分配，四卡各一个。F0–F2 的实际模式始终为 reference。探针执行器以学生版本、回答键和输入摘要绑定结果，当前仅本地执行。

```bash
CUDA_VISIBLE_DEVICES="$IDS" KBAT_DEVICE_LOCKS="$LOCKS" "$PY" -IB "$R/code/train_zero.py" \
  --checkout "$CHECKOUT" --job-root "$JOB_ROOT" --model "$MODEL" --pin "$PIN" \
  --arm F4 --num-gpus 2 --probe-engine kv --authorize ZERO_TRAIN_92
```

`$CHECKOUT` 为配套检出目录，`$R` 为经校验的独立装配目录。运行根须位于两者之外。先分配可用设备，再由入口调用共享设备锁做二次核验。恢复时追加 `--resume`，要求任务身份、协议、拓扑和实际模式一致。中途失败后销毁本次进程组，重新加载最后一个完整提交。禁止复用旧实验控制器的身份或将 KV 结果标记为 reference。

沿用每 16 步和第 92 步的 transfer/ack 协议。运行端保留最近两个完整状态，待确认的导出另行保护。需使用绑定新任务和 PIN 的 Lab 归档端，保留最近两个已验证状态及终态，完整保留小文件。训练入口不连接 Lab，不启动评测。

仅做 CPU 测试时，将临时目录与结果放在源码树外，运行 `CUDA_VISIBLE_DEVICES='' "$PY" -IB "$R/code/parallel_check.py" "$R/data" "$OUT/parallel.json"`。
