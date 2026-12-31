# RQ3 Zero v2

在 `research/rq3-zero` 维护唯一运行源码 [code](code)。六臂复用已验证的统一训练循环投影和固定轨迹。F0 至 F4 使用教师 Top-128 Forward KL，F3-Clip 单独对有符号词项设 0.06 上限。全局梯度裁剪均为 0.1。教师披露范围和位置权重见 [协议](code/protocol.json)。KV 仅用于显式 G0 对照。默认入口只做离线预检，不启动训练。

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
