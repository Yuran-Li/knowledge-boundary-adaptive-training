# 独立生产对照

`oracle.py` 只接受干净的 `7e53bc67b78bbe46cc9bc2feffbefb09f05a6998` 与两版还原源码。第一参数是正式版检出，第二参数下为 `isdpo/` 和 `isdpo-kbat/`，各自含 `worktree/`、对应协议和配置。只把观测打印到标准输出。源文件摘要在 `source_pins.json`。基准独立 Git 为 `bec386bd9788baa42a89adc07d25fe13f279adf0`，两个正式 worker 修订为 `a5259cd2418c3db4370d6c7c629156a396341b24` 和 `215413a97649e593554deb3f3b2376f3df61ea15`。

`production.json` 在候选实现编写前固定。五法配置摘要、按 1/0/U/F 顺序的完整路由摘要与 12 个合成批次的观测摘要分别比较。每批按 `json.dumps(value, sort_keys=True)` 计算 SHA256。包括两块参数各自的梯度、分支、逐词诊断、门控、AdamW 状态、EMA、随机状态和前向顺序。原门控的文件输出指向临时目录，模拟四个顺序执行的逻辑 rank，无真实进程间确认。排除随机尝试号、时间、落盘、通信和请求来源等运行字段，详见 `fixtures.witness`。禁止用候选输出刷新基准。

旧探索夹具在同时含 Mixed 和 Zero 时统计了 2 次参考前向。M1 和 M1-F 还为 8 个全错回答执行冻结教师前向。`teacher_calls.py` 逐一核对输入和次数，固定在 10、10 和 2。原数值测试仍按原始用例运行。
