# D2 异常恢复

`experiments/numina15_boundary_r2/guidance_learning_pilot/phase6a_guidance_credit/recovery/guard.py` 是可选的运维工具。D2 训练和断点加载由 run5.py、trainer5.py、checkpoint5.py 负责，均不导入此工具。没有守护进程也能依靠原入口手动恢复。旧服务器上固定的 unit、状态文件、日志和 PAUSE 不会自动接入。

## 只读检查

在已由 record_run.py 创建的 D2 独立工作树中加载本机配置，按 README 将 KBAT_ROOT 和 KBAT_RUN_DIR 设为该工作树，进入 phase6a_guidance_credit。下面的命令只核对身份并打印从本机工作树路径推导的服务名。它不会启动服务、访问 GPU 或提交作业。

```bash
"$KBAT_PYTHON" -IB recovery/guard.py --unit-name
```

本地 CPU 单测可从开发仓库根目录直接执行。

```bash
python3 -IB tests/test_d2_guard.py
```

## 运行边界

- 只有另行授权正式运行时才可使用 `--attach`。它允许后续自动重启，不能用作状态查询。工具本身在前台运行。首次接管要求已在运行的同名临时 user service、正确的 WorkingDirectory、主进程工作目录和 run.lock、同一组显式路径变量、完整的协议和 CPU 预检文件。要求该 unit 启动的是本工作树的 `bash reproduce.sh full`，失败退出后能够被收集移除。使用受限 GPU 分配或非 systemd 调度时请由原调度器处理恢复。
- 必须保持 KBAT_RUNS、KBAT_ROOT、KBAT_RUN_DIR、外部资源变量和 PATH 一致。使用独立 run_id，保留工作树。不得将开发仓库或历史目录作为运行目录。授权前先检查既有状态。恢复器拒绝新建首个训练任务。
- 接管后只在确认原服务失败并退出、锁释放、代码和配置封存一致、进度未倒退、断点和已有 GPU 冒烟回执满足校验时重试。使用原入口和资源检查。无进展时等待 60、180、600 秒，累计最多 12 次。驱动、瞬时资源竞争和分布式连接等已分类故障可以重试。未知原因、人工停止、校验失败、损坏迹象和新的外部实例均停止自动恢复。未确认故障时禁止靠猜测重启。
- 监督记录在独立运行的 logs/recovery.json、logs/recovery.jsonl 和 incident 文件中。事件记录只记涉及的日志文件名，不复制正文。创建 `recovery/PAUSE` 会阻止后续恢复，不终止已有训练。删除 PAUSE 不会清除已有 stopped 或 blocked 记录。人工核查后再决定恢复方式。
- 本次只做合成数据、模拟服务接口和隔离工作树身份测试。未实测 systemd、GPU 重启、断点加载或分布式恢复。自检不接管正在运行的服务。
