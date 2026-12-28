# CPU 验收记录

验证日期 2026-12-28（Lab 当地时间）。只读取已发布模型、数据和历史证据，张量在 CPU。未启动训练、在线回答生成、历史重判、GPU 作业或外部服务。真机状态统一为 GPU_RUNTIME_PENDING。

## 本次执行

|项目|结果与方法|
|---|---|
|原单元测试|CPU_PASS，共 11 项。调用旧测试自己的独立验证 Python，仅合成输入。迁移层 unittest 和 legacy 也执行|
|Lab 1024 联合验收|CPU_PASS，两次分别在 9979f61 和独立的 1b8325b 快照。registry、六计划、replay、两模型各两套外评共 12 组。八个 Initial/final handoff 由原评估端消费。训练、生成、历史重判均 0，冻结文件未变|
|历史统计|Qwen、Gemma Level 1 各 11,840 个视图。Qwen Level 2 为 192,384 个视图、244 个 UNKNOWN，缺生成和评分均 0。Gemma Level 2 仍只有 11,840 个既有视图，四个模型共缺 90,272 槽。原历史结果校验通过，未补洞|
|独立评估 CLI|实际导出 Qwen Initial 并用 kbatctl eval 读取，Level 1 共 2,960 视图，生成和评分缺口均为零|
|判分及 Router|CPU_PASS，4×65,536 种有序标签、6,176 题次、两个前缀、原 worker 与共享 worker 固定样例。详细摘要见 PROTOCOL_EVIDENCE.json。第一次直接导入遇到旧 src.kbat 同名遮蔽，改用独立包名后重测成功|
|历史合成测试|CPU_PASS，旧 integration.py 与打包文件摘要均为 6edf105c506c8fba264441fb2ca13ce7244dbe46a8b674fffcb929ba58e3b6c3。重定向证据输出后执行原 test，128 槽、131 次尝试、128 个缓存重启命中、m=2..8、EOS 边界、掩码分母。另在 Landlock 下复验|
|数值与状态|CPU_PASS。原基线数值回归，FP64 对照，BiKL 逐值与学生梯度、Top-K、clamp、诊断 K、EMA 更新与小状态恢复、IS、全局熵归一、分支聚合、空分支、故障和中断测试。独立公式须按生产图顺序构造 p、q，再累积 FP32 梯度。初次不同图次序出现约 4.37e−9 差异，按生产次序重跑精确相等，未放宽阈值|
|I-SDPO|CPU_PASS，0D 的 19 项基准与整合 revision 计划对照，Lab 和 Vast 的设备绑定均实际构造，合成判分一致。首批 128 条和 256 个机器回执按历史读取。fresh 不含旧 1/2 号状态，跨机续训 BLOCKED。旧 0D cross 审计记录两个 EMA 重算误差为 0，本轮不冒充重新加载跨机真状态|
|进程与预算|CPU_PASS，原 portable 测试与整合 supervisor 的 dummy。SIGHUP 后完成、互斥与重复拒绝、孤儿清理、受限超时、自身 STOP、再启动、模拟票据失效、checkpoint 损坏和 4 MiB IPC。原 Stage 1 dry-run 总计 ≤6 批，未触发真 gate|
|管理与协作|CPU_PASS，2,000 个无冲突 ID，两平台四方法配置、非法组合、五类比较、三层导出、校验破坏、冲突和重复、七条真实历史索引。Lab→Vast→Lab 模拟、运行快照隔离、分支分叉拒绝、新依赖和 Router 篡改拒绝、回退到原提交。未向远程发送 Git 数据|
|独立目录恢复|先按层验证 t，恢复 143 秒、原 CPU 联验 426 秒。随后完整入口首次试验 u 因 Landlock 拒绝访问用户 .gitconfig 中止。保留失败日志。禁用全局/系统 Git 配置后从新目录 v 重跑，脚本记录恢复 207 秒，固定层 CPU_JOINT_PASS 用时 577 秒，2,297 项 Qwen 身份、4,343 项 I 资源。独立源码候选 db5e4e7 使用 t 的原始收据再次实际执行新代码，Landlock ABI 1、19 项、三个 Qwen 计划和三套判分样例通过|

## 重复方法

```bash
# 先按日常指南设置 KBAT_PYTHON、KBAT_DATA_ROOT、D 和已恢复的短路径 T
export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export KBAT_VERIFY_PYTHON="${KBAT_VERIFY_PYTHON:?指定含 Math-Verify 0.9.0 的独立解释器}"
I="$KBAT_DATA_ROOT/runs/research/qwen1024-isdpo-bikl-g8-8k-level1-v1"
X=$(mktemp -d)
"$KBAT_PYTHON" -B -m unittest discover -s tests -p 'test_*.py'
./kbatctl cpu --platform lab --root "$T" --isdpo-history "$I"
"$KBAT_PYTHON" -IB tests/protocol_audit.py > "$X/protocol.json"
cmp "$X/protocol.json" docs/integration/PROTOCOL_EVIDENCE.json
"$KBAT_PYTHON" -IB tests/research_supervisor.py "$X/supervisor"
"$KBAT_PYTHON" -IB tests/research_management.py "$X/sync" "$T" "$D/stage1"
KBAT_PYTHON="$T/runtime/env/bin/python" ./kbatctl cpu --platform vast --root "$T" --kit "$D/stage1"
```

协议证据是当日 7 个 arm 的静态快照。若以后原研究继续运行，cmp 会提示历史变化，不能覆盖旧证据。完整冷恢复见 [部署指南](VAST_DEPLOYMENT_GUIDE.md)。

日志放在仓库同级的 `kbat-integration-validation`，主要有 lab.log、lab2.log、components.log、unit.log、protocol1.json、sync1.log、supervisor2.log、fixture2.log、cold.log、portable.log、clean-deploy.log、clean-deploy2.log、integrated-candidate.log。隔离环境下 joblib 报无法启用 multiprocessing，自动串行。CPU PyTorch backward 伴随 CUDA 可用性探测警告，设备不可见且未初始化，所有受控计算均为 CPU。这些警告不代表可使用 GPU。
