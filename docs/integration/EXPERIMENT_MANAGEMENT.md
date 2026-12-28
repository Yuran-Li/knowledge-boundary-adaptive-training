# 实验索引、状态与归档

默认路径 `runs/records`。推荐两台服务器分别指定外置 `--store`。同一私有文件系统内工作，目录权限由 umask 077 控制。无需中心数据库。

- 实验 ID 为平台加 UUID4。名称可重复，ID 不复用。`plan --save` 只新增 PLANNED，实际提交另建 ID。`parent` 是谱系注释，不能借此加载 checkpoint。正式启动拒绝脏源码。`source.content` 是跟踪文件树的 SHA256（包含 Git 路径、模式和对象 ID），与 commit、branch、dirty 分开记录。
- `jobs/ID/experiment.json` 是原始不可变清单。`launch.json`、`runs/ID/attempts/TOKEN/request.json`、`status.json`、`environment.json`、`console.log`、`events.jsonl`、`result.json` 和提交链记录每次尝试。`status` 动态合并并保留开始、结束、用时、运行状态、方法、实际环境、进度、结果和 checkpoint。`export` 固化合并值。运行前或历史证据缺失为 UNKNOWN。仅存白名单，禁止在名称或路径内传凭证。
- Baseline 的训练目录为 `jobs/ID/source/runs/train/1024/MODEL/ID/METHOD`。`commit-NNN.json` 绑定状态、step 与判分，`final/model.json` 是可评估清单。I-SDPO 在 `jobs/ID/isdpo/runs/research/` 下的私有项目内保留专有日志、state、eval 和 validation。`jobs/ID/build` 为源码身份对照，不是训练结果。
- `index/ID.json` 保存历史或导入快照。按 ID 和内容判重，同 ID 不同内容拒绝覆盖，已由本地 job 占用的 ID 也拒绝。旧历史 ID 由 run、arm、代码身份派生。暂停后产生新回执时会触发冲突，先保留新旧两个 store 再核对，不自动改旧记录。
- Tier 1 包含完整清单、配置、指标、进度与日志摘要及文件校验。Tier 2 另含本地 job 的 final、最新状态、关键提交、外评数据及分析轨迹。Tier 3 包含本地工作输出中的逐步状态、缓存、调试与中间记录。排除 git、临时目录、构建副本、home、私钥与外部软件层。索引导入不自动还原 payload 或授权恢复。只读历史索引只能导出 Tier 1。高层级包含私有模型输出，离开服务器前检查授权。
- 导入先验 checks.json 中的相对路径和逐文件 SHA256。传输时另用可信渠道核对导出时返回的 checks.json 摘要。只导入受信任的归档。导入保留来源 ID 和摘要，原始 payload 留在归档目录。这里没有删除命令。

`status` 仅显示已知进程证据。心跳陈旧不代表进程一定已退出。若发生中断先核对最后一次成功提交和 STOP、pending.pt、claim、PAUSE 状态。基线恢复前校验链、张量摘要、优化器和 rank RNG。I 还检查输入封条、部署、EMA 和 stress 证据。当前不支持直接跨硬件接续 Lab 暂停历史。
