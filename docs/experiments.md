# 实验链与来源

## 可核实的分叉

混合源树检查时的 HEAD 为 `efc85d03adc4ef92e905cb0242d55456f85d209d`。实验目录在该树里未跟踪。以下历史运行的源码 commit 均为 **unknown**。短哈希为接管时源文件的 SHA-256 前缀，路径适配后的文件另有私有映射。它们不能证明当年运行使用的完整源码版本。

下表的目录均相对于 `experiments/numina15_boundary_r2/guidance_learning_pilot/`。各目录的入口读取本目录的 `config.yaml`，经 `run5.py` 用 torch.distributed.run 启动本目录的 `trainer5.py`。四个训练 rank 配四个生成 worker。历史正式训练的路由均使用当轮无提示 G8。组内全对跳过，混合奖励用 RLVR。R1 全错时使用 Full-solution OPSD。

|对象|目录及入口|分叉与预期方法差异|本地证据|
|---|---|---|---|
|Shared R1|phase5a_kbat，`bash launch_train.sh full`|从冻结 Initial 开始，第一轮无 SFT，供后续分叉|完整 round1.pt、适配器、完成回执和 A/B/C 的 fork.json 均存在|
|A2/A3|同上，同次 full 调用|已经接受过 OPSD 的题再次全错则升级 SFT，不加 RET|两轮完整断点和适配器存在|
|B2/B3|同上|与 A 的预期差异是 SFT 批附加 Retention KL，抽样数为 SFT 题数的一半向上取整|两轮完整断点和适配器存在|
|C2/C3|phase5b_no_sft，`bash launch_train.sh full`|相对 A 取消持续全错时的 SFT，继续完整解答 OPSD，无 RET|C 的两轮断点、适配器和完成回执存在|
|D2|phase6a_guidance_credit，`bash reproduce.sh full`|从 Shared R1 单独跑 R2，相对 C2 仅加历史门控的正确推理 token 加权|有实现、旧目录 CPU 和 GPU 冒烟回执。接管时未见正式 D2 批次或完成回执，未验证端到端|

A/B/C 的父断点摘要均记录为 `e813f2d545a4337bb1d6c24461b6c9e14636da5df8cb179311e467dddcc3d38d`，更新数 250，adapter 指纹相同。D2 的协议也固定该摘要。本次只查回执及文件存在性，没有重算大型权重或复核成绩。

|接管时的源目录|run5.py|trainer5.py|routing.py|objectives.py|
|---|---|---|---|---|
|5A|32d68cc96f|47549f293e|c031828bf0|dd90492abc|
|5B|63ff269f72|47549f293e|8d3c400911|dd90492abc|
|6A|1001d25c47|79d74609ba|4a9d1843b7|c9e349ba6f|

三份配置指纹均为 `1e4e8cd2731d`。C 的源配置链接已复制为普通文件。共同设置为 2,000 题，每批 8 题，每题 8 条，rank 64，AdamW，学习率 1e-5，KL 系数 0.001，生成上限 4096。每轮 250 批。C 的 R3 不能当作 D2 的主对照。D2 虽复用三轮配置，其训练器明确停在第二轮。

## D2 的独立实现

`protocol.py` 校验完整 Shared R1 和训练动作。清单只按 R1 实际 OPSD 且训练 0/8 固定。C2 资料只用于既有对照核验和配对分析。`credit.py` 用冻结 Initial 的两种上下文对同一段采样 token 计分。只有清单题本轮混合组中的正确回答才可加权。推理段的权重先按正 logp 差截断至 1 nat 后加 1，再在有效位置内归一化。答案段保持原权重，边界不可靠时回退。仅乘 clipped policy loss，KL 独立。CPU 数值测试显式加载 C 的 objectives.py 作比较，训练器仍导入自己的 objectives.py。

`launch_eval.sh` 启动独立的 evaluation5.py 及评分进程。历史 Zero 和 Omni Validation 用 K8，Mixed 和 All-correct 用 K4。D2 主清单另按原协议补齐非 Zero 的四条。实际代码按题和种子验证。主清单 570 题，P/R 是离线分层。外置资源还包括历史 C2、Phase 5D 和诊断的逐题证据。没有重新划分题目或新建数据集。

## 恢复与限制

仅在独立工作树根已按 README 配置后，进入表中对应目录。表内 full 均会执行 GPU 工作，必须另有授权。A/B 是同一入口中的两个分支，不能用它只跑某个分支。C 的 full 包括 C3。原有 `latest.pt` 恢复逻辑只在对应运行目录内生效。不得在旧工作目录覆盖运行。

- 5A 准备需原始训练清单、Phase 1C 的 C0、Phase 2 和 Phase 4B 的 Initial 缓存。先准备 logs、cache 和 engineering 目录，原入口依赖 `python -B data5.py` 及 `python -B tests/test_kbat.py >logs/unit-tests.log 2>&1` 的成功记录。保留工程门禁和原始资源核验。
- 5B/6A 恢复依赖显式指定的 Shared R1、5A 的 freeze、缓存、历史批次和 Phase 2 的 smoke_verified 记录。C2 控制模型路径指向历史只读资源，C 数值对照的 Python 实现只从新仓库加载。D2 恢复工具已按运行工作树隔离，见 [恢复说明](recovery.md)。既有服务未迁移或接管。C 的 compare.py 直接读取 R1_INPUTS 下已核验的 cache/order.json，原目录中的同名软链接指向该文件。
- 早期入口包括 Phase 2 的 `launch_train.sh`、Phase 3 的 `run_training.sh`、Phase 4B 的 `prepare.py` 和 `train4b.py`、上一级 `scripts/train.sh`。前两者保留自己的 sampler 和 settings。旧路径哈希、历史输入布局、Hydra 展开结果、CURE 补丁与训练命令需单独核验，不应直接运行。Phase 4B 发现旧命令引用外部 Python 文件时拒绝执行。
- Phase 1 的两个同内容模板核对为 `5392946815`，副本按已有文件名读取。没有调用教师。历史独立推理面板依赖结果目录里的动态 Python 模块，未迁移该面板、确认集或一键旧研究调度器。5A SFT 审计、5D 的旧文本报告及部分旧图表因嵌入结论而缺失。相应脚本在缺失的报告阶段明确停止。历史诊断有的需要旧目录布局或专用回执，只能作为开发参考。
- 所有历史报告函数均须重新核对文字和数据的对应关系。接管快照仍含旧报告模板里的固定汇总叙述，尤其是 Phase 4A。这些历史文字获准留在本人私有科研仓库。不得据此推断新实验结果或将其公开。
