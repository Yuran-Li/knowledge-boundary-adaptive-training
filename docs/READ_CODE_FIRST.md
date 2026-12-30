# 30 分钟读懂 KBAT

## 统一候选的一页地图

1. 先看 [CLI](../scripts/candidate.py) 和 [launch](../src/kbat/unified/launch.py) 的 plan、train、evaluate，确认入口、执行授权和独立评估边界。生产命令照旧。
2. 再看 [Trainer.run → batch](../src/kbat/unified/trainer.py) → [consume](../src/kbat/orchestration/iteration.py) → [Update.apply](../src/kbat/unified/update.py)。[算子入口](../src/kbat/science/operators.py) 选择计算和归约策略。五法只有一套游标、同步和提交逻辑。公式沿用下方正式对照的解释。
3. 在 [Device](../src/kbat/unified/device.py) 跟一次实际模型加载、历史资格、评分、梯度回传与 ACK。核对 [worker](../src/kbat/unified/workers.py) 和 [恢复链](../src/kbat/unified/state.py) 使用的学生版本、EMA 和四条随机流。
4. 只比较运行策略时，对照 `python -IB scripts/candidate.py plan` 和同一命令追加 `--host --pipeline --telemetry` 的输出。性能字段单列，真实执行需新 run 和目录。[Host 与评分](../src/kbat/unified/pipeline.py) 只预处理下一批题面、提前处理本批已完成的回答。
5. [动态外评](../src/kbat/unified/dynamic.py) 由 eval 的 `--eval-gpus 1..8` 控制。使用 `--through-slots` 做短测，未覆盖全量时禁止汇总。compare 只读两个或更多完整结果。单引擎也保留八卡环境预检。
6. [负载分配](../src/kbat/unified/balance.py) 的 length、effective、teacher、weighted 均有 CPU 掩码漂移证据，训练需显式确认。`--wave 17` 和 `--wave 18` 各自复检。[3+5](../src/kbat/unified/topology.py) 和 [Hybrid](../src/kbat/unified/hybrid.py) 仅作 CPU 实验。验证见 [performance.py](../tests/unified/performance.py)。

## 旧后端与科研公式

适用于 clean 候选的 Qwen 1024 五法。参阅[科研导读](RESEARCH_CODE_GUIDE.md)和[开发约定](DEVELOPMENT_WORKFLOW.md)。

**先记住两个问题。** 这道题的八答里有没有可比较的正负样本？如果八答确定全错，教师应该提供什么信号？前者决定是否走 GRPO，后者区分跳过、冻结教师与 EMA 教师。四个对齐方法共享标准 GRPO，原版 I-SDPO 另保留一套配方。

需要核对公式时可直接打开[详细导读](RESEARCH_CODE_GUIDE.md)。

## 阅读顺序

在 VS Code 按 Ctrl+P 输入路径和行号。只读表中指定段落，最后用五张图复述。合计 30 分钟。

|顺序与源码|负责什么，为什么读|重点入口|暂时跳过|分钟|
|---|---|---|---|---:|
|1 [research/records.py](../research/records.py#L71)|组装真实配方，先分清五个方法名|config，尤其 mixed 校验|历史导入导出|2|
|2 [research/control.py](../research/control.py#L559)|区分看计划与实际派发|main → dispatch|监控与日志|1|
|3 [research/job.py](../research/job.py#L153)|找到两个后端的分叉|main 中的 isd 与 cmd|设备清单|1|
|4 [src/kbat/baseline/runtime.py](../src/kbat/baseline/runtime.py#L650)|抓住一次迭代的时序|loop、sample、Fleet.run|进程创建与恢复校验|4|
|5 [src/kbat/baseline/worker.py](../src/kbat/baseline/worker.py#L36)|从可见回答到奖励，认清 F 的来源|main 的 train 分支|外评子进程|1|
|6 [src/kbat/baseline/native.py](../src/kbat/baseline/native.py#L42)|判断哪些回答可用于学习|native、tag、adapt|选择题正则细节|2|
|7 [src/kbat/router_b.py](../src/kbat/router_b.py#L17)|从八个标签推出动作、掩码与优势|classify、decide、divisors|类型声明|3|
|8 [src/kbat/baseline/routing.py](../src/kbat/baseline/routing.py#L29)|确认教师信息只在哪些任务保留|jobs 中的 h = x|兼容名称 phase1|1|
|9 [src/kbat/grpo.py](../src/kbat/grpo.py#L9)|对照标准与原版策略梯度|policy 两个返回点|先略过 reference_hidden|2|
|10 [src/kbat/baseline/loss.py](../src/kbat/baseline/loss.py#L36)|看同一回答如何切换 KL 方向|update_question、bounded_kl|统计量拼装|3|
|11 [research/isdpo/build.py](../research/isdpo/build.py#L9)|理解为何外层找不到 bikl.py|compose 替换哪些函数|安装与落盘|1|
|12 [research/isdpo/variant.py](../research/isdpo/variant.py#L24)|识别 KBAT 版在哪里换 Mixed|compose_worker、matched_plan|安装器|2|
|13 [research/isdpo/kernel.py](../research/isdpo/kernel.py#L5)|核对双向 KL、权重、EMA|directions、target、terms、ema_update|诊断用前 100 项|3|
|14 [portable/isd_device.py](../portable/isd_device.py#L88)|找到正式循环和短测的边界|main 中 rt.launch|单槽短测外评|1|
|15 [src/kbat/baseline/evaluation.py](../src/kbat/baseline/evaluation.py#L166)|区分六基准与标准四基准|evaluate、compile_inputs|缓存索引|3|

I-SDPO 的第二段代码在独立还原树。以 `portable/isd_assets.py:xdir(tree)` 为起点，进入 `worktree/src/kbat/`，看 `stage0d_formal.py:loop` 和 `bikl.py:calculate → answer → combine`。本候选只跟踪构建器和内核。下图已把还原树中的关键步骤展开。

## 1 · 整体科研训练架构

```mermaid
flowchart TD
  A["kbatctl → control.main"] --> B["records.config 核对方法和锁"]
  B --> C["计划预览"]
  B --> D["获授权后 dispatch → job.main"]
  D --> E["三基线 scripts/kbat.py"]
  D --> F["两种 I-SDPO 由 target.py 启动"]
  E --> G["baseline.runtime.loop"]
  F --> H["isd_run → isd_device → stage0d_formal.loop"]
  G --> I["模型清单 → 独立外评"]
  H --> J["快照 → 内置 Level 1"]
  G -.-> K["选择启用的断点导出"]
  H -.-> K
```

## 2 · 单批执行流程

```mermaid
flowchart LR
  A["16 题，各 8 槽"] --> B["绑定当前 LoRA、题面和种子"]
  B --> C["复用匹配槽或生成缺槽"]
  C --> D["8K 判分回执"]
  D --> E["逐题 B/1 → 任务表"]
  E --> F{"有活跃题？"}
  F -->|有| G["逐答反传 → 汇总 → 裁剪 → AdamW"]
  G --> H["推进更新计数，I-SDPO 更新 EMA"]
  H --> I["提交本批状态"]
  F -->|无| I
```

## 3 · Router B/1 决策流程

```mermaid
flowchart TD
  A["八个合法标签"] --> B{"含 F？"}
  B -->|是| C["整题跳过"]
  B -->|否| D{"八个 1？"}
  D -->|是| C
  D -->|否| E{"八个 0？"}
  E -->|是| F["按方法跳过或蒸馏八答"]
  E -->|否| G{"同时有 1 和 0？"}
  G -->|是| H["只保留 1 和 0 做 GRPO"]
  G -->|否| C
```

## 4 · 五种方法的组件共享关系

```mermaid
flowchart LR
  A["Native-Minimal → B/1"] --> G["grpo"]
  A --> M["m1"]
  A --> F["m1-f"]
  A --> I["isdpo"]
  A --> K["isdpo-kbat"]
  G -->|混合| S["标准 GRPO"]
  M -->|混合| S
  F -->|混合| S
  K -->|混合| S
  I -->|混合| O["原版 GRPO"]
  G -->|全错| X["跳过"]
  M -->|全错| R["B0 反向 KL"]
  F -->|全错| T["B0 正向 KL"]
  I -->|全错| D["EMA 双向 KL"]
  K -->|全错| D
```

## 5 · GRPO 与 SDPO 梯度合成流程

```mermaid
flowchart TD
  A["混合题逐词策略损失"] --> B["答内平均，除以本题有效答数和全批活跃题数"]
  C["全错题逐词双向 KL × 熵权 × IS"] --> D["同样的三级分母"]
  B --> E["累加 GRPO 梯度"]
  D --> F["累加 SDPO 梯度"]
  F --> G["除以全部 SDPO 位置的平均熵权"]
  E --> H["向量相加"]
  G --> H
  H --> I["全局范数裁剪 0.1 → 一次 AdamW"]
```

**自测**　若一批只有两道活跃题，一题 1 对、2 错、5 未决，另一题八答全错，在 isdpo-kbat 中前题每答的题级系数为 1/6，后题为 1/16，后者还要做熵权归一。换成 grpo，第二题跳过，前题变为 1/3。由此可见，共享策略算子并不保证同一批的策略梯度尺度相同。
