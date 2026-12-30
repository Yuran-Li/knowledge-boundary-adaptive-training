# KBAT 科研代码导读

## 五法统一候选阅读入口

以下 18 章保留正式对照的定位。独立候选从 [命令行](../scripts/candidate.py) 到 [launch.train](../src/kbat/unified/launch.py)，经冻结配置、设备检查与适用的压力测试，进入 [Trainer.run 与 batch](../src/kbat/unified/trainer.py)。[Device](../src/kbat/unified/device.py) 负责模型、历史文件、采样、判分和传输，[workers](../src/kbat/unified/workers.py) 只返回当前批结果。学生版本、轨迹命名指纹和适配器文件 SHA 各有用途。

[Routing.bind](../src/kbat/science/batch.py) 后进入 [Update.apply](../src/kbat/unified/update.py)。Frozen 走原逐回答损失，Adaptive 先由全局熵均值归一 SDPO 分支。一次裁剪后按有效批推进 AdamW、可选 EMA 和学习率。四个采样进程确认新版本后，[Journal](../src/kbat/unified/state.py) 发布事务，[replica](../src/kbat/unified/replica.py) 更新第二目录。训练满 64 批且有更新后交接，[独立外评](../src/kbat/unified/evaluation.py) 使用同一模型身份编译两级请求。I-SDPO 的 Level 2 只属于候选交接层，原生 Level 1 约束仍在。设备数值、性能与远程恢复均未验收。

先读 [30 分钟路线](READ_CODE_FIRST.md)，再按问题查阅[审计结论](RESEARCH_AUDIT.md)、[版本管理](DEVELOPMENT_WORKFLOW.md)和[新增方法](integration/HOW_TO_ADD_NEW_METHOD.md)。这里的 GPU 证据来自四轮累计受限验收，完整训练与跨机 GPU 恢复仍需独立验证。

**如何定位源码**　常规路径相对仓库根目录。下文用 `W/` 表示 `portable/isd_assets.py:xdir(tree)` 下的 `worktree/src/kbat/`，完整相对位置是 `runs/research/qwen1024-isdpo-bikl-g8-8k-level1-v1/worktree/src/kbat/`。它由离线源码还原，不随外层仓库分发。此次只读核对 `bec386bd9788baa42a89adc07d25fe13f279adf0`，将其 `src/kbat` 导出到独立临时目录，分别执行与受限验收同版的 `research/isdpo/build.py:compose` 并检查产物。`W/runtime.py` 行号指生成正式循环前的母本，`stage0d_formal.py` 用函数名定位。两棵树同名文件不能互换。

**符号**　$x$ 是裸题提示，$h$ 是教师提示，$y$ 是学生采样的回答。$p$ 表示学生，$q$ 表示教师。下文的 KL 方向统一以学生拟合教师为参照。一个“槽”对应一题的一次回答，一次更新最多覆盖 128 槽。

## 01. 整个代码仓库是如何组织的
### 可点击的生产函数索引

- research/records.py　[config L71](../research/records.py#L71) · [manifest L704](../research/records.py#L704)
- research/control.py　[resolve L139](../research/control.py#L139) · [dispatch L208](../research/control.py#L208) · [evaluate L464](../research/control.py#L464) · [main L559](../research/control.py#L559)
- portable/cli.py　[launch L127](../portable/cli.py#L127)
- portable/supervise.py　[run L43](../portable/supervise.py#L43)
- research/job.py　[main L67](../research/job.py#L67)
- src/kbat/baseline/runtime.py　[launch L498](../src/kbat/baseline/runtime.py#L498) · [loop L551](../src/kbat/baseline/runtime.py#L551)
- src/kbat/baseline/native.py　[native L42](../src/kbat/baseline/native.py#L42) · [mapping L176](../src/kbat/baseline/native.py#L176) · [adapt L186](../src/kbat/baseline/native.py#L186)
- src/kbat/router_b.py　[classify L17](../src/kbat/router_b.py#L17) · [decide L44](../src/kbat/router_b.py#L44) · [divisors L60](../src/kbat/router_b.py#L60) · [terms L66](../src/kbat/router_b.py#L66)
- src/kbat/grpo.py　[policy L9](../src/kbat/grpo.py#L9) · [reference_hidden L29](../src/kbat/grpo.py#L29)
- src/kbat/baseline/loss.py　[frozen_teacher L32](../src/kbat/baseline/loss.py#L32) · [update_question L36](../src/kbat/baseline/loss.py#L36) · [bounded_kl L132](../src/kbat/baseline/loss.py#L132)
- research/isdpo/build.py　[compose L9](../research/isdpo/build.py#L9) · [install L43](../research/isdpo/build.py#L43)
- research/isdpo/variant.py　[options L12](../research/isdpo/variant.py#L12) · [compose_worker L24](../research/isdpo/variant.py#L24)
- portable/isd_run.py　[run L17](../portable/isd_run.py#L17)
- portable/isd_device.py　[main L62](../portable/isd_device.py#L62) · [evaluate L28](../portable/isd_device.py#L28)
- research/worker_hook.py　[attach L64](../research/worker_hook.py#L64) · [sync L41](../research/worker_hook.py#L41)
- research/bridge.py　[stage L416](../research/bridge.py#L416) · [install_tail L635](../research/bridge.py#L635)
- research/journal.py　[spool L292](../research/journal.py#L292) · [verify L647](../research/journal.py#L647)
- src/kbat/baseline/evaluation.py　[evaluate L166](../src/kbat/baseline/evaluation.py#L166)
- src/kbat/baseline/live.py　[dispatch L150](../src/kbat/baseline/live.py#L150)

### 目录与交接

根目录的 kbatctl 是五法入口，scripts/ 保存基线和历史命令，src/ 放训练、评估与通用算子，research/ 放计划、身份、恢复和方法适配，portable/ 放设备、进程与运行检查。configs/ 是版本化参数和锁，tests/ 提供离线测试，tools/ 保留发行包校验，历史实验见[归档索引](HISTORICAL_INDEX.md)。docs/、LICENSES/ 分别提供文档和许可。运行资产不进 Git。


|阅读层次|优先打开的路径与锚点|输入 → 输出及下游|
|---|---|---|
|方法注册|`configs/research/methods.json`，`research/records.py:71 config`|模型、方法、平台、评估级别 → 配方、组件、科研身份|
|计划与派发|`research/control.py:139 resolve、208 dispatch`|配置 → 计划或受监督任务|
|三基线|`src/kbat/baseline/core.py:103 recipe`，`src/kbat/baseline/runtime.py:551 loop`|题序、模型、采样器 → 更新和模型清单|
|两个 I-SDPO|`research/isdpo/build.py:9 compose`，`portable/isd_device.py:main`|锁定源树与配方 → 独立训练后端|
|公共科研算子|`src/kbat/baseline/native.py:native`，`src/kbat/router_b.py:Plan`，`src/kbat/grpo.py:policy`|回答 → 标签 → 任务 → 逐位置损失|
|断点和独评|`research/journal.py:verify`，`src/kbat/baseline/evaluation.py:evaluate`|训练状态或权重清单 → 可恢复点或评估表|

**重点**　先看 `records.config` 最后的返回值。科研身份为 `digest([model, method, c, fp, mixed, order])`，其中 `fp` 是协议核验结果。平台名、运行目录与方法身份分开。五种方法均按 1024 题、一轮、64 批、每批 16 题和每题 8 槽约束。归档中的 `experiments/`、旧 `src/kbat/train.py` 不能用来解释这五个方法的主循环。

## 02. 启动一次训练后实际调用哪些文件和函数

**入口与输出**　`kbatctl:4–12` 将常规操作交给 `research/control.py:559 main`。`resolve → research/records.py:config → manifest` 组装一次运行。`guard:172` 要求正式执行与独占确认同时给出，超时在 1 至 604800 秒内。未开启正式执行时 `dispatch` 返回预览。正式派发返回任务标识与提交状态，训练产物由子进程写出。

**优先跟读**　`research/control.py:369–432` 构建任务、校验请求、调用 `portable/cli.py:127 launch`。随后是 `portable/supervise.py:43 run → portable/workflow.py:28 main → research/job.py:67 main`。在 `job.py:153–203` 分叉。

- `grpo / m1 / m1-f` 进入 `scripts/kbat.py:main → src/kbat/baseline/cli.py:80 main → execution.py:81 execute → runtime.py:498 launch → 551 loop`。启用连续性票据时，`research/native_worker.py` 先安装钩子，再执行同一个脚本。
- `isdpo / isdpo-kbat` 在派发前由 `research/isdpo/build.py:install` 生成修订，运行时走 `research/target.py` 的 `isdpo` 分支，调用 `adapter.bind → portable/isd_run.py:17 run → portable/isd_device.py:main → W/stage0d_formal.py:launch → loop`。`portable/isd_adapt.py:36 pausable` 给母本加入批间暂停。`limited` 生成的短测版有独立上限。
- `scripts/kbat.py:main` 还有 `legacy` 和旧参数分支。直接看这个脚本的后半部分会误入历史 B1/B2。

## 03. 单个 batch 从采样到梯度更新的完整过程

**输入**　`src/kbat/baseline/loader.py:21 dataset` 检查版本 `kbat_1024_three_strata/v1`、四个输入文件与完整的 1024 题排列，返回题行、批次、文件摘要。纯 GRPO 的题行移除完整解。`core.py:267 prompt_pair` 生成 $(x,h)$，Qwen 要求 $|x|+8192\le10240$、$|h|\le6144$、$|h|+8192\le262144$。采样端只接收 $x$。

**在 `src/kbat/baseline/runtime.py:650–837` 依次追踪以下局部变量。**

1. `pairs → ys`。16 题各展开 8 次。`sample:398 → routing.bind → sampler:330` 按版本绑定槽，能复用时校验既有回答，其余用温度 1、top-p 0.95、top-k 20、最多 8192 个新词元生成。第 $s$ 批第 $j$ 槽的种子为 $100000+128(s-1)+j$，$j=0,\ldots,127$。
2. `ys → grades`。`scoring_client.py:score_batch` 等待 8192 预算的回执，4096 前缀另作诊断。训练端校验请求、判分规则、动作和原始记录摘要。
3. `grades → jobs`。`routing.py:29 jobs` 逐题切八答，输出 `(槽号,x,h,y,w)`。混合题强制 `h=x`，蒸馏题保留完整解。跳过题不产生任务。
4. `jobs → grads`。`Fleet.run:264` 以题号模 4 分训练进程。`calculate:121 → loss.update_question` 逐答反传并存梯度，按槽顺序汇总。`src/kbat/objectives.py:19 aligned` 截取 $[|x|-1,|x|+|y|-1)$，位置 $t$ 只利用之前的回答词元预测 $y_t$。教师用自己的提示长度做同样偏移。
5. `grads → commit`。有任务时全局裁剪、一次融合 AdamW，更新学习率。每批都同步下一步权重并提交状态。输出包括 `step-NNN.json`、`commit-NNN.json` 和检查点。第 $u$ 次实际更新之后的学习率为 $5\times10^{-6}(64-u)/64$，空批只推进批游标。

**另一条循环**　对读 `W/runtime.py:760–847`。`W/methods.py:method` 对 `objective=absorb` 返回 `W/absorb.py:Policy`。`g8.jobs` 之后多出 `rawprob.missing`、`bikl.gate` 和优化后的 `ema_update`。首批复用的 128 槽计入训练预算，8192 个逻辑槽不等于 8192 次新生成。

## 04. 五种科研方法配置对照

**输入与输出**　从 `configs/research/methods.json` 选方法，以 `research/records.py:71–187 config` 为准读出 `recipe、components、scientific_id`。基线用 `src/kbat/baseline/core.py:103 recipe` 合并 `configs/kbat1024/common.json`、对应底座的 `train` 段、同名方法 JSON 和注册身份。I-SDPO 叠加 `configs/research/isdpo.json`，匹配版再叠加 `isdpo-kbat.json`。

|方法|混合题|确定全错|教师与支持集|逐词表项上限|
|---|---|---|---|---|
|`grpo`|标准|跳过|混合题用裸题 B0 参考|无蒸馏|
|`m1`|标准|八答反向 KL|冻结 B0 加完整解，教师前 128 项|0.06|
|`m1-f`|标准|八答正向 KL|同 M1|0.06|
|`isdpo`|仅中心化的原版|八答双向 KL|EMA 加完整解，教师前 128 项|无|
|`isdpo-kbat`|标准|八答双向 KL|同原版|无|

**重点**　`records.py:91–117、131–149` 只允许两个 I-SDPO 的最终配方相差 `method_id` 与 `grpo`。二者都限 Qwen、Level 1。五臂共同采用 4 采样进程、4 训练进程、微批 1、种子 42、AdamW $\beta=(0.9,0.999)$、$\epsilon=10^{-8}$、权重衰减 0。标准混合题的三处差异见第 07 章。比较全错蒸馏机制时，优先将 `isdpo-kbat` 与前三者对照。原版保留用于复现。


## 05. Native-Minimal 判分器

**输入 → 输出**　`src/kbat/baseline/reward.py:request、execute、receipt` 以题面、核准标准答案及别名、可见回答、结束状态和词元摘要构造缓存键。`worker.py:12 main` 的训练分支加载 Math-Verify 0.8.0，输出 `1`（对）、`0`（错）、`U`（无法确定）或 `F`（判分故障）。这四类不能直接转成四个数。

**从 `src/kbat/baseline/native.py:42 native` 向两端读。** `gold、compare` 对同一解析候选逐一比较标准表示。解析设置 `no_fallback、any_match`，验证 `strict=True`，解析和验证各 3 秒。若可比较结果集 $C$ 非空，原生判定为 $\mathbf1[\exists c\in C:c=\mathrm{True}]$。无候选或无可比目标则为未决。`tag:141` 编码，`relevant → surface → adapt:186` 仅在相关时检查实际抽取的表面形式。选项字母与内容冲突可变为 U，核准别名可判对。不会在回答后部另找一个更有利的答案。

**调用关系与边界**　`worker.py:61–82` 将一般异常记 F，断言、依赖、权限等严重错误直接抛出。`reward.execute` 对 F 最多尝试三次。若整批均为 F，`reward.grade` 和还原树的 `train_score.py` 会中止，避免把系统性故障算成正常空批。训练路由取 `rewards`，未采用把非自然结束的明确答案置零的 `strict` 诊断列。`research/isdpo/adapter.py:21 overlay` 在隔离前把 `nm_worker_target.py` 中的 `n` 重新绑定到同一 `baseline.native`，替换原 `b.native` 并核对来源摘要。`portable/isd_adapt.py:114 scorer` 还可复用相同规则和可见键的旧回执。共享判分逻辑与每次重新解析是两个问题。

## 06. Router B/1 路由规则

**重点源码**　`src/kbat/router_b.py:10 Plan、17 classify、44 decide、60 divisors`。输入仅为当步八个标签和方法策略。长度或字母表错误会抛异常。输出为 `Plan(action, mask, direction, advantage)`，交给 `src/kbat/baseline/routing.py:20 decision、29 jobs` 或 `W/g8.py:decision、jobs`。

|按优先级检查，$c,w$ 分别为对、错数|输出与保留位置|
|---|---|
|有 F|`SKIP_SCORER_ERROR`，整题关闭|
|$c=8$|`SKIP_ALL_CORRECT`|
|$w=8$|`grpo` 为 `SKIP_ZERO`，M1 两臂为 OPSD，两种 I-SDPO 为 SDPO。蒸馏保留八答|
|$cw>0$|GRPO，仅保留 0 和 1|
|其余|`SKIP_UNRESOLVED`，例如七错一未决|

**容易误读处**　`classify` 给出组状态，`POLICIES` 再选择全错动作与优势尺度。`research/isdpo/build.py:9 compose` 把 B/1 原文写入 `W/phase1_routing.py`。匹配版在 `variant.py:compose_worker` 中只对八个 0 调用 I-SDPO 策略，其余调用 GRPO-only 策略。历史筛题 $K_{\rm screen}=8$ 不进入此函数。`routing.phase1` 的旧名称转换不在正式 `jobs` 链上。

## 07. GRPO advantage 及 loss

**输入与锚点**　先看 `src/kbat/router_b.py:44–57`，再读 `src/kbat/grpo.py:9 policy`、`src/kbat/baseline/loss.py:65–88` 和 `research/isdpo/variant.py:77–108`。令 $n=c+w$，仅对保留的 $r_i\in\{0,1\}$ 计算

$$
\mu=c/n,\qquad s=\sqrt{cw/[n(n-1)]},\qquad
A_i^{标准}=(r_i-\mu)/(s+10^{-6}),\qquad A_i^{原版}=r_i-\mu.
$$

令 $\ell$ 为当前学生在实际回答词元上的对数概率，$\ell_o$ 为停止梯度的旧值，$\Delta=\ell-\ell_o$。标准版 $\rho=\exp(\mathrm{clip}(\Delta,-20,20))$，原版直接取 $\exp(\Delta)$。两版均最小化

$$
g=\max(-A\rho,-A\,\mathrm{clip}(\rho,0.8,1.2)).
$$

原版到此结束，禁止提供参考分布。标准版在 $A<0$ 时以 $\min(g,-3A)$ 替代 $g$，再用裸题冻结 B0 的 $\ell_b$ 加参考项

$$
d=\mathrm{clip}(\ell_b-\ell,-20,20),\qquad
L_t=g+0.001\,\mathrm{clip}(e^d-d-1,-10,10).
$$

**输出与解释**　`policy` 返回总损失、比率、策略项、未乘系数的参考项，原版最后一项为空。正式调用用同次前向的 `lp.detach()` 为旧值，故比率数值为 1，导数仍经当前分支传递。这个单次更新中比率裁剪和负优势上限通常不会触发。这里没有用采样端概率做 IS。标准与原版即使比率同为 1，优势尺度和参考梯度仍不同。

## 08. M1 Reverse KL OPSD

**输入 → 输出**　`configs/kbat1024/m1.json` 指定 `solution、reverse、G_distill=8`。`src/kbat/baseline/routing.py:29 jobs` 仅对确定全错组传递完整解提示 $h$ 和八条学生回答，权重标记为 `1.0`。`loss.py:32 frozen_teacher、36 update_question、132 bounded_kl` 输出逐位置损失、每答均值和梯度。

**重点计算**　对每个学生前缀，冻结 B0 在 $h,y_{<t}$ 上给出教师 logits，学生在 $x,y_{<t}$ 上给出自己的 logits。用教师前 128 项索引 $S_t$ 截取两边并各自重新归一为 $q,p$。实际目标为

$$
L_t^{M1}=\sum_{v\in S_t}\min\{p_v(\log p_v-\log q_v),0.06\}.
$$

`clamp_max` 只截每个正贡献的上端，负贡献保留。截后之和不保证非负。`loss.update_question` 按回答长度平均，再按题和活跃题分母反传。教师看完整解，损失位置仍是学生回答，未把完整解作为学生的交叉熵标签。

## 09. M1-F Forward KL OPSD

**重点源码与参数**　`configs/kbat1024/m1-f.json` 选择 `forward`。`src/kbat/baseline/routing.py:39–52` 输出字符串 `forward`，`loss.py:40–45` 将其转为方向开关，数值权重恢复为 1。`bounded_kl:132` 用同样的教师选取规则、八答范围与 $0.06$ 上限，改为

$$
L_t^{M1-F}=\sum_{v\in S_t}\min\{q_v(\log q_v-\log p_v),0.06\}.
$$

**输入与下游**　输入仍是教师及学生同一前缀位置的 logits。输出 `clipped.sum(-1)` 给 `update_question`，经 `calculate → Fleet.run` 汇总。`stats` 内还有反向 KL、正负贡献、被截去的量及学生保留质量，均在无梯度上下文计算。看到 `reverse` 诊断字段不能推断 M1-F 也优化了反向 KL。与 M1 对照时要区分固定输入上的方向变化和训练后重新采样带来的组别变化。

## 10. 原始 I-SDPO

**从配方到执行**　`configs/research/isdpo.json` 和 `research/records.py:91–100` 锁定原版计划。`research/isdpo/build.py:9–41 compose` 将路由、蒸馏内核和共享 GRPO 写入还原树。`W/g8.py:decision` 选择 `I-SDPO`，`W/bikl.py:rl` 走 `isdpo-original-v1`。混合组用 $A=r-\mu$，比率区间 $[0.8,1.2]$，无 B0 参考项、无负优势双重裁剪。

**全错组输入与输出**　`W/bikl.py:calculate → answer` 输入学生裸题、完整解提示、八答、EMA 参数和采样端原始对数概率。`research/isdpo/kernel.py:5 directions、21 terms` 返回每位置代价和诊断矩阵。设 $q,p$ 是同一教师前 128 项上的归一分布，

$$
F=\sum_v q_v(\log q_v-\log p_v),\quad
R=\sum_v p_v(\log p_v-\log q_v),\quad D=0.5F+0.5R.
$$

另算 $\frac12\sum_v(q_v-p_v)(\log q_v-\log p_v)$ 做数值校验。两个方向显式计算，等权组合。代价 $u\,w\,D$ 经第 13、14 章的归一与合成。`cap=null`，无 M1 式逐项裁剪。

**保留程度**　`build.py:install` 的原版比较分支要求旧计划只替换代码修订，并比较 19 项记录。原版科研配方有独立入口与锁。当前后端经过重建、判分器绑定和共享算子替换，不能称为原始文件逐字保留，也不能由静态比较推出完整训练轨迹相同。

## 11. I-SDPO-KBAT

**重点入口**　`research/isdpo/variant.py:24 compose_worker、129 matched_plan` 和 `adapter.py:85 patch_matched`。输入为受信原版计划与 `configs/research/isdpo-kbat.json`，输出独立的修订、配置摘要及方法身份。`arm` 仍是 `I-SDPO-1024`，区分时检查 `method_id、research_method、mixed`。

|检查项|原版 → 匹配版|
|---|---|
|混合题|中心化 → 除以（样本标准差 $+10^{-6}$），负优势上限 3，增加 $0.001$ 裸题 B0 参考项，同时启用标准版数值截断|
|全错题|两者均为 $0.5F+0.5R$，EMA 新值系数 0.05、熵系数 1、IS 上限 2、蒸馏系数 1|
|回答复用|原版 `W/g8.py:bind` 每步可检查历史来源及版本。匹配版写完本批绑定后，非首批直接返回，只有首批查历史来源|
|配套代码|匹配版更新评估身份、探针、梯度表、审计和报告标签，防止沿用原版的优势假设|

**研究解释**　两版配方差异白名单仅含方法身份和 GRPO。执行代码另有上述复用和验证差别。即使两版使用同一 SDPO 公式，早期混合题的更新也会改变后续学生、EMA 及路由分布。不能把整轮差异归因于单一 KL 项。


## 12. Teacher 及 EMA 更新

**分清三种角色**　`src/kbat/grpo.py:29 reference_hidden` 将模型设为评估模式、停梯度并禁用适配器。标准 GRPO 输入裸题 $x$ 得到 B0 参考，M1/M1-F 经 `src/kbat/baseline/loss.py:32 frozen_teacher` 输入 $h$ 得到完整解条件教师。原版混合组没有参考模型。上述 B0 参数均不更新。

**EMA 的输入输出**　`W/runtime.py:656、663、728、846–847` 初始化、恢复、挂接和推进 EMA。初值是初始学生可训练参数的独立副本。`W/bikl.py:calculate` 先保存学生向量，装入 EMA，评估模式下计算 $h,y$ 的隐状态，恢复并核对学生，再调用 `answer`。固定输出头把隐状态转换为教师 logits。没有对基座做滑动平均。

$$
E_0=\theta_0,\qquad E_{u+1}=0.95E_u+0.05\theta_{u+1}.
$$

**重点读**　`research/isdpo/kernel.py:46 ema_update` 要求不同存储、EMA 无梯度。`opt.step()` 在前，EMA 在后。只要本批有训练任务，即使全是 GRPO 也会更新 EMA。空批不更新。初始向量系数为 $0.95^u$。断点包含 `ema、ema_updates`，恢复时检查计数与指纹。

## 13. Top-K、KL Clip、熵权重及 IS 修正

**先分开四种截断。** `src/kbat/baseline/runtime.py:sampler` 的 top-k 20 用于采样。`baseline/loss.py:132 bounded_kl` 和 `research/isdpo/kernel.py:14 target` 的前 128 项由教师选出，用于重归一。M1 系列把每个词表项贡献上截到 0.06。`src/kbat/grpo.py:policy` 的 $[-10,10]$ 只约束标准 GRPO 的参考估计。I-SDPO 的双向 KL 没有逐词表项裁剪。`kernel.terms` 的前 100 项仅作诊断。

**输入与计算**　`target` 返回索引、教师前 128 项 logits、全词表对数配分函数和全词表熵。用 $Q$ 表示教师全词表分布，$T_D$ 表示本批所有 SDPO 回答位置的集合。

$$
H_t=-\sum_{v\in V} Q_{tv}\log Q_{tv},\quad u_t=e^{-H_t},\quad
w_t=\exp\{\min(\ell^{old}_t-\ell^{roll}_t,\log 2)\},\quad
\bar u=\frac{1}{|T_D|}\sum_{t\in T_D}u_t.
$$

**沿概率来源读**　`W/bikl.py:answer` 以评估模式重算更新前学生在裸题上的实际词元对数概率。`W/rawprob.py:missing、prefill` 读取采样端原始概率，首批复用槽缺失时才允许只读补算，核对提示、回答、适配器和长度。此处分母来自原始 logits，与经过 top-p 筛选后重新归一的抽样概率有别。`entropy_beta=1、is_max=2`，熵权与 IS 都停梯度。

**输出**　`kernel.py:21 terms` 返回 $u_tw_tD_t$ 及诊断向量。`W/bikl.py:combine` 再除以 $\bar u$，无蒸馏位置时取 1。这里平均的是 $u$，没有把 IS 一起归一。质量 `mq、mp` 描述支持集覆盖量，不作为损失权重。

## 14. GRPO 与蒸馏梯度聚合

**定位**　`src/kbat/router_b.py:60 divisors` 从槽号恢复题号。`src/kbat/baseline/runtime.py:121 calculate、264 Fleet.run` 调用 `loss.py:update_question` 和 `src/kbat/objectives.py:67 aggregate`。另一条路径是 `W/runtime.py:Fleet.run → W/bikl.py:combine、measure、clip、gate`。

**三级分母**　设 $N$ 为本批活跃题数，$m_i$ 为第 $i$ 题有效答数，$L_{ij}$ 为回答实际长度。每条轨迹先按位置平均，按同题保留答数和活跃题数缩放。令 $R$ 为混合题集合，$D$ 为蒸馏题集合，定义

$$
B(S,f)=\frac1N\sum_{i\in S}\frac1{m_i}\sum_{j=1}^{m_i}
\frac1{L_{ij}}\sum_t f_{ijt}.
$$

M1 系列用 $\nabla[B(R,L^{GRPO})+B(D,L^{OPSD})]$。I-SDPO 两版实际合成为

$$
g_R=\nabla B(R,L^{GRPO}),\qquad
g_D=\nabla B(D,uwD_t)/\bar u,\qquad g=g_R+g_D.
$$

**重点读 `combine` 的两个缓冲区。** 先分支加总，蒸馏缓冲区单独除平均熵权，再逐参数写入 `p.grad`。`sdpo_lambda=1` 体现为直接相加。`measure` 检查 $\|g\|^2=\|g_R\|^2+\|g_D\|^2+2g_R^\top g_D$，余弦和投影用于诊断。全局范数上限 0.1，只裁一次，不另除以四个进程。$N=0$ 时无梯度任务，不做 AdamW。

**手算检查**　一题八答全错、一题两答可判且正负各一，其余跳过。匹配版两类轨迹在答内平均之后的分母依次为 16 和 4。若记录显示两类各自按所占题数单独平均，便与 `divisors` 不符。

## 15. LoRA 权重同步

**输入 → 输出**　`src/kbat/baseline/runtime.py:36 setup、97 fingerprint、109 save` 只训练 LoRA。秩 64、缩放参数 128、丢弃率 0.05，覆盖注意力 q/k/v/o 与前馈 gate/up/down 投影。基座 bf16、适配器 fp32。标准 LoRA 在评估时增量为 $(128/64)BA$。训练参数指纹按名称和张量字节计算，权重文件另有 SHA-256，两者用途不同。

**跟读消息**　`sampler:330、sample:398、loop` 的 `post-step synchronization` 段和 `W/runtime.py:368、932–935`。第 $s$ 批用 `online/step-s`，请求 ID 为 $s$。批末保存下一版，四个采样进程接收 `sync` 并返回 `(synced,s+1,文件摘要,进程号)`，每路等待最多 600 秒。`src/kbat/engine.py:create` 限制同时驻留一个 LoRA。`research/worker_hook.py:41 sync、102 generate` 在受控恢复后的首次采样前复核上一批的 `sync_sha、post_version` 并取得四路确认。

**R1 与 R3 的位置**　`src/kbat/engine.py:compatibility` 补齐缺失的分词器属性和缓存更新方法。R1 在 `portable/job.py` 的 `__mp_main__` 子进程入口也安装兼容逻辑。`scripts/kbat.py`、`research/native_worker.py` 和 `portable/isd_device.py` 有相应入口。R3 的 `portable/handoff_wait.py:wait、install` 在安装了钩子的路径上，要求映射稳定、连续三次合格，间隔 2 秒，上限 120 秒，再调用原设备保留检查。外部占用、映射变化或锁冲突不会被当成普通等待。它和权重确认是两种不同检查。

## 16. 断点续训及备份

**本地恢复**　`src/kbat/baseline/execution.py:81 execute` 拒绝未核账的派发。`runtime.py:551–646 loop` 依次核对 `commit-NNN.json` 的前版本、计划、评分和批记录摘要，再装载末个检查点，核对优化器矩、游标、Python 与各进程随机状态。`state.py:4 schedule、10 verify_state` 区分已提交批数 $s$ 与更新数 $0\le u\le s$。下一批首槽种子 $100000+128s$，学习率按 $u$ 推进。I-SDPO 还要恢复 EMA。

**可选的跨机流程**　`research/control.py:208 dispatch` 处理 `export_root、instance、generation`。启用后 `research/worker_hook.py:64 attach` 在提交前补记 NumPy 状态并同步文件。`research/bridge.py:211 seal、350 watch` 与 `research/journal.py:292 spool、647 verify` 将已提交状态组成可验证的增量链。输出是核验点和依赖对象，单独复制 LoRA 不足以恢复训练。

**自动拉取有前提**　`kbatctl` 的 `backup / recover` 转到 `research/continuity.py:main`。需另行配置 Lab 服务。`research/puller.py:191 due、229 pull、472 service` 跳过已核验头。首份、训练结束/归档/暂停/退出、相差至少 4 批或上次成功已过 1800 秒时触发常规拉取。检查点可恢复与科研归档齐全分别判定。

**恢复入口**　`continuity.materialize → permit → audit_import` 配合 `bridge.stage、install_tail`，验证身份、来源状态、收据和新代次。同机普通 `resume` 需要相同源码与解释器，带连续性票据的任务走新代次恢复。`portable/isd_run.py:run` 在分段短测第二段另查四路同步、重载和第二批物理槽。[split.isolate](../research/split.py#L252) 限制恢复进程的可读路径，只有新建的私有编译缓存获得跨目录原子替换权限。实际验证过 Lab 核验后回到同台 L40S 节点的新进程继续第二批。

## 17. 六基准外评

**先确认入口范围**　`research/control.py:464 evaluate`、`src/kbat/baseline/models.py:62 resolve` 和 `baseline/evaluation.py:166 evaluate` 接受基线模型清单。`initial` 在该控制入口仅供历史计划或缓存核对。`research/records.py:config` 限制两版 I-SDPO 为 Qwen Level 1，`portable/isd_run.py:run` 尾部执行 `level1.py` 的 `omni → first → rest`，校验 2960 行。没有给 I-SDPO 注册六基准直通入口。

|基准|`configs/kbat1024/level1.json` 题数 × 抽数|`level2.json` 题数 × 抽数|外评判分|
|---|---:|---:|---|
|Omni|500 × 2|1500 × 8|Math-Verify 0.9.0 封箱规则|
|MATH500|100 × 3|500 × 8|同上|
|AIME25|30 × 3|30 × 8|`aime_int_v2`|
|AIME26|30 × 3|30 × 8|`aime_int_v2`|
|MinervaMath|无|272 × 8|`baseline/judge.py:minerva`|
|OlympiadBench|无|674 × 8|`baseline/judge.py:olymp`|

**输入、复用与输出**　`compile_inputs → cached → src/kbat/baseline/live.py:Live、dispatch → stats.py:12 aggregate`。模型权重、题目、抽次和解码协议绑定生成键。Qwen 外评温度 0.7、top-p 0.8、top-k 20。Level 1 是 660 题、1480 槽，Level 2 是 3006 条目、24048 槽。每槽看 4096 与 8192 两种前缀，不能加倍算独立抽样。Qwen 初始模型在原四基准可用 16384 原生长度再取前缀。

**读表**　设完整可判题集合为 $I$，每题正确抽数为 $s_i$。输出百分数 $\mathrm{Avg@K}=100\sum_i s_i/(K|I|)$，$\mathrm{Pass@K}=100\sum_i\mathbf1[s_i>0]/|I|$。严格口径先把非自然结束记为失败，另算有效集合。未知判分单列，空分母返回空值。比较时看 `_n、_total、unknown、generation_gaps、scoring_gaps` 及四臂共同题集，不能把缺失当错。

## 18. RQ3 新方法扩展入口

**建议先固定研究变量**　若只研究全错题教师知识分配，可令 $h_i=\mathrm{encode}(x_i,\mathrm{wrapper},K_i)$，把 $K_i$ 从完整解改为预先定义的信息子集。此式是扩展建议，当前尚未注册 RQ3。输入为题目、核准知识及可用状态，输出是教师提示或逐答教师任务。学生与采样器仍只看裸题。

**优先打开**　基线从 `src/kbat/baseline/core.py:267 prompt_pair → routing.py:29 jobs → loss.py:update_question` 追踪。I-SDPO 从 `W/methods.py:method → W/absorb.py:Policy.encode → W/g8.py:jobs → W/bikl.py:calculate` 追踪。当前先构造每题一对提示，再复制八份。若知识分配依赖当批判分或回答，必须在得到标签后构造对应任务，单改早期提示函数不够。

**接入与验证**　`configs/research/methods.json`、`research/records.py:config、axes`、`src/kbat/router_b.py:POLICIES`、`research/bindings.py:check_files` 负责身份和约束。按所选后端检查 `baseline/core.py:METHODS、models.py:resolve` 或 `research/isdpo/variant.py:options、compose_worker` 及恢复、外评绑定。保留既有锁，为新方法建立独立版本和差异表。若路由与目标不变，复用 `classify、policy、divisors`。用 `tests/research_components.py:all_routes`、`tests/v2_numeric.py:backend` 检查同一输入下的掩码、尺度、梯度和无活跃批，再验证教师信息未进入采样键。当前并不存在可单独替换就完成注册的知识分配插件。

## 19. 运行与科研一致性风险

训练固定四卡加四卡。生成后等待判分及路由，再做当前策略更新和同步。训练与下一批生成没有异步流水线。历史八卡外评不能证明八卡在同批训练中持续满载。普通基线 Level 1/2 使用 [live.dispatch](../src/kbat/baseline/live.py#L150) 和单卡生成。I-SDPO 系列的内置 Level 1 可按空闲设备动态分配，剩余任务超过活跃数 × 32 时可扩至八个进程。应核对每个 worker 的提交记录和唯一槽数。单样本 smoke 不能验证大规模调度。

公共 GRPO 和 Router 在两套后端中有真实源码绑定。三基线和还原后端的循环、教师状态、事务校验及评估调度仍各自实现。动态源码派生依赖精确文本锚点。固定 1024 题、一轮、64 步、G=8、Top-128 和快照格式不能通过篡改运行票据改变。详见[审计清单](RESEARCH_AUDIT.md)。
