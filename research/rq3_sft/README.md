# RQ3 Zero 专家解对照

两臂从同一未训练 Qwen3-4B-Instruct-2507 LoRA 开始，沿用 Zero v2 的 184 题、题序、优化器、每步两题和 92 步线性学习率。每题只用一次 F0 专家解。还原原生问题提示 x，对 F0 教师上下文 h 做精确前后缀校验，剥离参考资料包装，原样编码解答并追加一个 im_end。每个目标由前一位置的 logits 预测。Prompt 和对话尾部换行无监督。115 份原解没有字面量 `\boxed`，保留原文，报告时区分数学与输出格式差异。

## 损失与训练

取单个目标位置的全词表分布 p=softmax(z)，d=softmax(−τz)。损失为

    ℓ = −(1−θ) log p_y − θ Σⱼ dⱼ log pⱼ
    ∂ℓ/∂zᵢ = pᵢ − (1−θ) 1[i=y] − θ dᵢ + θ τ dᵢ (zᵢ − Σⱼ dⱼ zⱼ)

SFT 用标准 CE。ALS-SFT 固定 θ=0.005、τ=0.5，保留 d 的梯度，包含目标类别。依据 [Zhou 等，ICML 2026](https://proceedings.mlr.press/v306/zhou26bs.html) 式 11、数学实验设置、附录 C 式 29–32。核查的 PDF SHA-256 为 `6cfa5aeace275497768d79b967c48f5331eaf32efac2e42f380ef3e43c944ad3`。未取得作者训练代码，未验证作者实现是否与原文完全相同。仅实现 ALS，无分配器、RL 或其他正则。

全局每步以两份解答合计有效 token 数为分母。冻结输出头每块 128 位置，逐块累计隐藏态梯度后一次回传。两臂训练 117,647 个监督 token，预算按更新数与原六臂对齐。原六臂的轨迹及蒸馏分母不适用于专家解。初始化种子 42，锁定题序 4201，两个活动逻辑流 42、43。重用四流检查点布局，另两流保留未消费。BF16 基座、FP32 LoRA 与损失，rank 64、alpha 128、dropout 0.05，原七类投影。AdamW 5e−6 线性降至 0，零预热、零权重衰减、betas 0.9/0.999、eps 1e−8，全局梯度裁剪 0.1。一个优化器按题序求和，双卡各一题，单卡顺序处理。

## CPU 验证

将 TMPDIR、XDG_CACHE_HOME 指向仓外私有临时区。DATA 为已解包的 Zero data，MODEL 为模型目录，REFERENCES 指向 RQ2 references，EVAL 为原六臂裸答评测根，F0_FINAL 指向原终态 final。仅用分词器和适配器头部，合成计算使用随机小网络。

```bash
export CUDA_VISIBLE_DEVICES="" NVIDIA_VISIBLE_DEVICES=void
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
bash research/rq3_sft/run.sh inspect
"$PY" -IB tests/test_rq3_expert.py --data "$DATA" --model "$MODEL" \
  --references "$REFERENCES" --eval "$EVAL" --adapter "$F0_FINAL" --scratch "$TMPDIR"
```

## 部署与运行

只需传输从验收提交导出的下列运行文件。目标端独立解包，校验压缩包摘要及归档提交号。直接复用已验收的模型、Zero data 和评测输入。目录不可覆盖原任务。不要在训练目录拉取代码。

```bash
git archive --format=tar.gz -o "$ARCHIVE" "$SHA" -- research/rq3_sft research/rq3_zero/code \
  src/__init__.py src/kbat/__init__.py src/kbat/devices.py src/kbat/common.py src/kbat/handoff.py configs/base.json
```

训练需要显式配置 PY、MODEL、DATA、KBAT_SFT_COMMIT、KBAT_SFT_PIN、KBAT_DEVICE_LOCKS 和独立绝对目录 RUNS。使用原统一设备锁，启动前由管理窗口确认分配和运行身份。每条命令各自交给持久会话。设备编号为示例。相同命令末尾加 --resume 从原提交链恢复，维持相同卡数。禁止同时启动同一臂的多个写者。

```bash
bash research/rq3_sft/run.sh inspect
bash research/rq3_sft/run.sh SFT 0,1
bash research/rq3_sft/run.sh ALS-SFT 2,3
```

各臂单独日志为 `$RUNS/$ARM/logs/train.log`。单卡仅给一个编号。运行目录保存原 Rolling 的 recovery、step、research、transfer、telemetry 和最终适配器。本地最多额外保护 16、32、48、64、80、92 步待签收状态。原六臂归档器绑定旧作业，不会自动归档这些新臂。未签收的状态不可冒充已备份。正式启动前在仓外运行记录保存配置差异、环境、源码摘要和分配。

## 终态评测交接

每臂终态由原训练导出器保存并通过固定 rank 和 504 个张量的布局校验。只有完成 92 步并验证权重后才输出 verified.json。分别以 bare 和 level1 准备新目录。输入为原评测资产根，含 code 与 input。只读复用原模板、协议和 worker。内评延续按臂派生种子，Level 1 使用原两抽或多抽请求计划。CPU 准备入口不申请设备。

```bash
STORE="$RUNS/$ARM/TRAIN/zero_offline_v2/real/$ARM"
for SUITE in bare level1; do
  CUDA_VISIBLE_DEVICES="" "$PY" -IB research/rq3_sft/evaluation.py \
    --source "$EVAL" --store "$STORE" --suite "$SUITE" --out "$RUNS/$ARM/eval/$SUITE"
done
```

每个新目录直接提供原 lane.py 与 worker.py 的 inputs、lock.json 和独立 claims/raw，附 inputs/slots.json 供逐槽回传。原样使用已验收评测 checkout 作为 WT。TC_EVAL_LOCK 取准备命令输出。沿用原 lane 的参数顺序（设备编号、UUID、唯一运行号、臂名、并发数）及工作目录约定。仅可在管理窗口获批后启动。不能把这两臂写入绑定原六臂的控制器、计分签收名单或回执。
