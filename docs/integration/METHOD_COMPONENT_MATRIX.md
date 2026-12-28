# Research v2 五个固定入口

|CLI|Mixed 计算|八答全错|用途|
|---|---|---|---|
|grpo|kbat-grpo-v1|SKIP_ZERO|统一比较|
|m1|kbat-grpo-v1|B0 完整解 OPSD Reverse|统一比较|
|m1-f|kbat-grpo-v1|B0 完整解 OPSD Forward|统一比较|
|isdpo-kbat|kbat-grpo-v1|EMA 完整解 SDPO BiKL|统一比较|
|isdpo|isdpo-original-v1|同一 SDPO BiKL|matched-budget reproduction|

所有入口绑定 Native-Minimal 0.8.0 与 B/1。8K 普通分训练，4K 和 Strict 只诊断。B/1 负责掩码、优势和活跃题分母。标准配方用样本标准差，开方后加 1e−6，负优势 dual-clip 3，裸题 B0 low_var_kl 0.001。原版仅中心化，无 dual-clip、无参考前向。两者同次学生前向，旧概率停梯度，ratio clip [0.8, 1.2]。

两版 I-SDPO 共用 Top-128、FP32 支持集重归一、双向各半、全局 exp(−H) 归一、IS 上限 2、λ=1、EMA 新权重 0.05，无 cap。Top-100 仅诊断。M1 和 M1-F 保留 0.06 cap。学习率 5e−6，按实际更新推进原 64 步曲线，全局裁剪 0.1。未新增自由组合、额外奖励或多轮算法。

共享源在 src/kbat/grpo.py。独立 I 后端按原样嵌入受封条保护的 bikl.py，启动检查源码切片和整个 worker 的摘要。旧 I-SDPO-1024 私有目录名是后端约定，外层任务 ID、配置 method_id、派生提交、模型、报表及恢复链均独立。冻结清单见 configs/research/grpo-v2.lock.json 和两个 pin-a266b78 文件。v1 原矩阵可从 a266b78 读取。
