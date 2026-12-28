# Research v2 科研变量

以 a266b7860a5460f3c1982f6572e8ae82cc755957 的 Qwen 三基线和 matched-budget I-SDPO 为对照。项目未启动训练。两份配置见 configs/research/isdpo.json 和 isdpo-kbat.json。源级白名单由 records.config 和 variant.matched_plan 独立执行。

* 允许改变 method_id 和 grpo。后者只改变样本标准化、负优势 dual-clip、裸题 B0 参考 KL。新臂复用 common.json 完整定义，包括相同的预更新旧策略描述、ratio clip 及数值保护。派生计划另有 code、config_sha 和 logical 的相应变化。
* Qwen B0、初始适配器、数据、顺序、采样、停止、LoRA、EMA、SDPO、分母、学习率、裁剪、训练预算、外评保持不变。历史题层不进入路由。首批可核验 128 个回答和 256 个判分视图，缺失的 vLLM 概率依然缺失。未来仅在已授权设备运行时按原始前缀和适配器核验或取得。新臂不继承梯度、状态或第二批起的在线轨迹。
* 评估以 Level 1 独立学生为对象。新臂与 M1-F 比较全错分支整套方案，和旧 I-SDPO 比较三项 Mixed 变化。硬件、实现版本、随机轨迹及有效更新次数须单列。CPU 验证不产生新臂效果指标。
