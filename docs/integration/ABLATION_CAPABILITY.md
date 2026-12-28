# 哪些变量可以单独改变

`./kbatctl config --method m1-f` 展开最终配方。注册表仅允许四种真实配方。修改方法、代码或平台的知识必须写入新实验身份。正式命令不接受任意科学字段，拒绝不同 seed、多轮、改 G、改路由、未知开关和不支持的组合。原 main 的既有入口及检测逻辑保留。

- M1 与 M1-F 的方向通过 routing.jobs 传给 loss.update_question，再传给 bounded_kl。共同的 loss_k、cap 由 common.json 在生产损失函数读取。`scripts/kbat.py diff` 可检查方法间其他差别。GRPO-only 的全错动作是跳过。
- `research/isdpo/build.py` 将 is_max、entropy_beta、ema_new 绑定到正式派生 bikl 的 terms 和 ema_update。配置 SHA 必须与已核准计划相同。调低 is_max 不等于去掉 IS。beta=0 只在 CPU 张量测试中验证等权。EMA 关闭会改变 checkpoint 身份，不接受这种配置。
- `tests/research_components.py` 同一固定输入检查 Top-K 64/128、cap 无或 0.06、双方向、IS 上界 1/2、entropy_beta 0/1、EMA 新权重及恢复。比较改动前后的输出以及未改的 F/R、IS 或熵字段。检查无效参数和 C/W/U/F 的全部有序组。BiKL 显式公式与完整学生梯度做精确比较。FP32 反向累加顺序沿用生产图。
- 正式 B/1 为固定步骤。共用的 classify 接受八个当前标签。引入独立 router 函数时，先写新协议与方法适配层，将新的策略版本交给 decide 的 router 参数。新版本须审查对 mask、advantage 和分母的影响。不能将历史监督、teacher 或 loss 放入 B/1。当前未发布替代策略。
- 没有任意 KL 系数、替代 teacher、关闭 EMA、开关 IS、独立 token 选择器或多轮的正式消融入口。不得仅改 registry 文案或兼容锁就宣称这些能力存在。
