# Research v2 设备验收 · GPU_RUNTIME_PENDING

只接受顶层 kbatctl smoke 的当前 commit 和 v2 CPU 回执。使用[目标端操作指令](STAGE1_CODEX_INSTRUCTIONS.md)。默认 grpo 1、m1 1、m1-f 2、isdpo-kbat 2，累计最多 6 批。120 分钟总上限，正式 64 步 scheduler，每臂至多两次更新，每批 128 个训练位置，每臂另设一次外评上限。任何失败或未覆盖即停止。只允许一次准入，无自动重试和正式导出。可在新的独立验收中显式用 --isdpo-method isdpo 替换第四臂，禁止追加。

检查预检、共享内存实写、CUDA、NCCL、生成、奖励、路由、B0 概率、双支反传、LoRA 同步、EMA、保存及重载、评估、进程和设备释放。I 首批共享，次批才有机会覆盖更新后在线生成。记录故障、未知和 NOT_COVERED，不能靠多跑填补。L40S 与 RTX 6000 Ada Generation 的显存、吞吐、通信、真实权重和断点均未通过本地 CPU 验证。Gemma 云端 BLOCKED。
