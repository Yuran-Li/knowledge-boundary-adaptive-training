# GPU_RUNTIME_PENDING

**本轮没有 GPU 授权。** 下面只描述下一阶段的操作与验收边界。禁止自动启动正式任务、排队或处理云实例生命周期。

1. 按部署指南取得干净目标、有效 early.json 和 CPU 证据，核对八卡无冲突。smoke 独占输出目录，不能是部署层或源码的父子目录。保持 4+4 和全程 64 步学习率计划。
2. 原 Stage 1 控制器依次执行 preflight、shm、gpu、nccl，验证 IPC、72 GiB 实写读回、驱动/运行库、八卡通信、设备绑定和释放。低于 96 GiB 禁止，96–128 GiB 只允许复核，更大也必须实测。Lab 只做小规模模拟。
3. 只在上述 **目标机** 单独取得授权后运行原封存 smoke。默认 7200 秒，GRPO-only 1、M1 1、M1-F 2、I-SDPO 2，合计最多 6 个训练 batch，不能按跳过数追加。I 首批复用已有 128 条。记录真实覆盖的路由和未覆盖分支。任何失败均停止，禁止自动转换正式训练或自动重试。

```bash
# 沿用 D、T、CODE、KBAT_PYTHON，以下 run 会使用 GPU
cd "$CODE"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
nohup ./kbatctl smoke --platform vast --root "$T" --kit "$D/stage1" --store /workspace/s1-out --target-report /workspace/early.json --confirm-exclusive-gpu --execute-smoke > /workspace/s1-console.log 2>&1 </dev/null &
tail -f /workspace/s1-console.log
```

```bash
/usr/bin/python3 -IB "$D/stage1/stage1.py" status --root "$T" --output /workspace/s1-out
# 仅在确需停止本次 smoke 时执行
/usr/bin/python3 -IB "$D/stage1/stage1.py" stop --root "$T" --output /workspace/s1-out
```

查看 GPU_RUNTIME_RESULTS.json、GPU_MEMORY_AND_SPEED.csv、evidence、STAGE1_REPORT.md 和 RESULTS.sha256。未覆盖分支记 NOT_COVERED，不能把仅启动成功当作更新完成。结束实验不等于停止云实例。

4. 上述 smoke 覆盖**原稳定层**，其 checkout、已签名的源码 ID 和提前终止派生器都与旧版绑定。新入口没有偷偷替换它。不能据此给整合后的正式训练、共享 scorer overlay 或新 revision 签发 GPU PASS。真实集成 GPU 验收前须单独核准整合 commit 的受限派生、预算和判据，不能用完整训练代替。禁止在原六批之外自动补跑。
5. 设备与计算必须留待真机验证，包括 vLLM 引擎、BF16 与注意力实现差异、NCCL、内存峰值、真实 token 生成和奖励、GRPO/OPSD/SDPO 梯度、EMA、LoRA 同步、重载后的生成、独立外评、暂停恢复和进程释放。Gemma 云端冻结依赖仍 BLOCKED，不在 Qwen 准入中。

未来另获正式授权后，如独立正式 0D 设备票据缺失，按顺序对 `./kbatctl preflight --platform vast --root "$T" --check preflight --confirm-exclusive-gpu` 将 check 换为 shm、gpu、nccl 并逐项检查。它们是**独立设备验证**，Stage 1 外层票据不能冒充 0D 内层绑定。不要在 smoke 与正式运行之间自动衔接。
