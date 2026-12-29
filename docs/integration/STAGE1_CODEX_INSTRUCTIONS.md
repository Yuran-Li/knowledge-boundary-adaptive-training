# 交给未来目标端 Codex 的 Stage 1 指令

只在已获单独授权的 Vast.ai SSH Docker 单机上操作。禁止在 brandon 执行，禁止训练正式实验或操作云 API。按 [部署手册](VAST_DEPLOYMENT_GUIDE.md) 先传轻量 preflight.py，检查独占 8×L40S 或 8×RTX 6000 Ada Generation，拒绝混卡、SM89、驱动、工具和 IPC，4+4，shm 可用至少 96 GiB、可用 RAM 至少 104 GiB、传输前空闲磁盘至少 150 GiB，保持原有全部额外阈值。初筛失败立即停止。先完成 SHA 校验、空目录恢复和 v2 CPU 验收。使用以下命令预览，检查 commit 与交付记录相同。旧 stage1/stage1.py 仅封存。

```bash
set -euo pipefail
D=/workspace/kbat-dist
T=/workspace/k
OUT=/workspace/s1-v2
cd "$D/code/$(cat "$D/REVISION")"
export KBAT_PYTHON="$T/runtime/env/bin/python"
./kbatctl smoke --platform vast --root "$T" --kit "$D/stage1" --store "$OUT"
```

确认已经获得明确 GPU 授权且输出路径未占用时，才在同一目录及 shell 执行下列单次命令。计划必须是 1+1+2+2、第四臂 isdpo-kbat、最多 7200 秒。预检或任一阶段失败保留现场，禁止重试、清标志、换臂或转入正式训练。

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
./kbatctl smoke --platform vast --root "$T" --kit "$D/stage1" --store "$OUT" \
  --target-report /workspace/early.json --execute-smoke --confirm-exclusive-gpu
```

查看 OUT/status.json、logs、evidence、GPU_RUNTIME_RESULTS.json、RESULTS.sha256 和每个 attempt 的日志及 released.json。需要停机时仅在确认所属的 OUT 写入 STOP，等待 supervisor 回收。停止进程不会停止云实例。归档结果与协议指纹，报告每臂实际批数、更新、覆盖、失败及释放情况，停止并等待下一次授权。
