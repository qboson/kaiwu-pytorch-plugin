# 自定义长窗回放

在仓库根目录打开 PowerShell。下面用内置 CSV 跑 5 秒评价窗，演示从检查点恢复和独立审计。首次运行请指定空目录。

```powershell
$simArgs = @(
  'example/gpu_scheduler/simulation.py', 'window',
  '--nodes', 'example/gpu_scheduler/samples/nodes.csv',
  '--jobs', 'example/gpu_scheduler/samples/jobs.csv',
  '--output', 'artifacts/long-run',
  '--pool', 'A', '--disable-guardrails',
  '--origin', '2024-03-01', '--eval-start', '2024-03-01',
  '--eval-end', '2024-03-01T00:00:05', '--checkpoint-every-s', '2'
)
python @simArgs --dry-run
python @simArgs --stop-after-checkpoints 1
python @simArgs --resume
python @simArgs --audit-only
```

- `--origin` 对应 CSV 的第 0 秒，评价区间左闭右开。默认只预热 HP，加入 `--warmup-spot` 可同时预热 Spot。`--tail-days` 限制排空时长。`--pool` 必须匹配 CSV 的 `gpu_model`。
- 长窗仅支持 `kaiwu_sa`，需激活 Kaiwu SDK。显式的 `--solver`、`--seed`、`--disable-guardrails` 优先于 `--config` 指定的 JSON，其次采用内置默认值。`--dry-run` 显示生效配置和任务数。
- 查看 `status.json` 了解进度。在输出目录创建 `STOP` 可于安全边界暂停。恢复前移走该文件，保持输入、源码和配置一致，仅加载自己生成且可信的检查点。日志中超出检查点的部分会另存。
- `summary.json` 记录完成后的窗口指标和账本。`--audit-only` 读取已记录动作，独立重放并核对账本，不调用求解器。查看 `replay-audit.json` 的 `passed`。
