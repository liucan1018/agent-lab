# τ-bench Retail 评测

评测使用 [τ-bench Retail Test 固定版本](https://github.com/sierra-research/tau-bench/tree/59a200c6d575d595120f1cb70fea53cef0632f6b)，通过 `Agent.prompt_stream()` 驱动对话。每种策略从干净的模拟数据库和会话开始。任务内串行执行零售工具，评分器检查最终数据库状态和回复内容。背景见 [τ-bench 论文](https://arxiv.org/abs/2406.12045)。

| 目的 | 入口 | 需要模型密钥 |
| --- | --- | --- |
| 核对评测逻辑 | 在仓库根目录同步依赖后运行 `uv run --locked --offline pytest -q tests/test_eval.py` | 否，无需基准数据 |
| 比较固定决策下的请求规模 | [公开轨迹回放](#公开轨迹回放) · [已有回放结果](replay-results.md) | 否，需准备基准数据和 LiteLLM |
| 比较实际决策、成功率和缓存用量 | [在线评测](#在线评测) | 是，模型请求可能产生费用 |

## 准备

在仓库根目录执行。LiteLLM 是上游环境的导入依赖，`uv run --with` 将它装进评测环境。在线请求由 Agent Lab 的 Provider 发出。

```powershell
uv sync --locked
$revision = '59a200c6d575d595120f1cb70fea53cef0632f6b'
$benchmarks = '.agent-lab/benchmarks'
New-Item -ItemType Directory -Force -Path $benchmarks | Out-Null
$archive = Join-Path $benchmarks 'tau-bench-59a200c6.zip'
Invoke-WebRequest -Uri "https://codeload.github.com/sierra-research/tau-bench/zip/$revision" -OutFile $archive
if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne 'F99F4C96270825EDF0BD2DA36157D4D183CC8F1A9925158C344FA5CEC0A60919') { throw 'Unexpected τ-bench archive hash' }
Expand-Archive -LiteralPath $archive -DestinationPath $benchmarks
```

已有同一提交的 checkout 时，可跳过下载和解压，在 `run` 后传入 `--benchmark-dir` 指定其根目录。`uv run --locked --offline python -m eval run --help` 可查看参数。

## 运行消融

| 策略 | 模型请求上下文 |
| --- | --- |
| A · `full` | 传入完整历史。 |
| B · `rolling` | 用固定字符估算对话和工具定义的开销。首次超阈值后，随近期窗口的切点推进重写摘要。每次用同一个摘要提示处理新移出的对话。 |
| C · `epoch` | 用 Provider 用量校准预算。超阈值先将大工具输出替换为落盘预览，再按需摘要新的完整消息块。沿用当前 Epoch 的摘要与保留消息。 |

`--task-ids` 与 `--long-min-turns` 互斥。`--keep-recent-tokens` 必须小于 `(--context-budget * 4) // 5`。默认每个任务运行一次试验，每种策略最多 30 个 Agent 轮次。

### 公开轨迹回放

`--long-min-turns 20` 选出 GPT‑4o 公开轨迹第 0 次试验里至少经过 20 个模型轮次的任务。固定这 12 个任务并重跑四条发布轨迹，复现工具执行和评分。`--spill-chars 2500` 用于覆盖 Retail 常见的较大返回值。运行时默认的落盘阈值是 20,000 字符。 [发布轨迹](https://github.com/sierra-research/tau-bench/tree/59a200c6d575d595120f1cb70fea53cef0632f6b/historical_trajectories)

先用单个任务验证环境。`--out` 必须指向尚不存在的目录，下面用随机目录名，方便在同一终端重新生成报告。

```powershell
$runDir = Join-Path '.agent-lab/eval' ([guid]::NewGuid().ToString('N'))
uv run --locked --with 'litellm==1.80.17' python -X utf8 -m eval run --replay --task-ids 20 --out $runDir
```

复现长程子集时使用以下命令，四条发布轨迹分别对应试验 0 到 3。

```powershell
uv run --locked --with 'litellm==1.80.17' python -X utf8 -m eval run --replay --long-min-turns 20 --trials 4 --context-budget 8192 --keep-recent-tokens 1600 --spill-chars 2500
```

缓存好额外依赖后，可在 `uv run --locked` 后加 `--offline`。回放固定用户与助手的决策，每次用字符数除以四估算请求和输出 Token。摘要由固定算法生成。回放结果可用于检查评分、上下文变化与请求规模。 [本次回放结果](replay-results.md)

### 在线评测

在线运行会调用 Agent、摘要和用户模拟器。Agent 和摘要共用模型。请为所选供应商配置 `OPENAI_API_KEY` 或 `DEEPSEEK_API_KEY`。可用对应的 `*_BASE_URL` 指定 Chat Completions 端点。下面命令用 DeepSeek 运行同一长程任务子集，模型名称取自本地环境中的 `DEEPSEEK_MODEL`。也可以用 `--provider openai --model $env:OPENAI_MODEL`。通过 `--user-provider` 和 `--user-model` 可固定独立的用户模型。

```powershell
uv run --locked --with 'litellm==1.80.17' python -X utf8 -m eval run --provider deepseek --model $env:DEEPSEEK_MODEL --long-min-turns 20 --trials 4 --context-budget 8192 --keep-recent-tokens 1600 --spill-chars 2500
```

省略任务筛选会运行全部 115 个 Retail Test 任务。也可用 `--task-ids 0 20` 选少量任务。每组任务与试验用固定种子洗牌策略顺序。会话在系统提示开头带上独立标记，降低跨策略和跨任务的缓存预热影响。Provider 的缓存路由与保留时长也会影响实测结果。

## 读表

- **Pass@1** 取官方奖励为 1 的单次试验比例。在轮次上限内未正常终止按 0 计。基础设施错误记为未评分，报告列出已评分和计划数。在线配对比较使用完整的同一批任务和试验，95% 区间按任务重采样。 [官方评分逻辑](https://github.com/sierra-research/tau-bench/blob/59a200c6d575d595120f1cb70fea53cef0632f6b/tau_bench/envs/base.py)
- **工具调用错误率** 以模型提出的调用数为分母。格式错误包括未知工具、重复或缺失调用 ID、非 JSON 对象参数、截断或异常终态里的调用。参数错误为通过格式校验后违反工具 JSON Schema 的调用。数据库找不到订单等领域错误可查看 `tool_execution_errors`。
- **Avg Turns** 是每条任务尝试的 Agent 模型轮次均值。用户对话轮次和摘要调用数单独记录。
- **总 Token** 汇总 Agent、摘要和在线用户模拟器的 `total_tokens`，或使用 `prompt_tokens + completion_tokens`。缓存读取属于 `prompt_tokens`，只计一次。只有用量覆盖完整的策略可比较总量。
- **Cache 命中率** 使用 Agent 请求回传的 `Σ cache_read_tokens / Σ prompt_tokens`。报告显示回传覆盖率，覆盖完整时才计算命中率差值。**公共前缀** 是相邻 Agent 请求序列化后共享字符的比例，首轮共享长度计为 0。 [Provider Prompt Cache](https://developers.openai.com/api/docs/guides/prompt-caching)

默认输出目录为 `.agent-lab/eval/<运行 ID 的前 12 位>/`。程序结束时会打印 `report.md` 路径。`manifest.json` 保存参数和任务 ID，`tasks.jsonl` 每完成一条任务即追加指标，`summary.json` 和 `report.md` 给出聚合与配对差值。`sessions/` 保留完整会话和工具落盘数据。只要 `manifest.json` 和 `tasks.jsonl` 可读，就能从已有记录重新生成报告。以下命令复用单任务示例的 `$runDir`，其他运行请将它替换成对应的输出目录。

```powershell
uv run --locked --offline python -X utf8 -m eval report $runDir
```
