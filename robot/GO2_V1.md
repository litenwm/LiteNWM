# Go2 执行策略

`robot/run_go2.bash` 通过 `V70_EXECUTION_POLICY` 选择执行策略。

- `realrobot` 支持连续弧线、门控续步和有限重放。重放会复用上一次有效动作，期间方向不随新画面更新。
- `fresh_h1` 对每个新计划只执行一次首步，等待下一份有效计划时保持零速。

两种策略均保留动作支持范围、学习评分和安全检查。启动流程见 [部署说明](README.md)。

## 通用入口默认值

| 环境变量 | `realrobot`（默认） | `fresh_h1`（v1.0.0） |
|---|---|---|
| `V70_SUPPORT_RECOVERY` | 1 | 1 |
| `V70_CEM_ITERATIONS` | 3 | 1 |
| `V70_ROLLING_PLAN_PREFETCH` | 人工停止模式 1 | 0 |
| `V70_LTWM_TRT` | 1（无引擎回退 PyTorch） | 0 |
| `V70_DINO_TF32` | 1 | 0 |
| `V70_PLANNED_NEUTRAL_MOVE` | 1 | 0 |
| `V70_AGGRESSIVE_NAV` | 1（四帧视觉方向冲突不保持；动作停滞/安全桥阻挡超时只放弃当前动作并重新规划，而不是锁存故障结束导航） | 0 |
| `V70_MIRROR_CONSENSUS` | fallback | off |
| `V70_STARTUP_ALIGNMENT` | 0（实验开关） | 不生效 |
| `V70_LAST_VALID_REPLAY_MAX_REPEATS` / `_MAX_AGE_S` | 4 / 10 s | 不重放 |
| 主动扫描（自动到达 live） | 开 | 关 |

上述默认值适用于通用入口。`robot/run_orin.bash` 使用独立配置，固定采用 `realrobot` 和 `consensus`。长程任务使用示教路线，单目标的遇阻首步复核不用于长程。

## 视觉引导

镜像规划将镜像观测下的候选映射回机体坐标。`fallback` 仅在直接规划拒绝时尝试镜像，`consensus` 比较两侧候选，`off` 关闭镜像。已有方向约束时跳过镜像规划。

起步辅助结合目标图与当前画面的特征匹配复核方向。重复纹理、遮挡和偏心构图可能导致误判。应先在目标设备上检查传感器和规划输出，再按部署说明进行受控验证。
