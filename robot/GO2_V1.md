# go2-v1：恢复实机执行层的 Go2 部署版本

基线：GitHub `main`（262f911，代码与 v1.0.0 相同）。执行层来源：实机部署版本的
`deploy/v70_go2_orin/v70_live_nav_fast.py`。

**不改的部分**：模型权重、规划器核心
`v70_persistent_planner_fast.py` / `v70_cem_tridomain_v4_shadow.py` / `v70_action_support_compat.py`、
学习评分与支持范围阈值、安全桥、执行器、闭环核心。

## 为什么改

1. **零速的来源在规划器，不在 GitHub 改动。** 实机部署版本与 GitHub 的规划器核心一致：候选 0（NoMaD 截尾均值）永远不可执行，
   其他候选必须同时通过支持范围、学习 selector 安全判定并在能量上胜过候选 0，否则 `ABSTAIN_ZERO`。
   公开版 `offline_plan.py` 与自动到达 live 模式没有启用封存 support recovery，学习候选全部被拒绝时直接零速；
   启用后由封存支持模板组成的恢复池仍需通过全部原有门控。
2. **公开版去掉的不只是旧动作重放。** 它在实机部署版本的执行前处理之后把 `execution_prefix` 强制替换为原始 H1，
   同时丢掉了门控 H2、连续弧线拟合与可靠视觉方位转向。当 H1 偏航很小、落在跟随器转向死区而转弯出现在 H3/H4 时，
   只执行原始 H1 可能一直直行。

## 改动

| 文件 | 改动 |
|---|---|
| `deploy/v70_go2_orin/v70_live_nav_fast.py` | 以实机部署版本为底，合入 GitHub 的可移植改动（`v70_pose_features`、默认输出目录）；新增 `--execution-policy {realrobot,fresh_h1}`、`--disable-support-recovery`、`--mirror-consensus {off,consensus,fallback}`（默认 fallback）、`--last-valid-replay-max-repeats`（默认 4）、`--last-valid-replay-max-age`（默认 10 s）；support recovery 在所有模式默认开启；静止规划的拒绝后重采样在 `realrobot` 下所有模式开启；`FreshPlanGate` 保留在新规划启动路径上（同一 sequence 只能启动一次）；修正启动日志 `reference_intent_guard_enabled` 打印的是 `operator_stop_only` 而非真实值的问题 |
| `deploy/v70_go2_orin/run_v70_closed_loop.bash` | 传递策略与 support recovery 参数；`realrobot` 下自动到达 live 启用主动扫描（`V70_ACTIVE_HISTORY_SCAN`）；`V70_SCAN_ONLY=1` 现在同时传入 `--active-history-scan`（公开版缺此参数，scan-only 会在参数校验阶段退出） |
| `deploy/v70_go2_orin/v70_mirror_consensus.py` | 新增：左右镜像规划。原观测、目标与里程计水平镜像后再规划一次，所选动作反射回机体坐标；两个结果都已在各自世界通过全部原有门控，按能量取低者，规则对镜像对称。只在没有路线、视觉确认、示教或操作者方向上下文时运行；视觉方位等字段始终来自真实观测 |
| `robot/run_go2.bash` | 按 `V70_EXECUTION_POLICY` 选择默认值（下表） |
| `robot/offline_plan.py` | 默认启用 support recovery、`adaptive_cem_min_safe=2`、CEM 3 轮、拒绝后重采样和镜像回退；`--no-support-recovery`、`--no-abstention-resample`、`--mirror-consensus off|consensus` 用于对照 |
| `tests/robot/*` | 静态合同改为“新规划启动必须过 FreshPlanGate，其余启动点在 fresh_h1 下首先返回”；启动器测试覆盖两种策略；新增 realrobot 重放上限的运行时测试与镜像规划单元测试 |

### 默认值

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

均可用同名环境变量单独覆盖。

### 起步转向辅助（实验）

在人工停止的 `realrobot` 模式下，可通过 `V70_STARTUP_ALIGNMENT=1` 启用
`--startup-alignment`。该开关独立于 `V70_MIRROR_CONSENSUS`，默认关闭。
自动到达、`fresh_h1`、运动中预规划和带有示教或操作员方向的任务沿用原策略。

当第一帧历史不足以可靠估计方向时，执行层用 DINO 比较目标图中央区域和当前画面，
同时检查水平镜像。目标明显偏向一边、两组匹配一致，且模型已经接受前进动作时，
才允许加大转向。模型明确指向另一侧、原视觉已有可靠结论或帧间方向有冲突时跳过。
该方法假设目标主体在目标图中央附近，重复纹理、强曝光变化和偏心构图可能造成误判。

每次修正只下发一段弧线，指令转角上限为 0.27 rad（约 15.5°）。首次修正后
等待新的静止观测，下一次规划需重新匹配，且受首帧方位和当前里程计的剩余角度约束。
最多修正两次。修正动作不进入重放缓存，原 H2 不接续。原有的规划拒绝、动作准入、
安全桥和停止方式保持不变。启用时每次符合条件的规划会额外计算一批四张图的 DINO 特征。

在计划摘要中查看 `autonomous_visual_turn_override.source`，值为 `startup_alignment`
且 `active` 为真时表示采用了起步修正。`startup_alignment` 子字段记录原图和镜像的
匹配质量。该功能尚未在移动实机上验证。

## 使用

```bash
# 推荐：未标定单目标，人工停止
export V70_OPERATOR_POSTURE=standing
export V70_OPERATOR_STOP_ONLY=1
export V70_OPERATOR_STOP_ACK=I_WILL_STOP_THE_ROBOT_MANUALLY
bash robot/run_go2.bash live /path/goal.json

# 对照：公开 fresh-H1 策略
V70_EXECUTION_POLICY=fresh_h1 bash robot/run_go2.bash live /path/goal.json

# 放宽重放（对照）；V70_AGGRESSIVE_NAV=0 可单独对照保守模式
V70_LAST_VALID_REPLAY_MAX_REPEATS=12 V70_LAST_VALID_REPLAY_MAX_AGE_S=30 \
  bash robot/run_go2.bash live /path/goal.json

# 每次都做镜像规划（规划耗时约 2 倍）或关闭镜像
V70_MIRROR_CONSENSUS=consensus bash robot/run_go2.bash live /path/goal.json
V70_MIRROR_CONSENSUS=off bash robot/run_go2.bash live /path/goal.json
```

TensorRT 引擎需在目标 Orin 上用 `robot/export_tensorrt_onnx.py` 与 `robot/build_tensorrt.py` 生成到
`runtime/tensorrt/manifest.json`；缺失或 SHA 不符时规划器打印 `TensorRT LTWM unavailable; using PyTorch` 并继续。
重放用于在下一规划尚未完成时衔接动作，推理越慢越依赖重放，因此 Orin 上应优先构建 TensorRT。

## 边界

- **重放不是当前帧的模型输出。** 它复用最近一次被接受的 H1，默认最多 4 次/10 s；无示教路线方向时横向和偏航被清零，只保留前进。
  安全桥的障碍、超时、STOP/ARM 仍然生效，但重放期间的方向不随当前视觉更新。需要纯模型行为时使用 `fresh_h1`。
- 代码中的路口固定动作覆盖（`outdoor_junction_visual_landmark_forward_then_right`）只在示教路线路口地标重定位时触发，
  GitHub 公开版同样保留；不使用示教路线时不会触发。
- **镜像规划不改变模型本身。** 模型对左右镜像输入的输出不保证对称。镜像回退只在直接规划拒绝时补一次镜像世界的已门控选择；
  `consensus` 让选择规则对镜像对称，但规划耗时约 2 倍，在 Orin 上会增加对重放的依赖，默认不开。镜像结果写入日志的候选池仍是镜像坐标。
- 本分支的组合（实机执行层 + 全模式 support recovery + 镜像回退 + FreshPlanGate）**没有实机运动验证**，不能沿用论文中的实机成功率与时延。
- 测试（模拟 ROS/SDK，不加载权重；覆盖两种策略 × shadow/自动 live/人工 live 的真实 Bash 启动器参数、realrobot 重放上限和镜像规划）：

```bash
python -m pytest -q tests/robot tests/deploy/test_v70_closed_loop_core.py tests/planning/test_safe_bridge_core.py
```
