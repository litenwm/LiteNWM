# Go2 示教长程导航

长程入口以一次完整的示教记录为输入。一个任务包含一张终点图和按行进顺序排列的局部目标。适用于从示教起点附近、相似朝向出发的路线复走。尚未在移动的 Go2 上完成验收。继续使用人工停止。

## 准备路线

在已配置的 LiteNWM 项目根目录执行。输入目录需要有 `frames.jsonl`、`path_frames/` 和 `goal.jpg`。视频帧记录应包含递增的 index、relative_path、sha256 和 pose 中的 x_m、y_m、yaw_rad。输出目录必须是新目录。

```bash
python robot/prepare_long_route.py /path/to/teach_run /path/to/new_route
```

默认按示教行程约每 1 米选取一张局部图。较大的朝向变化会提前取图，末段使用记录中的终点图。可用 `--spacing` 指定米数。若从路线中途开始，使用 `--start-index` 指定起点对应的原始帧编号。将整个输出目录复制到 Orin。不要只复制 route.json，也不要把不同记录的图片混放。路线包只包含所需锚点、终点和里程计，路径相对路线目录解析。预检核对 SHA-256、图像解码、锚点顺序、里程计和 OpenCV SIFT 支持。

## 板端验证

按 [部署说明](README.md) 准备权重、ROS 2、Unitree SDK、传感器、STOP 文件、ARM 目录和网络接口。以下命令从项目根目录运行。将 ROUTE 改为本次实地示教生成的路线文件。先验证不发运动命令的 shadow 模式。

```bash
ROUTE=/path/to/new_route/route.json
V70_LONG_ROUTE=1 python robot/preflight.py --assets --route "$ROUTE" --mode shadow
bash robot/run_long_route.bash shadow "$ROUTE"
```

检查启动日志和输出目录的 live_nav.jsonl、status.json。确认 planning_goal_anchor、planning_goal_frame 和 route_intent_direction 与现场路线一致。影子模式只检查当前观测，不会自行走完路线。若预检失败、起点不符、方向相反或场景中存在风险，保持停止。

## 人工停止模式

在受控场地、操作员能够随时停止、机器狗已稳定站立且上述检查正常时才使用 live。确认能使用原部署的独立停止方式。启动入口保留原有运动联锁，代码不会自动 ARM。

```bash
export V70_OPERATOR_POSTURE=standing
export V70_OPERATOR_STOP_ACK=I_WILL_STOP_THE_ROBOT_MANUALLY
bash robot/run_long_route.bash live "$ROUTE"
```

等节点报告 ready，按 [原有 ARM 和停止流程](README.md#shadow--live--停止) 单独授权。到达终点须由操作员停止。若偏离或失去目标，停止后检查日志再重新定位。不要把偏离保持、规划拒绝、仿真边界或终点分数当作到达停车功能。

```bash
bash deploy/v70_go2_orin/disarm_v70_live.bash
```

## 机制与限制

- 长程入口使用 realrobot、静止重规划、V70_MIRROR_CONSENSUS=consensus 和 V70_STARTUP_ALIGNMENT=1。原短程入口默认值保持不变。可单独用 V70_STARTUP_ALIGNMENT=0 或 V70_MIRROR_CONSENSUS=off 做对照。
- 示教里程计和 SIFT 控制局部目标进度。中间段不采用终点图的转向票。存在明确示教方向或其他方向约束时不运行镜像规划。没有方向上下文时，原图与镜像应用相同的支持恢复和评分条件。
- 每次转入新局部目标时清空旧方向和重放动作。起步辅助只加强已准入的前进动作，要求示教几何、当前局部图像及其镜像方向一致，不覆盖方向矛盾、失配或走廊控制。每段最多两次，第二次须使用新的观测，受里程计剩余转角约束。单次指令上限 0.27 rad。辅助弧线不重放，不接续旧 H2。
- 长程包禁用历史代码里依赖特定帧号的路口动作。偏离超限时保持零速并重新规划。普通规划拒绝仍可能触发原有的同段限次恢复。切换至末段只表示当前规划目标是终点图。
- 复走依赖起始朝向、图像质量和里程计。重复结构、遮挡、长距离漂移或运动延迟都可能导致错配。额外视觉推理和静止重规划的 Orin 时延需在板端测量。
