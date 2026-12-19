# Go2 目标图拍摄指南 · Goal image guide

**到你希望机器狗停下的位置，朝它抵达时应面向的方向拍一张。** 如果想让它停在桌前，就从桌前的停靠位置拍，别把镜头贴到桌沿。

- **机位**　优先保存 Go2 正常站立时前置相机的原始画面。用手机代拍时，横握手机，把镜头降到前置相机的高度，尽量匹配俯仰角和视野，避免站着俯拍。
- **距离**　让主体清晰可辨，尽量保留完整轮廓、底部接地处和周围环境。主体太小时可在可停靠范围内靠近些，主体出框时后退一点。
- **构图**　单物体尽量放在画面中央附近，留出两侧和前方地面。目标是门口或通道时，让入口和两侧边界同时入镜。
- **画质**　等相机稳定后再取帧。保留横向原画幅，避免数码变焦、二次裁切、镜像、强逆光和遮挡。

### Capturing a goal image

**Take the photo from the intended stopping position, facing the desired final direction.** Prefer a frame from the standing Go2’s front camera. If using a phone, hold it in landscape orientation at the same height and match the camera’s tilt and field of view.

Keep the subject near the center. Get close enough to see it clearly while keeping its outline, the ground and some surroundings in view. For a doorway, include both sides of the opening. Use a sharp, unobstructed frame without digital zoom, cropping or mirroring.

## 实拍示例 · Examples

| 低机位 · Camera height | 环境线索 · Surroundings |
| --- | --- |
| ![橙色座椅](goal-examples/chair.jpg) | ![休息区圆桌](goal-examples/table.jpg) |
| 椅面与支架清晰可辨。 | 圆桌居中，能看到桌脚、地砖和沙发。 |

### 距离对比 · Choosing the distance

| 推荐取景 · Recommended | 偏近 · Too close |
| --- | --- |
| ![户外双桶](goal-examples/bins.jpg) | ![偏近的取景](goal-examples/close.jpg) |
| 桶身完整，地面和两侧环境清楚。 | 桶顶出框，周围可用于定位的细节更少。 |

### 细长物体 · Narrow objects

<img src="goal-examples/hydrant.jpg" alt="草地上的消防栓" width="480">

消防栓虽然较窄，仍能看清轮廓和它在草地上的位置。无需为了填满画面而继续靠近。

## 使用目标图 · Using your image

单目标任务请复制 [goal.example.json](goal.example.json)，将 `goals[0].image` 设为本次目标图的绝对路径。拍摄距离不能替代到达标定，未标定时保持 `arrival_calibrated=false`。示教长程任务请保留[路线包](LONG_ROUTE.md)中的终点图和路径帧。

For a single goal, copy [goal.example.json](goal.example.json) and set `goals[0].image` to the absolute path of your photo. Keep `arrival_calibrated=false` unless arrival detection has been calibrated. For a taught route, keep the goal image and path frames together in the [route package](LONG_ROUTE.md).
