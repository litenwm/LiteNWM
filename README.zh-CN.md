# LiteNWM

**Efficient Latent World Models for Onboard Visual Navigation in the Wild**

[项目网站](https://litenwm.github.io/) · [论文（v2）](https://arxiv.org/pdf/2610.12368v2) · [预训练模型](https://github.com/litenwm/LiteNWM/releases/tag/v1.0.0) · [English](README.md)

Linkai Liu、Yuntian Zhang、Zhenshan Bing、Chen Chen、Lingjuan Lyu、Shangguang Wang、Mengwei Xu、Dongqi Cai。

南京大学 · 帝国理工学院 · Sony AI · 北京邮电大学。

arXiv 预印本，2026 年 · [第二版](https://arxiv.org/abs/2610.12368v2)。

LiteNWM 是一种面向图像目标视觉导航的潜在世界模型。系统对冻结导航策略提出的候选轨迹预测未来视觉特征，并据此评估轨迹，无需生成未来 RGB 视频。共享的 DINOv3 图像编码、轻量级视觉适配器以及四个未来时间步的联合预测减少了候选轨迹之间的重复计算。学习得到的评分器将候选轨迹与参考轨迹进行比较，再结合接受门控与可选的交叉熵方法（CEM）优化完成规划。

## 仓库内容

- **CPU 运行示例与测试：** 使用合成输入和随机初始化的小型模型检查推理流程；执行状态机测试无需下载权重、安装 ROS 或连接机器人。
- **预训练模型离线推理：** 对准备好的视觉特征与动作候选进行评分，或使用历史 RGB 图像、目标图像和对齐位姿运行完整的 NoMaD/LiteNWM 规划流程。
- **Unitree Go2 EDU / Jetson Orin 部署：** 提供资产安装、环境检查、ROS/SDK 接口、影子模式、显式运动使能、停止控制与可选的设备端 TensorRT 构建。

发布的预训练模型在 RECON、SCAND 和 SACSoN 三个数据集上训练。完整规划流程由三组世界模型与轨迹评分器构成集成，并使用匹配的选择及校准文件；轻量级离线示例仅运行其中一组模型。模型标识、文件哈希与研究入口见[模型与配置说明](docs/LATEST_VERSION.md)。

**部署验证范围：** 公开的 Go2 实现对每个新接受的规划最多执行一次首段动作，后续运动需要新的规划。该实现已通过离线与模拟执行检查，尚未重新开展实机导航试验。项目网站的导航结果与板端时延来自论文所述实验；具体配置差异见[论文与发布对应说明](docs/PAPER_RELEASE_MAP.md)。

## 快速开始

需要 Python 3.10 或更高版本。在仓库根目录执行：

```bash
git clone https://github.com/litenwm/LiteNWM.git
cd LiteNWM
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[dev]'
python examples/run_pipeline.py --demo --output outputs/demo.json
python robot/smoke_test.py
```

Windows PowerShell 使用 `.venv\Scripts\Activate.ps1` 激活虚拟环境。CUDA 环境需安装匹配的 PyTorch；Jetson 应遵循设备专用部署说明，并保留适配设备的 PyTorch/torchvision 安装。

演示使用随机初始化的小型网络和合成输入，用于检查程序执行，不能用于衡量训练效果或导航性能。执行测试检查首段动作跟踪与新规划门控，无需加载 ROS 或运动 SDK。

## 预训练模型与离线推理

Git 仓库不包含模型权重或原始图像数据。从 [v1.0.0 Release](https://github.com/litenwm/LiteNWM/releases/tag/v1.0.0) 下载 `litenwm_go2_assets.tar` 和 `asset_release.json`，核对 SHA-256 后执行：

```bash
python robot/install_assets.py --archive /absolute/path/litenwm_go2_assets.tar
python robot/preflight.py --assets
```

安装程序依据 [robot/assets_manifest.json](robot/assets_manifest.json) 校验 34 个固定运行资产并写入本地路径配置。资产包括视觉适配器、三组世界模型与评分器、选择模型、校准文件、DINOv3 与 NoMaD 预训练资产，以及必要的外部 Python 依赖子集。项目材料和上游材料的许可范围见[第三方声明](THIRD_PARTY_NOTICES.md)。

对已保存的 RGB 图像运行完整规划时，先按[部署说明](robot/README.md)安装运行依赖，准备按时间排序的四帧历史图像、目标图像及对齐位姿：

```bash
python robot/offline_plan.py --history h0.jpg h1.jpg h2.jpg h3.jpg \
  --goal goal.jpg --poses poses.json --device cpu --cem-iterations 1 \
  --output outputs/robot_plan.json
```

该入口只进行离线规划，不发送运动命令。若输入已经是视觉特征和动作候选，可按[离线运行说明](docs/RUNNING.md)使用 `examples/run_pipeline.py`；该简化入口仅执行单组模型评分，不运行完整的选择与 CEM 流程。

数据处理、图像编码与分析所需的可选依赖：

```bash
python -m pip install -e '.[encoder,data,analysis,dev]'
```

其他基线方法的依赖见 [EXTERNAL_DEPENDENCIES.md](EXTERNAL_DEPENDENCIES.md)。

## Go2 部署

参考平台为 Unitree Go2 EDU、Jetson Orin、Ubuntu 22.04、ROS 2 Humble 与 Python 3.10。完成设备依赖、相机、里程计、点云和网络配置，按[拍摄指南与实拍示例](robot/GOAL_IMAGES.md)准备目标图像并通过预检后，先运行影子模式：

```bash
bash robot/run_go2.bash shadow /absolute/path/goal.json
```

环境设置、目标标定、实时启动、显式运动使能与停止步骤见[完整部署指南](robot/README.md)。启动脚本不会自动使能运动，实机运行应保留物理停止手段。[部署优化说明](robot/OPTIMIZATIONS.md)介绍模型常驻、特征缓存、条件 CEM 和可选 TensorRT；[离线就绪说明](robot/OFFLINE_READINESS.md)列出模拟检查与硬件验证的区别。

## 验证与复现

```bash
python tools/release/verify_repository.py
python -m pytest -q tests/robot tests/planning/test_safe_bridge_core.py \
  tests/recon_latents/test_ltwm_horizon.py \
  tests/scoring/test_trajectory_quality_scorer_v2.py \
  tests/planning/test_trajectory_constraints.py
```

发布验证记录包含 53 项通过的测试，以及使用预训练模型在 CPU 上完成的合成 RGB 输入规划。这些检查验证软件执行；导航性能、Jetson 兼容性和机器人通信需要在相应环境中验证，详见[验证记录](docs/VALIDATION.md)。

完整复现论文表格还需要原始数据、匹配的三数据集划分锁、候选轨迹池、评估文件与实验配置，运行资产包并未包含全部材料。请结合[论文与发布对应说明](docs/PAPER_RELEASE_MAP.md)选择复现入口。

## 目录说明

| 路径 | 内容 |
| --- | --- |
| `src/recon_latents/` | 视觉适配器、潜在世界模型、损失与数据接口 |
| `src/scoring/`, `src/planning/` | 轨迹评分、校准、选择、CEM 与约束 |
| `examples/` | 无权重演示与预处理输入评分 |
| `robot/`, `deploy/` | 公开部署工具与实现 |
| `tools/`, `configs/` | 数据处理、训练、评估与研究配置 |
| `tests/` | 单元测试与协议检查 |
| `data/`, `data_splits/` | 数据划分及来源信息，不含原始图像数据 |
| `docs/`, `manifests/` | 运行说明、实验协议及文件与模型哈希 |

研究脚本保留原始文件名和实验记录，部分需要外部资产及路径配置。`pipeline_contract.json` 记录早期的双数据集实验协议；发布的三数据集模型应使用[模型与配置说明](docs/LATEST_VERSION.md)及匹配的资产清单。

## 引用

```bibtex
@misc{liu2026litenwm,
  title={LiteNWM: Efficient Latent World Models for Onboard Visual Navigation in the Wild},
  author={Linkai Liu and Yuntian Zhang and Zhenshan Bing and Chen Chen and Lingjuan Lyu and Shangguang Wang and Mengwei Xu and Dongqi Cai},
  year={2026},
  eprint={2610.12368},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2610.12368v2}
}
```

## 使用许可

除另有说明的第三方材料外，项目原创代码、文档及明确纳入许可范围的项目训练权重采用 **CC BY-NC 4.0（署名—非商业性）**。非商业用途的分享和修改须保留适当署名、许可说明并注明修改；商业用途须另行取得相关权利人的许可。完整条款见 [LICENSE.md](LICENSE.md)。

上游代码、预训练模型、数据集、论文和独立项目网站保留各自适用条款，具体范围见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。上述引用请求不增加标准许可之外的限制。
