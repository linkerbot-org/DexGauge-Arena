# LinkerBot DexGauge-Arena

[![arXiv](https://img.shields.io/badge/arXiv-2612.38303-b31b1b.svg)][paper-abs]
[![CI](https://github.com/linkerbot-org/DexGauge-Arena/actions/workflows/ci.yml/badge.svg)](https://github.com/linkerbot-org/DexGauge-Arena/actions/workflows/ci.yml)
[![Benchmark](https://img.shields.io/badge/Benchmark-DexGauge-204E79)][benchmark]
[![Leaderboard](https://img.shields.io/badge/Leaderboard-bench.luban.tech-0f766e)][leaderboard]
[![HF Assets](https://img.shields.io/badge/HF%20Assets-DexGaugeAsset-d97706)][assets]
[![HF Dataset](https://img.shields.io/badge/HF%20Dataset-DexGaugeDataset-f59e0b)][dataset]
[![ModelScope](https://img.shields.io/badge/ModelScope-DexGaugeDataset-6366f1)][modelscope]
[![License](https://img.shields.io/badge/License-Apache--2.0-green)](LICENSE)

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

**DexGauge-Arena** 通过 `isaaclab_arena.plugins` 插件入口将 [LinkerBot DexGauge][benchmark] 接入 [NVIDIA Isaac Lab-Arena][upstream]，提供 ROKAE AR5-08 机械臂搭配灵心巧手 LinkerHand O6 / L20 / O30 的三个桌面灵巧操作环境与仿真触觉观测，并内置基于原生上游 Newton VBD 的硅胶弹性体触觉求解与 GPU 校验套件。

完整的 7 个基准任务（`S1`–`S7`）、基线策略训练代码与线上盲测榜单提交请参阅 [DexGauge 主仓库][benchmark] 与 [在线榜单][leaderboard]。

## 核心特性

- **纯标准上游 Newton VBD 硅胶弹性体触觉引擎（`sigma = 0`）**：
  - 直接运行于未修改的上游 `newton.solvers.SolverVBD(..., rigid_compliant_alm=True)` 与 `newton.CollisionPipeline`（无需自定义 Newton 分支）。
  - 在指尖内侧刚性 PCB 背板节点上直接计算 Smith et al. (2018) Stable Neo-Hookean 弹性反力，并通过力守恒双线性分箱投影到 `(10x4)`（O6）/ `(12x6)`（L20）电极阵列。
  - RTX 5080 实机校验（`scripts/verify_vbd_tactile_arena.py`）：
    - **O6 五指硅胶垫（`10x4`）**：`0` 空载零漂、`0` 指间串扰、`0` 卸载残余，`4.0 mm` 偏心压头位移下压力中心（CoP）定位误差 `0.073 mm`，邵氏硬度响应严格单调（`Shore 20A: 14.80 N < Shore 40A: 18.82 N`）。
    - **L20 五指高精四面体网格（`10,000` 顶点、`43,200` 四面体）**：`7.00 ms/substep`，`0` 零漂 / `0` 串扰，`min_tet_jacobian = 0.4269 > 0`。
- **三种灵巧手构型注册（`isaaclab_arena.plugins`）**：
  - `vtla_ar508_o6_tabletop`：AR5-08 右臂（7-DoF）+ O6 灵巧手（6 主动自由度 + 被动连杆耦合）与 `10x4` 指尖触觉阵列。
  - `vtla_ar508_l20_tabletop`：AR5-08 双臂 + L20 灵巧手（双臂 **46 主动自由度** / 单右臂 23 自由度，10 个远端指尖刚体）与 `12x6` 指尖触觉阵列；已在 RTX 5080 实测通过。
  - `vtla_ar508_o30_tabletop`：AR5-08 双臂 + O30 全直驱灵巧手（双臂 **54 主动自由度** / 单右臂 27 自由度，0 被动耦合关节，10 个远端指尖刚体）与双侧 `2x5x10x7` 仿真触觉阵列（`ar508_o30_bimanual.v1`）；已在 RTX 5080 实测通过。
- **公开资产按需拉取与 SHA-256 完整性校验（`UsdSource`）**：
  - 自包含机器人 USD（`ar508_o6_right_rl.usd`、`ar508_l20_bimanual.usdc`、`ar508_o30_bimanual.usdc`）、L20 十指 VBD 四面体网格（`l20_vbd_10fingers_medium.npz`）及桌面抓取物体均托管于 [DexGaugeAsset][assets]，由 [assets/public_assets.lock.json](assets/public_assets.lock.json) 锁定 commit 版本与 SHA-256 摘要，首次运行时自动按需下载并校验。
- **触觉域随机化与回放（Variation & Replay）**：
  - 内置 `TactileResponseVariation`，支持按环境随机化触觉增益、坏点率、高斯噪声与基线零漂，兼容 Arena `RecordedVariationReplay`。

## 公开专家训练数据集（1,050 条轨迹 · S1–S7 · L20 / O6 / O30）

[Hugging Face 上的 DexGaugeDataset][dataset]（及 [魔搭 ModelScope 镜像][modelscope]）提供涵盖 LinkerHand L20（`46-DoF`）、O6（`26-DoF`）与 O30（`54-DoF`）三种手型的同步多视角 RGB、本体关节状态、动作指令、阶段标注与指尖触觉阵列专家演示数据：

| 任务 | 标识 | AR5-08 + L20（根目录） | AR5-08 + O6（`o6/`） | AR5-08 + O30（`o30/`） | 任务说明 |
|---|---|---:|---:|---:|---|
| `S1` | `s1_grasp_slip_recovery` | 50 eps (2.94 GB) | 50 eps (2.49 GB) | 50 eps (6.15 GB) | 负载冲击下防滑恢复抓取 |
| `S2` | `s2_inhand_reorient` | 50 eps (3.52 GB) | 50 eps (2.94 GB) | 50 eps (6.53 GB) | 掌心朝下手内重定向 |
| `S3` | `s3_blind_insertion` | 50 eps (4.00 GB) | 50 eps (3.24 GB) | 50 eps (8.87 GB) | 视觉遮挡盲态孔轴装配 |
| `S4` | `s4_bimanual_screw` | 50 eps (9.05 GB) | 50 eps (6.28 GB) | 50 eps (11.17 GB) | 双臂协同旋拧瓶盖 |
| `S5` | `s5_tactile_handover` | 50 eps (6.60 GB) | 50 eps (5.42 GB) | 50 eps (10.19 GB) | 双臂触觉引导物体交接 |
| `S6` | `s6_vbd_cup_stack` | 50 eps (4.78 GB) | 50 eps (2.04 GB) | 50 eps (7.84 GB) | 柔性纸杯无损套叠 |
| `S7` | `s7_vbd_blind_ball_grasp` | 50 eps (3.00 GB) | 50 eps (1.23 GB) | 50 eps (4.68 GB) | 盲态柔性小球抓取 |
| **合计** | **7 个任务** | **350 eps (33.90 GB)** | **350 eps (23.64 GB)** | **350 eps (55.43 GB)** | **共 1,050 条轨迹（112.97 GB）** |

```bash
# 从 Hugging Face 下载
hf download luban-arena/DexGaugeDataset --repo-type dataset --local-dir ./DexGaugeDataset

# 或从魔搭 ModelScope 下载
modelscope download luban-arena/DexGaugeDataset --repo-type dataset --local-dir ./DexGaugeDataset
```

## 快速开始

### 1. 克隆仓库并构建镜像

```bash
git clone --recursive https://github.com/linkerbot-org/DexGauge-Arena.git
cd DexGauge-Arena
docker build -f docker/Dockerfile -t dexgauge-arena:v0.4.0 .
```

### 2. 通过 Isaac Lab-Arena 运行 Zero-Action Rollout

环境 ID 保留 `vtla_` 前缀以兼容既有评测脚本：

```bash
# 单右臂 AR5-08 + O6 灵巧手
docker run --rm --gpus all -e ACCEPT_EULA=Y \
  --workdir /opt/arena \
  --entrypoint /workspace/isaaclab/isaaclab.sh \
  dexgauge-arena:v0.4.0 \
  -p isaaclab_arena/evaluation/policy_runner.py \
  --viz none \
  --policy_type zero_action \
  --num_steps 50 \
  vtla_ar508_o6_tabletop

# 双臂 AR5-08 + L20 46-DoF 灵巧手
docker run --rm --gpus all -e ACCEPT_EULA=Y \
  --workdir /opt/arena \
  --entrypoint /workspace/isaaclab/isaaclab.sh \
  dexgauge-arena:v0.4.0 \
  -p isaaclab_arena/evaluation/policy_runner.py \
  --viz none \
  --policy_type zero_action \
  --num_steps 50 \
  vtla_ar508_l20_tabletop

# 双臂 AR5-08 + O30 54-DoF 全直驱灵巧手
docker run --rm --gpus all -e ACCEPT_EULA=Y \
  --workdir /opt/arena \
  --entrypoint /workspace/isaaclab/isaaclab.sh \
  dexgauge-arena:v0.4.0 \
  -p isaaclab_arena/evaluation/policy_runner.py \
  --viz none \
  --policy_type zero_action \
  --num_steps 50 \
  vtla_ar508_o30_tabletop
```

### 3. 在 GPU 上验证 Newton VBD 硅胶触觉求解器

```bash
docker run --rm --gpus all -e ACCEPT_EULA=Y \
  --workdir /opt/arena \
  --entrypoint /workspace/isaaclab/isaaclab.sh \
  dexgauge-arena:v0.4.0 \
  -p /workspace/vtla_bench_arena/scripts/verify_vbd_tactile_arena.py \
  --out-json /tmp/vbd_arena_verify.json
```

### 4. 运行离线单元测试

```bash
PYTHONPATH=src pytest -q tests/
```

## 引用方式

如果 **DexGauge-Arena** 或 **LinkerBot DexGauge** 对你的研究有所帮助，欢迎引用我们的论文（[arXiv 摘要页][paper-abs] · [arXiv PDF][paper]）：

**作者：** Langyong Shi, Pengfei Wang, Runru Zhang, Chengjin Pi, Yulong Zhao, Zhengxu Hou, Shuo Gao, Wenli Li, Lingfei Liao, Qiangang Zhu, Wei Cheng, Chaojie Dong, Xinyi Quan, Zixin Ye, Yongchao Huang, Chunle Gao, Yi He, Yuhang Li, Tongyu Wei, Zhiyu Sun, Huaxia Xia, Xiaoxiao Hu*

```bibtex
@misc{shi2026dexgauge,
  title         = {DexGauge: Benchmarking Dexterous Manipulation Beyond Task Success},
  author        = {Shi, Langyong and Wang, Pengfei and Zhang, Runru and Pi, Chengjin and Zhao, Yulong and Hou, Zhengxu and Gao, Shuo and Li, Wenli and Liao, Lingfei and Zhu, Qiangang and Cheng, Wei and Dong, Chaojie and Quan, Xinyi and Ye, Zixin and Huang, Yongchao and Gao, Chunle and He, Yi and Li, Yuhang and Wei, Tongyu and Sun, Zhiyu and Xia, Huaxia and Hu, Xiaoxiao},
  year          = {2026},
  eprint        = {2612.38303},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.38303}
}
```

## 开源协议

本项目采用 [Apache License 2.0](LICENSE) 开源协议。

[paper]: https://arxiv.org/pdf/2612.38303
[paper-abs]: https://arxiv.org/abs/2612.38303?context=cs.RO
[benchmark]: https://github.com/linkerbot-org/DexGauge
[leaderboard]: https://bench.luban.tech
[assets]: https://huggingface.co/datasets/luban-arena/DexGaugeAsset
[dataset]: https://huggingface.co/datasets/luban-arena/DexGaugeDataset
[modelscope]: https://modelscope.cn/datasets/luban-arena/DexGaugeDataset
[upstream]: https://github.com/isaac-sim/IsaacLab-Arena
