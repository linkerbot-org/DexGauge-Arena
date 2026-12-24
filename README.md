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
  <b>English</b> | <a href="README.zh-CN.md">简体中文</a>
</p>

**DexGauge-Arena** connects [LinkerBot DexGauge][benchmark] to [NVIDIA Isaac Lab-Arena][upstream] through the `isaaclab_arena.plugins` entry point. It registers three tabletop environments for the ROKAE AR5-08 with LinkerHand O6, L20, and O30 hands with simulated fingertip tactile sensing, alongside an upstream Newton VBD elastomer tactile solver and verification suite.

Use the [main DexGauge repository][benchmark] for the seven benchmark tasks, policy baselines and [leaderboard][leaderboard] submissions.

## Highlights

- **Pure Upstream Newton VBD Elastomer Tactile (`sigma = 0`)**:
  - Runs on unmodified upstream `newton.solvers.SolverVBD(..., rigid_compliant_alm=True)` and `newton.CollisionPipeline` (no custom Newton fork required).
  - Computes Smith et al. (2018) Stable Neo-Hookean elastic reaction forces directly on inner rigid PCB backing nodes and projects them via force-conserving partition-of-unity bilinear binning onto `(10x4)` (O6) / `(12x6)` (L20) taxel electrode arrays.
  - Verified on RTX 5080 (`scripts/verify_vbd_tactile_arena.py`):
    - **O6 5-finger elastomer pads (`10x4`)**: `0` idle drift, `0` inter-finger crosstalk, `0` unload residual, `0.073 mm` Center-of-Pressure spatial localization error under a `4.0 mm` off-center indenter shift, and monotonic Gent Shore-A stiffness (`Shore 20A: 14.80 N < Shore 40A: 18.82 N`).
    - **L20 5-finger high-resolution meshes (`10,000` vertices, `43,200` tetrahedra)**: `7.00 ms/substep`, `0` idle drift / `0` crosstalk, `min_tet_jacobian = 0.4269 > 0`.
- **Three Registered Dexterous Embodiments (`isaaclab_arena.plugins`)**:
  - `vtla_ar508_o6_tabletop`: AR5-08 right arm (7-DoF) + O6 dexterous hand (6 active DoFs, passive mimic followers) with `10x4` tactile arrays.
  - `vtla_ar508_l20_tabletop`: AR5-08 bimanual arms + L20 dexterous hands (**46 active DoFs** bimanual / 23-DoF right-arm mode, 10 distal fingertips) with `12x6` VBD elastomer meshes; verified on RTX 5080 (`num_envs=2`, 46/46 active joints matched, 10/10 distal bodies matched, all finite).
  - `vtla_ar508_o30_tabletop`: AR5-08 bimanual arms + O30 direct-drive dexterous hands (**54 active DoFs** bimanual / 27-DoF right-arm mode, 0 mimic followers, 10 distal fingertips) with bilateral `2x5x10x7` simulated tactile arrays (`ar508_o30_bimanual.v1`); verified on RTX 5080.
- **Automatic Public Asset Fetching (`UsdSource` + SHA-256)**:
  - All self-contained public robot USDs (`ar508_o6_right_rl.usd`, `ar508_l20_bimanual.usdc`, `ar508_o30_bimanual.usdc`), L20 10-finger VBD tetrahedral meshes (`l20_vbd_10fingers_medium.npz`), and tabletop grasp parts (`mimic-o6-tennis-ball`, `evolabs-screw-jar-80`, `evolabs-snack-box-213`) are hosted in [DexGaugeAsset][assets]. The [asset manifest](assets/public_assets.lock.json) pins the revision and SHA-256 digest for each file. The [asset loader](src/vtla_bench_arena/remote_assets.py) downloads missing files on demand and verifies their contents.
- **Tactile Domain Randomization & Replay**:
  - Includes `TactileResponseVariation` for per-environment tactile sensitivity, taxel dropout, noise, and baseline drift randomization compatible with `RecordedVariationReplay`.

## Public Training Dataset (1,050 Episodes · S1–S7 · L20 / O6 / O30)

[DexGaugeDataset on Hugging Face][dataset] (and its [ModelScope mirror][modelscope]) provides expert demonstrations with synchronized RGB, proprioception, actions, stage annotations and tactile arrays across LinkerHand L20 (`46-DoF`), LinkerHand O6 (`26-DoF`), and LinkerHand O30 (`54-DoF`).

| Task | Slug | AR5-08 + L20 (root) | AR5-08 + O6 (`o6/`) | AR5-08 + O30 (`o30/`) | Description |
|---|---|---:|---:|---:|---|
| `S1` | `s1_grasp_slip_recovery` | 50 eps (2.94 GB) | 50 eps (2.49 GB) | 50 eps (6.15 GB) | Slip Recovery Under Load Shock |
| `S2` | `s2_inhand_reorient` | 50 eps (3.52 GB) | 50 eps (2.94 GB) | 50 eps (6.53 GB) | Palm-Down In-Hand Reorientation |
| `S3` | `s3_blind_insertion` | 50 eps (4.00 GB) | 50 eps (3.24 GB) | 50 eps (8.87 GB) | Blackout Peg-in-Hole Insertion |
| `S4` | `s4_bimanual_screw` | 50 eps (9.05 GB) | 50 eps (6.28 GB) | 50 eps (11.17 GB) | Bimanual Screw-Top Lid Unscrewing |
| `S5` | `s5_tactile_handover` | 50 eps (6.60 GB) | 50 eps (5.42 GB) | 50 eps (10.19 GB) | Bimanual Tactile Object Handover |
| `S6` | `s6_vbd_cup_stack` | 50 eps (4.78 GB) | 50 eps (2.04 GB) | 50 eps (7.84 GB) | Deformable Craft Cup Nesting |
| `S7` | `s7_vbd_blind_ball_grasp` | 50 eps (3.00 GB) | 50 eps (1.23 GB) | 50 eps (4.68 GB) | Blind Deformable Ball Grasp |
| **Total** | **7 tasks** | **350 eps (33.90 GB)** | **350 eps (23.64 GB)** | **350 eps (55.43 GB)** | **1,050 episodes (112.97 GB total)** |

```bash
# Download from Hugging Face
hf download luban-arena/DexGaugeDataset --repo-type dataset --local-dir ./DexGaugeDataset

# Or download from ModelScope
modelscope download luban-arena/DexGaugeDataset --repo-type dataset --local-dir ./DexGaugeDataset
```

## Quickstart

### 1. Clone and Build

```bash
git clone --recursive https://github.com/linkerbot-org/DexGauge-Arena.git
cd DexGauge-Arena
docker build -f docker/Dockerfile -t dexgauge-arena:v0.4.0 .
```

### 2. Run a Zero-Action Rollout via Isaac Lab-Arena

The environment IDs keep their `vtla_` prefix so existing rollout commands continue to work.

```bash
# Single-arm AR5-08 + O6 dexterous hand
docker run --rm --gpus all -e ACCEPT_EULA=Y \
  --workdir /opt/arena \
  --entrypoint /workspace/isaaclab/isaaclab.sh \
  dexgauge-arena:v0.4.0 \
  -p isaaclab_arena/evaluation/policy_runner.py \
  --viz none \
  --policy_type zero_action \
  --num_steps 50 \
  vtla_ar508_o6_tabletop

# Bimanual AR5-08 + L20 46-DoF dexterous hands
docker run --rm --gpus all -e ACCEPT_EULA=Y \
  --workdir /opt/arena \
  --entrypoint /workspace/isaaclab/isaaclab.sh \
  dexgauge-arena:v0.4.0 \
  -p isaaclab_arena/evaluation/policy_runner.py \
  --viz none \
  --policy_type zero_action \
  --num_steps 50 \
  vtla_ar508_l20_tabletop

# Bimanual AR5-08 + O30 54-DoF direct-drive dexterous hands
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

### 3. Verify Newton VBD Elastomer Tactile on GPU

```bash
docker run --rm --gpus all -e ACCEPT_EULA=Y \
  --workdir /opt/arena \
  --entrypoint /workspace/isaaclab/isaaclab.sh \
  dexgauge-arena:v0.4.0 \
  -p /workspace/vtla_bench_arena/scripts/verify_vbd_tactile_arena.py \
  --out-json /tmp/vbd_arena_verify.json
```

### 4. Run Offline Unit Tests

```bash
PYTHONPATH=src pytest -q tests/
```

## Citation

If you find **DexGauge-Arena** or **LinkerBot DexGauge** useful in your research, please cite our paper ([arXiv Abstract][paper-abs] · [arXiv PDF][paper]):

**Authors:** Langyong Shi, Pengfei Wang, Runru Zhang, Chengjin Pi, Yulong Zhao, Zhengxu Hou, Shuo Gao, Wenli Li, Lingfei Liao, Qiangang Zhu, Wei Cheng, Chaojie Dong, Xinyi Quan, Zixin Ye, Yongchao Huang, Chunle Gao, Yi He, Yuhang Li, Tongyu Wei, Zhiyu Sun, Huaxia Xia, Xiaoxiao Hu*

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

## License

See [LICENSE](LICENSE) for the Apache 2.0 license.

[paper]: https://arxiv.org/pdf/2612.38303
[paper-abs]: https://arxiv.org/abs/2612.38303?context=cs.RO
[benchmark]: https://github.com/linkerbot-org/DexGauge
[leaderboard]: https://bench.luban.tech
[assets]: https://huggingface.co/datasets/luban-arena/DexGaugeAsset
[dataset]: https://huggingface.co/datasets/luban-arena/DexGaugeDataset
[modelscope]: https://modelscope.cn/datasets/luban-arena/DexGaugeDataset
[upstream]: https://github.com/isaac-sim/IsaacLab-Arena
