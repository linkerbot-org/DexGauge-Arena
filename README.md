# VTLA-Bench on NVIDIA Isaac Lab-Arena

[![Website](https://img.shields.io/badge/Benchmark-bench.luban.tech-blue)](https://bench.luban.tech)
[![Assets](https://img.shields.io/badge/HF%20Assets-luban--arena%2Fvtla--bench--assets-yellow)](https://huggingface.co/datasets/luban-arena/vtla-bench-assets)
[![HF Dataset](https://img.shields.io/badge/HF%20Dataset-luban--arena%2Fvtla--bench--dataset-orange)](https://huggingface.co/datasets/luban-arena/vtla-bench-dataset)
[![ModelScope](https://img.shields.io/badge/ModelScope-luban--arena%2Fvtla--bench--dataset-purple)](https://modelscope.cn/datasets/luban-arena/vtla-bench-dataset/)
[![License](https://img.shields.io/badge/License-Apache--2.0-green)](LICENSE)

**VTLA-Bench** is a vision-tactile-language-action (VTLA) dexterous manipulation benchmark integrated with **NVIDIA Isaac Lab-Arena** via the official external plugin architecture (`isaaclab_arena.plugins`), featuring physically grounded **Newton VBD tetrahedral elastomer tactile sensing** without synthetic 2D Gaussian blur.

## Highlights

- **Pure Upstream Newton VBD Elastomer Tactile (`sigma = 0`)**:
  - Runs on unmodified upstream `newton.solvers.SolverVBD(..., rigid_compliant_alm=True)` and `newton.CollisionPipeline` (no custom Newton fork required).
  - Computes Smith et al. (2018) Stable Neo-Hookean elastic reaction forces directly on inner rigid PCB backing nodes and projects them via force-conserving partition-of-unity bilinear binning onto `(10x4)` (O6) / `(12x6)` (L20) taxel electrode arrays.
  - Verified on RTX 5080 (`scripts/verify_vbd_tactile_arena.py`):
    - **O6 5-finger elastomer pads (`10x4`)**: `0` idle drift, `0` inter-finger crosstalk, `0` unload residual, `0.073 mm` Center-of-Pressure spatial localization error under a `4.0 mm` off-center indenter shift, and monotonic Gent Shore-A stiffness (`Shore 20A: 14.80 N < Shore 40A: 18.82 N`).
    - **L20 5-finger high-resolution meshes (`10,000` vertices, `43,200` tetrahedra)**: `7.00 ms/substep`, `0` idle drift / `0` crosstalk, `min_tet_jacobian = 0.4269 > 0`.
- **Two Registered Dexterous Embodiments (`isaaclab_arena.plugins`)**:
  - `vtla_ar508_o6_tabletop`: AR5-08 right arm (7-DoF) + O6 dexterous hand (6 active DoFs, passive mimic followers) with `10x4` tactile arrays.
  - `vtla_ar508_l20_tabletop`: AR5-08 bimanual arms + L20 dexterous hands (**46 active DoFs** bimanual / 23-DoF right-arm mode, 10 distal fingertips) with `12x6` VBD elastomer meshes; verified on RTX 5080 (`num_envs=2`, 46/46 active joints matched, 10/10 distal bodies matched, all finite).
- **Automatic Public Asset Fetching (`UsdSource` + SHA-256)**:
  - All self-contained public robot USDs (`ar508_o6_right_rl.usd`, `ar508_l20_bimanual.usdc`), L20 10-finger VBD tetrahedral meshes (`l20_vbd_10fingers_medium.npz`), and tabletop grasp parts (`mimic-o6-tennis-ball`, `evolabs-screw-jar-80`, `evolabs-snack-box-213`) are pinned on [Hugging Face (`luban-arena/vtla-bench-assets`)](https://huggingface.co/datasets/luban-arena/vtla-bench-assets) at revision `cf2f65e907c5a5a0c195d657ce5020669d1086ee` and fetched automatically with SHA-256 verification by `VTLAPublicUsdSource`.
- **Tactile Domain Randomization & Replay**:
  - Includes `TactileResponseVariation` for per-environment tactile sensitivity, taxel dropout, noise, and baseline drift randomization compatible with `RecordedVariationReplay`.

## Public Training Dataset (700 Episodes · S1–S7)

Expert demonstrations with synchronized RGB, proprioception, actions, stage annotations, and tactile arrays are publicly hosted on both **Hugging Face** and **ModelScope** (mirror for fast downloads in mainland China):

- **Hugging Face**: https://huggingface.co/datasets/luban-arena/vtla-bench-dataset
- **ModelScope**: https://modelscope.cn/datasets/luban-arena/vtla-bench-dataset/

| Task | Slug | AR5-08 + L20 (root) | AR5-08 + O6 (`o6/`) | Description |
|---|---|---:|---:|---|
| `S1` | `s1_grasp_slip_recovery` | 50 eps (2.94 GB) | 50 eps (2.49 GB) | Slip Recovery Under Load Shock |
| `S2` | `s2_inhand_reorient` | 50 eps (3.52 GB) | 50 eps (2.94 GB) | Palm-Down In-Hand Reorientation |
| `S3` | `s3_blind_insertion` | 50 eps (4.00 GB) | 50 eps (3.24 GB) | Blackout Peg-in-Hole Insertion |
| `S4` | `s4_bimanual_screw` | 50 eps (9.05 GB) | 50 eps (6.28 GB) | Bimanual Screw-Top Lid Unscrewing |
| `S5` | `s5_tactile_handover` | 50 eps (6.60 GB) | 50 eps (5.42 GB) | Bimanual Tactile Object Handover |
| `S6` | `s6_vbd_cup_stack` | 50 eps (4.78 GB) | 50 eps (2.04 GB) | Deformable Craft Cup Nesting |
| `S7` | `s7_vbd_blind_ball_grasp` | 50 eps (3.00 GB) | 50 eps (1.23 GB) | Blind Deformable Ball Grasp |
| **Total** | **7 tasks** | **350 eps (33.90 GB)** | **350 eps (23.64 GB)** | **700 episodes (57.54 GB total)** |

```bash
# Download from Hugging Face
huggingface-cli download --repo-type dataset luban-arena/vtla-bench-dataset --local-dir ./vtla-bench-dataset

# Or download from ModelScope
modelscope download --dataset luban-arena/vtla-bench-dataset --local_dir ./vtla-bench-dataset
```

## Quickstart

### 1. Clone and Build

```bash
git clone --recursive https://github.com/luban-arena/vtla-bench-arena.git
cd vtla-bench-arena
docker build -f docker/Dockerfile -t vtla-bench-arena:v0.4.0 .
```

### 2. Run a Zero-Action Rollout via Isaac Lab-Arena

```bash
# Single-arm AR5-08 + O6 dexterous hand
docker run --rm --gpus all -e ACCEPT_EULA=Y \
  --workdir /opt/arena \
  --entrypoint /workspace/isaaclab/isaaclab.sh \
  vtla-bench-arena:v0.4.0 \
  -p isaaclab_arena/evaluation/policy_runner.py \
  --viz none \
  --policy_type zero_action \
  --num_steps 50 \
  vtla_ar508_o6_tabletop

# Bimanual AR5-08 + L20 46-DoF dexterous hands
docker run --rm --gpus all -e ACCEPT_EULA=Y \
  --workdir /opt/arena \
  --entrypoint /workspace/isaaclab/isaaclab.sh \
  vtla-bench-arena:v0.4.0 \
  -p isaaclab_arena/evaluation/policy_runner.py \
  --viz none \
  --policy_type zero_action \
  --num_steps 50 \
  vtla_ar508_l20_tabletop
```

### 3. Verify Newton VBD Elastomer Tactile on GPU

```bash
docker run --rm --gpus all \
  vtla-bench-arena:v0.4.0 \
  python /workspace/vtla_bench_arena/scripts/verify_vbd_tactile_arena.py \
  --out-json /tmp/vbd_arena_verify.json
```

### 4. Run Offline Unit Tests

```bash
PYTHONPATH=src pytest -q tests/
```

## Links

- **Benchmark & Leaderboard**: https://bench.luban.tech
- **Public Simulation Assets**: https://huggingface.co/datasets/luban-arena/vtla-bench-assets
- **Public Training Dataset (HF)**: https://huggingface.co/datasets/luban-arena/vtla-bench-dataset
- **Public Training Dataset (ModelScope)**: https://modelscope.cn/datasets/luban-arena/vtla-bench-dataset/
- **Upstream Framework**: https://github.com/isaac-sim/IsaacLab-Arena

## License

Apache-2.0 — see [LICENSE](LICENSE).
