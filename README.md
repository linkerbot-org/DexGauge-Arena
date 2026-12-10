# VTLA-Bench on NVIDIA Isaac Lab-Arena

[![Website](https://img.shields.io/badge/Benchmark-bench.luban.tech-blue)](https://bench.luban.tech)
[![Assets](https://img.shields.io/badge/HuggingFace-luban--arena%2Fvtla--bench--assets-yellow)](https://huggingface.co/datasets/luban-arena/vtla-bench-assets)
[![License](https://img.shields.io/badge/License-Apache--2.0-green)](LICENSE)

**VTLA-Bench** is a vision-tactile-language-action (VTLA) dexterous manipulation benchmark integrated with **NVIDIA Isaac Lab-Arena** (`v0.4.0` / Isaac Sim `6.2.0` / Newton `1.6.1`) via the official external plugin architecture (`isaaclab_arena.plugins`), featuring physically grounded **Newton VBD tetrahedral elastomer tactile sensing** without synthetic 2D Gaussian blur.

## Highlights

- **Pure Upstream Newton VBD Elastomer Tactile (`sigma = 0`)**:
  - Runs on unmodified upstream `newton.solvers.SolverVBD(..., rigid_compliant_alm=True)` and `newton.CollisionPipeline` (no custom Newton fork required).
  - Computes Smith et al. (2018) Stable Neo-Hookean elastic reaction forces directly on inner rigid PCB backing nodes and projects them via force-conserving partition-of-unity bilinear binning onto `(10x4)` (O6) / `(12x6)` (L20) taxel electrode arrays.
  - Verified on RTX 5080 (`scripts/verify_vbd_tactile_arena.py`):
    - **O6 5-finger elastomer pads (`10x4`)**: `0` idle drift, `0` inter-finger crosstalk, `0` unload residual, `0.073 mm` Center-of-Pressure spatial localization error under a `4.0 mm` off-center indenter shift, and monotonic Gent Shore-A stiffness (`Shore 20A: 14.80 N < Shore 40A: 18.82 N`).
    - **L20 5-finger high-resolution meshes (`10,000` vertices, `43,200` tetrahedra)**: `7.00 ms/substep`, `0` idle drift / `0` crosstalk, `min_tet_jacobian = 0.4269 > 0`.
- **Two Registered Dexterous Embodiments (`isaaclab_arena.plugins`)**:
  - `vtla_ar508_o6_tabletop`: AR5-08 right arm (7-DoF) + O6 dexterous hand (6 active DoFs, passive mimic followers) with `10x4` tactile arrays.
  - `vtla_ar508_l20_tabletop`: AR5-08 bimanual arms + L20 dexterous hands (**46 active DoFs** bimanual / 23-DoF right-arm mode, 10 distal fingertips) with `12x6` VBD elastomer meshes; verified on RTX 5080 under Newton 1.6.1 (`num_envs=2`, 46/46 active joints matched, 10/10 distal bodies matched, all finite).
- **Automatic Public Asset Fetching (`UsdSource` + SHA-256)**:
  - All self-contained public robot USDs (`ar508_o6_right_rl.usd`, `ar508_l20_bimanual.usdc`), L20 10-finger VBD tetrahedral meshes (`l20_vbd_10fingers_medium.npz`), and tabletop grasp parts (`mimic-o6-tennis-ball`, `evolabs-screw-jar-80`, `evolabs-snack-box-213`) are hosted on [Hugging Face (`luban-arena/vtla-bench-assets`)](https://huggingface.co/datasets/luban-arena/vtla-bench-assets) and fetched automatically with SHA-256 verification by `VTLAPublicUsdSource`.
- **Tactile Domain Randomization & Replay**:
  - Includes `TactileResponseVariation` for per-environment tactile sensitivity, taxel dropout, noise, and baseline drift randomization compatible with `RecordedVariationReplay`.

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
- **Upstream Framework**: https://github.com/isaac-sim/IsaacLab-Arena

## License

Apache-2.0 — see [LICENSE](LICENSE).
