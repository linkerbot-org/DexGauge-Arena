# VTLA-Bench on NVIDIA Isaac Lab-Arena

[![Website](https://img.shields.io/badge/Benchmark-bench.luban.tech-blue)](https://bench.luban.tech)
[![Assets](https://img.shields.io/badge/HuggingFace-luban--arena%2Fvtla--bench--assets-yellow)](https://huggingface.co/datasets/luban-arena/vtla-bench-assets)
[![License](https://img.shields.io/badge/License-Apache--2.0-green)](LICENSE)

**VTLA-Bench** is a vision-tactile-language-action (VTLA) dexterous manipulation benchmark integrated with **NVIDIA Isaac Lab-Arena** (`v0.4.0` / Isaac Sim `6.2.0` / Newton `1.6.1`) via the official external plugin architecture (`isaaclab_arena.plugins`), featuring physically grounded **Newton 1.6.1 VBD tetrahedral elastomer tactile sensing** without synthetic 2D Gaussian blur.

## Highlights

- **Pure Upstream Newton 1.6.1 VBD Elastomer Tactile (`sigma = 0`)**:
  - Runs on unmodified upstream `newton.solvers.SolverVBD(..., rigid_compliant_alm=True)` and `newton.CollisionPipeline` (no custom Newton fork required).
  - Computes Smith et al. (2018) Stable Neo-Hookean elastic reaction forces directly on inner rigid PCB backing nodes and projects them via force-conserving partition-of-unity bilinear binning onto `(10x4)` / `(12x6)` taxel electrode arrays.
  - Verified on RTX 5080 (`scripts/verify_vbd_tactile_arena.py`):
    - **O6 5-finger elastomer pads (`10x4`)**: `0` idle drift, `0` inter-finger crosstalk, `0` unload residual, `0.073 mm` Center-of-Pressure spatial localization error under a `4.0 mm` off-center indenter shift, and monotonic Gent Shore-A stiffness (`Shore 20A: 14.80 N < Shore 40A: 18.82 N`).
    - **L20 5-finger high-resolution meshes (`10,000` vertices, `43,200` tetrahedra)**: `7.00 ms/substep`, `0` idle drift / `0` crosstalk, `min_tet_jacobian = 0.4269 > 0`.
- **Automatic Public Asset Fetching (`UsdSource` + SHA-256)**:
  - Public robot USD (`ar508_o6_right_rl.usd`) and L20 10-finger VBD tetrahedral meshes (`l20_vbd_10fingers_medium.npz`) are hosted on [Hugging Face (`luban-arena/vtla-bench-assets`)](https://huggingface.co/datasets/luban-arena/vtla-bench-assets) at pinned revision `3ee060fdf1bd299e60090b08637ff4f8ba1efb9c` and fetched automatically with SHA-256 verification by `VTLAPublicUsdSource`.
- **Native Isaac Lab-Arena External Plugin**:
  - Registers `vtla_ar508_o6_tabletop` in `EnvironmentRegistry` via `[project.entry-points."isaaclab_arena.plugins"]` without modifying upstream `IsaacLab-Arena`.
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
docker run --rm --gpus all -e ACCEPT_EULA=Y \
  --workdir /opt/arena \
  --entrypoint /workspace/isaaclab/isaaclab.sh \
  vtla-bench-arena:v0.4.0 \
  -p isaaclab_arena/evaluation/policy_runner.py \
  --viz none \
  --policy_type zero_action \
  --num_steps 50 \
  vtla_ar508_o6_tabletop
```

### 3. Verify Newton 1.6.1 VBD Elastomer Tactile on GPU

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
