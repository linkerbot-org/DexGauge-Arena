# DexGauge-Arena plugin for NVIDIA Isaac Lab-Arena
# Follows NVIDIA's official "Arena in Your Repository" layout.
#
# Build from the repository root:
#   git submodule update --init --recursive
#   docker build -f docker/Dockerfile -t dexgauge-arena:v0.4.0 .

FROM nvcr.io/nvidia/isaac-lab:3.0.0

# 1. Install unmodified NVIDIA Isaac Lab-Arena from submodule
COPY --chown=isaaclab:isaaclab submodules/IsaacLab-Arena /opt/arena
RUN /opt/arena/docker/external_project/install_arena.sh

# 2. Install DexGauge-Arena plugin (registers isaaclab_arena.plugins entry point)
COPY --chown=isaaclab:isaaclab pyproject.toml /workspace/vtla_bench_arena/pyproject.toml
COPY --chown=isaaclab:isaaclab src /workspace/vtla_bench_arena/src
COPY --chown=isaaclab:isaaclab assets /workspace/vtla_bench_arena/assets
COPY --chown=isaaclab:isaaclab configs /workspace/vtla_bench_arena/configs
COPY --chown=isaaclab:isaaclab scripts /workspace/vtla_bench_arena/scripts
RUN /opt/arena/docker/external_project/install_package.sh --editable /workspace/vtla_bench_arena

ENV VTLA_BENCH_MANIFEST=/workspace/vtla_bench_arena/assets/public_assets.lock.json
WORKDIR /opt/arena
