"""将 Isaac Lab ContactSensor 逐指过滤接触力映射为标准 VTLA uint8 触觉矩阵。

设计约束：
- 仅消费经过 ``filter_prim_paths_expr`` 过滤后的目标/桌面接触力，排除机器人自接触；
- 无接触（力幅值低于 ``contact_threshold_n``）时严格输出逐比特 0，绝不生成伪触觉噪声；
- 支持 ``masked=True`` 消融模式（Intact vs Masked 对照评测）；
- 同时提供纯 NumPy 版本（供离线单测与非 GPU 路径）与 Torch 版本（供 Arena ``ObsTerm`` GPU 批量路径）。
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Sequence

import numpy as np

FINGER_ORDER: tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")


@lru_cache(maxsize=16)
def _pad_gaussian_kernel(rows: int, cols: int) -> np.ndarray:
    """生成峰值归一化的指腹二维高斯分布核 ``(rows, cols)``，中心位于指腹接触区。"""
    if rows <= 0 or cols <= 0:
        raise ValueError(f"arena_tactile_grid_shape_invalid:{rows}x{cols}")
    yy = np.linspace(-1.0, 1.0, rows, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, cols, dtype=np.float32)[None, :]
    # 指腹接触区域在长度方向略扁平、宽度方向集中，峰值=1.0
    kernel = np.exp(-0.5 * ((yy / 0.55) ** 2 + (xx / 0.50) ** 2)).astype(np.float32)
    kernel /= float(kernel.max())
    kernel.setflags(write=False)
    return kernel


def forces_to_taxel_grid_numpy(
    finger_forces_n: np.ndarray,
    grid_shape: tuple[int, int],
    *,
    saturation_force_n: float = 5.0,
    contact_threshold_n: float = 0.05,
    masked: bool = False,
) -> np.ndarray:
    """将形状 ``(..., F)`` 的逐指接触力幅值（N）映射为 ``(..., F, rows, cols)`` uint8 阵列。"""
    forces = np.asarray(finger_forces_n, dtype=np.float32)
    rows, cols = int(grid_shape[0]), int(grid_shape[1])
    if not np.isfinite(forces).all():
        raise ValueError("arena_tactile_force_not_finite")
    out_shape = (*forces.shape, rows, cols)
    if masked:
        return np.zeros(out_shape, dtype=np.uint8)

    active = np.where(forces >= float(contact_threshold_n), forces, 0.0)
    # 使用温和对数压缩增强轻触分辨力，并在 saturation_force_n 处达到满量程 255
    denom = float(np.log1p(max(saturation_force_n, 1e-3) * 4.0))
    norm = np.clip(np.log1p(active * 4.0) / denom, 0.0, 1.0)
    kernel = _pad_gaussian_kernel(rows, cols)
    scaled = norm[..., None, None] * kernel * 255.0
    out = np.clip(np.rint(scaled), 0.0, 255.0).astype(np.uint8)
    # 严格零门槛保证：无接触手指整张指腹阵列全 0
    zero_mask = active <= 0.0
    if np.any(zero_mask):
        out[zero_mask] = 0
    return out


def forces_to_taxel_grid_torch(
    finger_forces_n: Any,
    grid_shape: tuple[int, int],
    *,
    saturation_force_n: float = 5.0,
    contact_threshold_n: float = 0.05,
    masked: bool = False,
) -> Any:
    """Torch 批量版本，返回 ``(num_envs, F, rows, cols)`` ``torch.uint8`` 张量。"""
    import torch

    forces = finger_forces_n.to(dtype=torch.float32)
    rows, cols = int(grid_shape[0]), int(grid_shape[1])
    out_shape = (*forces.shape, rows, cols)
    if masked:
        return torch.zeros(out_shape, dtype=torch.uint8, device=forces.device)

    forces = torch.nan_to_num(forces, nan=0.0, posinf=saturation_force_n, neginf=0.0)
    active = torch.where(forces >= float(contact_threshold_n), forces, torch.zeros_like(forces))
    denom = float(np.log1p(max(saturation_force_n, 1e-3) * 4.0))
    norm = torch.clamp(torch.log1p(active * 4.0) / denom, 0.0, 1.0)
    kernel = torch.from_numpy(_pad_gaussian_kernel(rows, cols).copy()).to(device=forces.device)
    scaled = norm.unsqueeze(-1).unsqueeze(-1) * kernel * 255.0
    out = torch.clamp(torch.round(scaled), 0.0, 255.0).to(dtype=torch.uint8)
    zero_mask = active <= 0.0
    if torch.any(zero_mask):
        out = torch.where(zero_mask.unsqueeze(-1).unsqueeze(-1), torch.zeros_like(out), out)
    return out


def compute_contact_sensor_tactile_obs(
    env: Any,
    sensor_names: Sequence[str],
    grid_shape: tuple[int, int] = (10, 4),
    saturation_force_n: float = 5.0,
    contact_threshold_n: float = 0.05,
    masked: bool = False,
) -> Any:
    """IsaacLab-Arena ``ObsTerm`` 回调：从一组 ``ContactSensor`` 提取并合成 ``uint8`` 触觉矩阵。

    优先读取经 ``filter_prim_paths_expr`` 过滤后的 ``force_matrix_w``（避免手掌/邻指自接触污染）；
    若后端未填充过滤矩阵则回退 ``net_forces_w``。
    """
    import torch

    per_finger_mags: list[Any] = []
    for name in sensor_names:
        sensor = env.scene.sensors[name]
        fmat = getattr(sensor.data, "force_matrix_w", None)
        if fmat is not None:
            # 形状通常为 (num_envs, num_bodies, num_filters, 3)
            fmat_t = fmat.torch if hasattr(fmat, "torch") else fmat
            mag = torch.linalg.norm(fmat_t, dim=-1).sum(dim=(-1, -2))
        else:
            net = sensor.data.net_forces_w
            net_t = net.torch if hasattr(net, "torch") else net
            mag = torch.linalg.norm(net_t, dim=-1).sum(dim=-1)
        per_finger_mags.append(mag)

    finger_forces = torch.stack(per_finger_mags, dim=-1)
    grid = forces_to_taxel_grid_torch(
        finger_forces,
        grid_shape=grid_shape,
        saturation_force_n=saturation_force_n,
        contact_threshold_n=contact_threshold_n,
        masked=masked,
    )
    if not masked:
        var_params = getattr(env, "_evolabs_tactile_variation", None)
        if var_params is not None:
            from vtla_bench_arena.variations.tactile_variation import apply_tactile_perturbation_torch

            grid = apply_tactile_perturbation_torch(grid, var_params)
    return grid
