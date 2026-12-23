"""AR5-5_08R 右臂 cuRobo IK 注册与可达性检验（供 Arena Relations 与 M2 评测使用）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml

from vtla_bench_arena.contracts import ArenaContractError

AR508R_CUROBO_BASE_LINK = "AR5-5_08R-W4C4A6-ZY2_base"
AR508R_CUROBO_EE_LINK = "AR5-5_08R-W4C4A6-ZY2_flan_link"
AR508R_CUROBO_JOINT_NAMES: tuple[str, ...] = tuple(
    f"AR5-5_08R-W4C4A6-ZY2_joint_{i}" for i in range(1, 8)
)


DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]


def resolve_ar508_curobo_paths(repo_root: Path | None = None) -> tuple[Path, Path]:
    """解析并返回 ``(ar5_08r_curobo_yaml, ar5_08r_kinematics_urdf)`` 的绝对路径。"""
    root = Path(repo_root if repo_root is not None else DEFAULT_REPO_ROOT).resolve()
    yaml_path = root / "configs/curobo/ar5_08r_curobo.yaml"
    urdf_path = root / "configs/curobo/ar5_08r_kinematics.urdf"
    if not yaml_path.is_file():
        raise ArenaContractError("arena_curobo_yaml_missing", str(yaml_path))
    if not urdf_path.is_file():
        raise ArenaContractError("arena_curobo_urdf_missing", str(urdf_path))
    return yaml_path, urdf_path


def build_ar508_curobo_robot_dict(repo_root: Path | None = None) -> dict[str, Any]:
    """读取模板 YAML 并注入解析后的仓库内 URDF 绝对路径（不写回磁盘）。"""
    root = Path(repo_root if repo_root is not None else DEFAULT_REPO_ROOT).resolve()
    yaml_path, urdf_path = resolve_ar508_curobo_paths(root)
    doc = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or "robot_cfg" not in doc:
        raise ArenaContractError("arena_curobo_yaml_invalid", str(yaml_path))
    kin = doc["robot_cfg"]["kinematics"]
    kin["urdf_path"] = str(urdf_path)
    kin["asset_root_path"] = str(root)
    return doc


def register_ar508_curobo_cfg(
    repo_root: Path | None = None,
    *,
    embodiment_name: str = "evolabs_ar508_o6_right",
) -> Any:
    """将 AR5-08 右臂注册到 ``isaaclab_arena_curobo.embodiment_curobo_registry``（幂等）。"""
    try:
        from isaaclab_arena_curobo import embodiment_curobo_registry as reg
        from isaaclab_arena_curobo.curobo_embodiment_cfg import CuroboEmbodimentCfg
    except ImportError as exc:
        raise ArenaContractError(
            "isaaclab_arena_curobo_not_installed",
            "register_ar508_curobo_cfg requires the IsaacLab-Arena v0.4.0 cuRobo runtime",
        ) from exc

    if embodiment_name in reg._CUROBO_EMBODIMENT_CFGS:
        return reg.get_curobo_cfg_by_name(embodiment_name)

    yaml_path, urdf_path = resolve_ar508_curobo_paths(repo_root)
    cfg = CuroboEmbodimentCfg(
        robot_cfg_template=str(yaml_path),
        robot_urdf=str(urdf_path),
        robot_name="ar508_right",
        ee_link_name=AR508R_CUROBO_EE_LINK,
        gripper_joint_names=[],
        gripper_open_joint_pos={},
        gripper_closed_joint_pos={},
        hand_link_names=[AR508R_CUROBO_EE_LINK],
    )
    reg.register_curobo_cfg(embodiment_name, cfg)
    return cfg


def check_ar508_ik_reachability(
    repo_root: Path | None = None,
    target_positions_base_m: Sequence[Sequence[float]] = (),
    *,
    target_quats_wxyz: Sequence[Sequence[float]] | None = None,
    position_threshold_m: float = 0.01,
    rotation_threshold_rad: float = 0.15,
) -> dict[str, Any]:
    """使用 Arena ``CuroboIKSolver``（cuRobo 2.0）批量校验 AR5-08 右臂基底坐标系下的目标点可达性。"""
    try:
        import torch
        from isaaclab_arena_curobo.ik_solver import CuroboIKSolver
    except ImportError as exc:
        raise ArenaContractError(
            "curobo_not_installed",
            "check_ar508_ik_reachability requires nvidia-curobo & isaaclab_arena_curobo inside dexgauge-arena:v0.4.0",
        ) from exc

    curobo_cfg = register_ar508_curobo_cfg(repo_root)
    pos_arr = np.asarray(target_positions_base_m, dtype=np.float32).reshape(-1, 3)
    n = int(pos_arr.shape[0])
    if target_quats_wxyz is None:
        quat_arr = np.tile(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32), (n, 1))
    else:
        quat_arr = np.asarray(target_quats_wxyz, dtype=np.float32).reshape(n, 4)

    solver = CuroboIKSolver(
        curobo_cfg,
        device="cuda:0",
        num_seeds=32,
        position_threshold=float(position_threshold_m),
        rotation_threshold=float(rotation_threshold_rad),
        max_batch_size=max(1, n),
        use_cuda_graph=False,
    )
    pose = solver._make_pose(
        torch.from_numpy(pos_arr),
        torch.from_numpy(quat_arr),
        quat_is_xyzw=False,
    )
    goal = solver._make_goal_tool_pose(pose)
    res = solver.ik_solver.solve_pose(goal)
    success = res.success.detach().cpu().numpy().reshape(-1).astype(bool)
    pos_err = res.position_error.detach().cpu().numpy().reshape(-1).astype(float)
    rot_err = res.rotation_error.detach().cpu().numpy().reshape(-1).astype(float)

    return {
        "num_targets": n,
        "num_reachable": int(success.sum()),
        "reachable_flags": [bool(x) for x in success],
        "position_error_m": [round(float(x), 5) for x in pos_err],
        "rotation_error_rad": [round(float(x), 5) for x in rot_err],
    }
