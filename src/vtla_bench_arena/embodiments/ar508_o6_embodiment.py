"""AR5-08 右臂 + O6 右手（含 5 指触觉 + 标定相机）的 IsaacLab-Arena v0.4.0 Embodiment 实现。

复用仓内已验可克隆资产 ``robots/ar508_o6_right_rl/ar508_o6_right_rl.usd``，
其关节顺序与触觉网格规格严格受 ``ar508_o6_right.v1 specification``
和 ``deploy/workcells/ar508_o6/manifest.json`` 约束。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from vtla_bench_arena.contracts import AR508_O6_RIGHT_JOINT_NAMES, ArenaContractError
from vtla_bench_arena.tactile.arena_tactile import FINGER_ORDER, compute_contact_sensor_tactile_obs

# 工作台世界位姿与初始关节角（与 VTLA-Bench AR5-08 + O6 reference pose 完全一致）
ROOT_POS_W: tuple[float, float, float] = (0.09162102574554414, 0.16423707266369172, 0.0)
ROOT_QUAT_XYZW: tuple[float, float, float, float] = (0.0, 0.0, -0.7071067811865474, 0.7071067811865476)
LIFT_JOINT_POS: float = 0.196
RIGHT_ARM_INIT_Q: tuple[float, ...] = (
    0.012950343049798,
    0.742218717703109,
    -0.146764736800203,
    1.383731937566144,
    1.491889991312233,
    0.206053571490451,
    0.130899693899575,
)
# 位于工作台小球正上方的接近位形（来自 box_blind_grasp_env.ARM_START_Q）
RIGHT_ARM_APPROACH_Q: tuple[float, ...] = (
    0.044402,
    0.79522,
    -0.352117,
    1.498472,
    -0.267644,
    0.804488,
    0.071871,
)

_ARM = "arm_right_AR5_5_08R_W4C4A6"
_LINK7_REL_PATH = (
    f"Geometry/LiftBaseLink/UpperBodyLink/{_ARM}_base/"
    + "/".join(f"{_ARM}_link{i}" for i in range(1, 8))
)
_HAND_BASE_REL_PATH = f"{_LINK7_REL_PATH}/O6RightHand/Geometry/rh_hand_base_link"

O6_RIGHT_FINGERTIP_REL_PATHS: dict[str, str] = {
    "thumb": f"{_HAND_BASE_REL_PATH}/rh_thumb_metacarpals_base2/rh_thumb_metacarpals/rh_thumb_distal",
    "index": f"{_HAND_BASE_REL_PATH}/rh_index_proximal/rh_index_distal",
    "middle": f"{_HAND_BASE_REL_PATH}/rh_middle_proximal/rh_middle_distal",
    "ring": f"{_HAND_BASE_REL_PATH}/rh_ring_proximal/rh_ring_distal",
    "pinky": f"{_HAND_BASE_REL_PATH}/rh_pinky_proximal/rh_pinky_distal",
}

O6_RIGHT_FINGERTIP_SENSOR_NAMES: tuple[str, ...] = tuple(f"tip_{f}" for f in FINGER_ORDER)

O6_RIGHT_MIMIC_COUPLING: tuple[tuple[str, str, float], ...] = (
    ("rh_thumb_ip", "rh_thumb_cmc_pitch", 1.86),
    ("rh_index_dip", "rh_index_mcp_pitch", 0.89),
    ("rh_middle_dip", "rh_middle_mcp_pitch", 0.89),
    ("rh_ring_dip", "rh_ring_mcp_pitch", 0.89),
    ("rh_pinky_dip", "rh_pinky_mcp_pitch", 0.89),
)


def resolve_o6_rl_robot_usd(repo_root: Path) -> Path:
    usd_path = Path(repo_root).resolve() / "robots/ar508_o6_right_rl/ar508_o6_right_rl.usd"
    if not usd_path.is_file():
        raise ArenaContractError("arena_o6_rl_usd_missing", str(usd_path))
    return usd_path


def build_ar508_o6_right_embodiment(
    repo_root: Path | None = None,
    *,
    robot_usd_path: Path | None = None,
    enable_cameras: bool = True,
    masked_tactile: bool = False,
    contact_filter_prims: tuple[str, ...] = ("{ENV_REGEX_NS}/target_object", "{ENV_REGEX_NS}/worktable"),
    camera_height: int = 720,
    camera_width: int = 1280,
) -> Any:
    """构建可在 ``ArenaEnvBuilder`` 中运行的 ``AR508O6RightEmbodiment(EmbodimentBase)`` 实例。"""
    try:
        import torch
        import isaaclab.envs.mdp as mdp_isaac_lab
        import isaaclab.sim as sim_utils
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import ArticulationCfg
        from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
        from isaaclab.managers import ObservationGroupCfg as ObsGroup
        from isaaclab.managers import ObservationTermCfg as ObsTerm
        from isaaclab.managers import SceneEntityCfg
        from isaaclab.sensors import CameraCfg, ContactSensorCfg
        from isaaclab.utils.configclass import configclass
        from isaaclab_arena.embodiments.common.arm_mode import ArmMode
        from isaaclab_arena.embodiments.embodiment_base import EmbodimentBase
        from isaaclab_arena.utils.cameras import ArenaCameraCfg
        from isaaclab_arena.variations.camera_extrinsics_variation import CameraExtrinsicsVariation
    except ImportError as exc:
        raise ArenaContractError(
            "isaaclab_arena_not_installed",
            "build_ar508_o6_right_embodiment requires the Isaac Sim 6.2.0 / Arena v0.4.0 runtime",
        ) from exc

    from vtla_bench_arena.variations.tactile_variation import create_tactile_response_variation

    if robot_usd_path is not None:
        robot_usd = Path(robot_usd_path).resolve()
    else:
        assert repo_root is not None, "Either robot_usd_path or repo_root must be provided."
        robot_usd = resolve_o6_rl_robot_usd(repo_root)
    joint_names = list(AR508_O6_RIGHT_JOINT_NAMES)
    tactile_grid = (10, 4)

    init_joint_pos: dict[str, float] = {"lift_joint": LIFT_JOINT_POS, "rh_.*": 0.0}
    for jname, qval in zip(joint_names[:7], RIGHT_ARM_INIT_Q):
        init_joint_pos[jname] = float(qval)

    robot_cfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(robot_usd),
            activate_contact_sensors=True,
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
                fix_root_link=True,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=ROOT_POS_W,
            rot=ROOT_QUAT_XYZW,
            joint_pos=init_joint_pos,
        ),
        actuators={
            "lift": ImplicitActuatorCfg(
                joint_names_expr=["lift_joint"],
                stiffness=5000.0,
                damping=500.0,
                effort_limit_sim=5000.0,
                velocity_limit_sim=0.05,
            ),
            "arms": ImplicitActuatorCfg(
                joint_names_expr=["arm_.*"],
                stiffness=2000.0,
                damping=150.0,
                effort_limit_sim=300.0,
                velocity_limit_sim=1.5,
            ),
            "hand_primary": ImplicitActuatorCfg(
                joint_names_expr=[
                    "rh_thumb_cmc_pitch",
                    "rh_thumb_cmc_yaw",
                    "rh_(index|middle|ring|pinky)_mcp_pitch",
                ],
                stiffness=3.0,
                damping=0.3,
                effort_limit_sim=0.8,
                velocity_limit_sim=1.4,
                armature=0.002,
            ),
            "hand_followers": ImplicitActuatorCfg(
                joint_names_expr=["rh_thumb_ip", "rh_.*_dip"],
                # Newton 1.6.1 / MJWarp 会强制执行 USD mimic 耦合约束；从动关节须为被动阻尼
                # （stiffness=0.0），避免与主动关节目标产生反向刚度拉扯（与上游 yam.py 一致）。
                stiffness=0.0,
                damping=0.1,
                effort_limit_sim=0.5,
                velocity_limit_sim=3.0,
                armature=0.002,
            ),
        },
    )

    def _tip_cfg(finger: str) -> ContactSensorCfg:
        return ContactSensorCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Robot/{O6_RIGHT_FINGERTIP_REL_PATHS[finger]}",
            update_period=0.0,
            history_length=1,
            filter_prim_paths_expr=list(contact_filter_prims),
        )

    @configclass
    class AR508O6SceneCfg:
        robot: ArticulationCfg = robot_cfg
        tip_thumb: ContactSensorCfg = _tip_cfg("thumb")
        tip_index: ContactSensorCfg = _tip_cfg("index")
        tip_middle: ContactSensorCfg = _tip_cfg("middle")
        tip_ring: ContactSensorCfg = _tip_cfg("ring")
        tip_pinky: ContactSensorCfg = _tip_cfg("pinky")

    @configclass
    class AR508O6CameraCfg(ArenaCameraCfg):
        head_left: CameraCfg = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/Geometry/LiftBaseLink/UpperBodyLink/HeadLeftCam",
            update_period=0.0,
            height=int(camera_height),
            width=int(camera_width),
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=17.8,
                horizontal_aperture=20.955,
                clipping_range=(0.05, 10.0),
            ),
            offset=CameraCfg.OffsetCfg(
                pos=(0.0, 0.25, 0.55),
                rot=(0.653, 0.271, -0.271, -0.653),
                convention="opengl",
            ),
        )
        wrist_right: CameraCfg = CameraCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Robot/{_LINK7_REL_PATH}/WristRightCam",
            update_period=0.0,
            height=int(camera_height),
            width=int(camera_width),
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=14.0,
                horizontal_aperture=20.955,
                clipping_range=(0.02, 5.0),
            ),
            offset=CameraCfg.OffsetCfg(
                pos=(0.05, 0.0, 0.04),
                rot=(0.0, 0.0, 0.0, 1.0),
                convention="opengl",
            ),
        )

    def _proprio_ordered(env: Any, asset_cfg: SceneEntityCfg) -> Any:
        robot = env.scene[asset_cfg.name]
        jpos = robot.data.joint_pos
        jpos_t = jpos.torch if hasattr(jpos, "torch") else jpos
        return jpos_t[:, asset_cfg.joint_ids].to(dtype=torch.float32)

    @configclass
    class AR508O6PolicyObsGroup(ObsGroup):
        proprio: ObsTerm = ObsTerm(
            func=_proprio_ordered,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=joint_names, preserve_order=True),
            },
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = False

    @configclass
    class AR508O6TactileObsGroup(ObsGroup):
        right: ObsTerm = ObsTerm(
            func=compute_contact_sensor_tactile_obs,
            params={
                "sensor_names": O6_RIGHT_FINGERTIP_SENSOR_NAMES,
                "grid_shape": tactile_grid,
                "masked": bool(masked_tactile),
            },
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = False

    @configclass
    class AR508O6ObservationsCfg:
        policy: AR508O6PolicyObsGroup = AR508O6PolicyObsGroup()
        tactile_obs: AR508O6TactileObsGroup = AR508O6TactileObsGroup()

    @configclass
    class AR508O6ActionsCfg:
        joint_pos: JointPositionActionCfg = JointPositionActionCfg(
            asset_name="robot",
            joint_names=joint_names,
            preserve_order=True,
            scale=1.0,
            use_default_offset=False,
        )

    class AR508O6RightEmbodiment(EmbodimentBase):
        registry_name = "evolabs_ar508_o6_right"
        tags = ["embodiment", "evolabs", "ar508_o6"]
        default_arm_mode = ArmMode.SINGLE_ARM

        def __init__(self) -> None:
            super().__init__(
                enable_cameras=enable_cameras,
                concatenate_observation_terms=False,
                arm_mode=ArmMode.SINGLE_ARM,
            )
            self.workcell_spec = spec
            self.scene_config = AR508O6SceneCfg()
            self.camera_config = AR508O6CameraCfg()
            self.camera_config.set_use_tiled_camera(True)
            self.action_config = AR508O6ActionsCfg()
            self.observation_config = AR508O6ObservationsCfg()
            self.event_config = None
            self.reward_config = None
            # 注册多指触觉响应扰动（默认关闭，可通过 .enable() 或 Hydra 覆盖开启）
            self.add_variation(create_tactile_response_variation(self.name, enabled=False))
            if enable_cameras:
                self.add_variation(
                    CameraExtrinsicsVariation(
                        camera_name="wrist_right",
                        name="camera_extrinsics_wrist_right",
                    )
                )
                self.add_variation(
                    CameraExtrinsicsVariation(
                        camera_name="head_left",
                        name="camera_extrinsics_head_left",
                    )
                )

    return AR508O6RightEmbodiment()
