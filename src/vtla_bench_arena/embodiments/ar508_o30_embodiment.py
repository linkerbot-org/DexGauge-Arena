"""AR5-08 bimanual + LinkerHand O30 20-DoF direct-drive dexterous hand embodiment for Isaac Lab-Arena.

Supports both ``bimanual`` (54 active DoFs: 2x7 arm + 2x20 direct-drive hand, matching ``ar508_o30_bimanual.v1``)
and ``right`` (27 active DoFs: 7 right arm + 20 right hand) modes, paired with ``10x7`` per-finger simulated
piezoresistive tactile arrays (``2x5x10x7`` bilateral in bimanual mode). Unlike L20/O6, all 20 revolute joints
per O30 hand (including ``thumb_ip`` and four-finger ``dip`` joints) are independently actuated with zero mimic
follower joints.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from vtla_bench_arena.contracts import ArenaContractError
from vtla_bench_arena.tactile.arena_tactile import FINGER_ORDER, compute_contact_sensor_tactile_obs


O30_LEFT_ARM_JOINTS: tuple[str, ...] = tuple(f"arm_left_AR5_5_08L_W4C4A6_joint_{i}" for i in range(1, 8))
O30_RIGHT_ARM_JOINTS: tuple[str, ...] = tuple(f"arm_right_AR5_5_08R_W4C4A6_joint_{i}" for i in range(1, 8))


def _o30_active_hand_joints(side: str) -> tuple[str, ...]:
    pfx = "hand_left_lh" if side == "left" else "hand_right_rh"
    return (
        f"{pfx}_thumb_cmc_roll",
        f"{pfx}_thumb_cmc_yaw",
        f"{pfx}_thumb_mcp",
        f"{pfx}_thumb_ip",
        f"{pfx}_index_mcp_roll",
        f"{pfx}_index_mcp_pitch",
        f"{pfx}_index_pip",
        f"{pfx}_index_dip",
        f"{pfx}_middle_mcp_roll",
        f"{pfx}_middle_mcp_pitch",
        f"{pfx}_middle_pip",
        f"{pfx}_middle_dip",
        f"{pfx}_ring_mcp_roll",
        f"{pfx}_ring_mcp_pitch",
        f"{pfx}_ring_pip",
        f"{pfx}_ring_dip",
        f"{pfx}_pinky_mcp_roll",
        f"{pfx}_pinky_mcp_pitch",
        f"{pfx}_pinky_pip",
        f"{pfx}_pinky_dip",
    )


O30_LEFT_HAND_ACTIVE_JOINTS: tuple[str, ...] = _o30_active_hand_joints("left")
O30_RIGHT_HAND_ACTIVE_JOINTS: tuple[str, ...] = _o30_active_hand_joints("right")
O30_RIGHT_27DOF_JOINTS: tuple[str, ...] = O30_RIGHT_ARM_JOINTS + O30_RIGHT_HAND_ACTIVE_JOINTS
O30_BIMANUAL_54DOF_JOINTS: tuple[str, ...] = (
    O30_LEFT_ARM_JOINTS + O30_RIGHT_ARM_JOINTS + O30_LEFT_HAND_ACTIVE_JOINTS + O30_RIGHT_HAND_ACTIVE_JOINTS
)

_O30_LEFT_HAND_MOUNT_REL = (
    "Geometry/LiftBaseLink/UpperBodyLink/arm_left_AR5_5_08L_W4C4A6_base/"
    "arm_left_AR5_5_08L_W4C4A6_link1/arm_left_AR5_5_08L_W4C4A6_link2/"
    "arm_left_AR5_5_08L_W4C4A6_link3/arm_left_AR5_5_08L_W4C4A6_link4/"
    "arm_left_AR5_5_08L_W4C4A6_link5/arm_left_AR5_5_08L_W4C4A6_link6/"
    "arm_left_AR5_5_08L_W4C4A6_link7/o30_left_hand"
)
_O30_RIGHT_HAND_MOUNT_REL = (
    "Geometry/LiftBaseLink/UpperBodyLink/arm_right_AR5_5_08R_W4C4A6_base/"
    "arm_right_AR5_5_08R_W4C4A6_link1/arm_right_AR5_5_08R_W4C4A6_link2/"
    "arm_right_AR5_5_08R_W4C4A6_link3/arm_right_AR5_5_08R_W4C4A6_link4/"
    "arm_right_AR5_5_08R_W4C4A6_link5/arm_right_AR5_5_08R_W4C4A6_link6/"
    "arm_right_AR5_5_08R_W4C4A6_link7/o30_right_hand"
)

O30_LEFT_DISTAL_REL_PATHS: dict[str, str] = {
    finger: f"{_O30_LEFT_HAND_MOUNT_REL}/lh_{finger}_distal" for finger in FINGER_ORDER
}
O30_RIGHT_DISTAL_REL_PATHS: dict[str, str] = {
    finger: f"{_O30_RIGHT_HAND_MOUNT_REL}/rh_{finger}_distal" for finger in FINGER_ORDER
}

O30_LEFT_FINGERTIP_SENSOR_NAMES: tuple[str, ...] = tuple(f"tip_left_{f}" for f in FINGER_ORDER)
O30_RIGHT_FINGERTIP_SENSOR_NAMES: tuple[str, ...] = tuple(f"tip_{f}" for f in FINGER_ORDER)
O30_TACTILE_GRID_SHAPE: tuple[int, int] = (10, 7)
O30_LIFT_INIT_POS: float = 0.2810126
O30_RIGHT_ARM_INIT_Q: tuple[float, ...] = (0.01, 0.74, -0.15, 1.38, 1.49, 0.21, 0.13)
O30_LEFT_ARM_INIT_Q: tuple[float, ...] = (-0.01, 0.74, 0.15, 1.38, -1.49, 0.21, -0.13)


def build_ar508_o30_embodiment(
    *,
    robot_usd_path: Path,
    mode: str = "bimanual",
    enable_cameras: bool = False,
    masked_tactile: bool = False,
    contact_filter_prims: tuple[str, ...] = ("{ENV_REGEX_NS}/target_object", "{ENV_REGEX_NS}/worktable"),
) -> Any:
    """Build an AR5-08 + LinkerHand O30 ``EmbodimentBase`` instance for ``ArenaEnvBuilder``."""
    if mode not in ("right", "bimanual"):
        raise ArenaContractError("unsupported_o30_mode", mode)
    usd = Path(robot_usd_path).resolve()
    if not usd.is_file():
        raise ArenaContractError("arena_o30_usd_missing", str(usd))

    try:
        import isaaclab.envs.mdp as mdp_isaac_lab
        import isaaclab.sim as sim_utils
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import ArticulationCfg
        from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
        from isaaclab.managers import ObservationGroupCfg as ObsGroup
        from isaaclab.managers import ObservationTermCfg as ObsTerm
        from isaaclab.managers import SceneEntityCfg
        from isaaclab.sensors import ContactSensorCfg
        from isaaclab.utils.configclass import configclass
        from isaaclab_arena.embodiments.common.arm_mode import ArmMode
        from isaaclab_arena.embodiments.embodiment_base import EmbodimentBase
    except ImportError as exc:
        raise ArenaContractError(
            "isaaclab_arena_not_installed",
            "build_ar508_o30_embodiment requires the Isaac Sim 6.2.0 / Arena v0.4.0 runtime",
        ) from exc

    from vtla_bench_arena.variations.tactile_variation import create_tactile_response_variation

    ctrl_joints = list(O30_BIMANUAL_54DOF_JOINTS if mode == "bimanual" else O30_RIGHT_27DOF_JOINTS)
    init_joint_pos: dict[str, float] = {
        "lift_joint": O30_LIFT_INIT_POS,
        "hand_.*_(index|middle|ring|pinky)_mcp_roll": 0.0,
        "hand_.*_thumb_(cmc_roll|cmc_yaw|mcp|ip)": 0.02,
        "hand_.*_(index|middle|ring|pinky)_(mcp_pitch|pip|dip)": 0.02,
    }
    for jn, qv in zip(O30_LEFT_ARM_JOINTS, O30_LEFT_ARM_INIT_Q):
        init_joint_pos[jn] = float(qv)
    for jn, qv in zip(O30_RIGHT_ARM_JOINTS, O30_RIGHT_ARM_INIT_Q):
        init_joint_pos[jn] = float(qv)

    robot_cfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(usd),
            activate_contact_sensors=True,
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                fix_root_link=True,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0),
            rot=(1.0, 0.0, 0.0, 0.0),
            joint_pos=init_joint_pos,
        ),
        actuators={
            "lift": ImplicitActuatorCfg(
                joint_names_expr=["lift_joint"],
                stiffness=5000.0,
                damping=500.0,
                effort_limit_sim=5000.0,
            ),
            "arms": ImplicitActuatorCfg(
                joint_names_expr=["arm_.*_joint_[1-7]"],
                stiffness=2000.0,
                damping=150.0,
                effort_limit_sim=300.0,
            ),
            "o30_active": ImplicitActuatorCfg(
                joint_names_expr=[
                    "hand_.*_thumb_(cmc_roll|cmc_yaw|mcp|ip)",
                    "hand_.*_(index|middle|ring|pinky)_(mcp_roll|mcp_pitch|pip|dip)",
                ],
                stiffness=4.0,
                damping=0.3,
                effort_limit_sim=1.5,
                armature=0.002,
            ),
        },
    )

    def _right_tip_sensor_cfg(finger: str) -> ContactSensorCfg:
        return ContactSensorCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Robot/{O30_RIGHT_DISTAL_REL_PATHS[finger]}",
            update_period=0.0,
            history_length=1,
            filter_prim_paths_expr=list(contact_filter_prims),
        )

    def _left_tip_sensor_cfg(finger: str) -> ContactSensorCfg:
        return ContactSensorCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Robot/{O30_LEFT_DISTAL_REL_PATHS[finger]}",
            update_period=0.0,
            history_length=1,
            filter_prim_paths_expr=list(contact_filter_prims),
        )

    if mode == "bimanual":

        @configclass
        class AR508O30SceneCfg:
            robot: ArticulationCfg = robot_cfg
            tip_thumb: ContactSensorCfg = _right_tip_sensor_cfg("thumb")
            tip_index: ContactSensorCfg = _right_tip_sensor_cfg("index")
            tip_middle: ContactSensorCfg = _right_tip_sensor_cfg("middle")
            tip_ring: ContactSensorCfg = _right_tip_sensor_cfg("ring")
            tip_pinky: ContactSensorCfg = _right_tip_sensor_cfg("pinky")
            tip_left_thumb: ContactSensorCfg = _left_tip_sensor_cfg("thumb")
            tip_left_index: ContactSensorCfg = _left_tip_sensor_cfg("index")
            tip_left_middle: ContactSensorCfg = _left_tip_sensor_cfg("middle")
            tip_left_ring: ContactSensorCfg = _left_tip_sensor_cfg("ring")
            tip_left_pinky: ContactSensorCfg = _left_tip_sensor_cfg("pinky")

        @configclass
        class TactileObsCfg(ObsGroup):
            left = ObsTerm(
                func=compute_contact_sensor_tactile_obs,
                params={
                    "sensor_names": O30_LEFT_FINGERTIP_SENSOR_NAMES,
                    "grid_shape": O30_TACTILE_GRID_SHAPE,
                    "masked": masked_tactile,
                },
            )
            right = ObsTerm(
                func=compute_contact_sensor_tactile_obs,
                params={
                    "sensor_names": O30_RIGHT_FINGERTIP_SENSOR_NAMES,
                    "grid_shape": O30_TACTILE_GRID_SHAPE,
                    "masked": masked_tactile,
                },
            )

            def __post_init__(self):
                self.enable_corruption = False
                self.concatenate_terms = False

    else:

        @configclass
        class AR508O30SceneCfg:  # type: ignore[no-redef]
            robot: ArticulationCfg = robot_cfg
            tip_thumb: ContactSensorCfg = _right_tip_sensor_cfg("thumb")
            tip_index: ContactSensorCfg = _right_tip_sensor_cfg("index")
            tip_middle: ContactSensorCfg = _right_tip_sensor_cfg("middle")
            tip_ring: ContactSensorCfg = _right_tip_sensor_cfg("ring")
            tip_pinky: ContactSensorCfg = _right_tip_sensor_cfg("pinky")

        @configclass
        class TactileObsCfg(ObsGroup):  # type: ignore[no-redef]
            right = ObsTerm(
                func=compute_contact_sensor_tactile_obs,
                params={
                    "sensor_names": O30_RIGHT_FINGERTIP_SENSOR_NAMES,
                    "grid_shape": O30_TACTILE_GRID_SHAPE,
                    "masked": masked_tactile,
                },
            )

            def __post_init__(self):
                self.enable_corruption = False
                self.concatenate_terms = False

    @configclass
    class AR508O30ActionsCfg:
        joint_pos = JointPositionActionCfg(
            asset_name="robot",
            joint_names=ctrl_joints,
            scale=1.0,
            use_default_offset=False,
            preserve_order=True,
        )

    @configclass
    class AR508O30ObservationsCfg:
        @configclass
        class PolicyCfg(ObsGroup):
            proprio = ObsTerm(
                func=mdp_isaac_lab.joint_pos,
                params={"asset_cfg": SceneEntityCfg("robot", joint_names=ctrl_joints, preserve_order=True)},
            )

            def __post_init__(self):
                self.enable_corruption = False
                self.concatenate_terms = False

        policy: PolicyCfg = PolicyCfg()
        tactile_obs: TactileObsCfg = TactileObsCfg()

    class AR508O30Embodiment(EmbodimentBase):
        registry_name = f"ar508_o30_{mode}"
        default_arm_mode = ArmMode.DUAL_ARM if mode == "bimanual" else ArmMode.RIGHT

        def __init__(self) -> None:
            super().__init__(enable_cameras=enable_cameras, arm_mode=self.default_arm_mode)
            self.scene_config = AR508O30SceneCfg()
            self.action_config = AR508O30ActionsCfg()
            self.observation_config = AR508O30ObservationsCfg()
            self.add_variation(create_tactile_response_variation(self.name, enabled=False))

    return AR508O30Embodiment()
