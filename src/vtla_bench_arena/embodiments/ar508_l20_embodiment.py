"""AR5-08 bimanual + L20 20-DoF dexterous hand embodiment for Isaac Lab-Arena.

Supports both ``bimanual`` (46 active DoFs: 2x7 arm + 2x16 active hand) and ``right``
(23 active DoFs) modes, paired with the 10-finger ``12x6`` Newton 1.6.1 VBD elastomer
tactile bundle (``l20_vbd_10fingers_medium.npz``). Mimic follower joints
(``hand_.*_thumb_ip``, ``hand_.*_dip``) use passive damping (``stiffness=0.0``) so they
do not fight USD mimic constraints enforced by Newton 1.6.1.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from vtla_bench_arena.contracts import ArenaContractError
from vtla_bench_arena.tactile.arena_tactile import FINGER_ORDER, compute_contact_sensor_tactile_obs


L20_LEFT_ARM_JOINTS: tuple[str, ...] = tuple(f"arm_left_AR5_5_08L_W4C4A6_joint_{i}" for i in range(1, 8))
L20_RIGHT_ARM_JOINTS: tuple[str, ...] = tuple(f"arm_right_AR5_5_08R_W4C4A6_joint_{i}" for i in range(1, 8))


def _l20_active_hand_joints(side: str) -> tuple[str, ...]:
    pfx = "hand_left_lh" if side == "left" else "hand_right_rh"
    return (
        f"{pfx}_thumb_cmc_roll",
        f"{pfx}_thumb_cmc_yaw",
        f"{pfx}_thumb_cmc_pitch",
        f"{pfx}_thumb_mcp",
        f"{pfx}_index_mcp_roll",
        f"{pfx}_index_mcp_pitch",
        f"{pfx}_index_pip",
        f"{pfx}_middle_mcp_roll",
        f"{pfx}_middle_mcp_pitch",
        f"{pfx}_middle_pip",
        f"{pfx}_ring_mcp_roll",
        f"{pfx}_ring_mcp_pitch",
        f"{pfx}_ring_pip",
        f"{pfx}_pinky_mcp_roll",
        f"{pfx}_pinky_mcp_pitch",
        f"{pfx}_pinky_pip",
    )


L20_LEFT_HAND_ACTIVE_JOINTS: tuple[str, ...] = _l20_active_hand_joints("left")
L20_RIGHT_HAND_ACTIVE_JOINTS: tuple[str, ...] = _l20_active_hand_joints("right")
L20_RIGHT_23DOF_JOINTS: tuple[str, ...] = L20_RIGHT_ARM_JOINTS + L20_RIGHT_HAND_ACTIVE_JOINTS
L20_BIMANUAL_46DOF_JOINTS: tuple[str, ...] = (
    L20_LEFT_ARM_JOINTS + L20_RIGHT_ARM_JOINTS + L20_LEFT_HAND_ACTIVE_JOINTS + L20_RIGHT_HAND_ACTIVE_JOINTS
)

L20_RIGHT_DISTAL_REL_PATHS: dict[str, str] = {
    "thumb": (
        "Geometry/LiftBaseLink/UpperBodyLink/arm_right_AR5_5_08R_W4C4A6_base/"
        "arm_right_AR5_5_08R_W4C4A6_link1/arm_right_AR5_5_08R_W4C4A6_link2/"
        "arm_right_AR5_5_08R_W4C4A6_link3/arm_right_AR5_5_08R_W4C4A6_link4/"
        "arm_right_AR5_5_08R_W4C4A6_link5/arm_right_AR5_5_08R_W4C4A6_link6/"
        "arm_right_AR5_5_08R_W4C4A6_link7/hand_right_rh_base_link/"
        "hand_right_rh_thumb_metacarpals_base1/hand_right_rh_thumb_metacarpals_base2/"
        "hand_right_rh_thumb_metacarpals/hand_right_rh_thumb_proximal/hand_right_rh_thumb_distal"
    ),
    "index": (
        "Geometry/LiftBaseLink/UpperBodyLink/arm_right_AR5_5_08R_W4C4A6_base/"
        "arm_right_AR5_5_08R_W4C4A6_link1/arm_right_AR5_5_08R_W4C4A6_link2/"
        "arm_right_AR5_5_08R_W4C4A6_link3/arm_right_AR5_5_08R_W4C4A6_link4/"
        "arm_right_AR5_5_08R_W4C4A6_link5/arm_right_AR5_5_08R_W4C4A6_link6/"
        "arm_right_AR5_5_08R_W4C4A6_link7/hand_right_rh_base_link/"
        "hand_right_rh_index_metacarpals/hand_right_rh_index_proximal/"
        "hand_right_rh_index_middle/hand_right_rh_index_distal"
    ),
    "middle": (
        "Geometry/LiftBaseLink/UpperBodyLink/arm_right_AR5_5_08R_W4C4A6_base/"
        "arm_right_AR5_5_08R_W4C4A6_link1/arm_right_AR5_5_08R_W4C4A6_link2/"
        "arm_right_AR5_5_08R_W4C4A6_link3/arm_right_AR5_5_08R_W4C4A6_link4/"
        "arm_right_AR5_5_08R_W4C4A6_link5/arm_right_AR5_5_08R_W4C4A6_link6/"
        "arm_right_AR5_5_08R_W4C4A6_link7/hand_right_rh_base_link/"
        "hand_right_rh_middle_metacarpals/hand_right_rh_middle_proximal/"
        "hand_right_rh_middle_middle/hand_right_rh_middle_distal"
    ),
    "ring": (
        "Geometry/LiftBaseLink/UpperBodyLink/arm_right_AR5_5_08R_W4C4A6_base/"
        "arm_right_AR5_5_08R_W4C4A6_link1/arm_right_AR5_5_08R_W4C4A6_link2/"
        "arm_right_AR5_5_08R_W4C4A6_link3/arm_right_AR5_5_08R_W4C4A6_link4/"
        "arm_right_AR5_5_08R_W4C4A6_link5/arm_right_AR5_5_08R_W4C4A6_link6/"
        "arm_right_AR5_5_08R_W4C4A6_link7/hand_right_rh_base_link/"
        "hand_right_rh_ring_metacarpals/hand_right_rh_ring_proximal/"
        "hand_right_rh_ring_middle/hand_right_rh_ring_distal"
    ),
    "pinky": (
        "Geometry/LiftBaseLink/UpperBodyLink/arm_right_AR5_5_08R_W4C4A6_base/"
        "arm_right_AR5_5_08R_W4C4A6_link1/arm_right_AR5_5_08R_W4C4A6_link2/"
        "arm_right_AR5_5_08R_W4C4A6_link3/arm_right_AR5_5_08R_W4C4A6_link4/"
        "arm_right_AR5_5_08R_W4C4A6_link5/arm_right_AR5_5_08R_W4C4A6_link6/"
        "arm_right_AR5_5_08R_W4C4A6_link7/hand_right_rh_base_link/"
        "hand_right_rh_pinky_metacarpals/hand_right_rh_pinky_proximal/"
        "hand_right_rh_pinky_middle/hand_right_rh_pinky_distal"
    ),
}

L20_RIGHT_FINGERTIP_SENSOR_NAMES: tuple[str, ...] = tuple(f"tip_{f}" for f in FINGER_ORDER)
L20_TACTILE_GRID_SHAPE: tuple[int, int] = (12, 6)
L20_LIFT_INIT_POS: float = 0.296
L20_RIGHT_ARM_INIT_Q: tuple[float, ...] = (0.01, 0.74, -0.15, 1.38, 1.49, 0.21, 0.13)
L20_LEFT_ARM_INIT_Q: tuple[float, ...] = (-0.01, 0.74, 0.15, 1.38, -1.49, 0.21, -0.13)


def build_ar508_l20_embodiment(
    *,
    robot_usd_path: Path,
    mode: str = "bimanual",
    enable_cameras: bool = False,
    masked_tactile: bool = False,
    contact_filter_prims: tuple[str, ...] = ("{ENV_REGEX_NS}/target_object", "{ENV_REGEX_NS}/worktable"),
) -> Any:
    """Build an AR5-08 + L20 ``EmbodimentBase`` instance for ``ArenaEnvBuilder``."""
    if mode not in ("right", "bimanual"):
        raise ArenaContractError("unsupported_l20_mode", mode)
    usd = Path(robot_usd_path).resolve()
    if not usd.is_file():
        raise ArenaContractError("arena_l20_usd_missing", str(usd))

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
            "build_ar508_l20_embodiment requires the Isaac Sim 6.2.0 / Arena v0.4.0 runtime",
        ) from exc

    from vtla_bench_arena.variations.tactile_variation import create_tactile_response_variation

    ctrl_joints = list(L20_BIMANUAL_46DOF_JOINTS if mode == "bimanual" else L20_RIGHT_23DOF_JOINTS)
    init_joint_pos: dict[str, float] = {
        "lift_joint": L20_LIFT_INIT_POS,
        "hand_.*": 0.0,
    }
    for jn, qv in zip(L20_LEFT_ARM_JOINTS, L20_LEFT_ARM_INIT_Q):
        init_joint_pos[jn] = float(qv)
    for jn, qv in zip(L20_RIGHT_ARM_JOINTS, L20_RIGHT_ARM_INIT_Q):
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
            "l20_active": ImplicitActuatorCfg(
                joint_names_expr=[
                    "hand_.*_thumb_(cmc_roll|cmc_yaw|cmc_pitch|mcp)",
                    "hand_.*_(index|middle|ring|pinky)_(mcp_roll|mcp_pitch|pip)",
                ],
                stiffness=4.0,
                damping=0.3,
                effort_limit_sim=1.0,
                armature=0.002,
            ),
            "l20_followers": ImplicitActuatorCfg(
                joint_names_expr=["hand_.*_thumb_ip", "hand_.*_dip"],
                stiffness=0.0,
                damping=0.1,
                effort_limit_sim=0.5,
                armature=0.002,
            ),
        },
    )

    def _tip_sensor_cfg(finger: str) -> ContactSensorCfg:
        return ContactSensorCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Robot/{L20_RIGHT_DISTAL_REL_PATHS[finger]}",
            update_period=0.0,
            history_length=1,
            filter_prim_paths_expr=list(contact_filter_prims),
        )

    @configclass
    class AR508L20SceneCfg:
        robot: ArticulationCfg = robot_cfg
        tip_thumb: ContactSensorCfg = _tip_sensor_cfg("thumb")
        tip_index: ContactSensorCfg = _tip_sensor_cfg("index")
        tip_middle: ContactSensorCfg = _tip_sensor_cfg("middle")
        tip_ring: ContactSensorCfg = _tip_sensor_cfg("ring")
        tip_pinky: ContactSensorCfg = _tip_sensor_cfg("pinky")

    @configclass
    class AR508L20ActionsCfg:
        joint_pos = JointPositionActionCfg(
            asset_name="robot",
            joint_names=ctrl_joints,
            scale=1.0,
            use_default_offset=False,
            preserve_order=True,
        )

    @configclass
    class AR508L20ObservationsCfg:
        @configclass
        class PolicyCfg(ObsGroup):
            proprio = ObsTerm(
                func=mdp_isaac_lab.joint_pos,
                params={"asset_cfg": SceneEntityCfg("robot", joint_names=ctrl_joints, preserve_order=True)},
            )

            def __post_init__(self):
                self.enable_corruption = False
                self.concatenate_terms = False

        @configclass
        class TactileObsCfg(ObsGroup):
            right = ObsTerm(
                func=compute_contact_sensor_tactile_obs,
                params={
                    "sensor_names": L20_RIGHT_FINGERTIP_SENSOR_NAMES,
                    "grid_shape": L20_TACTILE_GRID_SHAPE,
                    "masked": masked_tactile,
                },
            )

            def __post_init__(self):
                self.enable_corruption = False
                self.concatenate_terms = False

        policy: PolicyCfg = PolicyCfg()
        tactile_obs: TactileObsCfg = TactileObsCfg()

    class AR508L20Embodiment(EmbodimentBase):
        registry_name = f"ar508_l20_{mode}"
        default_arm_mode = ArmMode.BOTH if mode == "bimanual" else ArmMode.RIGHT

        def __init__(self) -> None:
            super().__init__(enable_cameras=enable_cameras, arm_mode=self.default_arm_mode)
            self.scene_config = AR508L20SceneCfg()
            self.action_config = AR508L20ActionsCfg()
            self.observation_config = AR508L20ObservationsCfg()
            self.variations["tactile_response"] = create_tactile_response_variation(asset_name="robot")

    return AR508L20Embodiment()
