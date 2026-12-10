"""Evolabs 桌面工作台背景与可抓物体资产（零外部 Nucleus 依赖，适配 Arena v0.4.0 Scene）。

桌面几何与抓取球参数与 ``VTLA-Bench tabletop grasp reference geometry``
及 ``deploy/workcells/ar508_o6/manifest.json`` 严格对齐。
"""

from __future__ import annotations

from typing import Any

from vtla_bench_arena.contracts import ArenaContractError

TABLE_CENTER_XY: tuple[float, float] = (0.647228, 0.637504)
TABLE_TOP_Z_M: float = 0.9701921777607012
TABLE_SIZE_M: tuple[float, float, float] = (0.600, 1.200, 0.020)

BALL_RADIUS_M: float = 0.0325
BALL_MASS_KG: float = 0.057
BALL_MATERIAL: dict[str, float] = {
    "static_friction": 0.7,
    "dynamic_friction": 0.55,
    "restitution": 0.15,
}
DEFAULT_BALL_XY: tuple[float, float] = (0.50, 0.48)


def build_evolabs_tabletop_scene(
    *,
    object_xy: tuple[float, float] = DEFAULT_BALL_XY,
    object_radius_m: float = BALL_RADIUS_M,
    object_mass_kg: float = BALL_MASS_KG,
) -> tuple[Any, Any, Any]:
    """在 Arena v0.4.0 运行时内构建 ``(scene, background_asset, target_object_asset)``。

    仅在安装了 ``isaaclab_arena`` 的 6.2.0 容器内调用。
    """
    try:
        import isaaclab.sim as sim_utils
        from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
        from isaaclab_arena.assets.asset import Asset
        from isaaclab_arena.assets.object_type import ObjectType
        from isaaclab_arena.scene.scene import Scene
        from isaaclab_arena.utils.pose import Pose
    except ImportError as exc:
        raise ArenaContractError(
            "isaaclab_arena_not_installed",
            "build_evolabs_tabletop_scene requires the Isaac Sim 6.2.0 / Arena v0.4.0 runtime",
        ) from exc

    class _EvolabsAssetBase(Asset):
        def get_event_cfgs(self) -> list[tuple[str, Any]]:
            return []

    class EvolabsWorktableAsset(_EvolabsAssetBase):
        """工作台桌面刚体（不依赖远端 Nucleus 资产）。"""

        name = "worktable"
        tags = ["background", "evolabs"]
        object_min_z = TABLE_TOP_Z_M - 0.25

        def __init__(self) -> None:
            super().__init__(name="worktable", tags=["background", "evolabs"])
            self.object_type = ObjectType.BASE

        def get_object_cfg(self) -> tuple[str, Any]:
            table_z = TABLE_TOP_Z_M - TABLE_SIZE_M[2] / 2.0
            return (
                "worktable",
                RigidObjectCfg(
                    prim_path="{ENV_REGEX_NS}/worktable",
                    spawn=sim_utils.CuboidCfg(
                        size=TABLE_SIZE_M,
                        activate_contact_sensors=True,
                        rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                        collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.002, rest_offset=0.0),
                        physics_material=sim_utils.RigidBodyMaterialCfg(
                            static_friction=1.1,
                            dynamic_friction=0.95,
                            restitution=0.0,
                        ),
                        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.76, 0.74, 0.70)),
                    ),
                    init_state=RigidObjectCfg.InitialStateCfg(
                        pos=(TABLE_CENTER_XY[0], TABLE_CENTER_XY[1], table_z),
                    ),
                ),
            )

    class EvolabsGroundPlaneAsset(_EvolabsAssetBase):
        name = "ground_plane"
        tags = ["background", "evolabs"]

        def __init__(self) -> None:
            super().__init__(name="ground_plane", tags=["background", "evolabs"])
            self.object_type = ObjectType.BASE

        def get_object_cfg(self) -> tuple[str, Any]:
            return (
                "ground_plane",
                AssetBaseCfg(
                    prim_path="/World/defaultGroundPlane",
                    spawn=sim_utils.GroundPlaneCfg(),
                ),
            )

    class EvolabsDomeLightAsset(_EvolabsAssetBase):
        name = "dome_light"
        tags = ["light", "evolabs"]

        def __init__(self) -> None:
            super().__init__(name="dome_light", tags=["light", "evolabs"])
            self.object_type = ObjectType.BASE

        def get_object_cfg(self) -> tuple[str, Any]:
            return (
                "dome_light",
                AssetBaseCfg(
                    prim_path="/World/DomeLight",
                    spawn=sim_utils.DomeLightCfg(intensity=1800.0, color=(0.95, 0.95, 0.95)),
                ),
            )

    class EvolabsTargetBallAsset(_EvolabsAssetBase):
        """桌面可抓球体目标（带 ContactSensor 上报）。"""

        name = "target_object"
        tags = ["object", "evolabs"]

        def __init__(self) -> None:
            super().__init__(name="target_object", tags=["object", "evolabs"])
            self.object_type = ObjectType.RIGID
            self._init_pos = (
                float(object_xy[0]),
                float(object_xy[1]),
                float(TABLE_TOP_Z_M + object_radius_m + 0.002),
            )
            self._initial_pose = Pose(position_xyz=self._init_pos, rotation_xyzw=(0.0, 0.0, 0.0, 1.0))

        def get_initial_pose(self) -> Any:
            return self._initial_pose

        def get_object_cfg(self) -> tuple[str, Any]:
            return (
                "target_object",
                RigidObjectCfg(
                    prim_path="{ENV_REGEX_NS}/target_object",
                    spawn=sim_utils.SphereCfg(
                        radius=float(object_radius_m),
                        activate_contact_sensors=True,
                        rigid_props=sim_utils.RigidBodyPropertiesCfg(angular_damping=4.0),
                        mass_props=sim_utils.MassPropertiesCfg(mass=float(object_mass_kg)),
                        collision_props=sim_utils.CollisionPropertiesCfg(
                            contact_offset=0.002,
                            rest_offset=0.0005,
                        ),
                        physics_material=sim_utils.RigidBodyMaterialCfg(**BALL_MATERIAL),
                        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.92, 0.72, 0.12)),
                    ),
                    init_state=RigidObjectCfg.InitialStateCfg(pos=self._init_pos),
                ),
            )

    background = EvolabsWorktableAsset()
    target = EvolabsTargetBallAsset()
    scene = Scene(assets=[background, target, EvolabsGroundPlaneAsset(), EvolabsDomeLightAsset()])
    return scene, background, target
