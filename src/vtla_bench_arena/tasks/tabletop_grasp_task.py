"""AR5-08 + O6 桌面抓取举升任务（适配 IsaacLab-Arena v0.4.0 TaskBase 与 YAML TaskRegistry）。"""

from __future__ import annotations

from functools import partial
from typing import Any

from vtla_bench_arena.contracts import ArenaContractError
from vtla_bench_arena.scenes.tabletop_scene import TABLE_TOP_Z_M


def build_ar508_tabletop_grasp_task_class() -> type[Any]:
    """返回可注册到 Arena ``TaskRegistry`` 且支持 YAML ``ArenaEnvGraphSpec`` 解析的任务类。

    ``target_object`` 与 ``background_scene`` 显式标注为 ``Asset``，使
    ``arena_env_graph_task_conversion_utils`` 可自动将 YAML 中的节点 ID 解析为实时资产实例。
    """
    try:
        import isaaclab.envs.mdp as mdp_isaac_lab
        from isaaclab.envs.common import ViewerCfg
        from isaaclab.managers import EventTermCfg, SceneEntityCfg, TerminationTermCfg
        from isaaclab.utils.configclass import configclass
        from isaaclab_arena.assets.asset import Asset
        from isaaclab_arena.metrics.metric_base import MetricBase
        from isaaclab_arena.metrics.object_displaced import ObjectDisplacedRateMetric
        from isaaclab_arena.metrics.success_rate import SuccessRateMetric
        from isaaclab_arena.progress_tracking.completion_criteria import CompletionCriteria
        from isaaclab_arena.tasks.task_base import TaskBase
        from isaaclab_arena.tasks.task_termination_cfg import TaskTerminationCfg
    except ImportError as exc:
        raise ArenaContractError(
            "isaaclab_arena_not_installed",
            "AR508TabletopGraspTask requires the Isaac Sim 6.2.0 / Arena v0.4.0 runtime",
        ) from exc

    @configclass
    class AR508TabletopEventsCfg:
        reset_all: EventTermCfg = EventTermCfg(
            func=mdp_isaac_lab.reset_scene_to_default,
            mode="reset",
            params={"reset_joint_targets": True},
        )

    @configclass
    class AR508RobotOnlyResetEventsCfg:
        """仅复位机器人关节至默认位形，不覆盖 Arena Relations 求解后的物体复位事件。"""

        reset_robot_joints: EventTermCfg = EventTermCfg(
            func=mdp_isaac_lab.reset_joints_by_offset,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "position_range": (0.0, 0.0),
                "velocity_range": (0.0, 0.0),
            },
        )

    def _object_lifted_above(env: Any, object_cfg: SceneEntityCfg, min_z_m: float) -> Any:
        asset = env.scene[object_cfg.name]
        pos_w = asset.data.root_pos_w
        pos_t = pos_w.torch if hasattr(pos_w, "torch") else pos_w
        return pos_t[:, 2] >= float(min_z_m)

    class AR508TabletopGraspTask(TaskBase):
        def __init__(
            self,
            target_object: Asset,
            background_scene: Asset,
            lift_height_m: float = 0.15,
            episode_length_s: float = 10.0,
            task_description: str = "Grasp the target object on the worktable with the right dexterous hand and lift it.",
            reset_scene_on_episode: bool = True,
        ) -> None:
            super().__init__(episode_length_s=float(episode_length_s), task_description=str(task_description))
            self.target_object = target_object
            self.background_scene = background_scene
            self.target_lift_z_m = float(TABLE_TOP_Z_M + float(lift_height_m))
            self.events_cfg = (
                AR508TabletopEventsCfg() if reset_scene_on_episode else AR508RobotOnlyResetEventsCfg()
            )

        def get_scene_cfg(self) -> Any:
            return None

        def get_events_cfg(self) -> Any:
            return self.events_cfg

        def get_termination_cfg(self) -> TaskTerminationCfg:
            object_dropped = TerminationTermCfg(
                func=mdp_isaac_lab.root_height_below_minimum,
                params={
                    "minimum_height": float(getattr(self.background_scene, "object_min_z", TABLE_TOP_Z_M - 0.25)),
                    "asset_cfg": SceneEntityCfg(self.target_object.name),
                },
            )
            return TaskTerminationCfg(
                timeout_s=self.episode_length_s,
                success=[
                    CompletionCriteria(
                        name="object_lifted",
                        predicate_sequence=[
                            partial(
                                _object_lifted_above,
                                object_cfg=SceneEntityCfg(self.target_object.name),
                                min_z_m=self.target_lift_z_m,
                            )
                        ],
                    )
                ],
                failures={"object_dropped": object_dropped},
            )

        def get_metrics(self) -> list[MetricBase]:
            return [SuccessRateMetric(), ObjectDisplacedRateMetric(self.target_object)]

        def get_viewer_cfg(self) -> ViewerCfg:
            return ViewerCfg(eye=(1.45, -0.35, 1.65), lookat=(0.55, 0.50, 1.00))

        def get_mimic_env_cfg(self, arm_mode: Any) -> Any:
            raise NotImplementedError("Mimic env cfg is scheduled for M3+")

    # 保持 __init__ 的真实类型标注（规避 from __future__ import annotations 延迟求值导致找不到 Asset）
    AR508TabletopGraspTask.__init__.__annotations__["target_object"] = Asset
    AR508TabletopGraspTask.__init__.__annotations__["background_scene"] = Asset
    return AR508TabletopGraspTask


def build_ar508_tabletop_grasp_task(
    target_object: Any,
    background_scene: Any,
    *,
    lift_height_m: float = 0.15,
    episode_length_s: float = 10.0,
    task_description: str = "Grasp the yellow ball on the worktable with the right dexterous hand and lift it.",
) -> Any:
    """在 Arena v0.4.0 运行时内构建 ``AR508TabletopGraspTask(TaskBase)`` 实例。"""
    task_cls = build_ar508_tabletop_grasp_task_class()
    return task_cls(
        target_object=target_object,
        background_scene=background_scene,
        lift_height_m=lift_height_m,
        episode_length_s=episode_length_s,
        task_description=task_description,
    )
