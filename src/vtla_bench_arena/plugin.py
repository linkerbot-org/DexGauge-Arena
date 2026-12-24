"""DexGauge-Arena plugin entry point for NVIDIA Isaac Lab-Arena.

Declared under ``[project.entry-points."isaaclab_arena.plugins"]`` in ``pyproject.toml``,
allowing Arena runners (``policy_runner.py``, ``experiment_runner.py``) to discover
``vtla_ar508_o6_tabletop``, ``vtla_ar508_l20_tabletop``, and ``vtla_ar508_o30_tabletop``
without modifying upstream Isaac Lab-Arena.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PLUGIN_NAME = "vtla_bench"
ENVIRONMENT_NAME = "vtla_ar508_o6_tabletop"
L20_ENVIRONMENT_NAME = "vtla_ar508_l20_tabletop"
O30_ENVIRONMENT_NAME = "vtla_ar508_o30_tabletop"
SUPPORTED_TACTILE_BACKENDS = ("vbd", "gaussian_proxy")
DEFAULT_MANIFEST_PATH = Path(__file__).resolve().parents[2] / "assets" / "public_assets.lock.json"

try:
    from isaaclab_arena.assets.register import register_environment as _register_environment
    from isaaclab_arena.environments.arena_environment_factory import (
        ArenaEnvironmentCfg as _ArenaEnvironmentCfgBase,
        ArenaEnvironmentFactory as _ArenaEnvironmentFactoryBase,
    )

    _ARENA_PLUGIN_AVAILABLE = True
except Exception:
    _ARENA_PLUGIN_AVAILABLE = False

    @dataclass
    class _ArenaEnvironmentCfgBase:  # type: ignore[no-redef]
        pass

    class _ArenaEnvironmentFactoryBase:  # type: ignore[no-redef]
        @classmethod
        def __class_getitem__(cls, _item: Any) -> type:
            return cls

    def _register_environment(cls: type) -> type:  # type: ignore[misc]
        return cls


@dataclass
class VTLABenchAR508O6Cfg(_ArenaEnvironmentCfgBase):
    """Configuration for the DexGauge AR5-08 + O6 tactile tabletop grasp environment."""

    manifest_path: str = ""
    tactile_backend: str = "vbd"
    enable_cameras: bool = False
    tactile_mask_mode: str = "intact"


@dataclass
class VTLABenchAR508L20Cfg(_ArenaEnvironmentCfgBase):
    """Configuration for the DexGauge AR5-08 + L20 bimanual dexterous tabletop environment."""

    manifest_path: str = ""
    mode: str = "bimanual"
    tactile_backend: str = "vbd"
    enable_cameras: bool = False
    tactile_mask_mode: str = "intact"


@dataclass
class VTLABenchAR508O30Cfg(_ArenaEnvironmentCfgBase):
    """Configuration for the DexGauge AR5-08 + O30 54-DoF bimanual dexterous tabletop environment."""

    manifest_path: str = ""
    mode: str = "bimanual"
    tactile_backend: str = "vbd"
    enable_cameras: bool = False
    tactile_mask_mode: str = "intact"


def validate_plugin_cfg(
    cfg: VTLABenchAR508O6Cfg | VTLABenchAR508L20Cfg | VTLABenchAR508O30Cfg,
) -> None:
    """Validate plugin configuration parameters (fail-closed)."""
    if cfg.tactile_backend not in SUPPORTED_TACTILE_BACKENDS:
        raise ValueError(f"unsupported_tactile_backend:{cfg.tactile_backend}")
    if cfg.tactile_mask_mode not in ("intact", "masked"):
        raise ValueError(f"unsupported_tactile_mask_mode:{cfg.tactile_mask_mode}")
    if isinstance(cfg, VTLABenchAR508L20Cfg) and cfg.mode not in ("bimanual", "right"):
        raise ValueError(f"unsupported_l20_mode:{cfg.mode}")
    if isinstance(cfg, VTLABenchAR508O30Cfg) and cfg.mode not in ("bimanual", "right"):
        raise ValueError(f"unsupported_o30_mode:{cfg.mode}")


def resolve_manifest_path(explicit: str | Path | None = None) -> Path:
    """Resolve the public asset manifest path from explicit arg, env var, or package default."""
    if explicit:
        return Path(explicit)
    env_val = os.environ.get("VTLA_BENCH_MANIFEST", "").strip()
    if env_val:
        return Path(env_val)
    return DEFAULT_MANIFEST_PATH


@_register_environment
class VTLABenchAR508O6Environment(_ArenaEnvironmentFactoryBase[VTLABenchAR508O6Cfg]):
    """DexGauge AR5-08 + O6 tabletop grasp environment factory."""

    name: str = ENVIRONMENT_NAME
    _legacy_argparse_cfg_type = VTLABenchAR508O6Cfg

    def build(self, cfg: VTLABenchAR508O6Cfg) -> Any:
        """Build the ``IsaacLabArenaEnvironment`` instance from config."""
        validate_plugin_cfg(cfg)
        from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment

        from vtla_bench_arena.embodiments.ar508_o6_embodiment import build_ar508_o6_right_embodiment
        from vtla_bench_arena.remote_assets import PublicAssetManifest, VTLAPublicUsdSource
        from vtla_bench_arena.scenes.tabletop_scene import build_evolabs_tabletop_scene
        from vtla_bench_arena.tasks.tabletop_grasp_task import build_ar508_tabletop_grasp_task

        manifest = PublicAssetManifest.load(resolve_manifest_path(cfg.manifest_path or None))
        robot_usd = Path(VTLAPublicUsdSource(manifest.get("ar508_o6_right_rl")).to_local_usd_path())

        embodiment = build_ar508_o6_right_embodiment(
            robot_usd_path=robot_usd,
            enable_cameras=bool(cfg.enable_cameras),
            masked_tactile=(cfg.tactile_mask_mode == "masked"),
        )
        scene, background, target = build_evolabs_tabletop_scene()
        task = build_ar508_tabletop_grasp_task(
            target_object=target,
            background_scene=background,
        )
        return IsaacLabArenaEnvironment(
            name=self.name,
            embodiment=embodiment,
            scene=scene,
            task=task,
        )


@_register_environment
class VTLABenchAR508L20Environment(_ArenaEnvironmentFactoryBase[VTLABenchAR508L20Cfg]):
    """DexGauge AR5-08 + L20 bimanual 46-DoF tabletop grasp environment factory."""

    name: str = L20_ENVIRONMENT_NAME
    _legacy_argparse_cfg_type = VTLABenchAR508L20Cfg

    def build(self, cfg: VTLABenchAR508L20Cfg) -> Any:
        """Build the bimanual L20 ``IsaacLabArenaEnvironment`` instance from config."""
        validate_plugin_cfg(cfg)
        from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment

        from vtla_bench_arena.embodiments.ar508_l20_embodiment import build_ar508_l20_embodiment
        from vtla_bench_arena.remote_assets import PublicAssetManifest, VTLAPublicUsdSource
        from vtla_bench_arena.scenes.tabletop_scene import build_evolabs_tabletop_scene
        from vtla_bench_arena.tasks.tabletop_grasp_task import build_ar508_tabletop_grasp_task

        manifest = PublicAssetManifest.load(resolve_manifest_path(cfg.manifest_path or None))
        robot_usd = Path(VTLAPublicUsdSource(manifest.get("ar508_l20_bimanual")).to_local_usd_path())

        embodiment = build_ar508_l20_embodiment(
            robot_usd_path=robot_usd,
            mode=cfg.mode,
            enable_cameras=bool(cfg.enable_cameras),
            masked_tactile=(cfg.tactile_mask_mode == "masked"),
        )
        scene, background, target = build_evolabs_tabletop_scene()
        task = build_ar508_tabletop_grasp_task(
            target_object=target,
            background_scene=background,
        )
        return IsaacLabArenaEnvironment(
            name=self.name,
            embodiment=embodiment,
            scene=scene,
            task=task,
        )


@_register_environment
class VTLABenchAR508O30Environment(_ArenaEnvironmentFactoryBase[VTLABenchAR508O30Cfg]):
    """DexGauge AR5-08 + O30 bimanual 54-DoF tabletop grasp environment factory."""

    name: str = O30_ENVIRONMENT_NAME
    _legacy_argparse_cfg_type = VTLABenchAR508O30Cfg

    def build(self, cfg: VTLABenchAR508O30Cfg) -> Any:
        """Build the bimanual O30 ``IsaacLabArenaEnvironment`` instance from config."""
        validate_plugin_cfg(cfg)
        from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment

        from vtla_bench_arena.embodiments.ar508_o30_embodiment import build_ar508_o30_embodiment
        from vtla_bench_arena.remote_assets import PublicAssetManifest, VTLAPublicUsdSource
        from vtla_bench_arena.scenes.tabletop_scene import build_evolabs_tabletop_scene
        from vtla_bench_arena.tasks.tabletop_grasp_task import build_ar508_tabletop_grasp_task

        manifest = PublicAssetManifest.load(resolve_manifest_path(cfg.manifest_path or None))
        robot_usd = Path(VTLAPublicUsdSource(manifest.get("ar508_o30_bimanual")).to_local_usd_path())

        embodiment = build_ar508_o30_embodiment(
            robot_usd_path=robot_usd,
            mode=cfg.mode,
            enable_cameras=bool(cfg.enable_cameras),
            masked_tactile=(cfg.tactile_mask_mode == "masked"),
        )
        scene, background, target = build_evolabs_tabletop_scene()
        task = build_ar508_tabletop_grasp_task(
            target_object=target,
            background_scene=background,
        )
        return IsaacLabArenaEnvironment(
            name=self.name,
            embodiment=embodiment,
            scene=scene,
            task=task,
        )


def register_vtla_bench_plugin() -> dict[str, Any]:
    """Return DexGauge plugin metadata and Arena registration status."""
    return {
        "plugin": PLUGIN_NAME,
        "environment": ENVIRONMENT_NAME,
        "environments": (ENVIRONMENT_NAME, L20_ENVIRONMENT_NAME, O30_ENVIRONMENT_NAME),
        "tactile_backends": SUPPORTED_TACTILE_BACKENDS,
        "registered": _ARENA_PLUGIN_AVAILABLE,
        "environment_cls": VTLABenchAR508O6Environment,
        "l20_environment_cls": VTLABenchAR508L20Environment,
        "o30_environment_cls": VTLABenchAR508O30Environment,
    }
