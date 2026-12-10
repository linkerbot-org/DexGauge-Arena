"""将 Evolabs 触觉压阻响应扰动封装为 IsaacLab-Arena v0.4.0 ``RunTimeVariationBase``。

设计要点：
1. 严格遵守 ``VTLA-Bench tactile response dead-zone invariant`` 的物理死区不变量：
   凡低于触发阈（原始读数为 0）的 taxel，增益漂移、零偏、高斯噪声与坏点掩码
   均不得使其产生虚假非零读数。
2. 4 维扰动向量 ``[gain_scale, baseline_offset_counts, noise_sigma_counts, dropout_prob]``
   直接经由 Arena 原生 ``UniformSamplerCfg`` 采样，因此自动接入：
   - ``VariationRecorder``（写入 ``episode_results.jsonl``）
   - ``RecordedVariationReplay``（跨运行逐位确定性回放）
   - ``analysis/sensitivity``（多维敏感度分析与边际后验报告）
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from vtla_bench_arena.contracts import ArenaContractError

# 4 维向量顺序: [gain_scale, baseline_offset_counts, noise_sigma_counts, dropout_prob]
DEFAULT_TACTILE_VARIATION_LOW: tuple[float, float, float, float] = (0.70, 0.0, 0.0, 0.0)
DEFAULT_TACTILE_VARIATION_HIGH: tuple[float, float, float, float] = (1.30, 12.0, 6.0, 0.15)


@dataclass(frozen=True)
class TactilePerturbationParams:
    """单环境触觉扰动参数。"""

    gain_scale: float = 1.0
    baseline_offset_counts: float = 0.0
    noise_sigma_counts: float = 0.0
    dropout_prob: float = 0.0

    @classmethod
    def from_vector(cls, vec: Sequence[float]) -> "TactilePerturbationParams":
        if len(vec) != 4:
            raise ArenaContractError("arena_tactile_variation_dim", f"expected 4 params, got {len(vec)}")
        gain, offset, sigma, drop = (float(v) for v in vec)
        if gain < 0.0 or sigma < 0.0 or not (0.0 <= drop <= 1.0):
            raise ArenaContractError("arena_tactile_variation_invalid", str(vec))
        return cls(
            gain_scale=gain,
            baseline_offset_counts=offset,
            noise_sigma_counts=sigma,
            dropout_prob=drop,
        )


def apply_tactile_perturbation_numpy(
    raw_counts_u8: np.ndarray,
    params: TactilePerturbationParams,
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """在纯 NumPy 中对 ``uint8`` 触觉矩阵施加增益/偏置/噪声/坏点扰动（严守零死区）。"""
    raw = np.asarray(raw_counts_u8, dtype=np.uint8)
    active_mask = raw > 0
    if not active_mask.any():
        return np.zeros_like(raw, dtype=np.uint8)

    out = raw.astype(np.float32) * float(params.gain_scale) + float(params.baseline_offset_counts)
    gen = rng if rng is not None else np.random.default_rng()
    if params.noise_sigma_counts > 0.0:
        out = out + gen.normal(0.0, float(params.noise_sigma_counts), size=out.shape).astype(np.float32)
    if params.dropout_prob > 0.0:
        keep = gen.random(size=out.shape) >= float(params.dropout_prob)
        out = np.where(keep, out, 0.0)

    out = np.where(active_mask, out, 0.0)
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)


def apply_tactile_perturbation_torch(
    raw_counts_u8: Any,
    params_batch: Any,
    *,
    generator: Any = None,
) -> Any:
    """在 PyTorch 批量张量 ``(N, F, R, C) uint8`` 上施加每环境触觉扰动（严守零死区）。"""
    import torch

    active_mask = raw_counts_u8 > 0
    if not bool(active_mask.any()):
        return torch.zeros_like(raw_counts_u8, dtype=torch.uint8)

    p = params_batch.to(device=raw_counts_u8.device, dtype=torch.float32)
    gain = p[:, 0].view(-1, 1, 1, 1)
    offset = p[:, 1].view(-1, 1, 1, 1)
    sigma = p[:, 2].view(-1, 1, 1, 1)
    dropout = p[:, 3].view(-1, 1, 1, 1)

    out = raw_counts_u8.to(dtype=torch.float32) * gain + offset
    if bool((sigma > 0.0).any()):
        noise = torch.randn(
            out.shape,
            device=out.device,
            dtype=torch.float32,
            generator=generator,
        )
        out = out + noise * sigma
    if bool((dropout > 0.0).any()):
        rand_u = torch.rand(
            out.shape,
            device=out.device,
            dtype=torch.float32,
            generator=generator,
        )
        out = torch.where(rand_u >= dropout, out, torch.zeros_like(out))

    out = torch.where(active_mask, out, torch.zeros_like(out))
    return torch.clamp(torch.round(out), 0.0, 255.0).to(dtype=torch.uint8)


def build_tactile_response_variation_classes() -> tuple[type[Any], type[Any], type[Any]]:
    """在 Arena v0.4.0 运行时内构建 ``(Cfg, Variation, EventTerm)`` 三个类。"""
    try:
        import torch
        from isaaclab.managers import EventTermCfg, ManagerTermBase
        from isaaclab.utils.configclass import configclass
        from isaaclab_arena.variations.uniform_sampler import UniformSamplerCfg
        from isaaclab_arena.variations.variation_base import RunTimeVariationBase, VariationBaseCfg
    except ImportError as exc:
        raise ArenaContractError(
            "isaaclab_arena_not_installed",
            "TactileResponseVariation requires the Isaac Sim 6.2.0 / Arena v0.4.0 runtime",
        ) from exc

    @configclass
    class TactileResponseVariationCfg(VariationBaseCfg):
        """4 维触觉响应扰动配置：``[gain_scale, baseline_offset, noise_sigma, dropout_prob]``。"""

        sampler_cfg: UniformSamplerCfg = field(
            default_factory=lambda: UniformSamplerCfg(
                low=list(DEFAULT_TACTILE_VARIATION_LOW),
                high=list(DEFAULT_TACTILE_VARIATION_HIGH),
            )
        )

    # OmegaConf.structured 解析 dataclass 注解时会查模块 globals，这里显式物化类型对象避免延迟注解 NameError
    TactileResponseVariationCfg.__annotations__["sampler_cfg"] = UniformSamplerCfg
    for _f in TactileResponseVariationCfg.__dataclass_fields__.values():
        if _f.name == "sampler_cfg":
            _f.type = UniformSamplerCfg
        elif _f.name == "enabled":
            _f.type = bool

    class ApplyTactileResponseVariation(ManagerTermBase):
        """在每个环境 reset 时采样触觉扰动向量并写入 ``env._evolabs_tactile_variation``。"""

        def __init__(self, cfg: EventTermCfg, env: Any):
            super().__init__(cfg, env)
            self._sampler = cfg.params["sampler"]
            num_envs = int(env.num_envs)
            device = env.device
            default_vec = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device, dtype=torch.float32)
            env._evolabs_tactile_variation = default_vec.unsqueeze(0).repeat(num_envs, 1)

        def __call__(
            self,
            env: Any,
            env_ids: Any,
            sampler: Any,
        ) -> None:
            if env_ids is None:
                env_ids_t = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
            else:
                env_ids_t = env_ids.to(device=env.device, dtype=torch.long)
            n = int(env_ids_t.numel())
            if n == 0:
                return
            samples = sampler.sample(num_samples=n, env_ids=env_ids_t)
            samples_t = torch.as_tensor(samples, device=env.device, dtype=torch.float32).reshape(n, 4)
            env._evolabs_tactile_variation[env_ids_t] = samples_t

    class TactileResponseVariation(RunTimeVariationBase):
        """绑定到 Evolabs Embodiment 的多指触觉响应扰动。"""

        cfg: TactileResponseVariationCfg

        def __init__(
            self,
            asset_name: str,
            cfg: TactileResponseVariationCfg | None = None,
            name: str = "tactile_response",
        ) -> None:
            super().__init__(
                cfg=cfg if cfg is not None else TactileResponseVariationCfg(),
                name=name,
            )
            self.asset_name = asset_name

        def build_event_cfg(self) -> tuple[str, EventTermCfg]:
            assert self._sampler is not None, (
                f"TactileResponseVariation on '{self.asset_name}' is enabled but no sampler is set."
            )
            event_name = f"{self.asset_name}_{self.name}_variation"
            event_cfg = EventTermCfg(
                func=ApplyTactileResponseVariation,
                mode="reset",
                params={"sampler": self._sampler},
            )
            return event_name, event_cfg

    return TactileResponseVariationCfg, TactileResponseVariation, ApplyTactileResponseVariation


def create_tactile_response_variation(
    asset_name: str,
    *,
    enabled: bool = False,
    low: Sequence[float] = DEFAULT_TACTILE_VARIATION_LOW,
    high: Sequence[float] = DEFAULT_TACTILE_VARIATION_HIGH,
    name: str = "tactile_response",
) -> Any:
    """快捷构造一个 ``TactileResponseVariation`` 实例（供 Embodiment 挂载）。"""
    from isaaclab_arena.variations.uniform_sampler import UniformSamplerCfg

    cfg_cls, var_cls, _ = build_tactile_response_variation_classes()
    cfg = cfg_cls(
        enabled=bool(enabled),
        sampler_cfg=UniformSamplerCfg(low=[float(x) for x in low], high=[float(x) for x in high]),
    )
    return var_cls(asset_name=asset_name, cfg=cfg, name=name)
