"""VTLA-Bench 对外公开资产拉取器（兼容 NVIDIA IsaacLab-Arena ``UsdSource`` 与 SHA-256 强校验）。

解析优先级（本地优先，缺失自动拉取）：
1. 本地路径覆盖：``VTLA_BENCH_ASSET_ROOT`` 环境变量或调用方传入的 ``local_roots``（如本仓路径）；
2. 本地缓存目录：``VTLA_BENCH_CACHE_DIR``（默认 ``~/.cache/vtla_bench_arena``）；
3. 远端按序拉取：优先 Hugging Face Dataset 锁定 revision URL，失败回退至
   ``https://assets.bench.luban.tech/...`` 镜像直链；下载过程原子写盘并严格校验 SHA-256
   （校验失败 fail-closed 并清理损坏临时文件）。
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


ENV_ASSET_ROOT = "VTLA_BENCH_ASSET_ROOT"
ENV_CACHE_DIR = "VTLA_BENCH_CACHE_DIR"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "vtla_bench_arena"

try:
    from isaaclab_arena.assets.sources.base import UsdSource as _UsdSourceBase
except Exception:

    class _UsdSourceBase:  # type: ignore[no-redef]
        def to_local_usd_path(self) -> str:
            raise NotImplementedError


def sha256_file(path: Path) -> str:
    """流式计算文件 SHA-256（小写十六进制）。"""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class PublicAssetSpec:
    """单个公开资产的锁定元信息（本地相对路径、远端镜像与 SHA-256）。"""

    asset_id: str
    rel_path: str
    repo_rel_path: str
    sha256: str
    size_bytes: int
    hf_url: str = ""
    mirror_url: str = ""

    @classmethod
    def from_dict(cls, asset_id: str, raw: Mapping[str, Any]) -> PublicAssetSpec:
        return cls(
            asset_id=asset_id,
            rel_path=str(raw["rel_path"]),
            repo_rel_path=str(raw.get("repo_rel_path", raw["rel_path"])),
            sha256=str(raw["sha256"]).lower(),
            size_bytes=int(raw.get("size_bytes", 0)),
            hf_url=str(raw.get("hf_url", "")),
            mirror_url=str(raw.get("mirror_url", "")),
        )


@dataclass(frozen=True)
class PublicAssetManifest:
    """公开资产锁定清单（对应 ``public_assets.lock.json``）。"""

    schema: str
    version: str
    assets: Mapping[str, PublicAssetSpec]

    @classmethod
    def load(cls, path: str | Path) -> PublicAssetManifest:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        assets = {
            aid: PublicAssetSpec.from_dict(aid, entry)
            for aid, entry in raw.get("assets", {}).items()
        }
        return cls(
            schema=str(raw.get("schema", "evolabs.vtla_bench.public_assets.v1")),
            version=str(raw.get("version", "0.4.0")),
            assets=assets,
        )

    def get(self, asset_id: str) -> PublicAssetSpec:
        if asset_id not in self.assets:
            raise KeyError(f"unknown_public_asset_id:{asset_id}")
        return self.assets[asset_id]


def _is_usable_url(url: str) -> bool:
    u = url.strip()
    if not (u.startswith("https://") or u.startswith("http://")):
        return False
    # 拒绝未替换的模板占位符（如 <org> / <revision>）
    return "<" not in u and ">" not in u


def _verify_sha256_or_raise(path: Path, expected_sha256: str, asset_id: str) -> None:
    if not expected_sha256:
        return
    actual = sha256_file(path)
    if actual != expected_sha256.lower():
        raise ValueError(
            f"asset_sha256_mismatch:{asset_id}:expected={expected_sha256.lower()}:actual={actual}"
        )


def _download_atomic(url: str, dest: Path, *, expected_sha256: str, asset_id: str, timeout_s: float) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + f".part.{os.getpid()}")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "vtla-bench-arena/0.4.0"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp, tmp.open("wb") as out:
            while True:
                buf = resp.read(1024 * 1024)
                if not buf:
                    break
                out.write(buf)
        _verify_sha256_or_raise(tmp, expected_sha256, asset_id)
        os.replace(tmp, dest)
        return dest
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def resolve_public_asset(
    spec: PublicAssetSpec,
    *,
    local_roots: Sequence[str | Path] = (),
    cache_dir: str | Path | None = None,
    timeout_s: float = 60.0,
) -> Path:
    """解析公开资产本地路径：本地优先 → 缓存命中 → HF/镜像自动下载并强校验 SHA-256。"""
    candidate_roots: list[Path] = []
    env_root = os.environ.get(ENV_ASSET_ROOT, "").strip()
    if env_root:
        candidate_roots.append(Path(env_root))
    candidate_roots.extend(Path(r) for r in local_roots)

    for root in candidate_roots:
        for rel in (spec.rel_path, spec.repo_rel_path):
            cand = root / rel
            if cand.is_file():
                _verify_sha256_or_raise(cand, spec.sha256, spec.asset_id)
                return cand.resolve()

    resolved_cache = Path(
        cache_dir
        if cache_dir is not None
        else os.environ.get(ENV_CACHE_DIR, "").strip() or DEFAULT_CACHE_DIR
    )
    cached_file = resolved_cache / spec.rel_path
    if cached_file.is_file():
        if not spec.sha256 or sha256_file(cached_file) == spec.sha256:
            return cached_file.resolve()
        cached_file.unlink()

    urls = [u for u in (spec.hf_url, spec.mirror_url) if _is_usable_url(u)]
    if not urls:
        raise FileNotFoundError(
            f"public_asset_unavailable_offline_and_no_remote_url:{spec.asset_id}"
        )

    errors: list[str] = []
    for url in urls:
        try:
            return _download_atomic(
                url,
                cached_file,
                expected_sha256=spec.sha256,
                asset_id=spec.asset_id,
                timeout_s=timeout_s,
            ).resolve()
        except ValueError:
            # SHA-256 校验失败直接 fail-closed，不静默忽略篡改或损坏文件
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            errors.append(f"{url} -> {type(exc).__name__}: {exc}")

    raise RuntimeError(f"public_asset_download_failed:{spec.asset_id}:{' | '.join(errors)}")


class VTLAPublicUsdSource(_UsdSourceBase):
    """符合 NVIDIA IsaacLab-Arena ``UsdSource`` 接口的 VTLA-Bench 公开资产加载器。"""

    def __init__(
        self,
        spec: PublicAssetSpec,
        *,
        local_roots: Sequence[str | Path] = (),
        cache_dir: str | Path | None = None,
        timeout_s: float = 60.0,
    ) -> None:
        self.spec = spec
        self._local_roots = tuple(Path(r) for r in local_roots)
        self._cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._timeout_s = float(timeout_s)
        self._resolved: str | None = None

    def to_local_usd_path(self) -> str:
        """返回经 SHA-256 校验后的本地 USD 路径（首次解析后自动缓存）。"""
        if self._resolved is None:
            path = resolve_public_asset(
                self.spec,
                local_roots=self._local_roots,
                cache_dir=self._cache_dir,
                timeout_s=self._timeout_s,
            )
            self._resolved = str(path)
        return self._resolved
