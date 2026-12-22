"""Offline unit tests for DexGauge VBD elastomer tactile engine and Arena plugin."""

from __future__ import annotations

import hashlib
import http.server
import json
import socketserver
import threading
import tomllib
from pathlib import Path

import numpy as np
import pytest

from vtla_bench_arena.embodiments.ar508_l20_embodiment import (
    L20_BIMANUAL_46DOF_JOINTS,
    L20_LIFT_INIT_POS,
    L20_RIGHT_23DOF_JOINTS,
)
from vtla_bench_arena.plugin import (
    DEFAULT_MANIFEST_PATH,
    ENVIRONMENT_NAME,
    L20_ENVIRONMENT_NAME,
    PLUGIN_NAME,
    VTLABenchAR508L20Cfg,
    VTLABenchAR508O6Cfg,
    register_vtla_bench_plugin,
    validate_plugin_cfg,
)
from vtla_bench_arena.remote_assets import (
    PublicAssetManifest,
    PublicAssetSpec,
    VTLAPublicUsdSource,
    resolve_public_asset,
)
from vtla_bench_arena.tactile.vbd_tactile import (
    VbdElastomerPreset,
    bin_pcb_forces_bilinear,
    compute_neohookean_pcb_forces_np,
    force_grid_to_uint8,
    lame_from_youngs,
    make_procedural_vbd_pad,
    youngs_modulus_from_shore_a,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _serve_dir(directory: Path) -> tuple[socketserver.TCPServer, int]:
    class _QuietHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(directory), **kwargs)

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    server = socketserver.TCPServer(("127.0.0.1", 0), _QuietHandler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port


def test_gent_shore_a_and_neohookean_zero_gaussian_binning() -> None:
    e20 = youngs_modulus_from_shore_a(20.0)
    e40 = youngs_modulus_from_shore_a(40.0)
    assert e40 > e20 > 0.0
    mu, lam = lame_from_youngs(e20, 0.42)
    assert mu > 0.0 and lam > 0.0

    pad = make_procedural_vbd_pad("index", rows=10, cols=4)
    f_idle, jac_idle = compute_neohookean_pcb_forces_np(pad, pad.vertices_local_m)
    assert float(f_idle.max()) < 1.0e-10
    assert np.allclose(jac_idle, 1.0, atol=1.0e-9)

    deformed = pad.vertices_local_m.copy()
    mask_pos_u = (deformed[:, 2] > 0.0) & (deformed[:, 0] > 0.003)
    deformed[mask_pos_u, 2] *= 0.70
    f_press, jac_press = compute_neohookean_pcb_forces_np(pad, deformed)
    assert float(f_press.sum()) > 1.0e-3
    assert float(jac_press.min()) > 0.0

    grid, cop, total = bin_pcb_forces_bilinear(pad, f_press)
    assert grid.shape == (10, 4)
    assert cop is not None and cop[0] > 0.002
    assert np.isclose(float(grid.sum()), total, rtol=1.0e-6)
    assert float(grid[0, :].max()) < 1.0e-12

    u8 = force_grid_to_uint8(grid, full_scale_n=4.0, deadzone_n=0.002)
    assert int(u8.max()) > 0 and int(u8[0, :].max()) == 0

    rot_x90 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    f_rot, _ = compute_neohookean_pcb_forces_np(
        pad,
        deformed @ rot_x90.T + np.array([0.4, -0.2, 1.1]),
        n_pcb_world=rot_x90 @ pad.n_pcb_local,
    )
    assert np.allclose(f_rot, f_press, atol=1.0e-9)

    p20 = VbdElastomerPreset.from_shore_a(20.0)
    p40 = VbdElastomerPreset.from_shore_a(40.0)
    f20, _ = compute_neohookean_pcb_forces_np(pad, deformed, youngs_modulus_pa=p20.youngs_modulus_pa)
    f40, _ = compute_neohookean_pcb_forces_np(pad, deformed, youngs_modulus_pa=p40.youngs_modulus_pa)
    assert float(f40.sum()) > float(f20.sum())


def test_arena_plugin_entrypoint_and_public_manifest() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text("utf-8"))
    assert pyproject["project"]["entry-points"]["isaaclab_arena.plugins"][PLUGIN_NAME] == "vtla_bench_arena.plugin"

    cfg = VTLABenchAR508O6Cfg()
    validate_plugin_cfg(cfg)
    with pytest.raises(ValueError, match="unsupported_tactile_backend"):
        validate_plugin_cfg(VTLABenchAR508O6Cfg(tactile_backend="invalid"))

    info = register_vtla_bench_plugin()
    assert info["plugin"] == PLUGIN_NAME
    assert info["environment"] == ENVIRONMENT_NAME
    assert set(info["environments"]) == {ENVIRONMENT_NAME, L20_ENVIRONMENT_NAME}

    l20_cfg = VTLABenchAR508L20Cfg()
    validate_plugin_cfg(l20_cfg)
    with pytest.raises(ValueError, match="unsupported_l20_mode"):
        validate_plugin_cfg(VTLABenchAR508L20Cfg(mode="invalid"))
    assert len(L20_BIMANUAL_46DOF_JOINTS) == 46
    assert len(L20_RIGHT_23DOF_JOINTS) == 23
    assert abs(L20_LIFT_INIT_POS - 0.296) < 1e-6

    lock = json.loads(DEFAULT_MANIFEST_PATH.read_text("utf-8"))
    assert lock["hf_dataset_url"] == "https://huggingface.co/datasets/luban-arena/DexGaugeAsset"
    training = lock["training_dataset"]
    assert training["hf_url"] == "https://huggingface.co/datasets/luban-arena/DexGaugeDataset"
    assert training["modelscope_url"] == "https://modelscope.cn/datasets/luban-arena/DexGaugeDataset"
    manifest = PublicAssetManifest.load(DEFAULT_MANIFEST_PATH)
    expected_ids = {
        "ar508_o6_right_rl",
        "ar508_l20_bimanual",
        "l20_vbd_10fingers_medium",
        "mimic-o6-tennis-ball",
        "evolabs-screw-jar-80",
        "evolabs-snack-box-213",
    }
    assert expected_ids.issubset(set(manifest.assets.keys()))
    for aid, spec in manifest.assets.items():
        assert len(spec.sha256) == 64, aid
        assert spec.size_bytes > 0, aid
        assert spec.hf_url == f"{lock['hf_dataset_url']}/resolve/{lock['hf_revision']}/{spec.repo_rel_path}", aid
        assert spec.repo_rel_path == spec.rel_path, aid


def test_remote_usd_source_download_fallback_and_sha256_check(tmp_path: Path) -> None:
    web_root = tmp_path / "www"
    web_root.mkdir()
    payload = b"public-usd-payload"
    good_sha = hashlib.sha256(payload).hexdigest()
    (web_root / "robot.usd").write_bytes(payload)

    server, port = _serve_dir(web_root)
    try:
        spec = PublicAssetSpec(
            asset_id="test_robot",
            rel_path="robots/robot.usd",
            repo_rel_path="missing/robot.usd",
            sha256=good_sha,
            size_bytes=len(payload),
            hf_url=f"http://127.0.0.1:{port}/404.usd",
            mirror_url=f"http://127.0.0.1:{port}/robot.usd",
        )
        src = VTLAPublicUsdSource(spec, cache_dir=tmp_path / "cache")
        resolved = Path(src.to_local_usd_path())
        assert resolved.is_file() and resolved.read_bytes() == payload

        bad = PublicAssetSpec(
            asset_id="bad_robot",
            rel_path="robots/bad.usd",
            repo_rel_path="missing/bad.usd",
            sha256="0" * 64,
            size_bytes=len(payload),
            hf_url=f"http://127.0.0.1:{port}/robot.usd",
            mirror_url="",
        )
        with pytest.raises(ValueError, match="asset_sha256_mismatch"):
            resolve_public_asset(bad, cache_dir=tmp_path / "cache")
    finally:
        server.shutdown()
        server.server_close()
