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
from vtla_bench_arena.embodiments.ar508_o30_embodiment import (
    O30_BIMANUAL_54DOF_JOINTS,
    O30_LIFT_INIT_POS,
    O30_RIGHT_27DOF_JOINTS,
    O30_TACTILE_GRID_SHAPE,
)
from vtla_bench_arena.plugin import (
    DEFAULT_MANIFEST_PATH,
    ENVIRONMENT_NAME,
    L20_ENVIRONMENT_NAME,
    O30_ENVIRONMENT_NAME,
    PLUGIN_NAME,
    VTLABenchAR508L20Cfg,
    VTLABenchAR508L20Environment,
    VTLABenchAR508O30Cfg,
    VTLABenchAR508O30Environment,
    VTLABenchAR508O6Cfg,
    VTLABenchAR508O6Environment,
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
    assert set(info["environments"]) == {ENVIRONMENT_NAME, L20_ENVIRONMENT_NAME, O30_ENVIRONMENT_NAME}

    l20_cfg = VTLABenchAR508L20Cfg()
    validate_plugin_cfg(l20_cfg)
    with pytest.raises(ValueError, match="unsupported_l20_mode"):
        validate_plugin_cfg(VTLABenchAR508L20Cfg(mode="invalid"))
    assert len(L20_BIMANUAL_46DOF_JOINTS) == 46
    assert len(L20_RIGHT_23DOF_JOINTS) == 23
    assert abs(L20_LIFT_INIT_POS - 0.296) < 1e-6

    o30_cfg = VTLABenchAR508O30Cfg()
    validate_plugin_cfg(o30_cfg)
    with pytest.raises(ValueError, match="unsupported_o30_mode"):
        validate_plugin_cfg(VTLABenchAR508O30Cfg(mode="invalid"))
    assert len(O30_BIMANUAL_54DOF_JOINTS) == 54
    assert len(O30_RIGHT_27DOF_JOINTS) == 27
    assert O30_TACTILE_GRID_SHAPE == (10, 7)
    assert abs(O30_LIFT_INIT_POS - 0.2810126) < 1e-6

    lock = json.loads(DEFAULT_MANIFEST_PATH.read_text("utf-8"))
    assert lock["hf_dataset_url"] == "https://huggingface.co/datasets/luban-arena/DexGaugeAsset"
    training = lock["training_dataset"]
    assert training["hf_url"] == "https://huggingface.co/datasets/luban-arena/DexGaugeDataset"
    assert training["modelscope_url"] == "https://modelscope.cn/datasets/luban-arena/DexGaugeDataset"
    assert training["embodiments"] == ["ar508_l20", "ar508_o6", "ar508_o30"]
    assert training["total_episodes"] == 1050
    manifest = PublicAssetManifest.load(DEFAULT_MANIFEST_PATH)
    expected_ids = {
        "ar508_o6_right_rl",
        "ar508_l20_bimanual",
        "ar508_o30_bimanual",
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


def test_plugin_build_wires_scene_tuple_and_task_arguments(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import inspect
    import sys
    from types import ModuleType, SimpleNamespace

    import vtla_bench_arena.embodiments.ar508_l20_embodiment as l20_mod
    import vtla_bench_arena.embodiments.ar508_o30_embodiment as o30_mod
    import vtla_bench_arena.embodiments.ar508_o6_embodiment as o6_mod
    import vtla_bench_arena.remote_assets as remote_mod
    import vtla_bench_arena.scenes.tabletop_scene as scene_mod
    import vtla_bench_arena.tasks.tabletop_grasp_task as task_mod

    assert VTLABenchAR508O6Environment._legacy_argparse_cfg_type is VTLABenchAR508O6Cfg
    assert VTLABenchAR508L20Environment._legacy_argparse_cfg_type is VTLABenchAR508L20Cfg
    assert VTLABenchAR508O30Environment._legacy_argparse_cfg_type is VTLABenchAR508O30Cfg

    dummy_usd = tmp_path / "robot.usd"
    dummy_usd.write_bytes(b"usd")
    monkeypatch.setattr(remote_mod.VTLAPublicUsdSource, "to_local_usd_path", lambda self: str(dummy_usd))

    real_scene_sig = inspect.signature(scene_mod.build_evolabs_tabletop_scene)
    real_task_sig = inspect.signature(task_mod.build_ar508_tabletop_grasp_task)
    real_o6_sig = inspect.signature(o6_mod.build_ar508_o6_right_embodiment)
    real_l20_sig = inspect.signature(l20_mod.build_ar508_l20_embodiment)
    real_o30_sig = inspect.signature(o30_mod.build_ar508_o30_embodiment)

    def _fake_scene(*args, **kwargs):
        real_scene_sig.bind(*args, **kwargs)
        return ("scene_obj", "bg_obj", "target_obj")

    def _fake_task(*args, **kwargs):
        bound = real_task_sig.bind(*args, **kwargs)
        return ("task_obj", bound.arguments["target_object"], bound.arguments["background_scene"])

    def _fake_o6(*args, **kwargs):
        real_o6_sig.bind(*args, **kwargs)
        return "o6_embodiment"

    def _fake_l20(*args, **kwargs):
        real_l20_sig.bind(*args, **kwargs)
        return "l20_embodiment"

    def _fake_o30(*args, **kwargs):
        real_o30_sig.bind(*args, **kwargs)
        return "o30_embodiment"

    monkeypatch.setattr(scene_mod, "build_evolabs_tabletop_scene", _fake_scene)
    monkeypatch.setattr(task_mod, "build_ar508_tabletop_grasp_task", _fake_task)
    monkeypatch.setattr(o6_mod, "build_ar508_o6_right_embodiment", _fake_o6)
    monkeypatch.setattr(l20_mod, "build_ar508_l20_embodiment", _fake_l20)
    monkeypatch.setattr(o30_mod, "build_ar508_o30_embodiment", _fake_o30)

    arena_pkg = ModuleType("isaaclab_arena")
    envs_pkg = ModuleType("isaaclab_arena.environments")
    env_mod = ModuleType("isaaclab_arena.environments.isaaclab_arena_environment")
    env_mod.IsaacLabArenaEnvironment = lambda **kw: SimpleNamespace(**kw)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "isaaclab_arena", arena_pkg)
    monkeypatch.setitem(sys.modules, "isaaclab_arena.environments", envs_pkg)
    monkeypatch.setitem(sys.modules, "isaaclab_arena.environments.isaaclab_arena_environment", env_mod)

    o6_env = VTLABenchAR508O6Environment().build(VTLABenchAR508O6Cfg())
    assert o6_env.name == ENVIRONMENT_NAME
    assert o6_env.scene == "scene_obj"
    assert o6_env.task == ("task_obj", "target_obj", "bg_obj")

    l20_env = VTLABenchAR508L20Environment().build(VTLABenchAR508L20Cfg())
    assert l20_env.name == L20_ENVIRONMENT_NAME
    assert l20_env.scene == "scene_obj"
    assert l20_env.task == ("task_obj", "target_obj", "bg_obj")

    o30_env = VTLABenchAR508O30Environment().build(VTLABenchAR508O30Cfg())
    assert o30_env.name == O30_ENVIRONMENT_NAME
    assert o30_env.scene == "scene_obj"
    assert o30_env.task == ("task_obj", "target_obj", "bg_obj")


def test_ar508_curobo_config_and_kinematics_urdf_resolution() -> None:
    import xml.etree.ElementTree as ET

    from vtla_bench_arena.kinematics.ar508_curobo import (
        AR508R_CUROBO_BASE_LINK,
        AR508R_CUROBO_EE_LINK,
        AR508R_CUROBO_JOINT_NAMES,
        build_ar508_curobo_robot_dict,
        resolve_ar508_curobo_paths,
    )

    yaml_path, urdf_path = resolve_ar508_curobo_paths()
    assert yaml_path == (REPO_ROOT / "configs/curobo/ar5_08r_curobo.yaml").resolve()
    assert urdf_path == (REPO_ROOT / "configs/curobo/ar5_08r_kinematics.urdf").resolve()

    robot_dict = build_ar508_curobo_robot_dict(REPO_ROOT)
    kin = robot_dict["robot_cfg"]["kinematics"]
    assert kin["urdf_path"] == str(urdf_path)
    assert kin["asset_root_path"] == str(REPO_ROOT.resolve())
    assert kin["base_link"] == AR508R_CUROBO_BASE_LINK
    assert AR508R_CUROBO_EE_LINK in kin["tool_frames"]
    assert tuple(kin["cspace"]["joint_names"]) == AR508R_CUROBO_JOINT_NAMES

    urdf_root = ET.parse(urdf_path).getroot()
    link_names = {el.attrib["name"] for el in urdf_root.findall("link")}
    revolute_joints = [el.attrib["name"] for el in urdf_root.findall("joint") if el.attrib.get("type") == "revolute"]
    assert AR508R_CUROBO_BASE_LINK in link_names
    assert AR508R_CUROBO_EE_LINK in link_names
    assert tuple(revolute_joints) == AR508R_CUROBO_JOINT_NAMES
    assert not urdf_root.findall(".//mesh")

    dockerfile_text = (REPO_ROOT / "docker/Dockerfile").read_text("utf-8")
    assert "COPY --chown=isaaclab:isaaclab configs /workspace/vtla_bench_arena/configs" in dockerfile_text

    license_first_line = (REPO_ROOT / "LICENSE").read_text("utf-8").splitlines()[0]
    assert "Apache License" in license_first_line and not license_first_line.startswith("#")
