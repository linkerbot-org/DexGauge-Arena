#!/usr/bin/env python3
"""实机 GPU 验证：纯标准上游 Newton 1.6.1 SolverVBD 零高斯硅胶触觉引擎（Arena v0.4.0 容器内运行）。

验证两套资产：
1. 五指参数化 O6 10×4 硅胶垫：空载零漂、单指局部压痕、零指间串扰、偏心压头 CoP 空间追踪、
   邵氏硬度单调性（Shore 40A > Shore 20A）、卸载归零；
2. 真实 L20 五指高精四面体硅胶资产 ``l20_vbd_10fingers_medium.npz``（5×8640 = 43,200 四面体）
   在纯标准上游 Newton 1.6.1 ``SolverVBD(rigid_compliant_alm=True)`` 下的实机压痕响应与步耗。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from vtla_bench_arena.tactile.vbd_tactile import (
    FINGER_ORDER_CANONICAL,
    UpstreamNewtonVbdTactileEngine,
    VbdElastomerPreset,
    load_vbd_pads_from_npz,
    make_procedural_vbd_pad,
)


def _run_o6_five_finger_suite() -> dict[str, Any]:
    pads = {f: make_procedural_vbd_pad(f, rows=10, cols=4) for f in FINGER_ORDER_CANONICAL}
    poses = {f: ([i * 0.08, 0.0, 0.02], [0.0, 0.0, 0.0, 1.0]) for i, f in enumerate(FINGER_ORDER_CANONICAL)}
    # 压头初始位于 index 指（x = 0.08m）正上方高空
    indenter_r = 0.005
    preset_20 = VbdElastomerPreset.from_shore_a(20.0, full_scale_n=4.0, deadzone_n=0.002)
    eng = UpstreamNewtonVbdTactileEngine(
        pads,
        preset=preset_20,
        pad_initial_poses_w=poses,
        indenter_specs=[{"pos": (0.08, 0.0, 0.06), "radius": indenter_r, "kinematic": True}],
        iterations=12,
    )

    # 阶段 1：空载静置
    eng.step(dt=1.0 / 240.0, substeps=10)
    idle = eng.read_tactile()
    idle_max_u8 = max(v["peak_taxel_uint8"] for v in idle.values())

    # 阶段 2：食指中心下压 1.5mm（硅胶顶面 z = 0.024m -> 压头底面压至 0.0225m -> 球心 z = 0.0275m）
    t0 = time.perf_counter()
    for k in range(20):
        z_cur = 0.030 - (k + 1) / 20.0 * 0.0025
        eng.set_indenter_pose(0, (0.08, 0.0, z_cur))
        eng.step(dt=1.0 / 240.0, substeps=2)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / 40.0
    center = eng.read_tactile()
    center_index_n = float(center["index"]["total_force_n"])
    center_index_u8 = int(center["index"]["peak_taxel_uint8"])
    center_cop = center["index"]["cop_uv_m"]
    crosstalk_max_u8 = max(
        int(center[f]["peak_taxel_uint8"]) for f in FINGER_ORDER_CANONICAL if f != "index"
    )

    # 阶段 3：撤回卸载 -> 应严格归零
    eng.set_indenter_pose(0, (0.08, 0.0, 0.06))
    eng.step(dt=1.0 / 240.0, substeps=25)
    unload = eng.read_tactile()
    unload_max_u8 = max(v["peak_taxel_uint8"] for v in unload.values())

    # 阶段 4：偏心 +4mm 下压（x = 0.084m），验证 CoP 空间定位精确随压头移动
    for k in range(20):
        z_cur = 0.030 - (k + 1) / 20.0 * 0.0025
        eng.set_indenter_pose(0, (0.084, 0.0, z_cur))
        eng.step(dt=1.0 / 240.0, substeps=2)
    shifted = eng.read_tactile()
    shifted_cop = shifted["index"]["cop_uv_m"]

    # 阶段 5：Shore 40A 同深度下压单调性验证
    preset_40 = VbdElastomerPreset.from_shore_a(40.0, full_scale_n=4.0, deadzone_n=0.002)
    eng40 = UpstreamNewtonVbdTactileEngine(
        {"index": pads["index"]},
        preset=preset_40,
        pad_initial_poses_w={"index": poses["index"]},
        indenter_specs=[{"pos": (0.08, 0.0, 0.06), "radius": indenter_r, "kinematic": True}],
        iterations=12,
    )
    for k in range(20):
        z_cur = 0.030 - (k + 1) / 20.0 * 0.0025
        eng40.set_indenter_pose(0, (0.08, 0.0, z_cur))
        eng40.step(dt=1.0 / 240.0, substeps=2)
    shore40_index_n = float(eng40.read_tactile()["index"]["total_force_n"])

    cop_shift_mm = (
        round((shifted_cop[0] - center_cop[0]) * 1000.0, 3)
        if (center_cop is not None and shifted_cop is not None)
        else None
    )
    passed = (
        idle_max_u8 == 0
        and crosstalk_max_u8 == 0
        and unload_max_u8 == 0
        and center_index_n > 0.05
        and center_index_u8 > 0
        and cop_shift_mm is not None
        and cop_shift_mm > 1.5
        and shore40_index_n > center_index_n
    )
    return {
        "passed": passed,
        "idle_max_uint8": idle_max_u8,
        "crosstalk_other_4_fingers_max_uint8": crosstalk_max_u8,
        "unload_max_uint8": unload_max_u8,
        "center_index_total_force_n": round(center_index_n, 4),
        "center_index_peak_uint8": center_index_u8,
        "center_cop_uv_mm": [round(v * 1000.0, 3) for v in center_cop] if center_cop else None,
        "shifted_cop_uv_mm": [round(v * 1000.0, 3) for v in shifted_cop] if shifted_cop else None,
        "cop_shift_u_mm": cop_shift_mm,
        "shore20a_force_n": round(center_index_n, 4),
        "shore40a_force_n": round(shore40_index_n, 4),
        "step_ms_per_substep": round(elapsed_ms, 3),
    }


def _run_real_l20_five_finger_suite(repo_root: Path) -> dict[str, Any]:
    from vtla_bench_arena.remote_assets import PublicAssetManifest, resolve_public_asset
    manifest = PublicAssetManifest.load(repo_root / "assets" / "public_assets.lock.json")
    bundle = resolve_public_asset(manifest.get("l20_vbd_10fingers_medium"), local_roots=[repo_root])
    pads = load_vbd_pads_from_npz(bundle, side="right", rows=12, cols=6)
    poses = {f: ([i * 0.08, 0.0, 0.05], [0.0, 0.0, 0.0, 1.0]) for i, f in enumerate(FINGER_ORDER_CANONICAL)}

    # 计算右食指硅胶外表面沿法向 n_pcb 的最外点，将运动学压头精确对准外表面压入 1.5mm
    idx_pad = pads["index"]
    idx_origin = np.asarray(poses["index"][0], dtype=np.float64)
    n_pcb = idx_pad.n_pcb_local
    proj = idx_pad.vertices_local_m @ n_pcb
    outer_center_local = idx_pad.vertices_local_m[proj >= np.percentile(proj, 95)].mean(axis=0)
    outer_center_w = idx_origin + outer_center_local
    indenter_r = 0.006
    start_pos = outer_center_w + n_pcb * (indenter_r + 0.004)
    # 压入 0.8mm（L20 硅胶层约 2mm，避免极限压穿导致薄层单元翻转）
    press_pos = outer_center_w + n_pcb * (indenter_r - 0.0008)

    preset = VbdElastomerPreset.from_shore_a(20.0, full_scale_n=4.0, deadzone_n=0.002)
    eng = UpstreamNewtonVbdTactileEngine(
        pads,
        preset=preset,
        pad_initial_poses_w=poses,
        indenter_specs=[{"pos": tuple(start_pos.tolist()), "radius": indenter_r, "kinematic": True}],
        iterations=10,
    )
    total_verts = sum(p.vertices_local_m.shape[0] for p in pads.values())
    total_tets = sum(p.tets.shape[0] for p in pads.values())

    eng.step(dt=1.0 / 240.0, substeps=6)
    idle = eng.read_tactile()
    idle_max_u8 = max(v["peak_taxel_uint8"] for v in idle.values())

    t0 = time.perf_counter()
    for k in range(15):
        alpha = (k + 1) / 15.0
        pos = (1.0 - alpha) * start_pos + alpha * press_pos
        eng.set_indenter_pose(0, pos.tolist())
        eng.step(dt=1.0 / 240.0, substeps=2)
    step_ms = (time.perf_counter() - t0) * 1000.0 / 30.0
    pressed = eng.read_tactile()
    idx_res = pressed["index"]
    crosstalk = max(int(pressed[f]["peak_taxel_uint8"]) for f in FINGER_ORDER_CANONICAL if f != "index")

    passed = (
        idle_max_u8 == 0
        and crosstalk == 0
        and float(idx_res["total_force_n"]) > 0.02
        and int(idx_res["peak_taxel_uint8"]) > 0
        and float(idx_res["min_tet_jacobian"]) > 0.0
    )
    return {
        "passed": passed,
        "total_vertices_5_fingers": total_verts,
        "total_tets_5_fingers": total_tets,
        "idle_max_uint8": idle_max_u8,
        "crosstalk_other_4_fingers_max_uint8": crosstalk,
        "index_soft_contacts": int(idx_res["soft_contact_count"]),
        "index_total_force_n": round(float(idx_res["total_force_n"]), 4),
        "index_peak_uint8": int(idx_res["peak_taxel_uint8"]),
        "index_min_tet_jacobian": round(float(idx_res["min_tet_jacobian"]), 4),
        "step_ms_per_substep": round(step_ms, 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify pure upstream Newton 1.6.1 VBD tactile engine on GPU")
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    import newton
    import warp as wp

    o6_res = _run_o6_five_finger_suite()
    l20_res = _run_real_l20_five_finger_suite(args.repo_root)
    summary = {
        "newton_version": getattr(newton, "__version__", "unknown"),
        "warp_version": getattr(wp, "__version__", "unknown"),
        "all_passed": bool(o6_res["passed"] and l20_res["passed"]),
        "o6_procedural_5fingers": o6_res,
        "l20_real_npz_5fingers": l20_res,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
