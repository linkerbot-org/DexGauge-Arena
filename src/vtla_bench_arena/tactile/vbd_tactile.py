"""纯标准上游 Newton 1.6.1 VBD 四面体硅胶触觉引擎（零 2D 高斯模糊，零自研 Newton 分支依赖）。

核心物理模型与 ``VTLA-Bench VBD Neo-Hookean substrate model`` 保持完全同源：
1. Gent 公式（邵氏 A 硬度 -> 杨氏模量）与拉梅常数 ``(k_mu, k_lambda)``；
2. Smith et al. (2018) 稳定 Neo-Hookean 本构直接计算四面体硅胶垫对内层刚性 PCB 基板节点的
   弹性法向支撑反力（``sigma = 0``，不引入人为 2D 高斯平滑核）；
3. 单位分解双线性落格将内层 PCB 节点反力精确投影到 ``(rows, cols)`` 电极阵列（力守恒）；
4. 通过标准上游 ``newton.solvers.SolverVBD(..., rigid_compliant_alm=True)`` 与
   ``newton.CollisionPipeline`` 运行，内层 PCB 附着节点采用运动学刚性锚定（``particle_mass = 0``，
   随远节指尖位姿 ``(t_W_F, q_W_F)`` 同步，零胶骨滑移且无需自研 ``add_attachment_particle_body``）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


FINGER_ORDER_L20_NPZ = ("Thumb", "Index", "Middle", "Ring", "Little")
FINGER_ORDER_CANONICAL = ("thumb", "index", "middle", "ring", "pinky")


def youngs_modulus_from_shore_a(shore_a: float) -> float:
    """按经典 Gent 公式将邵氏 A 硬度换算为杨氏模量（Pa）。"""
    sa = float(shore_a)
    if not np.isfinite(sa) or sa < 0.0 or sa > 95.0:
        raise ValueError(f"vbd_shore_a_out_of_range:{shore_a}")
    e_mpa = (0.0981 * (56.0 + 7.62336 * sa)) / (0.137505 * (254.0 - 2.54 * sa))
    return float(e_mpa * 1.0e6)


def lame_from_youngs(youngs_modulus_pa: float, poissons_ratio: float) -> tuple[float, float]:
    """由杨氏模量 ``E`` (Pa) 与泊松比 ``nu`` 计算拉梅常数 ``(k_mu, k_lambda)``。"""
    e_pa = float(youngs_modulus_pa)
    nu = float(poissons_ratio)
    if not np.isfinite(e_pa) or e_pa <= 0.0:
        raise ValueError(f"vbd_youngs_nonpositive:{youngs_modulus_pa}")
    if not np.isfinite(nu) or nu <= 0.0 or nu >= 0.495:
        raise ValueError(f"vbd_poisson_out_of_range:{poissons_ratio}")
    k_mu = e_pa / (2.0 * (1.0 + nu))
    k_lambda = e_pa * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    return float(k_mu), float(k_lambda)


@dataclass(frozen=True)
class VbdElastomerPreset:
    """硅胶指垫材料与 VBD 求解器参数预设。"""

    preset_id: str = "elastomer_shore20a"
    youngs_modulus_pa: float = 300_000.0
    poissons_ratio: float = 0.42
    density_kg_m3: float = 1150.0
    damping: float = 0.02
    friction: float = 0.8
    particle_radius_m: float = 0.0012
    soft_contact_margin_m: float = 0.0015
    full_scale_n: float = 4.0
    deadzone_n: float = 0.002

    @classmethod
    def from_shore_a(cls, shore_a: float, *, preset_id: str | None = None, **kwargs: Any) -> VbdElastomerPreset:
        """按邵氏 A 硬度构建材料预设。"""
        return cls(
            preset_id=preset_id or f"elastomer_shore{int(round(shore_a))}a",
            youngs_modulus_pa=youngs_modulus_from_shore_a(shore_a),
            **kwargs,
        )

    @property
    def lame_parameters(self) -> tuple[float, float]:
        return lame_from_youngs(self.youngs_modulus_pa, self.poissons_ratio)


@dataclass(frozen=True)
class VbdPadGeometry:
    """单指四面体硅胶垫几何、PCB 内层节点与电极阵列布局。"""

    finger_name: str
    vertices_local_m: np.ndarray  # (V, 3) float64
    tets: np.ndarray  # (T, 4) int32, 正定向（det(Dm) > 0）
    anchor_nodes: np.ndarray  # (A,) int32, 刚性粘接于远节骨架的运动学节点
    inner_nodes: np.ndarray  # (I,) int32, 位于内层 PCB 感应面的节点
    inner_uv_m: np.ndarray  # (I, 2) float64, 基板局部 (u, v) 坐标（米）
    n_pcb_local: np.ndarray  # (3,) float64, PCB 指向硅胶外表面的单位法向
    rows: int
    cols: int
    row_extent_m: float
    col_extent_m: float
    dm_inv: np.ndarray  # (T, 3, 3) float64
    rest_volumes_m3: np.ndarray  # (T,) float64


def _precompute_tet_rest_state(
    vertices: np.ndarray,
    tets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """确保所有四面体正定向并预计算 ``Dm^{-1}`` 与静态体积。"""
    verts = np.asarray(vertices, dtype=np.float64)
    tet_arr = np.asarray(tets, dtype=np.int32).copy()
    r0 = verts[tet_arr[:, 0]]
    dm = np.stack(
        [verts[tet_arr[:, 1]] - r0, verts[tet_arr[:, 2]] - r0, verts[tet_arr[:, 3]] - r0],
        axis=-1,
    )
    det = np.linalg.det(dm)
    neg = det < 0.0
    if np.any(neg):
        tet_arr[neg, 2], tet_arr[neg, 3] = tet_arr[neg, 3].copy(), tet_arr[neg, 2].copy()
        r0 = verts[tet_arr[:, 0]]
        dm = np.stack(
            [verts[tet_arr[:, 1]] - r0, verts[tet_arr[:, 2]] - r0, verts[tet_arr[:, 3]] - r0],
            axis=-1,
        )
        det = np.linalg.det(dm)
    if np.any(det <= 1.0e-18):
        raise ValueError(f"vbd_degenerate_tet_detected:min_det={float(det.min())}")
    return tet_arr, np.linalg.inv(dm), det / 6.0


def load_vbd_pads_from_npz(
    npz_path: str | Path,
    *,
    side: str = "right",
    rows: int = 12,
    cols: int = 6,
) -> dict[str, VbdPadGeometry]:
    """从 VTLA-Bench ``l20_vbd_10fingers_medium.npz`` 加载真实五指四面体硅胶垫资产。"""
    path = Path(npz_path)
    if not path.is_file():
        raise FileNotFoundError(f"vbd_bundle_missing:{path}")
    data = np.load(path, allow_pickle=False)
    pads: dict[str, VbdPadGeometry] = {}
    for npz_finger, canon in zip(FINGER_ORDER_L20_NPZ, FINGER_ORDER_CANONICAL):
        prefix = f"{side}__{npz_finger}__"
        verts = np.asarray(data[f"{prefix}vertices"], dtype=np.float64)
        tets_raw = np.asarray(data[f"{prefix}tets"], dtype=np.int32)
        tets, dm_inv, rest_vol = _precompute_tet_rest_state(verts, tets_raw)
        anchor_nodes = np.asarray(data[f"{prefix}anchor_nodes"], dtype=np.int32)
        inner_nodes = np.asarray(data[f"{prefix}inner_nodes"], dtype=np.int32)
        uvt = np.asarray(data[f"{prefix}uvt"], dtype=np.float64)
        n_pcb = np.asarray(data[f"{prefix}n_pcb"], dtype=np.float64).reshape(3)
        n_pcb = n_pcb / np.linalg.norm(n_pcb)
        pads[canon] = VbdPadGeometry(
            finger_name=canon,
            vertices_local_m=verts,
            tets=tets,
            anchor_nodes=anchor_nodes,
            inner_nodes=inner_nodes,
            inner_uv_m=uvt[inner_nodes, :2].copy(),
            n_pcb_local=n_pcb,
            rows=int(rows),
            cols=int(cols),
            row_extent_m=float(data[f"{prefix}pad_row_extent_m"]),
            col_extent_m=float(data[f"{prefix}pad_col_extent_m"]),
            dm_inv=dm_inv,
            rest_volumes_m3=rest_vol,
        )
    return pads


def make_procedural_vbd_pad(
    finger_name: str,
    *,
    rows: int = 10,
    cols: int = 4,
    row_extent_m: float = 0.020,
    col_extent_m: float = 0.012,
    thickness_m: float = 0.004,
    nx: int = 6,
    ny: int = 4,
    nz: int = 2,
) -> VbdPadGeometry:
    """生成参数化矩形四面体硅胶垫（适用 O6 ``10×4`` 或任意无专用网格的灵巧手/夹爪）。"""
    xs = np.linspace(-0.5 * row_extent_m, 0.5 * row_extent_m, nx + 1, dtype=np.float64)
    ys = np.linspace(-0.5 * col_extent_m, 0.5 * col_extent_m, ny + 1, dtype=np.float64)
    zs = np.linspace(0.0, thickness_m, nz + 1, dtype=np.float64)

    verts: list[list[float]] = []
    anchor_ids: list[int] = []

    def _vid(ix: int, iy: int, iz: int) -> int:
        return (ix * (ny + 1) + iy) * (nz + 1) + iz

    for ix, xv in enumerate(xs):
        for iy, yv in enumerate(ys):
            for iz, zv in enumerate(zs):
                idx = len(verts)
                verts.append([float(xv), float(yv), float(zv)])
                if iz == 0:
                    anchor_ids.append(idx)

    tets_list: list[list[int]] = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                v000 = _vid(ix, iy, iz)
                v100 = _vid(ix + 1, iy, iz)
                v010 = _vid(ix, iy + 1, iz)
                v110 = _vid(ix + 1, iy + 1, iz)
                v001 = _vid(ix, iy, iz + 1)
                v101 = _vid(ix + 1, iy, iz + 1)
                v011 = _vid(ix, iy + 1, iz + 1)
                v111 = _vid(ix + 1, iy + 1, iz + 1)
                tets_list.extend(
                    [
                        [v000, v100, v110, v111],
                        [v000, v110, v010, v111],
                        [v000, v010, v011, v111],
                        [v000, v011, v001, v111],
                        [v000, v001, v101, v111],
                        [v000, v101, v100, v111],
                    ]
                )

    verts_arr = np.asarray(verts, dtype=np.float64)
    tets, dm_inv, rest_vol = _precompute_tet_rest_state(verts_arr, np.asarray(tets_list, dtype=np.int32))
    anchor_arr = np.asarray(anchor_ids, dtype=np.int32)
    return VbdPadGeometry(
        finger_name=finger_name,
        vertices_local_m=verts_arr,
        tets=tets,
        anchor_nodes=anchor_arr,
        inner_nodes=anchor_arr.copy(),
        inner_uv_m=verts_arr[anchor_arr, :2].copy(),
        n_pcb_local=np.array([0.0, 0.0, 1.0], dtype=np.float64),
        rows=int(rows),
        cols=int(cols),
        row_extent_m=float(row_extent_m),
        col_extent_m=float(col_extent_m),
        dm_inv=dm_inv,
        rest_volumes_m3=rest_vol,
    )


def compute_neohookean_pcb_forces_np(
    pad: VbdPadGeometry,
    curr_verts: np.ndarray,
    *,
    youngs_modulus_pa: float = 300_000.0,
    poissons_ratio: float = 0.42,
    n_pcb_world: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """按 Smith et al. (2018) 稳定 Neo-Hookean 本构计算内层 PCB 节点法向压应力反力（N）。

    本构满足客观性（刚体旋转不变性）：``curr_verts`` 在世界系时传入旋转后的 ``n_pcb_world``。
    """
    curr = np.asarray(curr_verts, dtype=np.float64)
    if curr.shape != pad.vertices_local_m.shape:
        raise ValueError(f"vbd_vertex_shape_mismatch:{curr.shape}:{pad.vertices_local_m.shape}")
    if not np.isfinite(curr).all():
        raise ValueError("vbd_nonfinite_vertices")

    k_mu, k_lambda = lame_from_youngs(youngs_modulus_pa, poissons_ratio)
    x0 = curr[pad.tets[:, 0]]
    ds = np.stack(
        [curr[pad.tets[:, 1]] - x0, curr[pad.tets[:, 2]] - x0, curr[pad.tets[:, 3]] - x0],
        axis=-1,
    )
    def_grad = ds @ pad.dm_inv
    jac = np.linalg.det(def_grad)

    c0, c1, c2 = def_grad[:, :, 0], def_grad[:, :, 1], def_grad[:, :, 2]
    cof = np.stack([np.cross(c1, c2), np.cross(c2, c0), np.cross(c0, c1)], axis=-1)

    mu_nh = float(k_mu)
    lambda_nh = float(k_lambda) + mu_nh
    alpha = 1.0 + mu_nh / max(abs(lambda_nh), 1.0e-6)
    pk1 = mu_nh * def_grad + (lambda_nh * (jac - alpha))[:, None, None] * cof

    f123 = (-pad.rest_volumes_m3[:, None, None]) * (pk1 @ np.swapaxes(pad.dm_inv, -1, -2))
    f1, f2, f3 = f123[:, :, 0], f123[:, :, 1], f123[:, :, 2]
    f0 = -(f1 + f2 + f3)

    nodal_f = np.zeros_like(curr, dtype=np.float64)
    np.add.at(nodal_f, pad.tets[:, 0], f0)
    np.add.at(nodal_f, pad.tets[:, 1], f1)
    np.add.at(nodal_f, pad.tets[:, 2], f2)
    np.add.at(nodal_f, pad.tets[:, 3], f3)

    normal = np.asarray(pad.n_pcb_local if n_pcb_world is None else n_pcb_world, dtype=np.float64).reshape(3)
    normal = normal / np.linalg.norm(normal)
    inner_forces_n = np.clip(nodal_f[pad.inner_nodes] @ (-normal), 0.0, None)
    return inner_forces_n, jac


def bin_pcb_forces_bilinear(
    pad: VbdPadGeometry,
    inner_forces_n: np.ndarray,
) -> tuple[np.ndarray, tuple[float, float] | None, float]:
    """将内层 PCB 节点反力按单位分解双线性落格至 ``(rows, cols)`` 电极阵列（零 2D 高斯核）。"""
    forces = np.clip(np.asarray(inner_forces_n, dtype=np.float64).reshape(-1), 0.0, None)
    if forces.shape[0] != pad.inner_uv_m.shape[0]:
        raise ValueError(f"vbd_inner_force_count_mismatch:{forces.shape[0]}:{pad.inner_uv_m.shape[0]}")

    grid = np.zeros((pad.rows, pad.cols), dtype=np.float64)
    half_u = 0.5 * pad.row_extent_m
    half_v = 0.5 * pad.col_extent_m
    row_pitch = pad.row_extent_m / pad.rows
    col_pitch = pad.col_extent_m / pad.cols

    u_coord = pad.inner_uv_m[:, 0]
    v_coord = pad.inner_uv_m[:, 1]
    in_pad = (np.abs(u_coord) <= half_u + 1.0e-9) & (np.abs(v_coord) <= half_v + 1.0e-9) & (forces > 0.0)
    if not np.any(in_pad):
        return grid, None, 0.0

    u_acc = u_coord[in_pad]
    v_acc = v_coord[in_pad]
    f_acc = forces[in_pad]

    fr = (u_acc + half_u) / row_pitch - 0.5
    fc = (v_acc + half_v) / col_pitch - 0.5
    r0 = np.floor(fr).astype(np.int32)
    c0 = np.floor(fc).astype(np.int32)
    alpha = fr - r0
    beta = fc - c0

    r0c = np.clip(r0, 0, pad.rows - 1)
    r1c = np.clip(r0 + 1, 0, pad.rows - 1)
    c0c = np.clip(c0, 0, pad.cols - 1)
    c1c = np.clip(c0 + 1, 0, pad.cols - 1)

    np.add.at(grid, (r0c, c0c), f_acc * (1.0 - alpha) * (1.0 - beta))
    np.add.at(grid, (r0c, c1c), f_acc * (1.0 - alpha) * beta)
    np.add.at(grid, (r1c, c0c), f_acc * alpha * (1.0 - beta))
    np.add.at(grid, (r1c, c1c), f_acc * alpha * beta)

    total = float(grid.sum())
    if total <= 1.0e-9:
        return grid, None, 0.0
    r_centers = (np.arange(pad.rows, dtype=np.float64) + 0.5) * row_pitch - half_u
    c_centers = (np.arange(pad.cols, dtype=np.float64) + 0.5) * col_pitch - half_v
    cop_u = float((grid.sum(axis=1) * r_centers).sum() / total)
    cop_v = float((grid.sum(axis=0) * c_centers).sum() / total)
    return grid, (cop_u, cop_v), total


def force_grid_to_uint8(
    force_grid_n: np.ndarray,
    *,
    full_scale_n: float = 4.0,
    deadzone_n: float = 0.002,
) -> np.ndarray:
    """将电极物理压力图（N）映射为 ``uint8`` 触觉计数（0..255），死区内严格归零。"""
    grid = np.asarray(force_grid_n, dtype=np.float64)
    gated = np.where(grid > float(deadzone_n), grid, 0.0)
    scaled = np.clip(gated / max(float(full_scale_n), 1.0e-6), 0.0, 1.0) * 255.0
    return np.rint(scaled).astype(np.uint8)


def _quat_xyzw_to_rotmat(quat_xyzw: np.ndarray) -> np.ndarray:
    x, y, z, w = [float(v) for v in np.asarray(quat_xyzw, dtype=np.float64).reshape(4)]
    n = np.sqrt(x * x + y * y + z * z + w * w)
    if n < 1.0e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


class UpstreamNewtonVbdTactileEngine:
    """基于纯标准上游 Newton 1.6.1 ``SolverVBD`` 的多指硅胶软体触觉引擎。

    不依赖任何自研 Newton 分支补丁：内层 PCB 锚点粒子通过 ``particle_mass = 0`` 运动学锚定于
    远节刚体位姿 ``(t_W_F, q_W_F)``，外层自由硅胶节点由标准 ``SolverVBD(rigid_compliant_alm=True)``
    与 ``CollisionPipeline`` 求解，并通过 Smith 2018 稳定 Neo-Hookean 内基板反力与双线性落格输出
    零 2D 高斯模糊的物理触觉阵列。
    """

    def __init__(
        self,
        pads: Mapping[str, VbdPadGeometry],
        *,
        preset: VbdElastomerPreset = VbdElastomerPreset(),
        pad_initial_poses_w: Mapping[str, tuple[Sequence[float], Sequence[float]]] | None = None,
        indenter_specs: Sequence[Mapping[str, Any]] = (),
        iterations: int = 10,
        device: str = "cuda:0",
    ) -> None:
        import newton
        import warp as wp

        wp.init()
        self._newton = newton
        self._wp = wp
        self.device = device
        self.preset = preset
        self.finger_names = tuple(pads.keys())
        self.pads = dict(pads)

        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        k_mu, k_lambda = preset.lame_parameters

        self._pad_offsets: dict[str, tuple[int, int]] = {}
        self._pad_poses_w: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._particle_to_pad_np: list[int] = []

        for pad_idx, fname in enumerate(self.finger_names):
            pad = self.pads[fname]
            if pad_initial_poses_w and fname in pad_initial_poses_w:
                t_w = np.asarray(pad_initial_poses_w[fname][0], dtype=np.float64).reshape(3)
                q_w = np.asarray(pad_initial_poses_w[fname][1], dtype=np.float64).reshape(4)
            else:
                t_w = np.array([pad_idx * 0.08, 0.0, 0.02], dtype=np.float64)
                q_w = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
            self._pad_poses_w[fname] = (t_w, q_w)
            rot = _quat_xyzw_to_rotmat(q_w)
            verts_w = pad.vertices_local_m @ rot.T + t_w[None, :]

            p_offset = int(builder.particle_count)
            anchor_set = set(int(i) for i in pad.anchor_nodes.tolist())
            v_count = int(pad.vertices_local_m.shape[0])
            per_v_mass = float(pad.rest_volumes_m3.sum() * preset.density_kg_m3 / max(1, v_count))
            masses = [0.0 if i in anchor_set else per_v_mass for i in range(v_count)]
            builder.add_particles(
                pos=[tuple(p) for p in verts_w.tolist()],
                vel=[(0.0, 0.0, 0.0)] * v_count,
                mass=masses,
                radius=[preset.particle_radius_m] * v_count,
            )
            # 显式清除锚点粒子的 ACTIVE 标志，确保 SolverVBD 严格将其视为运动学边界（0.0mm 滑移）
            for local_aid in pad.anchor_nodes.tolist():
                builder.particle_flags[p_offset + int(local_aid)] = 0

            for tet in pad.tets.tolist():
                builder.add_tetrahedron(
                    p_offset + int(tet[0]),
                    p_offset + int(tet[1]),
                    p_offset + int(tet[2]),
                    p_offset + int(tet[3]),
                    k_mu=float(k_mu),
                    k_lambda=float(k_lambda),
                    k_damp=float(preset.damping),
                )
            self._pad_offsets[fname] = (p_offset, v_count)
            self._particle_to_pad_np.extend([pad_idx] * v_count)

        self._indenter_body_ids: list[int] = []
        for spec in indenter_specs:
            pos = tuple(float(v) for v in spec["pos"])
            quat = tuple(float(v) for v in spec.get("quat_xyzw", (0.0, 0.0, 0.0, 1.0)))
            is_kin = bool(spec.get("kinematic", True))
            b = builder.add_body(
                xform=wp.transform(wp.vec3(*pos), wp.quat(*quat)),
                mass=0.0 if is_kin else float(spec.get("mass", 0.1)),
            )
            if is_kin:
                builder.body_flags[b] = int(newton.BodyFlags.KINEMATIC)
            cfg = newton.ModelBuilder.ShapeConfig(
                density=0.0 if is_kin else 1000.0,
                mu=float(preset.friction),
            )
            builder.add_shape_sphere(b, radius=float(spec.get("radius", 0.006)), cfg=cfg)
            self._indenter_body_ids.append(int(b))

        builder.color()
        self.model = builder.finalize(device=device)
        self.pipeline = newton.CollisionPipeline(self.model, soft_contact_margin=float(preset.soft_contact_margin_m))
        self.solver = newton.solvers.SolverVBD(
            self.model,
            iterations=int(iterations),
            rigid_compliant_alm=True,
        )
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self.contacts = self.pipeline.contacts()
        self._particle_to_pad = np.asarray(self._particle_to_pad_np, dtype=np.int32)
        self._last_pad_contact_counts = np.zeros(len(self.finger_names), dtype=np.int32)

    def set_indenter_pose(self, indenter_index: int, pos_w: Sequence[float], quat_xyzw: Sequence[float] = (0, 0, 0, 1)) -> None:
        """设置运动学压头（或外部物体刚体代理）的世界位姿。"""
        bid = self._indenter_body_ids[int(indenter_index)]
        bq = self.state_0.body_q.numpy()
        bq[bid, 0:3] = np.asarray(pos_w, dtype=np.float32)
        bq[bid, 3:7] = np.asarray(quat_xyzw, dtype=np.float32)
        self.state_0.body_q.assign(bq)
        self.state_1.body_q.assign(bq)

    def set_finger_poses_w(self, poses_w: Mapping[str, tuple[Sequence[float], Sequence[float]]]) -> None:
        """按远节刚体位姿更新各指尖内层 PCB 运动学锚点粒子位置（零胶骨滑移）。"""
        pq = self.state_0.particle_q.numpy()
        pqd = self.state_0.particle_qd.numpy()
        for fname, (pos, quat) in poses_w.items():
            if fname not in self._pad_offsets:
                continue
            t_w = np.asarray(pos, dtype=np.float64).reshape(3)
            q_w = np.asarray(quat, dtype=np.float64).reshape(4)
            self._pad_poses_w[fname] = (t_w, q_w)
            rot = _quat_xyzw_to_rotmat(q_w)
            pad = self.pads[fname]
            p_off, _ = self._pad_offsets[fname]
            anc_local = pad.vertices_local_m[pad.anchor_nodes]
            anc_w = (anc_local @ rot.T + t_w[None, :]).astype(np.float32)
            global_ids = p_off + pad.anchor_nodes
            pq[global_ids] = anc_w
            pqd[global_ids] = 0.0
        self.state_0.particle_q.assign(pq)
        self.state_0.particle_qd.assign(pqd)

    def step(self, dt: float = 1.0 / 240.0, substeps: int = 1) -> None:
        """执行 ``substeps`` 个标准上游 Newton 1.6.1 ``SolverVBD`` 物理子步并统计每指软接触数。"""
        self._last_pad_contact_counts[:] = 0
        for _ in range(int(substeps)):
            self.state_0.clear_forces()
            self.pipeline.collide(self.state_0, self.contacts)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, float(dt))
            self.state_0, self.state_1 = self.state_1, self.state_0
            sc_count = int(self.contacts.soft_contact_count.numpy()[0])
            if sc_count > 0:
                pids = self.contacts.soft_contact_particle.numpy()[:sc_count]
                valid = (pids >= 0) & (pids < len(self._particle_to_pad))
                if np.any(valid):
                    pad_ids = self._particle_to_pad[pids[valid]]
                    for pid in pad_ids:
                        self._last_pad_contact_counts[int(pid)] += 1
        self._wp.synchronize()

    def read_tactile(self, *, gate_by_soft_contact: bool = True) -> dict[str, dict[str, Any]]:
        """读取全部手指的物理压力图（N）、uint8 计数阵列与压力中心 CoP（零 2D 高斯核）。"""
        pq = self.state_0.particle_q.numpy().astype(np.float64)
        out: dict[str, dict[str, Any]] = {}
        for pad_idx, fname in enumerate(self.finger_names):
            pad = self.pads[fname]
            p_off, v_count = self._pad_offsets[fname]
            curr_verts = pq[p_off : p_off + v_count]
            _, q_w = self._pad_poses_w[fname]
            n_pcb_w = _quat_xyzw_to_rotmat(q_w) @ pad.n_pcb_local
            inner_f, jac = compute_neohookean_pcb_forces_np(
                pad,
                curr_verts,
                youngs_modulus_pa=self.preset.youngs_modulus_pa,
                poissons_ratio=self.preset.poissons_ratio,
                n_pcb_world=n_pcb_w,
            )
            soft_cnt = int(self._last_pad_contact_counts[pad_idx])
            if gate_by_soft_contact and soft_cnt <= 0:
                inner_f = np.zeros_like(inner_f)
            grid_n, cop_uv, total_n = bin_pcb_forces_bilinear(pad, inner_f)
            grid_u8 = force_grid_to_uint8(
                grid_n,
                full_scale_n=self.preset.full_scale_n,
                deadzone_n=self.preset.deadzone_n,
            )
            out[fname] = {
                "force_grid_n": grid_n,
                "taxel_uint8": grid_u8,
                "total_force_n": total_n,
                "peak_taxel_uint8": int(grid_u8.max()),
                "cop_uv_m": cop_uv,
                "soft_contact_count": soft_cnt,
                "min_tet_jacobian": float(jac.min()),
            }
        return out
