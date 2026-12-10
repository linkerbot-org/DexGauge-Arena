"""Lightweight contract types and joint layout constants for VTLA-Bench Arena."""

from __future__ import annotations


class ArenaContractError(RuntimeError):
    """Fail-closed contract error with a stable machine-readable reason code."""

    def __init__(self, reason_code: str, detail: str = "") -> None:
        self.reason_code = reason_code
        self.detail = detail
        msg = f"{reason_code}: {detail}" if detail else reason_code
        super().__init__(msg)


AR508_O6_RIGHT_JOINT_NAMES: tuple[str, ...] = (
    "arm_right_AR5_5_08R_W4C4A6_joint_1",
    "arm_right_AR5_5_08R_W4C4A6_joint_2",
    "arm_right_AR5_5_08R_W4C4A6_joint_3",
    "arm_right_AR5_5_08R_W4C4A6_joint_4",
    "arm_right_AR5_5_08R_W4C4A6_joint_5",
    "arm_right_AR5_5_08R_W4C4A6_joint_6",
    "arm_right_AR5_5_08R_W4C4A6_joint_7",
    "rh_thumb_cmc_pitch",
    "rh_thumb_cmc_yaw",
    "rh_index_mcp_pitch",
    "rh_middle_mcp_pitch",
    "rh_ring_mcp_pitch",
    "rh_pinky_mcp_pitch",
)
