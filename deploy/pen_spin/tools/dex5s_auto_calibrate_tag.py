#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""Dex5S 腕部 AprilTag -> palm_link 静态轻触自动标定工具。

原理：
  无需对准任何刻度线，也无需机械手自己夹住笔。
  机械手自动摆出 5 个静态造型（平掌 + L 型靠槽），操作者只需捏住笔尾将笔杆
  轻贴/轻靠在掌心和手指表面保持 1 秒。脚本同步采集 22 维真实电机编码器角度与
  相机原始腕部 tag 坐标系下的笔位姿，通过 MuJoCo 精确几何接触距离优化，
  自动反解腕部 tag 到 palm_link 的刚体变换 (DEX5S_TAG_IN_PALM_POS / QUAT)。

常用命令（在 wuji-mjlab 根目录运行，先启动 pen_world_observer.py --port 5556）：
  PYTHONPATH=deploy/pen_spin /home/psy/miniforge3/envs/unitree_deploy/bin/python \\
    deploy/pen_spin/tools/dex5s_auto_calibrate_tag.py \\
    --bundle third_party/dex5s-pen-spin-deploy/generated/deploy/dex5s-ctx1126-supermimic-t1-emf-u0800 \\
    --backend real --wire-convention urdf20261103 --dds-interface lo \\
    --observer-endpoint tcp://127.0.0.1:5556
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import select
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[3]
PEN_SPIN_ROOT = Path(__file__).resolve().parents[1]
DEPLOY_ROOT = REPO_ROOT / "third_party" / "dex5s-pen-spin-deploy"

for _p in (str(PEN_SPIN_ROOT), str(DEPLOY_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from deploy.dex5s_pen_spin.lib.core import Bundle, rotation_wxyz  # noqa: E402
from deploy.dex5s_pen_spin.lib.hand_driver import Dex5SHandDriver, TargetGuard  # noqa: E402
from deploy.dex5s_pen_spin.lib.simulation import MockHandDriver, MujocoHandDriver  # noqa: E402
from lib.dex5s_tag_frame import DEX5S_TAG_IN_PALM_POS, DEX5S_TAG_IN_PALM_QUAT  # noqa: E402
from lib.math_utils import normalize_quat, quat_apply, quat_inv, quat_mul  # noqa: E402
from lib.pen_frame import TRACKING_IN_SOURCE_QUAT, source_to_tracking  # noqa: E402


def tracking_to_source(quat: np.ndarray) -> np.ndarray:
    return normalize_quat(quat_mul(np.asarray(quat, dtype=np.float64), quat_inv(TRACKING_IN_SOURCE_QUAT)))

CAD_NOMINAL_TAG_POS = np.array([0.00163, -0.0537, 0.0250], dtype=np.float64)
CAD_NOMINAL_TAG_QUAT = np.array([0.7071067811865476, 0.0, 0.0, -0.7071067811865476], dtype=np.float64)


@dataclass(frozen=True)
class CalibrationPoseSpec:
    key: str
    title_zh: str
    hand_desc_zh: str
    placement_zh: str
    direction_zh: str
    geometry_role_zh: str
    joint_overrides: dict[str, float]
    contact_groups: tuple[str, ...]
    expected_axis_palm: tuple[float, float, float]  # unit vector of recommended +X (A_top) shaft direction in palm_link


CALIBRATION_POSES: tuple[CalibrationPoseSpec, ...] = (
    CalibrationPoseSpec(
        key="flat_palm_center",
        title_zh="平掌 — 笔杆横贴「掌心中央」",
        hand_desc_zh="五指完全摊平（掌心朝上）",
        placement_zh=(
            "用手捏住笔尾（不要挡住笔身二维码和手腕二维码），\n"
            "               将笔杆横着轻压紧贴在【掌心中央】，不需要对准任何刻度。"
        ),
        direction_zh="横放：推荐笔的 +X (A_top) 端朝向【大拇指方向 (+X)】并贴平掌面（头尾反 180° 也可求解，终端会实时提示）",
        geometry_role_zh="锁死掌心近端 Z 高度",
        joint_overrides={},
        contact_groups=("palm",),
        expected_axis_palm=(1.0, 0.0, 0.0),
    ),
    CalibrationPoseSpec(
        key="flat_fingertips",
        title_zh="平掌 — 笔杆横贴「食指/中指远端指腹」",
        hand_desc_zh="五指保持摊平",
        placement_zh=(
            "保持轻扶笔尾，将笔杆横着轻压紧贴在【食指、中指远端指腹】上，\n"
            "               让笔杆同时靠稳在两根手指的指腹表面。"
        ),
        direction_zh="横放：推荐笔的 +X (A_top) 端朝向【大拇指方向 (+X)】并贴平指腹（避免翘起）",
        geometry_role_zh="锁死远端 Z 高度 → 与步骤 1 精确解耦俯仰角 (pitch)",
        joint_overrides={},
        contact_groups=("fingers_3",),
        expected_axis_palm=(1.0, 0.0, 0.0),
    ),
    CalibrationPoseSpec(
        key="flat_outer_side",
        title_zh="平掌 — 笔杆纵贴「无名指/小指外侧」",
        hand_desc_zh="五指保持摊平",
        placement_zh=(
            "保持轻扶笔尾，将笔杆顺着手指方向（纵着）轻压紧贴在\n"
            "               【无名指/小指及掌心外侧边缘】。"
        ),
        direction_zh="纵放：推荐笔的 +X (A_top) 端朝向【指尖方向 (+Y)】并贴平掌面（头尾反 180° 也可求解）",
        geometry_role_zh="锁死 -X 外侧高度 → 与拇指侧一起精确解耦横滚角 (roll)",
        joint_overrides={},
        contact_groups=("outer_side",),
        expected_axis_palm=(0.0, 1.0, 0.0),
    ),
    CalibrationPoseSpec(
        key="l_corner_fingers",
        title_zh="L 型靠槽 — 笔杆推进「掌心 + 三指竖墙」直角",
        hand_desc_zh="食指、中指、无名指自动向上弯起约 70° 形成挡墙（掌心和拇指平放）",
        placement_zh=(
            "将笔杆横着轻轻推进【掌心底面】与【弯起的三根手指根部】形成的\n"
            "               L 型直角槽里，让笔杆同时紧贴底面和竖起的手指挡墙。"
        ),
        direction_zh="横放靠槽：推荐笔的 +X (A_top) 端朝向【大拇指方向 (+X)】，紧贴直槽并保持水平",
        geometry_role_zh="同时锁死前后位置 (Y) 与掌心高度 (Z)",
        joint_overrides={
            "right_index_finger_roll1_joint": 1.20,
            "right_middle_finger_roll1_joint": 1.20,
            "right_ring_finger_roll1_joint": 1.20,
        },
        contact_groups=("palm", "fingers_3"),
        expected_axis_palm=(1.0, 0.0, 0.0),
    ),
    CalibrationPoseSpec(
        key="l_corner_thumb",
        title_zh="L 型靠槽 — 笔杆推进「掌心 + 拇指侧墙」直角",
        hand_desc_zh="大拇指自动向上抬起形成侧挡墙（其余四指摊平）",
        placement_zh=(
            "将笔杆纵着轻轻推进【掌心底面】与【竖起的大拇指内侧】形成的\n"
            "               L 型直角槽里，让笔杆同时紧贴掌心和大拇指内侧。"
        ),
        direction_zh="纵放靠槽：推荐笔的 +X (A_top) 端朝向【指尖方向 (+Y)】，贴平掌心靠紧拇指内侧",
        geometry_role_zh="同时锁死左右位置 (X) 与掌心高度 (Z)",
        joint_overrides={
            "right_thumb_roll_joint": -1.10,
            "right_thumb_yaw1_joint": 0.05,
            "right_thumb_yaw2_joint": -0.25,
        },
        contact_groups=("palm", "thumb"),
        expected_axis_palm=(0.0, 1.0, 0.0),
    ),
)

POSE_SPEC_BY_KEY = {spec.key: spec for spec in CALIBRATION_POSES}


@dataclass
class RecordedPoseSample:
    key: str
    contact_groups: tuple[str, ...]
    q_measured: np.ndarray     # float64 (22,)
    pos_tag: np.ndarray        # float64 (3,) raw pen origin in wrist-tag frame (m)
    quat_tag_wxyz: np.ndarray  # float64 (4,) raw source pen quat in wrist-tag frame (wxyz)
    num_frames: int
    pos_std_mm: float
    ang_std_deg: float


def build_pose_target(bundle: Bundle, spec: CalibrationPoseSpec, margin: float = 0.03) -> np.ndarray:
    """Build a safe 22-DoF joint target strictly inside bundle limits."""
    lo = bundle.limits[:, 0] + margin
    hi = bundle.limits[:, 1] - margin
    lo = np.minimum(lo, bundle.limits[:, 1])
    hi = np.maximum(hi, lo)
    q = np.clip(np.zeros(22, dtype=np.float32), lo, hi)
    for jname, val in spec.joint_overrides.items():
        if jname in bundle.joint_names:
            i = bundle.joint_names.index(jname)
            q[i] = float(np.clip(val, lo[i], hi[i]))
    return q.astype(np.float32)


def lift_tag_to_palm_tracking(
    pos_tag: np.ndarray,
    quat_tag_wxyz: np.ndarray,
    tag_in_palm_pos: np.ndarray,
    tag_in_palm_quat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact dex5s_pose_bridge transform: wrist-tag source pose -> palm_link tracking pose."""
    q_tp = normalize_quat(np.asarray(tag_in_palm_quat, dtype=np.float64))
    p_tp = np.asarray(tag_in_palm_pos, dtype=np.float64)
    pos_palm = p_tp + quat_apply(q_tp, np.asarray(pos_tag, dtype=np.float64))
    quat_palm_src = normalize_quat(quat_mul(q_tp, np.asarray(quat_tag_wxyz, dtype=np.float64)))
    quat_palm_trk = normalize_quat(source_to_tracking(quat_palm_src))
    return pos_palm, quat_palm_trk


def compute_shaft_angles(
    quat_palm_trk_wxyz: np.ndarray,
    expected_axis_palm: tuple[float, float, float] | np.ndarray | None = None,
) -> dict[str, float | bool]:
    """Compute pen shaft (+X = A_top) orientation metrics in palm_link frame.

    Returns:
      - tilt_deg: elevation out of the palm XY plane in [-90, +90] deg (0 = perfectly flat)
      - signed_axis_err_deg: angle [0, 180] deg between +X shaft and expected_axis_palm
      - line_axis_err_deg: undirected line angle [0, 90] deg (invariant to 180-deg flip)
      - flipped_180: True if signed_axis_err_deg > 90 deg (pen head/tail reversed)
    """
    axis = rotation_wxyz(quat_palm_trk_wxyz)[:, 0]
    axis = axis / max(1e-9, float(np.linalg.norm(axis)))
    tilt_deg = float(np.rad2deg(np.arcsin(np.clip(axis[2], -1.0, 1.0))))
    if expected_axis_palm is None:
        return {
            "tilt_deg": tilt_deg,
            "signed_axis_err_deg": float("nan"),
            "line_axis_err_deg": float("nan"),
            "flipped_180": False,
        }
    ref = np.asarray(expected_axis_palm, dtype=np.float64)
    ref = ref / max(1e-9, float(np.linalg.norm(ref)))
    dot = float(np.clip(np.dot(axis, ref), -1.0, 1.0))
    signed_err = float(np.rad2deg(np.arccos(dot)))
    line_err = float(np.rad2deg(np.arccos(abs(dot))))
    return {
        "tilt_deg": tilt_deg,
        "signed_axis_err_deg": signed_err,
        "line_axis_err_deg": line_err,
        "flipped_180": bool(dot < 0.0),
    }


def _format_angle_status(ang: dict[str, float | bool]) -> str:
    tilt = float(ang["tilt_deg"])
    serr = float(ang["signed_axis_err_deg"])
    lerr = float(ang["line_axis_err_deg"])
    flipped = bool(ang["flipped_180"])
    tilt_tag = "⚠翘起" if abs(tilt) > 10.0 else "✓平"
    if not np.isfinite(serr):
        return f"贴平倾角={tilt:+4.1f}°({tilt_tag})"
    if flipped:
        dir_tag = f"↔头尾反180°(轴偏{lerr:4.1f}°)"
    elif serr <= 20.0:
        dir_tag = f"✓正向(误差{serr:4.1f}°)"
    else:
        dir_tag = f"⚠偏斜{serr:4.1f}°"
    return f"贴平倾角={tilt:+4.1f}°({tilt_tag}) | 方向:{dir_tag}"


def invert_palm_tracking_to_tag(
    pos_palm: np.ndarray,
    quat_palm_trk_wxyz: np.ndarray,
    tag_in_palm_pos: np.ndarray,
    tag_in_palm_quat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of lift_tag_to_palm_tracking (supports bridged :5555 streams too)."""
    q_tp = normalize_quat(np.asarray(tag_in_palm_quat, dtype=np.float64))
    p_tp = np.asarray(tag_in_palm_pos, dtype=np.float64)
    q_pt = quat_inv(q_tp)
    pos_tag = quat_apply(q_pt, np.asarray(pos_palm, dtype=np.float64) - p_tp)
    quat_palm_src = normalize_quat(tracking_to_source(np.asarray(quat_palm_trk_wxyz, dtype=np.float64)))
    quat_tag = normalize_quat(quat_mul(q_pt, quat_palm_src))
    return pos_tag, quat_tag


def robust_pose_average(
    positions: np.ndarray,
    quats_wxyz: np.ndarray,
    *,
    mad_sigma: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, float, float, int]:
    """Outlier-rejected median position and antipodal-aligned mean quaternion."""
    pos_arr = np.asarray(positions, dtype=np.float64)
    quat_arr = np.asarray(quats_wxyz, dtype=np.float64)
    if len(pos_arr) == 0:
        raise ValueError("empty pose sample window")

    med = np.median(pos_arr, axis=0)
    dists = np.linalg.norm(pos_arr - med, axis=1)
    mad = float(np.median(dists))
    thresh = max(0.002, mad_sigma * 1.4826 * mad)
    inliers = dists <= thresh
    if int(inliers.sum()) < max(1, len(pos_arr) // 3):
        inliers = np.ones(len(pos_arr), dtype=bool)

    pos_in = pos_arr[inliers]
    quat_in = quat_arr[inliers].copy()
    for i in range(len(quat_in)):
        quat_in[i] = normalize_quat(quat_in[i])
    ref_q = quat_in[0]
    for i in range(len(quat_in)):
        if float(np.dot(quat_in[i], ref_q)) < 0.0:
            quat_in[i] = -quat_in[i]

    mean_pos = np.median(pos_in, axis=0)
    mean_quat = normalize_quat(np.mean(quat_in, axis=0))
    pos_std_mm = float(np.sqrt(np.mean(np.sum((pos_in - mean_pos) ** 2, axis=1))) * 1000.0)
    dots = np.clip(np.abs(quat_in @ mean_quat), 0.0, 1.0)
    angs_deg = np.rad2deg(2.0 * np.arccos(dots))
    ang_std_deg = float(np.sqrt(np.mean(angs_deg**2)))
    return mean_pos, mean_quat, pos_std_mm, ang_std_deg, int(inliers.sum())


class HandContactGeometry:
    """Exact MuJoCo collision signed-distance evaluator between pen shaft and hand links."""

    def __init__(self, bundle: Bundle):
        self.bundle = bundle
        self.model = mujoco.MjModel.from_binary_path(str(bundle.directory / "scene.mjb"))
        self.data = mujoco.MjData(self.model)
        joints = [self.model.joint("robot/" + n) for n in bundle.joint_names]
        self.qids = [int(j.qposadr[0]) for j in joints]
        self.palm_id = self.model.body("robot/palm_link").id
        self.pen_body_id = self.model.body("object/cube").id
        self.obj_qid = int(self.model.joint("object/cube_freejoint").qposadr[0])
        fixed = np.asarray(bundle.config["fixed_palm_pose_world_xyzw"], dtype=np.float64)
        self.data.mocap_pos[0] = fixed[:3]
        self.data.mocap_quat[0] = fixed[[6, 3, 4, 5]]

        # Pen shaft cylinder geom only (excludes decorative tag cubes at ends)
        self.pen_geoms = [
            g for g in range(self.model.ngeom)
            if self.model.geom_bodyid[g] == self.pen_body_id and self.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER
        ]
        if not self.pen_geoms:
            self.pen_geoms = [
                g for g in range(self.model.ngeom)
                if self.model.geom_bodyid[g] == self.pen_body_id and self.model.geom_contype[g] != 0
            ]

        # Hand collision geoms grouped by anatomical region
        self.all_hand_geoms: list[int] = []
        self.groups: dict[str, list[int]] = {
            "palm": [],
            "thumb": [],
            "fingers_3": [],
            "outer_side": [],
            "all": [],
        }
        for g in range(self.model.ngeom):
            bid = int(self.model.geom_bodyid[g])
            if bid in (0, self.pen_body_id):
                continue
            if int(self.model.geom_contype[g]) == 0:
                continue
            bname = self.model.body(bid).name.lower()
            self.all_hand_geoms.append(g)
            self.groups["all"].append(g)
            if "palm_link" in bname:
                self.groups["palm"].append(g)
                self.groups["outer_side"].append(g)
            elif "thumb" in bname:
                self.groups["thumb"].append(g)
            elif any(f in bname for f in ("index", "middle", "ring")):
                self.groups["fingers_3"].append(g)
                if "ring" in bname:
                    self.groups["outer_side"].append(g)
            elif "little" in bname:
                self.groups["outer_side"].append(g)

    def set_state(self, q_measured: np.ndarray, pos_palm: np.ndarray, quat_palm_trk_wxyz: np.ndarray) -> None:
        self.data.qpos[self.qids] = np.asarray(q_measured, dtype=np.float64)
        mujoco.mj_forward(self.model, self.data)
        rp = self.data.xmat[self.palm_id].reshape(3, 3)
        pp = self.data.xpos[self.palm_id]
        world_r = rp @ rotation_wxyz(quat_palm_trk_wxyz)
        quat_w = np.empty(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quat_w, world_r.ravel())
        self.data.qpos[self.obj_qid : self.obj_qid + 7] = np.r_[pp + rp @ np.asarray(pos_palm, dtype=np.float64), quat_w]
        mujoco.mj_forward(self.model, self.data)

    def min_signed_distance_mm(self, group: str = "all") -> tuple[float, str]:
        geoms = self.groups.get(group, self.all_hand_geoms)
        best_d = 1e9
        best_body = ""
        for pg in self.pen_geoms:
            for hg in geoms:
                d = float(mujoco.mj_geomDistance(self.model, self.data, pg, hg, 0.25, None))
                if d < best_d:
                    best_d = d
                    best_body = self.model.body(int(self.model.geom_bodyid[hg])).name
        return best_d * 1000.0, best_body

    def evaluate_sample_mm(
        self,
        sample: RecordedPoseSample,
        tag_in_palm_pos: np.ndarray,
        tag_in_palm_quat: np.ndarray,
    ) -> dict[str, Any]:
        pos_palm, quat_trk = lift_tag_to_palm_tracking(
            sample.pos_tag, sample.quat_tag_wxyz, tag_in_palm_pos, tag_in_palm_quat
        )
        self.set_state(sample.q_measured, pos_palm, quat_trk)
        group_dists = {}
        for grp in sample.contact_groups:
            d_mm, body = self.min_signed_distance_mm(grp)
            group_dists[grp] = (d_mm, body)
        all_mm, all_body = self.min_signed_distance_mm("all")
        spec = POSE_SPEC_BY_KEY.get(sample.key)
        ang = compute_shaft_angles(quat_trk, None if spec is None else spec.expected_axis_palm)
        return {
            "key": sample.key,
            "pos_palm_mm": pos_palm * 1000.0,
            "group_dists": group_dists,
            "all_min_mm": all_mm,
            "all_min_body": all_body,
            "angles": ang,
        }


def _apply_delta_se3(
    base_pos: np.ndarray,
    base_quat_wxyz: np.ndarray,
    delta_t_m: np.ndarray,
    delta_rotvec_rad: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compose left-perturbation (in palm_link frame) on top of (base_pos, base_quat)."""
    # Rotate around the wrist-tag origin in palm frame so translation & rotation are cleanly decoupled
    r_delta = Rotation.from_rotvec(delta_rotvec_rad)
    q_xyzw = r_delta.as_quat()
    q_delta_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
    new_pos = np.asarray(base_pos, dtype=np.float64) + np.asarray(delta_t_m, dtype=np.float64)
    new_quat = normalize_quat(quat_mul(q_delta_wxyz, np.asarray(base_quat_wxyz, dtype=np.float64)))
    return new_pos, new_quat


def _quat_diff_euler_deg(q_old_wxyz: np.ndarray, q_new_wxyz: np.ndarray) -> np.ndarray:
    """Return relative XYZ Euler angles (roll, pitch, yaw in palm frame, deg) from old to new."""
    q_rel = normalize_quat(quat_mul(normalize_quat(q_new_wxyz), quat_inv(normalize_quat(q_old_wxyz))))
    r = Rotation.from_quat([q_rel[1], q_rel[2], q_rel[3], q_rel[0]])
    return r.as_euler("xyz", degrees=True)


def solve_tag_in_palm_calibration(
    geom: HandContactGeometry,
    samples: list[RecordedPoseSample],
    *,
    init_pos: np.ndarray = DEX5S_TAG_IN_PALM_POS,
    init_quat: np.ndarray = DEX5S_TAG_IN_PALM_QUAT,
    fit_yaw: bool = False,
    rot_reg_mm_per_rad: float = 3.0,
) -> dict[str, Any]:
    """Solve for optimal DEX5S_TAG_IN_PALM_POS & QUAT minimizing contact-surface residuals."""
    if len(samples) < 2:
        raise ValueError(f"至少需要 2 个静态接触姿势才能求解标定，当前仅采集到 {len(samples)} 个。")

    init_pos = np.asarray(init_pos, dtype=np.float64)
    init_quat = normalize_quat(np.asarray(init_quat, dtype=np.float64))

    def _run_from_start(start_pos: np.ndarray, start_quat: np.ndarray):
        def _unpack(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            dt_m = x[:3] * 1e-3  # optimize in mm for crisp Jacobian scaling
            if fit_yaw:
                dr = np.deg2rad(x[3:6])
            else:
                dr = np.deg2rad(np.array([x[3], x[4], 0.0], dtype=np.float64))
            return _apply_delta_se3(start_pos, start_quat, dt_m, dr)

        def _residuals(x: np.ndarray) -> np.ndarray:
            cand_pos, cand_quat = _unpack(x)
            res: list[float] = []
            for s in samples:
                pos_palm, quat_trk = lift_tag_to_palm_tracking(s.pos_tag, s.quat_tag_wxyz, cand_pos, cand_quat)
                geom.set_state(s.q_measured, pos_palm, quat_trk)
                for grp in s.contact_groups:
                    d_mm, _ = geom.min_signed_distance_mm(grp)
                    res.append(d_mm)
                # Global non-penetration constraint across all 23 collision geoms
                d_all_mm, _ = geom.min_signed_distance_mm("all")
                res.append(2.0 * min(0.0, d_all_mm))
            # Weak rotation prior relative to CAD nominal (keeps unobservable tilt/yaw physically bounded)
            rel_deg = _quat_diff_euler_deg(CAD_NOMINAL_TAG_QUAT, cand_quat)
            res.extend((rot_reg_mm_per_rad * np.deg2rad(rel_deg)).tolist())
            return np.asarray(res, dtype=np.float64)

        dim = 6 if fit_yaw else 5
        lb = np.array([-35.0, -35.0, -35.0] + ([-15.0, -15.0, -15.0] if fit_yaw else [-15.0, -15.0]), dtype=np.float64)
        ub = -lb
        opt = least_squares(
            _residuals,
            x0=np.zeros(dim, dtype=np.float64),
            bounds=(lb, ub),
            method="trf",
            loss="soft_l1",
            f_scale=2.0,
            diff_step=1e-2,
            max_nfev=200,
        )
        sol_pos, sol_quat = _unpack(opt.x)
        # Evaluate pure contact-surface RMS error (excluding regularizer)
        evals = [geom.evaluate_sample_mm(s, sol_pos, sol_quat) for s in samples]
        contact_errs = [d_mm for ev in evals for (d_mm, _) in ev["group_dists"].values()]
        pen_errs = [min(0.0, ev["all_min_mm"]) for ev in evals]
        rms_mm = float(np.sqrt(np.mean(np.square(contact_errs))))
        score = rms_mm + 0.5 * float(np.sqrt(np.mean(np.square(pen_errs))))
        return score, rms_mm, sol_pos, sol_quat, evals, opt

    before_evals = [geom.evaluate_sample_mm(s, init_pos, init_quat) for s in samples]
    before_errs = [d_mm for ev in before_evals for (d_mm, _) in ev["group_dists"].values()]
    before_rms_mm = float(np.sqrt(np.mean(np.square(before_errs))))

    # Multi-start from BOTH current config and CAD nominal
    candidates = [
        _run_from_start(init_pos, init_quat),
        _run_from_start(CAD_NOMINAL_TAG_POS, CAD_NOMINAL_TAG_QUAT),
    ]
    candidates.sort(key=lambda item: item[0])
    _, after_rms_mm, best_pos, best_quat, after_evals, best_opt = candidates[0]

    delta_pos_mm = (best_pos - init_pos) * 1000.0
    delta_euler_deg = _quat_diff_euler_deg(init_quat, best_quat)
    cad_euler_deg = _quat_diff_euler_deg(CAD_NOMINAL_TAG_QUAT, best_quat)

    warnings_zh: list[str] = []
    if float(np.linalg.norm(delta_pos_mm)) > 30.0:
        warnings_zh.append(f"平移修正幅度较大 ({np.linalg.norm(delta_pos_mm):.1f} mm > 30 mm)，请确认采样时未挡码或松动。")
    if float(np.max(np.abs(cad_euler_deg))) > 10.0:
        warnings_zh.append(f"相对 CAD 倾角偏大 ({np.round(cad_euler_deg, 1)}° > 10°)，请检查腕部 tag 是否贴歪。")
    if after_rms_mm > 3.0:
        warnings_zh.append(f"标定后贴合残差偏高 (RMS={after_rms_mm:.2f} mm > 3.0 mm)，建议重采未贴紧的姿势。")

    return {
        "init_pos": init_pos,
        "init_quat": init_quat,
        "pos": best_pos,
        "quat": best_quat,
        "delta_pos_mm": delta_pos_mm,
        "delta_euler_deg": delta_euler_deg,
        "cad_euler_deg": cad_euler_deg,
        "before_rms_mm": before_rms_mm,
        "after_rms_mm": after_rms_mm,
        "before_evals": before_evals,
        "after_evals": after_evals,
        "warnings_zh": warnings_zh,
        "nfev": int(best_opt.nfev),
    }


def _transform_matrix(pos: np.ndarray, quat_wxyz: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rotation_wxyz(quat_wxyz)
    T[:3, 3] = np.asarray(pos, dtype=np.float64)
    return T


def write_calibration_files(
    tag_frame_py: Path,
    tag_transform_json: Path,
    pos: np.ndarray,
    quat_wxyz: np.ndarray,
    *,
    note: str = "",
) -> None:
    """Update DEX5S_TAG_IN_PALM_POS/QUAT in dex5s_tag_frame.py and dex5s_tag_transform.json."""
    pos = np.asarray(pos, dtype=np.float64)
    quat = normalize_quat(np.asarray(quat_wxyz, dtype=np.float64))
    today = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    # 1. Update dex5s_tag_frame.py in-place
    text = tag_frame_py.read_text(encoding="utf-8")
    pos_line = f"DEX5S_TAG_IN_PALM_POS = np.array([{pos[0]:.6f}, {pos[1]:.6f}, {pos[2]:.6f}])"
    quat_line = f"DEX5S_TAG_IN_PALM_QUAT = np.array([{quat[0]:.8f}, {quat[1]:.8f}, {quat[2]:.8f}, {quat[3]:.8f}])"
    comment = f"# Auto-calibrated via dex5s_auto_calibrate_tag.py ({today}{', ' + note if note else ''})"

    new_text, n1 = re.subn(
        r"(?m)^DEX5S_TAG_IN_PALM_POS\s*=\s*np\.array\([^\n]+\)$",
        f"{comment}\n{pos_line}",
        text,
        count=1,
    )
    new_text, n2 = re.subn(
        r"(?m)^DEX5S_TAG_IN_PALM_QUAT\s*=\s*np\.array\([^\n]+\)$",
        quat_line,
        new_text,
        count=1,
    )
    if n1 != 1 or n2 != 1:
        raise RuntimeError(f"未能在 {tag_frame_py} 中定位 DEX5S_TAG_IN_PALM_POS / QUAT 定义")
    tag_frame_py.write_text(new_text, encoding="utf-8")

    # 2. Update dex5s_tag_transform.json
    T_p_t = _transform_matrix(pos, quat)
    T_t_p = np.linalg.inv(T_p_t)
    payload = {
        "comment": "wrist tag (observer convention, X_w->elbow Y_w->thumb) -> dex5s palm_link; pose_palm = T @ pose_tag. units: metres",
        "T_palm_from_tag": T_p_t.tolist(),
        "T_tag_from_palm": T_t_p.tolist(),
        "tag_origin_in_palm_m": [float(v) for v in pos],
        "tag_quat_in_palm_wxyz": [float(v) for v in quat],
        "source": f"dex5s_auto_calibrate_tag.py ({today}{', ' + note if note else ''})",
    }
    tag_transform_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def save_recording(path: Path, samples: list[RecordedPoseSample], bundle_dir: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        keys=np.array([s.key for s in samples]),
        contact_groups=np.array([",".join(s.contact_groups) for s in samples]),
        q_measured=np.stack([s.q_measured for s in samples], axis=0),
        pos_tag=np.stack([s.pos_tag for s in samples], axis=0),
        quat_tag_wxyz=np.stack([s.quat_tag_wxyz for s in samples], axis=0),
        num_frames=np.array([s.num_frames for s in samples], dtype=np.int32),
        pos_std_mm=np.array([s.pos_std_mm for s in samples], dtype=np.float64),
        ang_std_deg=np.array([s.ang_std_deg for s in samples], dtype=np.float64),
        bundle=np.array(str(bundle_dir)),
    )
    return path


def load_recording(path: Path) -> list[RecordedPoseSample]:
    with np.load(path, allow_pickle=False) as d:
        keys = [str(k) for k in d["keys"]]
        groups = [tuple(str(g).split(",")) for g in d["contact_groups"]]
        qs = np.asarray(d["q_measured"], dtype=np.float64)
        ps = np.asarray(d["pos_tag"], dtype=np.float64)
        quats = np.asarray(d["quat_tag_wxyz"], dtype=np.float64)
        nframes = np.asarray(d["num_frames"], dtype=np.int32)
        pstd = np.asarray(d["pos_std_mm"], dtype=np.float64)
        astd = np.asarray(d["ang_std_deg"], dtype=np.float64)
    return [
        RecordedPoseSample(
            key=keys[i],
            contact_groups=groups[i],
            q_measured=qs[i],
            pos_tag=ps[i],
            quat_tag_wxyz=quats[i],
            num_frames=int(nframes[i]),
            pos_std_mm=float(pstd[i]),
            ang_std_deg=float(astd[i]),
        )
        for i in range(len(keys))
    ]


class _ObserverTagSubscriber:
    """Subscribes to pen_world_observer (:5556) or dex5s_pose_bridge (:5555) and returns raw tag-frame pen pose."""

    def __init__(self, endpoint: str, max_age_s: float = 0.25):
        import zmq

        self.endpoint = endpoint
        self.max_age_s = float(max_age_s)
        self.ctx = zmq.Context()
        self.sock = self.ctx.socket(zmq.SUB)
        self.sock.setsockopt(zmq.RCVHWM, 2)
        self.sock.setsockopt(zmq.CONFLATE, 1)
        self.sock.setsockopt_string(zmq.SUBSCRIBE, "")
        self.sock.connect(endpoint)
        self.last_recv_mono = -np.inf
        self.last_world_fixed = False
        self.last_pos_tag: np.ndarray | None = None
        self.last_quat_tag_wxyz: np.ndarray | None = None
        self.last_source_kind = "unknown"

    def poll(self) -> tuple[bool, bool, np.ndarray | None, np.ndarray | None]:
        """Returns (fresh, world_fixed, pos_tag, quat_tag_wxyz)."""
        import zmq

        while True:
            try:
                raw = self.sock.recv_string(flags=zmq.NOBLOCK)
            except zmq.Again:
                break
            try:
                msg = json.loads(raw)
            except ValueError:
                continue
            self.last_recv_mono = time.monotonic()

            if msg.get("frame") == "palm_link":
                # Bridged stream (:5555): invert current DEX5S_TAG_IN_PALM back to raw tag frame
                self.last_source_kind = "bridge_palm"
                valid = bool(msg.get("valid"))
                self.last_world_fixed = valid
                if valid and "pen" in msg:
                    p_palm = np.asarray(msg["pen"]["position"], dtype=np.float64)
                    q_palm = np.asarray(msg["pen"]["quaternion"], dtype=np.float64)
                    pos_tag, quat_tag = invert_palm_tracking_to_tag(
                        p_palm, q_palm, DEX5S_TAG_IN_PALM_POS, DEX5S_TAG_IN_PALM_QUAT
                    )
                    self.last_pos_tag, self.last_quat_tag_wxyz = pos_tag, quat_tag
                else:
                    self.last_pos_tag = self.last_quat_tag_wxyz = None
            else:
                # Native pen_world_observer stream (:5556)
                self.last_source_kind = "observer_tag"
                wf = bool(msg.get("world_fixed"))
                self.last_world_fixed = wf
                pen = msg.get("pen")
                if wf and isinstance(pen, dict) and "position" in pen and "orientation" in pen:
                    p, o = pen["position"], pen["orientation"]
                    pos_tag = np.array([float(p["x"]), float(p["y"]), float(p["z"])], dtype=np.float64)
                    quat_tag = normalize_quat(np.array([float(o["w"]), float(o["x"]), float(o["y"]), float(o["z"])], dtype=np.float64))
                    if np.isfinite(pos_tag).all() and np.isfinite(quat_tag).all():
                        self.last_pos_tag, self.last_quat_tag_wxyz = pos_tag, quat_tag
                    else:
                        self.last_pos_tag = self.last_quat_tag_wxyz = None
                else:
                    self.last_pos_tag = self.last_quat_tag_wxyz = None

        fresh = (time.monotonic() - self.last_recv_mono) <= self.max_age_s
        if not fresh:
            return False, False, None, None
        return True, self.last_world_fixed, self.last_pos_tag, self.last_quat_tag_wxyz

    def close(self) -> None:
        self.sock.close(linger=0)
        self.ctx.term()


def _move_hand_smooth(driver, guard: TargetGuard, target: np.ndarray, dt: float, move_seconds: float, realtime: bool) -> None:
    measured, _ = driver.read()
    ticks = max(1, int(np.ceil(move_seconds / dt)))
    deadline = time.monotonic()
    for tick in range(ticks):
        driver.read()
        frac = (tick + 1) / ticks
        blend = frac**3 * (10.0 - 15.0 * frac + 6.0 * frac**2)
        cmd = measured + blend * (target - measured)
        driver.send(guard.apply(cmd))
        deadline = max(deadline + dt, time.monotonic())
        if realtime:
            rem = deadline - time.monotonic()
            if rem > 0:
                time.sleep(rem)


def _read_line_while_holding(
    driver,
    guard: TargetGuard,
    hold_target: np.ndarray,
    dt: float,
    realtime: bool,
    subscriber: _ObserverTagSubscriber | None,
    prompt_zh: str,
    spec: CalibrationPoseSpec | None = None,
) -> str:
    """Keep sending 50 Hz hold commands while showing live Chinese vision + angle status and waiting for a line."""
    last_print = 0.0
    deadline = time.monotonic()
    print(prompt_zh, flush=True)
    while True:
        driver.read()
        driver.send(guard.apply(hold_target))
        now = time.monotonic()
        if subscriber is not None and (now - last_print) >= 0.25:
            fresh, wf, pos_tag, quat_tag = subscriber.poll()
            if not fresh:
                status = "[实时视觉] ⚠ 未收到视觉数据流，请确认 pen_world_observer.py 已运行                    "
            elif not wf:
                status = "[实时视觉] ⚠ 未锁定手腕二维码 (world_fixed=False)，请勿遮挡腕部 tag 或按 w 重锁       "
            elif pos_tag is None or quat_tag is None:
                status = "[实时视觉] ⚠ 未检测到笔身二维码，请调整笔尾手势避免遮挡贴纸                          "
            else:
                p_est, q_trk = lift_tag_to_palm_tracking(
                    pos_tag, quat_tag, DEX5S_TAG_IN_PALM_POS, DEX5S_TAG_IN_PALM_QUAT
                )
                ang = compute_shaft_angles(q_trk, None if spec is None else spec.expected_axis_palm)
                status = (
                    f"[实时视觉] ✓ 笔坐标=({p_est[0]*1000:+5.1f},{p_est[1]*1000:+5.1f},{p_est[2]*1000:+5.1f})mm | "
                    f"{_format_angle_status(ang)}   "
                )
            sys.stdout.write("\r" + status)
            sys.stdout.flush()
            last_print = now

        ready, _, _ = select.select([sys.stdin], [], [], 0.0)
        if ready:
            line = sys.stdin.readline()
            sys.stdout.write("\n")
            sys.stdout.flush()
            if line == "":
                return "q"
            return line.strip().lower()

        deadline = max(deadline + dt, time.monotonic())
        if realtime:
            rem = deadline - time.monotonic()
            if rem > 0:
                time.sleep(rem)


def _capture_static_sample(
    spec: CalibrationPoseSpec,
    driver,
    guard: TargetGuard,
    hold_target: np.ndarray,
    dt: float,
    sample_seconds: float,
    realtime: bool,
    subscriber: _ObserverTagSubscriber,
) -> RecordedPoseSample | None:
    ticks = max(10, int(round(sample_seconds / dt)))
    qs: list[np.ndarray] = []
    ps: list[np.ndarray] = []
    quats: list[np.ndarray] = []
    deadline = time.monotonic()
    print(f"  >>> 正在静止采集 {sample_seconds:.1f} 秒，请保持笔贴紧不要移动...", flush=True)
    for _ in range(ticks):
        q, _ = driver.read()
        driver.send(guard.apply(hold_target))
        fresh, wf, pos_tag, quat_tag = subscriber.poll()
        if fresh and wf and pos_tag is not None and quat_tag is not None:
            qs.append(q.astype(np.float64))
            ps.append(pos_tag)
            quats.append(quat_tag)
        deadline = max(deadline + dt, time.monotonic())
        if realtime:
            rem = deadline - time.monotonic()
            if rem > 0:
                time.sleep(rem)

    if len(ps) < 12:
        print(
            f"  [!] 有效视觉帧不足（仅采到 {len(ps)} 帧，需 >= 12 帧）。"
            "请检查是否遮挡了手腕或笔身二维码，然后按 [r] 重采！",
            flush=True,
        )
        return None

    mean_pos, mean_quat, pos_std_mm, ang_std_deg, n_in = robust_pose_average(np.stack(ps), np.stack(quats))
    q_med = np.median(np.stack(qs), axis=0)
    return RecordedPoseSample(
        key=spec.key,
        contact_groups=spec.contact_groups,
        q_measured=q_med,
        pos_tag=mean_pos,
        quat_tag_wxyz=mean_quat,
        num_frames=n_in,
        pos_std_mm=pos_std_mm,
        ang_std_deg=ang_std_deg,
    )


def print_calibration_report(result: dict[str, Any]) -> None:
    print("\n" + "═" * 88)
    print("【自动标定求解结果对比】（距离: 负=穿模 / 正=悬空，越近 0 越准；倾角: 越近 0° 越贴平）")
    print("─" * 88)
    print(
        f"{'姿势':18s} | {'接触面':10s} | {'旧距(mm)':>8s} | {'新距(mm)':>8s} | "
        f"{'旧倾角':>7s} | {'新倾角':>7s} | {'方向角误差':>10s}"
    )
    print("─" * 89)
    for bev, aev in zip(result["before_evals"], result["after_evals"], strict=True):
        label = bev["key"]
        b_tilt = float(bev["angles"]["tilt_deg"])
        a_tilt = float(aev["angles"]["tilt_deg"])
        a_serr = float(aev["angles"]["signed_axis_err_deg"])
        a_lerr = float(aev["angles"]["line_axis_err_deg"])
        if not np.isfinite(a_serr):
            ang_str = "   -      "
        elif aev["angles"]["flipped_180"]:
            ang_str = f"反({a_lerr:4.1f}°)"
        else:
            ang_str = f"正({a_serr:4.1f}°)"
        first_row = True
        for grp in bev["group_dists"]:
            b_mm = bev["group_dists"][grp][0]
            a_mm = aev["group_dists"][grp][0]
            if first_row:
                print(
                    f"{label:18s} | {grp:10s} | {b_mm:+8.2f} | {a_mm:+8.2f} | "
                    f"{b_tilt:+6.1f}° | {a_tilt:+6.1f}° | {ang_str:>10s}"
                )
                first_row = False
            else:
                print(f"{'':18s} | {grp:10s} | {b_mm:+8.2f} | {a_mm:+8.2f} | {'':>7s} | {'':>7s} | {'':>10s}")
    print("─" * 88)
    print(f"接触面综合均方根误差 (RMS) : {result['before_rms_mm']:.2f} mm  --->  {result['after_rms_mm']:.2f} mm")
    dp = result["delta_pos_mm"]
    de = result["delta_euler_deg"]
    ce = result["cad_euler_deg"]
    print(f"平移修正 (ΔX, ΔY, ΔZ)      : ({dp[0]:+.2f}, {dp[1]:+.2f}, {dp[2]:+.2f}) mm")
    print(f"角度修正 (Δroll,Δpitch,Δyaw): ({de[0]:+.2f}°, {de[1]:+.2f}°, {de[2]:+.2f}°)  [相对CAD: ({ce[0]:+.2f}°, {ce[1]:+.2f}°, {ce[2]:+.2f}°)]")
    print("─" * 88)
    p = result["pos"]
    q = result["quat"]
    print(f"旧 DEX5S_TAG_IN_PALM_POS   : {np.round(result['init_pos']*1000, 2).tolist()} mm")
    print(f"新 DEX5S_TAG_IN_PALM_POS   : {np.round(p*1000, 2).tolist()} mm")
    print(f"新 DEX5S_TAG_IN_PALM_QUAT  : {[round(float(v), 6) for v in q]}")
    if result["warnings_zh"]:
        print("─" * 88)
        for w in result["warnings_zh"]:
            print(f"⚠ 提示: {w}")
    print("═" * 88, flush=True)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--bundle",
        type=Path,
        default=DEPLOY_ROOT / "generated/deploy/dex5s-ctx1126-supermimic-t1-emf-u0800",
        help="包含 scene.mjb 与关节限位的 Dex5S 部署 bundle 目录",
    )
    p.add_argument("--backend", choices=("real", "mujoco", "mock"), default="real")
    p.add_argument("--wire-convention", choices=("legacy", "urdf20261103"), default="urdf20261103")
    p.add_argument("--dds-interface", default="lo")
    p.add_argument("--dds-domain", type=int, default=0)
    p.add_argument("--sdk-path", type=Path)
    p.add_argument("--kp", type=float, default=2.0)
    p.add_argument("--kd", type=float, default=0.1)
    p.add_argument("--observer-endpoint", default="tcp://127.0.0.1:5556", help="pen_world_observer (:5556) 或 pose_bridge (:5555)")
    p.add_argument("--move-seconds", type=float, default=2.0, help="相邻姿势平滑插值过渡时间（秒）")
    p.add_argument("--sample-seconds", type=float, default=1.0, help="每个姿势静止采样时间（秒）")
    p.add_argument("--fit-yaw", action="store_true", help="额外放开偏航角 yaw 拟合（默认锁 5-DoF: x/y/z/roll/pitch 更稳健）")
    p.add_argument("--from-recording", type=Path, help="离线模式：直接从已录制的 .npz 标定数据重新求解，不连真机")
    p.add_argument("--save-recording", type=Path, help="保存本次采集原始数据的 .npz 路径（默认自动存到 logs/calibration/）")
    p.add_argument("--dry-run", action="store_true", help="只计算并打印结果，不修改任何配置文件")
    p.add_argument("--yes", action="store_true", help="跳过写入确认直接写入配置文件（配合 --from-recording 使用）")
    return p


def main() -> None:
    args = parser().parse_args()
    bundle = Bundle(args.bundle)
    geom = HandContactGeometry(bundle)

    if args.from_recording is not None:
        print(f"【离线求解模式】读取标定数据: {args.from_recording}", flush=True)
        samples = load_recording(args.from_recording)
        result = solve_tag_in_palm_calibration(geom, samples, fit_yaw=args.fit_yaw)
        print_calibration_report(result)
    else:
        print("\n" + "═" * 74)
        print("  Dex5S 腕部二维码 → 手掌坐标系 静态轻触自动标定工具")
        print("═" * 74)
        print("  原理说明：不需要把笔放准到任何刻度，也不需要机械手自己夹住笔！")
        print("            你只需捏住笔尾，按提示把笔杆轻压紧贴在掌心/手指上即可。")
        print("  方向说明：笔身有正反方向（A_top 端为 +X 轴）。每步都会提示推荐朝向，")
        print("            终端实时显示【贴平倾角】与【方向角误差】；头尾反 180° 也会明确提示且可正常求解。")
        print("  全局按键：[Enter] 开始采 1 秒 | [r] 重采 | [s] 跳过 | [q] 安全退出")
        print("  视觉来源：" + args.observer_endpoint)
        print("═" * 74 + "\n", flush=True)

        driver = None
        sub = None
        samples: list[RecordedPoseSample] = []
        guard = TargetGuard(bundle, args.wire_convention, max_speed=3.0)
        realtime = args.backend == "real"

        try:
            if args.backend == "real":
                driver = Dex5SHandDriver(
                    bundle,
                    convention=args.wire_convention,
                    interface=args.dds_interface,
                    domain=args.dds_domain,
                    sdk_path=args.sdk_path,
                    kp=args.kp,
                    kd=args.kd,
                )
            elif args.backend == "mujoco":
                driver = MujocoHandDriver(bundle, 0, viewer=False)
            else:
                driver = MockHandDriver(bundle, 0)

            measured0, _ = driver.read()
            guard.reset(measured0, tolerance=0.05)
            sub = _ObserverTagSubscriber(args.observer_endpoint)

            aborted = False
            for idx, spec in enumerate(CALIBRATION_POSES, start=1):
                target_q = build_pose_target(bundle, spec)
                print(f"\n正在平滑切换机械手到【步骤 {idx}/{len(CALIBRATION_POSES)}】造型...", flush=True)
                _move_hand_smooth(driver, guard, target_q, bundle.dt, args.move_seconds, realtime)

                while True:
                    print("\n" + "═" * 78)
                    print(f"【步骤 {idx}/{len(CALIBRATION_POSES)}】{spec.title_zh}")
                    print("─" * 78)
                    print(f"  机械手造型 : {spec.hand_desc_zh}")
                    print(f"  摆放方式   : {spec.placement_zh}")
                    print(f"  笔杆方向   : {spec.direction_zh}")
                    print(f"  标定作用   : {spec.geometry_role_zh}")
                    print("─" * 78)
                    cmd = _read_line_while_holding(
                        driver,
                        guard,
                        target_q,
                        bundle.dt,
                        realtime,
                        sub,
                        "  按键提示   : 放稳靠紧后按 [Enter] 采 1 秒 | 输入 [s]+回车 跳过 | 输入 [q]+回车 安全退出",
                        spec=spec,
                    )
                    if cmd == "q":
                        aborted = True
                        break
                    if cmd == "s":
                        print(f"  -> 已跳过步骤 {idx}/{len(CALIBRATION_POSES)}。", flush=True)
                        break

                    sample = _capture_static_sample(
                        spec, driver, guard, target_q, bundle.dt, args.sample_seconds, realtime, sub
                    )
                    if sample is None:
                        continue

                    ev_now = geom.evaluate_sample_mm(sample, DEX5S_TAG_IN_PALM_POS, DEX5S_TAG_IN_PALM_QUAT)
                    dist_str = ", ".join(f"{g}:{d:+.1f}mm" for g, (d, _) in ev_now["group_dists"].items())
                    jitter_warn = " ⚠(晃动偏大建议重采!)" if sample.pos_std_mm > 2.5 else " ✓(很稳)"
                    ang_summary = _format_angle_status(ev_now["angles"])
                    print(
                        f"  ✓ 采得 {sample.num_frames} 帧 | 抖动={sample.pos_std_mm:.2f} mm / {sample.ang_std_deg:.2f}°{jitter_warn}\n"
                        f"    当前旧标定下接触距离: [{dist_str}] (整体最小={ev_now['all_min_mm']:+.1f} mm)\n"
                        f"    当前笔杆角度检查    : {ang_summary}",
                        flush=True,
                    )
                    next_cmd = _read_line_while_holding(
                        driver,
                        guard,
                        target_q,
                        bundle.dt,
                        realtime,
                        None,
                        "  确认本步   : 直接按 [Enter] 保留并进入下一步 | 输入 [r]+回车 重采本步 | 输入 [q]+回车 退出",
                    )
                    if next_cmd == "q":
                        aborted = True
                        break
                    if next_cmd == "r":
                        print("  -> 重新采集本步...", flush=True)
                        continue
                    samples.append(sample)
                    break

                if aborted:
                    break

            # Return hand smoothly to flat safe rest pose before closing driver
            flat_q = build_pose_target(bundle, CALIBRATION_POSES[0])
            print("\n标定采集结束，正在将机械手平滑恢复到平掌姿态...", flush=True)
            _move_hand_smooth(driver, guard, flat_q, bundle.dt, args.move_seconds, realtime)

            if aborted and len(samples) < 2:
                print("已安全退出，未修改任何配置文件。", flush=True)
                return
        finally:
            if driver is not None:
                driver.close()
            if sub is not None:
                sub.close()

        if len(samples) < 2:
            raise SystemExit(f"有效采集姿势不足（{len(samples)} 个），至少需要 2 个姿势才能求解。")

        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        rec_path = args.save_recording or (REPO_ROOT / "logs" / "calibration" / f"tag_cal_{ts}.npz")
        save_recording(rec_path, samples, bundle.directory)
        print(f"\n已保存原始标定采样数据 -> {rec_path}", flush=True)

        print("正在用 MuJoCo 碰撞几何模型求解最优腕部 tag 标定参数...", flush=True)
        result = solve_tag_in_palm_calibration(geom, samples, fit_yaw=args.fit_yaw)
        print_calibration_report(result)

    if args.dry_run:
        print("(--dry-run 模式：仅打印结果，未修改配置文件。)", flush=True)
        return

    confirm = "y" if args.yes else input(
        "是否将以上新标定参数写入 dex5s_tag_frame.py 和 dex5s_tag_transform.json？\n"
        "输入 [y]+回车 确认写入，直接按回车或其他键取消 > "
    ).strip().lower()
    if confirm != "y":
        print("已取消写入（配置文件保持原样）。", flush=True)
        return

    tag_frame_py = PEN_SPIN_ROOT / "lib" / "dex5s_tag_frame.py"
    tag_json = PEN_SPIN_ROOT / "config" / "dex5s_tag_transform.json"
    note = f"{len(samples)} poses, RMS {result['before_rms_mm']:.2f}->{result['after_rms_mm']:.2f}mm"
    write_calibration_files(tag_frame_py, tag_json, result["pos"], result["quat"], note=note)
    print(f"\n✓ 已成功写入:\n  - {tag_frame_py}\n  - {tag_json}")
    print("✓ 标定结果已永久保存！请重启 pen_world_observer.py 和 dex5s_pose_bridge.py 使新标定生效。")
    print("  （后续除非拆装/碰歪腕部 tag、换笔或拧动相机焦距，否则移动相机或整只手只需按 w 重锁，无需再次标定。）", flush=True)


if __name__ == "__main__":
    main()
