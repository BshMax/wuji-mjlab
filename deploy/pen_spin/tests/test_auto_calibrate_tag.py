"""Unit and synthetic ground-truth recovery tests for dex5s_auto_calibrate_tag.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
scipy = pytest.importorskip("scipy")
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[3]
PEN_SPIN_ROOT = REPO_ROOT / "deploy" / "pen_spin"
DEPLOY_ROOT = REPO_ROOT / "third_party" / "dex5s-pen-spin-deploy"
for _p in (str(DEPLOY_ROOT), str(PEN_SPIN_ROOT), str(PEN_SPIN_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from deploy.dex5s_pen_spin.lib.core import Bundle
from lib.dex5s_tag_frame import DEX5S_TAG_IN_PALM_POS, DEX5S_TAG_IN_PALM_QUAT
from lib.math_utils import normalize_quat, quat_mul
from dex5s_auto_calibrate_tag import (
    CALIBRATION_POSES,
    HandContactGeometry,
    RecordedPoseSample,
    _apply_delta_se3,
    _quat_diff_euler_deg,
    build_pose_target,
    compute_shaft_angles,
    invert_palm_tracking_to_tag,
    lift_tag_to_palm_tracking,
    load_recording,
    robust_pose_average,
    save_recording,
    solve_tag_in_palm_calibration,
    write_calibration_files,
)


def _quat_from_axis_xy(axis_dir: np.ndarray, tilt_deg: float = 0.0) -> np.ndarray:
    """Construct a tracking-frame quaternion (wxyz) whose +X shaft points along axis_dir + tilt."""
    x = np.asarray(axis_dir, dtype=np.float64)
    x = x / np.linalg.norm(x)
    # Apply small out-of-plane tilt if requested
    if abs(tilt_deg) > 1e-6:
        z0 = np.array([0.0, 0.0, 1.0])
        x = np.cos(np.deg2rad(tilt_deg)) * x + np.sin(np.deg2rad(tilt_deg)) * z0
        x = x / np.linalg.norm(x)
    up = np.array([0.0, 0.0, 1.0]) if abs(x[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    y = np.cross(up, x)
    y = y / np.linalg.norm(y)
    z = np.cross(x, y)
    rot = np.column_stack([x, y, z])
    q_xyzw = Rotation.from_matrix(rot).as_quat()
    return normalize_quat(np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64))


def _place_pen_tangent(
    geom: HandContactGeometry,
    q: np.ndarray,
    init_pos_palm: np.ndarray,
    quat_trk: np.ndarray,
    contact_groups: tuple[str, ...],
    free_axes: tuple[int, ...],
) -> np.ndarray:
    """Slide a pen along free_axes until it touches contact_groups with exact 0.0 mm signed distance."""
    def _res(v):
        p = init_pos_palm.copy()
        for idx, ax in enumerate(free_axes):
            p[ax] += v[idx] * 1e-3
        geom.set_state(q, p, quat_trk)
        out = [geom.min_signed_distance_mm(g)[0] for g in contact_groups]
        d_all, _ = geom.min_signed_distance_mm("all")
        out.append(2.0 * min(0.0, d_all))
        return np.asarray(out, dtype=np.float64)

    opt = least_squares(_res, np.zeros(len(free_axes)), bounds=(-35.0, 35.0), diff_step=1e-2)
    p = init_pos_palm.copy()
    for idx, ax in enumerate(free_axes):
        p[ax] += opt.x[idx] * 1e-3
    return p


def test_tag_palm_roundtrip_and_angle_metrics():
    pos_tag = np.array([0.11, -0.02, 0.04], dtype=np.float64)
    quat_tag = normalize_quat(np.array([0.85, 0.2, -0.3, 0.35], dtype=np.float64))
    p_palm, q_trk = lift_tag_to_palm_tracking(pos_tag, quat_tag, DEX5S_TAG_IN_PALM_POS, DEX5S_TAG_IN_PALM_QUAT)
    pos_back, quat_back = invert_palm_tracking_to_tag(p_palm, q_trk, DEX5S_TAG_IN_PALM_POS, DEX5S_TAG_IN_PALM_QUAT)
    assert np.allclose(pos_tag, pos_back, atol=1e-9)
    assert abs(float(np.dot(quat_tag, quat_back))) > 1.0 - 1e-9

    # Forward (+X), flipped (-X), and tilted (+15 deg) checks
    q_fwd = _quat_from_axis_xy([1.0, 0.0, 0.0], tilt_deg=0.0)
    a_fwd = compute_shaft_angles(q_fwd, (1.0, 0.0, 0.0))
    assert abs(a_fwd["tilt_deg"]) < 1e-6
    assert a_fwd["signed_axis_err_deg"] < 1e-6
    assert a_fwd["flipped_180"] is False

    q_rev = _quat_from_axis_xy([-1.0, 0.0, 0.0], tilt_deg=0.0)
    a_rev = compute_shaft_angles(q_rev, (1.0, 0.0, 0.0))
    assert a_rev["flipped_180"] is True
    assert a_rev["signed_axis_err_deg"] > 179.9
    assert a_rev["line_axis_err_deg"] < 1e-5

    q_tilt = _quat_from_axis_xy([0.0, 1.0, 0.0], tilt_deg=15.0)
    a_tilt = compute_shaft_angles(q_tilt, (0.0, 1.0, 0.0))
    assert abs(a_tilt["tilt_deg"] - 15.0) < 1e-4
    assert abs(a_tilt["signed_axis_err_deg"] - 15.0) < 1e-4


def test_robust_pose_average_rejects_outliers():
    rng = np.random.default_rng(0)
    pts = rng.normal(loc=[0.05, 0.08, 0.02], scale=0.0004, size=(40, 3))
    pts[:3] += np.array([0.05, -0.04, 0.03])  # 3 gross PnP outliers
    qs = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (40, 1))
    qs[10:20] *= -1.0  # antipodal sign flip
    m_pos, m_q, p_std, a_std, n_in = robust_pose_average(pts, qs)
    assert n_in >= 35
    assert np.linalg.norm(m_pos - np.array([0.05, 0.08, 0.02])) < 0.001
    assert p_std < 1.5
    assert a_std < 0.1
    assert abs(m_q[0]) > 0.999


def test_synthetic_5dof_bias_recovery_with_imperfect_placement_and_180_flip(tmp_path: Path):
    bundle_dir = DEPLOY_ROOT / "generated" / "deploy" / "dex5s-ctx1126-supermimic-t1-emf-u0800"
    if not (bundle_dir / "scene.mjb").exists():
        pytest.skip("u0800 bundle with scene.mjb not present")

    bundle = Bundle(bundle_dir)
    geom = HandContactGeometry(bundle)

    # Inject a realistic large 5-DoF calibration bias relative to current DEX5S_TAG_IN_PALM_*
    true_delta_pos_m = np.array([-0.006, +0.004, +0.0085], dtype=np.float64)
    true_delta_rot_rad = np.deg2rad(np.array([-2.2, +3.0, 0.0], dtype=np.float64))
    true_pos, true_quat = _apply_delta_se3(
        DEX5S_TAG_IN_PALM_POS, DEX5S_TAG_IN_PALM_QUAT, true_delta_pos_m, true_delta_rot_rad
    )

    # Deliberately imperfect human placements (skewed headings, off-center, and pose #3 flipped 180 deg!)
    pose_setups = [
        # (key, approx_pos_palm_m, shaft_dir_xy, free_axes_to_seat_tangent)
        ("flat_palm_center", np.array([0.004, 0.042, 0.022]), np.array([0.98, 0.18, 0.0]), (2,)),
        ("flat_fingertips",  np.array([0.008, 0.135, 0.020]), np.array([0.99, -0.12, 0.0]), (2,)),
        ("flat_outer_side",  np.array([-0.036, 0.112, 0.020]), np.array([-0.15, -0.99, 0.0]), (2,)),  # 180 deg flipped!
        ("l_corner_fingers", np.array([0.006, 0.072, 0.022]), np.array([0.99, 0.06, 0.0]), (1, 2)),
        ("l_corner_thumb",   np.array([0.024, 0.048, 0.022]), np.array([0.10, 0.99, 0.0]), (0, 2)),
    ]

    samples: list[RecordedPoseSample] = []
    for key, p0, axis_dir, free_axes in pose_setups:
        spec = next(s for s in CALIBRATION_POSES if s.key == key)
        q = build_pose_target(bundle, spec).astype(np.float64)
        quat_trk = _quat_from_axis_xy(axis_dir, tilt_deg=0.0)
        p_true_palm = _place_pen_tangent(geom, q, p0, quat_trk, spec.contact_groups, free_axes)
        # Verify synthetic placement is genuinely tangent (< 0.25 mm)
        geom.set_state(q, p_true_palm, quat_trk)
        for grp in spec.contact_groups:
            d_check, _ = geom.min_signed_distance_mm(grp)
            assert abs(d_check) < 0.3, f"synthetic {key}/{grp} not seated: {d_check:.2f} mm"
        # Convert ground-truth palm pose into raw wrist-tag pose via TRUE transform
        pos_tag, quat_tag = invert_palm_tracking_to_tag(p_true_palm, quat_trk, true_pos, true_quat)
        samples.append(
            RecordedPoseSample(
                key=spec.key,
                contact_groups=spec.contact_groups,
                q_measured=q,
                pos_tag=pos_tag,
                quat_tag_wxyz=quat_tag,
                num_frames=40,
                pos_std_mm=0.3,
                ang_std_deg=0.2,
            )
        )

    result = solve_tag_in_palm_calibration(
        geom,
        samples,
        init_pos=DEX5S_TAG_IN_PALM_POS,
        init_quat=DEX5S_TAG_IN_PALM_QUAT,
        fit_yaw=False,
        rot_reg_mm_per_rad=1.0,
    )

    assert result["before_rms_mm"] > 5.0
    assert result["after_rms_mm"] < 0.5

    pos_err_mm = (result["pos"] - true_pos) * 1000.0
    ang_err_deg = _quat_diff_euler_deg(true_quat, result["quat"])
    assert np.max(np.abs(pos_err_mm)) < 1.0, f"position recovery error too high: {pos_err_mm} mm"
    assert np.max(np.abs(ang_err_deg[:2])) < 0.6, f"roll/pitch recovery error too high: {ang_err_deg} deg"

    # Verify save/load recording + offline CLI --from-recording --dry-run
    rec_path = save_recording(tmp_path / "rec.npz", samples, bundle_dir)
    loaded = load_recording(rec_path)
    assert len(loaded) == 5
    proc = subprocess.run(
        [
            sys.executable,
            str(PEN_SPIN_ROOT / "tools" / "dex5s_auto_calibrate_tag.py"),
            "--bundle", str(bundle_dir),
            "--from-recording", str(rec_path),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "自动标定求解结果对比" in proc.stdout
    assert "反(" in proc.stdout  # verifies Pose 3 180-deg flip indicator rendered!


def test_write_calibration_files_roundtrip(tmp_path: Path):
    py_src = PEN_SPIN_ROOT / "lib" / "dex5s_tag_frame.py"
    json_src = PEN_SPIN_ROOT / "config" / "dex5s_tag_transform.json"
    py_tmp = tmp_path / "dex5s_tag_frame.py"
    json_tmp = tmp_path / "dex5s_tag_transform.json"
    py_tmp.write_text(py_src.read_text(encoding="utf-8"), encoding="utf-8")
    json_tmp.write_text(json_src.read_text(encoding="utf-8"), encoding="utf-8")

    new_pos = np.array([0.00321, -0.04912, 0.02345], dtype=np.float64)
    new_quat = normalize_quat(np.array([0.707, 0.01, -0.01, -0.707], dtype=np.float64))
    write_calibration_files(py_tmp, json_tmp, new_pos, new_quat, note="unit-test")

    ns: dict = {"np": np}
    for line in py_tmp.read_text(encoding="utf-8").splitlines():
        if line.startswith(("DEX5S_TAG_IN_PALM_POS =", "DEX5S_TAG_IN_PALM_QUAT =")):
            exec(line, ns)
    assert np.allclose(ns["DEX5S_TAG_IN_PALM_POS"], new_pos, atol=1e-6)
    assert np.allclose(ns["DEX5S_TAG_IN_PALM_QUAT"], new_quat, atol=1e-6)

    jdata = json.loads(json_tmp.read_text(encoding="utf-8"))
    T = np.asarray(jdata["T_palm_from_tag"], dtype=np.float64)
    Tinv = np.asarray(jdata["T_tag_from_palm"], dtype=np.float64)
    assert np.allclose(T @ Tinv, np.eye(4), atol=1e-9)
    assert np.allclose(jdata["tag_origin_in_palm_m"], new_pos, atol=1e-6)
