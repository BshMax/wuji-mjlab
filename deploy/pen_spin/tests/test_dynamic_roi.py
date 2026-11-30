# SPDX-License-Identifier: Apache-2.0
"""Unit tests for dynamic pen-tracking ROI, fast thresholding, and async video publisher."""
from __future__ import annotations

import time

import cv2
import numpy as np
import zmq

from lib.camera_config import get_camera_matrix, get_dist_coeffs, load_camera_config
from lib.math_utils import matrix_from_quat
from lib.pen_pose import PenPoseEstimator, PenTagLayout
from scripts.pen_world_observer import _AsyncVideoPublisher, _tag_artwork


def _render_pen(layout: PenTagLayout, K: np.ndarray, dist: np.ndarray,
                R: np.ndarray, tv: np.ndarray, *, width: int = 1280, height: int = 1024) -> np.ndarray:
    canvas = np.full((height, width), 255, np.uint8)
    rvec = cv2.Rodrigues(R)[0]
    draw = []
    for tid, C in layout.corners.items():
        Pc = (R @ C.T).T + tv
        n = np.cross(Pc[1] - Pc[0], Pc[2] - Pc[1])
        n /= np.linalg.norm(n)
        c = Pc.mean(0)
        if float(-n @ (-c / np.linalg.norm(c))) < 0.25:
            continue
        px, _ = cv2.projectPoints(C, rvec, tv, K, dist)
        draw.append((c[2], tid, px.reshape(4, 2).astype(np.float32)))
    for _, tid, uv in sorted(draw, reverse=True):
        src_img = _tag_artwork(tid, layout=layout)
        s_px = src_img.shape[0]
        cell = s_px // 8
        lo, hi = cell, s_px - cell
        src = np.float32([[lo, lo], [hi, lo], [hi, hi], [lo, hi]])
        Hm = cv2.getPerspectiveTransform(src, uv)
        warp = cv2.warpPerspective(src_img, Hm, (width, height), borderValue=255)
        mask = cv2.warpPerspective(np.full(src_img.shape, 255, np.uint8), Hm,
                                   (width, height), borderValue=0)
        canvas[mask > 128] = warp[mask > 128]
    return canvas


def _rot_err_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R1 @ R2.T) - 1.0) * 0.5, -1.0, 1.0))))


def test_dynamic_roi_tracks_accurately_and_falls_back_same_frame():
    cfg = load_camera_config()
    K = get_camera_matrix(cfg)
    dist = get_dist_coeffs(cfg)
    layout = PenTagLayout()

    base = PenPoseEstimator(K, dist, layout=layout, min_tags=2,
                            dynamic_roi=False, fast_thresh=False)
    fast = PenPoseEstimator(K, dist, layout=layout, min_tags=2,
                            dynamic_roi=True, dynamic_roi_pad_px=110, fast_thresh=True)

    R0, _ = cv2.Rodrigues(np.array([0.45, -0.55, 0.30], dtype=np.float64))
    tv0 = np.array([-0.08, -0.05, 0.42], dtype=np.float64)
    img0 = _render_pen(layout, K, dist, R0, tv0)

    # Frame 0: cold start uses full frame (no track ROI yet).
    p_base0 = base.estimate(img0)
    p_fast0 = fast.estimate(img0)
    assert p_base0 is not None and p_fast0 is not None
    assert fast.last_track_roi is None
    assert fast.dynamic_roi_hits == 0
    assert np.linalg.norm(p_fast0.pos - p_base0.pos) < 5e-4
    assert _rot_err_deg(matrix_from_quat(p_fast0.quat), matrix_from_quat(p_base0.quat)) < 0.5

    # Frame 1: small motion -> dynamic ROI hit, strictly smaller crop, matching pose.
    R1, _ = cv2.Rodrigues(np.array([0.50, -0.50, 0.33], dtype=np.float64))
    tv1 = np.array([-0.07, -0.04, 0.42], dtype=np.float64)
    img1 = _render_pen(layout, K, dist, R1, tv1)
    p_base1 = base.estimate(img1)
    p_fast1 = fast.estimate(img1)
    assert p_base1 is not None and p_fast1 is not None
    assert fast.dynamic_roi_hits == 1
    assert fast.dynamic_roi_fallbacks == 0
    assert fast.last_track_roi is not None
    assert fast.last_track_roi[2] * fast.last_track_roi[3] < 0.5 * (1280 * 1024)
    assert np.linalg.norm(p_fast1.pos - p_base1.pos) < 5e-4
    assert _rot_err_deg(matrix_from_quat(p_fast1.quat), matrix_from_quat(p_base1.quat)) < 0.5

    # Frame 2: sudden jump to opposite quadrant -> MUST fall back on the exact same frame!
    tv_jump = np.array([0.11, 0.08, 0.44], dtype=np.float64)
    img_jump = _render_pen(layout, K, dist, R1, tv_jump)
    p_base_jump = base.estimate(img_jump)
    p_jump = fast.estimate(img_jump)
    assert p_base_jump is not None and p_jump is not None
    assert fast.dynamic_roi_fallbacks == 1
    assert fast.last_track_roi is None
    assert np.linalg.norm(p_jump.pos - p_base_jump.pos) < 5e-4
    assert _rot_err_deg(matrix_from_quat(p_jump.quat), matrix_from_quat(p_base_jump.quat)) < 0.5
    assert np.linalg.norm(p_jump.pos - tv_jump) < 1e-2
    assert _rot_err_deg(matrix_from_quat(p_jump.quat), R1) < 2.0

    # Frame 3: warm again at new location -> dynamic ROI immediately re-locks.
    p_relock = fast.estimate(img_jump)
    assert p_relock is not None
    assert fast.dynamic_roi_hits == 2
    assert fast.last_track_roi is not None


def test_async_video_publisher_gray_and_bgr():
    port = 15597
    pub = _AsyncVideoPublisher(port, quality=80)
    ctx = zmq.Context.instance()
    sub = ctx.socket(zmq.SUB)
    sub.setsockopt(zmq.RCVTIMEO, 2000)
    sub.setsockopt(zmq.LINGER, 0)
    sub.setsockopt(zmq.SUBSCRIBE, b"")
    sub.connect(f"tcp://127.0.0.1:{port}")
    try:
        time.sleep(0.15)  # allow ZMQ SUB handshake
        gray = np.full((1024, 1280), 180, dtype=np.uint8)
        bgr = np.full((480, 640, 3), 90, dtype=np.uint8)
        received = None
        for frame in (gray, bgr):
            pub.submit(123.456, frame)
            try:
                received = sub.recv_multipart()
                break
            except zmq.Again:
                continue
        assert received is not None and len(received) == 2
        ts_bytes, jpg_bytes = received
        assert float(ts_bytes.decode("ascii")) > 100.0
        decoded = cv2.imdecode(np.frombuffer(jpg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert decoded is not None
        assert decoded.shape == (480, 640, 3)
    finally:
        sub.close(linger=0)
        pub.close()
