"""Fit a RoboPSer-S3 StructuredResidualCodec (PCA or Flow-Matching) for a Dex5S bundle.

Extracts sliding (obs_t, action_chunk_{t:t+T_c}) windows from:
  1) Real-world telemetry `.npz` logs verified to match `--bundle`'s policy, and/or
  2) Optional headless MuJoCo rollouts with mild dynamics/pose perturbations.

Example (real u0800 logs + MuJoCo augmentation, fast PCA codec):
  python third_party/dex5s-pen-spin-deploy/deploy/dex5s_pen_spin/scripts/s3_fit_codec.py \\
    --bundle third_party/dex5s-pen-spin-deploy/generated/deploy/dex5s-ctx1126-supermimic-t1-emf-u0800 \\
    --logs logs/deploy/20261128_164*.npz logs/deploy/20261130_*.npz \\
    --sim-rollouts 10 \\
    --mode pca --chunk-len 8 --latent-dim 16 \\
    --out generated/s3/u0800_pca16_tc8_codec.pt
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from deploy.dex5s_pen_spin.lib.control import _clip_list, tracking_error
from deploy.dex5s_pen_spin.lib.core import Bundle, Policy, ResidualController
from deploy.dex5s_pen_spin.lib.residual_s3 import StructuredResidualCodec
from deploy.dex5s_pen_spin.lib.simulation import MujocoHandDriver

ROOT = Path(__file__).resolve().parents[3]


def _resolve_log_files(patterns: list[str] | None) -> list[Path]:
    if not patterns:
        return []
    seen: set[Path] = set()
    files: list[Path] = []
    for item in patterns:
        p = Path(item)
        if p.is_dir():
            matches = sorted(p.glob("*.npz"))
        elif p.exists():
            matches = [p]
        else:
            matches = [Path(m) for m in sorted(glob.glob(item))]
        for m in matches:
            r = m.resolve()
            if r.is_file() and r.suffix.lower() == ".npz" and r not in seen:
                seen.add(r)
                files.append(r)
    return files


def _strip_hold_prefix(frames: np.ndarray) -> int:
    """Return index of first active play tick (skipping repeated initial-hold frames)."""
    if len(frames) <= 1:
        return 0
    first_val = int(frames[0])
    # Hold repeats frame == first_val for hold_steps ticks, then frame advances.
    diffs = np.where(frames != first_val)[0]
    if len(diffs) == 0:
        return len(frames)
    # Include the final hold/first-play frame right before frame increments.
    return max(0, int(diffs[0]) - 1)


def _extract_windows_from_segments(
    obs: np.ndarray,
    actions: np.ndarray,
    frames: np.ndarray,
    clip_ids: np.ndarray | None,
    *,
    chunk_len: int,
    stride: int,
    clip_filter: set[str] | None,
    trim_tail: int,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Split a trajectory into per-clip contiguous play segments and slice sliding chunks."""
    n = len(frames)
    if n < chunk_len:
        return [], []
    if clip_ids is None or len(clip_ids) != n:
        seg_starts = [0]
        seg_ends = [n]
        seg_names = [""]
    else:
        seg_starts, seg_ends, seg_names = [], [], []
        start = 0
        for i in range(1, n + 1):
            if i == n or str(clip_ids[i]) != str(clip_ids[start]):
                seg_starts.append(start)
                seg_ends.append(i)
                seg_names.append(str(clip_ids[start]))
                start = i

    out_obs: list[np.ndarray] = []
    out_chunks: list[np.ndarray] = []
    for s, e, cname in zip(seg_starts, seg_ends, seg_names, strict=True):
        if clip_filter and cname and cname not in clip_filter:
            continue
        seg_frames = frames[s:e]
        play_offset = _strip_hold_prefix(seg_frames)
        ps = s + play_offset
        pe = e - (trim_tail if e == n else 0)
        if pe - ps < chunk_len:
            continue
        for t in range(ps, pe - chunk_len + 1, stride):
            # Ensure frame stays monotonically non-decreasing inside the chunk
            f_win = frames[t : t + chunk_len]
            if np.any(np.diff(f_win) < 0) or np.any(np.diff(f_win) > 2):
                continue
            out_obs.append(obs[t].astype(np.float32))
            out_chunks.append(actions[t : t + chunk_len].astype(np.float32))
    return out_obs, out_chunks


def _load_real_log_windows(
    log_files: list[Path],
    bundle: Bundle,
    policy: Policy,
    *,
    chunk_len: int,
    stride: int,
    clip_filter: set[str] | None,
    only_passed: bool,
    trim_failed_tail: int,
    policy_match_tol: float,
) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, int]]:
    obs_list: list[np.ndarray] = []
    chunk_list: list[np.ndarray] = []
    stats = {
        "files_scanned": len(log_files),
        "files_matched": 0,
        "files_passed": 0,
        "files_failed_included": 0,
        "skipped_dim_or_fields": 0,
        "skipped_policy_mismatch": 0,
        "skipped_failed": 0,
        "skipped_clip_or_short": 0,
        "real_chunks": 0,
    }

    for path in log_files:
        try:
            with np.load(path, allow_pickle=False) as d:
                if "observation" not in d.files or "frame" not in d.files:
                    stats["skipped_dim_or_fields"] += 1
                    continue
                act_key = "base_policy_action" if "base_policy_action" in d.files else "policy_action"
                if act_key not in d.files:
                    stats["skipped_dim_or_fields"] += 1
                    continue
                obs = np.asarray(d["observation"], dtype=np.float32)
                act = np.asarray(d[act_key], dtype=np.float32)
                frames = np.asarray(d["frame"], dtype=np.int64)
                clip_ids = np.asarray(d["clip_id"]) if "clip_id" in d.files else None
                clip_scalar = str(d["clip"].item()) if "clip" in d.files and d["clip"].ndim == 0 else ""
                err_str = str(d["error"].item()) if "error" in d.files and d["error"].ndim == 0 else ""
        except Exception:
            stats["skipped_dim_or_fields"] += 1
            continue

        if obs.ndim != 2 or obs.shape[1] != bundle.observation_dim or act.ndim != 2 or act.shape[1] != 22:
            stats["skipped_dim_or_fields"] += 1
            continue
        if len(obs) < chunk_len:
            stats["skipped_clip_or_short"] += 1
            continue
        if clip_filter and clip_ids is None and clip_scalar and clip_scalar not in clip_filter:
            stats["skipped_clip_or_short"] += 1
            continue

        is_failed = bool(err_str.strip())
        if is_failed and only_passed:
            stats["skipped_failed"] += 1
            continue

        # Verify policy identity by re-evaluating the bundle policy on sampled frames
        if policy_match_tol > 0.0:
            probe_idx = np.linspace(0, len(obs) - 1, num=min(8, len(obs)), dtype=int)
            max_diff = 0.0
            for idx in probe_idx:
                if not np.isfinite(obs[idx]).all() or not np.isfinite(act[idx]).all():
                    max_diff = float("inf")
                    break
                pred = policy(obs[idx])
                max_diff = max(max_diff, float(np.max(np.abs(pred - act[idx]))))
            if max_diff > policy_match_tol:
                stats["skipped_policy_mismatch"] += 1
                continue

        o_win, a_win = _extract_windows_from_segments(
            obs,
            act,
            frames,
            clip_ids,
            chunk_len=chunk_len,
            stride=stride,
            clip_filter=clip_filter,
            trim_tail=(trim_failed_tail if is_failed else 0),
        )
        if not o_win:
            stats["skipped_clip_or_short"] += 1
            continue
        obs_list.extend(o_win)
        chunk_list.extend(a_win)
        stats["files_matched"] += 1
        if is_failed:
            stats["files_failed_included"] += 1
        else:
            stats["files_passed"] += 1

    stats["real_chunks"] = len(obs_list)
    return obs_list, chunk_list, stats


def _perturb_mujoco_driver(
    driver: MujocoHandDriver,
    rng: np.random.Generator,
    kp_scale_range: tuple[float, float],
    pen_pos_std: float,
    pen_rot_deg: float,
) -> None:
    kp_scale = float(rng.uniform(*kp_scale_range))
    driver.model.actuator_gainprm[driver.aids, 0] *= kp_scale
    driver.model.actuator_biasprm[driver.aids, 1] *= kp_scale
    obj_qid = int(driver.model.joint("object/cube_freejoint").qposadr[0])
    if pen_pos_std > 0.0:
        driver.data.qpos[obj_qid : obj_qid + 3] += rng.normal(0.0, pen_pos_std, size=3)
    if pen_rot_deg > 0.0:
        axis = rng.normal(size=3)
        norm = float(np.linalg.norm(axis))
        if norm > 1e-8:
            axis /= norm
            angle = np.deg2rad(float(rng.normal(0.0, pen_rot_deg)))
            dq = np.array([np.cos(angle / 2.0), *(axis * np.sin(angle / 2.0))], dtype=np.float64)
            q0 = driver.data.qpos[obj_qid + 3 : obj_qid + 7].copy()
            q_new = np.empty(4, dtype=np.float64)
            driver.mj.mju_mulQuat(q_new, dq, q0)
            driver.data.qpos[obj_qid + 3 : obj_qid + 7] = q_new
    driver.mj.mj_forward(driver.model, driver.data)


def _collect_sim_windows(
    bundle: Bundle,
    policy: Policy,
    clip_indices: list[int],
    *,
    num_rollouts: int,
    chunk_len: int,
    stride: int,
    hold_seconds: float,
    kp_range: tuple[float, float],
    pen_pos_std: float,
    pen_rot_deg: float,
    seed: int,
) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, int]]:
    obs_list: list[np.ndarray] = []
    chunk_list: list[np.ndarray] = []
    rng = np.random.default_rng(seed)
    hold_steps = int(round(hold_seconds / bundle.dt))
    passed = 0

    for ep in range(num_rollouts):
        clip = clip_indices[ep % len(clip_indices)]
        first, end = int(bundle.starts[clip]), int(bundle.ends[clip])
        driver = MujocoHandDriver(bundle, first, viewer=False)
        if ep > 0:
            _perturb_mujoco_driver(driver, rng, kp_range, pen_pos_std, pen_rot_deg)
        controller = ResidualController(bundle.config)
        ep_obs: list[np.ndarray] = []
        ep_act: list[np.ndarray] = []
        guard_bad = 0
        dropped = False
        try:
            for tick in range(hold_steps + end - first):
                frame = first + max(0, tick - hold_steps)
                q, dq = driver.read()
                pose = driver.pen_pose()
                pos_err, axis_err = tracking_error(pose, bundle.references["object_pose"][frame])
                if pos_err > 0.15 or axis_err > 120.0:
                    guard_bad += 1
                    if guard_bad >= 15:
                        dropped = True
                        break
                else:
                    guard_bad = 0
                obs = bundle.observation(frame, q, dq, pose, controller.last_action)
                act = policy(obs)
                desired = controller.target(bundle.references["joint_pos"][frame], act)
                target = np.clip(desired, bundle.limits[:, 0], bundle.limits[:, 1])
                driver.send(target)
                if tick >= hold_steps:
                    ep_obs.append(obs)
                    ep_act.append(act)
        finally:
            driver.close()

        if not dropped:
            passed += 1
        elif len(ep_obs) > 25:
            ep_obs = ep_obs[:-25]
            ep_act = ep_act[:-25]

        for t in range(0, len(ep_obs) - chunk_len + 1, stride):
            obs_list.append(ep_obs[t])
            chunk_list.append(np.stack(ep_act[t : t + chunk_len], axis=0))

    return obs_list, chunk_list, {
        "sim_rollouts": int(num_rollouts),
        "sim_passed": int(passed),
        "sim_chunks": len(obs_list),
    }


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bundle", type=Path, required=True, help="exported Dex5S deployment bundle directory")
    p.add_argument("--engine", choices=("onnx", "torchscript"), default="onnx")
    p.add_argument("--clip", help="optional clip ID or comma-separated list (default: all clips in bundle)")
    p.add_argument("--logs", nargs="+", help="real `.npz` log files, directories, or glob patterns")
    p.add_argument("--only-passed", action="store_true", help="only include passing real logs (error == '')")
    p.add_argument("--trim-failed-tail", type=int, default=25, help="ticks trimmed from the end of failed logs (default: 25 = 0.5s)")
    p.add_argument("--policy-match-tol", type=float, default=1e-3, help="max action diff verifying log matches --bundle (0 disables)")
    p.add_argument("--sim-rollouts", type=int, default=0, help="number of headless MuJoCo rollouts to augment codec data")
    p.add_argument("--hold-seconds", type=float, default=0.5, help="initial hold seconds for MuJoCo rollouts")
    p.add_argument("--kp-range", type=float, nargs=2, default=(0.85, 1.05), metavar=("MIN", "MAX"))
    p.add_argument("--pen-pos-jitter", type=float, default=0.003, help="initial pen position jitter std (m) in MuJoCo")
    p.add_argument("--pen-rot-jitter-deg", type=float, default=4.0, help="initial pen orientation jitter std (deg) in MuJoCo")
    p.add_argument("--mode", choices=("pca", "flow"), default="pca", help="codec type: pca (fast linear) or flow (RoboPSer VAE+Flow)")
    p.add_argument("--chunk-len", type=int, default=8, help="action chunk length T_c in 50 Hz ticks (default: 8 = 160ms)")
    p.add_argument("--latent-dim", type=int, default=16, help="structured latent dimension d_z (default: 16)")
    p.add_argument("--beta-r", type=float, default=0.25, help="pre-decoder latent residual scale (default: 0.25)")
    p.add_argument("--flow-steps", type=int, default=16, help="Euler integration steps for mode=flow (default: 16)")
    p.add_argument("--stride", type=int, default=1, help="sliding window stride in ticks (default: 1)")
    p.add_argument("--ref-epochs", type=int, default=80, help="training epochs for ReferenceChunkPredictor")
    p.add_argument("--flow-epochs", type=int, default=120, help="training epochs for Flow-Matching VAE (mode=flow only)")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--kl-weight", type=float, default=1e-4)
    p.add_argument("--device", default="auto", help="torch device: auto, cpu, or cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, required=True, help="output codec checkpoint path (.pt)")
    return p


def main() -> None:
    args = parser().parse_args()
    bundle = Bundle(args.bundle)
    policy = Policy(bundle, args.engine)
    clip_indices = _clip_list(bundle, args.clip or "all")
    clip_filter = {bundle.clip_ids[i] for i in clip_indices} if args.clip else None

    obs_all: list[np.ndarray] = []
    chunks_all: list[np.ndarray] = []

    log_files = _resolve_log_files(args.logs)
    real_stats = {"files_scanned": 0, "files_matched": 0, "real_chunks": 0}
    if log_files:
        r_obs, r_chk, real_stats = _load_real_log_windows(
            log_files,
            bundle,
            policy,
            chunk_len=args.chunk_len,
            stride=args.stride,
            clip_filter=clip_filter,
            only_passed=args.only_passed,
            trim_failed_tail=args.trim_failed_tail,
            policy_match_tol=args.policy_match_tol,
        )
        obs_all.extend(r_obs)
        chunks_all.extend(r_chk)

    sim_stats = {"sim_rollouts": 0, "sim_passed": 0, "sim_chunks": 0}
    if args.sim_rollouts > 0:
        s_obs, s_chk, sim_stats = _collect_sim_windows(
            bundle,
            policy,
            clip_indices,
            num_rollouts=args.sim_rollouts,
            chunk_len=args.chunk_len,
            stride=args.stride,
            hold_seconds=args.hold_seconds,
            kp_range=tuple(args.kp_range),
            pen_pos_std=args.pen_pos_jitter,
            pen_rot_deg=args.pen_rot_jitter_deg,
            seed=args.seed,
        )
        obs_all.extend(s_obs)
        chunks_all.extend(s_chk)

    if len(obs_all) < 2:
        raise SystemExit(
            f"Not enough training chunks ({len(obs_all)}) from real={real_stats} sim={sim_stats}. "
            "Pass --logs matching this bundle or --sim-rollouts > 0."
        )

    obs_arr = np.stack(obs_all, axis=0)
    chk_arr = np.stack(chunks_all, axis=0)

    codec = StructuredResidualCodec(
        obs_dim=bundle.observation_dim,
        action_dim=22,
        chunk_len=args.chunk_len,
        latent_dim=args.latent_dim,
        mode=args.mode,
        beta_r=args.beta_r,
        flow_steps=args.flow_steps,
    )
    fit_metrics = codec.fit_dataset(
        obs_arr,
        chk_arr,
        ref_epochs=args.ref_epochs,
        flow_epochs=args.flow_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        kl_weight=args.kl_weight,
        device=args.device,
        seed=args.seed,
        verbose=True,
    )

    metadata = {
        "bundle": str(bundle.directory),
        "bundle_name": bundle.directory.name,
        "clips": [bundle.clip_ids[i] for i in clip_indices],
        "real_stats": real_stats,
        "sim_stats": sim_stats,
        "fit_metrics": fit_metrics,
    }
    saved = codec.save(args.out, metadata=metadata)
    print(
        json.dumps(
            {"saved": str(saved), "real_stats": real_stats, "sim_stats": sim_stats, "fit_metrics": fit_metrics},
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
