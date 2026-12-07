"""Warm-start a RoboPSer-S3 LatentModulatorSAC agent in headless MuJoCo before real RL.

Runs fast perturbed MuJoCo rollouts (randomized actuator kp/kd and initial pen pose)
to calibrate the twin Q-critics (and optionally optimize the residual actor) under the
same dense tracking reward and chunk-level SAC used on the real robot.

Example:
  python third_party/dex5s-pen-spin-deploy/deploy/dex5s_pen_spin/scripts/s3_warmstart_sim.py \\
    --bundle third_party/dex5s-pen-spin-deploy/generated/deploy/dex5s-ctx1126-supermimic-t1-emf-u0800 \\
    --codec generated/s3/u0800_pca16_tc8_codec.pt \\
    --clip speed_0p6/clip_002 \\
    --rollouts 40 --critic-only \\
    --out generated/s3/u0800_c02_warmstart.pt
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from deploy.dex5s_pen_spin.lib.control import _clip_list, tracking_error
from deploy.dex5s_pen_spin.lib.core import Bundle, Policy, ResidualController
from deploy.dex5s_pen_spin.lib.residual_s3 import (
    ChunkReplayBuffer,
    DenseRewardConfig,
    LatentModulatorSAC,
    S3ResidualHook,
    SACConfig,
    StructuredResidualCodec,
)
from deploy.dex5s_pen_spin.lib.simulation import MujocoHandDriver


def _apply_sim_perturbation(
    driver: MujocoHandDriver,
    rng: np.random.Generator,
    kp_range: tuple[float, float],
    kd_range: tuple[float, float],
    pen_pos_std: float,
    pen_rot_deg: float,
) -> None:
    kp_scale = float(rng.uniform(*kp_range))
    kd_scale = float(rng.uniform(*kd_range))
    driver.model.actuator_gainprm[driver.aids, 0] *= kp_scale
    driver.model.actuator_biasprm[driver.aids, 1] *= kp_scale
    driver.model.actuator_biasprm[driver.aids, 2] *= kd_scale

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


def run_sim_episode(
    bundle: Bundle,
    policy: Policy,
    clip_idx: int,
    hook: S3ResidualHook,
    *,
    rng: np.random.Generator,
    hold_seconds: float,
    kp_range: tuple[float, float],
    kd_range: tuple[float, float],
    pen_pos_std: float,
    pen_rot_deg: float,
    max_pos_err: float,
    max_axis_err: float,
    guard_patience: int,
    apply_perturbation: bool = True,
) -> dict[str, float | str | int]:
    first, end = int(bundle.starts[clip_idx]), int(bundle.ends[clip_idx])
    clip_id = bundle.clip_ids[clip_idx]
    hold_steps = int(round(hold_seconds / bundle.dt))
    driver = MujocoHandDriver(bundle, first, viewer=False)
    if apply_perturbation:
        _apply_sim_perturbation(driver, rng, kp_range, kd_range, pen_pos_std, pen_rot_deg)

    controller = ResidualController(bundle.config)
    bound = bundle.config.get("action_bound", 1.0)
    hook.reset_episode()
    hook.on_clip_start(clip_id, first, end)

    guard_bad = 0
    failure: BaseException | None = None
    try:
        for tick in range(hold_steps + end - first):
            frame = first + max(0, tick - hold_steps)
            phase = "hold" if tick < hold_steps else "play"
            q, dq = driver.read()
            pose = driver.pen_pose()
            pos_err, axis_err = tracking_error(pose, bundle.references["object_pose"][frame])
            if phase == "play":
                if pos_err > max_pos_err or axis_err > max_axis_err:
                    guard_bad += 1
                    if guard_bad >= guard_patience:
                        raise RuntimeError(
                            f"pen tracking error sustained {guard_bad} ticks: "
                            f"{pos_err:.4f} m, {axis_err:.1f} deg"
                        )
                else:
                    guard_bad = 0

            obs = bundle.observation(frame, q, dq, pose, controller.last_action)
            base_action = policy(obs)
            delta = hook.step(
                obs=obs,
                base_action=base_action,
                frame=frame,
                phase=phase,
                pos_err=pos_err,
                axis_err=axis_err,
                blind=False,
            )
            action = (base_action + delta).astype(np.float32)
            if bound is not None:
                action = np.clip(action, -float(bound), float(bound)).astype(np.float32)
            desired = controller.target(bundle.references["joint_pos"][frame], action)
            target = np.clip(desired, bundle.limits[:, 0], bundle.limits[:, 1])
            driver.send(target)
    except RuntimeError as exc:
        failure = exc
    finally:
        driver.close()
        summary = hook.on_episode_end(failure=failure, completed=(failure is None))
    return summary


def evaluate_policy(
    bundle: Bundle,
    policy: Policy,
    clip_indices: list[int],
    agent: LatentModulatorSAC,
    reward_cfg: DenseRewardConfig,
    *,
    num_episodes: int,
    alpha_r: float | None,
    seed: int,
    hold_seconds: float,
    kp_range: tuple[float, float],
    kd_range: tuple[float, float],
    pen_pos_std: float,
    pen_rot_deg: float,
    max_pos_err: float,
    max_axis_err: float,
    guard_patience: int,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    hook = S3ResidualHook(
        agent,
        deterministic=True,
        alpha_r=alpha_r,
        reward_config=reward_cfg,
        collect_transitions=False,
    )
    passed = 0
    rewards: list[float] = []
    pos_errs: list[float] = []
    axis_errs: list[float] = []
    delta_l2s: list[float] = []
    for i in range(num_episodes):
        clip_idx = clip_indices[i % len(clip_indices)]
        res = run_sim_episode(
            bundle,
            policy,
            clip_idx,
            hook,
            rng=rng,
            hold_seconds=hold_seconds,
            kp_range=kp_range,
            kd_range=kd_range,
            pen_pos_std=pen_pos_std,
            pen_rot_deg=pen_rot_deg,
            max_pos_err=max_pos_err,
            max_axis_err=max_axis_err,
            guard_patience=guard_patience,
            apply_perturbation=(i > 0),
        )
        passed += int(res["outcome"] == "completed")
        rewards.append(float(res["total_reward"]))
        pos_errs.append(float(res["mean_pos_err_cm"]))
        axis_errs.append(float(res["mean_axis_err_deg"]))
        delta_l2s.append(float(res["mean_delta_l2"]))
    return {
        "episodes": int(num_episodes),
        "pass_rate": float(passed / max(1, num_episodes)),
        "mean_reward": float(np.mean(rewards)),
        "mean_pos_err_cm": float(np.nanmean(pos_errs)),
        "mean_axis_err_deg": float(np.nanmean(axis_errs)),
        "mean_delta_l2": float(np.mean(delta_l2s)),
    }


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--codec", type=Path, required=True, help="fitted codec .pt from s3_fit_codec.py")
    p.add_argument("--engine", choices=("onnx", "torchscript"), default="onnx")
    p.add_argument("--clip", help="clip ID or comma-separated list (default: first clip)")
    p.add_argument("--rollouts", type=int, default=40, help="number of MuJoCo warm-start rollouts")
    p.add_argument("--eval-episodes", type=int, default=8, help="fixed-seed perturbed eval episodes before & after")
    p.add_argument("--rollouts-per-update", type=int, default=2)
    p.add_argument("--min-replay-chunks", type=int, default=32)
    p.add_argument("--critic-updates", type=int, default=86, help="critic steps per update phase (RoboPSer Table S18)")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--critic-only", action="store_true", help="only calibrate twin critics; keep actor mean strictly 0 for safe real start")
    p.add_argument("--hidden-dims", type=int, nargs="+", default=[256, 256, 128])
    p.add_argument("--alpha-r", type=float, default=0.25, help="post-decoder action residual scale")
    p.add_argument("--max-delta-action", type=float, default=0.5)
    p.add_argument("--init-log-std", type=float, default=-1.65)
    p.add_argument("--actor-lr", type=float, default=3e-5)
    p.add_argument("--critic-lr", type=float, default=1e-4)
    p.add_argument("--alpha-lr", type=float, default=3e-5)
    p.add_argument("--hold-seconds", type=float, default=0.4)
    p.add_argument("--kp-range", type=float, nargs=2, default=(0.85, 1.05), metavar=("MIN", "MAX"))
    p.add_argument("--kd-range", type=float, nargs=2, default=(0.85, 1.15), metavar=("MIN", "MAX"))
    p.add_argument("--pen-pos-jitter", type=float, default=0.004)
    p.add_argument("--pen-rot-jitter-deg", type=float, default=5.0)
    p.add_argument("--max-position-error", type=float, default=0.15)
    p.add_argument("--max-axis-error-deg", type=float, default=120.0)
    p.add_argument("--guard-patience", type=int, default=15)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, required=True, help="output warm-started S3 checkpoint (.pt)")
    p.add_argument("--save-replay", type=Path, help="optional path to save sim replay buffer for RLPD mixing in real RL")
    return p


def main() -> None:
    args = parser().parse_args()
    t0 = time.monotonic()
    bundle = Bundle(args.bundle)
    policy = Policy(bundle, args.engine)
    clip_indices = _clip_list(bundle, args.clip)
    codec, codec_meta = StructuredResidualCodec.load(args.codec, device=args.device)
    if codec.obs_dim != bundle.observation_dim:
        raise SystemExit(f"codec obs_dim ({codec.obs_dim}) != bundle observation_dim ({bundle.observation_dim})")

    sac_cfg = SACConfig(
        hidden_dims=tuple(args.hidden_dims),
        init_log_std=args.init_log_std,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        alpha_lr=args.alpha_lr,
        alpha_r=args.alpha_r,
        max_delta_action=args.max_delta_action,
    )
    agent = LatentModulatorSAC(codec=codec, config=sac_cfg, device=args.device)
    reward_cfg = DenseRewardConfig()
    replay = ChunkReplayBuffer(obs_dim=agent.obs_dim, latent_dim=agent.latent_dim, capacity=100_000)

    eval_kwargs = dict(
        num_episodes=args.eval_episodes,
        seed=args.seed + 10_000,
        hold_seconds=args.hold_seconds,
        kp_range=tuple(args.kp_range),
        kd_range=tuple(args.kd_range),
        pen_pos_std=args.pen_pos_jitter,
        pen_rot_deg=args.pen_rot_jitter_deg,
        max_pos_err=args.max_position_error,
        max_axis_err=args.max_axis_error_deg,
        guard_patience=args.guard_patience,
    )
    base_eval = evaluate_policy(bundle, policy, clip_indices, agent, reward_cfg, alpha_r=0.0, **eval_kwargs)
    print(
        f"[warmstart] base_eval: pass={base_eval['pass_rate']*100:.1f}% "
        f"reward={base_eval['mean_reward']:.1f} pos={base_eval['mean_pos_err_cm']:.2f}cm "
        f"axis={base_eval['mean_axis_err_deg']:.1f}deg",
        flush=True,
    )

    train_rng = np.random.default_rng(args.seed)
    train_hook = S3ResidualHook(
        agent,
        deterministic=False,
        alpha_r=args.alpha_r,
        reward_config=reward_cfg,
        collect_transitions=True,
    )
    last_metrics: dict[str, float] = {}
    train_passed = 0
    for ep in range(1, args.rollouts + 1):
        clip_idx = clip_indices[(ep - 1) % len(clip_indices)]
        res = run_sim_episode(
            bundle,
            policy,
            clip_idx,
            train_hook,
            rng=train_rng,
            hold_seconds=args.hold_seconds,
            kp_range=tuple(args.kp_range),
            kd_range=tuple(args.kd_range),
            pen_pos_std=args.pen_pos_jitter,
            pen_rot_deg=args.pen_rot_jitter_deg,
            max_pos_err=args.max_position_error,
            max_axis_err=args.max_axis_error_deg,
            guard_patience=args.guard_patience,
            apply_perturbation=True,
        )
        replay.extend(train_hook.transitions)
        train_passed += int(res["outcome"] == "completed")

        if ep % args.rollouts_per_update == 0 and len(replay) >= args.min_replay_chunks:
            last_metrics = agent.update(
                replay,
                critic_updates=args.critic_updates,
                batch_size=args.batch_size,
                update_actor=(not args.critic_only),
            )
        if ep == 1 or ep == args.rollouts or ep % max(1, args.rollouts // 5) == 0:
            q_str = f"q={last_metrics.get('q_mean', 0.0):.2f} closs={last_metrics.get('critic_loss', 0.0):.4f}" if last_metrics else "warming_buffer"
            print(
                f"[warmstart] ep {ep:3d}/{args.rollouts} outcome={res['outcome']:9s} "
                f"R={res['total_reward']:6.1f} chunks={len(replay):5d} {q_str}",
                flush=True,
            )

    post_eval = evaluate_policy(bundle, policy, clip_indices, agent, reward_cfg, alpha_r=args.alpha_r, **eval_kwargs)
    print(
        f"[warmstart] post_eval: pass={post_eval['pass_rate']*100:.1f}% "
        f"reward={post_eval['mean_reward']:.1f} pos={post_eval['mean_pos_err_cm']:.2f}cm "
        f"axis={post_eval['mean_axis_err_deg']:.1f}deg delta_l2={post_eval['mean_delta_l2']:.4f}",
        flush=True,
    )

    replay_path = args.save_replay or args.out.with_name(f"{args.out.stem}_replay.pt")
    replay.save(replay_path)
    meta = {
        "bundle": str(bundle.directory),
        "bundle_name": bundle.directory.name,
        "clips": [bundle.clip_ids[i] for i in clip_indices],
        "codec_path": str(args.codec.resolve()),
        "codec_meta": codec_meta,
        "critic_only": bool(args.critic_only),
        "train_rollouts": int(args.rollouts),
        "train_pass_rate": float(train_passed / max(1, args.rollouts)),
        "base_eval": base_eval,
        "post_eval": post_eval,
        "last_sac_metrics": last_metrics,
        "sim_replay_path": str(replay_path),
        "elapsed_seconds": float(time.monotonic() - t0),
    }
    saved = agent.save(args.out, metadata=meta)
    print(
        json.dumps(
            {
                "saved": str(saved),
                "sim_replay": str(replay_path),
                "replay_chunks": len(replay),
                "base_eval": base_eval,
                "post_eval": post_eval,
                "elapsed_seconds": round(time.monotonic() - t0, 2),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
