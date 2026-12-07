"""Interactive real-world (and MuJoCo/mock) RoboPSer-S3 online SAC training loop.

Wraps the exact same `control.run(...)` safety loop as `play_real.py` (TargetGuard,
RS485 freeze guard, pose outlier filter, wait-start, mirror frame streaming, and full
`.npz` telemetry logging), while collecting variable-horizon latent residual chunk
transitions and running RoboPSer Table S18 SAC updates between rollouts.

Operator workflow on `--backend real`:
  1. Place the pen at the start pose (`--wait-start` holds until 'c', 'b' aborts).
  2. During play: press 'b' immediately if the pen drops so SAC receives a clean drop
     terminal signal (`done=True`, `-15.0` penalty).
  3. Hardware/USB/setup faults (`stale`, `HandState`, `start pose`, `b before playback`)
     are auto-discarded and never pollute the replay buffer.
  4. After each valid rollout, choose:
       [Enter] keep & next rollout
       x       discard (bad reset / camera glitch)
       d       retroactively mark as DROP & keep
       e       keep & run next rollout as deterministic eval
       q       keep, save checkpoint/replay & exit
       xq      discard & exit
  5. Every `--cooldown-minutes` (default 30 min), prints a motor cooldown reminder.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from deploy.dex5s_pen_spin.lib.control import run as control_run
from deploy.dex5s_pen_spin.lib.core import Bundle
from deploy.dex5s_pen_spin.lib.residual_s3 import (
    ChunkReplayBuffer,
    DenseRewardConfig,
    LatentModulatorSAC,
    S3ResidualHook,
    SACConfig,
    StructuredResidualCodec,
)
from deploy.dex5s_pen_spin.scripts.play_real import parser as play_real_parser


def build_parser() -> argparse.ArgumentParser:
    p = play_real_parser()
    p.description = __doc__
    g = p.add_argument_group("RoboPSer-S3 online RL options")
    g.add_argument("--out-dir", type=Path, required=True, help="directory for checkpoints, replay buffer, train_log.jsonl, and rollout npz logs")
    g.add_argument("--resume", type=Path, help="resume from an existing S3 --out-dir or agent .pt checkpoint")
    g.add_argument("--init-ckpt", type=Path, help="initialize from a warm-started S3 agent .pt checkpoint")
    g.add_argument("--codec", type=Path, help="initialize a fresh zero-mean SAC agent from a fitted codec .pt")
    g.add_argument("--sim-replay", type=Path, help="optional sim ChunkReplayBuffer .pt for mixed sim+real SAC batches")
    g.add_argument("--sim-replay-ratio", type=float, default=0.25, help="fraction of each SAC batch sampled from --sim-replay (default: 0.25)")
    g.add_argument("--max-rollouts", type=int, default=0, help="stop after N valid rollouts (0 = interactive until quit)")
    g.add_argument("--rollouts-per-update", type=int, default=3, help="run SAC update every K valid rollouts (default: 3)")
    g.add_argument("--min-replay-chunks", type=int, default=32, help="minimum real chunks before starting SAC updates (default: 32)")
    g.add_argument("--critic-only-rollouts", type=int, default=0, help="first N valid rollouts update critics only (actor stays at init)")
    g.add_argument("--critic-updates", type=int, default=40, help="critic gradient steps per update phase (default: 40, conservative anti-overfit)")
    g.add_argument("--batch-size", type=int, default=256)
    g.add_argument("--eval-every", type=int, default=5, help="run 1 deterministic eval rollout every N valid training rollouts (0 disables)")
    g.add_argument("--hidden-dims", type=int, nargs="+", default=[256, 256, 128])
    g.add_argument("--alpha-r", type=float, help="override post-decoder action residual scale alpha_r (default: ckpt or 0.25)")
    g.add_argument("--beta-r", type=float, help="override pre-decoder latent residual scale beta_r")
    g.add_argument("--active-frames", type=int, nargs=2, metavar=("START", "END"),
                   help="clip-relative frame window [START, END] where residual engages (0 outside window; saved into ckpt)")
    g.add_argument("--zero-anchor-weight", type=float, default=0.5, help="conservative actor zero-anchor L2 weight (default: 0.5)")
    g.add_argument("--log-std-max", type=float, default=-1.0, help="upper cap on actor log_std to prevent entropy blowup (default: -1.0)")
    g.add_argument("--drop-penalty", type=float, default=-120.0, help="terminal drop penalty (default: -120.0)")
    g.add_argument("--max-delta-action", type=float, default=0.5)
    g.add_argument("--init-log-std", type=float, default=-1.65)
    g.add_argument("--actor-lr", type=float, default=5e-5)
    g.add_argument("--critic-lr", type=float, default=1e-4)
    g.add_argument("--alpha-lr", type=float, default=1e-4)
    g.add_argument("--train-device", default="auto", help="torch device for SAC updates & inference (default: auto)")
    g.add_argument("--cooldown-minutes", type=float, default=30.0, help="thermal cooldown reminder interval on real hardware (0 disables)")
    g.add_argument("--non-interactive", action="store_true", help="skip operator prompts (for automated MuJoCo/mock runs)")
    g.add_argument("--seed", type=int, default=42)
    return p


def _init_agent_and_replay(args, bundle: Bundle) -> tuple[LatentModulatorSAC, ChunkReplayBuffer, dict]:
    sources = [bool(args.resume), bool(args.init_ckpt), bool(args.codec)]
    if sum(sources) != 1:
        raise SystemExit("Provide exactly one of --resume, --init-ckpt, or --codec.")

    state = {"valid_rollouts": 0, "eval_rollouts": 0, "best_score": -float("inf")}

    if args.resume is not None:
        rpath = args.resume
        if rpath.is_dir():
            ckpt_path = rpath / "latest.pt"
            replay_path = rpath / "replay.pt"
        else:
            ckpt_path = rpath
            replay_path = rpath.parent / "replay.pt"
        agent, meta = LatentModulatorSAC.load(ckpt_path, device=args.train_device, load_optimizers=True)
        if replay_path.exists():
            replay = ChunkReplayBuffer.load(replay_path, capacity=100_000)
        else:
            replay = ChunkReplayBuffer(agent.obs_dim, agent.latent_dim, capacity=100_000)
        state["valid_rollouts"] = int(meta.get("valid_rollouts", 0))
        state["eval_rollouts"] = int(meta.get("eval_rollouts", 0))
        state["best_score"] = float(meta.get("best_score", -float("inf")))
        print(
            f"[S3] Resumed from {ckpt_path} (valid_rollouts={state['valid_rollouts']}, "
            f"replay_chunks={len(replay)}, critic_updates={agent.total_critic_updates})",
            flush=True,
        )
    elif args.init_ckpt is not None:
        agent, _ = LatentModulatorSAC.load(args.init_ckpt, device=args.train_device, load_optimizers=True)
        replay = ChunkReplayBuffer(agent.obs_dim, agent.latent_dim, capacity=100_000)
        print(
            f"[S3] Initialized from warm-start checkpoint {args.init_ckpt} "
            f"(critic_updates={agent.total_critic_updates})",
            flush=True,
        )
    else:
        codec, _ = StructuredResidualCodec.load(args.codec, device=args.train_device)
        if args.beta_r is not None:
            codec.beta_r = float(args.beta_r)
        af_start, af_end = (int(args.active_frames[0]), int(args.active_frames[1])) if args.active_frames else (0, 0)
        sac_cfg = SACConfig(
            hidden_dims=tuple(args.hidden_dims),
            init_log_std=args.init_log_std,
            log_std_max=args.log_std_max,
            actor_lr=args.actor_lr,
            critic_lr=args.critic_lr,
            alpha_lr=args.alpha_lr,
            zero_anchor_weight=args.zero_anchor_weight,
            alpha_r=(0.25 if args.alpha_r is None else float(args.alpha_r)),
            max_delta_action=args.max_delta_action,
            active_frame_start=af_start,
            active_frame_end=af_end,
        )
        agent = LatentModulatorSAC(codec=codec, config=sac_cfg, device=args.train_device)
        replay = ChunkReplayBuffer(agent.obs_dim, agent.latent_dim, capacity=100_000)
        print(
            f"[S3] Fresh zero-mean SAC initialized from codec {args.codec} "
            f"(mode={codec.mode}, T_c={codec.chunk_len}, d_z={codec.latent_dim}, "
            f"beta_r={codec.beta_r}, alpha_r={sac_cfg.alpha_r}, active_frames=[{af_start},{af_end}])",
            flush=True,
        )

    if agent.obs_dim != bundle.observation_dim:
        raise SystemExit(f"S3 agent obs_dim ({agent.obs_dim}) != bundle observation_dim ({bundle.observation_dim})")
    if args.resume is not None and len(replay) > 0:
        old_eff = float(agent.codec.beta_r) * float(agent.config.alpha_r)
        new_beta = float(args.beta_r) if args.beta_r is not None else float(agent.codec.beta_r)
        new_alpha = float(args.alpha_r) if args.alpha_r is not None else float(agent.config.alpha_r)
        new_eff = new_beta * new_alpha
        if old_eff > 0 and abs(new_eff - old_eff) / old_eff > 0.25:
            raise SystemExit(
                f"Refusing to --resume with >25% residual scale change (old beta*alpha={old_eff:.4f} vs new {new_eff:.4f}) "
                "because existing replay.pt delta_z semantics would become invalid. Start a fresh --out-dir instead."
            )
    if args.alpha_r is not None:
        agent.config.alpha_r = float(args.alpha_r)
    if args.beta_r is not None:
        agent.codec.beta_r = float(args.beta_r)
    if args.active_frames is not None:
        agent.config.active_frame_start = int(args.active_frames[0])
        agent.config.active_frame_end = int(args.active_frames[1])
    agent.config.zero_anchor_weight = float(args.zero_anchor_weight)
    agent.config.log_std_max = float(args.log_std_max)
    agent.actor.log_std_max = float(args.log_std_max)
    # Sync CLI learning rates onto loaded optimizers so --resume / --init-ckpt respects LR adjustments
    agent.config.actor_lr = float(args.actor_lr)
    agent.config.critic_lr = float(args.critic_lr)
    agent.config.alpha_lr = float(args.alpha_lr)
    for pg in agent.actor_opt.param_groups:
        pg["lr"] = agent.config.actor_lr
    for pg in agent.critic_opt.param_groups:
        pg["lr"] = agent.config.critic_lr
    for pg in agent.alpha_opt.param_groups:
        pg["lr"] = agent.config.alpha_lr
    return agent, replay, state


def _append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _prompt_operator() -> str:
    prompt = (
        "[S3] Action: [Enter]=keep&next | x=discard | d=mark DROP | "
        "e=keep & eval next | q=keep&quit | xq=discard&quit > "
    )
    try:
        return input(prompt).strip().lower()
    except EOFError:
        return "q"


def main() -> None:
    p = build_parser()
    args = p.parse_args()
    np.random.seed(args.seed)

    out_dir = args.out_dir
    rollout_log_dir = out_dir / "rollouts"
    out_dir.mkdir(parents=True, exist_ok=True)
    rollout_log_dir.mkdir(parents=True, exist_ok=True)
    log_jsonl = out_dir / "train_log.jsonl"

    bundle = Bundle(args.bundle)
    agent, replay, state = _init_agent_and_replay(args, bundle)

    aux_replay: ChunkReplayBuffer | None = None
    if args.sim_replay is not None:
        aux_replay = ChunkReplayBuffer.load(args.sim_replay)
        print(
            f"[S3] Loaded sim replay {args.sim_replay} ({len(aux_replay)} chunks, mix_ratio={args.sim_replay_ratio})",
            flush=True,
        )

    reward_cfg = DenseRewardConfig(drop_penalty=float(args.drop_penalty))
    interactive = (not args.non_interactive) and (args.backend == "real")
    if args.non_interactive and args.max_rollouts <= 0:
        raise SystemExit("--non-interactive requires --max-rollouts > 0")

    session_start = time.monotonic()
    last_cooldown_warn = session_start
    rollout_idx = 0
    force_eval_next = False
    recent_outcomes: list[bool] = []
    alpha_r = args.alpha_r if args.alpha_r is not None else agent.config.alpha_r

    while True:
        if args.max_rollouts > 0 and state["valid_rollouts"] >= args.max_rollouts:
            break

        if args.backend == "real" and args.cooldown_minutes > 0:
            elapsed_min = (time.monotonic() - last_cooldown_warn) / 60.0
            if elapsed_min >= args.cooldown_minutes:
                print(
                    f"\n[S3 THERMAL REMINDER] {elapsed_min:.1f} min elapsed on real hardware — "
                    "consider pausing 5-10 min to let Dex5S motors cool down.\n",
                    flush=True,
                )
                last_cooldown_warn = time.monotonic()

        is_eval = force_eval_next or (
            args.eval_every > 0
            and state["valid_rollouts"] > 0
            and state["valid_rollouts"] % args.eval_every == 0
            and state["eval_rollouts"] < state["valid_rollouts"] // args.eval_every
        )
        force_eval_next = False
        rollout_idx += 1

        mode_tag = "EVAL(det)" if is_eval else "TRAIN(stoch)"
        print(
            f"\n[S3] === Rollout #{rollout_idx} ({mode_tag}) | valid={state['valid_rollouts']} "
            f"| replay={len(replay)} chunks | updates={agent.total_critic_updates} | alpha_r={alpha_r:.3f} ===",
            flush=True,
        )

        hook = S3ResidualHook(
            agent,
            deterministic=is_eval,
            alpha_r=alpha_r,
            beta_r=args.beta_r,
            reward_config=reward_cfg,
            collect_transitions=(not is_eval),
        )

        # Route per-rollout telemetry into out_dir/rollouts/ with unique rollout index
        run_args = argparse.Namespace(**vars(args))
        mode_short = "eval" if is_eval else "train"
        ts_tag = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        run_args.log = rollout_log_dir / f"r{rollout_idx:04d}_{mode_short}_{ts_tag}.npz"
        run_args.residual_ckpt = None  # We pass residual_hook directly

        run_result = None
        run_exc: BaseException | None = None
        try:
            run_result = control_run(run_args, residual_hook=hook)
        except KeyboardInterrupt:
            print("\n[S3] Interrupted by Ctrl-C; saving latest state and exiting.", flush=True)
            break
        except BaseException as exc:
            run_exc = exc

        summary = hook.summary()
        outcome = summary["outcome"]
        print(
            f"[S3] Result: outcome={outcome} | play_ticks={summary['play_ticks']} "
            f"| chunks={summary['num_chunks']} | R={summary['total_reward']:.1f} "
            f"| pos={summary['mean_pos_err_cm']:.2f}cm | axis={summary['mean_axis_err_deg']:.1f}deg "
            f"| delta_l2={summary['mean_delta_l2']:.4f}"
            + (f" | err={run_exc}" if run_exc is not None else ""),
            flush=True,
        )

        if outcome == "hardware_fault":
            print("[S3] Auto-discarded hardware/setup fault (NOT added to replay).", flush=True)
            _append_jsonl(
                log_jsonl,
                {
                    "ts": datetime.datetime.now().isoformat(timespec="seconds"),
                    "rollout_idx": rollout_idx,
                    "mode": mode_tag,
                    "kept": False,
                    "reason": "hardware_fault",
                    "error": str(run_exc) if run_exc is not None else "",
                    **summary,
                },
            )
            if interactive:
                cmd = input("[S3] Hardware fault — press [Enter] to retry or 'q' to quit > ").strip().lower()
                if cmd == "q":
                    break
            elif args.backend != "real":
                # In automated non-real runs, abort on unexpected infrastructure errors
                raise RuntimeError(f"Non-real S3 rollout failed with hardware_fault: {run_exc}") from run_exc
            continue

        keep = True
        quit_after = False
        if interactive:
            cmd = _prompt_operator()
            if cmd == "x":
                keep = False
            elif cmd == "xq":
                keep = False
                quit_after = True
            elif cmd == "d":
                hook.override_outcome_dropped()
                summary = hook.summary()
                outcome = summary["outcome"]
                print(f"[S3] Overridden to DROPPED (updated R={summary['total_reward']:.1f}).", flush=True)
            elif cmd == "e":
                force_eval_next = True
            elif cmd == "q":
                quit_after = True

        sac_metrics: dict[str, float] = {}
        if keep:
            if is_eval:
                state["eval_rollouts"] += 1
                eval_score = float(summary["total_reward"]) + (500.0 if outcome == "completed" else 0.0)
                if eval_score > state["best_score"]:
                    state["best_score"] = eval_score
                    agent.save(
                        out_dir / "best.pt",
                        metadata={
                            "bundle": str(bundle.directory),
                            "valid_rollouts": state["valid_rollouts"],
                            "eval_rollouts": state["eval_rollouts"],
                            "best_score": state["best_score"],
                            "eval_summary": summary,
                        },
                    )
                    print(f"[S3] New best eval checkpoint -> {out_dir / 'best.pt'}", flush=True)
            else:
                added = replay.extend(hook.transitions)
                state["valid_rollouts"] += 1
                recent_outcomes.append(outcome == "completed")
                recent_outcomes = recent_outcomes[-10:]

                if (
                    state["valid_rollouts"] % max(1, args.rollouts_per_update) == 0
                    and len(replay) >= args.min_replay_chunks
                ):
                    update_actor = state["valid_rollouts"] > args.critic_only_rollouts
                    t_upd = time.monotonic()
                    sac_metrics = agent.update(
                        replay,
                        critic_updates=args.critic_updates,
                        batch_size=args.batch_size,
                        aux_replay=aux_replay,
                        aux_ratio=(args.sim_replay_ratio if aux_replay is not None else 0.0),
                        update_actor=update_actor,
                    )
                    dt_upd = time.monotonic() - t_upd
                    print(
                        f"[S3] SAC update ({args.critic_updates} steps in {dt_upd:.2f}s, actor={update_actor}): "
                        f"q={sac_metrics['q_mean']:.2f} closs={sac_metrics['critic_loss']:.4f} "
                        f"aloss={sac_metrics['actor_loss']:.3f} alpha={sac_metrics['alpha']:.4f} "
                        f"H={sac_metrics['entropy']:.2f} (added {added} chunks, total={len(replay)})",
                        flush=True,
                    )

            # Always persist rolling checkpoint & replay after every kept rollout
            save_meta = {
                "bundle": str(bundle.directory),
                "clip": args.clip,
                "valid_rollouts": state["valid_rollouts"],
                "eval_rollouts": state["eval_rollouts"],
                "best_score": state["best_score"],
                "recent_pass_rate_10": float(np.mean(recent_outcomes)) if recent_outcomes else float("nan"),
                "last_sac_metrics": sac_metrics,
            }
            agent.save(out_dir / "latest.pt", metadata=save_meta)
            replay.save(out_dir / "replay.pt")
            if not (out_dir / "best.pt").exists():
                agent.save(out_dir / "best.pt", metadata=save_meta)

        _append_jsonl(
            log_jsonl,
            {
                "ts": datetime.datetime.now().isoformat(timespec="seconds"),
                "rollout_idx": rollout_idx,
                "mode": mode_tag,
                "kept": keep,
                "valid_rollouts": state["valid_rollouts"],
                "replay_chunks": len(replay),
                "log_path": run_result.get("log_path") if isinstance(run_result, dict) else None,
                "error": str(run_exc) if run_exc is not None else "",
                **summary,
                "sac": sac_metrics,
            },
        )

        if quit_after:
            break

    print(
        json.dumps(
            {
                "out_dir": str(out_dir),
                "latest_ckpt": str(out_dir / "latest.pt"),
                "best_ckpt": str(out_dir / "best.pt"),
                "replay_path": str(out_dir / "replay.pt"),
                "valid_rollouts": state["valid_rollouts"],
                "eval_rollouts": state["eval_rollouts"],
                "replay_chunks": len(replay),
                "total_critic_updates": agent.total_critic_updates,
                "total_actor_updates": agent.total_actor_updates,
                "elapsed_seconds": round(time.monotonic() - session_start, 2),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
