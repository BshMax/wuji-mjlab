"""Interactive real-world (and MuJoCo/mock) narrow-window low-dim CEM residual tuner.

Replaces high-dimensional 16D online SAC when only 15-30 real rollouts are
available for a single stubborn clip window (e.g. frames [500, 610] on clip_002
or [500, 703] on clip_006).

Key properties:
  - Strict window locality: bit-identical 0.0 outside [--active-frames START END]
    with symmetric raised-cosine ramp-in AND ramp-out.
  - Ultra-low-dimensional search (4-8 params): either `--joints gap6` / custom
    joint list OR `--codec ... --pca-dims 6` synergy modes.
  - Antithetic paired sampling (mu + delta, mu - delta) + damped elite-weighted
    CEM updates + hard std bounds [sigma_min, sigma_max] (zero Critic overfit,
    zero entropy blowup).
  - Pre-window drops (`active_ticks == 0`) and hardware faults are automatically
    discarded so setup errors never pollute window optimization.
  - Output checkpoints (`best.pt` / `latest.pt`) plug directly into
    `play_real.py --residual-ckpt ...` with <0.02 ms CPU NumPy overhead.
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
from deploy.dex5s_pen_spin.lib.residual_cem import (
    JOINT_PRESETS,
    CEMResidualHook,
    WindowCEMConfig,
    WindowCEMOptimizer,
    build_basis_from_codec,
    build_basis_from_joints,
)
from deploy.dex5s_pen_spin.scripts.play_real import parser as play_real_parser


def build_parser() -> argparse.ArgumentParser:
    p = play_real_parser()
    p.description = __doc__
    g = p.add_argument_group("Narrow-window low-dim CEM residual options")
    g.add_argument("--out-dir", type=Path, required=True, help="directory for checkpoints, train_log.jsonl, and rollout npz logs")
    g.add_argument("--resume", type=Path, help="resume from an existing CEM --out-dir or .pt checkpoint")
    g.add_argument("--codec", type=Path, help="extract top-K 22D synergy basis from a fitted S3 PCA codec .pt")
    g.add_argument("--pca-dims", type=int, default=6, help="number of PCA synergy modes when using --codec (default: 6)")
    g.add_argument(
        "--joints",
        type=str,
        help=f"direct joint basis: preset {list(JOINT_PRESETS)} or comma-separated joint names/substrings",
    )
    g.add_argument(
        "--active-frames",
        type=int,
        nargs=2,
        metavar=("START", "END"),
        help="required on fresh runs: clip-relative frame window [START, END] where residual engages (0 outside)",
    )
    g.add_argument("--ramp-ticks", type=int, default=10, help="symmetric cosine ramp-in & ramp-out ticks at window edges (default: 10)")
    g.add_argument("--num-knots", type=int, default=1, help="temporal knots inside the window (1=single bump, 2=early+late; default: 1)")
    g.add_argument("--gen-size", type=int, default=6, help="valid training rollouts per CEM generation (even for antithetic pairs; default: 6)")
    g.add_argument("--elite-frac", type=float, default=0.35, help="top fraction of pooled rollouts used as elites (default: 0.35)")
    g.add_argument("--mean-lr", type=float, default=0.70, help="damped Polyak step toward elite mean (default: 0.70)")
    g.add_argument("--sigma-init", type=float, default=0.08, help="initial exploration std in unit-norm basis coords (default: 0.08)")
    g.add_argument("--sigma-min", type=float, default=0.025, help="minimum exploration std (default: 0.025)")
    g.add_argument("--sigma-max", type=float, default=0.12, help="hard upper cap on exploration std (default: 0.12)")
    g.add_argument("--sigma-decay", type=float, default=0.85, help="per-generation std decay factor (default: 0.85)")
    g.add_argument("--theta-max", type=float, default=0.35, help="hard box cap on each basis coordinate (default: 0.35)")
    g.add_argument("--max-delta-action", type=float, default=0.25, help="hard per-joint delta_action safety cap in raw units (default: 0.25)")
    g.add_argument("--survival-margin", type=int, default=50, help="ticks after END included in survival/anti-jam scoring (default: 50)")
    g.add_argument("--jam-axis-thresh", type=float, default=45.0, help="axis error (deg) above which jam penalty applies (default: 45.0)")
    g.add_argument("--l2-penalty", type=float, default=2.0, help="gentle L2 preference for minimal residual (default: 2.0)")
    g.add_argument("--eval-every", type=int, default=6, help="run 1 deterministic eval (theta=mean) every N valid train rollouts (0 disables; default: 6)")
    g.add_argument("--max-rollouts", type=int, default=0, help="stop after N valid training rollouts (0 = interactive until quit)")
    g.add_argument("--cooldown-minutes", type=float, default=20.0, help="motor thermal cooldown reminder interval on real hardware (default: 20 min)")
    g.add_argument("--non-interactive", action="store_true", help="skip operator prompts (for automated mock/MuJoCo runs)")
    g.add_argument("--seed", type=int, default=42)
    return p


def _init_optimizer(args, bundle: Bundle) -> tuple[WindowCEMOptimizer, dict]:
    state = {"valid_rollouts": 0, "eval_rollouts": 0, "best_eval_score": -float("inf")}
    if args.resume is not None:
        rpath = args.resume
        ckpt_path = (rpath / "latest.pt") if rpath.is_dir() else rpath
        opt, meta = WindowCEMOptimizer.load(ckpt_path)
        state["valid_rollouts"] = int(meta.get("valid_rollouts", opt.total_train_rollouts()))
        state["eval_rollouts"] = int(meta.get("eval_rollouts", 0))
        state["best_eval_score"] = float(meta.get("best_eval_score", -float("inf")))
        # Allow live tuning of gen_size/sigma bounds/mean_lr on resume without invalidating history
        opt.config.gen_size = int(args.gen_size)
        opt.config.elite_frac = float(args.elite_frac)
        opt.config.mean_lr = float(args.mean_lr)
        opt.config.sigma_min = float(args.sigma_min)
        opt.config.sigma_max = float(args.sigma_max)
        opt.config.sigma_decay = float(args.sigma_decay)
        opt.std = np.clip(opt.std, opt.config.sigma_min, opt.config.sigma_max).astype(np.float32)
        print(
            f"[CEM] Resumed {ckpt_path} | gen={opt.generation} valid={state['valid_rollouts']} "
            f"| window=[{opt.config.active_frame_start},{opt.config.active_frame_end}] "
            f"| mean={opt.describe_theta()}",
            flush=True,
        )
        return opt, state

    if args.active_frames is None:
        raise SystemExit("Fresh CEM run requires --active-frames START END (e.g. --active-frames 500 610).")
    if bool(args.codec) == bool(args.joints):
        raise SystemExit("Provide exactly one of --joints (e.g. gap6) or --codec for a fresh CEM run.")

    if args.joints:
        basis, labels = build_basis_from_joints(bundle.joint_names, args.joints)
        basis_kind = f"joints:{args.joints}"
    else:
        basis, labels = build_basis_from_codec(args.codec, pca_dims=args.pca_dims)
        basis_kind = f"codec-pca:{args.pca_dims}"

    clip_id = args.clip or bundle.clip_ids[0]
    cfg = WindowCEMConfig(
        active_frame_start=int(args.active_frames[0]),
        active_frame_end=int(args.active_frames[1]),
        ramp_ticks=int(args.ramp_ticks),
        num_knots=int(args.num_knots),
        action_dim=len(bundle.joint_names),
        max_delta_action=float(args.max_delta_action),
        alpha_r=1.0,
        survival_margin_ticks=int(args.survival_margin),
        gen_size=int(args.gen_size),
        elite_frac=float(args.elite_frac),
        mean_lr=float(args.mean_lr),
        sigma_init=float(args.sigma_init),
        sigma_min=float(args.sigma_min),
        sigma_max=float(args.sigma_max),
        sigma_decay=float(args.sigma_decay),
        theta_max=float(args.theta_max),
        l2_penalty=float(args.l2_penalty),
        jam_axis_thresh_deg=float(args.jam_axis_thresh),
        clip_id=str(clip_id),
        basis_kind=basis_kind,
    )
    opt = WindowCEMOptimizer(cfg, basis, labels)
    print(
        f"[CEM] Initialized fresh {opt.num_params}D tuner ({basis_kind}, knots={cfg.num_knots}) "
        f"| clip={clip_id} | window=[{cfg.active_frame_start},{cfg.active_frame_end}] "
        f"| ramp=±{cfg.ramp_ticks} | sigma={cfg.sigma_init:.3f} (bounds [{cfg.sigma_min:.3f},{cfg.sigma_max:.3f}]) "
        f"| basis={labels}",
        flush=True,
    )
    return opt, state


def _append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _prompt_operator() -> str:
    prompt = (
        "[CEM] Action: [Enter]=keep&next | x=discard | d=mark STUCK/DROP | "
        "e=keep & eval next | q=keep&quit | xq=discard&quit > "
    )
    try:
        return input(prompt).strip().lower()
    except EOFError:
        return "q"


def main() -> None:
    p = build_parser()
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)

    out_dir = args.out_dir
    rollout_log_dir = out_dir / "rollouts"
    out_dir.mkdir(parents=True, exist_ok=True)
    rollout_log_dir.mkdir(parents=True, exist_ok=True)
    log_jsonl = out_dir / "train_log.jsonl"

    bundle = Bundle(args.bundle)
    opt, state = _init_optimizer(args, bundle)

    interactive = (not args.non_interactive) and (args.backend == "real")
    if args.non_interactive and args.max_rollouts <= 0:
        raise SystemExit("--non-interactive requires --max-rollouts > 0")

    session_start = time.monotonic()
    last_cooldown_warn = session_start
    rollout_idx = 0
    force_eval_next = False
    action_scale = float(bundle.config.get("action_scale", 0.5))

    while True:
        if args.max_rollouts > 0 and state["valid_rollouts"] >= args.max_rollouts:
            break

        if args.backend == "real" and args.cooldown_minutes > 0:
            elapsed_min = (time.monotonic() - last_cooldown_warn) / 60.0
            if elapsed_min >= args.cooldown_minutes:
                print(
                    f"\n[CEM THERMAL REMINDER] {elapsed_min:.1f} min elapsed on real hardware — "
                    "consider pausing 5-10 min so Dex5S motors (esp. thumb roll) cool down.\n",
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

        if is_eval:
            theta = opt.mean.copy()
            mode_tag = "EVAL(mean)"
        else:
            theta = opt.sample_candidate(rng)
            mode_tag = f"PROBE(g{opt.generation})"

        print(
            f"\n[CEM] === Rollout #{rollout_idx} ({mode_tag}) | valid={state['valid_rollouts']} "
            f"| gen={opt.generation} ({opt.train_count_in_current_gen()}/{opt.config.gen_size}) "
            f"| std={float(opt.std.mean()):.3f} ===",
            flush=True,
        )
        print(f"[CEM] Candidate theta: {opt.describe_theta(theta, action_scale=action_scale)}", flush=True)

        hook = CEMResidualHook(opt, theta=theta, alpha_r=1.0, enforce_clip_match=True)

        run_args = argparse.Namespace(**vars(args))
        mode_short = "eval" if is_eval else f"g{opt.generation}"
        ts_tag = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        run_args.log = rollout_log_dir / f"r{rollout_idx:04d}_{mode_short}_{ts_tag}.npz"
        run_args.residual_ckpt = None

        run_result = None
        run_exc: BaseException | None = None
        try:
            run_result = control_run(run_args, residual_hook=hook)
        except KeyboardInterrupt:
            print("\n[CEM] Interrupted by Ctrl-C; saving latest checkpoint and exiting.", flush=True)
            break
        except BaseException as exc:
            run_exc = exc

        summary = hook.summary()
        outcome = summary["outcome"]
        print(
            f"[CEM] Result: outcome={outcome} | survived_win={summary['survived_window']} "
            f"| score={summary['score']:.1f} | play={summary['play_ticks']} active={summary['active_ticks']} "
            f"| win_pos={summary['win_pos_err_cm']:.2f}cm win_ax={summary['win_axis_err_deg']:.1f}° "
            f"(peak={summary['win_max_axis_err_deg']:.1f}°) | max_delta≈{summary['max_delta_deg_at_0p5']:.2f}°"
            + (f" | err={run_exc}" if run_exc is not None else ""),
            flush=True,
        )

        if outcome in ("hardware_fault", "pre_window_drop"):
            reason = outcome
            print(f"[CEM] Auto-discarded {reason} (NOT counted toward generation).", flush=True)
            # Re-queue this probe so antithetic pairing stays balanced
            if not is_eval:
                opt._pending.insert(0, theta.copy())
            _append_jsonl(
                log_jsonl,
                {
                    "ts": datetime.datetime.now().isoformat(timespec="seconds"),
                    "rollout_idx": rollout_idx,
                    "mode": mode_tag,
                    "kept": False,
                    "reason": reason,
                    "theta": theta.tolist(),
                    "error": str(run_exc) if run_exc is not None else "",
                    **summary,
                },
            )
            if interactive:
                cmd = input(f"[CEM] {reason} — press [Enter] to retry or 'q' to quit > ").strip().lower()
                if cmd == "q":
                    break
            elif args.backend != "real" and outcome == "hardware_fault":
                raise RuntimeError(f"Non-real CEM rollout failed with hardware_fault: {run_exc}") from run_exc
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
                print(f"[CEM] Overridden to STUCK/DROPPED (updated score={summary['score']:.1f}).", flush=True)
            elif cmd == "e":
                force_eval_next = True
            elif cmd == "q":
                quit_after = True

        cem_metrics: dict[str, float] = {}
        if keep:
            opt.record_rollout(
                theta=theta,
                score=float(summary["score"]),
                outcome=outcome,
                survived_window=bool(summary["survived_window"]),
                is_eval=is_eval,
                summary=summary,
            )
            if is_eval:
                state["eval_rollouts"] += 1
                eval_score = float(summary["score"])
                if eval_score > state["best_eval_score"]:
                    state["best_eval_score"] = eval_score
                    opt.save(
                        out_dir / "best.pt",
                        metadata={
                            "bundle": str(bundle.directory),
                            "clip": opt.config.clip_id,
                            "valid_rollouts": state["valid_rollouts"],
                            "eval_rollouts": state["eval_rollouts"],
                            "best_eval_score": state["best_eval_score"],
                            "eval_summary": summary,
                        },
                        deploy_theta=theta,
                    )
                    print(f"[CEM] New best eval checkpoint -> {out_dir / 'best.pt'}", flush=True)
            else:
                state["valid_rollouts"] += 1
                if opt.train_count_in_current_gen() >= max(2, int(opt.config.gen_size)):
                    cem_metrics = opt.update()
                    print(
                        f"[CEM] >>> Generation {int(cem_metrics['generation'])} UPDATE: "
                        f"pool_pass={cem_metrics['pool_pass_rate']*100:.0f}% "
                        f"elite_pass={cem_metrics['elite_pass_rate']*100:.0f}% "
                        f"score={cem_metrics['pool_score_mean']:.1f}->{cem_metrics['elite_score_mean']:.1f} "
                        f"std={cem_metrics['std_mean']:.3f} peak≈{cem_metrics['peak_deg_at_scale0p5']:.2f}°",
                        flush=True,
                    )
                    print(f"[CEM] >>> New mean: {opt.describe_theta(action_scale=action_scale)}", flush=True)

            save_meta = {
                "bundle": str(bundle.directory),
                "clip": opt.config.clip_id,
                "valid_rollouts": state["valid_rollouts"],
                "eval_rollouts": state["eval_rollouts"],
                "best_eval_score": state["best_eval_score"],
                "last_cem_metrics": cem_metrics,
            }
            opt.save(out_dir / "latest.pt", metadata=save_meta, deploy_theta=opt.mean)
            if not (out_dir / "best.pt").exists():
                opt.save(out_dir / "best.pt", metadata=save_meta, deploy_theta=opt.mean)
        elif not is_eval:
            # Re-queue discarded probe to preserve antithetic balance
            opt._pending.insert(0, theta.copy())

        _append_jsonl(
            log_jsonl,
            {
                "ts": datetime.datetime.now().isoformat(timespec="seconds"),
                "rollout_idx": rollout_idx,
                "mode": mode_tag,
                "kept": keep,
                "valid_rollouts": state["valid_rollouts"],
                "generation": opt.generation,
                "theta": theta.tolist(),
                "log_path": run_result.get("log_path") if isinstance(run_result, dict) else None,
                "error": str(run_exc) if run_exc is not None else "",
                **summary,
                "cem": cem_metrics,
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
                "valid_rollouts": state["valid_rollouts"],
                "eval_rollouts": state["eval_rollouts"],
                "generation": opt.generation,
                "mean_desc": opt.describe_theta(action_scale=action_scale),
                "elapsed_seconds": round(time.monotonic() - session_start, 2),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
