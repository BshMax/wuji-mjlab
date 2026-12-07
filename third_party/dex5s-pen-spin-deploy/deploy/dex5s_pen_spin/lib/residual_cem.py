"""Narrow-window, low-dimensional, critic-free CEM real-world residual tuner.

Designed specifically for sample-efficient real-world fine-tuning (15-30 rollouts)
on top of a frozen single-stage base policy where high-dimensional online SAC
overfits or drifts:

1. Strict window locality: residual is bit-exact 0.0 outside [start, end], with
   symmetric raised-cosine ramp-in and ramp-out so healthy segments before and
   after the failure window are never disturbed.
2. Ultra-low-dimensional action basis (typically 4-8 parameters total): either
   top-K orthonormal 22D synergy directions extracted from a fitted real PCA
   codec, or a targeted subset of 4-6 joints (e.g. ring/little/middle/thumb
   gap joints).
3. Critic-free antithetic Cross-Entropy Method (CEM): evaluates paired opposite
   perturbations (mu + delta, mu - delta) using clean episode-level window
   survival + anti-jam peak-axis scoring, with trust-region mean damping and
   hard std bounds [sigma_min, sigma_max] so entropy/noise can never explode.
4. Zero-overhead NumPy inference (<0.02 ms/tick on CPU) and seamless integration
   with ``play_real.py --residual-ckpt``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .residual_s3 import classify_episode_failure

CEM_SCHEMA = "dex5s_robopser_cem:1"

# Curated joint presets matching Dex5S 22-joint names (partial suffix match allowed).
JOINT_PRESETS: dict[str, tuple[str, ...]] = {
    # Exact 6 joints separating PASS vs DROP and ring/middle/little finger jamming
    "gap6": (
        "right_ring_finger_roll1_joint",
        "right_ring_finger_yaw_joint",
        "right_little_finger_roll1_joint",
        "right_little_finger_yaw_joint",
        "right_index_finger_yaw_joint",
        "right_thumb_yaw1_joint",
    ),
    # 8-joint superset adding middle_yaw and thumb_pitch for end-pose thumb capture
    "gap8": (
        "right_ring_finger_roll1_joint",
        "right_ring_finger_yaw_joint",
        "right_little_finger_roll1_joint",
        "right_little_finger_yaw_joint",
        "right_middle_finger_roll1_joint",
        "right_middle_finger_yaw_joint",
        "right_index_finger_yaw_joint",
        "right_thumb_yaw1_joint",
    ),
    # 6-joint focus on ring/middle/little finger opening + thumb hold (for clip_006 end jam)
    "jam6": (
        "right_ring_finger_yaw_joint",
        "right_little_finger_yaw_joint",
        "right_ring_finger_roll1_joint",
        "right_middle_finger_roll1_joint",
        "right_thumb_pitch_joint",
        "right_thumb_yaw1_joint",
    ),
}


def build_basis_from_codec(codec_path: Path | str, pca_dims: int = 6) -> tuple[np.ndarray, list[str]]:
    """Extract top-K orthonormal 22D action synergy directions from an S3 PCA codec."""
    payload = torch.load(Path(codec_path), map_location="cpu", weights_only=False)
    cfg = payload.get("config", {})
    sd = payload.get("state_dict", payload)
    action_dim = int(cfg.get("action_dim", 22))
    chunk_len = int(cfg.get("chunk_len", 8))
    if "pca_components" not in sd:
        raise ValueError(f"Codec at {codec_path} does not contain 'pca_components' (fit a PCA codec first).")
    comp = sd["pca_components"].detach().cpu().numpy().astype(np.float64)  # (d_z, T_c * A)
    scale = sd["pca_scale"].detach().cpu().numpy().astype(np.float64)  # (d_z,)
    cstd = sd["chunk_std"].detach().cpu().numpy().astype(np.float64)  # (T_c * A,)
    raw_pc = ((comp * scale[:, None]) * cstd[None, :]).reshape(comp.shape[0], chunk_len, action_dim).mean(axis=1)
    _, s_vals, vt = np.linalg.svd(raw_pc, full_matrices=False)
    k = max(1, min(int(pca_dims), vt.shape[0]))
    basis = vt[:k].astype(np.float32)
    # Normalize each row strictly to unit L2 norm
    norms = np.linalg.norm(basis, axis=-1, keepdims=True)
    basis = basis / np.maximum(norms, 1e-8)
    evr = (s_vals**2) / max(float((s_vals**2).sum()), 1e-12)
    labels = [f"PC{i}({evr[i]*100:.1f}%)" for i in range(k)]
    return basis, labels


def build_basis_from_joints(
    joint_names: list[str] | tuple[str, ...],
    spec: str,
) -> tuple[np.ndarray, list[str]]:
    """Build an orthonormal 1-hot basis on a preset or comma-separated list of joint names."""
    key = spec.strip()
    if key in JOINT_PRESETS:
        targets = list(JOINT_PRESETS[key])
    else:
        targets = [tok.strip() for tok in key.split(",") if tok.strip()]
    if not targets:
        raise ValueError("Empty joint specification for CEM basis.")

    full_names = list(joint_names)
    rows: list[np.ndarray] = []
    labels: list[str] = []
    used: set[int] = set()
    for tok in targets:
        matches = [i for i, n in enumerate(full_names) if n == tok]
        if not matches:
            matches = [i for i, n in enumerate(full_names) if tok in n]
        if len(matches) != 1:
            raise ValueError(
                f"Joint token {tok!r} matched {len(matches)} joints "
                f"({[full_names[i] for i in matches]}). Use exact joint names or preset {list(JOINT_PRESETS)}."
            )
        idx = matches[0]
        if idx in used:
            continue
        used.add(idx)
        row = np.zeros(len(full_names), dtype=np.float32)
        row[idx] = 1.0
        rows.append(row)
        short = full_names[idx].replace("right_", "").replace("_finger_", "_").replace("_joint", "")
        labels.append(short)
    return np.stack(rows, axis=0), labels


@dataclass
class WindowCEMConfig:
    active_frame_start: int
    active_frame_end: int
    ramp_ticks: int = 10
    num_knots: int = 1
    action_dim: int = 22
    max_delta_action: float = 0.25
    alpha_r: float = 1.0
    survival_margin_ticks: int = 50
    gen_size: int = 6
    elite_frac: float = 0.35
    mean_lr: float = 0.70
    sigma_init: float = 0.08
    sigma_min: float = 0.025
    sigma_max: float = 0.12
    sigma_decay: float = 0.85
    theta_max: float = 0.35
    l2_penalty: float = 2.0
    jam_axis_thresh_deg: float = 45.0
    clip_id: str = ""
    basis_kind: str = "joints"


def compute_window_envelope(rel: int, start: int, end: int, ramp_ticks: int) -> float:
    """Symmetric raised-cosine envelope: strict 0 outside [start, end], smooth ramp at both edges."""
    if rel < start or rel > end:
        return 0.0
    ramp = max(1, int(ramp_ticks))
    # Cap ramp so start and end ramps never invert on very short windows
    win_len = max(1, end - start + 1)
    eff_ramp = min(ramp, max(1, win_len // 2))
    env_in = 1.0
    if rel < start + eff_ramp:
        u = float(rel - start + 1) / float(eff_ramp + 1)
        env_in = 0.5 * (1.0 - math.cos(math.pi * u))
    env_out = 1.0
    if rel > end - eff_ramp:
        u = float(end - rel + 1) / float(eff_ramp + 1)
        env_out = 0.5 * (1.0 - math.cos(math.pi * u))
    return float(min(env_in, env_out))


def compute_knot_weights(rel: int, start: int, end: int, num_knots: int) -> np.ndarray:
    """Normalized partition-of-unity temporal knot weights over [start, end]."""
    m = max(1, int(num_knots))
    if m == 1:
        return np.ones((1,), dtype=np.float32)
    u = float(np.clip((rel - start) / max(1.0, float(end - start)), 0.0, 1.0))
    centers = np.linspace(0.0, 1.0, m, dtype=np.float64)
    width = 0.65 / float(m - 1)
    raw = np.exp(-0.5 * np.square((u - centers) / max(width, 1e-6)))
    s = float(raw.sum())
    if s <= 1e-12:
        return np.full((m,), 1.0 / m, dtype=np.float32)
    return (raw / s).astype(np.float32)


def eval_window_delta(
    theta: np.ndarray,
    basis: np.ndarray,
    *,
    rel: int,
    start: int,
    end: int,
    ramp_ticks: int,
    alpha_r: float,
    max_delta_action: float,
) -> np.ndarray:
    """Evaluate smooth windowed 22D delta_action at clip-relative frame `rel`."""
    action_dim = basis.shape[1]
    env = compute_window_envelope(rel, start, end, ramp_ticks)
    if env <= 0.0 or alpha_r <= 0.0:
        return np.zeros((action_dim,), dtype=np.float32)
    w = compute_knot_weights(rel, start, end, theta.shape[0])  # (M,)
    coeff = w @ theta  # (K,)
    delta = (env * float(alpha_r)) * (coeff @ basis)  # (22,)
    if max_delta_action > 0.0:
        delta = np.clip(delta, -float(max_delta_action), float(max_delta_action))
    return delta.astype(np.float32)


class WindowCEMOptimizer:
    """Critic-free antithetic Cross-Entropy Method optimizer in a low-dim windowed basis."""

    def __init__(
        self,
        config: WindowCEMConfig,
        basis: np.ndarray,
        basis_labels: list[str] | tuple[str, ...],
    ):
        self.config = config
        self.basis = np.asarray(basis, dtype=np.float32)
        if self.basis.ndim != 2 or self.basis.shape[1] != config.action_dim:
            raise ValueError(f"Expected basis shape (K, {config.action_dim}), got {self.basis.shape}")
        norms = np.linalg.norm(self.basis, axis=-1, keepdims=True)
        self.basis = self.basis / np.maximum(norms, 1e-8)
        self.basis_labels = list(basis_labels)
        if len(self.basis_labels) != self.basis.shape[0]:
            raise ValueError("basis_labels length must match basis.shape[0]")

        self.num_knots = max(1, int(config.num_knots))
        self.basis_dim = int(self.basis.shape[0])
        self.param_shape = (self.num_knots, self.basis_dim)

        # Safe zero initialization
        self.mean = np.zeros(self.param_shape, dtype=np.float32)
        self.std = np.full(self.param_shape, float(config.sigma_init), dtype=np.float32)
        self.best_theta = np.zeros(self.param_shape, dtype=np.float32)
        self.best_score = -float("inf")
        self.generation = 0
        self.history: list[dict[str, Any]] = []
        self._pending: list[np.ndarray] = []

    @property
    def num_params(self) -> int:
        return int(self.num_knots * self.basis_dim)

    def _refill_antithetic_batch(self, rng: np.random.Generator) -> None:
        n_gen = max(2, int(self.config.gen_size))
        n_pairs = max(1, n_gen // 2)
        cands: list[np.ndarray] = []
        tmax = float(self.config.theta_max)
        for _ in range(n_pairs):
            eps = rng.normal(0.0, 1.0, size=self.param_shape).astype(np.float32)
            step = eps * self.std
            cands.append(np.clip(self.mean + step, -tmax, tmax).astype(np.float32))
            cands.append(np.clip(self.mean - step, -tmax, tmax).astype(np.float32))
        if n_gen % 2 == 1:
            eps = rng.normal(0.0, 1.0, size=self.param_shape).astype(np.float32)
            cands.append(np.clip(self.mean + eps * self.std, -tmax, tmax).astype(np.float32))
        self._pending = cands

    def sample_candidate(self, rng: np.random.Generator) -> np.ndarray:
        """Return next antithetic candidate parameter tensor (M, K)."""
        if not self._pending:
            self._refill_antithetic_batch(rng)
        return self._pending.pop(0).copy()

    def record_rollout(
        self,
        *,
        theta: np.ndarray,
        score: float,
        outcome: str,
        survived_window: bool,
        is_eval: bool,
        summary: dict[str, Any],
    ) -> bool:
        """Record a kept rollout; returns True if best_theta was updated."""
        th = np.asarray(theta, dtype=np.float32).reshape(self.param_shape).copy()
        self.history.append(
            {
                "gen": int(self.generation),
                "mode": "eval" if is_eval else "train",
                "theta": th.tolist(),
                "score": float(score),
                "outcome": str(outcome),
                "survived_window": bool(survived_window),
                "win_pos_err_cm": float(summary.get("win_pos_err_cm", float("nan"))),
                "win_axis_err_deg": float(summary.get("win_axis_err_deg", float("nan"))),
                "win_max_axis_err_deg": float(summary.get("win_max_axis_err_deg", float("nan"))),
            }
        )
        improved_best = False
        if float(score) > self.best_score:
            self.best_score = float(score)
            self.best_theta = th.copy()
            improved_best = True
        return improved_best

    def train_count_in_current_gen(self) -> int:
        return sum(1 for h in self.history if h["mode"] == "train" and h["gen"] == self.generation)

    def total_train_rollouts(self) -> int:
        return sum(1 for h in self.history if h["mode"] == "train")

    def update(self) -> dict[str, float]:
        """Run one damped, trust-region elite-weighted CEM update."""
        train_entries = [h for h in self.history if h["mode"] == "train"]
        if not train_entries:
            return {}

        # Pool recent 2 generations (and anchor with zero if helpful) to dampen single-rollout noise
        pool_limit = max(int(self.config.gen_size) * 2, 8)
        pool = train_entries[-pool_limit:]
        scores = np.array([float(h["score"]) for h in pool], dtype=np.float64)
        thetas = np.array([h["theta"] for h in pool], dtype=np.float64)  # (N, M, K)
        completed_flags = np.array([h["outcome"] == "completed" for h in pool], dtype=bool)
        survived_flags = np.array([bool(h["survived_window"]) for h in pool], dtype=bool)

        order = np.argsort(-scores)
        n_elites = max(2, min(len(pool), int(math.ceil(len(pool) * float(self.config.elite_frac)))))
        elite_idx = order[:n_elites]
        elite_scores = scores[elite_idx]
        elite_thetas = thetas[elite_idx]

        # Softmax weights over elite score advantages
        temp = max(float(np.std(elite_scores)), 2.0)
        shifted = (elite_scores - elite_scores.max()) / temp
        weights = np.exp(shifted)
        weights /= max(float(weights.sum()), 1e-12)

        elite_mean = np.tensordot(weights, elite_thetas, axes=(0, 0))  # (M, K)

        # Conservative safety guard: if ZERO elites survived the window, take a very gentle step
        any_survived = bool(np.any(survived_flags[elite_idx]) or np.any(completed_flags[elite_idx]))
        lr_eff = float(self.config.mean_lr) if any_survived else min(0.25, float(self.config.mean_lr))

        raw_step = lr_eff * (elite_mean - self.mean.astype(np.float64))
        # Trust region: never shift any coordinate more than 1.0 * current std in one generation
        step = np.clip(raw_step, -self.std.astype(np.float64), self.std.astype(np.float64))
        tmax = float(self.config.theta_max)
        new_mean = np.clip(self.mean.astype(np.float64) + step, -tmax, tmax).astype(np.float32)

        # Bounded std update (impossible to explode or collapse to 0)
        diff = elite_thetas - new_mean[None, :, :]
        elite_var = np.tensordot(weights, np.square(diff), axes=(0, 0))
        elite_std = np.sqrt(np.maximum(elite_var, 1e-8))
        decayed_std = self.std.astype(np.float64) * float(self.config.sigma_decay)
        new_std = (0.5 * decayed_std + 0.5 * elite_std) if any_survived else self.std.astype(np.float64)
        new_std = np.clip(new_std, float(self.config.sigma_min), float(self.config.sigma_max)).astype(np.float32)

        self.mean = new_mean
        self.std = new_std
        self.generation += 1
        self._pending = []

        # Estimate peak joint shift in degrees (assuming nominal action_scale=0.5 rad)
        peak_raw = float(np.abs(self.mean @ self.basis).max())
        return {
            "generation": float(self.generation),
            "pool_size": float(len(pool)),
            "n_elites": float(n_elites),
            "pool_pass_rate": float(completed_flags.mean()),
            "elite_pass_rate": float(completed_flags[elite_idx].mean()),
            "pool_score_mean": float(scores.mean()),
            "elite_score_mean": float(elite_scores.mean()),
            "mean_l2": float(np.linalg.norm(self.mean)),
            "std_mean": float(self.std.mean()),
            "peak_raw_delta": peak_raw,
            "peak_deg_at_scale0p5": float(np.rad2deg(peak_raw * 0.5)),
        }

    def describe_theta(self, theta: np.ndarray | None = None, action_scale: float = 0.5) -> str:
        th = self.mean if theta is None else np.asarray(theta, dtype=np.float32)
        avg = th.mean(axis=0)
        parts = [f"{lbl}={val:+.3f}" for lbl, val in zip(self.basis_labels, avg)]
        peak_deg = float(np.rad2deg(np.abs(th @ self.basis).max() * action_scale))
        return f"[{', '.join(parts)}] (peak≈{peak_deg:.2f}°)"

    def save(
        self,
        path: Path | str,
        metadata: dict[str, Any] | None = None,
        deploy_theta: np.ndarray | None = None,
    ) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        dep = self.mean if deploy_theta is None else np.asarray(deploy_theta, dtype=np.float32).reshape(self.param_shape)
        payload = {
            "schema": CEM_SCHEMA,
            "config": asdict(self.config),
            "basis": self.basis.astype(np.float32),
            "basis_labels": list(self.basis_labels),
            "mean": self.mean.astype(np.float32),
            "std": self.std.astype(np.float32),
            "best_theta": self.best_theta.astype(np.float32),
            "deploy_theta": dep.astype(np.float32),
            "best_score": float(self.best_score),
            "generation": int(self.generation),
            "history": list(self.history),
            "metadata": dict(metadata or {}),
        }
        torch.save(payload, out)
        return out

    @classmethod
    def load(cls, path: Path | str) -> tuple[WindowCEMOptimizer, dict[str, Any]]:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        if payload.get("schema") != CEM_SCHEMA:
            raise ValueError(f"Unexpected CEM checkpoint schema: {payload.get('schema')!r}")
        cfg_dict = dict(payload["config"])
        valid = WindowCEMConfig.__dataclass_fields__.keys()
        cfg = WindowCEMConfig(**{k: v for k, v in cfg_dict.items() if k in valid})
        opt = cls(cfg, payload["basis"], payload["basis_labels"])
        opt.mean = np.asarray(payload["mean"], dtype=np.float32).reshape(opt.param_shape)
        opt.std = np.asarray(payload["std"], dtype=np.float32).reshape(opt.param_shape)
        opt.best_theta = np.asarray(payload["best_theta"], dtype=np.float32).reshape(opt.param_shape)
        opt.best_score = float(payload.get("best_score", -float("inf")))
        opt.generation = int(payload.get("generation", 0))
        opt.history = list(payload.get("history", []))
        return opt, dict(payload.get("metadata", {}))


class CEMResidualHook:
    """Connects a WindowCEMOptimizer candidate theta to control.run(...) for both eval and tuning."""

    def __init__(
        self,
        optimizer: WindowCEMOptimizer,
        *,
        theta: np.ndarray | None = None,
        alpha_r: float | None = None,
        enforce_clip_match: bool = True,
    ):
        self.optimizer = optimizer
        self.config = optimizer.config
        self.basis = optimizer.basis
        self.theta = (
            optimizer.mean.copy()
            if theta is None
            else np.asarray(theta, dtype=np.float32).reshape(optimizer.param_shape).copy()
        )
        self.alpha_r = float(self.config.alpha_r) if alpha_r is None else float(alpha_r)
        self.enforce_clip_match = bool(enforce_clip_match)
        self.reset_episode()

    def reset_episode(self) -> None:
        self.play_ticks = 0
        self.active_ticks = 0
        self.delta_l2_sum = 0.0
        self.delta_abs_max = 0.0
        self.pos_errs: list[float] = []
        self.axis_errs: list[float] = []
        self.win_pos_errs: list[float] = []
        self.win_axis_errs: list[float] = []
        self.outcome = "incomplete"
        self.survived_window = False
        self.score = 0.0
        self._clip_first = 0
        self._clip_end = 0
        self._clip_active = True
        self._last_rel = -1

    def on_clip_start(self, clip_id: str, first: int, end: int) -> None:
        self._clip_first = int(first)
        self._clip_end = int(end)
        if self.enforce_clip_match and self.config.clip_id and clip_id != self.config.clip_id:
            self._clip_active = False
        else:
            self._clip_active = True

    def step(
        self,
        *,
        obs: np.ndarray,
        base_action: np.ndarray,
        frame: int,
        phase: str,
        pos_err: float,
        axis_err: float,
        blind: bool,
    ) -> np.ndarray:
        if phase != "play":
            return np.zeros((self.config.action_dim,), dtype=np.float32)

        rel = int(frame) - self._clip_first
        self._last_rel = rel
        self.play_ticks += 1
        valid_pose = (not blind) and np.isfinite(pos_err) and np.isfinite(axis_err)
        if valid_pose:
            self.pos_errs.append(float(pos_err))
            self.axis_errs.append(float(axis_err))

        eval_end = int(self.config.active_frame_end) + int(self.config.survival_margin_ticks)
        if int(self.config.active_frame_start) <= rel <= eval_end and valid_pose:
            self.win_pos_errs.append(float(pos_err))
            self.win_axis_errs.append(float(axis_err))

        if not self._clip_active:
            return np.zeros((self.config.action_dim,), dtype=np.float32)

        delta = eval_window_delta(
            self.theta,
            self.basis,
            rel=rel,
            start=self.config.active_frame_start,
            end=self.config.active_frame_end,
            ramp_ticks=self.config.ramp_ticks,
            alpha_r=self.alpha_r,
            max_delta_action=self.config.max_delta_action,
        )
        if self.config.active_frame_start <= rel <= self.config.active_frame_end:
            self.active_ticks += 1
            self.delta_l2_sum += float(np.linalg.norm(delta))
            self.delta_abs_max = max(self.delta_abs_max, float(np.abs(delta).max()))
        return delta

    def _compute_score(self) -> float:
        cfg = self.config
        clip_len = max(1, self._clip_end - self._clip_first)
        target_rel = min(clip_len - 1, int(cfg.active_frame_end) + int(cfg.survival_margin_ticks))
        win_len = max(1, int(cfg.active_frame_end) - int(cfg.active_frame_start) + 1)

        if self.outcome == "completed":
            self.survived_window = True
            s_surv = 200.0
        elif self._last_rel >= target_rel and self.outcome != "dropped":
            self.survived_window = True
            s_surv = 100.0
        else:
            # Dropped before clearing the window+margin (or operator marked 'd' stuck/dropped)
            self.survived_window = (self.outcome != "dropped") and (self._last_rel >= target_rel)
            prog = float(np.clip(self.active_ticks / float(win_len), 0.0, 1.0))
            s_surv = 50.0 * prog - (100.0 if self.outcome == "dropped" else 0.0)

        if self.win_pos_errs and self.win_axis_errs:
            m_pos = float(np.mean(self.win_pos_errs))
            m_ax = float(np.mean(self.win_axis_errs))
            max_ax = float(np.max(self.win_axis_errs))
            s_track = 40.0 * math.exp(-m_pos / 0.025) + 40.0 * math.exp(-m_ax / 25.0)
            s_jam = -25.0 * max(0.0, max_ax - float(cfg.jam_axis_thresh_deg)) / 90.0
        else:
            s_track = 0.0
            s_jam = 0.0

        s_reg = -float(cfg.l2_penalty) * float(np.sum(np.square(self.theta)))
        return float(s_surv + s_track + s_jam + s_reg)

    def on_episode_end(self, *, failure: BaseException | None, completed: bool) -> dict[str, Any]:
        outcome = "completed" if (completed and failure is None) else classify_episode_failure(failure)
        # If dropped BEFORE entering the active window, treat as pre-window setup miss (don't blame window theta!)
        if outcome == "dropped" and self.active_ticks == 0 and self.config.active_frame_start > 0:
            outcome = "pre_window_drop"
        self.outcome = outcome
        self.score = self._compute_score()
        return self.summary()

    def override_outcome_dropped(self) -> None:
        """Operator 'd' override (e.g. pen got jammed/stuck and forced through)."""
        self.outcome = "dropped"
        self.survived_window = False
        self.score = self._compute_score()

    def summary(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome,
            "survived_window": bool(self.survived_window),
            "score": float(self.score),
            "play_ticks": int(self.play_ticks),
            "active_ticks": int(self.active_ticks),
            "mean_pos_err_cm": float(np.mean(self.pos_errs) * 100.0) if self.pos_errs else float("nan"),
            "mean_axis_err_deg": float(np.mean(self.axis_errs)) if self.axis_errs else float("nan"),
            "win_pos_err_cm": float(np.mean(self.win_pos_errs) * 100.0) if self.win_pos_errs else float("nan"),
            "win_axis_err_deg": float(np.mean(self.win_axis_errs)) if self.win_axis_errs else float("nan"),
            "win_max_axis_err_deg": float(np.max(self.win_axis_errs)) if self.win_axis_errs else float("nan"),
            "mean_delta_l2": float(self.delta_l2_sum / max(1, self.active_ticks)),
            "max_delta_deg_at_0p5": float(np.rad2deg(self.delta_abs_max * 0.5)),
        }


def load_cem_residual_hook(
    ckpt_path: Path | str,
    *,
    alpha_r: float | None = None,
    use_best: bool = False,
    enforce_clip_match: bool = True,
) -> CEMResidualHook:
    """Load a saved WindowCEM checkpoint as a deterministic play_real residual hook."""
    payload = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    opt, _ = WindowCEMOptimizer.load(ckpt_path)
    if use_best and np.isfinite(opt.best_score) and (opt.best_score > -1e9):
        theta = opt.best_theta
    elif "deploy_theta" in payload:
        theta = np.asarray(payload["deploy_theta"], dtype=np.float32).reshape(opt.param_shape)
    else:
        theta = opt.mean
    return CEMResidualHook(
        opt,
        theta=theta,
        alpha_r=alpha_r,
        enforce_clip_match=enforce_clip_match,
    )
