"""Unit and integration tests for RoboPSer-S3 structured residual RL stack."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

REPO_ROOT = Path(__file__).resolve().parents[3]
DEPLOY_ROOT = REPO_ROOT / "third_party" / "dex5s-pen-spin-deploy"
if str(DEPLOY_ROOT) not in sys.path:
    sys.path.insert(0, str(DEPLOY_ROOT))

from deploy.dex5s_pen_spin.lib.residual_s3 import (
    ChunkReplayBuffer,
    ChunkTransition,
    DenseRewardConfig,
    LatentModulatorSAC,
    S3ResidualHook,
    SACConfig,
    StructuredResidualCodec,
    classify_episode_failure,
)


def _synthetic_action_dataset(n: int = 256, obs_dim: int = 32, chunk_len: int = 8, action_dim: int = 22, seed: int = 0):
    rng = np.random.default_rng(seed)
    latent_true = rng.normal(size=(n, 6)).astype(np.float32)
    obs = np.zeros((n, obs_dim), dtype=np.float32)
    obs[:, :6] = latent_true
    obs[:, 6:] = rng.normal(scale=0.1, size=(n, obs_dim - 6)).astype(np.float32)
    basis = rng.normal(scale=0.3, size=(6, chunk_len * action_dim)).astype(np.float32)
    chunks = (latent_true @ basis).reshape(n, chunk_len, action_dim)
    chunks += rng.normal(scale=0.01, size=chunks.shape).astype(np.float32)
    return obs, chunks


@pytest.mark.parametrize("mode", ["pca", "flow"])
def test_codec_paired_decoding_exact_zero_and_roundtrip(tmp_path: Path, mode: str):
    obs, chunks = _synthetic_action_dataset(n=160, obs_dim=24, chunk_len=8, action_dim=22, seed=7)
    codec = StructuredResidualCodec(
        obs_dim=24,
        action_dim=22,
        chunk_len=8,
        latent_dim=8,
        mode=mode,
        beta_r=0.25,
        flow_steps=6 if mode == "flow" else 16,
        enc_width=32,
        enc_blocks=1,
        dec_width=32,
        dec_blocks=1,
        ref_width=32,
    )
    metrics = codec.fit_dataset(
        obs,
        chunks,
        ref_epochs=10,
        flow_epochs=12,
        batch_size=64,
        device="cpu",
        seed=7,
        verbose=False,
    )
    assert metrics["num_chunks"] == 160
    if mode == "pca":
        assert metrics["explained_variance_ratio_sum"] > 0.90

    z = codec.predict_reference_latent(torch.from_numpy(obs[:4]))
    zeros = torch.zeros_like(z)
    # Exact zero for both deterministic and stochastic paired noise
    delta_zero_det = codec.decode_paired_residual(z, zeros, deterministic=True)
    delta_zero_sto = codec.decode_paired_residual(z, zeros, deterministic=False)
    assert delta_zero_det.shape == (4, 8, 22)
    assert float(delta_zero_det.abs().max().item()) == 0.0
    assert float(delta_zero_sto.abs().max().item()) == 0.0

    # Nonzero latent residual produces nonzero chunk residual
    delta_nz = codec.decode_paired_residual(z, torch.ones_like(z) * 0.5, deterministic=True)
    assert float(delta_nz.abs().max().item()) > 1e-4

    # Save & load round-trip
    out_path = codec.save(tmp_path / f"codec_{mode}.pt", metadata={"tag": mode})
    loaded, meta = StructuredResidualCodec.load(out_path, device="cpu")
    assert meta["tag"] == mode
    z2 = loaded.predict_reference_latent(torch.from_numpy(obs[:4]))
    delta_nz_2 = loaded.decode_paired_residual(z2, torch.ones_like(z2) * 0.5, deterministic=True)
    assert torch.allclose(z, z2, atol=1e-6)
    assert torch.allclose(delta_nz, delta_nz_2, atol=1e-6)


def test_replay_buffer_ring_and_save_load(tmp_path: Path):
    buf = ChunkReplayBuffer(obs_dim=12, latent_dim=4, capacity=5)
    for i in range(8):
        buf.add(
            ChunkTransition(
                obs=np.full(12, float(i), dtype=np.float32),
                z=np.full(4, float(i), dtype=np.float32),
                delta_z=np.full(4, 0.1 * i, dtype=np.float32),
                reward=float(i),
                next_obs=np.full(12, float(i + 1), dtype=np.float32),
                next_z=np.full(4, float(i + 1), dtype=np.float32),
                done=(i == 7),
                chunk_steps=(i % 8) + 1,
            )
        )
    assert len(buf) == 5
    batch = buf.sample(16, torch.device("cpu"))
    assert batch["obs"].shape == (16, 12)
    assert batch["chunk_steps"].min().item() >= 1

    path = buf.save(tmp_path / "replay.pt")
    loaded = ChunkReplayBuffer.load(path)
    assert len(loaded) == 5
    assert np.allclose(loaded.obs[:5], buf.obs[:5])
    assert np.array_equal(loaded.chunk_steps[:5], buf.chunk_steps[:5])


def test_sac_zero_init_variable_horizon_and_critic_only(tmp_path: Path):
    obs, chunks = _synthetic_action_dataset(n=128, obs_dim=20, chunk_len=8, action_dim=22, seed=3)
    codec = StructuredResidualCodec(obs_dim=20, action_dim=22, chunk_len=8, latent_dim=6, mode="pca", ref_width=32)
    codec.fit_dataset(obs, chunks, ref_epochs=5, device="cpu", verbose=False)

    agent = LatentModulatorSAC(
        codec,
        config=SACConfig(hidden_dims=(32, 32), actor_update_freq=2, alpha_r=0.25),
        device="cpu",
    )

    # Zero-initialized deterministic actor must produce exact zero residual!
    _, dz0, dchunk0 = agent.act(obs[0], deterministic=True)
    assert np.all(dz0 == 0.0)
    assert np.all(dchunk0 == 0.0)

    # Populate variable-length chunk transitions
    replay = ChunkReplayBuffer(obs_dim=20, latent_dim=6, capacity=200)
    aux_replay = ChunkReplayBuffer(obs_dim=20, latent_dim=6, capacity=200)
    for i in range(40):
        tr = ChunkTransition(
            obs=obs[i],
            z=np.zeros(6, dtype=np.float32),
            delta_z=np.random.uniform(-0.5, 0.5, size=6).astype(np.float32),
            reward=10.0 - 0.1 * i,
            next_obs=obs[i + 1],
            next_z=np.zeros(6, dtype=np.float32),
            done=(i % 10 == 9),
            chunk_steps=8 if i % 10 != 9 else 3,
        )
        replay.add(tr)
        aux_replay.add(tr)

    # Critic-only update must leave deterministic actor output strictly zero
    m_critic = agent.update(replay, critic_updates=6, batch_size=16, update_actor=False)
    assert np.isfinite(m_critic["critic_loss"])
    assert agent.total_actor_updates == 0
    _, dz_after_critic, _ = agent.act(obs[0], deterministic=True)
    assert np.all(dz_after_critic == 0.0)

    # Full SAC update with aux replay mixing updates both critic and actor
    m_full = agent.update(replay, critic_updates=6, batch_size=16, aux_replay=aux_replay, aux_ratio=0.5, update_actor=True)
    assert np.isfinite(m_full["critic_loss"])
    assert np.isfinite(m_full["actor_loss"])
    assert agent.total_actor_updates == 3

    # Save/load round-trip
    ckpt = agent.save(tmp_path / "agent.pt", metadata={"step": 12})
    loaded, meta = LatentModulatorSAC.load(ckpt, device="cpu", load_optimizers=True)
    assert meta["step"] == 12
    z1, dz1, dc1 = agent.act(obs[5], deterministic=True)
    z2, dz2, dc2 = loaded.act(obs[5], deterministic=True)
    assert np.allclose(z1, z2, atol=1e-6)
    assert np.allclose(dz1, dz2, atol=1e-6)
    assert np.allclose(dc1, dc2, atol=1e-6)


def test_residual_hook_chunk_alignment_and_failure_classification():
    obs, chunks = _synthetic_action_dataset(n=64, obs_dim=16, chunk_len=8, action_dim=22, seed=9)
    codec = StructuredResidualCodec(obs_dim=16, action_dim=22, chunk_len=8, latent_dim=4, mode="pca", ref_width=16)
    codec.fit_dataset(obs, chunks, ref_epochs=3, device="cpu", verbose=False)
    agent = LatentModulatorSAC(codec, config=SACConfig(hidden_dims=(16, 16)), device="cpu")

    # 1. Hold ticks emit zeros and do not create transitions; 19 play ticks -> chunks [8, 8, 3]
    hook = S3ResidualHook(agent, deterministic=False, reward_config=DenseRewardConfig(), collect_transitions=True)
    hook.on_clip_start("clip_a", 0, 19)
    for t in range(5):
        d = hook.step(obs=obs[0], base_action=np.zeros(22, np.float32), frame=0, phase="hold", pos_err=0.0, axis_err=0.0, blind=False)
        assert np.all(d == 0.0)
    assert hook.play_ticks == 0

    for t in range(19):
        hook.step(obs=obs[t], base_action=np.zeros(22, np.float32), frame=t, phase="play", pos_err=0.01, axis_err=5.0, blind=False)
    summary = hook.on_episode_end(failure=None, completed=True)
    assert summary["outcome"] == "completed"
    assert summary["play_ticks"] == 19
    assert [tr.chunk_steps for tr in hook.transitions] == [8, 8, 3]
    assert all(not tr.done for tr in hook.transitions)

    # 2. Retroactive operator drop override flips done=True and adjusts reward
    prev_r = hook.transitions[-1].reward
    hook.override_outcome_dropped()
    assert hook.outcome == "dropped"
    assert hook.transitions[-1].done is True
    assert hook.transitions[-1].reward < prev_r - 30.0

    # 3. Failure classifier distinguishes drops vs hardware faults
    assert classify_episode_failure(None) == "completed"
    assert classify_episode_failure(RuntimeError("aborted by 'b' key")) == "dropped"
    assert classify_episode_failure(RuntimeError("pen tracking error sustained 15 ticks: 0.55 m, 160 deg")) == "dropped"
    assert classify_episode_failure(RuntimeError("Dex5S joint feedback is stale")) == "hardware_fault"
    assert classify_episode_failure(RuntimeError("aborted by 'b' before playback")) == "hardware_fault"
    assert classify_episode_failure(RuntimeError("hand did not reach the reference start pose")) == "hardware_fault"

    # 4. Hardware fault clears collected transitions completely
    hook.reset_episode()
    hook.on_clip_start("clip_a", 0, 19)
    for t in range(10):
        hook.step(obs=obs[t], base_action=np.zeros(22, np.float32), frame=t, phase="play", pos_err=0.01, axis_err=5.0, blind=False)
    hw_summary = hook.on_episode_end(failure=RuntimeError("Dex5S joint feedback is stale"), completed=False)
    assert hw_summary["outcome"] == "hardware_fault"
    assert len(hook.transitions) == 0

    # 5. Active frame window gating outputs strict 0 outside [start, end] and only collects inside window
    win_agent = LatentModulatorSAC(
        codec,
        config=SACConfig(
            hidden_dims=(16, 16),
            log_std_max=-1.0,
            active_frame_start=10,
            active_frame_end=21,
            active_ramp_ticks=4,
        ),
        device="cpu",
    )
    win_hook = S3ResidualHook(win_agent, deterministic=False, reward_config=DenseRewardConfig(), collect_transitions=True)
    win_hook.on_clip_start("clip_win", 100, 130)
    deltas = []
    for rel in range(26):
        d = win_hook.step(
            obs=obs[rel],
            base_action=np.zeros(22, np.float32),
            frame=100 + rel,
            phase="play",
            pos_err=0.01,
            axis_err=5.0,
            blind=False,
        )
        deltas.append(d)
    win_summary = win_hook.on_episode_end(failure=None, completed=True)
    assert all(np.all(deltas[r] == 0.0) for r in range(10))
    assert all(np.all(deltas[r] == 0.0) for r in range(22, 26))
    assert win_summary["active_ticks"] == 12
    assert [tr.chunk_steps for tr in win_hook.transitions] == [8, 4]


def test_control_run_with_residual_ckpt_mock_backend(tmp_path: Path):
    bundle_dir = DEPLOY_ROOT / "generated" / "deploy" / "dex5s-ctx1126-supermimic-t1-emf-u0800"
    if not bundle_dir.exists():
        pytest.skip("u0800 bundle not present in workspace")

    from deploy.dex5s_pen_spin.lib.control import run as control_run
    from deploy.dex5s_pen_spin.lib.core import Bundle
    from deploy.dex5s_pen_spin.scripts.play_real import parser as play_parser

    bundle = Bundle(bundle_dir)
    obs, chunks = _synthetic_action_dataset(n=64, obs_dim=bundle.observation_dim, chunk_len=8, action_dim=22, seed=1)
    codec = StructuredResidualCodec(obs_dim=bundle.observation_dim, action_dim=22, chunk_len=8, latent_dim=8, mode="pca", ref_width=32)
    codec.fit_dataset(obs, chunks, ref_epochs=3, device="cpu", verbose=False)
    agent = LatentModulatorSAC(codec, config=SACConfig(hidden_dims=(32, 32), alpha_r=0.25), device="cpu")
    ckpt_path = agent.save(tmp_path / "zero_s3.pt")

    base_log = tmp_path / "base.npz"
    s3_log = tmp_path / "s3.npz"

    p = play_parser()
    base_args = p.parse_args(
        [
            "--bundle", str(bundle_dir),
            "--backend", "mock",
            "--engine", "onnx",
            "--no-realtime",
            "--hold-seconds", "0.1",
            "--steps", "30",
            "--log", str(base_log),
        ]
    )
    res_base = control_run(base_args)
    assert "residual_s3" not in res_base

    s3_args = p.parse_args(
        [
            "--bundle", str(bundle_dir),
            "--backend", "mock",
            "--engine", "onnx",
            "--no-realtime",
            "--hold-seconds", "0.1",
            "--steps", "30",
            "--residual-ckpt", str(ckpt_path),
            "--log", str(s3_log),
        ]
    )
    res_s3 = control_run(s3_args)
    assert "residual_s3" in res_s3
    assert res_s3["residual_s3"]["outcome"] == "completed"
    assert res_s3["residual_s3"]["mean_delta_l2"] == 0.0

    # Zero-initialized S3 checkpoint must produce bit-identical actions to base policy!
    with np.load(base_log) as d_base, np.load(s3_log) as d_s3:
        assert np.allclose(d_base["policy_action"], d_s3["policy_action"], atol=1e-7)
        assert "base_policy_action" in d_s3.files
        assert "residual_delta_action" in d_s3.files
        assert np.all(d_s3["residual_delta_action"] == 0.0)
