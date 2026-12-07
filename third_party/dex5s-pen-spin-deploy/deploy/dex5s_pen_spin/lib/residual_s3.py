"""RoboPSer-S3 structured latent residual RL library for Dex5S pen-spinning.

Implements Stage-3 (S3) of RoboPSer (arXiv:2611.41908v2, Eq. 2-4 & Tables S16-S18)
adapted directly to the 50 Hz Unitree Dex5S deployment stack:

1. The high-frequency (50 Hz) base policy stays frozen and runs closed-loop every tick
   from live observations (never chunked or compressed through an action codec).
2. A low-frequency structured residual modulator queries a latent residual
   ``delta_z_t in [-1, 1]^{d_z}`` every ``chunk_len`` ticks (default 8 = 160 ms) and
   decodes a temporally & spatially coherent residual action chunk
   ``Delta A_t in R^{T_c x 22}`` via paired decoding so ``delta_z_t = 0 => Delta A_t = 0``
   identically.
3. Supports two codec modes:
   - ``pca``: fast linear SVD action-chunk manifold (instant fit, <0.1 ms CPU decode).
   - ``flow``: VAE encoder + conditional Flow-Matching velocity network with Euler
     paired decoding (exact RoboPSer Eq. 2 & Table S16).
4. Chunk-level SAC with variable-horizon discounting ``gamma_step^{n_t}``, twin
   Q-critics, soft target updates, learnable entropy temperature
   (``H_target = -0.25 * d_z``), zero-initialized actor mean head, and optional
   sim+real replay mixing.
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

S3_CODEC_SCHEMA = "dex5s_robopser_s3_codec:1"
S3_AGENT_SCHEMA = "dex5s_robopser_s3_agent:1"


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class _ResMLPBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.fc2 = nn.Linear(width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(F.elu(self.norm1(x)))
        h = self.fc2(F.elu(self.norm2(h)))
        return x + h


class _ResMLP(nn.Module):
    def __init__(self, in_dim: int, width: int, num_blocks: int, out_dim: int):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, width)
        self.blocks = nn.ModuleList([_ResMLPBlock(width) for _ in range(num_blocks)])
        self.out_norm = nn.LayerNorm(width)
        self.out_proj = nn.Linear(width, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.out_proj(F.elu(self.out_norm(h)))


def _sinusoidal_time_embedding(t: torch.Tensor, dim: int = 64) -> torch.Tensor:
    """Sinusoidal embedding for flow time t in [0, 1], shape (B,) -> (B, dim)."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(1, half - 1)
    )
    angles = t.unsqueeze(-1) * freqs.unsqueeze(0) * 2.0 * math.pi
    emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class ReferenceChunkPredictor(nn.Module):
    """Predicts the base policy's upcoming T_c-step standardized action chunk from obs."""

    def __init__(self, obs_dim: int, flat_action_dim: int, width: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, width),
            nn.LayerNorm(width),
            nn.ELU(),
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.ELU(),
            nn.Linear(width, flat_action_dim),
        )

    def forward(self, obs_norm: torch.Tensor) -> torch.Tensor:
        return self.net(obs_norm)


class _FlowEncoder(nn.Module):
    def __init__(self, flat_action_dim: int, latent_dim: int, width: int = 128, num_blocks: int = 3):
        super().__init__()
        self.trunk = _ResMLP(flat_action_dim, width, num_blocks, latent_dim * 2)
        self.latent_dim = latent_dim

    def forward(self, chunk_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.trunk(chunk_norm)
        mu, logvar = out.chunk(2, dim=-1)
        logvar = torch.clamp(logvar, -10.0, 2.0)
        return mu, logvar


class _FlowVelocityNet(nn.Module):
    def __init__(
        self,
        flat_action_dim: int,
        latent_dim: int,
        width: int = 256,
        num_blocks: int = 4,
        time_dim: int = 64,
    ):
        super().__init__()
        self.time_dim = time_dim
        self.net = _ResMLP(flat_action_dim + time_dim + latent_dim, width, num_blocks, flat_action_dim)

    def forward(self, x_tau: torch.Tensor, tau: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        t_emb = _sinusoidal_time_embedding(tau, self.time_dim)
        return self.net(torch.cat([x_tau, t_emb, z], dim=-1))


class StructuredResidualCodec(nn.Module):
    """Spatio-temporal action-chunk codec with exact-zero paired residual decoding.

    Supports ``mode='pca'`` (linear SVD manifold) and ``mode='flow'`` (VAE encoder +
    conditional Flow-Matching decoder, RoboPSer Eq. 2 & Table S16).
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int = 22,
        chunk_len: int = 8,
        latent_dim: int = 16,
        mode: str = "pca",
        beta_r: float = 0.25,
        flow_steps: int = 16,
        ref_width: int = 256,
        enc_width: int = 128,
        enc_blocks: int = 3,
        dec_width: int = 256,
        dec_blocks: int = 4,
        time_dim: int = 64,
    ):
        super().__init__()
        if mode not in ("pca", "flow"):
            raise ValueError(f"unsupported codec mode {mode!r}; expected 'pca' or 'flow'")
        if chunk_len < 1 or latent_dim < 1 or action_dim < 1 or obs_dim < 1:
            raise ValueError("codec dimensions must be positive")
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.chunk_len = int(chunk_len)
        self.flat_action_dim = self.chunk_len * self.action_dim
        self.latent_dim = int(min(latent_dim, self.flat_action_dim)) if mode == "pca" else int(latent_dim)
        self.mode = str(mode)
        self.beta_r = float(beta_r)
        self.flow_steps = int(flow_steps)
        self.ref_width = int(ref_width)
        self.enc_width = int(enc_width)
        self.enc_blocks = int(enc_blocks)
        self.dec_width = int(dec_width)
        self.dec_blocks = int(dec_blocks)
        self.time_dim = int(time_dim)

        # Normalization buffers (fitted from real/sim rollout datasets)
        self.register_buffer("obs_mean", torch.zeros(self.obs_dim, dtype=torch.float32))
        self.register_buffer("obs_std", torch.ones(self.obs_dim, dtype=torch.float32))
        self.register_buffer("chunk_mean", torch.zeros(self.flat_action_dim, dtype=torch.float32))
        self.register_buffer("chunk_std", torch.ones(self.flat_action_dim, dtype=torch.float32))

        # Reference chunk predictor o_t -> standardized A_ref
        self.ref_predictor = ReferenceChunkPredictor(self.obs_dim, self.flat_action_dim, width=self.ref_width)

        if self.mode == "pca":
            self.register_buffer("pca_components", torch.eye(self.latent_dim, self.flat_action_dim, dtype=torch.float32))
            self.register_buffer("pca_scale", torch.ones(self.latent_dim, dtype=torch.float32))
            self.register_buffer("pca_explained_variance_ratio", torch.zeros(self.latent_dim, dtype=torch.float32))
            self.encoder = None
            self.velocity_net = None
        else:
            self.encoder = _FlowEncoder(
                self.flat_action_dim,
                self.latent_dim,
                width=self.enc_width,
                num_blocks=self.enc_blocks,
            )
            self.velocity_net = _FlowVelocityNet(
                self.flat_action_dim,
                self.latent_dim,
                width=self.dec_width,
                num_blocks=self.dec_blocks,
                time_dim=self.time_dim,
            )

    def normalize_obs(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.clamp((obs - self.obs_mean) / self.obs_std, -10.0, 10.0)

    def normalize_chunk(self, chunk: torch.Tensor) -> torch.Tensor:
        flat = chunk.reshape(*chunk.shape[:-2], self.flat_action_dim) if chunk.ndim >= 2 and chunk.shape[-1] == self.action_dim else chunk
        return (flat - self.chunk_mean) / self.chunk_std

    def unnormalize_chunk(self, flat_norm: torch.Tensor) -> torch.Tensor:
        raw = flat_norm * self.chunk_std + self.chunk_mean
        return raw.reshape(*flat_norm.shape[:-1], self.chunk_len, self.action_dim)

    def encode_chunk_norm(self, flat_norm: torch.Tensor) -> torch.Tensor:
        if self.mode == "pca":
            z = (flat_norm @ self.pca_components.T) / torch.clamp(self.pca_scale, min=1e-4)
            return torch.clamp(z, -6.0, 6.0)
        assert self.encoder is not None
        mu, _ = self.encoder(flat_norm)
        return mu

    def encode_chunk(self, chunk: torch.Tensor) -> torch.Tensor:
        return self.encode_chunk_norm(self.normalize_chunk(chunk))

    def predict_reference_latent(self, obs: torch.Tensor) -> torch.Tensor:
        """Map observation(s) o_t -> latent representation z_t of the base policy's upcoming chunk."""
        obs_norm = self.normalize_obs(obs)
        ref_chunk_norm = self.ref_predictor(obs_norm)
        return self.encode_chunk_norm(ref_chunk_norm)

    def _integrate_flow(self, z: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        assert self.velocity_net is not None
        x = eps
        dt = 1.0 / float(self.flow_steps)
        batch_size = z.shape[0]
        for step in range(self.flow_steps):
            tau = torch.full((batch_size,), step * dt, device=z.device, dtype=z.dtype)
            v = self.velocity_net(x, tau, z)
            x = x + dt * v
        return x

    def decode_chunk(self, z: torch.Tensor, eps: torch.Tensor | None = None) -> torch.Tensor:
        if self.mode == "pca":
            flat_norm = (z * self.pca_scale) @ self.pca_components
            return self.unnormalize_chunk(flat_norm)
        if eps is None:
            eps = torch.zeros((z.shape[0], self.flat_action_dim), device=z.device, dtype=z.dtype)
        flat_norm = self._integrate_flow(z, eps)
        return self.unnormalize_chunk(flat_norm)

    def decode_paired_residual(
        self,
        z: torch.Tensor,
        delta_z: torch.Tensor,
        *,
        beta_r: float | None = None,
        eps: torch.Tensor | None = None,
        deterministic: bool = True,
    ) -> torch.Tensor:
        """Paired decoding: Delta A = D(z + beta_r * delta_z; eps) - D(z; eps).

        Guarantees Delta A == 0 identically whenever delta_z == 0.
        Accepts shapes (d_z,) or (B, d_z); returns (T_c, 22) or (B, T_c, 22).
        """
        squeeze = z.ndim == 1
        if squeeze:
            z = z.unsqueeze(0)
            delta_z = delta_z.unsqueeze(0)
        scale = self.beta_r if beta_r is None else float(beta_r)

        if self.mode == "pca":
            # Exact analytical difference of linear PCA decoder (independent of z, strictly 0 at delta_z=0).
            flat_delta_norm = ((scale * delta_z) * self.pca_scale) @ self.pca_components
            flat_delta = flat_delta_norm * self.chunk_std
            out = flat_delta.reshape(z.shape[0], self.chunk_len, self.action_dim)
        else:
            if eps is None:
                if deterministic:
                    eps = torch.zeros((z.shape[0], self.flat_action_dim), device=z.device, dtype=z.dtype)
                else:
                    eps = torch.randn((z.shape[0], self.flat_action_dim), device=z.device, dtype=z.dtype)
            # Two identical-shape ODE integrations with shared noise eps ensure exact
            # bit-identical cancellation (0.0) when delta_z == 0 without SIMD lane drift.
            x_base = self._integrate_flow(z, eps)
            x_mod = self._integrate_flow(z + scale * delta_z, eps)
            flat_delta = (x_mod - x_base) * self.chunk_std
            out = flat_delta.reshape(z.shape[0], self.chunk_len, self.action_dim)

        return out[0] if squeeze else out

    def fit_dataset(
        self,
        observations: np.ndarray,
        action_chunks: np.ndarray,
        *,
        ref_epochs: int = 80,
        flow_epochs: int = 120,
        batch_size: int = 256,
        lr: float = 1e-3,
        kl_weight: float = 1e-4,
        device: str = "auto",
        seed: int = 42,
        verbose: bool = True,
    ) -> dict[str, Any]:
        """Fit normalization stats, PCA or Flow codec, and reference chunk predictor."""
        obs_arr = np.asarray(observations, dtype=np.float32)
        chk_arr = np.asarray(action_chunks, dtype=np.float32)
        if obs_arr.ndim != 2 or obs_arr.shape[1] != self.obs_dim:
            raise ValueError(f"observations must have shape (N, {self.obs_dim}), got {obs_arr.shape}")
        if chk_arr.ndim != 3 or chk_arr.shape[1:] != (self.chunk_len, self.action_dim):
            raise ValueError(
                f"action_chunks must have shape (N, {self.chunk_len}, {self.action_dim}), got {chk_arr.shape}"
            )
        n_samples = obs_arr.shape[0]
        if n_samples < 2:
            raise ValueError(f"need at least 2 chunks to fit codec, got {n_samples}")

        flat_chunks = chk_arr.reshape(n_samples, self.flat_action_dim)
        obs_mean = obs_arr.mean(axis=0)
        obs_std = np.maximum(obs_arr.std(axis=0), 1e-2)
        chunk_mean = flat_chunks.mean(axis=0)
        chunk_std = np.maximum(flat_chunks.std(axis=0), 1e-3)

        self.obs_mean.copy_(torch.from_numpy(obs_mean))
        self.obs_std.copy_(torch.from_numpy(obs_std))
        self.chunk_mean.copy_(torch.from_numpy(chunk_mean))
        self.chunk_std.copy_(torch.from_numpy(chunk_std))

        dev = resolve_device(device)
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.to(dev)

        flat_norm_np = (flat_chunks - chunk_mean) / chunk_std
        obs_norm_t = torch.from_numpy(np.clip((obs_arr - obs_mean) / obs_std, -10.0, 10.0)).to(dev)
        flat_norm_t = torch.from_numpy(flat_norm_np.astype(np.float32)).to(dev)

        metrics: dict[str, Any] = {
            "num_chunks": int(n_samples),
            "mode": self.mode,
            "obs_dim": self.obs_dim,
            "chunk_len": self.chunk_len,
            "latent_dim": self.latent_dim,
        }

        if self.mode == "pca":
            _, singular_vals, vt = np.linalg.svd(flat_norm_np, full_matrices=False)
            k = min(self.latent_dim, vt.shape[0])
            comps = np.zeros((self.latent_dim, self.flat_action_dim), dtype=np.float32)
            scales = np.ones((self.latent_dim,), dtype=np.float32)
            evr = np.zeros((self.latent_dim,), dtype=np.float32)

            comps[:k] = vt[:k].astype(np.float32)
            scales[:k] = np.maximum(singular_vals[:k] / math.sqrt(max(1, n_samples - 1)), 1e-3).astype(np.float32)
            total_var = float(np.sum(singular_vals**2)) + 1e-12
            evr[:k] = ((singular_vals[:k] ** 2) / total_var).astype(np.float32)

            self.pca_components.copy_(torch.from_numpy(comps).to(dev))
            self.pca_scale.copy_(torch.from_numpy(scales).to(dev))
            self.pca_explained_variance_ratio.copy_(torch.from_numpy(evr).to(dev))

            with torch.no_grad():
                z_all = self.encode_chunk_norm(flat_norm_t)
                recon = self.decode_chunk(z_all).reshape(n_samples, self.flat_action_dim)
                recon_rmse = float(torch.sqrt(F.mse_loss(recon, torch.from_numpy(flat_chunks).to(dev))).item())
            metrics["explained_variance_ratio_sum"] = float(evr.sum())
            metrics["explained_variance_top5"] = [float(x) for x in evr[:5]]
            metrics["recon_rmse"] = recon_rmse
            if verbose:
                print(
                    f"[codec:pca] N={n_samples}, d_z={self.latent_dim}, "
                    f"EVR={metrics['explained_variance_ratio_sum']*100:.2f}%, recon_rmse={recon_rmse:.4f}",
                    flush=True,
                )
        else:
            assert self.encoder is not None and self.velocity_net is not None
            params = list(self.encoder.parameters()) + list(self.velocity_net.parameters())
            opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-5)
            eff_bs = min(batch_size, n_samples)
            final_fm_loss = 0.0
            final_kl_loss = 0.0
            self.encoder.train()
            self.velocity_net.train()
            for epoch in range(1, flow_epochs + 1):
                perm = torch.randperm(n_samples, device=dev)
                fm_sum = 0.0
                kl_sum = 0.0
                steps = 0
                for start in range(0, n_samples, eff_bs):
                    idx = perm[start : start + eff_bs]
                    x1 = flat_norm_t[idx]
                    mu, logvar = self.encoder(x1)
                    std = torch.exp(0.5 * logvar)
                    z = mu + std * torch.randn_like(std)
                    x0 = torch.randn_like(x1)
                    tau = torch.rand((x1.shape[0],), device=dev, dtype=x1.dtype)
                    x_tau = (1.0 - tau.unsqueeze(-1)) * x0 + tau.unsqueeze(-1) * x1
                    target_v = x1 - x0
                    pred_v = self.velocity_net(x_tau, tau, z)
                    fm_loss = F.mse_loss(pred_v, target_v)
                    kl_loss = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
                    loss = fm_loss + kl_weight * kl_loss
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(params, 5.0)
                    opt.step()
                    fm_sum += float(fm_loss.item())
                    kl_sum += float(kl_loss.item())
                    steps += 1
                final_fm_loss = fm_sum / max(1, steps)
                final_kl_loss = kl_sum / max(1, steps)
                if verbose and (epoch == 1 or epoch == flow_epochs or epoch % max(1, flow_epochs // 4) == 0):
                    print(
                        f"[codec:flow] epoch {epoch}/{flow_epochs} fm_loss={final_fm_loss:.4f} kl={final_kl_loss:.4f}",
                        flush=True,
                    )
            self.encoder.eval()
            self.velocity_net.eval()
            with torch.no_grad():
                eval_n = min(n_samples, 512)
                z_eval = self.encode_chunk_norm(flat_norm_t[:eval_n])
                recon = self.decode_chunk(z_eval).reshape(eval_n, self.flat_action_dim)
                recon_rmse = float(torch.sqrt(F.mse_loss(recon, torch.from_numpy(flat_chunks[:eval_n]).to(dev))).item())
            metrics["flow_loss"] = final_fm_loss
            metrics["kl_loss"] = final_kl_loss
            metrics["recon_rmse"] = recon_rmse

        # Fit reference chunk predictor o_t -> standardized A_ref (so z_t = encode(A_ref(o_t)))
        ref_opt = torch.optim.AdamW(self.ref_predictor.parameters(), lr=lr, weight_decay=1e-5)
        eff_bs = min(batch_size, n_samples)
        self.ref_predictor.train()
        final_ref_mse = 0.0
        for epoch in range(1, ref_epochs + 1):
            perm = torch.randperm(n_samples, device=dev)
            mse_sum = 0.0
            steps = 0
            for start in range(0, n_samples, eff_bs):
                idx = perm[start : start + eff_bs]
                pred = self.ref_predictor(obs_norm_t[idx])
                loss = F.mse_loss(pred, flat_norm_t[idx])
                ref_opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.ref_predictor.parameters(), 5.0)
                ref_opt.step()
                mse_sum += float(loss.item())
                steps += 1
            final_ref_mse = mse_sum / max(1, steps)
        self.ref_predictor.eval()
        metrics["ref_predictor_norm_mse"] = final_ref_mse
        if verbose:
            print(f"[codec:ref_predictor] epochs={ref_epochs} norm_mse={final_ref_mse:.4f}", flush=True)
        return metrics

    def export_state(self, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        return {
            "schema": S3_CODEC_SCHEMA,
            "config": {
                "obs_dim": self.obs_dim,
                "action_dim": self.action_dim,
                "chunk_len": self.chunk_len,
                "latent_dim": self.latent_dim,
                "mode": self.mode,
                "beta_r": self.beta_r,
                "flow_steps": self.flow_steps,
                "ref_width": self.ref_width,
                "enc_width": self.enc_width,
                "enc_blocks": self.enc_blocks,
                "dec_width": self.dec_width,
                "dec_blocks": self.dec_blocks,
                "time_dim": self.time_dim,
            },
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "metadata": dict(metadata or {}),
        }

    def save(self, path: Path | str, metadata: dict[str, Any] | None = None) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.export_state(metadata=metadata), out)
        return out

    @classmethod
    def from_state(cls, payload: dict[str, Any], device: str = "cpu") -> StructuredResidualCodec:
        if payload.get("schema") != S3_CODEC_SCHEMA:
            raise ValueError(f"unexpected codec schema: {payload.get('schema')!r}")
        codec = cls(**payload["config"])
        codec.load_state_dict(payload["state_dict"])
        codec.to(resolve_device(device))
        codec.eval()
        return codec

    @classmethod
    def load(cls, path: Path | str, device: str = "cpu") -> tuple[StructuredResidualCodec, dict[str, Any]]:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        return cls.from_state(payload, device=device), dict(payload.get("metadata", {}))


@dataclass
class ChunkTransition:
    obs: np.ndarray          # float32 (obs_dim,)
    z: np.ndarray            # float32 (latent_dim,)
    delta_z: np.ndarray      # float32 (latent_dim,)
    reward: float            # discounted chunk sum sum_{k=0}^{n-1} gamma_step^k * r_{t+k}
    next_obs: np.ndarray     # float32 (obs_dim,)
    next_z: np.ndarray       # float32 (latent_dim,)
    done: bool               # True only on terminal failure (pen drop), False on completion/timeout
    chunk_steps: int         # n_t in [1, chunk_len]


class ChunkReplayBuffer:
    """Ring buffer of variable-horizon chunk transitions with disk persistence."""

    def __init__(self, obs_dim: int, latent_dim: int, capacity: int = 100_000):
        self.obs_dim = int(obs_dim)
        self.latent_dim = int(latent_dim)
        self.capacity = int(capacity)
        self.obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.z = np.zeros((self.capacity, self.latent_dim), dtype=np.float32)
        self.delta_z = np.zeros((self.capacity, self.latent_dim), dtype=np.float32)
        self.reward = np.zeros((self.capacity,), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.next_z = np.zeros((self.capacity, self.latent_dim), dtype=np.float32)
        self.done = np.zeros((self.capacity,), dtype=np.float32)
        self.chunk_steps = np.ones((self.capacity,), dtype=np.int32)
        self.size = 0
        self.ptr = 0

    def __len__(self) -> int:
        return self.size

    def add(self, tr: ChunkTransition) -> None:
        i = self.ptr
        self.obs[i] = tr.obs
        self.z[i] = tr.z
        self.delta_z[i] = tr.delta_z
        self.reward[i] = float(tr.reward)
        self.next_obs[i] = tr.next_obs
        self.next_z[i] = tr.next_z
        self.done[i] = 1.0 if tr.done else 0.0
        self.chunk_steps[i] = max(1, int(tr.chunk_steps))
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def extend(self, transitions: list[ChunkTransition]) -> int:
        for tr in transitions:
            self.add(tr)
        return len(transitions)

    def sample(self, batch_size: int, device: torch.device) -> dict[str, torch.Tensor]:
        if self.size == 0:
            raise ValueError("cannot sample from an empty replay buffer")
        idx = np.random.randint(0, self.size, size=int(batch_size))
        return {
            "obs": torch.from_numpy(self.obs[idx]).to(device),
            "z": torch.from_numpy(self.z[idx]).to(device),
            "delta_z": torch.from_numpy(self.delta_z[idx]).to(device),
            "reward": torch.from_numpy(self.reward[idx]).to(device),
            "next_obs": torch.from_numpy(self.next_obs[idx]).to(device),
            "next_z": torch.from_numpy(self.next_z[idx]).to(device),
            "done": torch.from_numpy(self.done[idx]).to(device),
            "chunk_steps": torch.from_numpy(self.chunk_steps[idx]).to(device),
        }

    def save(self, path: Path | str) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        n = self.size
        torch.save(
            {
                "obs_dim": self.obs_dim,
                "latent_dim": self.latent_dim,
                "capacity": self.capacity,
                "size": n,
                "ptr": self.ptr if n < self.capacity else 0,
                "obs": self.obs[:n],
                "z": self.z[:n],
                "delta_z": self.delta_z[:n],
                "reward": self.reward[:n],
                "next_obs": self.next_obs[:n],
                "next_z": self.next_z[:n],
                "done": self.done[:n],
                "chunk_steps": self.chunk_steps[:n],
            },
            out,
        )
        return out

    @classmethod
    def load(cls, path: Path | str, capacity: int | None = None) -> ChunkReplayBuffer:
        d = torch.load(Path(path), map_location="cpu", weights_only=False)
        cap = int(capacity) if capacity is not None else int(d["capacity"])
        buf = cls(obs_dim=int(d["obs_dim"]), latent_dim=int(d["latent_dim"]), capacity=max(cap, int(d["size"])))
        n = int(d["size"])
        if n > 0:
            buf.obs[:n] = d["obs"][:n]
            buf.z[:n] = d["z"][:n]
            buf.delta_z[:n] = d["delta_z"][:n]
            buf.reward[:n] = d["reward"][:n]
            buf.next_obs[:n] = d["next_obs"][:n]
            buf.next_z[:n] = d["next_z"][:n]
            buf.done[:n] = d["done"][:n]
            buf.chunk_steps[:n] = d["chunk_steps"][:n]
            buf.size = n
            buf.ptr = n % buf.capacity
        return buf


def _build_mlp(in_dim: int, hidden_dims: tuple[int, ...], out_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    cur = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(cur, h))
        layers.append(nn.LayerNorm(h))
        layers.append(nn.ELU())
        cur = h
    layers.append(nn.Linear(cur, out_dim))
    return nn.Sequential(*layers)


class _SquashedGaussianActor(nn.Module):
    LOG_STD_MIN = -5.0

    def __init__(
        self,
        state_dim: int,
        latent_dim: int,
        hidden_dims: tuple[int, ...] = (256, 256, 128),
        init_log_std: float = -1.65,
        log_std_max: float = -1.0,
    ):
        super().__init__()
        self.log_std_max = float(log_std_max)
        layers: list[nn.Module] = []
        cur = state_dim
        for h in hidden_dims:
            layers.append(nn.Linear(cur, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.ELU())
            cur = h
        self.trunk = nn.Sequential(*layers)
        self.mean_head = nn.Linear(cur, latent_dim)
        self.log_std_head = nn.Linear(cur, latent_dim)

        # Safe zero initialization: deterministic output starts at exact delta_z = 0!
        nn.init.zeros_(self.mean_head.weight)
        nn.init.zeros_(self.mean_head.bias)
        nn.init.zeros_(self.log_std_head.weight)
        nn.init.constant_(self.log_std_head.bias, float(min(init_log_std, self.log_std_max)))

    def forward(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(state)
        mean = self.mean_head(h)
        log_std = torch.clamp(self.log_std_head(h), self.LOG_STD_MIN, self.log_std_max)
        return mean, log_std

    def sample(self, state: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self.forward(state)
        if deterministic:
            action = torch.tanh(mean)
            return action, torch.zeros((state.shape[0],), device=state.device, dtype=state.dtype)
        std = torch.exp(log_std)
        normal = torch.distributions.Normal(mean, std)
        u = normal.rsample()
        action = torch.tanh(u)
        # Standard SAC change-of-variables Jacobian correction for tanh squashing
        log_prob = normal.log_prob(u) - torch.log(torch.clamp(1.0 - action.pow(2), min=1e-6))
        log_prob = log_prob.sum(dim=-1)
        return action, log_prob


class _TwinCritic(nn.Module):
    def __init__(self, state_dim: int, latent_dim: int, hidden_dims: tuple[int, ...] = (256, 256, 128)):
        super().__init__()
        self.q1 = _build_mlp(state_dim + latent_dim, hidden_dims, 1)
        self.q2 = _build_mlp(state_dim + latent_dim, hidden_dims, 1)

    def forward(self, state: torch.Tensor, delta_z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sa = torch.cat([state, delta_z], dim=-1)
        return self.q1(sa).squeeze(-1), self.q2(sa).squeeze(-1)


@dataclass
class SACConfig:
    hidden_dims: tuple[int, ...] = (256, 256, 128)
    init_log_std: float = -1.65
    log_std_max: float = -1.0            # Prevents exploration entropy explosion / saturation
    actor_lr: float = 5e-5
    critic_lr: float = 1e-4
    alpha_lr: float = 1e-4
    critic_weight_decay: float = 1e-4    # Regularizes critic against small-buffer Q overestimation
    zero_anchor_weight: float = 0.5      # Pulls actor mean toward 0 when Q evidence is weak
    gamma_chunk: float = 0.99
    tau: float = 0.005
    reward_scale: float = 0.02
    init_alpha: float = 0.01
    target_entropy_ratio: float = -0.25  # RoboPSer Table S17: H_target = -0.25 * d_z
    actor_update_freq: int = 3           # RoboPSer Table S18: actor + alpha every 3rd critic step
    grad_clip: float = 1.0
    alpha_r: float = 0.25                # Post-decoder action residual scale (RoboPSer Table S17)
    max_delta_action: float = 0.5        # Safety clamp in raw policy action units
    active_frame_start: int = 0          # Clip-relative start frame where residual engages (0 = full clip)
    active_frame_end: int = 0            # Clip-relative end frame (0 = until end of clip)
    active_ramp_ticks: int = 8           # Smooth ramp-in ticks at active_frame_start


class LatentModulatorSAC:
    """Chunk-level Soft Actor-Critic operating in the frozen codec's latent space."""

    def __init__(
        self,
        codec: StructuredResidualCodec,
        config: SACConfig | None = None,
        device: str = "auto",
    ):
        self.config = config or SACConfig()
        self.device = resolve_device(device)
        self.codec = codec.to(self.device).eval()
        for p in self.codec.parameters():
            p.requires_grad_(False)

        self.obs_dim = self.codec.obs_dim
        self.latent_dim = self.codec.latent_dim
        self.chunk_len = self.codec.chunk_len
        self.state_dim = self.obs_dim + self.latent_dim
        self.gamma_step = float(self.config.gamma_chunk ** (1.0 / float(self.chunk_len)))
        self.target_entropy = float(self.config.target_entropy_ratio * self.latent_dim)

        hidden = tuple(int(h) for h in self.config.hidden_dims)
        self.actor = _SquashedGaussianActor(
            self.state_dim,
            self.latent_dim,
            hidden_dims=hidden,
            init_log_std=self.config.init_log_std,
            log_std_max=self.config.log_std_max,
        ).to(self.device)
        self.critic = _TwinCritic(self.state_dim, self.latent_dim, hidden_dims=hidden).to(self.device)
        self.critic_target = copy.deepcopy(self.critic).to(self.device)
        self.critic_target.eval()
        for p in self.critic_target.parameters():
            p.requires_grad_(False)

        self.log_alpha = torch.tensor(
            math.log(max(1e-5, float(self.config.init_alpha))),
            dtype=torch.float32,
            device=self.device,
            requires_grad=True,
        )

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.config.actor_lr)
        self.critic_opt = torch.optim.AdamW(
            self.critic.parameters(), lr=self.config.critic_lr, weight_decay=self.config.critic_weight_decay
        )
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=self.config.alpha_lr)
        self.total_critic_updates = 0
        self.total_actor_updates = 0

    @property
    def alpha(self) -> float:
        return float(self.log_alpha.exp().item())

    def _build_state(self, obs: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.codec.normalize_obs(obs), z], dim=-1)

    @torch.inference_mode()
    def act(
        self,
        obs_np: np.ndarray,
        *,
        deterministic: bool = True,
        z_np: np.ndarray | None = None,
        beta_r: float | None = None,
        alpha_r: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute (z_t, delta_z_t, delta_chunk) for one chunk decision.

        Returns:
            z_np: float32 (latent_dim,)
            delta_z_np: float32 (latent_dim,) in [-1, 1]
            delta_chunk_np: float32 (chunk_len, action_dim) already scaled by alpha_r & clamped
        """
        obs_t = torch.from_numpy(np.asarray(obs_np, dtype=np.float32)).to(self.device)
        if obs_t.ndim == 1:
            obs_t = obs_t.unsqueeze(0)
        if z_np is None:
            z_t = self.codec.predict_reference_latent(obs_t)
        else:
            z_t = torch.from_numpy(np.asarray(z_np, dtype=np.float32)).to(self.device)
            if z_t.ndim == 1:
                z_t = z_t.unsqueeze(0)

        state = self._build_state(obs_t, z_t)
        self.actor.eval()
        delta_z_t, _ = self.actor.sample(state, deterministic=deterministic)
        raw_chunk_t = self.codec.decode_paired_residual(
            z_t[0],
            delta_z_t[0],
            beta_r=beta_r,
            deterministic=deterministic,
        )
        scale_a = self.config.alpha_r if alpha_r is None else float(alpha_r)
        delta_chunk = raw_chunk_t.detach().cpu().numpy().astype(np.float32) * scale_a
        if self.config.max_delta_action > 0.0:
            delta_chunk = np.clip(delta_chunk, -self.config.max_delta_action, self.config.max_delta_action)
        return (
            z_t[0].detach().cpu().numpy().astype(np.float32),
            delta_z_t[0].detach().cpu().numpy().astype(np.float32),
            delta_chunk,
        )

    def _sample_mixed_batch(
        self,
        replay: ChunkReplayBuffer,
        batch_size: int,
        aux_replay: ChunkReplayBuffer | None = None,
        aux_ratio: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        if aux_replay is None or len(aux_replay) == 0 or aux_ratio <= 0.0:
            return replay.sample(batch_size, self.device)
        aux_bs = max(1, min(batch_size - 1, int(round(batch_size * aux_ratio))))
        main_bs = batch_size - aux_bs
        b_main = replay.sample(main_bs, self.device)
        b_aux = aux_replay.sample(aux_bs, self.device)
        return {k: torch.cat([b_main[k], b_aux[k]], dim=0) for k in b_main}

    def update(
        self,
        replay: ChunkReplayBuffer,
        *,
        critic_updates: int = 86,
        batch_size: int = 256,
        aux_replay: ChunkReplayBuffer | None = None,
        aux_ratio: float = 0.0,
        update_actor: bool = True,
    ) -> dict[str, float]:
        """Run RoboPSer Table S18 chunk-level SAC updates with variable-horizon discounting."""
        if len(replay) == 0:
            return {}
        eff_bs = min(int(batch_size), len(replay) + (len(aux_replay) if aux_replay is not None else 0))
        eff_bs = max(1, eff_bs)

        self.actor.train()
        self.critic.train()
        critic_losses: list[float] = []
        actor_losses: list[float] = []
        alpha_losses: list[float] = []
        entropies: list[float] = []
        q_means: list[float] = []

        for _ in range(int(critic_updates)):
            batch = self._sample_mixed_batch(replay, eff_bs, aux_replay=aux_replay, aux_ratio=aux_ratio)
            state = self._build_state(batch["obs"], batch["z"])
            next_state = self._build_state(batch["next_obs"], batch["next_z"])
            delta_z = batch["delta_z"]
            reward = batch["reward"] * float(self.config.reward_scale)
            done = batch["done"]
            gamma_pow = torch.pow(
                torch.full_like(reward, self.gamma_step),
                batch["chunk_steps"].to(reward.dtype),
            )

            with torch.no_grad():
                next_delta_z, next_log_prob = self.actor.sample(next_state, deterministic=False)
                tq1, tq2 = self.critic_target(next_state, next_delta_z)
                alpha_val = self.log_alpha.exp().detach()
                target_q = reward + (1.0 - done) * gamma_pow * (torch.minimum(tq1, tq2) - alpha_val * next_log_prob)

            q1, q2 = self.critic(state, delta_z)
            critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
            self.critic_opt.zero_grad(set_to_none=True)
            critic_loss.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.config.grad_clip)
            self.critic_opt.step()

            # Soft Polyak target update
            with torch.no_grad():
                tau = float(self.config.tau)
                for p, tp in zip(self.critic.parameters(), self.critic_target.parameters(), strict=True):
                    tp.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

            self.total_critic_updates += 1
            critic_losses.append(float(critic_loss.item()))
            q_means.append(float(0.5 * (q1.mean() + q2.mean()).item()))

            if update_actor and (self.total_critic_updates % max(1, int(self.config.actor_update_freq)) == 0):
                pi_delta_z, log_prob = self.actor.sample(state, deterministic=False)
                q1_pi, q2_pi = self.critic(state, pi_delta_z)
                alpha_val = self.log_alpha.exp().detach()
                actor_loss = (alpha_val * log_prob - torch.minimum(q1_pi, q2_pi)).mean()
                if self.config.zero_anchor_weight > 0.0:
                    mean_raw, _ = self.actor.forward(state)
                    anchor_loss = torch.tanh(mean_raw).pow(2).mean()
                    actor_loss = actor_loss + float(self.config.zero_anchor_weight) * anchor_loss
                self.actor_opt.zero_grad(set_to_none=True)
                actor_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.config.grad_clip)
                self.actor_opt.step()

                alpha_loss = -(self.log_alpha * (log_prob.detach() + self.target_entropy)).mean()
                self.alpha_opt.zero_grad(set_to_none=True)
                alpha_loss.backward()
                self.alpha_opt.step()
                with torch.no_grad():
                    self.log_alpha.clamp_(math.log(1e-4), math.log(5.0))

                self.total_actor_updates += 1
                actor_losses.append(float(actor_loss.item()))
                alpha_losses.append(float(alpha_loss.item()))
                entropies.append(float(-log_prob.mean().item()))

        self.actor.eval()
        return {
            "critic_loss": float(np.mean(critic_losses)) if critic_losses else 0.0,
            "actor_loss": float(np.mean(actor_losses)) if actor_losses else 0.0,
            "alpha_loss": float(np.mean(alpha_losses)) if alpha_losses else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
            "q_mean": float(np.mean(q_means)) if q_means else 0.0,
            "alpha": self.alpha,
            "total_critic_updates": float(self.total_critic_updates),
            "total_actor_updates": float(self.total_actor_updates),
        }

    def save(self, path: Path | str, metadata: dict[str, Any] | None = None) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": S3_AGENT_SCHEMA,
            "codec": self.codec.export_state(),
            "sac_config": asdict(self.config),
            "actor_state": {k: v.detach().cpu() for k, v in self.actor.state_dict().items()},
            "critic_state": {k: v.detach().cpu() for k, v in self.critic.state_dict().items()},
            "critic_target_state": {k: v.detach().cpu() for k, v in self.critic_target.state_dict().items()},
            "log_alpha": float(self.log_alpha.detach().cpu().item()),
            "actor_opt_state": self.actor_opt.state_dict(),
            "critic_opt_state": self.critic_opt.state_dict(),
            "alpha_opt_state": self.alpha_opt.state_dict(),
            "total_critic_updates": int(self.total_critic_updates),
            "total_actor_updates": int(self.total_actor_updates),
            "metadata": dict(metadata or {}),
        }
        torch.save(payload, out)
        return out

    @classmethod
    def load(
        cls,
        path: Path | str,
        *,
        device: str = "auto",
        load_optimizers: bool = True,
    ) -> tuple[LatentModulatorSAC, dict[str, Any]]:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        if payload.get("schema") != S3_AGENT_SCHEMA:
            raise ValueError(f"unexpected S3 agent schema: {payload.get('schema')!r}")
        codec = StructuredResidualCodec.from_state(payload["codec"], device=device)
        cfg_dict = dict(payload["sac_config"])
        cfg_dict["hidden_dims"] = tuple(cfg_dict["hidden_dims"])
        valid_fields = SACConfig.__dataclass_fields__.keys()
        cfg_dict = {k: v for k, v in cfg_dict.items() if k in valid_fields}
        agent = cls(codec=codec, config=SACConfig(**cfg_dict), device=device)
        agent.actor.load_state_dict(payload["actor_state"])
        agent.critic.load_state_dict(payload["critic_state"])
        agent.critic_target.load_state_dict(payload["critic_target_state"])
        with torch.no_grad():
            agent.log_alpha.fill_(float(payload["log_alpha"]))
        if load_optimizers:
            if "actor_opt_state" in payload:
                agent.actor_opt.load_state_dict(payload["actor_opt_state"])
            if "critic_opt_state" in payload:
                agent.critic_opt.load_state_dict(payload["critic_opt_state"])
            if "alpha_opt_state" in payload:
                agent.alpha_opt.load_state_dict(payload["alpha_opt_state"])
        agent.total_critic_updates = int(payload.get("total_critic_updates", 0))
        agent.total_actor_updates = int(payload.get("total_actor_updates", 0))
        agent.actor.eval()
        return agent, dict(payload.get("metadata", {}))


@dataclass
class DenseRewardConfig:
    alive_bonus: float = 1.0
    pos_weight: float = 2.0
    pos_scale_m: float = 0.025
    axis_weight: float = 2.0
    axis_scale_deg: float = 25.0
    blind_track_reward: float = 1.5
    residual_l2_penalty: float = 0.25
    drop_penalty: float = -120.0
    completion_bonus: float = 40.0

    def step_reward(
        self,
        pos_err_m: float,
        axis_err_deg: float,
        blind: bool,
        delta_action: np.ndarray,
    ) -> float:
        if blind or not (np.isfinite(pos_err_m) and np.isfinite(axis_err_deg)):
            r_track = self.blind_track_reward
        else:
            r_pos = math.exp(-max(0.0, float(pos_err_m)) / self.pos_scale_m)
            r_ang = math.exp(-max(0.0, float(axis_err_deg)) / self.axis_scale_deg)
            r_track = self.pos_weight * r_pos + self.axis_weight * r_ang
        r_reg = self.residual_l2_penalty * float(np.mean(np.square(delta_action)))
        return float(self.alive_bonus + r_track - r_reg)


# Hardware / setup error substrings that indicate a non-policy fault (discard rollout!)
HARDWARE_FAULT_KEYWORDS = (
    "stale",
    "handstate",
    "joint feedback frozen",
    "takeover",
    "start pose",
    "flat rest pose",
    "before playback",
    "no fresh",
    "deadline",
    "temperature",
    "keyboardinterrupt",
)


def classify_episode_failure(failure: BaseException | None) -> str:
    """Classify control.run failure into 'completed', 'dropped', or 'hardware_fault'."""
    if failure is None:
        return "completed"
    if isinstance(failure, KeyboardInterrupt):
        return "hardware_fault"
    msg = str(failure).lower()
    for kw in HARDWARE_FAULT_KEYWORDS:
        if kw in msg:
            return "hardware_fault"
    # Tracking guard abort or manual 'b' abort during play -> real policy failure (pen drop / slip)
    if "tracking error" in msg or "aborted by 'b'" in msg:
        return "dropped"
    return "hardware_fault"


class S3ResidualHook:
    """Connects LatentModulatorSAC to control.run(...) for both eval and online RL."""

    def __init__(
        self,
        agent: LatentModulatorSAC,
        *,
        deterministic: bool = True,
        alpha_r: float | None = None,
        beta_r: float | None = None,
        reward_config: DenseRewardConfig | None = None,
        collect_transitions: bool = False,
    ):
        self.agent = agent
        self.deterministic = bool(deterministic)
        self.alpha_r = alpha_r
        self.beta_r = beta_r
        self.reward_cfg = reward_config or DenseRewardConfig()
        self.collect_transitions = bool(collect_transitions)
        self.chunk_len = agent.chunk_len
        self.gamma_step = agent.gamma_step
        self.reset_episode()

    def reset_episode(self) -> None:
        self.transitions: list[ChunkTransition] = []
        self.play_ticks = 0
        self.active_ticks = 0
        self.total_reward = 0.0
        self.delta_l2_sum = 0.0
        self.pos_errs: list[float] = []
        self.axis_errs: list[float] = []
        self.outcome = "incomplete"
        self._clip_first = 0
        self._clip_end = 0
        self._active_obs: np.ndarray | None = None
        self._active_z: np.ndarray | None = None
        self._active_delta_z: np.ndarray | None = None
        self._active_chunk: np.ndarray | None = None
        self._active_idx = 0
        self._chunk_rewards: list[float] = []
        self._last_delta: np.ndarray | None = None
        self._last_obs: np.ndarray | None = None
        self._last_pos_err = 0.0
        self._last_axis_err = 0.0
        self._last_blind = False

    def on_clip_start(self, clip_id: str, first: int, end: int) -> None:
        # Flush open chunk between back-to-back clips without treating clip switch as a drop.
        if self._active_obs is not None and self._last_obs is not None:
            if self._last_delta is not None:
                r_last = (
                    self.reward_cfg.step_reward(
                        self._last_pos_err, self._last_axis_err, self._last_blind, self._last_delta
                    )
                    + self.reward_cfg.completion_bonus
                )
                self._chunk_rewards.append(r_last)
                self.total_reward += r_last
            self._finalize_chunk(next_obs=self._last_obs, done=False)
        self._clip_first = int(first)
        self._clip_end = int(end)
        self._active_obs = None
        self._active_z = None
        self._active_delta_z = None
        self._active_chunk = None
        self._active_idx = 0
        self._chunk_rewards = []
        self._last_delta = None

    def _window_scale(self, frame: int) -> float:
        """Return 0 outside [active_frame_start, active_frame_end], smooth ramp-in at start."""
        start = int(self.agent.config.active_frame_start)
        end = int(self.agent.config.active_frame_end)
        rel = int(frame) - self._clip_first
        if start > 0 and rel < start:
            return 0.0
        if end > 0 and rel > end:
            return 0.0
        ramp = int(self.agent.config.active_ramp_ticks)
        if start > 0 and ramp > 1 and rel < start + ramp:
            return float((rel - start + 1) / ramp)
        return 1.0

    def _discounted_sum(self, rewards: list[float]) -> float:
        total = 0.0
        g = 1.0
        for r in rewards:
            total += g * r
            g *= self.gamma_step
        return float(total)

    def _finalize_chunk(self, next_obs: np.ndarray, *, done: bool, next_z: np.ndarray | None = None) -> None:
        if not self.collect_transitions or self._active_obs is None or not self._chunk_rewards:
            return
        if next_z is None:
            with torch.inference_mode():
                next_obs_t = torch.from_numpy(np.asarray(next_obs, dtype=np.float32)).to(self.agent.device).unsqueeze(0)
                next_z = self.agent.codec.predict_reference_latent(next_obs_t)[0].detach().cpu().numpy().astype(np.float32)
        assert self._active_z is not None and self._active_delta_z is not None
        self.transitions.append(
            ChunkTransition(
                obs=self._active_obs.copy(),
                z=self._active_z.copy(),
                delta_z=self._active_delta_z.copy(),
                reward=self._discounted_sum(self._chunk_rewards),
                next_obs=np.asarray(next_obs, dtype=np.float32).copy(),
                next_z=next_z.copy(),
                done=bool(done),
                chunk_steps=len(self._chunk_rewards),
            )
        )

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
        """Called at 50 Hz right after base policy inference; returns delta_action (22,)."""
        if phase != "play":
            return np.zeros(self.agent.codec.action_dim, dtype=np.float32)

        obs_arr = np.asarray(obs, dtype=np.float32)
        self._last_obs = obs_arr.copy()
        self._last_pos_err = float(pos_err)
        self._last_axis_err = float(axis_err)
        self._last_blind = bool(blind)
        if not blind and np.isfinite(pos_err) and np.isfinite(axis_err):
            self.pos_errs.append(float(pos_err))
            self.axis_errs.append(float(axis_err))

        self.play_ticks += 1
        win_scale = self._window_scale(frame)
        if win_scale <= 0.0:
            # Outside the active frame window: flush any open chunk on window exit and output strict zero
            if self._active_obs is not None:
                if self._last_delta is not None:
                    r_prev = self.reward_cfg.step_reward(pos_err, axis_err, blind, self._last_delta)
                    self._chunk_rewards.append(r_prev)
                    self.total_reward += r_prev
                self._finalize_chunk(next_obs=obs_arr, done=False)
                self._active_obs = None
                self._active_z = None
                self._active_delta_z = None
                self._active_chunk = None
                self._active_idx = 0
                self._chunk_rewards = []
                self._last_delta = None
            return np.zeros(self.agent.codec.action_dim, dtype=np.float32)

        # Record causal reward from the previous active tick's action
        if self._last_delta is not None and self._active_obs is not None:
            r_prev = self.reward_cfg.step_reward(pos_err, axis_err, blind, self._last_delta)
            self._chunk_rewards.append(r_prev)
            self.total_reward += r_prev

        # Start a new chunk when none is active or the current chunk finished all T_c steps
        if self._active_chunk is None or self._active_idx >= self.chunk_len:
            z_new, delta_z_new, delta_chunk_new = self.agent.act(
                obs_arr,
                deterministic=self.deterministic,
                beta_r=self.beta_r,
                alpha_r=self.alpha_r,
            )
            if self._active_obs is not None:
                self._finalize_chunk(next_obs=obs_arr, done=False, next_z=z_new)
            self._active_obs = obs_arr.copy()
            self._active_z = z_new
            self._active_delta_z = delta_z_new
            self._active_chunk = delta_chunk_new
            self._active_idx = 0
            self._chunk_rewards = []

        delta_action = (self._active_chunk[self._active_idx] * win_scale).astype(np.float32)
        self._active_idx += 1
        self._last_delta = delta_action
        self.active_ticks += 1
        self.delta_l2_sum += float(np.linalg.norm(delta_action))
        return delta_action

    def on_episode_end(self, *, failure: BaseException | None, completed: bool) -> dict[str, Any]:
        """Finalize the last in-flight chunk once control.run exits (pass or fail)."""
        outcome = "completed" if (completed and failure is None) else classify_episode_failure(failure)
        self.outcome = outcome

        if self._active_obs is not None and self._last_delta is not None and self._last_obs is not None:
            r_last = self.reward_cfg.step_reward(
                self._last_pos_err, self._last_axis_err, self._last_blind, self._last_delta
            )
            if outcome == "completed":
                r_last += self.reward_cfg.completion_bonus
            elif outcome == "dropped":
                r_last += self.reward_cfg.drop_penalty
            self._chunk_rewards.append(r_last)
            self.total_reward += r_last
            if outcome in ("completed", "dropped"):
                self._finalize_chunk(next_obs=self._last_obs, done=(outcome == "dropped"))

        # Clear any transitions if the episode died due to a hardware/USB/setup fault
        if outcome == "hardware_fault":
            self.transitions = []

        return self.summary()

    def override_outcome_dropped(self) -> None:
        """Retroactively mark a completed rollout as a drop (operator 'd' override)."""
        if not self.transitions or self.outcome == "dropped":
            return
        last = self.transitions[-1]
        delta_bonus = self.reward_cfg.drop_penalty - (
            self.reward_cfg.completion_bonus if self.outcome == "completed" else 0.0
        )
        discount = self.gamma_step ** max(0, last.chunk_steps - 1)
        last.reward = float(last.reward + discount * delta_bonus)
        last.done = True
        self.total_reward += float(delta_bonus)
        self.outcome = "dropped"

    def summary(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome,
            "play_ticks": int(self.play_ticks),
            "active_ticks": int(self.active_ticks),
            "num_chunks": len(self.transitions),
            "total_reward": float(self.total_reward),
            "mean_pos_err_cm": float(np.mean(self.pos_errs) * 100.0) if self.pos_errs else float("nan"),
            "mean_axis_err_deg": float(np.mean(self.axis_errs)) if self.axis_errs else float("nan"),
            "mean_delta_l2": float(self.delta_l2_sum / max(1, self.active_ticks)),
        }


def load_residual_hook(
    ckpt_path: Path | str,
    *,
    deterministic: bool = True,
    alpha_r: float | None = None,
    beta_r: float | None = None,
    device: str = "cpu",
):
    """Convenience loader used by control.run when --residual-ckpt is passed.

    Automatically dispatches between RoboPSer-S3 SAC checkpoints and narrow-window
    low-dimensional CEM checkpoints by inspecting the saved ``schema`` field.
    """
    payload = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    schema = payload.get("schema")
    if schema == "dex5s_robopser_cem:1":
        from .residual_cem import load_cem_residual_hook

        return load_cem_residual_hook(ckpt_path, alpha_r=alpha_r)
    agent, _ = LatentModulatorSAC.load(ckpt_path, device=device, load_optimizers=False)
    return S3ResidualHook(
        agent,
        deterministic=deterministic,
        alpha_r=alpha_r,
        beta_r=beta_r,
        collect_transitions=False,
    )
