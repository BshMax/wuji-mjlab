"""Export a raw dex_supermimic .pt checkpoint into a deployment bundle.

The training-side exporter (deploy/dex5s_pen_spin/scripts/export_policy.py) needs the
full Dex-SuperMimic checkout. This tool rebuilds the exact Actor graph instead:

    obs -> RunningNorm((x - mean) / sqrt(var + 1e-4))
        -> Linear 163-512 -> ELU -> Linear 512-256 -> ELU
        -> Linear 256-128 -> ELU -> Linear 128-22 -> tanh

It writes policy.ts / policy.onnx and copies reference.npz + scene.mjb from an
existing bundle (the reference signature is checked so shared references are
safe to reuse). Run inside the unitree_deploy conda env:

    python deploy/pen_spin/tools/dex5s_export_ckpt.py \
        --checkpoint third_party/dex5s-pen-spin-deploy/checkpoints/model_20000.pt \
        --output third_party/dex5s-pen-spin-deploy/generated/deploy/dex5s-pen-spin-20000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
BASE_BUNDLE = ROOT / "third_party/dex5s-pen-spin-deploy/generated/deploy/dex5s-contact-context-1126"


class RunningNorm(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(163))
        self.register_buffer("var", torch.ones(163))
        self.register_buffer("count", torch.zeros(()))

    def forward(self, obs):
        return (obs - self.mean) / torch.sqrt(self.var + 1e-4)


class EmpiricalNorm(torch.nn.Module):
    """Exact mirror of rsl_rl.modules.normalization.EmpiricalNormalization (eps=1e-2)."""

    def __init__(self, dim: int = 163, eps: float = 1e-2):
        super().__init__()
        self.eps = float(eps)
        self.register_buffer("_mean", torch.zeros(1, dim))
        self.register_buffer("_var", torch.ones(1, dim))
        self.register_buffer("_std", torch.ones(1, dim))
        self.register_buffer("count", torch.zeros((), dtype=torch.int64))

    def forward(self, obs):
        return (obs - self._mean) / (self._std + self.eps)


class WujiPPOActor(torch.nn.Module):
    """Exact deterministic actor for wuji-ppo (rsl_rl MLPModel + Softplus/Bounded Gaussian)."""

    def __init__(self, obs_dim: int, hidden_dims: list[int], act_out_dim: int,
                 *, activation: str = "elu", bounded_mean: bool = False):
        super().__init__()
        self.obs_normalizer = EmpiricalNorm(obs_dim, eps=1e-2)
        act_cls = {"elu": torch.nn.ELU, "relu": torch.nn.ReLU, "tanh": torch.nn.Tanh,
                   "silu": torch.nn.SiLU}[activation.lower()]
        layers: list[torch.nn.Module] = []
        in_d = obs_dim
        for h in hidden_dims:
            layers.append(torch.nn.Linear(in_d, int(h)))
            layers.append(act_cls())
            in_d = int(h)
        layers.append(torch.nn.Linear(in_d, act_out_dim))
        self.mlp = torch.nn.Sequential(*layers)
        self.bounded_mean = bool(bounded_mean)

    def forward(self, obs):
        raw = self.mlp(self.obs_normalizer(obs))
        mean = raw[:, :22]
        return torch.tanh(mean) if self.bounded_mean else mean


class Actor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = RunningNorm()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(163, 512), torch.nn.ELU(),
            torch.nn.Linear(512, 256), torch.nn.ELU(),
            torch.nn.Linear(256, 128), torch.nn.ELU(),
            torch.nn.Linear(128, 22),
        )

    def forward(self, obs):
        return torch.tanh(self.net(self.norm(obs)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--base-bundle", type=Path, default=BASE_BUNDLE,
                   help="bundle to copy reference.npz/scene.mjb/policy_config.json from")
    p.add_argument("--weights", choices=("ema", "actor"), default="ema",
                   help="weight dict to export when actor_ema is present (default: ema)")
    p.add_argument("--skip-onnx", action="store_true",
                   help="skip ONNX export when the 'onnx' package is not installed in this Python env")
    args = p.parse_args()

    torch.set_num_threads(1)
    checkpoint = args.checkpoint.resolve()
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = state.get("config", {})
    method = cfg.get("method") or state.get("infos", {}).get("method") or "supermimic"
    if cfg.get("task") not in ("dex5s-pen-spin", "z5-pen-spin"):
        raise SystemExit("not a Dex5S/Z5 pen-spin checkpoint")
    if method == "supermimic" and state.get("format_version") not in (3, 4):
        raise SystemExit("not a Dex5S/Z5 SuperMimic checkpoint (format_version 3/4)")
    if method not in ("supermimic", "wuji-ppo"):
        raise SystemExit(f"unsupported checkpoint method: {method!r}")

    base = json.loads((args.base_bundle / "policy_config.json").read_text())
    if state["joint_names"] != base["joint_names"]:
        raise SystemExit("checkpoint joint order differs from the base bundle")
    if state.get("reference_signature") != base["reference_signature"]:
        raise SystemExit(
            "reference_signature mismatch - this checkpoint was trained on different "
            "reference clips; reference.npz cannot be reused"
        )

    if method == "wuji-ppo":
        actor_state = state["actor_state_dict"]
        weight_source = "actor_state_dict"
        acfg = state["actor_cfg"]
        dist_name = acfg.get("distribution_cfg", {}).get("class_name", "")
        bounded_mean = "BoundedMeanGaussianDistribution" in dist_name
        clip = cfg.get("action_clip")
        if bounded_mean and clip is not None:
            action_bound = min(1.0, float(clip))
        elif bounded_mean:
            action_bound = 1.0
        elif clip is not None:
            action_bound = float(clip)
        else:
            action_bound = None
        last_w_key = f"mlp.{2 * len(acfg['hidden_dims'])}.weight"
        act_out_dim = int(actor_state[last_w_key].shape[0])
        actor = WujiPPOActor(
            obs_dim=int(state["obs_dim"]),
            hidden_dims=list(acfg["hidden_dims"]),
            act_out_dim=act_out_dim,
            activation=str(acfg.get("activation", "elu")),
            bounded_mean=bounded_mean,
        ).eval()
        actor.load_state_dict(actor_state, strict=True)
    else:
        action_bound = 1.0
        if args.weights == "ema" and "actor_ema" in state:
            actor_state = state["actor_ema"]
            weight_source = "actor_ema"
        else:
            actor_state = state["modules"]["actor"]
            weight_source = "modules.actor"
        actor = Actor().eval()
        actor.load_state_dict(actor_state, strict=True)

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    for name in ("reference.npz", "identified_parameters.json"):
        src = args.base_bundle / name
        dst = out / name
        if name == "reference.npz" or src.exists():
            if dst.is_symlink() or dst.exists():
                dst.unlink()
            shutil.copy2(src, dst)

    scene_src = args.base_bundle / "scene.mjb"
    scene_dst = out / "scene.mjb"
    if scene_src.exists():
        resolved_scene = scene_src.resolve()
        if scene_dst.is_symlink() or scene_dst.exists():
            scene_dst.unlink()
        if scene_src.is_symlink():
            scene_dst.symlink_to(resolved_scene)
        else:
            shutil.copy2(resolved_scene, scene_dst)
    else:
        fallback_scene = args.base_bundle.parent / "z5-pen-spin/scene.mjb"
        if fallback_scene.exists():
            if scene_dst.is_symlink() or scene_dst.exists():
                scene_dst.unlink()
            scene_dst.symlink_to(fallback_scene.resolve())

    example = torch.zeros(1, 163)
    traced = torch.jit.trace(actor, example)
    traced.save(str(out / "policy.ts"))
    sample = torch.randn(32, 163, generator=torch.Generator().manual_seed(42))
    with torch.inference_mode():
        expected = actor(sample).numpy()
        traced_out = traced(sample).numpy()
        ts_error = float(np.max(np.abs(traced_out - expected)))
    validation = {"torchscript_max_abs_error": ts_error}

    onnx_error = None
    onnx_vs_ts_error = None
    if not args.skip_onnx:
        torch.onnx.export(
            actor, example, str(out / "policy.onnx"),
            input_names=["policy"], output_names=["action"],
            dynamic_axes={"policy": {0: "batch"}, "action": {0: "batch"}},
            opset_version=17, dynamo=False,
        )
        try:
            import onnxruntime as ort

            sess = ort.InferenceSession(str(out / "policy.onnx"), providers=["CPUExecutionProvider"])
            input_name = sess.get_inputs()[0].name
            if input_name != "policy":
                raise SystemExit(f"unexpected ONNX input name {input_name!r}, expected 'policy'")
            actual = sess.run(None, {input_name: sample.numpy()})[0]
        except ImportError:
            import onnx as onnx_lib
            from onnx.reference import ReferenceEvaluator

            onnx_model = onnx_lib.load(str(out / "policy.onnx"))
            onnx_lib.checker.check_model(onnx_model)
            actual = ReferenceEvaluator(onnx_model).run(None, {"policy": sample.numpy()})[0]

        if actual.shape != (32, 22):
            raise SystemExit(f"unexpected ONNX output shape {actual.shape}, expected (32, 22)")
        onnx_error = float(np.max(np.abs(actual - expected)))
        onnx_vs_ts_error = float(np.max(np.abs(actual - traced_out)))
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(actual, traced_out, atol=2e-5, rtol=2e-5)

    kv = cfg.get("actuator_kv")
    nominal_kd = float(base["nominal_kd"] if kv is None else kv)
    config = dict(base)
    config.update(
        method=method,
        action_bound=action_bound,
        checkpoint=str(checkpoint),
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        iteration=int(state["iteration"]),
        nominal_kd=nominal_kd,
        ema_alpha=float(cfg.get("action_alpha", base["ema_alpha"])),
        weight_source=weight_source,
        source_run_prefix=cfg.get("run_prefix"),
        exported_from=cfg.get("run_prefix") or base.get("exported_from"),
    )
    for k in ("dex5s_sysid_2b", "dex5s_tn_mode", "dex5s_dexndm",
              "dex5s_silicone_sliding_friction", "dex5s_metal_sliding_friction"):
        if k in cfg:
            config[k] = cfg[k]

    ref = np.load(out / "reference.npz")
    validation.update(
        onnx_max_abs_error=onnx_error,
        onnx_vs_torchscript_max_abs_err=onnx_vs_ts_error,
        weight_source=weight_source,
        clips=int(ref["lengths"].shape[0]),
        frames=int(ref["joint_pos"].shape[0]),
        observation_dim=163,
        action_dim=22,
        verified=True,
    )
    (out / "policy_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
    (out / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    print(json.dumps({"bundle": str(out), "iteration": config["iteration"], **validation}, indent=2))


if __name__ == "__main__":
    sys.exit(main())
