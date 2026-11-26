"""Test 2 -- model loading and inference: weights, GPU memory, action chunk shape / range / finiteness."""

import time

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from .conftest import to_policy_batch


def test_checkpoint_weights_fully_loaded(bundle, lerobot_cfg):
    """from_pretrained uses strict=False; make sure every checkpoint tensor landed in the model unchanged."""
    policy = bundle[0]
    path = hf_hub_download(lerobot_cfg.policy.pretrained_path.as_posix(), "model.safetensors",
                           revision=lerobot_cfg.policy.pretrained_revision)
    ckpt = load_file(path)
    state = policy.state_dict()
    missing = sorted(set(state) - set(ckpt))
    unexpected = sorted(set(ckpt) - set(state))
    assert not unexpected, f"checkpoint tensors not used by the model: {unexpected[:5]}"
    assert not missing, f"model tensors not in checkpoint (left at backbone/random init): {missing[:5]}"
    mismatched = [k for k in ckpt if not torch.equal(state[k].cpu(), ckpt[k].to(state[k].dtype))]
    assert not mismatched, f"tensors differ after loading: {mismatched[:5]}"
    print(f"\n[test2] {len(ckpt)} tensors loaded; params {sum(p.numel() for p in policy.parameters()) / 1e6:.1f} M; "
          f"gpu mem after load {torch.cuda.memory_allocated() / 1e9:.2f} GB")


def test_inference_action_chunk(bundle, vec_env, lerobot_cfg):
    policy, pre, post, env_pre, _ = bundle
    obs, _ = vec_env.reset(seed=[lerobot_cfg.seed])
    batch = to_policy_batch(obs, vec_env, env_pre, pre)
    times = []
    with torch.inference_mode():
        for _ in range(4):
            torch.cuda.synchronize()
            start = time.perf_counter()
            chunk = policy.predict_action_chunk(batch)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1e3)
    cfg = policy.config
    assert tuple(chunk.shape) == (1, cfg.chunk_size, 7)
    assert torch.isfinite(chunk).all(), "NaN/Inf in normalized action chunk"
    actions = post(chunk.reshape(-1, chunk.shape[-1]))  # unnormalize to env action space
    assert torch.isfinite(actions).all()
    outside = (actions.abs() > 1).float().mean().item()
    assert actions.abs().max() < 1.5, "actions far outside the env's Box(-1, 1)"
    print(f"[test2] chunk {tuple(chunk.shape)} num_steps={cfg.num_steps} n_action_steps={cfg.n_action_steps} | "
          f"env-space range [{actions.min():.3f}, {actions.max():.3f}] ({outside:.1%} of values beyond +-1, clipped by robosuite) | "
          f"chunk latency ms first={times[0]:.0f} then={[round(t) for t in times[1:]]} | "
          f"peak gpu mem {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
