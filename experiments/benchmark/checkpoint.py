"""Load the policy portion of an RSL-RL checkpoint independently of the critic."""

from pathlib import Path

import torch


def load_actor_checkpoint(policy, checkpoint: Path):
    """Restore the actor, normalizer, and action distribution without touching the critic."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    weights = saved["model_state_dict"]
    for name in ("actor", "actor_obs_normalizer"):
        prefix = name + "."
        module_weights = {
            key.removeprefix(prefix): value for key, value in weights.items() if key.startswith(prefix)
        }
        getattr(policy, name).load_state_dict(module_weights, strict=True)
    with torch.no_grad():
        for name in ("std", "log_std"):
            if name in weights:
                getattr(policy, name).copy_(weights[name])
    return int(saved["iter"])
