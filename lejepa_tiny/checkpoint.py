from __future__ import annotations
import os
import torch


def save_checkpoint(path: str, *, net, probe, opt, scheduler, step: int, best_acc: float,
                     args, reference_net=None, richness_oracle=None) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {
        "step": step,
        "best_acc": best_acc,
        "args": vars(args),
        "net": net.state_dict(),
        "probe": probe.state_dict(),
        "opt": opt.state_dict(),
        "scheduler": scheduler.state_dict(),
    }
    if reference_net is not None:
        payload["reference_net"] = reference_net.state_dict()
    if richness_oracle is not None:
        payload["richness_sigma_inv"] = richness_oracle.sigma_inv
        payload["richness_n_updates"] = richness_oracle.n_updates
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str, *, net, probe, opt, scheduler, reference_net=None, richness_oracle=None,
                     map_location=None) -> dict:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    net.load_state_dict(payload["net"])
    probe.load_state_dict(payload["probe"])
    opt.load_state_dict(payload["opt"])
    scheduler.load_state_dict(payload["scheduler"])
    if reference_net is not None and "reference_net" in payload:
        reference_net.load_state_dict(payload["reference_net"])
    if richness_oracle is not None and "richness_sigma_inv" in payload:
        richness_oracle.sigma_inv = payload["richness_sigma_inv"]
        richness_oracle.n_updates = payload["richness_n_updates"]
    return {"step": payload["step"], "best_acc": payload["best_acc"], "args": payload["args"]}
