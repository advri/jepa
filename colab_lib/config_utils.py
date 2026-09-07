"""
config_utils.py

Build a Colab-sized training config by taking a REAL vjepa2 config as a base
and overriding only a small, explicit set of keys, rather than writing a
config from scratch (which risks silently getting a field name or nesting
wrong). Every key used below was confirmed against a live clone of
facebookresearch/vjepa2 (configs/train/vitl16/pretrain-256px-16f.yaml and
app/vjepa/train.py) -- re-verify with `list_available_configs` /
`print_effective_config` if the upstream repo has moved on since.

SCOPE NOTE -- read this before picking a base config:
The diagnostics/curriculum patch modifies `app/vjepa/train.py`, which is
loaded by configs with `app: vjepa` -- that's the `configs/train/{vitl16,
vith16,vitg16}` tree. The newer `app: vjepa_2_1` configs
(`configs/train_2_1/...`, which is also where the smallest ViT-B/16 model
lives) load a DIFFERENT, substantially rewritten `app/vjepa_2_1/train.py`
that this patch does NOT touch. Point these helpers at a `configs/train/*`
config (smallest available: vitl16, 300M params), not `configs/train_2_1/*`,
or the patched hooks simply won't run -- silently, since nothing errors, the
run just behaves like unpatched code.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def dump_yaml(obj: Dict[str, Any], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(obj, f, sort_keys=False)


def deep_update(base: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Recursive dict merge; `overrides` wins on leaf conflicts, dicts merge instead
    of replacing wholesale (so e.g. overriding data.batch_size doesn't wipe out
    the rest of the `data` block)."""
    out = copy.deepcopy(base)
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def list_available_configs(vjepa2_dir: str, family: str = "train") -> List[str]:
    """`family='train'` -> the app:vjepa tree this patch targets (vitl16/vith16/vitg16).
    `family='train_2_1'` -> the newer, DIFFERENT app -- listed for visibility only,
    the patch does not run under it (see module docstring)."""
    return sorted(str(p) for p in (Path(vjepa2_dir) / "configs" / family).rglob("*.yaml"))


def build_toy_run_config(
    base_config_path: str,
    out_path: str,
    run_folder: str,
    csv_manifest_path: str,
    batch_size: int = 2,
    num_workers: int = 2,
    epochs: int = 2,
    ipe: int = 20,
    curriculum: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    curriculum, if given, is written verbatim as the top-level `curriculum:`
    block the patch reads (keys: enabled, mode, oversample_k, alpha, beta,
    ref_refresh_every, richness_ridge, richness_forgetting -- see
    vjepa_integration/parts3_4_curriculum.patch for defaults/meaning of each).
    Leave it None (or enabled: false) to run Part I diagnostics only.

    Deliberately does NOT set meta.read_checkpoint: leaving it null makes the
    real train.py fall back to `folder/latest.pt` if present, else fresh
    random init (see app/vjepa/train.py's `load_path = r_file if r_file is
    not None else latest_path` logic) -- which is exactly what gives you
    automatic cross-session resume for free, just by re-running with the same
    `run_folder`. Pointing read_checkpoint at an official released .pt
    instead is possible but NOT done here: those files are shaped for
    evals/ inference loading and are not guaranteed to carry the
    optimizer/target_encoder/epoch state train.py's load_checkpoint() expects
    -- treat that as a separate, unverified extension if you want it.
    """
    base = load_yaml(base_config_path)
    # The base recipe mixes several real datasets (e.g. vitl16/pretrain-256px-16f.yaml
    # has 3: K710/SSv2/HowTo), so its data.dataset_fpcs is a list of 3 entries, one
    # per dataset. Overriding `datasets` down to our single toy manifest without
    # ALSO shrinking dataset_fpcs to match leaves a stale 3-entry list against a
    # 1-entry `datasets` list -- VideoDataset.__init__ requires
    # len(dataset_fpcs) == len(data_paths) and raises otherwise (confirmed against
    # a live checkout: "Frames per clip not properly specified for NFS data paths").
    # Reading the frame count from the base recipe's own first entry, rather than
    # hardcoding 16, keeps this correct if base_config_path ever points at a
    # different recipe with a different frame count.
    base_fpcs = base.get("data", {}).get("dataset_fpcs", [16])
    frames_per_clip = base_fpcs[0] if base_fpcs else 16
    overrides: Dict[str, Any] = {
        "nodes": 1,
        "tasks_per_node": 1,
        "folder": run_folder,
        "data": {
            "datasets": [csv_manifest_path],
            "datasets_weights": [1.0],
            "dataset_fpcs": [frames_per_clip],
            "batch_size": batch_size,
            "num_workers": num_workers,
        },
        "optimization": {
            "epochs": epochs,
            "ipe": ipe,
        },
    }
    if curriculum is not None:
        overrides["curriculum"] = curriculum
    effective = deep_update(base, overrides)
    dump_yaml(effective, out_path)
    print(f"[config] wrote {out_path}")
    print(f"[config]   folder={run_folder}")
    print(f"[config]   data.datasets={[csv_manifest_path]}  dataset_fpcs={[frames_per_clip]}  "
          f"batch_size={batch_size}  num_workers={num_workers}")
    print(f"[config]   optimization.epochs={epochs}  ipe={ipe}  "
          f"(both shrunk hard from the base config's {base.get('optimization', {}).get('epochs')}/"
          f"{base.get('optimization', {}).get('ipe')} -- this is a plumbing smoke test, not a real "
          f"pretraining run)")
    if curriculum is not None:
        print(f"[config]   curriculum={curriculum}")
    return effective


# A single source of truth for the fair-baseline vs. real-condition pairing,
# so notebook cells doing the paired comparison can't accidentally drift out
# of sync with what curriculum_hooks.py actually implements.
CURRICULUM_RANDOM_BASELINE = dict(enabled=True, mode="random")
CURRICULUM_RICHNESS_SURPRISE = dict(enabled=True, mode="richness_surprise")
CURRICULUM_SURPRISE_ONLY = dict(enabled=True, mode="richness_surprise", beta=0.0)  # alpha=1 default
CURRICULUM_DISABLED = dict(enabled=False)

# CURRICULUM_RICHNESS_SURPRISE above does NOT set richness_forgetting, so it
# runs with train.py's own default (richness_forgetting=0.98 -- see
# vjepa_integration/train_patched_reference_full.py's
# `cfgs_curriculum.get("richness_forgetting", 0.98)`), i.e. an already-
# forgetting Sigma_inv. The synthetic ablation this notebook is scaling up
# (synth_select_arms.py's "combined" arm, Section 7.4 of the report) instead
# used a plain, never-forgetting Sigma_inv (forgetting=1.0) throughout --
# exactly the estimator-staleness question the report's review discussion
# raises. This condition tests that original (undecayed) setting on the
# real pipeline, as a same-real-data complement to synth_select_arms.py's
# new combined_decay arm (which goes the other way: adds forgetting to the
# synthetic testbed that didn't have it). Treat any comparison against it
# as exploratory, not pre-registered -- see the Stage B protocol note.
CURRICULUM_RICHNESS_SURPRISE_NODECAY = dict(
    enabled=True, mode="richness_surprise", richness_forgetting=1.0)
