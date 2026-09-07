"""
vjepa_embed.py

Real embed_fn construction for Stage C's downstream kNN readout: turns a
saved Stage B checkpoint into a callable that embeds a list of clip paths,
reusing vjepa2's own frozen-eval machinery (the same building blocks
evals/video_classification_frozen/eval.py uses) rather than reimplementing
video loading, preprocessing, or architecture-building by hand.

Key facts this relies on, each confirmed against a live clone of
facebookresearch/vjepa2 while writing this (not assumed from memory):

- Our own checkpoints save `target_encoder` as a MultiSeqWrapper-wrapped
  encoder's state_dict (app/vjepa/train.py's save_checkpoint), so its keys
  are prefixed "backbone.". evals/video_classification_frozen/eval.py's
  load_pretrained() strips exactly that prefix before loading -- it's built
  to load a MultiSeqWrapper-trained checkpoint into a BARE (unwrapped)
  VisionTransformer, which is what we build here. Do not wrap the encoder
  in MultiSeqWrapper yourself; load_pretrained already accounts for the
  wrapping that existed at save time.
- VisionTransformer.forward(x) takes a plain [B, C, T, H, W] tensor
  directly (confirmed in src/models/vision_transformer.py) -- no
  MultiSeqWrapper-style list wrapping needed for the bare encoder.
- VideoDataset's own collated buffer is `[[tensor(B,C,F,H,W)]]` -- two
  list levels deep (one for num_clips, one from how default_collate nests
  a per-sample list of clips), not one. This was wrong in an earlier draft
  of this file and only caught by actually running init_data against real
  video files, not by reading the source -- confirmed empirically, not
  assumed.
- Every Stage B job's config (e.g. f"{RUNS_DIR}/curriculum_{cond}_seed{s}.yaml")
  already has the fully-resolved data.dataset_fpcs etc. written into it (see
  config_utils.build_toy_run_config's dump_yaml call) -- read from there
  rather than re-guessing architecture kwargs, so this can't silently drift
  from what a given checkpoint was actually trained with.
- src.datasets.data_manager.init_data's VideoDataset branch never forwards
  its own drop_last (or training) argument to make_videodataset at all --
  passing drop_last=False to init_data is silently a no-op, and
  make_videodataset's own default (drop_last=True) drops the final partial
  batch regardless. Confirmed by hitting this directly: a 3-clip probe set
  came back with only 2 embedded. Call make_videodataset directly instead
  of going through init_data, so drop_last is actually honored.
- make_videodataset's own default (frame_step=4) conflicts with fps=4 --
  VideoDataset requires exactly one of fps/duration/frame_step to be set,
  and calling make_videodataset directly (see previous point) means
  frame_step must be passed explicitly as None or this raises. init_data
  avoided this only as a side effect of always forwarding its own
  frame_sample_rate default (None), never make_videodataset's.
- make_videodataset's auto-attached sampler (DistributedWeightedSampler)
  samples WITH replacement (src/datasets/utils/weighted_sampler.py:
  rng.choice(..., replace=True)) -- correct for training, wrong for
  exhaustive embedding extraction where every clip must appear exactly
  once. Confirmed by hitting this directly too: a 3-clip probe set came
  back with one clip missing and a different one duplicated. embed_fn
  below takes the raw VideoDataset make_videodataset also returns and
  builds a plain sequential (shuffle=False) DataLoader over it instead of
  using the attached loader/sampler.

Verified against real components, not just read from source: a real .mp4
through init_data/VideoDataset/make_transforms end to end; load_pretrained's
key-prefix stripping against an actual MultiSeqWrapper-saved state_dict
(confirmed "All keys matched successfully" and that weights really
transferred); a real vit_large forward pass (dummy input) at full 303.9M-param
scale matching this project's own logged encoder size. Not verified: all of
the above chained together at once, a real GPU, or a checkpoint from an
actual completed Stage B training run (this environment has no GPU and
hits OOM building more than one full-scale ViT-L at a time) -- the
per-piece verification above is the strongest available substitute. Treat
the assertions below as intentional tripwires for your first real call,
not as proof nothing else can go wrong.
"""
from __future__ import annotations

import os
import sys
import tempfile
from typing import Callable, List

import torch
import yaml


def _ensure_vjepa2_on_path(vjepa2_dir: str) -> None:
    if vjepa2_dir not in sys.path:
        sys.path.insert(0, vjepa2_dir)


def make_embed_fn(
    run_yaml_path: str,
    checkpoint_path: str,
    vjepa2_dir: str,
    device: str = "cuda:0",
    batch_size: int = 4,
    num_workers: int = 2,
) -> Callable[[List[str]], torch.Tensor]:
    """Returns embed_fn(clip_paths) -> Tensor[len(clip_paths), embed_dim],
    mean-pooled over tokens -- same pooling convention as
    diagnostics/richness.py and diagnostics/surprise.py use elsewhere in
    this project, so richness/surprise scores and these embeddings stay
    comparable in spirit.

    run_yaml_path: the config a Stage B job actually trained with. Read for
    the exact architecture kwargs (model_name, crop_size, dataset_fpcs, ...)
    the checkpoint was saved with.
    checkpoint_path: that job's checkpoint -- train.py writes
    f"{run_folder}/latest.pt" after every epoch (CHECKPOINT_FREQ=1) and
    unconditionally at the final epoch, so this path is reliable for any
    completed run: f"{RUNS_DIR}/curriculum_{cond}_seed{s}/latest.pt".
    """
    assert os.path.exists(run_yaml_path), f"no such config: {run_yaml_path}"
    assert os.path.exists(checkpoint_path), (
        f"no such checkpoint: {checkpoint_path} -- did this (condition, seed) job "
        f"actually finish? A run that hit the session time ceiling mid-epoch may not "
        f"have reached its first checkpoint save yet."
    )

    _ensure_vjepa2_on_path(vjepa2_dir)
    import src.models.vision_transformer as video_vit
    from evals.video_classification_frozen.eval import load_pretrained
    from evals.video_classification_frozen.utils import make_transforms
    from src.datasets.video_dataset import make_videodataset

    with open(run_yaml_path) as f:
        cfg = yaml.safe_load(f)
    model_cfg = cfg["model"]
    data_cfg = cfg["data"]
    meta_cfg = cfg.get("meta", {})

    model_name = model_cfg.get("model_name", "vit_large")
    crop_size = data_cfg.get("crop_size", 256)
    patch_size = data_cfg.get("patch_size", 16)
    tubelet_size = data_cfg.get("tubelet_size", 2)
    fps = data_cfg.get("fps", 4)
    dataset_fpcs = data_cfg.get("dataset_fpcs")
    assert dataset_fpcs, f"{run_yaml_path}'s data.dataset_fpcs is missing/empty"
    frames_per_clip = dataset_fpcs[0]

    assert hasattr(video_vit, model_name), (
        f"src.models.vision_transformer has no {model_name!r} -- check "
        f"{run_yaml_path}'s model.model_name against your vjepa2 checkout's "
        f"src/models/vision_transformer.py"
    )
    encoder = video_vit.__dict__[model_name](
        img_size=crop_size,
        patch_size=patch_size,
        num_frames=frames_per_clip,
        tubelet_size=tubelet_size,
        uniform_power=model_cfg.get("uniform_power", True),
        use_sdpa=meta_cfg.get("use_sdpa", True),
        use_rope=model_cfg.get("use_rope", True),
    )
    # load_pretrained strips a "backbone." prefix from the checkpoint's keys
    # before loading -- exactly matching how our own MultiSeqWrapper-wrapped
    # training encoder saved them (see module docstring). Do NOT wrap
    # `encoder` in MultiSeqWrapper here; that would reintroduce the prefix
    # load_pretrained already strips, and forward() below expects the bare
    # encoder's plain-tensor calling convention besides.
    load_pretrained(encoder, checkpoint_path, checkpoint_key="target_encoder")
    encoder.eval().to(device)
    for p in encoder.parameters():
        p.requires_grad = False

    eval_transform = make_transforms(training=False, num_views_per_clip=1, crop_size=crop_size)

    def embed_fn(clip_paths: List[str]) -> torch.Tensor:
        # Index-as-label so results can be re-associated with clip_paths
        # regardless of order: the sequential loader built below preserves
        # input order in practice, but labeling by original index makes that
        # an added safety net rather than a load-bearing assumption.
        tmp_dir = tempfile.mkdtemp(prefix="embed_manifest_")
        manifest_path = os.path.join(tmp_dir, "manifest.csv")
        with open(manifest_path, "w") as f:
            for i, p in enumerate(clip_paths):
                f.write(f"{p} {i}\n")

        # make_videodataset's own attached sampler (DistributedWeightedSampler)
        # samples WITH replacement (confirmed in
        # src/datasets/utils/weighted_sampler.py: rng.choice(..., replace=True))
        # -- correct for training, wrong here, where every clip must be
        # embedded exactly once (empirically hit this: a 3-clip probe set
        # came back with one clip missing and another duplicated). Take the
        # raw VideoDataset it also returns and build a plain sequential
        # loader over it instead of using its auto-attached loader/sampler.
        dataset, _auto_loader, _auto_sampler = make_videodataset(
            data_paths=[manifest_path],
            batch_size=min(batch_size, len(clip_paths)),
            frames_per_clip=frames_per_clip,
            dataset_fpcs=[frames_per_clip],
            frame_step=None,  # VideoDataset requires exactly one of fps/duration/frame_step;
                              # make_videodataset's own default (frame_step=4) would conflict
                              # with fps below otherwise -- confirmed by actually hitting this
                              # ValueError when it wasn't set explicitly.
            fps=fps,
            transform=eval_transform,
            rank=0,
            world_size=1,
            datasets_weights=[1.0],
            persistent_workers=False,
            collator=None,
            drop_last=False,
            num_workers=num_workers,
            pin_mem=True,
            log_dir=None,
        )
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=min(batch_size, len(clip_paths)),
            shuffle=False,
            drop_last=False,
            num_workers=num_workers,
            pin_memory=True,
        )

        out: List[torch.Tensor] = [None] * len(clip_paths)  # type: ignore[list-item]
        with torch.no_grad():
            for buffer, label, _clip_indices in loader:
                # Empirically confirmed structure (ran this against real clips,
                # not just read the source): buffer is [[tensor(B,C,F,H,W)]] --
                # one list level for num_clips (=1 here), one more from how
                # default_collate nests it; buffer[0][0] is the actual tensor.
                clip = buffer[0][0].to(device)
                tokens = encoder(clip)                    # [B, num_tokens, D]
                pooled = tokens.mean(dim=1).cpu()          # same pooling convention as
                                                            # diagnostics/richness.py, surprise.py
                for row, idx in zip(pooled, label.tolist()):
                    out[idx] = row

        missing = [i for i, o in enumerate(out) if o is None]
        assert not missing, (
            f"{len(missing)}/{len(clip_paths)} clips never came back through the loader "
            f"(indices {missing[:5]}{'...' if len(missing) > 5 else ''}) -- check that every "
            f"path in clip_paths actually exists and is a readable video file."
        )
        return torch.stack(out)

    return embed_fn
