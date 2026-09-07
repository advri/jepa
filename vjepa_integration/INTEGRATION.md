# Integrating richness / surprise / curriculum into real V-JEPA training

## Where this hooks in

In `app/vjepa/train.py`'s training loop, per iteration:

```python
sample = next(loader)                          # <- oversampled super-batch goes here
clips, masks_enc, masks_pred = load_clips()     # clips: list[Tensor(B,C,T,H,W)] per fpc group
                                                 # masks_enc/masks_pred: list[list[Tensor(B,...)]]

def train_step():
    ...
    h = forward_target(clips)     # no_grad already -- reuse this for richness/surprise scoring
    z = forward_context(clips)    # encoder + predictor, WITH grad -- this is the expensive part
    loss = loss_fn(z, h)          # currently reduces to a single scalar over the whole batch
```

Two structural changes are needed, in this order:

### 1. Make the per-sample loss available, not just the batch mean

`loss_fn` currently does `loss += torch.mean(torch.abs(zij - hij) ** loss_exp) / loss_exp`
per (fpc-group, mask-pair), fully reduced. For reducible-surprise scoring
(Part III) a per-CLIP value is needed. Change the inner reduction to keep the
batch dimension:

```python
def per_sample_loss_fn(z, h):
    h = [apply_masks(hi, mi, concat=False) for hi, mi in zip(h, masks_pred)]
    # per-sample, summed over (fpc-groups, mask-pairs, tokens, dims), NOT
    # reduced over batch -- shape (B,) per fpc-group, since each fpc-group
    # is its own sub-batch in this codebase's multi-fpc design
    per_sample = []
    for zi, hi in zip(z, h):
        for zij, hij in zip(zi, hi):
            # zij, hij: (B, num_masked_tokens, D) -- reduce over tokens/dims, keep B
            per_sample.append(torch.abs(zij - hij).pow(loss_exp).mean(dim=(1, 2)) / loss_exp)
    return torch.stack(per_sample, dim=0).mean(dim=0)   # (B,)
```
Keep the existing scalar `loss_fn` for the actual training loss (its
`.mean()` over this same per-sample tensor is numerically identical to the
current code) -- `per_sample_loss_fn` is an additional read, not a
replacement.

### 2. Oversample, score, select -- before `forward_context`

```python
# cfgs_data: bump batch_size by oversample_k for the loader construction;
# everything below operates on this bigger "super-batch" candidate pool.
oversample_k = 4                      # start conservative; see cost note below
target_bs = batch_size                # the actually-intended training batch size

richness_oracle = RichnessOracle(dim=embed_dim_pooled, ridge=1.0, forgetting=0.98)  # per-rank state, see note below
reference_encoder = copy.deepcopy(encoder).eval()   # refreshed periodically from `encoder`, NOT `target_encoder`
for p in reference_encoder.parameters():
    p.requires_grad_(False)

# ... inside the per-iteration loop, after load_clips() gives the oversampled candidates:

with torch.no_grad():
    h_all = forward_target(clips)                       # already no-grad, already computed regardless
    z_all = forward_context_no_grad(clips)               # encoder+predictor forward on the WHOLE
                                                          # super-batch, no backward -- this is the real
                                                          # cost of curriculum selection here
    raw_loss_all = per_sample_loss_fn(z_all, h_all)        # (B_super,)

    h_ref = [F.layer_norm(hi, (hi.size(-1),)) for hi in reference_encoder(clips)]
    z_ref = predictor(reference_encoder(clips), masks_enc, masks_pred)   # or a small frozen reference predictor
    irr_loss_all = per_sample_loss_fn(z_ref, h_ref)
    reducible = raw_loss_all - irr_loss_all

    # pooled per-clip embedding for richness: mean over space/time tokens
    # of the target-encoder output, per fpc-group, then average across
    # fpc-groups if a clip appears in more than one (usually it won't)
    z_pooled = torch.cat([hi.mean(dim=1) for hi in h_all], dim=0)         # (B_super, D)

selected = greedy_select(z_pooled, reducible, richness_oracle,
                          n_b=target_bs, alpha=1.0, beta=1.0)

# subset clips AND both nested mask lists by the same indices, per fpc-group
clips = [c[selected] for c in clips]
masks_enc = [[m[selected] for m in group] for group in masks_enc]
masks_pred = [[m[selected] for m in group] for group in masks_pred]
richness_oracle.update_batch(z_pooled[selected])

# ... then proceed with the EXISTING train_step() unchanged, now operating
# on the selected (smaller) batch.
```

`forward_context_no_grad` isn't a real function in the codebase -- it's
`encoder`/`predictor` called under `torch.no_grad()`, same architecture,
just without building a graph. Note this recomputes `encoder`+`predictor`
a second time (with grad) on the selected subset afterward, inside the
unmodified `train_step()` -- some duplicate compute on the *selected*
clips is unavoidable with this design without deeper surgery into
`train_step()`'s closures; flagging it rather than hiding it.

## The cost accounting

Oversampling by `k` means, per iteration: **one full (encoder + predictor + target_encoder) forward pass, no backward, on the whole `k * batch_size` super-batch**, in addition to the normal forward+backward on the selected `batch_size` subset. reducible-surprise needs the *prediction* loss per candidate, which needs `encoder`+`predictor` too. Concretely: at `k=4`, expect roughly the forward-only cost of 3 extra batches per step, against the backward-dominated cost of 1 real training
batch.

Oversampling has a second, non-obvious cost beyond compute: it changes the
effective token count too, via `MaskCollator`'s batch-size-dependent
`min_keep` truncation.

## Per-rank state

`RichnessOracle` and `reference_encoder` should be **local to each DDP
rank**, not synchronized across ranks. Every rank already processes its own
data shard and its own local batch selection independent of other ranks
(only gradients get all-reduced by DDP) -- a per-rank richness/surprise
state is consistent with that, not a workaround for it. Don't try to
synchronize `Sigma_inv` across ranks; it would require an all-reduce every
step for no clear benefit and would silently change the meaning of "this
rank's batch selection" into something coupled across ranks that the rest
of the pipeline isn't designed for.

## Reference encoder refresh

Refresh `reference_encoder` from `encoder` (not `target_encoder`) every
`N` iterations -- matching the periodic self-refresh design already
validated in `jepa-optimization/lejepa_tiny/train.py --curriculum`. Using
`target_encoder` instead would work too and is arguably more principled
(it's already the slowly-moving, more-stable copy).

## Suggested rollout order

**Use `combined_diagnostics_and_curriculum.patch` if you want both Part I and
Parts III-IV** -- applying `part1_diagnostics.patch` and
`parts3_4_curriculum.patch` one after the other via `patch` does NOT work
since each was built independently against the vanilla file.
The combined patch has both sets of changes pre-merged and is verified to
apply cleanly on its own. Use `parts3_4_curriculum.patch` alone only if you
specifically don't want Part I's VI-gap/co-coercivity logging.