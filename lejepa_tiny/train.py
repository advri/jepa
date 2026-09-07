from __future__ import annotations
import argparse
import copy
import csv
import os
import sys
import time
import statistics

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from encoder import LeJEPANet
from sigreg import SIGReg, sigreg_per_sample_typicality
from data import TinyImageNetFolder

from diagnostics.vi_diagnostics import restricted_gap, CoCoercivityTracker
from diagnostics.richness import effective_rank, RichnessOracle
from diagnostics.curriculum import greedy_select
from diagnostics.knn_eval import knn_accuracy
from checkpoint import save_checkpoint, load_checkpoint

try:
    import wandb
    _HAS_WANDB = True
except ImportError:
    _HAS_WANDB = False


class CSVLogger:

    def __init__(self, path: str):
        self.path = path
        self._fh = open(path, "w", newline="")
        self._writer = None

    def log(self, row: dict):
        if self._writer is None:
            self._writer = csv.DictWriter(self._fh, fieldnames=list(row.keys()))
            self._writer.writeheader()
        self._writer.writerow(row)
        self._fh.flush()

    def finish(self):
        self._fh.close()


def make_logger(use_wandb: bool, project: str, config: dict, csv_path: str):
    if use_wandb and _HAS_WANDB:
        try:
            return wandb.init(project=project, config=config, mode="offline")
        except Exception as e:
            print(f"[warn] wandb.init failed ({e}); falling back to CSV logger at {csv_path}")
    return CSVLogger(csv_path)


def build_argparser():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, required=True,
                    help="TinyImageNet-200 root (standard Stanford CS231n layout). "
                         "See cloud_setup.sh / jepa_optimization_colab.ipynb for the download step.")
    p.add_argument("--img_size", type=int, default=64)
    p.add_argument("--embed_dim", type=int, default=384)
    p.add_argument("--proj_dim", type=int, default=64)
    p.add_argument("--backbone", type=str, default="vit_small_patch8_224",
                    help="any timm model name (the official recipe sweeps many; "
                         "vit_small_patch8_224 is used in le-wm/scripts/launch_inet10.py)")
    p.add_argument("--V", type=int, default=4, help="views per image")
    p.add_argument("--lamb", type=float, default=0.05, help="SIGReg weight; lejepa_loss = lamb*sigreg + (1-lamb)*inv")
    p.add_argument("--bs", type=int, default=128, help="the number of images actually trained on per step")
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--epochs", type=int, default=None, help="if set, trains by epoch over the dataset")
    p.add_argument("--steps", type=int, default=None, help="alternative to --epochs for a fixed step count")
    p.add_argument("--eval_every", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--wandb", action="store_true", default=False)
    p.add_argument("--out", type=str, default="./run_log.csv")
    p.add_argument("--num_workers", type=int, default=8, help="DataLoader workers; lower this on small/CPU instances")
    p.add_argument("--curriculum", action="store_true", default=False,
                    help="score an oversampled super-batch by reducible-surprise + richness and "
                         "greedily select --bs of it, instead of training on a uniform --bs sample")
    p.add_argument("--oversample_k", type=int, default=4, help="super-batch size = oversample_k * bs")
    p.add_argument("--alpha", type=float, default=1.0, help="reducible-surprise weight in the acquisition score")
    p.add_argument("--beta", type=float, default=1.0, help="richness weight (or its starting value if annealed)")
    p.add_argument("--beta_end", type=float, default=None,
                    help="if set, anneal richness weight from --beta to --beta_end over training "
                         "(per the theory doc's premature-isotropy caveat: start low for broad "
                         "coverage, increase for fine polishing later). Default None = constant --beta.")
    p.add_argument("--beta_schedule", type=str, default="linear", choices=["linear", "cosine"])
    p.add_argument("--ref_refresh_every", type=int, default=50,
                   help="steps between refreshing the reference (irreducible-loss) model from the live net")
    p.add_argument("--richness_forgetting", type=float, default=0.98)
    p.add_argument("--quiet", action="store_true", default=False)
    p.add_argument("--ckpt_dir", type=str, default=None,
                    help="if set, saves latest.pt (+ best.pt by eval acc) here every --save_every steps")
    p.add_argument("--save_every", type=int, default=200)
    p.add_argument("--resume", type=str, default=None, help="path to a checkpoint to resume from")
    p.add_argument("--knn_k", type=int, default=20)
    p.add_argument("--nan_patience", type=int, default=20,
                    help="abort after this many consecutive non-finite losses (protects cloud compute budget)")
    return p


def per_sample_inv(proj: torch.Tensor) -> torch.Tensor:
    return (proj.mean(0) - proj).square().mean(dim=(0, 2))


def current_beta(args, step: int, total_steps: int) -> float:
    if args.beta_end is None:
        return args.beta
    progress = min(1.0, step / max(1, total_steps - 1))
    if args.beta_schedule == "cosine":
        progress = 0.5 * (1 - torch.cos(torch.tensor(progress * 3.141592653589793)).item())
    return args.beta + (args.beta_end - args.beta) * progress


def run(args, log_prefix: str = "") -> dict:
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert args.epochs is not None or args.steps is not None, "set --epochs or --steps"
    loader_bs = args.oversample_k * args.bs if args.curriculum else args.bs

    train_ds = TinyImageNetFolder(args.data_root, "train", V=args.V, img_size=args.img_size)
    test_ds = TinyImageNetFolder(args.data_root, "val", V=1, img_size=args.img_size)
    n_classes = len(train_ds.classes)

    train_loader = DataLoader(train_ds, batch_size=loader_bs, shuffle=True, drop_last=True,
                               num_workers=args.num_workers, pin_memory=(device == "cuda"),
                               persistent_workers=(args.num_workers > 0))
    test_loader = DataLoader(test_ds, batch_size=256, num_workers=max(1, args.num_workers // 2),
                              pin_memory=(device == "cuda"))

    net = LeJEPANet(img_size=args.img_size, embed_dim=args.embed_dim,
                     proj_dim=args.proj_dim, backbone=args.backbone).to(device)
    probe = nn.Sequential(nn.LayerNorm(args.embed_dim), nn.Linear(args.embed_dim, n_classes)).to(device)
    sigreg = SIGReg(knots=17, num_slices=256).to(device)

    reference_net = None
    richness_oracle = None
    if args.curriculum:
        reference_net = copy.deepcopy(net).eval()
        for p in reference_net.parameters():
            p.requires_grad_(False)
        richness_oracle = RichnessOracle(dim=args.proj_dim, ridge=1.0, forgetting=args.richness_forgetting)

    total_steps = args.steps if args.epochs is None else args.epochs * len(train_loader)
    warmup_steps = max(1, total_steps // 20)
    opt = torch.optim.AdamW([
        {"params": net.parameters(), "lr": args.lr, "weight_decay": 5e-2},
        {"params": probe.parameters(), "lr": 1e-3, "weight_decay": 1e-7},
    ])
    s1 = LinearLR(opt, start_factor=0.05, total_iters=warmup_steps)
    s2 = CosineAnnealingLR(opt, T_max=max(1, total_steps - warmup_steps), eta_min=1e-4)
    scheduler = SequentialLR(opt, schedulers=[s1, s2], milestones=[warmup_steps])

    start_step, best_acc = 0, -1.0
    if args.resume is not None:
        state = load_checkpoint(args.resume, net=net, probe=probe, opt=opt, scheduler=scheduler,
                                 reference_net=reference_net, richness_oracle=richness_oracle,
                                 map_location=device)
        start_step, best_acc = state["step"], state["best_acc"]
        if not args.quiet:
            print(f"[resume] loaded {args.resume} at step {start_step} (best_acc so far: {best_acc:.4f})")

    logger = make_logger(args.wandb, "lejepa-tiny", vars(args), args.out)
    coco = CoCoercivityTracker()
    epoch_log = []

    def evaluate():
        net.eval(), probe.eval()
        correct, total = 0, 0
        embs, labels = [], []
        with torch.no_grad():
            for vs, y in test_loader:
                vs, y = vs.to(device), y.to(device)
                emb, _ = net(vs)
                emb = emb[:, 0]
                correct += (probe(emb).argmax(1) == y).sum().item()
                total += y.numel()
                embs.append(emb)
                labels.append(y)
        all_emb = torch.cat(embs, dim=0)
        all_labels = torch.cat(labels, dim=0)
        erank = effective_rank(all_emb)

        perm = torch.randperm(all_emb.shape[0])
        all_emb_shuf, all_labels_shuf = all_emb[perm], all_labels[perm]
        n_bank = max(1, int(0.7 * all_emb_shuf.shape[0]))
        if all_emb_shuf.shape[0] - n_bank > 0:
            knn_acc = knn_accuracy(all_emb_shuf[:n_bank], all_labels_shuf[:n_bank],
                                    all_emb_shuf[n_bank:], all_labels_shuf[n_bank:],
                                    num_classes=n_classes, k=args.knn_k)
        else:
            knn_acc = float("nan")
        net.train(), probe.train()
        return correct / total, erank, knn_acc

    step = start_step
    t_start = time.time()
    data_iter = iter(train_loader)
    running = {"inv": [], "sigreg": []}
    n_scored_only = 0
    consecutive_nans = 0

    while step < total_steps:
        try:
            vs, y = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            vs, y = next(data_iter)
        vs, y = vs.to(device), y.to(device)

        if args.curriculum:
            with torch.no_grad():
                _, proj_all = net(vs)
                raw_inv_all = per_sample_inv(proj_all)
                _, ref_proj_all = reference_net(vs)
                ref_inv_all = per_sample_inv(ref_proj_all)
                reducible = raw_inv_all - ref_inv_all
                z_candidates = proj_all.mean(0)

            beta_now = current_beta(args, step, total_steps)
            selected = greedy_select(z_candidates, reducible, richness_oracle,
                                      n_b=args.bs, alpha=args.alpha, beta=beta_now)
            n_scored_only += vs.shape[0] - args.bs
            sel = torch.tensor(selected, dtype=torch.long, device=device)
            vs_sel, y_sel = vs[sel], y[sel]
            richness_oracle.update_batch(z_candidates[sel].detach())

            if step > 0 and step % args.ref_refresh_every == 0:
                reference_net.load_state_dict(net.state_dict())
        else:
            vs_sel, y_sel = vs, y

        emb, proj = net(vs_sel)
        inv_loss = (proj.mean(0) - proj).square().mean()
        sigreg_loss = sigreg(proj)
        lejepa_loss = args.lamb * sigreg_loss + (1 - args.lamb) * inv_loss

        y_rep = y_sel.repeat_interleave(args.V)
        yhat = probe(emb.reshape(-1, emb.size(-1)).detach())
        probe_loss = F.cross_entropy(yhat, y_rep)
        loss = lejepa_loss + probe_loss

        if not torch.isfinite(loss):
            consecutive_nans += 1
            print(f"[warn] non-finite loss at step {step} (inv={inv_loss.item()}, sigreg={sigreg_loss.item()}) "
                  f"-- skipping this step ({consecutive_nans}/{args.nan_patience} consecutive)")
            opt.zero_grad()
            if consecutive_nans >= args.nan_patience:
                raise RuntimeError(
                    f"aborting after {consecutive_nans} consecutive non-finite losses -- "
                    f"training has diverged (check --lr, --lamb, or a data issue) rather than "
                    f"silently burning cloud compute on a broken run."
                )
            step += 1
            continue
        consecutive_nans = 0

        opt.zero_grad()
        loss.backward()
        gap, gnorm = restricted_gap(net.parameters(), radius=1.0)
        beta_hat = coco.update(net.parameters())
        opt.step()
        scheduler.step()

        running["inv"].append(inv_loss.item())
        running["sigreg"].append(sigreg_loss.item())

        log_row = {
            "step": step, f"{log_prefix}train/inv": inv_loss.item(), f"{log_prefix}train/sigreg": sigreg_loss.item(),
            f"{log_prefix}train/lejepa": lejepa_loss.item(), f"{log_prefix}train/probe": probe_loss.item(),
            f"{log_prefix}diag/grad_norm": gnorm, f"{log_prefix}diag/vi_gap_r1": gap,
            f"{log_prefix}diag/beta_hat": beta_hat if beta_hat is not None else float("nan"),
        }
        if args.curriculum:
            log_row[f"{log_prefix}curriculum/beta"] = beta_now

        if step % args.eval_every == 0 or step == total_steps - 1:
            acc, erank, knn_acc = evaluate()
            with torch.no_grad():
                typicality = sigreg_per_sample_typicality(sigreg, proj)
            log_row.update({
                f"{log_prefix}eval/acc": acc, f"{log_prefix}eval/erank": erank,
                f"{log_prefix}eval/knn_acc": knn_acc,
                f"{log_prefix}eval/typicality_mean": typicality.mean().item(),
                f"{log_prefix}eval/typicality_p95": typicality.quantile(0.95).item(),
            })
            epoch_log.append({"step": step, "acc": acc, "erank": erank, "knn_acc": knn_acc,
                               "inv": statistics.mean(running["inv"][-args.eval_every:] or [float("nan")]),
                               "sigreg": statistics.mean(running["sigreg"][-args.eval_every:] or [float("nan")])})
            if not args.quiet:
                print(f"[{log_prefix or ('curriculum' if args.curriculum else 'uniform')}] "
                      f"step {step:5d} | inv {inv_loss.item():.4f} sigreg {sigreg_loss.item():.4f} "
                      f"| probe_acc {acc:.3f} knn_acc {knn_acc:.3f} erank {erank:.2f} | grad_norm {gnorm:.3f} "
                      f"| typicality mean {typicality.mean().item():.3f} p95 {typicality.quantile(0.95).item():.3f}")

            if args.ckpt_dir is not None:
                is_best = acc > best_acc
                best_acc = max(acc, best_acc)
                save_checkpoint(os.path.join(args.ckpt_dir, "latest.pt"), net=net, probe=probe, opt=opt,
                                 scheduler=scheduler, step=step + 1, best_acc=best_acc, args=args,
                                 reference_net=reference_net, richness_oracle=richness_oracle)
                if is_best:
                    save_checkpoint(os.path.join(args.ckpt_dir, "best.pt"), net=net, probe=probe, opt=opt,
                                     scheduler=scheduler, step=step + 1, best_acc=best_acc, args=args,
                                     reference_net=reference_net, richness_oracle=richness_oracle)

        elif args.ckpt_dir is not None and step > 0 and step % args.save_every == 0:
            save_checkpoint(os.path.join(args.ckpt_dir, "latest.pt"), net=net, probe=probe, opt=opt,
                             scheduler=scheduler, step=step + 1, best_acc=best_acc, args=args,
                             reference_net=reference_net, richness_oracle=richness_oracle)

        logger.log(log_row)
        step += 1

    if hasattr(logger, "finish"):
        logger.finish()
    dt = time.time() - t_start

    def _corr(a, b):
        n = len(a)
        if n < 3:
            return float("nan")
        ma, mb = sum(a) / n, sum(b) / n
        cov = sum((x - ma) * (y - mb) for x, y in zip(a, b))
        va = sum((x - ma) ** 2 for x in a) ** 0.5
        vb = sum((y - mb) ** 2 for y in b) ** 0.5
        return cov / (va * vb + 1e-12)

    accs = [r["acc"] for r in epoch_log]
    invs = [r["inv"] for r in epoch_log]
    sigs = [r["sigreg"] for r in epoch_log]

    return {
        "epoch_log": epoch_log,
        "final_acc": accs[-1] if accs else float("nan"),
        "final_knn_acc": epoch_log[-1]["knn_acc"] if epoch_log else float("nan"),
        "final_erank": epoch_log[-1]["erank"] if epoch_log else float("nan"),
        "corr_inv_acc": _corr(invs, accs),
        "corr_sigreg_acc": _corr(sigs, accs),
        "elapsed_sec": dt,
        "steps": step,
        "n_scored_only": n_scored_only,
    }


def main():
    args = build_argparser().parse_args()
    result = run(args)
    print(f"\ndone: {result['steps']} steps in {result['elapsed_sec']:.1f}s "
          f"({result['elapsed_sec']/result['steps']*1000:.1f} ms/step)"
          + (f", {result['n_scored_only']} extra scored-only candidates (curriculum overhead)"
             if args.curriculum else ""))
    print(f"final probe acc          = {result['final_acc']:.4f}")
    print(f"final k-NN acc           = {result['final_knn_acc']:.4f}")
    print(f"corr(inv_loss, acc)      = {result['corr_inv_acc']: .3f}  (expect strongly negative)")
    print(f"corr(sigreg_loss, acc)   = {result['corr_sigreg_acc']: .3f}  (weaker / flatter once sigreg plateaus early)")


if __name__ == "__main__":
    main()
