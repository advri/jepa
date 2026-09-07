from __future__ import annotations
import argparse
import copy
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from encoder import LeJEPANet
from data import TinyImageNetFolder
from sigreg_analysis.collapse_saddle import make_sigreg_buffers, sigreg_statistic_fixed_A


def _curvature(value_fn, dtype=torch.float64):
    s0 = torch.tensor(0.0, dtype=dtype, requires_grad=True)
    v0 = value_fn(s0)
    (d1,) = torch.autograd.grad(v0, s0, create_graph=True)
    (d2,) = torch.autograd.grad(d1, s0)
    return v0.item(), d1.item(), d2.item()


def measure_at_checkpoint(net, frames_batch, knots=17, num_slices=256, seed=0):
    torch.manual_seed(seed)
    net.eval()
    with torch.no_grad():
        _, proj = net(frames_batch)
    proj = proj.detach().double()
    V, N, D = proj.shape
    global_mean = proj.mean(dim=(0, 1), keepdim=True)
    Z_generic = proj - global_mean
    Z_view_consistent = Z_generic.mean(dim=0, keepdim=True).expand_as(Z_generic)

    t, phi, weights = make_sigreg_buffers(knots)
    A_proj = torch.randn(D, num_slices, dtype=torch.float64)
    A_proj = A_proj / A_proj.norm(p=2, dim=0)

    out = {}
    for name, Z in [("generic", Z_generic), ("view_consistent (real, cross-sample-only)", Z_view_consistent)]:
        def inv_fn(s, Z=Z):
            p = global_mean + s * Z
            return (p.mean(0) - p).square().mean()

        def sig_fn(s, Z=Z):
            p = global_mean + s * Z
            return sigreg_statistic_fixed_A(p, A_proj, t, phi, weights)

        inv0, dinv, d2inv = _curvature(inv_fn)
        sig0, dsig, d2sig = _curvature(sig_fn)
        A_hat = d2inv / 2.0
        C_hat = -d2sig / 2.0
        lam_star = A_hat / (A_hat + C_hat) if (A_hat + C_hat) > 0 else float("nan")
        out[name] = dict(inv0=inv0, dinv=dinv, A=A_hat, sig0=sig0, dsig=dsig, C=C_hat, lam_star=lam_star)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, required=True, help="TinyImageNet-200 root")
    p.add_argument("--train_steps", type=int, default=0, help="0 = random init only")
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--V", type=int, default=4)
    p.add_argument("--embed_dim", type=int, default=384)
    p.add_argument("--proj_dim", type=int, default=64)
    p.add_argument("--backbone", type=str, default="vit_small_patch8_224")
    p.add_argument("--lamb_used", type=float, default=0.05)
    args = p.parse_args()

    ds = TinyImageNetFolder(args.data_root, "train", V=args.V, img_size=64)
    net = LeJEPANet(img_size=64, embed_dim=args.embed_dim, proj_dim=args.proj_dim, backbone=args.backbone)

    from torch.utils.data import DataLoader
    loader = DataLoader(ds, batch_size=args.bs, shuffle=True, drop_last=True)

    checkpoints = {"random init (step 0)": copy.deepcopy(net)}
    if args.train_steps > 0:
        from sigreg import SIGReg
        sigreg = SIGReg(knots=17, num_slices=256)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=5e-2)
        it = iter(loader)
        for step in range(args.train_steps):
            try:
                vs, y = next(it)
            except StopIteration:
                it = iter(loader); vs, y = next(it)
            _, proj = net(vs)
            inv = (proj.mean(0) - proj).square().mean()
            sig = sigreg(proj)
            loss = args.lamb_used * sig + (1 - args.lamb_used) * inv
            opt.zero_grad(); loss.backward(); opt.step()
        checkpoints[f"trained ({args.train_steps} steps)"] = net

    vs, y = next(iter(loader))

    for name, model in checkpoints.items():
        res = measure_at_checkpoint(model, vs, seed=0)
        print(f"\n=== checkpoint: {name} ===")
        for dirname, r in res.items():
            print(f"  direction: {dirname}")
            print(f"    inv(0)={r['inv0']:.3e}  d(inv)/ds|0={r['dinv']:.2e} (~0 expected)  A={r['A']:.4f}")
            print(f"    sig(0)={r['sig0']:.3e}  d(sig)/ds|0={r['dsig']:.2e} (~0 expected)  C={r['C']:.4f}")
            print(f"    lambda* = A/(A+C) = {r['lam_star']:.6f}   "
                  f"(actually used lambda={args.lamb_used} -> "
                  f"{'ESCAPES (lambda > lambda*)' if args.lamb_used > r['lam_star'] else 'TRAPPED (lambda < lambda*)'})")


if __name__ == "__main__":
    main()
