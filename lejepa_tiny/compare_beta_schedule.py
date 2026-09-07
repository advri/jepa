from __future__ import annotations
import copy
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train import build_argparser, run
from diagnostics.stats import paired_stats


def main():
    p = build_argparser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--beta_const", type=float, default=1.0)
    p.add_argument("--beta_start", type=float, default=0.2)
    p.add_argument("--beta_anneal_end", type=float, default=2.0)
    args = p.parse_args()
    args.quiet = True
    args.curriculum = True

    const_accs, const_eranks = [], []
    anneal_accs, anneal_eranks = [], []

    for seed in args.seeds:
        args_const = copy.deepcopy(args)
        args_const.seed, args_const.beta, args_const.beta_end = seed, args.beta_const, None
        res_const = run(args_const, log_prefix="const/")
        const_accs.append(res_const["final_acc"])
        const_eranks.append(res_const["final_erank"])

        args_anneal = copy.deepcopy(args)
        args_anneal.seed, args_anneal.beta, args_anneal.beta_end = seed, args.beta_start, args.beta_anneal_end
        res_anneal = run(args_anneal, log_prefix="anneal/")
        anneal_accs.append(res_anneal["final_acc"])
        anneal_eranks.append(res_anneal["final_erank"])

        print(f"seed {seed}: const(beta={args.beta_const}) acc={res_const['final_acc']:.4f} "
              f"erank={res_const['final_erank']:.2f}  |  "
              f"annealed({args.beta_start}->{args.beta_anneal_end}) acc={res_anneal['final_acc']:.4f} "
              f"erank={res_anneal['final_erank']:.2f}")

    print("\n=== paired comparison (annealed - constant) ===")
    for name, a, b in [("probe accuracy", const_accs, anneal_accs),
                        ("effective rank", const_eranks, anneal_eranks)]:
        s = paired_stats(a, b)
        print(f"{name}: mean_diff={s['mean_diff']:+.4f}  sd={s['sd_diff']:.4f}  "
              f"t={s['t_stat']:.3f}  p={s['p_value']:.3f}  cohens_d={s['cohens_d']:.3f}  n={s['n']}")
    print(f"\nNOTE: n = {len(args.seeds)} seeds, {args.steps} steps each -- same small-scale caveat "
          "as compare_curriculum.py. Read p-values accordingly.")


if __name__ == "__main__":
    main()
