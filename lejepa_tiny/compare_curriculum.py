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
    args = p.parse_args()
    args.quiet = True

    uniform_accs, uniform_eranks = [], []
    curriculum_accs, curriculum_eranks = [], []
    total_scored_only = 0

    for seed in args.seeds:
        args_u = copy.deepcopy(args)
        args_u.seed, args_u.curriculum = seed, False
        res_u = run(args_u, log_prefix="uniform/")
        uniform_accs.append(res_u["final_acc"])
        uniform_eranks.append(res_u["final_erank"])

        args_c = copy.deepcopy(args)
        args_c.seed, args_c.curriculum = seed, True
        res_c = run(args_c, log_prefix="curriculum/")
        curriculum_accs.append(res_c["final_acc"])
        curriculum_eranks.append(res_c["final_erank"])
        total_scored_only += res_c["n_scored_only"]

        print(f"seed {seed}: uniform acc={res_u['final_acc']:.4f} erank={res_u['final_erank']:.2f}"
              f"  |  curriculum acc={res_c['final_acc']:.4f} erank={res_c['final_erank']:.2f}"
              f"  (+{res_c['n_scored_only']} scored-only candidates this seed)")

    print("\n=== paired comparison (curriculum - uniform), Sec 4.3 protocol ===")
    for name, a, b in [("probe accuracy", uniform_accs, curriculum_accs),
                        ("effective rank", uniform_eranks, curriculum_eranks)]:
        s = paired_stats(a, b)
        print(f"{name}: mean_diff={s['mean_diff']:+.4f}  sd={s['sd_diff']:.4f}  "
              f"t={s['t_stat']:.3f}  p={s['p_value']:.3f}  cohens_d={s['cohens_d']:.3f}  n={s['n']}")

    print(f"\ncurriculum's extra forward-only scoring compute this whole comparison: "
          f"{total_scored_only} candidate images (gradient-step count was IDENTICAL between conditions)")
    print("NOTE: n =", len(args.seeds), "seeds, ", args.steps, "steps each -- far below the >=5 seeds / "
          "many-epoch scale the Sec 4.3 protocol calls for. Read p-values accordingly.")


if __name__ == "__main__":
    main()
