from __future__ import annotations
import math
import random
from dataclasses import dataclass


@dataclass
class PowerLawFit:
    log_a: float
    p: float
    p_se: float
    r_squared: float
    n: int

    def p_confidence_interval(self, z: float = 1.96) -> tuple[float, float]:
        return (self.p - z * self.p_se, self.p + z * self.p_se)

    def rejects_exponent(self, p0: float = 0.5, z: float = 1.96) -> bool:
        lo, hi = self.p_confidence_interval(z)
        return not (lo <= p0 <= hi)


def fit_power_law(R_pre: list[float], regret: list[float]) -> PowerLawFit:
    n = len(R_pre)
    assert n == len(regret) and n >= 3, "need >=3 independent conditions to fit a slope with any confidence"
    x = [math.log(r) for r in R_pre]
    y = [math.log(r) for r in regret]
    xbar, ybar = sum(x) / n, sum(y) / n
    sxx = sum((xi - xbar) ** 2 for xi in x)
    sxy = sum((xi - xbar) * (yi - ybar) for xi, yi in zip(x, y))
    p = sxy / sxx
    log_a = ybar - p * xbar
    resid = [yi - (log_a + p * xi) for xi, yi in zip(x, y)]
    ss_res = sum(r ** 2 for r in resid)
    ss_tot = sum((yi - ybar) ** 2 for yi in y)
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    dof = n - 2
    sigma2 = ss_res / dof if dof > 0 else float("nan")
    p_se = math.sqrt(sigma2 / sxx) if dof > 0 and sxx > 0 else float("nan")
    return PowerLawFit(log_a=log_a, p=p, p_se=p_se, r_squared=r_squared, n=n)


def spearman(a: list[float], b: list[float]) -> float:
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for rank_i, i in enumerate(order):
            r[i] = rank_i
        return r
    ra, rb = rank(a), rank(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra) ** 0.5
    vb = sum((y - mb) ** 2 for y in rb) ** 0.5
    return cov / (va * vb + 1e-12)


def _simulate_single_trajectory(n_checkpoints=9, true_exponent=0.5, seed=0):
    rng = random.Random(seed)
    R_pre = [0.6 * (0.7 ** i) + 0.02 * rng.random() for i in range(n_checkpoints)]
    WRONG_exponent = 1.0
    c0 = 30.0
    regret = [c0 * (r ** WRONG_exponent) + 3 * rng.random() for r in R_pre]
    return R_pre, regret


def _simulate_independent_conditions(n_conditions=9, true_exponent=0.5, c0=30.0, seed=0):
    rng = random.Random(seed)
    R_pre = [rng.uniform(0.02, 0.6) for _ in range(n_conditions)]
    regret = [c0 * (r ** true_exponent) * (1 + 0.15 * (rng.random() - 0.5)) for r in R_pre]
    return R_pre, regret


def demonstrate():
    print("=" * 78)
    print("DEMO 1: nine checkpoints from a SINGLE trajectory, TRUE relationship is")
    print("LINEAR (exponent=1.0), not the bound's claimed sqrt (exponent=0.5).")
    print("=" * 78)
    R_pre, regret = _simulate_single_trajectory()
    rho = spearman(R_pre, regret)
    print(f"Spearman(R_pre, regret) = {rho:.3f}  <- this alone LOOKS like strong")
    print("  confirmation (matches the magnitude reported in the pre-defense doc),")
    print("  but the data were generated with exponent=1.0, not 0.5. Spearman only")
    print("  sees that both quantities move together over the trajectory -- it")
    print("  cannot tell a true sqrt bound from a false linear one here.")
    fit = fit_power_law(R_pre, regret)
    lo, hi = fit.p_confidence_interval()
    print(f"  (for reference, fitting a power law to these same 9 points anyway: "
          f"p={fit.p:.2f}, 95% CI=({lo:.2f},{hi:.2f}), R^2={fit.r_squared:.3f}")
    print("  -- note the CI is misleadingly narrow too, because n=9 points along one")
    print("  smooth curve are not 9 independent pieces of evidence about the exponent.)")

    print()
    print("=" * 78)
    print("DEMO 2: nine INDEPENDENT conditions (different runs/subsets/architectures),")
    print("TRUE relationship really is sqrt (exponent=0.5).")
    print("=" * 78)
    R_pre2, regret2 = _simulate_independent_conditions()
    rho2 = spearman(R_pre2, regret2)
    fit2 = fit_power_law(R_pre2, regret2)
    lo2, hi2 = fit2.p_confidence_interval()
    print(f"Spearman(R_pre, regret) = {rho2:.3f}")
    print(f"Power-law fit: p={fit2.p:.3f}, 95% CI=({lo2:.3f},{hi2:.3f}), R^2={fit2.r_squared:.3f}")
    print(f"Does the data reject the bound's claimed exponent (p0=0.5)? "
          f"{fit2.rejects_exponent(0.5)}  <- this is now an actual test of the SPECIFIC")
    print("  functional form, not just 'do these two things move together'.")

    print()
    print("=" * 78)
    print("DEMO 3: same WRONG linear relationship as Demo 1, but now measured across")
    print("independent conditions instead of one trajectory -- does the cross-condition")
    print("test correctly catch that p0=0.5 is wrong here?")
    print("=" * 78)
    rng = random.Random(1)
    R_pre3 = [rng.uniform(0.02, 0.6) for _ in range(9)]
    regret3 = [30.0 * r + 3 * (rng.random() - 0.5) for r in R_pre3]   # truly linear, independent conditions
    rho3 = spearman(R_pre3, regret3)
    fit3 = fit_power_law(R_pre3, regret3)
    lo3, hi3 = fit3.p_confidence_interval()
    print(f"Spearman(R_pre, regret) = {rho3:.3f}")
    print(f"Power-law fit: p={fit3.p:.3f}, 95% CI=({lo3:.3f},{hi3:.3f})")
    print(f"Does the data reject the bound's claimed exponent (p0=0.5)? "
          f"{fit3.rejects_exponent(0.5)}  <- should be True: this correctly catches")
    print("  the wrong exponent, which Demo 1's within-trajectory version could not.")


if __name__ == "__main__":
    demonstrate()
