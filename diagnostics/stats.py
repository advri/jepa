from __future__ import annotations
import math
import statistics


def paired_stats(a, b):
    diffs = [y - x for x, y in zip(a, b)]
    n = len(diffs)
    mean_diff = sum(diffs) / n
    sd = statistics.stdev(diffs) if n > 1 else float("nan")
    se = sd / math.sqrt(n) if n > 1 else float("nan")
    t_stat = mean_diff / se if se and se > 0 else float("nan")
    p_value = _t_test_pvalue(t_stat, n - 1) if n > 1 and se > 0 else float("nan")
    cohens_d = mean_diff / sd if sd and sd > 0 else float("nan")
    return {"mean_diff": mean_diff, "sd_diff": sd, "t_stat": t_stat, "p_value": p_value,
            "cohens_d": cohens_d, "n": n, "diffs": diffs}


def _t_test_pvalue(t: float, df: int) -> float:
    x = df / (df + t * t)
    return _betai(df / 2.0, 0.5, x)


def _betai(a, b, x):
    if x <= 0:
        return 1.0
    if x >= 1:
        return 0.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x))
    if x < (a + 1) / (a + b + 2):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1 - x) / b


def _betacf(a, b, x, max_iter=200, eps=3e-9):
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, max_iter):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h
