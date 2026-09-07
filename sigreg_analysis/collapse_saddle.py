from __future__ import annotations
import torch


def make_sigreg_buffers(knots: int = 17):
    t = torch.linspace(0, 3, knots, dtype=torch.float64)
    dt = 3 / (knots - 1)
    weights = torch.full((knots,), 2 * dt, dtype=torch.float64)
    weights[[0, -1]] = dt
    phi = torch.exp(-t.square() / 2.0)
    weights = weights * phi
    return t, phi, weights


def sigreg_statistic_fixed_A(proj: torch.Tensor, A: torch.Tensor, t, phi, weights) -> torch.Tensor:
    x_t = (proj @ A).unsqueeze(-1) * t
    err = (x_t.cos().mean(-3) - phi).square() + x_t.sin().mean(-3).square()
    statistic = (err @ weights) * proj.size(-2)
    return statistic.mean()


def closed_form_C(t, phi, weights, batch_size: int) -> float:
    return batch_size * (weights * t.square() * (1 - phi)).sum().item()


def numeric_C_via_autograd(D=16, B=512, num_slices=512, knots=17, seed=0) -> dict:
    torch.manual_seed(seed)
    t, phi, weights = make_sigreg_buffers(knots)
    Z = torch.randn(1, B, D, dtype=torch.float64)
    A = torch.randn(D, num_slices, dtype=torch.float64)
    A = A / A.norm(p=2, dim=0)

    eps = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    s = sigreg_statistic_fixed_A(eps * Z, A, t, phi, weights)
    (d1,) = torch.autograd.grad(s, eps, create_graph=True)
    (d2,) = torch.autograd.grad(d1, eps)

    return {"S0": s.item(), "dS/deps|0": d1.item(), "d2S/deps2|0": d2.item(),
            "C_from_autograd": -0.5 * d2.item()}


def sweep_sigreg_vs_eps(D=16, B=512, num_slices=512, knots=17, seed=0,
                         eps_values=(0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0)):
    torch.manual_seed(seed)
    t, phi, weights = make_sigreg_buffers(knots)
    Z = torch.randn(1, B, D, dtype=torch.float64)
    A = torch.randn(D, num_slices, dtype=torch.float64)
    A = A / A.norm(p=2, dim=0)
    out = []
    with torch.no_grad():
        for e in eps_values:
            s = sigreg_statistic_fixed_A(e * Z, A, t, phi, weights).item()
            out.append((e, s))
    return out


def measure_A_recipe():
    return (
        "On a checkpoint near collapse: take a minibatch, compute proj (V,N,D) "
        "as usual, subtract its own mean over N to get a small residual direction "
        "Z_hat = (proj - proj.mean(1, keepdim=True)); this is literally 'today's "
        "tiny bit of not-yet-collapsed spread'. Then A_hat = inv_loss(proj).item() "
        "/ eps_hat**2 where eps_hat = Z_hat.std().item() -- i.e. read A directly "
        "off inv_loss itself (it IS the variance, so this needs no extra machinery, "
        "just re-deriving eps_hat from the current population's own spread)."
    )


if __name__ == "__main__":
    t, phi, weights = make_sigreg_buffers(17)
    B = 512
    C_closed = closed_form_C(t, phi, weights, batch_size=B)
    print(f"C (closed form, knots=17, B={B}) = {C_closed:.6f}")

    res = numeric_C_via_autograd(D=16, B=B, num_slices=512, knots=17)
    print(f"S(0) [SIGReg at exact collapse] = {res['S0']:.6f}")
    print(f"dS/deps at eps=0                = {res['dS/deps|0']:.2e}  (should be ~0: even function)")
    print(f"d2S/deps2 at eps=0               = {res['d2S/deps2|0']:.6f}  (should be NEGATIVE: local max)")
    print(f"C (from autograd 2nd derivative) = {res['C_from_autograd']:.6f}")
    print(f"agreement closed-form vs autograd: {abs(C_closed - res['C_from_autograd']) / C_closed:.4%} relative diff")

    print()
    print("C scales linearly in batch size B (both derivations agree at each B):")
    for Btest in [64, 128, 256, 512, 1024]:
        c_cf = closed_form_C(t, phi, weights, batch_size=Btest)
        c_ag = numeric_C_via_autograd(D=16, B=Btest, num_slices=512, knots=17)["C_from_autograd"]
        print(f"  B={Btest:5d}  C_closed_form={c_cf:10.2f}  C_autograd={c_ag:10.2f}  ratio={c_ag/c_cf:.4f}")

    print()
    print("SIGReg(eps) sweep (Z, A fixed, D=16, B=512, num_slices=512):")
    for e, s in sweep_sigreg_vs_eps():
        bar = "#" * int(s / 3)
        print(f"  eps={e:4.2f}  SIGReg={s:8.4f}  {bar}")

    print()
    print("Threshold: lam_star = A / (A + C).  Recipe to measure A on a real checkpoint:")
    print(measure_A_recipe())
    for A_guess in [0.001, 0.01, 0.05, 0.1, 0.5, 1.0]:
        lam_star = A_guess / (A_guess + C_closed)
        print(f"  if A ~= {A_guess:<6} -> lam_star = {lam_star:.4f}")
