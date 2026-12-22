"""RMSE vs sample size: plain MC vs scrambled Sobol' (with and without Brownian bridge).

European call: reference is Black-Scholes. Arithmetic Asian call (32 monitoring
dates): no closed form, so the reference is the mean of 32 independent scrambled
Sobol' runs of 2**18 bridge-constructed paths each (SE reported by the script).
"""
from __future__ import annotations

from functools import partial

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.black_scholes import bs_call_price
from src.quasi_monte_carlo import asian_call_payoffs, european_call_payoffs, qmc_price, sobol_normals

P = dict(S0=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2)
M = 32
N_LOGS = [6, 8, 10, 12, 14, 16]
N_REPS = 40


def rmse_curve(payoff_fn, dim: int, ref: float, method: str) -> list[float]:
    """RMSE over ``N_REPS`` independent replications for each sample size."""
    out = []
    for n_log2 in N_LOGS:
        errs = []
        for rep in range(N_REPS):
            if method == "mc":
                Z = np.random.default_rng(10_000 + rep).standard_normal((2**n_log2, dim))
            else:
                Z = sobol_normals(n_log2, dim, seed=rep)
            errs.append(payoff_fn(Z).mean() - ref)
        out.append(float(np.sqrt(np.mean(np.square(errs)))))
    return out


def run(path: str = "images/qmc_rmse.png") -> dict:
    eu = partial(european_call_payoffs, **P)
    ref_eu = bs_call_price(P["S0"], P["K"], P["r"], P["sigma"], P["T"])
    asian = {b: partial(asian_call_payoffs, **P, bridge=b) for b in (False, True)}
    ref_as, ref_se = qmc_price(asian[True], M, 18, n_scrambles=32, seed=999)

    cases = {
        "European call (d=1)": (eu, 1, ref_eu, {"Plain MC": "mc", "Sobol'": "sobol"}),
        f"Asian call (d={M})": (None, M, ref_as, {
            "Plain MC": "mc", "Sobol' (incremental)": "sobol_inc", "Sobol' + Brownian bridge": "sobol_br"}),
    }
    results: dict = {"ref_european": ref_eu, "ref_asian": ref_as, "ref_asian_se": ref_se}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, (title, (fn, dim, ref, methods)) in zip(axes, cases.items()):
        for label, m in methods.items():
            f = fn if fn is not None else asian[m == "sobol_br"]
            ys = rmse_curve(f, dim, ref, "mc" if m == "mc" else "sobol")
            results[(title, label)] = ys
            ax.loglog([2**k for k in N_LOGS], ys, marker="o", label=label)
        n = np.array([2**k for k in N_LOGS], dtype=float)
        base = results[(title, "Plain MC")][0]
        ax.loglog(n, base * np.sqrt(n[0] / n), "k:", lw=1, label=r"$N^{-1/2}$")
        ax.loglog(n, base * (n[0] / n), "k--", lw=1, label=r"$N^{-1}$")
        ax.set_title(title); ax.set_xlabel("Paths N"); ax.set_ylabel("RMSE")
        ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=130)
    return results


if __name__ == "__main__":
    res = run()
    print(f"European reference (Black-Scholes): {res['ref_european']:.6f}")
    print(f"Asian reference (QMC, 32 x 2^18): {res['ref_asian']:.6f} +/- {res['ref_asian_se']:.6f}")
    print("| Case | Method | " + " | ".join(f"N=2^{k}" for k in N_LOGS) + " |")
    print("|---|---|" + "---|" * len(N_LOGS))
    for k, v in res.items():
        if isinstance(k, tuple):
            print(f"| {k[0]} | {k[1]} | " + " | ".join(f"{x:.2e}" for x in v) + " |")
