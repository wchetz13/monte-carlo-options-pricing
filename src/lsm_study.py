"""Longstaff-Schwartz study: accuracy vs the CRR tree and bias vs exercise dates.

Run with ``python -m src.lsm_study``; writes ``images/lsm_exercise_dates.png``.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.black_scholes import bs_call_price
from src.lsm import crr_american_price, lsm_american_price

K, R, SIGMA = 40.0, 0.06, 0.20


def table(n_sims: int = 100_000) -> list[tuple]:
    """American put: LSM (plain and with European control variate) vs CRR."""
    rows = []
    for S0 in (36.0, 40.0, 44.0):
        for T in (1.0, 2.0):
            ref = crr_american_price(S0, K, T, R, SIGMA, "put", 2000)
            kw = dict(n_sims=n_sims, n_steps=int(50 * T), seed=1)
            p0, s0 = lsm_american_price(S0, K, T, R, SIGMA, control_variate=False, **kw)
            p1, s1 = lsm_american_price(S0, K, T, R, SIGMA, control_variate=True, **kw)
            rows.append((S0, T, ref, p0, s0, p1, s1))
    return rows


def exercise_date_bias(dates=(2, 4, 8, 16, 32, 64), n_sims: int = 200_000):
    """Bermudan LSM price as the number of exercise dates grows (S0=K=40, T=1)."""
    ref = crr_american_price(40.0, K, 1.0, R, SIGMA, "put", 2000)
    out = []
    for n in dates:
        p, se = lsm_american_price(40.0, K, 1.0, R, SIGMA, n_sims=n_sims,
                                   n_steps=n, seed=7)
        out.append((n, p, se))
    return ref, out


if __name__ == "__main__":
    print("S0   T   CRR      LSM      SE      LSM+CV   SE")
    for S0, T, ref, p0, s0, p1, s1 in table():
        print(f"{S0:.0f}  {T:.0f}  {ref:.4f}  {p0:.4f}  {s0:.4f}  {p1:.4f}  {s1:.4f}")
    ref, out = exercise_date_bias()
    print("\nexercise dates:")
    for n, p, se in out:
        print(f"{n:3d}  {p:.4f} +/- {se:.4f}  (CRR American {ref:.4f})")
    # No-dividend American call equals the European call: early exercise never pays.
    pc, sc = lsm_american_price(40, 40, 1, R, SIGMA, "call", n_sims=100_000, seed=3)
    print(f"\nAmerican call LSM {pc:.4f} +/- {sc:.4f} vs BS {bs_call_price(40, 40, R, SIGMA, 1):.4f}")
    fig, ax = plt.subplots(figsize=(6, 4))
    ns = [o[0] for o in out]
    ax.errorbar(ns, [o[1] for o in out], yerr=[1.96 * o[2] for o in out], marker="o",
                capsize=3, label="LSM (95% CI)")
    ax.axhline(ref, color="k", ls="--", label="CRR American (2000 steps)")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("exercise dates")
    ax.set_ylabel("put price")
    ax.set_title("Bermudan LSM converges up to the American price")
    ax.legend()
    fig.tight_layout()
    fig.savefig("images/lsm_exercise_dates.png", dpi=140)
