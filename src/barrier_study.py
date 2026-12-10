"""Discrete-monitoring bias of down-and-out call Monte Carlo vs time steps.

Run: ``python -m src.barrier_study``
"""
from __future__ import annotations

import matplotlib.pyplot as plt

from src.barrier import down_and_out_call, mc_down_and_out_call

PARAMS = dict(S0=100.0, K=100.0, H=90.0, T=1.0, r=0.05, sigma=0.25)
STEPS = [4, 8, 16, 32, 64, 128, 256]


def main() -> None:
    exact = down_and_out_call(**PARAMS)
    print(f"Closed form (continuous monitoring): {exact:.4f}")
    print(f"{'steps':>6} {'naive':>9} {'naive SE':>9} {'bridge':>9} {'bridge SE':>10}")
    naive, bridged = [], []
    for n in STEPS:
        pn, sn = mc_down_and_out_call(**PARAMS, n_steps=n, n_paths=200_000, bridge=False)
        pb, sb = mc_down_and_out_call(**PARAMS, n_steps=n, n_paths=200_000, bridge=True)
        naive.append(pn)
        bridged.append(pb)
        print(f"{n:>6} {pn:>9.4f} {sn:>9.4f} {pb:>9.4f} {sb:>10.4f}")
    plt.figure(figsize=(8, 5))
    plt.plot(STEPS, naive, "o-", label="Naive discrete monitoring")
    plt.plot(STEPS, bridged, "s-", label="Brownian-bridge correction")
    plt.axhline(exact, ls="--", color="k", label="Closed form (continuous)")
    plt.xscale("log", base=2)
    plt.xlabel("Monitoring dates")
    plt.ylabel("Down-and-out call price")
    plt.title("Barrier option: monitoring bias")
    plt.legend()
    plt.tight_layout()
    plt.savefig("images/barrier_monitoring_bias.png", dpi=150)


if __name__ == "__main__":
    main()
