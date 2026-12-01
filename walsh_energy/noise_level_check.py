"""Monte Carlo check of the noise level sigma_0 = 2 sqrt(M) / N (paper Appendix C, "Validation of the noise level").

Two independent uniform sample sets play the roles of real and random samples; the empirical standard
deviation of the baseline-subtracted energy is compared with sigma_0.

Run from the repository root:  python walsh_energy/noise_level_check.py --bits 64 --trials 300
"""
import argparse

import numpy as np


def energies(z, n):
    """Sum of squared weight-1 coefficients, and of weight-1 plus weight-2 coefficients."""
    c1 = z.mean(axis=0, dtype=np.float64)
    c2 = ((z.T @ z) / n)[np.triu_indices(z.shape[1], 1)]
    return (c1 ** 2).sum(), (c1 ** 2).sum() + (c2.astype(np.float64) ** 2).sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, default=64)
    ap.add_argument("--n", type=int, default=200_000)
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    e = {1: [], 2: []}
    for _ in range(a.trials):
        za = (1 - 2 * rng.integers(0, 2, (a.n, a.bits), dtype=np.int8)).astype(np.float32)
        zb = (1 - 2 * rng.integers(0, 2, (a.n, a.bits), dtype=np.int8)).astype(np.float32)
        (a1, a2), (b1, b2) = energies(za, a.n), energies(zb, a.n)
        e[1].append(a1 - b1)
        e[2].append(a2 - b2)
    for w, masks in ((1, a.bits), (2, a.bits + a.bits * (a.bits - 1) // 2)):
        x = np.array(e[w])
        s0 = 2 * np.sqrt(masks) / a.n
        print(f"n = {a.bits}, w <= {w}: sigma_0 = {s0:.3e}, empirical sd = {x.std(ddof=1):.3e} "
              f"(ratio {x.std(ddof=1) / s0:.3f}), max |E| / sigma_0 = {np.abs(x).max() / s0:.2f}")


if __name__ == "__main__":
    main()
