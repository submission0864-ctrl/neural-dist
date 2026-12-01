"""Other mask families (paper Appendix C, "Other masks"), first order.

  w=3 diag : all C(n,3) weight-3 masks on the ciphertext difference
  pair<=2  : all masks of weight <= 2 on the ciphertext pair (C0, C1), 2n + C(2n,2) masks
Each family is compared with its own noise level 10 * 2 sqrt(M) / N.

Run from the repository root:  python walsh_energy/other_masks.py --cipher craft
"""
import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ciphers import CIPHERS  # noqa: E402
from ciphers.common import random_words  # noqa: E402
from walsh_energy import CHUNK, ROUNDS, noise_level, pm1_bits  # noqa: E402


class Sums:
    """Running parity sums of weight 1, 2 and (optionally) 3."""

    def __init__(self, m, w3=False):
        self.n, self.s1, self.s2 = 0, np.zeros(m), np.zeros((m, m))
        self.s3 = np.zeros((m, m, m)) if w3 else None

    def add(self, z):
        self.n += len(z)
        self.s1 += z.sum(axis=0, dtype=np.float64)
        self.s2 += (z.T @ z).astype(np.float64)
        if self.s3 is not None:
            for i in range(z.shape[1]):
                self.s3[i] += ((z * z[:, i:i + 1]).T @ z).astype(np.float64)

    def energy_w2(self):
        m = len(self.s1)
        return float(((self.s1 / self.n) ** 2).sum() + (((self.s2 / self.n)[np.triu_indices(m, 1)]) ** 2).sum())

    def energy_w3(self):
        m = len(self.s1)
        i, j, k = np.array([(a, b, c) for a in range(m) for b in range(a + 1, m) for c in range(b + 1, m)]).T
        return float(((self.s3[i, j, k] / self.n) ** 2).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cipher", choices=list(CIPHERS), required=True)
    ap.add_argument("--n", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    c, rng = CIPHERS[a.cipher], np.random.default_rng(a.seed)
    bits, d = c.BLOCK_BITS, np.uint64(c.DIFFS[0])
    e3, ep = [], []
    for r in range(1, ROUNDS[a.cipher] + 1):
        diag = {t: Sums(bits, w3=True) for t in (True, False)}
        pair = {t: Sums(2 * bits) for t in (True, False)}
        for start in range(0, a.n, CHUNK):
            m = min(CHUNK, a.n - start)
            for real in (True, False):
                key = c.random_keys(m, rng)
                p0 = random_words(m, bits, rng)
                p1 = p0 ^ d if real else random_words(m, bits, rng)
                c0, c1 = c.encrypt(p0, key, r), c.encrypt(p1, key, r)
                diag[real].add(pm1_bits(c0 ^ c1, bits))
                pair[real].add(np.hstack([pm1_bits(c0, bits), pm1_bits(c1, bits)]))
        e3.append(diag[True].energy_w3() - diag[False].energy_w3())
        ep.append(pair[True].energy_w2() - pair[False].energy_w2())
        print(f"round {r}: E(w=3 diag) = {e3[-1]:.4g}, E(pair, w<=2) = {ep[-1]:.4g}", flush=True)
    print(f"r_N weight-3 diagonal: {noise_level(e3, math.comb(bits, 3), a.n)}; "
          f"r_N pair masks: {noise_level(ep, 2 * bits + math.comb(2 * bits, 2), a.n)}")


if __name__ == "__main__":
    main()
