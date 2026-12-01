"""Walsh energy of the ciphertext differences and its collapse rounds (paper Algorithm 1, Tables 5, 13, 14).

E_r^(w) = sum over masks u with 1 <= wt(u) <= w of  p_r(u)^2 - q_r(u)^2, where p_r(u) is the Walsh coefficient
of the order-k difference (XOR of the 2^k ciphertexts) of real samples and q_r(u) that of random samples.
  bulk collapse  r_W = first round with |E_r| <= 0.05 E_1
  noise level    r_N = first round with |E_r| <= factor * sigma_0,  sigma_0 = 2 sqrt(M_w) / N

Examples (from the repository root):
  python walsh_energy/walsh_energy.py --cipher led --orders 1 2 3
  python walsh_energy/walsh_energy.py --all --orders 1 2 3 --csv walsh_diag.csv      # Tables 5 and 13
  python walsh_energy/walsh_energy.py --cipher present --n 5000000                     # Table 14
  python walsh_energy/walsh_energy.py --cipher skinny --orders 1 --peel                # key-free end undone
  python walsh_energy/walsh_energy.py --cipher gift --orders 3 4                       # order 4 (Sec. 5)
"""
import argparse
import csv
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ciphers import CIPHERS, KEYFREE_END  # noqa: E402
from ciphers.common import cube_plaintexts, random_words  # noqa: E402

ROUNDS = {"beanie": 7, "led": 6, "mantis": 6, "midori": 8, "skinny": 10, "craft": 12, "present": 11, "gift": 9}

# fourth direction, used only for the order-4 check
D4 = {"beanie": 0x30000000, "led": 0x10000000000000, "mantis": 0x1000000000000000, "midori": 0x10000000000000,
      "skinny": 0x4000000000000, "craft": 0xA0000000000, "present": 0x8000000000, "gift": 0x8000000000000}

CHUNK = 200_000


def directions(name, order):
    return (list(CIPHERS[name].DIFFS) + [D4[name]])[:order]


def differences(c, n, nr, diffs, real, rng, peel=None):
    """XOR of the 2^k ciphertexts: of a structure (real) or of 2^k random plaintexts (random), one key each."""
    key = c.random_keys(n, rng)
    if real:
        pts = cube_plaintexts(random_words(n, c.BLOCK_BITS, rng), diffs)
    else:
        pts = [random_words(n, c.BLOCK_BITS, rng) for _ in range(1 << len(diffs))]
    y = np.zeros(n, dtype=np.uint64)
    for p in pts:
        ct = c.encrypt(p, key, nr)
        y ^= peel(ct) if peel else ct
    return y


def pm1_bits(y, bits):
    """(n,) words -> (n, bits) matrix of (-1)^bit, MSB first."""
    b = np.unpackbits(y.astype(">u8").view(np.uint8).reshape(-1, 8), axis=1)[:, 64 - bits:]
    return 1.0 - 2.0 * b.astype(np.float32)


class ParitySums:
    """Running sums of single parities and pair products over samples."""

    def __init__(self, bits):
        self.n, self.s1, self.s2 = 0, np.zeros(bits), np.zeros((bits, bits))

    def add(self, z):
        self.n += len(z)
        self.s1 += z.sum(axis=0, dtype=np.float64)
        self.s2 += (z.T @ z).astype(np.float64)

    def energies(self):
        """Sum of squared weight-1 coefficients and of squared weight-2 coefficients."""
        c1 = self.s1 / self.n
        c2 = (self.s2 / self.n)[np.triu_indices(len(self.s1), 1)]
        return float((c1 ** 2).sum()), float((c2 ** 2).sum())


def walsh_energy(name, order, rounds, n, peel=False, rng=None):
    """Baseline-subtracted energies E^(1) and E^(<=2) for rounds 1..rounds."""
    c = CIPHERS[name]
    rng = np.random.default_rng(rng)
    undo = KEYFREE_END[name] if peel else None
    diffs = directions(name, order)
    e1, e2 = [], []
    for r in range(1, rounds + 1):
        acc = {True: ParitySums(c.BLOCK_BITS), False: ParitySums(c.BLOCK_BITS)}
        for start in range(0, n, CHUNK):
            m = min(CHUNK, n - start)
            for real in (True, False):
                acc[real].add(pm1_bits(differences(c, m, r, diffs, real, rng, undo), c.BLOCK_BITS))
        (a1, a2), (b1, b2) = acc[True].energies(), acc[False].energies()
        e1.append(a1 - b1)
        e2.append(a1 - b1 + a2 - b2)
    return e1, e2


def bulk_collapse(e):
    return next((r for r, v in enumerate(e, 1) if abs(v) <= 0.05 * e[0]), None)


def noise_level(e, masks, n, factor=10.0):
    return next((r for r, v in enumerate(e, 1) if abs(v) <= factor * 2 * math.sqrt(masks) / n), None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cipher", choices=list(CIPHERS))
    ap.add_argument("--all", action="store_true", help="all eight ciphers")
    ap.add_argument("--orders", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--n", type=int, default=200_000, help="samples per class")
    ap.add_argument("--rounds", type=int, help="last round (default per cipher)")
    ap.add_argument("--factors", type=float, nargs="+", default=[10.0], help="noise thresholds in units of sigma_0")
    ap.add_argument("--peel", action="store_true", help="undo the key-free end first (SKINNY, CRAFT)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--csv", help="append the energies to this CSV file")
    a = ap.parse_args()
    names = list(CIPHERS) if a.all else [a.cipher]
    if names == [None]:
        ap.error("give --cipher or --all")

    rows = []
    for name in names:
        bits = CIPHERS[name].BLOCK_BITS
        m1, m2 = bits, bits + bits * (bits - 1) // 2
        for k in a.orders:
            t0 = time.time()
            e1, e2 = walsh_energy(name, k, a.rounds or ROUNDS[name], a.n, a.peel, a.seed)
            print(f"\n{CIPHERS[name].NAME}, order {k}, N = {a.n:,}{', key-free end undone' if a.peel else ''} "
                  f"({time.time() - t0:.0f} s)")
            print(f"{'round':>5} {'E^(1)':>12} {'E^(<=2)':>12}")
            for r, (v1, v2) in enumerate(zip(e1, e2), 1):
                print(f"{r:>5} {v1:>12.4g} {v2:>12.4g}")
                rows.append([name, k, r, v1, v2, m1, m2, a.n])
            for f in a.factors:
                print(f"  factor {f:g}: r_W = {bulk_collapse(e1)}, r_N = {noise_level(e1, m1, a.n, f)}   |   "
                      f"w<=2: r_W = {bulk_collapse(e2)}, r_N = {noise_level(e2, m2, a.n, f)}")
    if a.csv:
        new = not os.path.exists(a.csv)
        with open(a.csv, "a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["cipher", "order", "round", "diag_w1", "diag_w2", "masks_w1", "masks_w2", "n"])
            w.writerows(rows)


if __name__ == "__main__":
    main()
