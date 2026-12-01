"""TWINE with its block shuffle exchanged (paper Section 6.1, Table 8).

Type-II GFN on 16 nibble branches, F(x) = S(x ^ k), independent random round keys (8 nibbles per round).
One round: X[2j+1] ^= S(X[2j] ^ k_j), then X'[pi[h]] = X[h]. The shuffles are TWINE's own and four of
Suzaki and Minematsu (FSE 2010, Table 6). DRmax and AS_D (minimum active S-boxes in 20 rounds) are recomputed.

Run:  python feistel/twine_shuffle.py
"""
import os
import sys
from os import urandom

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from twin_ciphers import cells_to_bits, cube_corners, random_nibbles  # noqa: E402,F401

SBOX = np.array([0xC, 0x0, 0xF, 0xA, 0x2, 0xB, 0x9, 0x5, 0x8, 0x3, 0xD, 0x7, 0x1, 0xE, 0x6, 0x4], dtype=np.uint8)
SHUFFLES = {
    "twine": [5, 0, 1, 4, 7, 12, 3, 8, 13, 6, 9, 2, 15, 10, 11, 14],
    "no1": [1, 2, 9, 4, 15, 6, 5, 8, 13, 10, 7, 14, 11, 12, 3, 0],
    "no8": [1, 2, 11, 4, 9, 6, 7, 8, 15, 12, 13, 14, 3, 0, 5, 10],
    "typeII": [15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14],
    "nyberg": [2, 0, 4, 1, 6, 3, 8, 5, 10, 7, 12, 9, 14, 11, 15, 13],
}
PAPER = {"twine": (8, 44), "no1": (8, 39), "no8": (8, 26), "typeII": (16, 39), "nyberg": (16, 16)}  # (DRmax, AS_D)
KEY_NIBBLES = 8
EVEN, ODD = np.arange(0, 16, 2), np.arange(1, 16, 2)
GATHER = {v: np.array([pi.index(p) for p in range(16)]) for v, pi in SHUFFLES.items()}   # output p <- input


def one_round(x, k, variant):
    y = x.copy()
    y[:, ODD] ^= SBOX[x[:, EVEN] ^ k]
    return y[:, GATHER[variant]]


def encrypt_corners(corners, nr, variant):
    """Encrypt several plaintext batches under the same fresh random round keys."""
    s = [c.copy() for c in corners]
    for _ in range(nr):
        k = random_nibbles(len(s[0]), KEY_NIBBLES)
        s = [one_round(x, k, variant) for x in s]
    return s


def make_train_data(n, nr, diffs, variant):
    """Neural-distinguisher input, same format as twin_ciphers.make_train_data."""
    y = np.frombuffer(urandom(n), dtype=np.uint8) & 1
    corners = cube_corners(random_nibbles(n, 16), diffs)
    for c in corners[1:]:
        c[y == 0] = random_nibbles(int((y == 0).sum()), 16)
    cts = encrypt_corners(corners, nr, variant)
    return np.concatenate([cells_to_bits(c) for c in cts], axis=1), y


def drmax(pi, max_r=64):
    """Maximum over input branches of the rounds until every output branch depends on it."""
    dep = np.eye(16, dtype=bool)
    dr = [None] * 16
    for r in range(1, max_r + 1):
        y = dep.copy()
        y[:, ODD] |= dep[:, EVEN]
        dep = np.zeros_like(y)
        dep[:, pi] = y
        for i in range(16):
            if dr[i] is None and dep[i].all():
                dr[i] = r
        if all(d is not None for d in dr):
            return max(dr)
    return None


def min_active_sboxes(pi, rounds=20):
    """Minimum number of active S-boxes over 1..rounds rounds (exact search over truncated differences)."""
    src, ys = np.zeros(1, np.int64), np.zeros(1, np.int64)
    for j in range(8):          # (x_even, x_odd) -> (y_even, y_odd) for one F-function
        e, o = 2 * j, 2 * j + 1
        opts = [((0, 0), (0, 0)), ((0, 1), (0, 1)), ((1, 0), (1, 1)), ((1, 1), (1, 1)), ((1, 1), (1, 0))]
        src = np.concatenate([src | (a << e) | (b << o) for (a, b), _ in opts])
        ys = np.concatenate([ys | (c << e) | (d << o) for _, (c, d) in opts])
    dst = np.zeros_like(ys)
    for h in range(16):
        dst |= ((ys >> h) & 1) << pi[h]
    act = sum((src >> e) & 1 for e in EVEN)
    cost = np.zeros(1 << 16, dtype=np.int64)
    cost[0] = 10 ** 9           # nonzero input difference
    per_round = []
    for _ in range(rounds):
        new = np.full(1 << 16, 10 ** 9, dtype=np.int64)
        np.minimum.at(new, dst, cost[src] + act)
        cost = new
        per_round.append(int(cost.min()))
    return per_round


if __name__ == "__main__":
    print(f"{'shuffle':8s} {'DRmax':>5s} {'AS_D':>5s}   paper (DRmax, AS_D)")
    for v, pi in SHUFFLES.items():
        print(f"{v:8s} {drmax(pi):>5d} {min_active_sboxes(pi)[-1]:>5d}   {PAPER[v]}")
