"""Full-diffusion round r_FD (paper Definition 1, Table 4, Figure 1b).

Starting from one active input bit, every layer marks an output bit active if it depends on an active
input bit. Linear layers: exact dependencies from the images of the unit vectors. S-box layers: exact
bit dependencies of the 4-bit S-box. Key and constant additions do not change the active set.
r_FD = first round in which every single-bit input difference has made all n bits active.

Run from the repository root:  python diffusion/full_diffusion.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ciphers import CIPHERS  # noqa: E402
from ciphers.exchanged import VARIANTS, variant  # noqa: E402

MAX_ROUNDS = 16


def linear(f, n):
    """Active-set map of a linear layer f."""
    dep = [int(f(np.array([1 << j], dtype=np.uint64))[0]) for j in range(n)]

    def g(a):
        out = 0
        while a:
            j = (a & -a).bit_length() - 1
            out |= dep[j]
            a &= a - 1
        return out
    return g


def sbox(table, n):
    """Active-set map of an S-box layer on all n/4 cells."""
    s = [int(v) for v in table]
    dep = [0] * 4
    for p in range(4):
        for x in range(16):
            dep[p] |= s[x] ^ s[x ^ (1 << p)]

    def g(a):
        out = 0
        for c in range(n // 4):
            nib = (a >> (4 * c)) & 0xF
            m = 0
            for p in range(4):
                if (nib >> p) & 1:
                    m |= dep[p]
            out |= m << (4 * c)
        return out
    return g


def round_layers(name, m):
    """Layers of one full round, in order."""
    n = m.BLOCK_BITS
    if name in ("beanie", "led", "skinny"):
        return [sbox(m.SBOX, n), linear(m.shift_rows, n), linear(m.mix, n)]
    if name == "midori":
        return [sbox(m.SBOX, n), linear(m.shuffle_cells, n), linear(m.mix, n)]
    if name == "craft":
        mc = lambda x: m.set_cells(m.mix_cells(m.get_cells(x), m.MC, m.COLUMNS))
        pn = lambda x: m.set_cells([m.get_cells(x)[m.PN[i]] for i in range(16)])
        return [linear(mc, n), linear(pn, n), sbox(m.SBOX, n)]
    if name == "present":
        return [sbox(m.SBOX, n), linear(m.p_layer, n)]
    if name == "gift":
        return [sbox(m.SBOX, n), linear(m.perm_bits, n)]
    raise ValueError(name)


def propagate(name, m):
    """Function (active set, rounds) -> active set after that many rounds."""
    n = m.BLOCK_BITS
    if name == "mantis":
        sb, mc, mci = sbox(m.SBOX, n), linear(m.mix, n), linear(m.mix_inv, n)
        pc = linear(lambda x: m.permute_cells(x, m.P), n)
        pci = linear(lambda x: m.permute_cells(x, m.P_INV), n)

        def run(a, nr):
            for _ in range(nr):
                a = mc(pc(sb(a)))
            a = sb(mc(sb(a)))
            for _ in range(nr):
                a = sb(pci(mci(a)))
            return a
        return run
    layers = round_layers(name, m)

    def run(a, nr):
        for _ in range(nr):
            for layer in layers:
                a = layer(a)
        return a
    return run


def analyse(name, m, max_rounds=MAX_ROUNDS):
    """r_FD, first round with some fully diffused bit, min fraction of bits reached per round, round of d1."""
    n = m.BLOCK_BITS
    run = propagate(name, m)
    full = (1 << n) - 1
    r_fd = early = d1_round = None
    min_frac = []
    for r in range(1, max_rounds + 1):
        act = [run(1 << b, r) for b in range(n)]
        counts = [bin(a).count("1") for a in act]
        min_frac.append(min(counts) / n)
        if early is None and n in counts:
            early = r
        if d1_round is None and all(act[b] == full for b in range(n) if (m.DIFFS[0] >> b) & 1):
            d1_round = r
        if min(counts) == n:      # every single-bit difference fully diffused in the same round
            r_fd = r
            break
    return r_fd, early, min_frac, d1_round


def main():
    print(f"{'cipher':26s} {'r_FD':>4s} {'earliest bit':>12s} {'d1 diffused':>11s}   min % of state bits reached, rounds 1..r_FD")
    rows = [(k, CIPHERS[k]) for k in CIPHERS] + [(h, variant(h, d)) for h, d in VARIANTS]
    for name, m in rows:
        r_fd, early, frac, d1r = analyse(name, m)
        pct = " ".join(f"{100 * f:.0f}" for f in frac)
        print(f"{m.NAME:26s} {str(r_fd):>4s} {str(early):>12s} {str(d1r):>11s}   {pct}")


if __name__ == "__main__":
    main()
