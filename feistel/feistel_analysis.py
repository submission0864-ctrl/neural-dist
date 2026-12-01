"""Network-free measurements for the constructions of paper Section 6 (Tables 7, 8, 12).

  diffusion  full-diffusion round r_FD (Definition 1, exact bit dependencies, as for the SPN ciphers)
  walsh      E^(1), E^(<=2), r_W and r_N (Algorithm 1, N = 200,000) with the input differences below
  scan       the input-difference rule: every nonzero nibble difference, ranked by the last round whose
             weight-1 energy is above the noise level (N = 20,000), then by that energy
  structure  DRmax and AS_D of the TWINE shuffles

Run from the repository root, e.g.:  python feistel/feistel_analysis.py diffusion
                                     python feistel/feistel_analysis.py walsh --set twin --orders 1
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import twin_ciphers as tc  # noqa: E402
import twine_shuffle as ts  # noqa: E402

# input differences d1, d2, d3 chosen by the scan (d1 = paper Tables 12 and 8)
DIFFS = {
    ("spn", "skinny"): [0xB000, 0xE0, 0xB],
    ("spn", "mantis"): [0x400000000000000, 0x4000, 0x400000],
    ("spn", "led"): [0x10000000000, 0x100000000000, 0x1000000000],
    ("feistel", "skinny"): [0x8000000000, 0x800000000, 0xB000000000000],
    ("feistel", "mantis"): [0x4000000000, 0x400000000000000, 0x400000000000],
    ("feistel", "led"): [0x1000000000000, 0x10000000000000, 0x8000000000],
    ("gfn", "skinny"): [0x2, 0x600000000, 0x100000000000],
    ("gfn", "mantis"): [0x100000000, 0x100, 0x1000000000],
    ("gfn", "led"): [0x100000000000, 0x10000000000, 0x1000],
    ("twine", None): [0x800, 0x80000, 0x800000000],
    ("no1", None): [0xF0000, 0x8000000000000, 0x7],
    ("no8", None): [0x40000000000, 0xF000000000000, 0x400000000],
    ("typeII", None): [0xE000000, 0x2, 0x600],
    ("nyberg", None): [0x8, 0x50, 0x800],
}
TWIN = [(s, m) for s in tc.STRUCTURES for m in tc.MATRICES]
TWINE = [(v, None) for v in ts.SHUFFLES]


def one_round(x, k, variant):
    s, m = variant
    return ts.one_round(x, k, s) if m is None else tc.one_round(x, k, s, m)


def key_nibbles(variant):
    return ts.KEY_NIBBLES if variant[1] is None else tc.key_nibbles(variant[0])


# ---- full diffusion: active sets as 16 nibble masks ----

def _dep_table(f):
    """dep[m] = output bits of a 4-bit map f that depend on some input bit in mask m."""
    single = [0] * 4
    for p in range(4):
        for x in range(16):
            single[p] |= f(x) ^ f(x ^ (1 << p))
    return [np.bitwise_or.reduce([single[p] for p in range(4) if (m >> p) & 1] or [0]) for m in range(16)]


SBOX_DEP = {"twin": _dep_table(lambda x: int(tc.SBOX[x])), "twine": _dep_table(lambda x: int(ts.SBOX[x]))}
MUL_DEP = [_dep_table(lambda x, c=c: tc.gf16_mul(c, x)) for c in range(16)]


def _f_active(a, matrix):
    """Active set through F_w = MC o SR o S on w nibbles."""
    w = len(a)
    a = [SBOX_DEP["twin"][v] for v in a]
    a = [a[i] for i in tc.SR[w]]
    cols, out = w // 4, [0] * w
    for c in range(cols):
        for r in range(4):
            for k in range(4):
                out[r * cols + c] |= MUL_DEP[matrix[r][k]][a[k * cols + c]]
    return out


def active_round(a, variant):
    s, m = variant
    if m is None:                                     # TWINE shuffle variants
        y = list(a)
        for j in range(8):
            y[2 * j + 1] |= SBOX_DEP["twine"][a[2 * j]]
        return [y[i] for i in ts.GATHER[s]]
    M = tc.MATRICES[m]
    if s == "spn":
        return _f_active(a, M)
    if s == "feistel":
        f = _f_active(a[8:], M)
        return a[8:] + [x | y for x, y in zip(a[:8], f)]
    f0, f2 = _f_active(a[0:4], M), _f_active(a[8:12], M)
    return [x | y for x, y in zip(a[4:8], f0)] + a[8:12] + [x | y for x, y in zip(a[12:16], f2)] + a[0:4]


def full_diffusion(variant, max_r=40):
    """First round in which every single-bit input difference has made all 64 bits active."""
    states = [[(1 << (3 - b % 4)) if i == b // 4 else 0 for i in range(16)] for b in range(64)]
    for r in range(1, max_r + 1):
        states = [active_round(a, variant) for a in states]
        if all(all(v == 0xF for v in a) for a in states):
            return r
    return None


# ---- Walsh energy ----

def _coefficients(cts):
    d = cts[0].copy()
    for c in cts[1:]:
        d ^= c
    z = 1.0 - 2.0 * tc.cells_to_bits(d).astype(np.float32)
    g = (z.T @ z).astype(np.float64) / len(z)
    return z.mean(axis=0, dtype=np.float64), g[np.triu_indices(64, 1)]


def walsh_sweep(variant, diffs, n, max_r=40, stop_after=2):
    """E^(1), E^(<=2) per round; stops a few rounds after both are at the noise level."""
    tau1, tau2 = 10 * 2 * np.sqrt(64) / n, 10 * 2 * np.sqrt(64 + 2016) / n
    real = tc.cube_corners(tc.random_nibbles(n, 16), diffs)
    rand = [tc.random_nibbles(n, 16) for _ in real]
    e1, e2, below = [], [], 0
    for _ in range(max_r):
        k = tc.random_nibbles(n, key_nibbles(variant))
        real = [one_round(x, k, variant) for x in real]
        rand = [one_round(x, k, variant) for x in rand]
        (a1, a2), (b1, b2) = _coefficients(real), _coefficients(rand)
        e1.append(float((a1 ** 2).sum() - (b1 ** 2).sum()))
        e2.append(e1[-1] + float((a2 ** 2).sum() - (b2 ** 2).sum()))
        below = below + 1 if abs(e1[-1]) <= tau1 and abs(e2[-1]) <= tau2 else 0
        if below > stop_after:
            break
    rn = lambda e, t: next((r for r, v in enumerate(e, 1) if abs(v) <= t), None)
    rw = lambda e: next((r for r, v in enumerate(e, 1) if abs(v) <= 0.05 * e[0]), None)
    return {"E1": e1, "E2": e2, "rW1": rw(e1), "rN1": rn(e1, tau1), "rW2": rw(e2), "rN2": rn(e2, tau2)}


def scan(variant, n=20_000):
    """Best three nibble differences in different cells by the weight-1 noise-level rule."""
    tau = 10 * 2 * np.sqrt(64) / n
    cands = []
    for cell in range(16):
        for val in range(1, 16):
            d = val << (4 * (15 - cell))
            real = tc.cube_corners(tc.random_nibbles(n, 16), [d])
            rand = [tc.random_nibbles(n, 16) for _ in real]
            last, e_last = 0, 0.0
            for r in range(1, 41):
                k = tc.random_nibbles(n, key_nibbles(variant))
                real = [one_round(x, k, variant) for x in real]
                rand = [one_round(x, k, variant) for x in rand]
                e = float((_coefficients(real)[0] ** 2).sum() - (_coefficients(rand)[0] ** 2).sum())
                if abs(e) <= tau:
                    break
                last, e_last = r, e
            cands.append((last, e_last, d, cell))
    cands.sort(reverse=True)
    chosen, cells = [], set()
    for last, _, d, cell in cands:
        if cell not in cells:
            chosen.append((hex(d), last))
            cells.add(cell)
        if len(chosen) == 3:
            break
    return chosen


def label(v):
    return v[0] if v[1] is None else f"{v[0]} / {v[1]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["diffusion", "walsh", "scan", "structure"])
    ap.add_argument("--set", choices=["twin", "twine", "both"], default="both")
    ap.add_argument("--orders", type=int, nargs="+", default=[1])
    ap.add_argument("--n", type=int, default=200_000)
    a = ap.parse_args()
    variants = {"twin": TWIN, "twine": TWINE, "both": TWIN + TWINE}[a.set]
    if a.step == "structure":
        for v, pi in ts.SHUFFLES.items():
            print(f"{v:8s} DRmax = {ts.drmax(pi)}, AS_D(20 rounds) = {ts.min_active_sboxes(pi)[-1]}")
    for v in variants if a.step != "structure" else []:
        if a.step == "diffusion":
            print(f"{label(v):18s} r_FD = {full_diffusion(v)}", flush=True)
        elif a.step == "scan":
            print(f"{label(v):18s} d1, d2, d3 (last round above noise) = {scan(v)}", flush=True)
        else:
            for k in a.orders:
                res = walsh_sweep(v, DIFFS[v][:k], a.n)
                print(f"{label(v):18s} order {k}: r_W = {res['rW1']}, r_N = {res['rN1']}, "
                      f"r_W^(<=2) = {res['rW2']}, r_N^(<=2) = {res['rN2']}", flush=True)


if __name__ == "__main__":
    main()
