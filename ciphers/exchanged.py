"""MixColumns exchange (paper Table 4): a cipher with only its diffusion matrix replaced by that of another cipher."""
import importlib.util
import os

from .common import gf2_inverse, gf16_mul

HERE = os.path.dirname(os.path.abspath(__file__))

MATRICES = {
    "skinny": [[1, 0, 1, 1], [1, 0, 0, 0], [0, 1, 1, 0], [1, 0, 1, 0]],                          # branch number 2
    "midori": [[0, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]],                          # branch number 4
    "mantis": [[0, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]],                          # branch number 4
    "led": [[0x4, 0x1, 0x2, 0x2], [0x8, 0x6, 0x5, 0x6], [0xB, 0xE, 0xA, 0x9], [0x2, 0x2, 0xF, 0xB]],  # branch number 5
}

# (host cipher, cipher whose matrix is used), as in Table 4
VARIANTS = [("skinny", "led"), ("led", "skinny"), ("led", "midori"),
            ("midori", "led"), ("skinny", "mantis"), ("mantis", "skinny")]


def variant(host, donor):
    """A private copy of ciphers/<host>.py whose MC is the matrix of <donor>."""
    spec = importlib.util.spec_from_file_location(f"ciphers._{host}_{donor}mc", os.path.join(HERE, f"{host}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.MC = MATRICES[donor]
    if host == "mantis":          # backward half uses the inverse matrix (the SKINNY matrix is not an involution)
        mod.MC_INV = gf2_inverse(mod.MC).tolist()
    mod.NAME = f"{mod.NAME} + {donor.upper()} matrix"
    return mod


def branch_number(m):
    """Differential branch number of a 4x4 matrix over GF(2^4)."""
    best = 9
    for x in range(1, 1 << 16):
        v = [(x >> (4 * i)) & 0xF for i in range(4)]
        y = [0] * 4
        for r in range(4):
            for k in range(4):
                y[r] ^= gf16_mul(int(m[r][k]), v[k])
        best = min(best, sum(t != 0 for t in v) + sum(t != 0 for t in y))
    return best
