"""PRESENT-80 (CHES 2007)."""
import numpy as np

from .common import (U64, apply_bit_permutation, bit_permutation_lut, byte_sbox, cube_ciphertexts, make_train_data,
                     random_words, sbox_layer_bytes)

NAME = "PRESENT"
BLOCK_BITS = 64
NR_FULL = 31

SBOX = np.array([0xC, 0x5, 0x6, 0xB, 0x9, 0x0, 0xA, 0xD, 0x3, 0xE, 0xF, 0x8, 0x4, 0x7, 0x1, 0x2], dtype=U64)
P_TABLE = [16 * (i % 4) + i // 4 for i in range(64)]   # pLayer: bit i -> bit P_TABLE[i] (bit 0 = LSB)

DIFFS = (0x0000000000000009, 0x0000000008000000, 0x0000000000000080)   # input differences d1, d2, d3

_SBOX8 = byte_sbox(SBOX)
_PLUT = bit_permutation_lut(P_TABLE)


def sbox_layer(x):
    return sbox_layer_bytes(x, _SBOX8)


def p_layer(x):
    return apply_bit_permutation(x, _PLUT)


def round_keys(key_hi, key_lo, nr):
    """80-bit key schedule; key_hi = bits 79..64, key_lo = bits 63..0. Returns K_1 .. K_{nr+1}."""
    h, l = key_hi.astype(U64), key_lo.astype(U64)
    out = []
    for i in range(1, nr + 2):
        out.append((h << U64(48)) | (l >> U64(16)))           # K_i = top 64 bits
        low19 = l & U64(0x7FFFF)                              # rotate the register left by 61
        h, l = ((h >> U64(19)) | (low19 >> U64(3))) & U64(0xFFFF), \
            (h << U64(45)) | (l >> U64(19)) | ((low19 & U64(0x7)) << U64(61))
        h = (h & U64(0x0FFF)) | (SBOX[(h >> U64(12)) & U64(0xF)] << U64(12))   # S-box on bits 79..76
        l = l ^ (U64(i) << U64(15))                           # round counter into bits 19..15
    return out


def random_keys(n, rng):
    """80-bit key as (bits 79..64, bits 63..0)."""
    return random_words(n, 16, rng), random_words(n, 64, rng)


def encrypt(p, key, nr):
    """nr rounds (AddRoundKey, sBoxLayer, pLayer) and a final key addition."""
    ks = round_keys(key[0], key[1], nr)
    s = np.asarray(p, dtype=U64)
    for i in range(nr):
        s = p_layer(sbox_layer(s ^ ks[i]))
    return s ^ ks[nr]


def make_train_data_1st_order(n, nr, diff=DIFFS[0], rng=None):
    return make_train_data(n, nr, [diff], encrypt, random_keys, BLOCK_BITS, rng)


def make_train_data_2nd_order(n, nr, d1=DIFFS[0], d2=DIFFS[1], rng=None):
    return make_train_data(n, nr, [d1, d2], encrypt, random_keys, BLOCK_BITS, rng)


def make_train_data_3rd_order(n, nr, d1=DIFFS[0], d2=DIFFS[1], d3=DIFFS[2], rng=None):
    return make_train_data(n, nr, [d1, d2, d3], encrypt, random_keys, BLOCK_BITS, rng)


def ciphertexts(n, nr, order, rng=None, peel=None):
    return cube_ciphertexts(n, nr, DIFFS[:order], encrypt, random_keys, BLOCK_BITS, rng, peel)


def test_vectors():
    """The four test vectors of the specification (P, 80-bit K, C)."""
    tv = [(0x0, 0x0, 0x5579C1387B228445), (0x0, (1 << 80) - 1, 0xE72C46C0F5945049),
          ((1 << 64) - 1, 0x0, 0xA112FFC72F68417B), ((1 << 64) - 1, (1 << 80) - 1, 0x3333DCD3213210D2)]
    a = lambda v: np.array([v], dtype=U64)
    return [int(encrypt(a(p), (a(k >> 64), a(k & ((1 << 64) - 1))), 31)[0]) == c for p, k, c in tv]
