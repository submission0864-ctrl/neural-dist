"""GIFT-64-128 (CHES 2017)."""
import numpy as np

from .common import (U64, apply_bit_permutation, bit_permutation_lut, byte_sbox, cube_ciphertexts, make_train_data,
                     random_words, sbox_layer_bytes)

NAME = "GIFT"
BLOCK_BITS = 64
NR_FULL = 28

SBOX = np.array([0x1, 0xA, 0x4, 0xC, 0x6, 0xF, 0x3, 0x9, 0x2, 0xD, 0xB, 0x7, 0x5, 0x0, 0x8, 0xE], dtype=U64)
P_TABLE = [4 * (i // 16) + 16 * ((3 * ((i % 16) // 4) + (i % 4)) % 4) + (i % 4) for i in range(64)]  # PermBits

DIFFS = (0x0000000000000008, 0x0000000000080000, 0x0000000800000000)   # input differences d1, d2, d3

_SBOX8 = byte_sbox(SBOX)
_PLUT = bit_permutation_lut(P_TABLE)


def sub_cells(x):
    return sbox_layer_bytes(x, _SBOX8)


def perm_bits(x):
    return apply_bit_permutation(x, _PLUT)


def _constant_mask(c):
    """Fixed 1 at bit 63 and the 6-bit round constant at bits 23, 19, 15, 11, 7, 3."""
    m = 1 << 63
    for bit, pos in zip(range(5, -1, -1), (23, 19, 15, 11, 7, 3)):
        m |= ((c >> bit) & 1) << pos
    return U64(m)


def round_masks(key_hi, key_lo, nr):
    """Round key U = k1 on bits 4j+1, V = k0 on bits 4j, plus the constants, for rounds 1 .. nr."""
    m16 = U64(0xFFFF)
    k = [(key_lo >> U64(16 * i)) & m16 for i in range(4)] + [(key_hi >> U64(16 * i)) & m16 for i in range(4)]
    ror = lambda x, r: ((x >> U64(r)) | (x << U64(16 - r))) & m16
    out, c = [], 0
    for _ in range(nr):
        c = ((c << 1) & 0x3F) | (((c >> 5) ^ (c >> 4) ^ 1) & 1)
        u, v = k[1], k[0]
        rk = np.zeros_like(u)
        for j in range(16):
            rk |= ((v >> U64(j)) & U64(1)) << U64(4 * j)
            rk |= ((u >> U64(j)) & U64(1)) << U64(4 * j + 1)
        out.append(rk ^ _constant_mask(c))
        k = k[2:] + [ror(k[0], 12), ror(k[1], 2)]
    return out


def random_keys(n, rng):
    """128-bit key as (bits 127..64, bits 63..0)."""
    return random_words(n, 64, rng), random_words(n, 64, rng)


def encrypt(p, key, nr):
    """nr rounds (SubCells, PermBits, AddRoundKey); no whitening key."""
    rk = round_masks(key[0], key[1], nr)
    s = np.asarray(p, dtype=U64)
    for i in range(nr):
        s = perm_bits(sub_cells(s)) ^ rk[i]
    return s


def make_train_data_1st_order(n, nr, diff=DIFFS[0], rng=None):
    return make_train_data(n, nr, [diff], encrypt, random_keys, BLOCK_BITS, rng)


def make_train_data_2nd_order(n, nr, d1=DIFFS[0], d2=DIFFS[1], rng=None):
    return make_train_data(n, nr, [d1, d2], encrypt, random_keys, BLOCK_BITS, rng)


def make_train_data_3rd_order(n, nr, d1=DIFFS[0], d2=DIFFS[1], d3=DIFFS[2], rng=None):
    return make_train_data(n, nr, [d1, d2, d3], encrypt, random_keys, BLOCK_BITS, rng)


def ciphertexts(n, nr, order, rng=None, peel=None):
    return cube_ciphertexts(n, nr, DIFFS[:order], encrypt, random_keys, BLOCK_BITS, rng, peel)


def test_vectors():
    tv = [(0x0, 0x0, 0xF62BC3EF34F775AC),
          (0xFEDCBA9876543210, 0xFEDCBA9876543210FEDCBA9876543210, 0xC1B71F66160FF587),
          (0xC450C7727A9B8A7D, 0xBD91731EB6BC2713A1F9F6FFC75044E7, 0xE3272885FA94BA8B)]
    a = lambda v: np.array([v], dtype=U64)
    m = (1 << 64) - 1
    return [int(encrypt(a(p), (a(k >> 64), a(k & m)), 28)[0]) == c for p, k, c in tv]
