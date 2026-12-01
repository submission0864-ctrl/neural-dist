"""Midori64 (ASIACRYPT 2015)."""
import numpy as np

from .common import U64, cube_ciphertexts, make_train_data, mix_columns, permute_cells, random_words, sbox_layer

NAME = "Midori"
BLOCK_BITS = 64
NR_FULL = 16

SBOX = np.array([0xC, 0xA, 0xD, 0x3, 0xE, 0xB, 0xF, 0x7, 0x8, 0x9, 0x1, 0x5, 0x0, 0x2, 0x4, 0x6], dtype=U64)
SHUFFLE = [0, 10, 5, 15, 14, 4, 11, 1, 9, 3, 12, 6, 7, 13, 2, 8]   # ShuffleCell: output i <- input SHUFFLE[i]
MC = [[0, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]]       # almost-MDS binary matrix
COLUMNS = [(4 * j, 4 * j + 1, 4 * j + 2, 4 * j + 3) for j in range(4)]   # column-major 4x4 state

DIFFS = (0x0000000000000010, 0x0000000010000000, 0x0000001000000000)   # input differences d1, d2, d3

# round constants beta_0 .. beta_14: rows of the 4x4 bit matrices (Table 5 of the specification)
_BETA = [(0b0010, 0b0100, 0b0011, 0b1111), (0b0110, 0b1010, 0b1000, 0b1000), (0b1000, 0b0101, 0b1010, 0b0011),
         (0b0000, 0b1000, 0b1101, 0b0011), (0b0001, 0b0011, 0b0001, 0b1001), (0b1000, 0b1010, 0b0010, 0b1110),
         (0b0000, 0b0011, 0b0111, 0b0000), (0b0111, 0b0011, 0b0100, 0b0100), (0b1010, 0b0100, 0b0000, 0b1001),
         (0b0011, 0b1000, 0b0010, 0b0010), (0b0010, 0b1001, 0b1001, 0b1111), (0b0011, 0b0001, 0b1101, 0b0000),
         (0b0000, 0b1000, 0b0010, 0b1110), (0b1111, 0b1010, 0b1001, 0b1000), (0b1110, 0b1100, 0b0100, 0b1110)]


def _alpha(rows):
    """Constant added to the LSB of every cell of the round key."""
    m = 0
    for r in range(4):
        for c in range(4):
            if (rows[r] >> (3 - c)) & 1:
                m |= 1 << (4 * (15 - (4 * c + r)))
    return U64(m)


ALPHA = [_alpha(b) for b in _BETA]


def sub_cells(x):
    return sbox_layer(x, SBOX)


def shuffle_cells(x):
    return permute_cells(x, SHUFFLE)


def mix(x):
    return mix_columns(x, MC, COLUMNS)


def random_keys(n, rng):
    """128-bit key K0 || K1."""
    return random_words(n, 64, rng), random_words(n, 64, rng)


def encrypt(p, key, nr):
    """Whitening WK = K0 ^ K1, nr - 1 rounds, last S-box layer, whitening."""
    k0, k1 = key
    wk = k0 ^ k1
    s = np.asarray(p, dtype=U64) ^ wk
    for i in range(nr - 1):
        s = mix(shuffle_cells(sub_cells(s))) ^ (k0 if i % 2 == 0 else k1) ^ ALPHA[i]
    return sub_cells(s) ^ wk


def make_train_data_1st_order(n, nr, diff=DIFFS[0], rng=None):
    return make_train_data(n, nr, [diff], encrypt, random_keys, BLOCK_BITS, rng)


def make_train_data_2nd_order(n, nr, d1=DIFFS[0], d2=DIFFS[1], rng=None):
    return make_train_data(n, nr, [d1, d2], encrypt, random_keys, BLOCK_BITS, rng)


def make_train_data_3rd_order(n, nr, d1=DIFFS[0], d2=DIFFS[1], d3=DIFFS[2], rng=None):
    return make_train_data(n, nr, [d1, d2, d3], encrypt, random_keys, BLOCK_BITS, rng)


def ciphertexts(n, nr, order, rng=None, peel=None):
    return cube_ciphertexts(n, nr, DIFFS[:order], encrypt, random_keys, BLOCK_BITS, rng, peel)


def test_vectors():
    a = lambda v: np.array([v], dtype=U64)
    return [int(encrypt(a(0), (a(0), a(0)), 16)[0]) == 0x3C9CCEDA2BBD449A,
            int(encrypt(a(0x42C20FD3B586879E), (a(0x687DED3B3C85B3F3), a(0x5B1009863E2A8CBF)), 16)[0])
            == 0x66BCDC6270D901CD]
