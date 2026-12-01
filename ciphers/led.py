"""LED-64 (CHES 2011)."""
import numpy as np

from .common import U64, cube_ciphertexts, make_train_data, mix_columns, permute_cells, random_words, sbox_layer

NAME = "LED"
BLOCK_BITS = 64
NR_FULL = 32

SBOX = np.array([0xC, 0x5, 0x6, 0xB, 0x9, 0x0, 0xA, 0xD, 0x3, 0xE, 0xF, 0x8, 0x4, 0x7, 0x1, 0x2], dtype=U64)
SR = [4 * r + (c + r) % 4 for r in range(4) for c in range(4)]   # row r rotated left by r
MC = [[0x4, 0x1, 0x2, 0x2], [0x8, 0x6, 0x5, 0x6], [0xB, 0xE, 0xA, 0x9], [0x2, 0x2, 0xF, 0xB]]  # MixColumnsSerial
COLUMNS = [(c, c + 4, c + 8, c + 12) for c in range(4)]           # row-major 4x4 state

DIFFS = (0x0000000000000010, 0x0000000000001000, 0x0000000000100000)   # input differences d1, d2, d3


def _round_constants(nr):
    """AddConstants of every round as a 64-bit mask (6-bit LFSR, key size 64)."""
    out, rc = [], 0
    for _ in range(nr):
        rc = ((rc << 1) & 0x3F) | (((rc >> 5) ^ (rc >> 4) ^ 1) & 1)
        hi, lo = (rc >> 3) & 0x7, rc & 0x7
        cells = [0] * 16
        cells[0], cells[4], cells[8], cells[12] = 0 ^ 4, 1 ^ 4, 2 ^ 0, 3 ^ 0
        cells[1], cells[5], cells[9], cells[13] = hi, lo, hi, lo
        out.append(U64(sum(v << (4 * (15 - i)) for i, v in enumerate(cells))))
    return out


RC = _round_constants(NR_FULL)


def sub_cells(x):
    return sbox_layer(x, SBOX)


def shift_rows(x):
    return permute_cells(x, SR)


def mix(x):
    return mix_columns(x, MC, COLUMNS)


def random_keys(n, rng):
    return (random_words(n, 64, rng),)


def encrypt(p, key, nr):
    """Key added before every step of 4 rounds and after the last round."""
    (k,) = key
    s = np.asarray(p, dtype=U64)
    for r in range(nr):
        if r % 4 == 0:
            s = s ^ k
        s = mix(shift_rows(sub_cells(s ^ RC[r])))
    return s ^ k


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
    return [int(encrypt(a(0), (a(0),), 32)[0]) == 0x39C2401003A0C798,
            int(encrypt(a(0x0123456789ABCDEF), (a(0x0123456789ABCDEF),), 32)[0]) == 0xA003551E3893FC58]
