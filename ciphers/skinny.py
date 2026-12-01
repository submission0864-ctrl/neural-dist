"""SKINNY-64-128 (CRYPTO 2016)."""
import numpy as np

from .common import (U64, cube_ciphertexts, get_cells, gf2_inverse, inverse_sbox, make_train_data, mix_columns,
                     permute_cells, random_words, sbox_layer, set_cells)

NAME = "SKINNY"
BLOCK_BITS = 64
NR_FULL = 36

SBOX = np.array([0xC, 0x6, 0x9, 0x0, 0x1, 0xA, 0x2, 0xB, 0x3, 0x8, 0x5, 0xD, 0x4, 0xE, 0x7, 0xF], dtype=U64)
SBOX_INV = inverse_sbox(SBOX)
SR = [0, 1, 2, 3, 7, 4, 5, 6, 10, 11, 8, 9, 13, 14, 15, 12]   # ShiftRows: output i <- input SR[i]
SR_INV = [SR.index(i) for i in range(16)]
PT = [9, 15, 8, 13, 10, 14, 12, 11, 0, 1, 2, 3, 4, 5, 6, 7]   # tweakey cell permutation
MC = [[1, 0, 1, 1], [1, 0, 0, 0], [0, 1, 1, 0], [1, 0, 1, 0]]  # sparse binary matrix
COLUMNS = [(c, c + 4, c + 8, c + 12) for c in range(4)]
ROWS01 = U64(0xFFFFFFFF00000000)                              # the tweakey is added to rows 0 and 1

DIFFS = (0x0000000000002000, 0x0000004000000000, 0x0000000040000000)   # input differences d1, d2, d3


def _round_constants(nr):
    """AddConstants of every round as a 64-bit mask (cells 0, 4, 8)."""
    out, rc = [], 0
    for _ in range(nr):
        rc = ((rc << 1) & 0x3F) | (((rc >> 5) ^ (rc >> 4) ^ 1) & 1)
        out.append(U64(((rc & 0xF) << 60) | (((rc >> 4) & 0x3) << 44) | (0x2 << 28)))
    return out


RC = _round_constants(NR_FULL)


def sub_cells(x):
    return sbox_layer(x, SBOX)


def shift_rows(x):
    return permute_cells(x, SR)


def mix(x):
    return mix_columns(x, MC, COLUMNS)


def _lfsr_tk2(tk):
    """TK2 update of cells 0-7: (x2 x1 x0 x3^x2)."""
    c = get_cells(tk)
    for i in range(8):
        c[i] = ((c[i] << U64(1)) & U64(0xF)) | (((c[i] >> U64(3)) ^ (c[i] >> U64(2))) & U64(1))
    return set_cells(c)


def random_keys(n, rng):
    """128-bit tweakey TK1 || TK2."""
    return random_words(n, 64, rng), random_words(n, 64, rng)


def encrypt(p, key, nr):
    tk1, tk2 = key
    s = np.asarray(p, dtype=U64)
    for r in range(nr):
        s = sub_cells(s) ^ RC[r] ^ ((tk1 ^ tk2) & ROWS01)
        s = mix(shift_rows(s))
        tk1 = permute_cells(tk1, PT)
        tk2 = _lfsr_tk2(permute_cells(tk2, PT))
    return s


MC_INV = gf2_inverse(MC)


def undo_keyfree_end(c):
    """Undo MixColumns, ShiftRows and the S-boxes of rows 2-3 of the last round (no key needed)."""
    s = permute_cells(mix_columns(c, MC_INV, COLUMNS), SR_INV)
    cells = get_cells(s)
    cells[8] = cells[8] ^ U64(0x2)
    for i in range(8, 16):
        cells[i] = SBOX_INV[cells[i]]
    return set_cells(cells)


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
    return [int(encrypt(a(0xCF16CFE8FD0F98AA), (a(0x9EB93640D088DA63), a(0x76A39D1C8BEA71E1)), 36)[0])
            == 0x6CEDA1F43DE92B9E]
