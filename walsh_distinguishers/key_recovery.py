"""Last-round key recovery with Walsh-feature distinguishers (paper Section 8, Tables 1 and 10).

Rounds are given as the distinguisher round d. The attacked cipher has d + 1 rounds (CRAFT: d + 2, its key-free
last round is undone without a key guess; MANTIS: MANTIS_d, the last backward round is attacked). For CRAFT,
d is the paper's r - 1.

Examples (from the repository root):
  python walsh_distinguishers/key_recovery.py --cipher present --order 3 --rounds 5 --structures 1000 --keys 20
  python walsh_distinguishers/key_recovery.py --table10 --cipher led          # the LED rows of Table 10
  python walsh_distinguishers/key_recovery.py --table10                        # all rows (hours)
"""
import argparse
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ciphers import beanie, craft, gift, led, mantis, midori, present, skinny  # noqa: E402
from ciphers.common import get_cells, inverse_sbox, mix_cells, permute_cells, set_cells  # noqa: E402
from key_recovery_core import (U64, Adapter, Chunk, attack, calibrate, linear_inverse,  # noqa: E402
                               nibble_chunks)

# Table 10: (order k, distinguisher round d, numbers of structures)
TABLE10 = {
    "present": [(1, 6, [500_000]), (2, 6, [200_000]), (3, 5, [1_000])],
    "gift": [(1, 5, [100_000, 200_000]), (2, 5, [10_000]), (3, 5, [10_000])],
    "midori": [(1, 4, [1_000, 5_000]), (2, 4, [5_000]), (3, 4, [1_000, 5_000])],
    "led": [(1, 2, [1_000, 10_000]), (2, 2, [100]), (3, 3, [50_000])],
    "beanie": [(1, 2, [100_000]), (2, 2, [100]), (3, 2, [100])],
    "mantis": [(1, 2, [10_000]), (2, 2, [100]), (3, 2, [100])],
    "skinny": [(1, 6, [10_000]), (2, 6, [10_000]), (3, 6, [100, 1_000])],
    "craft": [(1, 5, [10_000]), (2, 5, [50_000]), (3, 4, [100])],
}
# attacks cited in the text of Section 8
TEXT_ROWS = {
    "skinny": [(2, 7, [200_000])],                       # 8 rounds, at most 16 candidates left
    "skinny_plain": [(2, 5, [10_000]), (3, 5, [10_000])],  # without undoing the key-free end: 24 of 32 bits
}


def _cell_shift(c):
    return U64(4 * (15 - c))


def _column_chunk(name, cells, dest, sbox_inv):
    """16-bit component for x = MC(S^-1(C ^ g)) restricted to one column (Midori, MANTIS).

    cells: the 4 ciphertext cells of the column, dest: the state cell receiving MC output row r.
    """
    mask = sum(0xF << (4 * (15 - c)) for c in dest)
    cache = {}

    def peel(C, guesses):
        if cache.get("C") is not C:          # cache per ciphertext array
            cache.update(C=C, cn=[(C >> _cell_shift(c)) & U64(0xF) for c in cells])
        g = guesses.astype(U64)
        u = [sbox_inv[(cache["cn"][k][None, :] ^ ((g >> U64(4 * (3 - k))) & U64(0xF))[:, None]).astype(np.int64)]
             for k in range(4)]
        out = np.zeros((len(g), len(C)), dtype=U64)
        for r in range(4):                                   # MC row r = XOR of the other three cells
            w = u[(r + 1) % 4] ^ u[(r + 2) % 4] ^ u[(r + 3) % 4]
            out |= w << _cell_shift(dest[r])
        return out

    return Chunk(name, 1 << 16, mask, peel, key_bits=16)


def present_adapter():
    """C = K_{d+2} ^ P(S(c_d)): recovers P^-1(K_{d+2}), 64 bits."""
    return Adapter(name="PRESENT-80", ws=64, cipher=present, ref_state=present.encrypt, attack_rounds=lambda d: d + 1,
                   chunks=nibble_chunks(64, inverse_sbox(present.SBOX), linear_inverse(present.p_layer, 64)))


def gift_adapter():
    """Recovers P^-1 of the last round mask: 2 key bits per nibble, 32 bits."""
    ch = nibble_chunks(64, inverse_sbox(gift.SBOX), linear_inverse(gift.perm_bits, 64))
    for c in ch:
        c.key_bits = 2
    return Adapter(name="GIFT-64", ws=64, cipher=gift, ref_state=gift.encrypt, attack_rounds=lambda d: d + 1,
                   chunks=ch)


def led_adapter():
    """Recovers A^-1(K), A = MixColumnsSerial o ShiftRows: the whole 64-bit key."""
    inv = linear_inverse(lambda x: led.mix(led.shift_rows(x)), 64)
    return Adapter(name="LED-64", ws=64, cipher=led, ref_state=led.encrypt, attack_rounds=lambda d: d + 1,
                   chunks=nibble_chunks(64, inverse_sbox(led.SBOX), inv))


def beanie_adapter():
    """Recovers SR^-1 of the final key, 32 bits; the distinguisher is fitted on MC(c_d)."""
    return Adapter(name="BEANIE", ws=32, cipher=beanie,
                   ref_state=lambda p, key, d: beanie.mix(beanie.encrypt(p, key, d)), attack_rounds=lambda d: d + 1,
                   chunks=nibble_chunks(32, inverse_sbox(beanie.SBOX), linear_inverse(beanie.shift_rows, 32)))


def midori_adapter():
    """Recovers WK = K0 ^ K1 in 4 columns of 16 bits."""
    sinv = inverse_sbox(midori.SBOX)
    ch = []
    for col in range(4):
        cells = [4 * col + k for k in range(4)]
        ch.append(_column_chunk(f"WK column {col}", cells, [midori.SHUFFLE[i] for i in cells], sinv))
    return Adapter(name="Midori64", ws=64, cipher=midori, ref_state=midori.encrypt, attack_rounds=lambda d: d + 1,
                   chunks=ch)


def mantis_adapter():
    """Recovers the final whitening W = k0' ^ k1 ^ alpha ^ T in 4 columns of 16 bits."""
    def before_last_round(p, key, d):
        s, tw = mantis.forward(p, key, d)
        for i in range(d - 1, 0, -1):
            s = mantis.backward_round(s, i, tw, key[1])
        return s

    sinv = inverse_sbox(mantis.SBOX)
    ch = []
    for col in range(4):
        dest = [col + 4 * r for r in range(4)]
        ch.append(_column_chunk(f"W column {col}", [mantis.P[c] for c in dest], dest, sinv))
    return Adapter(name="MANTIS", ws=64, cipher=mantis, ref_state=before_last_round, attack_rounds=lambda d: d,
                   chunks=ch)


def craft_adapter():
    """Attack on d + 2 rounds; recovers MC(tweakey ^ constant) of round d + 1, 64 bits."""
    mc = lambda x: set_cells(mix_cells(get_cells(x), craft.MC, craft.COLUMNS))
    pn = lambda x: permute_cells(x, craft.PN)
    sb = lambda x: set_cells([craft.SBOX[c] for c in get_cells(x)])          # involution
    return Adapter(name="CRAFT", ws=64, cipher=craft, ref_state=lambda p, key, d: pn(mc(craft.encrypt(p, key, d))),
                   attack_rounds=lambda d: d + 2,
                   chunks=nibble_chunks(64, inverse_sbox(craft.SBOX), lambda c: mc(pn(sb(c)))))


def skinny_plain_adapter():
    """Last round C = A(S(x) ^ g), A = MC o SR; cells 0-7 carry the tweakey (32 bits)."""
    inv = linear_inverse(lambda x: skinny.mix(skinny.shift_rows(x)), 64)
    return Adapter(name="SKINNY-64-128 (ciphertext differences)", ws=64, cipher=skinny, ref_state=skinny.encrypt,
                   attack_rounds=lambda d: d + 1,
                   chunks=nibble_chunks(64, skinny.SBOX_INV, inv, key_cells=list(range(8))))


def skinny_adapter():
    """Distinguisher fitted after undoing the key-free end of round d; one chunk per tweakey cell 0-7 (32 bits)."""
    inv = linear_inverse(lambda x: skinny.mix(skinny.shift_rows(x)), 64)
    deps = [set() for _ in range(16)]                        # cells of (MC o SR)^-1 output o depends on
    for col in range(4):
        for row in range(4):
            for k in range(4):
                if skinny.MC_INV[row][k]:
                    deps[row * 4 + col].add(k * 4 + col)
    deps = [deps[skinny.SR.index(o)] for o in range(16)]
    cells_of = {j: [o for o in range(16) if deps[o] & set(range(8)) == {j}] for j in range(8)}
    cache = {}

    def keyless(C):
        if cache.get("C") is not C:          # cache per ciphertext array
            u = get_cells(inv(C))
            x = [np.zeros_like(u[0]) for _ in range(16)]
            for i in range(8, 16):
                x[i] = skinny.SBOX_INV[u[i] ^ (U64(0x2) if i == 8 else U64(0))]
            cache.update(C=C, u=u, x=x)
        return cache["u"], cache["x"]

    def make(j):
        mask = sum(0xF << (4 * (15 - o)) for o in cells_of[j])

        def peel(C, guesses):
            u, x = keyless(C)
            G, m = len(guesses), len(C)
            cells = [np.broadcast_to(c, (G, m)).reshape(-1) for c in x]
            cells[j] = skinny.SBOX_INV[(u[j][None, :] ^ guesses.astype(U64)[:, None]) & U64(0xF)].reshape(-1)
            return (skinny.undo_keyfree_end(set_cells(cells)) & U64(mask)).reshape(G, m)

        return Chunk(f"tweakey cell {j}", 16, mask, peel)

    return Adapter(name="SKINNY-64-128", ws=64, cipher=skinny,
                   ref_state=lambda p, key, d: skinny.undo_keyfree_end(skinny.encrypt(p, key, d)),
                   attack_rounds=lambda d: d + 1, chunks=[make(j) for j in range(8)])


ADAPTERS = {"present": present_adapter, "gift": gift_adapter, "midori": midori_adapter, "led": led_adapter,
            "beanie": beanie_adapter, "mantis": mantis_adapter, "skinny": skinny_adapter, "craft": craft_adapter,
            "skinny_plain": skinny_plain_adapter}


def run(ad, order, d, n_structs, keys, n_calib, first_key=0):
    """Calibrate once, then attack under `keys` random keys (seeds 1001, 1002, ...)."""
    t0 = time.perf_counter()
    cal = calibrate(ad, d, order, n_calib, seed=0)
    print(f"\n{ad.name}: order {order}, distinguisher {d} rounds, attack {ad.attack_rounds(d)} rounds; "
          f"Walsh-LLR accuracy {100 * cal['acc']:.2f}% (calibration {time.perf_counter() - t0:.0f} s)", flush=True)
    for ns in n_structs:
        full = {"llr": 0, "lr": 0}
        comps = {"llr": 0, "lr": 0}
        remaining = 0.0
        for i in range(first_key, first_key + keys):
            res = attack(ad, cal, ns, seed=1001 + i)
            for s in ("llr", "lr"):
                full[s] += all(r == 0 for r in res[s])
                comps[s] += sum(r == 0 for r in res[s])
            remaining = max(remaining, min(sum(math.log2(r + 1) for r in res[s]) for s in ("llr", "lr")))
        n = len(res["llr"])
        print(f"  {ns:>9,} structures ({2 ** order * ns:,} chosen plaintexts): whole subkey recovered for "
              f"Walsh-LLR {full['llr']}/{keys}, LogReg {full['lr']}/{keys} keys; components (of {n}) "
              f"{comps['llr'] / keys:.1f} / {comps['lr'] / keys:.1f}; remaining candidates <= 2^{remaining:.1f}",
              flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cipher", choices=list(ADAPTERS))
    ap.add_argument("--order", type=int, choices=[1, 2, 3])
    ap.add_argument("--rounds", type=int, help="distinguisher round d")
    ap.add_argument("--structures", type=int, nargs="+", default=[1_000])
    ap.add_argument("--keys", type=int, default=20)
    ap.add_argument("--n-calib", type=int, default=500_000)
    ap.add_argument("--table10", action="store_true", help="run the settings of Table 10 (and the text)")
    a = ap.parse_args()
    if a.table10:
        for name in ([a.cipher] if a.cipher else list(ADAPTERS)):
            ad = ADAPTERS[name]()
            for k, d, ns in TABLE10.get(name, []) + TEXT_ROWS.get(name, []):
                run(ad, k, d, ns, a.keys, a.n_calib)
    else:
        if not (a.cipher and a.order and a.rounds):
            ap.error("give --cipher, --order and --rounds (or --table10)")
        run(ADAPTERS[a.cipher](), a.order, a.rounds, a.structures, a.keys, a.n_calib)


if __name__ == "__main__":
    main()
