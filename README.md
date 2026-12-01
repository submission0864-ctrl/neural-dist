# Diffusion Structure and the Collapse of Neural Distinguishers in SPN Ciphers: code

This repository contains the code behind the network-free results of the paper: the cipher
implementations and their data generators, the full-diffusion round, the Walsh-energy analysis
(Algorithm 1), the Walsh-feature distinguishers and the key recovery (Sections 7 and 8), and the Feistel
constructions of Section 6.

The neural distinguishers are not included. They are Gohr's residual network
([Gohr, CRYPTO 2019](https://github.com/agohr/deep_speck)), trained with the settings of Section 3
(depth 10, 20 epochs, 10^7 training and 10^6 validation samples, batch size 5000, MSE loss, Adam,
L2 = 1e-5, cyclic learning rate 2e-3 to 1e-4). Their input is produced by the
`make_train_data_{1st,2nd,3rd}_order` functions of the cipher files below, in Gohr's format: the 2^k
ciphertexts of a sample as bits, most significant bit first.

## How to run

### 1. Install

Python 3.9 or later. Everything runs on a CPU; no GPU is needed.

```bash
git clone <this repository> && cd <repository folder>
python -m venv venv && source venv/bin/activate      # optional
pip install -r requirements.txt                      # numpy, scikit-learn
```

Run every command below from the repository root (the folder that contains `ciphers/`).

### 2. Check the ciphers (seconds)

```bash
python -m ciphers.check
```

It should print `test vectors: ... OK` for all eight ciphers and end with `ALL OK`.

### 3. Reproduce the results

Each step is independent; run only the ones you need. The times are for one desktop CPU.

```bash
# Full-diffusion rounds, Table 4 and Fig. 1b (2 s)
python diffusion/full_diffusion.py

# Walsh energy and collapse rounds r_W, r_N of all ciphers and orders, Tables 5 and 13 (about 4 min)
python walsh_energy/walsh_energy.py --all --orders 1 2 3
#   one cipher only:                        --cipher led --orders 1 2 3
#   save the energies:                      --csv my_energies.csv
#   fourth order (Sec. 5):                  --cipher gift --orders 3 4
#   thresholds 3-20 sigma_0 (App. C):       --cipher skinny --factors 3 5 10 15 20
#   sample size, Table 14:                  --cipher present --n 5000000
#   key-free end undone (Sec. 7):           --cipher skinny --orders 1 --peel

# Noise level and other mask families, Appendix C (under a minute each)
python walsh_energy/noise_level_check.py --bits 64 --trials 300
python walsh_energy/other_masks.py --cipher craft

# Walsh-LLR and logistic regression, Tables 9 and 15 (5-20 s per round)
python walsh_distinguishers/walsh_classifiers.py --cipher led --order 3
#   first order on 10^6 samples, Table 1:   --cipher gift --order 1 --rounds 6 7 --n-eval 1000000

# Key recovery under 20 keys, Table 10 (seconds per setting for 4-bit components,
# up to about an hour for Midori/MANTIS and for 5*10^5 structures)
python walsh_distinguishers/key_recovery.py --cipher present --order 3 --rounds 5 --structures 1000 --keys 20
python walsh_distinguishers/key_recovery.py --table10 --cipher led        # all LED rows of Table 10
python walsh_distinguishers/key_recovery.py --table10                     # the whole table

# Feistel constructions and TWINE shuffles, Tables 7, 8 and 12
python feistel/feistel_analysis.py diffusion                # r_FD of all 14 constructions (2 s)
python feistel/feistel_analysis.py structure                # DRmax and AS_D of the TWINE shuffles (seconds)
python feistel/feistel_analysis.py walsh --orders 1         # r_N^(<=2) of all 14 constructions (about a minute)
python feistel/feistel_analysis.py scan --set twin          # recompute the input differences (minutes)
```

Every script prints its result to the terminal; `--help` lists all options. Random data make the energies
and accuracies vary slightly between runs; `--seed <int>` makes a run repeatable.

### 4. Data for a neural distinguisher

The data generators produce the input of Gohr's network directly:

```python
from ciphers import skinny
X, Y = skinny.make_train_data_2nd_order(10**7, 7)   # X: (10^7, 4*64) bits, Y: labels (1 = real, 0 = random)
```

For the Feistel constructions: `feistel.twin_ciphers.make_train_data(n, nr, diffs, structure, matrix)` and
`feistel.twine_shuffle.make_train_data(n, nr, diffs, variant)`, with the differences of
`feistel_analysis.DIFFS`.

## Layout

```
ciphers/                 the eight SPN ciphers, the MixColumns-exchange variants, self-test
diffusion/               full-diffusion round r_FD
walsh_energy/            Walsh energy, bulk-collapse round r_W, noise-level round r_N
walsh_distinguishers/    Walsh-LLR, logistic regression, key recovery
feistel/                 the nine Feistel/GFN/SPN constructions and TWINE with five shuffles
results/walsh_diag.csv   the energies behind Tables 5 and 13 (N = 200,000 per class)
```

## Which file backs which result

| Paper | Command | Output |
|---|---|---|
| Cipher correctness | `python -m ciphers.check` | official test vectors of all eight ciphers; key-free end of SKINNY/CRAFT; branch numbers 2/4/5; exchanged variants |
| Table 4 (r_FD), Fig. 1b, Sec. 2.1 (SKINNY 4–6, CRAFT 5–7), Table 4 footnote a | `python diffusion/full_diffusion.py` | r_FD of the 8 ciphers and the 6 MixColumns-exchange variants, minimum % of bits reached per round, round in which d1 is fully diffused |
| Table 5, Table 13, energies of Fig. 2 and 4 | `python walsh_energy/walsh_energy.py --all --orders 1 2 3` | E^(1), E^(≤2) per round, r_W, r_N, r_N^(≤2) |
| Sec. 5: fourth order | `python walsh_energy/walsh_energy.py --cipher <c> --orders 3 4` | r_N of orders 3 and 4 |
| App. C: thresholds 3–20 σ0 | `... walsh_energy.py --cipher <c> --factors 3 5 10 15 20` | r_N for each factor |
| App. C, Table 14: sample size | `... walsh_energy.py --cipher <c> --n 5000000` | r_N for N samples per class |
| Sec. 7: key-free end undone | `... walsh_energy.py --cipher skinny --orders 1 --peel` | energies after undoing the key-free operations (SKINNY, CRAFT) |
| App. C: validation of σ0 | `python walsh_energy/noise_level_check.py --bits 64 --trials 300` | empirical sd / σ0 and max \|E\|/σ0 under a uniform null |
| App. C: other masks | `python walsh_energy/other_masks.py --cipher <c>` | r_N of weight-3 diagonal masks and of weight-≤2 masks on (C0, C1) |
| Table 9, Table 15 | `python walsh_distinguishers/walsh_classifiers.py --cipher <c> --order 3` | Walsh-LLR and logistic-regression accuracy and CPU time per phase |
| Table 1 (logistic regression) | `... walsh_classifiers.py --cipher <c> --order 1 --rounds <r> --n-eval 1000000` | first-order accuracy on 10^6 evaluation samples |
| Table 10, Table 1 (key recovery), Sec. 8 text | `python walsh_distinguishers/key_recovery.py --table10 [--cipher <c>]` | keys (of 20) with the whole subkey recovered, components recovered, remaining candidates |
| Table 7, Table 12 | `python feistel/feistel_analysis.py diffusion` / `walsh --set twin` / `scan --set twin` | r_FD, r_N^(≤2), input differences of the nine constructions |
| Table 8 | `python feistel/feistel_analysis.py structure` / `diffusion --set twine` / `walsh --set twine` | DRmax, AS_D, r_FD, r_N^(≤2) of the five TWINE shuffles |

`<c>` is one of `beanie, led, mantis, midori, skinny, craft, present, gift`.

## Files

### `ciphers/`

All eight files have the same interface: `BLOCK_BITS`, `DIFFS` (the directions d1, d2, d3 of Table 11),
`random_keys(n, rng)`, `encrypt(p, key, nr)`, `make_train_data_1st_order / _2nd_order / _3rd_order`, and
`ciphertexts(n, nr, order)` (the raw ciphertext words of the same samples). A sample with label 1 is the
structure of 2^k plaintexts p ⊕ (XOR of a subset of d1..dk); a sample with label 0 is 2^k independent
random plaintexts; all 2^k plaintexts of a sample are encrypted under one fresh random key.

| File | Content |
|---|---|
| `common.py` | GF(2^4) arithmetic, cell and S-box helpers, the generic data generator |
| `beanie.py` | BEANIE: nr − 1 full rounds, a last round without MixColumns, a final key; independent random round keys |
| `led.py` | LED-64 |
| `midori.py` | Midori64 |
| `mantis.py` | MANTIS_r: round r = MANTIS_r (r forward rounds, middle layer, r backward rounds), random tweak per sample |
| `skinny.py` | SKINNY-64-128; `undo_keyfree_end` undoes MixColumns, ShiftRows and the S-boxes of rows 2–3 of the last round |
| `craft.py` | CRAFT, random tweak per sample; `undo_keyfree_end` undoes SubBox, PermuteNibbles and MixColumn of the last round |
| `present.py` | PRESENT-80 |
| `gift.py` | GIFT-64-128 |
| `exchanged.py` | the six MixColumns-exchange variants of Table 4 (a cipher with only its matrix replaced) |
| `check.py` | self-test |

### `diffusion/`

| File | Content |
|---|---|
| `full_diffusion.py` | active-bit propagation of Definition 1 with exact bit dependencies of every layer |

### `walsh_energy/`

| File | Content |
|---|---|
| `walsh_energy.py` | Algorithm 1: baseline-subtracted energies for weight 1 and weight ≤ 2, orders 1–4, any N and threshold factor, optional undoing of the key-free end |
| `noise_level_check.py` | Monte Carlo check of σ0 = 2√M/N |
| `other_masks.py` | weight-3 diagonal masks and weight-≤2 masks on the ciphertext pair |

### `walsh_distinguishers/`

| File | Content |
|---|---|
| `walsh_classifiers.py` | Walsh-LLR (no training) and logistic regression on the bits of the difference, its Hamming weight and the 100 strongest weight-2 products (Algorithm 3) |
| `key_recovery_core.py` | attack engine (Algorithm 2): calibration, partial decryption, scoring, unique-best ranking |
| `key_recovery.py` | per-cipher description of the last round and the key components, the settings of Table 10, command line |

In the key recovery, Walsh-LLR uses all bits of the difference, and logistic regression is fitted per key
component on the bits it determines and their pairwise products. Rounds are given as the distinguisher
round d; the attack is on d + 1 rounds, except CRAFT (d + 2: its key-free last round is undone without a
key guess, so d = r − 1 of the paper) and MANTIS (MANTIS_d: the last backward round is attacked). Each
setting is calibrated once (seed 0, 5·10^5 samples) and attacked under 20 keys (seeds 1001–1020).

### `feistel/`

| File | Content |
|---|---|
| `twin_ciphers.py` | the nine constructions of Section 6 (SPN / two-branch Feistel / four-branch Type-II GFN with the SKINNY, MANTIS or LED matrix), data generator |
| `twine_shuffle.py` | TWINE with five block shuffles, data generator, DRmax and AS_D (exact search over truncated differences) |
| `feistel_analysis.py` | r_FD, Walsh energy and r_N^(≤2), the input-difference rule, DRmax and AS_D |

## Notes

* Cells are numbered from the most significant nibble (cell 0); differences are written as integers in this order.
* The data are random, so energies and accuracies vary slightly from run to run; `--seed` fixes them. The
  collapse rounds of Table 5 are reproduced exactly at N = 200,000. Borderline cases can move by one round
  between runs: for example, the weight-≤2 energy of PRESENT at third order and round 6 lies within a few σ0
  of the threshold.
* Approximate run times are given with the commands in "How to run".
