"""Stage 19: BeiDou B3I – ranging codes and signal constants.

Source: BDS-SIS-ICD-B3I-1.0 (China Satellite Navigation Office, February 2018).

B3I is sent by BeiDou-2 and BeiDou-3 (MEO, IGSO and GEO) on 1268.52 MHz: BPSK,
10.23 Mcps, 10230 chips (1 ms), 20.46 MHz wide (ICD 4.2). Its equipment group
delay is the reference of the satellite clock: the clock parameter a0 belongs to
B3I, so a B3I pseudorange needs no T_GD (4.2.10; B1I: T_GD1, B2I: T_GD2).

Code (4.3): a truncated Gold code of two 13-stage registers,
    G1(X) = 1 + X + X³ + X⁴ + X¹³
    G2(X) = 1 + X + X⁵ + X⁶ + X⁷ + X⁹ + X¹⁰ + X¹² + X¹³.
G1 starts with all ones and is reset after 8190 chips (state 1111111111100,
its last chip cut) and at every code start; G2 (period 8191) starts at a phase
of its own per satellite and runs on to the end of the 10230 chips. Table 4-1
gives that phase twice: as the number of shifts from the all-ones state and as
the register state – both agree for all 63 satellites with feedback into
stage 1 and output from stage 13 (the tests check it; the reciprocal
polynomial would not agree).

Messages (5): D1 (50 bit/s, with the 20-bit Neumann-Hoffman code) from the
MEO/IGSO satellites, D2 (500 bit/s) from the GEOs – the formats of B1I
(`d1nav`, `d2nav`).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .b1i import NH, NH_SIGN, BIT_MS, GEO_PRNS  # noqa: F401 – same as B1I (ICD 5.2.1)

F_CARRIER = 1268.52e6
F_B3I = F_CARRIER
PPM_REF = F_CARRIER
F_CHIP = 10.23e6
CODE_LEN = 10230
PERIOD_MS = 1
FS_BAND = 20e6                  # recording plan of the b3 band ('record --band b3')
FILTER_HZ = 20e6
FS_LIVE = 10e6                  # live: 10 MS/s with a 9 MHz filter (as the E5b band)
FILTER_LIVE = 9e6
PRNS = tuple(range(1, 64))
G1_TAPS = (1, 3, 4, 13)
G2_TAPS = (1, 5, 6, 7, 9, 10, 12, 13)

# Table 4-1: number of shifts of G2 from all ones, and the resulting start state
# (stages 1 … 13, left to right)
G2_INIT = {
    1: (4, "1010111111111"), 2: (11, "1111000101011"), 3: (13, "1011110001010"),
    4: (22, "1111111111011"), 5: (30, "1100100011111"), 6: (36, "1001001100100"),
    7: (44, "1111111010010"), 8: (48, "1110111111101"), 9: (88, "1010000000010"),
    10: (104, "0010000011011"), 11: (116, "1110101110000"), 12: (129, "0010110011110"),
    13: (376, "0110010010101"), 14: (418, "0111000100110"), 15: (458, "1000110001001"),
    16: (682, "1110001111100"), 17: (696, "0010011000101"), 18: (707, "0000011101100"),
    19: (1078, "1000101010111"), 20: (2069, "0001011011110"), 21: (2248, "0010000101101"),
    22: (2574, "0010110001010"), 23: (2596, "0001011001111"), 24: (2731, "0011001100010"),
    25: (4294, "0011101001000"), 26: (4436, "0100100101001"), 27: (4647, "1011011010011"),
    28: (4978, "1010111100010"), 29: (4986, "0001011110101"), 30: (1, "0111111111111"),
    31: (5209, "0110110001111"), 32: (5539, "1010110001001"), 33: (6061, "1001010101011"),
    34: (6488, "1100110100101"), 35: (7130, "1101001011101"), 36: (7165, "1111101110100"),
    37: (7403, "0010101100111"), 38: (5879, "1110100010000"), 39: (1681, "1101110010000"),
    40: (5080, "1101011001110"), 41: (5938, "1000000110100"), 42: (3983, "0101111011001"),
    43: (6208, "0110110111100"), 44: (7223, "1101001110001"), 45: (2996, "0011100100010"),
    46: (1814, "0101011000101"), 47: (6906, "1001111100110"), 48: (6144, "1111101001000"),
    49: (4713, "0000101001001"), 50: (7406, "1000010101100"), 51: (7264, "1111001001100"),
    52: (1766, "0100110001111"), 53: (5347, "0000000011000"), 54: (3515, "1000000000100"),
    55: (7951, "0011010100110"), 56: (7054, "1011001000110"), 57: (3884, "0111001111000"),
    58: (6067, "0010111001010"), 59: (4230, "1100111110110"), 60: (3803, "1001001000101"),
    61: (869, "0111000100000"), 62: (3683, "0011001000010"), 63: (1205, "0010001001110"),}


def _register(taps, start, n: int) -> np.ndarray:
    """Output of stage 13 for n chips; the feedback (XOR of the taps) enters stage 1."""
    s = list(start)
    out = np.empty(n, dtype=np.int8)
    for i in range(n):
        out[i] = s[12]
        fb = 0
        for t in taps:
            fb ^= s[t - 1]
        s = [fb] + s[:12]
    return out


def shifted_state(n: int) -> str:
    """G2 register state after n shifts from all ones (the second column of table 4-1)."""
    s = [1] * 13
    for _ in range(n):
        fb = 0
        for t in G2_TAPS:
            fb ^= s[t - 1]
        s = [fb] + s[:12]
    return "".join(map(str, s))


@lru_cache(maxsize=1)
def _g1() -> np.ndarray:
    r = _register(G1_TAPS, [1] * 13, 8190)
    return np.concatenate([r, r])[:CODE_LEN]


@lru_cache(maxsize=64)
def code_bits(prn: int) -> np.ndarray:
    """Chips (0/1) of the B3I code of PRN 1–63."""
    if prn not in G2_INIT:
        raise ValueError(f"B3I PRN {prn} outside 1–63")
    bits = _g1() ^ _register(G2_TAPS, [int(c) for c in G2_INIT[prn][1]], CODE_LEN)
    bits.setflags(write=False)
    return bits


def code(prn: int) -> np.ndarray:
    """Chips as ±1 (logic 0 → +1)."""
    return (1 - 2 * code_bits(prn)).astype(np.float32)


def octal(bits) -> str:
    return format(int("".join(str(int(b)) for b in bits), 2), "o")


def sampled_code(prn: int, fs: float, n: int, code_phase: float = 0.0,
                 chip_rate: float = F_CHIP) -> np.ndarray:
    chips = code_phase + np.arange(n) * (chip_rate / fs)
    return code(prn)[np.floor(chips).astype(np.int64) % CODE_LEN]


def replicas(prn: int, fs: float, n: int) -> np.ndarray:
    return sampled_code(prn, fs, n)[None, :]


def is_geo(prn: int) -> bool:
    return prn in GEO_PRNS


def acq_params(fs: float = FS_BAND, ms: int = 20, **kw):
    """Acquisition settings for B3I: 1 ms blocks summed non-coherently (the NH flips
    do not matter for that)."""
    from .acquisition import AcqParams
    kw.setdefault("prns", PRNS)
    return AcqParams(fs=fs, ms=ms, system="b3i", **kw)
