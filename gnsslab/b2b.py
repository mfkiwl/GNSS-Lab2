"""Stage 14: BeiDou B2b – codes, band and constants.

Source: BDS-SIS-ICD-B2b-1.0 (China Satellite Navigation Office, July 2020),
sections 4 and 5.

B2b (1207.14 MHz, the E5b carrier) is sent by the BeiDou-3 satellites. The
ICD defines the I component of the MEO and IGSO satellites: **B2b_I**,
BPSK(10) with a 10230-chip code (1 ms) and the B-CNAV3 message (bcnav3) at
1000 symbols/s. One symbol lasts exactly one code period: there is no
secondary code, and no coherent integration beyond 1 ms. (The GEO satellites
send the PPP-B2b corrections here, a separate document: stage 18, `pppb2b`;
their codes are GEO_DATA below.)

Codes (section 5): Gold codes from two 13-stage registers, register 1 reset
after 8190 chips (as B2a): g1 = 1 + x + x⁹ + x¹⁰ + x¹³, g2 = 1 + x³ + x⁴ + x⁶ +
x⁹ + x¹² + x¹³. Register 1 starts with all ones, register 2 with the value of
table 5-1 (s2,1 … s2,13). The table also gives the first and last 24 chips:
the tests compare all 53 codes (PRN 6–58).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .b2a import _register, octal  # noqa: F401 – octal: notation of the code tables

F_B2B = 1207.14e6
F_CHIP = 10.23e6
CODE_LEN = 10230
PERIOD_MS = 1
F_CENTER = F_B2B                # centre of the band recording (the E5b band)
FS_BAND = 20e6
FILTER_HZ = 20e6
PPM_REF = F_B2B
SYMBOL_MS = 1                   # B-CNAV3 symbol (1000 sps)
PRNS = tuple(range(19, 59))     # BeiDou-3 MEO/IGSO
TAPS = ((1, 9, 10, 13), (3, 4, 6, 9, 12, 13))

# register 2 start values (s2,1 … s2,13), first and last 24 chips (octal), table 5-1
DATA = {
    6: ("1000110101110", "42471422", "44530033"),
    7: ("1000111101110", "42071026", "63454537"),
    8: ("1000111111011", "10070621", "52114120"),
    9: ("1001100101001", "32631660", "15654621"),
    10: ("1001111011010", "51031210", "12615765"),
    11: ("1010000110101", "24752203", "23740542"),
    12: ("1010001000100", "67353533", "07467654"),
    13: ("1010001010101", "25353617", "52575257"),
    14: ("1010001011011", "11351722", "55226274"),
    15: ("1010001011100", "61351343", "01160270"),
    16: ("1010010100011", "16550441", "50756326"),
    17: ("1010011110111", "04153547", "27542214"),
    18: ("1010100000001", "37651752", "10640254"),
    19: ("1010100111110", "40652553", "14350465"),
    20: ("1010110101011", "12451253", "57452211"),
    21: ("1010110110001", "34450664", "00071604"),
    22: ("1011001010011", "15313657", "10263607"),
    23: ("1011001100010", "56312563", "13020015"),
    24: ("1011010011000", "71510447", "47474176"),
    25: ("1011010110110", "44513562", "16076344"),
    26: ("1011011110010", "54112445", "55540654"),
    27: ("1011011111111", "00111432", "62507667"),
    28: ("1011100010010", "55610115", "63416213"),
    29: ("1011100111100", "60613030", "32014021"),
    30: ("1011110100001", "36410161", "43533653"),
    31: ("1011111001000", "73013021", "61313161"),
    32: ("1011111010100", "65010372", "03246551"),
    33: ("1011111101011", "12013173", "07756360"),
    34: ("1011111110011", "14011703", "01251744"),
    35: ("1100001010001", "35360744", "27367153"),
    36: ("1100010010100", "65561461", "77223601"),
    37: ("1100010110111", "04561533", "11666400"),
    38: ("1100100010001", "35661303", "35322566"),
    39: ("1100100011001", "31661552", "07107560"),
    40: ("1100110101011", "12463623", "46612101"),
    41: ("1100110110001", "34462214", "11231514"),
    42: ("1100111010010", "55062742", "50710211"),
    43: ("1101001010101", "25323543", "34555532"),
    44: ("1101001110100", "64320656", "03034702"),
    45: ("1101011001011", "13121550", "75766350"),
    46: ("1101101010111", "05221747", "50550432"),
    47: ("1110000110100", "64741521", "45030464"),
    48: ("1110010000011", "17540076", "01547030"),
    49: ("1110010001011", "13540627", "33762036"),
    50: ("1110010100011", "16541066", "57616221"),
    51: ("1110010101000", "72540775", "55327237"),
    52: ("1110100111011", "10640752", "16072557"),
    53: ("1110110010111", "05442537", "64716537"),
    54: ("1111001001000", "73301542", "21130334"),
    55: ("1111010010100", "65500312", "16343063"),
    56: ("1111010011001", "31503365", "21304050"),
    57: ("1111011011010", "51102623", "36574544"),
    58: ("1111011111000", "70100474", "31701764"),
}

# PPP-B2b_I of the BeiDou-3 GEO satellites (BDS-SIS-ICD-PPP-B2b-1.0, table 5-1): the
# same generator, own register 2 start values. PRN 1–5 are the BeiDou-2 GEO slots,
# 59–63 the BeiDou-3 GEOs (stage 18).
GEO_DATA = {
    1: ("1000000100101", "26773275", "01362377"),
    2: ("1000000110100", "64773151", "54270774"),
    3: ("1000010101101", "22571523", "41305112"),
    4: ("1000101001111", "03270234", "26377564"),
    5: ("1000101010101", "25271603", "71754171"),
    59: ("1111011111111", "00100015", "65447760"),
    60: ("1111110110101", "24402044", "14703362"),
    61: ("1111110111101", "20402615", "26526364"),
    62: ("0101110000101", "27426631", "23410705"),
    63: ("0101100111011", "10625632", "34572376"),
}
GEO_PRNS = (59, 60, 61, 62)


@lru_cache(maxsize=1)
def _register_1() -> np.ndarray:
    r1 = _register(TAPS[0], [1] * 13, 8190)
    return np.concatenate([r1, r1])[:CODE_LEN]             # reset after 8190 chips


@lru_cache(maxsize=64)
def code_bits(prn: int) -> np.ndarray:
    """Chips (0/1) of the B2b_I code: PRN 6–58 (B2b_I), 1–5 and 59–63 (PPP-B2b_I)."""
    row = DATA.get(prn) or GEO_DATA.get(prn)
    if row is None:
        raise ValueError(f"B2b PRN {prn} outside 1–63")
    bits = _register_1() ^ _register(TAPS[1], [int(c) for c in row[0]], CODE_LEN)
    bits.setflags(write=False)
    return bits


def code(prn: int) -> np.ndarray:
    """Chips as ±1 (logic 0 → +1, table 4-2)."""
    return (1 - 2 * code_bits(prn)).astype(np.float32)


def sampled_code(prn: int, fs: float, n: int, code_phase: float = 0.0) -> np.ndarray:
    chips = code_phase + np.arange(n) * (F_CHIP / fs)
    return code(prn)[np.floor(chips).astype(np.int64) % CODE_LEN]


def replicas(prn: int, fs: float, n: int) -> np.ndarray:
    """Search replica: the only component, B2b_I."""
    return sampled_code(prn, fs, n)[None, :]


def acq_params(fs: float = FS_BAND, ms: int = 20, **kw):
    """Acquisition settings for B2b: 1 ms blocks, BeiDou-3 MEO/IGSO PRNs. 20 ms by
    default: half the power of the two-component signals in the search, and
    the data change sign at about half of the code periods."""
    from .acquisition import AcqParams
    kw.setdefault("prns", PRNS)
    return AcqParams(fs=fs, ms=ms, system="b2b", **kw)
