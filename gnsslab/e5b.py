"""Stage 14: Galileo E5b – codes, secondary codes, band and constants.

Source: Galileo OS SIS ICD, issue 2.3 (December 2026), sections 2.3, 3.2–3.6.

E5b (1207.14 MHz) is the upper half of the AltBOC E5 signal. Received on its
own it is a QPSK signal like E5a: two components of equal power in quadrature,

* **E5b-I** with the I/NAV data, the message of E1-B (inav): 125 bit/s,
  rate-½ convolutional code → 250 symbols/s; every 4-ms symbol is multiplied
  by the 4-chip secondary code CS4 = 1110 (one chip per 1-ms code period, the
  same for all satellites),
* **E5b-Q**, a data-free pilot with a 100-chip secondary code per satellite
  (CS100 number 50 + SVID).

Codes. As for E5a (see there for the conventions): 10230 chips at
10.23 Mchip/s, the sum of two 14-stage shift registers; feedback taps 64021
and 51445 (E5b-I) or 43143 (E5b-Q), table 16, start values of register 2 in
tables 19 and 20. The tables also give the first 24 chips – the tests compare
all 100 codes.

GNSS-Lab follows the pilot (e5btracking), or E5b-I alone (CS4 found from the sign
changes, 4-ms symbols) as long as the pilot is not found.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .e5a import REGISTER, _register

F_E5B = 1207.14e6
F_CHIP = 10.23e6
CODE_LEN = 10230
PERIOD_MS = 1
F_CENTER = F_E5B                # centre of the band recording (the E5b band)
FS_BAND = 20e6
FILTER_HZ = 20e6
PPM_REF = F_E5B                 # carrier for the code Doppler and the ppm conversion
SYMBOL_MS = 4                   # I/NAV symbol (250 sps)
PRNS = tuple(range(1, 37))
N_CODES = 50
TAPS_1 = 0o64021
TAPS_2 = {"I": 0o51445, "Q": 0o43143}

CS4 = np.array([1, 1, 1, 0], dtype=np.int8)
CS4_SIGN = (1 - 2 * CS4).astype(np.float32)

# base register 2 start value (octal) and the first 24 chips (hex), table 19
START_I = {
    1: (0o07220, 0xC5BEA1), 2: (0o26047, 0x4F6248), 3: (0o00252, 0xFD5488), 4: (0o17166, 0x86277B),
    5: (0o14161, 0x9E39D5), 6: (0o02540, 0xEA7EDE), 7: (0o01537, 0xF28321), 8: (0o26023, 0x4FB0C9),
    9: (0o01725, 0xF0AB64), 10: (0o20637, 0x79833B), 11: (0o02364, 0xEC2D91), 12: (0o27731, 0x409B11),
    13: (0o30640, 0x397E16), 14: (0o34174, 0x1E0FCD), 15: (0o06464, 0xCB2F5A), 16: (0o07676, 0xC1079A),
    17: (0o32231, 0x2D9BC6), 18: (0o10353, 0xBC5146), 19: (0o00755, 0xF848B0), 20: (0o26077, 0x4F01E8),
    21: (0o11644, 0xB16C9B), 22: (0o11537, 0xB2827D), 23: (0o35115, 0x16C809), 24: (0o20452, 0x7B570F),
    25: (0o34645, 0x1969C0), 26: (0o25664, 0x512FA9), 27: (0o21403, 0x73F36B), 28: (0o32253, 0x2D5317),
    29: (0o02337, 0xEC8390), 30: (0o30777, 0x380374), 31: (0o27122, 0x46B4DE), 32: (0o22377, 0x6C01D9),
    33: (0o36175, 0x0E0BB6), 34: (0o33075, 0x2708C7), 35: (0o33151, 0x265B55), 36: (0o13134, 0xA68E1C),
    37: (0o07433, 0xC3916E), 38: (0o10216, 0xBDC595), 39: (0o35466, 0x1327D0), 40: (0o02533, 0xEA921F),
    41: (0o05351, 0xD45869), 42: (0o30121, 0x3EB98A), 43: (0o14010, 0x9FDE16), 44: (0o32576, 0x2A04CA),
    45: (0o30326, 0x3CA56F), 46: (0o37433, 0x03928A), 47: (0o26022, 0x4FB5B9), 48: (0o35770, 0x101EC7),
    49: (0o06670, 0xC91D4F), 50: (0o12017, 0xAFC22B),
}
# the same for E5b-Q, table 20
START_Q = {
    1: (0o03331, 0xE49AF0), 2: (0o06143, 0xCE701F), 3: (0o25322, 0x54B709), 4: (0o23371, 0x641AB1),
    5: (0o00413, 0xFBD0AE), 6: (0o36235, 0x0D8BC9), 7: (0o17750, 0x805FA5), 8: (0o04745, 0xD86BA0),
    9: (0o13005, 0xA7E921), 10: (0o37140, 0x067E55), 11: (0o30155, 0x3E4B58), 12: (0o20237, 0x7D82FB),
    13: (0o03461, 0xE33BC2), 14: (0o31662, 0x31372C), 15: (0o27146, 0x46676F), 16: (0o05547, 0xD2613E),
    17: (0o02456, 0xEB443C), 18: (0o30013, 0x3FD0B1), 19: (0o00322, 0xFCB7CF), 20: (0o10761, 0xB83815),
    21: (0o26767, 0x48224A), 22: (0o36004, 0x0FEE25), 23: (0o30713, 0x38D33B), 24: (0o07662, 0xC135B9),
    25: (0o21610, 0x71DE13), 26: (0o20134, 0x7E8CFB), 27: (0o11262, 0xB536C3), 28: (0o10706, 0xB8E68C),
    29: (0o34143, 0x1E7272), 30: (0o11051, 0xB75B69), 31: (0o25460, 0x533F65), 32: (0o17665, 0x812B41),
    33: (0o32354, 0x2C4DE1), 34: (0o21230, 0x759E2C), 35: (0o20146, 0x7E6434), 36: (0o11362, 0xB43640),
    37: (0o37246, 0x05671B), 38: (0o16344, 0x8C6FE0), 39: (0o15034, 0x978D4E), 40: (0o25471, 0x5319BF),
    41: (0o25646, 0x516499), 42: (0o22157, 0x6E4292), 43: (0o04336, 0xDC86A3), 44: (0o16356, 0x8C46BE),
    45: (0o04075, 0xDF0B03), 46: (0o02626, 0xE9A5B2), 47: (0o11706, 0xB0E553), 48: (0o37011, 0x07DBAC),
    49: (0o27041, 0x4778E4), 50: (0o31024, 0x37AF4F),
}
# secondary codes of E5b-Q: CS100 number 50 + n for code number n, tables 23/24
CS100 = {
    1: "CFF914EE3C6126A49FD5E5C94", 2: "FC317C9A9BF8C6038B5CADAB3", 3: "A2EAD74B6F9866E414393F239",
    4: "72F2B1180FA6B802CB84DF997", 5: "13E3AE93BC52391D09E84A982", 6: "77C04202B91B22C6D3469768E",
    7: "FEBC592DD7C69AB103D0BB29C", 8: "0B494077E7C66FB6C51942A77", 9: "DD0E321837A3D52169B7B577C",
    10: "43DEA90EA6C483E7990C3223F", 11: "0366AB33F0167B6FA979DAE18", 12: "99CCBBFAB1242CBE31E1BD52D",
    13: "A3466923CEFDF451EC0FCED22", 14: "1A5271F22A6F9A8D76E79B7F0", 15: "3204A6BB91B49D1A2D3857960",
    16: "32F83ADD43B599CBFB8628E5B", 17: "3871FB0D89DB77553EB613CC1", 18: "6A3CBDFF2D64D17E02773C645",
    19: "2BCD09889A1D7FC219F2EDE3B", 20: "3E49467F4D4280B9942CD6F8C", 21: "658E336DCFD9809F86D54A501",
    22: "ED4284F345170CF77268C8584", 23: "29ECCE910D832CAF15E3DF5D1", 24: "456CCF7FE9353D50E87A708FA",
    25: "FB757CC9E18CBC02BF1B84B9A", 26: "5686229A8D98224BC426BC7FC", 27: "700A2D325EA14C4B7B7AA8338",
    28: "1210A330B4D3B507D854CBA3F", 29: "438EE410BD2F7DBCDD85565BA", 30: "4B9764CC455AE1F61F7DA432B",
    31: "BF1F45FDDA3594ACF3C4CC806", 32: "DA425440FE8F6E2C11B8EC1A4", 33: "EE2C8057A7C16999AFA33FED1",
    34: "2C8BD7D8395C61DFA96243491", 35: "391E4BB6BC43E98150CDDCADA", 36: "399F72A9EADB42C90C3ECF7F0",
    37: "93031FDEA588F88E83951270C", 38: "BA8061462D873705E95D5CB37", 39: "D24188F88544EB121E963FD34",
    40: "D5F6A8BB081D8F383825A4DCA", 41: "0FA4A205F0D76088D08EAF267", 42: "272E909FAEBC65215E263E258",
    43: "3370F35A674922828465FC816", 44: "54EF96116D4A0C8DB0E07101F", 45: "DE347C7B27FADC48EF1826A2B",
    46: "01B16ECA6FC343AE08C5B8944", 47: "1854DB743500EE94D8FC768ED", 48: "28E40C684C87370CD0597FAB4",
    49: "5E42C19717093353BCAAF4033", 50: "64310BAD8EB5B36E38646AF01",
}


@lru_cache(maxsize=1)
def _register_1() -> np.ndarray:
    return _register(TAPS_1, (1 << REGISTER) - 1, CODE_LEN)


@lru_cache(maxsize=128)
def code_bits(prn: int, comp: str = "I") -> np.ndarray:
    """Chips (0/1) of the E5b-I or E5b-Q primary code number 1–50."""
    table = START_I if comp == "I" else START_Q
    if prn not in table:
        raise ValueError(f"E5b code {prn} outside 1–{N_CODES}")
    bits = _register_1() ^ _register(TAPS_2[comp], table[prn][0], CODE_LEN)
    bits.setflags(write=False)
    return bits


def code(prn: int, comp: str = "I") -> np.ndarray:
    """Chips as ±1 (logic 0 → +1)."""
    return (1 - 2 * code_bits(prn, comp)).astype(np.float32)


def first_chips_hex(prn: int, comp: str = "I") -> str:
    """The first 24 chips as hex, as in tables 19/20."""
    return "%06X" % int("".join(str(int(b)) for b in code_bits(prn, comp)[:24]), 2)


@lru_cache(maxsize=64)
def secondary_q(prn: int) -> np.ndarray:
    """Secondary code of E5b-Q as ±1 (100 chips, one per 1-ms period)."""
    bits = np.array([int(b) for b in f"{int(CS100[prn], 16):0100b}"], dtype=np.int8)
    return (1 - 2 * bits).astype(np.float32)


def sampled_code(prn: int, fs: float, n: int, code_phase: float = 0.0,
                 comp: str = "I") -> np.ndarray:
    chips = code_phase + np.arange(n) * (F_CHIP / fs)
    return code(prn, comp)[np.floor(chips).astype(np.int64) % CODE_LEN]


def replicas(prn: int, fs: float, n: int) -> np.ndarray:
    """Search replicas: E5b-I and E5b-Q (powers added)."""
    return np.stack([sampled_code(prn, fs, n, comp="I"), sampled_code(prn, fs, n, comp="Q")])


def acq_params(fs: float = FS_BAND, ms: int = 10, **kw):
    """Acquisition settings for E5b: 1 ms blocks, E1–E36."""
    from .acquisition import AcqParams
    kw.setdefault("prns", PRNS)
    return AcqParams(fs=fs, ms=ms, system="e5b", **kw)
