"""Stage 17: Galileo E6 – codes, secondary codes, band and constants.

Sources: Galileo E6-B/C Codes Technical Note, issue 1 (January 2019), and the
Galileo HAS SIS ICD, issue 1.0, section 2 (C/NAV on E6-B).

E6 (1278.75 MHz) carries the open components

* **E6-B** with the C/NAV message (has): 1000 symbols/s, one symbol per 1-ms
  code period, no secondary code – as BeiDou B2b,
* **E6-C**, a data-free pilot with a 100-chip secondary code per satellite
  (CS100n, one chip per 1-ms code period, 100 ms).

Both are BPSK(5) with memory codes of 5115 chips at 5.115 Mchip/s (e6codes,
from the Technical Note): code n for SVID n, E6-B and E6-C on the same carrier
phase with opposite sign, s = (e_B − e_C)/√2 (the encrypted E6-A of the PRS is
not used). The Technical Note warns that E6-C may be encrypted in future; the
channel then simply stays on E6-B.

The band recording (bands.py): 1278.75 MHz, 12 MS/s, filter 10 MHz – the main
lobe of ±5.115 MHz fits.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import e6codes

F_E6 = 1278.75e6
F_CHIP = 5.115e6
CODE_LEN = 5115
PERIOD_MS = 1
F_CENTER = F_E6                 # centre of the band recording (the E6 band)
FS_BAND = 12e6
FILTER_HZ = 10e6
# live (stage 17): the HAS pages need no precise ranging. 6 MS/s with a 5-MHz filter
# decoded every page of the real recording (60 s, C/N0 within 1 dB of 12 MS/s) and
# halves the load, which at 12 MS/s next to the L1 receiver exceeded one process
FS_LIVE = 6e6
FILTER_LIVE = 5e6
PPM_REF = F_E6                  # carrier for the code Doppler and the ppm conversion
SYMBOL_MS = 1                   # C/NAV symbol (1000 sps)
PRNS = tuple(range(1, 37))
N_CODES = 50


def _chips(hexstr: str, n: int) -> np.ndarray:
    bits = np.unpackbits(np.frombuffer(bytes.fromhex(hexstr + "0" * (len(hexstr) % 2)),
                                       dtype=np.uint8))
    return bits[:n].astype(np.int8)


@lru_cache(maxsize=128)
def code_bits(prn: int, comp: str = "B") -> np.ndarray:
    """Chips (0/1) of the E6-B or E6-C primary code number 1–50."""
    if not 1 <= prn <= N_CODES:
        raise ValueError(f"E6 code {prn} outside 1–{N_CODES}")
    table = e6codes.E6B if comp == "B" else e6codes.E6C
    bits = _chips(table[prn - 1], CODE_LEN)
    bits.setflags(write=False)
    return bits


def code(prn: int, comp: str = "B") -> np.ndarray:
    """Chips as ±1 (logic 0 → +1)."""
    return (1 - 2 * code_bits(prn, comp)).astype(np.float32)


@lru_cache(maxsize=64)
def secondary_c(prn: int) -> np.ndarray:
    """Secondary code of E6-C as ±1 (100 chips, one per 1-ms period)."""
    return (1 - 2 * _chips(e6codes.CS100[prn - 1], 100)).astype(np.float32)


def sampled_code(prn: int, fs: float, n: int, code_phase: float = 0.0,
                 comp: str = "B") -> np.ndarray:
    chips = code_phase + np.arange(n) * (F_CHIP / fs)
    return code(prn, comp)[np.floor(chips).astype(np.int64) % CODE_LEN]


def replicas(prn: int, fs: float, n: int) -> np.ndarray:
    """Search replicas: E6-B and E6-C (powers added)."""
    return np.stack([sampled_code(prn, fs, n, comp="B"), sampled_code(prn, fs, n, comp="C")])


def acq_params(fs: float = FS_BAND, ms: int = 20, **kw):
    """Acquisition settings for E6: 1 ms blocks, E1–E36. 20 ms by default: half
    the power per component, and the data change sign often (1000 sps)."""
    from .acquisition import AcqParams
    kw.setdefault("prns", PRNS)
    return AcqParams(fs=fs, ms=ms, system="e6", **kw)
