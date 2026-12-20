"""Stage 15: GPS L2C – the civil signal on L2 (1227.60 MHz).

Sources: IS-GPS-200, sections 3.2.1.4, 3.2.1.5, 3.3.2.4 and table 3-IIa; the
initial register states below were read from two open source receivers
(PocketSDR: CM and CL; GNSS-SDR: CM, identical). The states that the
generator reaches at the end of the codes agree with the table for the PRNs
checked in the tests.

Signal. Two codes of 511.5 kchip/s take turns chip by chip, so that the
signal has 1.023 Mchip/s in one phase (BPSK):

* **L2 CM** ("moderate"): 10 230 chips = 20 ms, multiplied by the CNAV
  symbols (25 bit/s, rate ½ → 50 symbols/s: one symbol per CM period),
* **L2 CL** ("long"): 767 250 chips = 1.5 s = 75 CM periods, without data – the
  pilot.

Each has half of the power. The CM chip comes first. CL starts together with
a CM period, at multiples of 1.5 s of the GPS week.

Both codes come from the same 27-stage shift register (polynomial 1112225171
octal), short-cycled: after 10 230 or 767 250 chips it starts again from the
initial state of the satellite.

In this module a "chip" is a time slot of 1/1.023 µs: CM fills the even slots,
CL the odd ones, the other slots are zero. A CM period has 20 460 slots. The
tracker works in pieces of 1 ms = 1023 slots, like for C/A.

Not every GPS satellite sends L2C (Block IIR-M and later do).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

F_L2 = 1227.60e6
F_CHIP = 1.023e6                 # slots per second (CM and CL together)
CODE_LEN = 20460                 # slots of one CM period
PERIOD_MS = 20
SLOTS_MS = 1023                  # slots per ms
F_CENTER = F_L2
FS_BAND = 4e6
PPM_REF = F_L2                   # carrier for the code Doppler and the ppm conversion
SYMBOL_MS = 20                   # CNAV symbol (50 sps) = one CM period
PRNS = tuple(range(1, 33))
CM_LEN, CL_LEN = 10230, 767250
CL_PERIODS = 75                  # CM periods per CL period
CL_MS = 1500
FS_SEARCH = 2.048e6              # the search works at this rate (the main lobe is ±1.023 MHz)
DOPPLER_MAX = 7800.0              # ±10 kHz on L1, scaled to this carrier
DOPPLER_STEP = 25.0              # [Hz], for 20 ms coherent integration

FEEDBACK = 0o445112474           # register taps, shifted right, output = lowest bit

CM_INIT = (
    0o742417664, 0o756014035, 0o002747144, 0o066265724, 0o601403471, 0o703232733, 0o124510070,
    0o617316361, 0o047541621, 0o733031046, 0o713512145, 0o024437606, 0o021264003, 0o230655351,
    0o001314400, 0o222021506, 0o540264026, 0o205521705, 0o064022144, 0o120161274, 0o044023533,
    0o724744327, 0o045743577, 0o741201660, 0o700274134, 0o010247261, 0o713433445, 0o737324162,
    0o311627434, 0o710452007, 0o722462133, 0o050172213)
CL_INIT = (
    0o624145772, 0o506610362, 0o220360016, 0o710406104, 0o001143345, 0o053023326, 0o652521276,
    0o206124777, 0o015563374, 0o561522076, 0o023163525, 0o117776450, 0o606516355, 0o003037343,
    0o046515565, 0o671511621, 0o605402220, 0o002576207, 0o525163451, 0o266527765, 0o006760703,
    0o501474556, 0o743747443, 0o615534726, 0o763621420, 0o720727474, 0o700521043, 0o222567263,
    0o132765304, 0o746332245, 0o102300466, 0o255231716)


def register(state: int, n: int) -> tuple:
    """n output chips (0/1) from a register state, and the state at the last chip."""
    out = np.empty(n, dtype=np.int8)
    s = last = state
    for i in range(n):
        last = s
        bit = s & 1
        out[i] = bit
        s = (s >> 1) ^ (FEEDBACK if bit else 0)
    return out, last


@lru_cache(maxsize=80)
def code_bits(prn: int, comp: str = "CM") -> np.ndarray:
    """Chips (0/1) of the CM (10 230) or CL code (767 250) of PRN 1–32."""
    if not 1 <= prn <= 32:
        raise ValueError(f"L2C PRN {prn} outside 1–32")
    bits, _ = register((CM_INIT if comp == "CM" else CL_INIT)[prn - 1],
                       CM_LEN if comp == "CM" else CL_LEN)
    bits.setflags(write=False)
    return bits


@lru_cache(maxsize=80)
def code(prn: int, comp: str = "CM") -> np.ndarray:
    """The code in slots: ±1 (logic 0 → +1) in its own slots, 0 in those of the other
    code. CM: 20 460 slots (20 ms), CL: 1 534 500 slots (1.5 s)."""
    chips = 1 - 2 * code_bits(prn, comp)
    out = np.zeros(2 * chips.size, dtype=np.float32)
    out[0 if comp == "CM" else 1::2] = chips
    out.setflags(write=False)
    return out


@lru_cache(maxsize=80)
def segments(prn: int, comp: str = "CM", margin: int = 2) -> np.ndarray:
    """The code in rows of 1 ms [20 or 1500, 1023 + 2·margin]; the margins hold the
    neighbouring slots (early and late correlators reach across the edges)."""
    c = code(prn, comp)
    rows = c.size // SLOTS_MS
    ext = np.concatenate([c[-margin:], c, c[:margin]])
    out = np.lib.stride_tricks.sliding_window_view(ext, SLOTS_MS + 2 * margin)[::SLOTS_MS]
    assert out.shape[0] == rows
    return np.ascontiguousarray(out)


def sampled_code(prn: int, fs: float, n: int, code_phase: float = 0.0,
                 comp: str = "CM") -> np.ndarray:
    c = code(prn, comp)
    slots = code_phase + np.arange(n) * (F_CHIP / fs)
    return c[np.floor(slots).astype(np.int64) % c.size]


def replicas(prn: int, fs: float, n: int) -> np.ndarray:
    """Search replica: CM only. The position of CL is unknown (75 possibilities)."""
    return sampled_code(prn, fs, n)[None, :]


def z_threshold(ms: int, p: float = 1e-12) -> float:
    """Detection threshold (peak above the mean in σ) for ms/20 blocks of 20 ms.

    The power of few blocks does not scatter like a normal distribution: noise
    alone reaches 20 σ with one block. The threshold is set for one false
    detection in about a thousand full searches (10⁹ cells); p: probability per
    cell, for the search of one satellite at its known Doppler (10⁵ cells)."""
    from scipy.special import gammainccinv
    n = max(1, int(ms) // PERIOD_MS)
    return float((gammainccinv(n, p) - n) / np.sqrt(n))


def resample(iq: np.ndarray, fs: float) -> np.ndarray:
    """Whole 20-ms blocks at FS_SEARCH, band limited to ±1.024 MHz."""
    n_in = int(round(fs * PERIOD_MS / 1000))
    n_out = int(round(FS_SEARCH * PERIOD_MS / 1000))
    x = iq[:iq.size // n_in * n_in].reshape(-1, n_in)
    if n_in == n_out:
        return iq[:x.size]
    if n_in < n_out:
        raise ValueError(f"L2C needs at least {FS_SEARCH / 1e6:.2f} MS/s")
    from scipy.fft import fft, ifft
    X = fft(x, axis=1)
    h = n_out // 2
    Y = np.concatenate([X[:, :h], X[:, -h:]], axis=1) * (n_out / n_in)
    return ifft(Y, axis=1).astype(np.complex64).ravel()


def acq_params(fs: float = FS_BAND, ms: int = 100, **kw):
    """Acquisition settings for L2C: blocks of 20 ms, PRN 1–32.

    The blocks do not lie on the CNAV symbols: a sign change in the middle of a
    block cancels it. Several blocks are needed, 100 ms by default."""
    from .acquisition import AcqParams
    kw.setdefault("prns", PRNS)
    kw.setdefault("doppler_max", DOPPLER_MAX)
    kw["doppler_step"] = min(kw.get("doppler_step", DOPPLER_STEP), DOPPLER_STEP)
    ms = max(PERIOD_MS, int(ms) // PERIOD_MS * PERIOD_MS)
    kw.setdefault("z_threshold", z_threshold(ms))
    kw.setdefault("threshold", 3.0)
    return AcqParams(fs=fs, ms=ms, system="l2c", **kw)
