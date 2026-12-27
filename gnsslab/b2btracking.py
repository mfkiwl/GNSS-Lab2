"""Stage 14: tracking of BeiDou B2b (B2b_I).

A symbol of B-CNAV3 lasts one code period (1 ms) and there is no secondary
code: nothing to synchronise – the channel changes to the PLL as soon as the
FLL has settled, and the PLL works on single code periods.

Weak signals (27 December 2026): from one period to the next the frequency is very noisy.
The assistance of the PLL by the FLL therefore did more harm than good and is off, and
the PLL starts with a frequency from the whole first second: squared, the prompts lose the
unknown symbols, a pure tone at twice the frequency is left.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Optional

import numpy as np

from . import b2b
from .tracking import ChannelTracker

EXACT_MS = 1000               # prompts for the frequency at the start of the PLL
EXACT_SPAN_HZ = 100.0         # … looked for this far around that of the search
EXACT_LIMIT = 14.0            # peak against the mean; noise alone: 1 in 1000 above it


class B2bTracker(ChannelTracker):
    SYSTEM = "b2b"
    SYNC_PERIOD = b2b.SYMBOL_MS
    CODE_LENGTH = b2b.CODE_LEN
    CHIP_RATE = b2b.F_CHIP
    CARRIER = b2b.F_B2B

    def __init__(self, source, start, par, capacity: int = 0, window_ms=None):
        super().__init__(source, start, replace(par, coh_ms=1, bn_fll=0.0), capacity, window_ms)

    def _exact_frequency(self, i: int, t_run: float) -> Optional[float]:
        n = EXACT_MS
        if i + 1 < n:
            return None
        waiting = t_run < self.par.settle_time + self.par.bitsync_max_ms / 1000 - 0.1
        if waiting and self.k % 100:                      # a new look every 100 ms
            return 0.0
        d = {key: self.data[key][i + 1 - n:i + 1]
             for key in ("ip", "qp", "carrier_phase", "f_carrier", "sample")}
        # phase of the signal in the middle of every period, against a constant frequency
        t = (d["sample"] - d["sample"][0]) / self.par.fs
        f0 = self.start.doppler
        phase = d["carrier_phase"] - d["carrier_phase"][0] + 0.5e-3 * d["f_carrier"] - f0 * t
        z = (d["ip"] + 1j * d["qp"]) * np.exp(2j * np.pi * phase)
        power = np.abs(np.fft.fft(z * z, 4 * n)) ** 2
        f = np.fft.fftfreq(4 * n, 1e-3) / 2
        near = np.abs(f) <= EXACT_SPAN_HZ
        j = int(np.argmax(np.where(near, power, 0.0)))
        if power[j] < EXACT_LIMIT * power.mean():
            return 0.0 if waiting else None
        return f0 + float(f[j])

    def _code(self, prn: int) -> np.ndarray:
        return b2b.code(prn)

    def _boundary(self, hist: np.ndarray) -> Optional[int]:
        return 0
