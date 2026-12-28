"""Stages 9 and 21: tracking of GLONASS L1OF and L2OF (G2Tracker: other carriers).

The GLONASS channel is the GPS channel (tracking.ChannelTracker) with the
511-chip code at 0.511 Mchip/s, seen through the frequency offset of its
FDMA channel (glonass.ShiftedSource): the tracker itself then only follows
the Doppler, as for GPS.

Bit sync. The data (relative code, 20 ms bits) are added modulo 2 to a
100 Hz meander (10 ms high, 10 ms low): within every bit the sign changes
after 10 ms, at the bit start only when the data change. meander_sync finds
position, frequency and bit start from sums over 10 ms; the 0.3-s time mark at
the end of each string (30 chips of 10 ms) fits the same grid. From the bit start on
every prompt is multiplied by its meander chip (SECONDARY), so the PLL can
integrate coherently over up to 10 ms and 20-ms bits are formed as for GPS.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Optional, Tuple

import numpy as np

from . import g2, glonass as glo
from .tracking import ChannelTracker


SYNC_MS = 1000                # prompts for the start of the PLL (at most twice as many)
SYNC_SPAN_HZ = 100.0          # … looked for this far around the frequency of the search
SYNC_STEP_HZ = 20.0
SYNC_LIMIT = 14.0             # squared sums: peak against the mean
SYNC_PAIR = 1.5               # difference of the two pairings against its noise


def meander_sync(z: np.ndarray) -> Optional[Tuple[int, float]]:
    """(index of a bit start in z, 0…19; frequency [Hz]) from 1-ms prompts z, or None.

    For weak signals (28 to 31 dB-Hz): one prompt against the next is mostly noise, but the
    sign stays the same for the 10 ms of a meander chip. So all ten positions of the chips and
    all frequencies are tried with sums over 10 ms. Then the frequency exactly, from
    the squared sums (free of signs, a tone at twice the frequency), and which chip is the first
    of a bit: the two halves of a bit always have opposite signs, neighbours of
    different bits only every other time."""
    n = z.size // 10 - 1
    if n < 40:
        return None
    t = np.arange(z.size) * 1e-3
    freqs = np.arange(-SYNC_SPAN_HZ, SYNC_SPAN_HZ + 1, SYNC_STEP_HZ)
    rot = z * np.exp(-2j * np.pi * freqs[:, None] * t)
    c = np.concatenate([np.zeros((freqs.size, 1)), np.cumsum(rot, axis=1)], axis=1)
    start = np.arange(10)[:, None] + 10 * np.arange(n + 1)
    sums = c[:, start[:, 1:]] - c[:, start[:, :-1]]                # [frequency, position, chip]
    power = (np.abs(sums) ** 2).sum(axis=2)
    a, b = np.unravel_index(int(np.argmax(power)), power.shape)
    s = sums[a, b]
    tone = np.abs(np.fft.fft(s * s, 8 * n)) ** 2
    j = int(np.argmax(tone))
    if tone[j] < SYNC_LIMIT * tone.mean():
        return None
    f = float(np.fft.fftfreq(8 * n, 0.01)[j]) / 2
    s = s * np.exp(-2j * np.pi * f * 0.01 * np.arange(n))
    s = (s * np.exp(-0.5j * np.angle(np.sum(s * s)))).real         # signs on the real axis
    pair = s[:-1] * s[1:]
    first = -pair[0::2][:(n - 1) // 2].sum(), -pair[1::2][:(n - 1) // 2].sum()
    noise = np.sqrt(((n - 1) // 2)) * np.mean(s * s)
    if abs(first[0] - first[1]) < SYNC_PAIR * noise:
        return None
    return int((b + (10 if first[1] > first[0] else 0)) % 20), float(freqs[a]) + f


class GlonassTracker(ChannelTracker):
    SYSTEM = "glonass"
    SYNC_PERIOD = 20
    CODE_LENGTH = glo.CODE_LEN
    CHIP_RATE = glo.F_CHIP
    CARRIER = glo.F_BASE
    SECONDARY = glo.MEANDER
    BAND = glo                                           # module with carrier() and offset()
    LOCK_STEP_MS = 5                      # halves of a meander chip: weak signals (28 dB-Hz)

    def __init__(self, source, start, par, capacity: int = 0, window_ms=None,
                 fc: Optional[float] = None):
        fc = self.BAND.F_CENTER if fc is None else fc
        self.CARRIER = self.BAND.carrier(start.prn)            # code Doppler aiding per channel
        if par.coh_ms not in (1, 2, 5, 10):
            par = replace(par, coh_ms=10)               # coherent at most over one meander chip
        src = glo.ShiftedSource(source, self.BAND.offset(start.prn, fc), par.fs)
        super().__init__(src, start, par, capacity, window_ms)

    def _code(self, prn: int) -> np.ndarray:
        return glo.code(prn)

    def _exact_frequency(self, i: int, t_run: float) -> Optional[float]:
        self._start = None
        n = min(i + 1, 2 * SYNC_MS)
        if n < SYNC_MS or (self.k0 + i) % 100:                      # a new look every 100 ms
            return 0.0
        z = self._against_start(i, n)
        found = meander_sync(z)
        if found is None:
            return 0.0
        self._start = (self.k0 + i + 1 - n + found[0]) % self.SYNC_PERIOD
        return self.start.doppler + found[1]

    def _boundary(self, hist: np.ndarray) -> Optional[int]:
        return self._start


class G2Tracker(GlonassTracker):
    SYSTEM = "g2"
    CARRIER = g2.F_BASE
    BAND = g2
