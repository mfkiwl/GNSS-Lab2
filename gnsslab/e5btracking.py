"""Stage 14: tracking of Galileo E5b (data E5b-I, pilot E5b-Q).

The channel of GPS L5 (l5tracking) with the E5b-I code, the E5b carrier for
the code Doppler aiding and the 4-chip secondary code 1110 on every 4-ms
I/NAV symbol; coherent integration over at most one symbol (1, 2 or 4 ms).
From the first moment the 100-chip secondary code of E5b-Q is looked for;
once it is found the loops follow the pilot over 20 ms (TrackParams.pilot).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Optional

import numpy as np

from . import e5b
from .l5tracking import nh_boundary
from .tracking import ChannelTracker


class E5bTracker(ChannelTracker):
    SYSTEM = "e5b"
    SYNC_PERIOD = e5b.SYMBOL_MS
    CODE_LENGTH = e5b.CODE_LEN
    CHIP_RATE = e5b.F_CHIP
    CARRIER = e5b.F_E5B
    SECONDARY = e5b.CS4_SIGN

    def __init__(self, source, start, par, capacity: int = 0, window_ms=None):
        if par.coh_ms not in (1, 2, 4):
            par = replace(par, coh_ms=4)
        super().__init__(source, start, par, capacity, window_ms)

    def _code(self, prn: int) -> np.ndarray:
        return e5b.code(prn, "I")

    def _pilot(self, prn: int) -> Optional[tuple]:
        return e5b.code(prn, "Q"), e5b.secondary_q(prn)

    def _boundary(self, hist: np.ndarray) -> Optional[int]:
        return nh_boundary(hist, e5b.CS4)
