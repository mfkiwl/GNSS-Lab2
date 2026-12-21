"""Stage 17: tracking of Galileo E6 (data E6-B, pilot E6-C).

A C/NAV symbol lasts one code period (1 ms) and E6-B has no secondary code:
nothing to synchronise on the data – as BeiDou B2b (b2btracking). From the
first moment the 100-chip secondary code of the pilot E6-C is looked for;
once found the loops follow the pilot over 20 ms (TrackParams.pilot). E6-C
lies on the carrier phase of E6-B with opposite sign.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Optional

import numpy as np

from . import e6
from .tracking import ChannelTracker


class E6Tracker(ChannelTracker):
    SYSTEM = "e6"
    SYNC_PERIOD = e6.SYMBOL_MS
    CODE_LENGTH = e6.CODE_LEN
    CHIP_RATE = e6.F_CHIP
    CARRIER = e6.F_E6
    PILOT_TURN = -1.0                  # s = (e_B − e_C)/√2: the pilot onto +I

    def __init__(self, source, start, par, capacity: int = 0, window_ms=None):
        if par.coh_ms != 1:
            par = replace(par, coh_ms=1)
        super().__init__(source, start, par, capacity, window_ms)

    def _code(self, prn: int) -> np.ndarray:
        return e6.code(prn, "B")

    def _pilot(self, prn: int) -> Optional[tuple]:
        return e6.code(prn, "C"), e6.secondary_c(prn)

    def _boundary(self, hist: np.ndarray) -> Optional[int]:
        return 0
