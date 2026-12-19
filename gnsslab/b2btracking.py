"""Stage 14: tracking of BeiDou B2b (B2b_I).

A symbol of B-CNAV3 lasts one code period (1 ms) and there is no secondary
code: nothing to synchronise – the channel changes to the PLL as soon as the
FLL has settled, and the PLL works on single code periods.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Optional

import numpy as np

from . import b2b
from .tracking import ChannelTracker


class B2bTracker(ChannelTracker):
    SYSTEM = "b2b"
    SYNC_PERIOD = b2b.SYMBOL_MS
    CODE_LENGTH = b2b.CODE_LEN
    CHIP_RATE = b2b.F_CHIP
    CARRIER = b2b.F_B2B

    def __init__(self, source, start, par, capacity: int = 0, window_ms=None):
        if par.coh_ms != 1:
            par = replace(par, coh_ms=1)
        super().__init__(source, start, par, capacity, window_ms)

    def _code(self, prn: int) -> np.ndarray:
        return b2b.code(prn)

    def _boundary(self, hist: np.ndarray) -> Optional[int]:
        return 0
