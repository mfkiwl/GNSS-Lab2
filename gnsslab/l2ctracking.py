"""Stage 15: tracking of GPS L2C (data on CM, pilot CL).

The GPS channel (tracking.ChannelTracker) in steps of 1 ms, with another piece of
the code in every step: CM repeats after 20 steps, CL after 1500. The search
finds the start of the 20-ms CM period, which is also the start of a CNAV symbol
– no bit synchronisation is needed, the "bits" of the track are these symbols.

The position of CL is one of 75 CM periods. The first 200 ms are correlated
with all of them at once; from then on the loops follow CL over 20 ms
(TrackParams.pilot). Without the pilot the PLL integrates CM over up to 20 ms.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from . import l2c
from .tracking import ChannelTracker


class L2cTracker(ChannelTracker):
    SYSTEM = "l2c"
    SYNC_PERIOD = l2c.SYMBOL_MS
    CODE_LENGTH = l2c.SLOTS_MS
    CHIP_RATE = l2c.F_CHIP
    CARRIER = l2c.F_L2
    PILOT_TURN = 1.0                   # CM and CL have the same carrier phase

    def _segments(self, prn: int) -> np.ndarray:
        return l2c.segments(prn, "CM")

    def _pilot_segments(self, prn: int) -> np.ndarray:
        return l2c.segments(prn, "CL")

    def _boundary(self, hist: np.ndarray) -> Optional[int]:
        return 0                       # the channel starts with a CM period
