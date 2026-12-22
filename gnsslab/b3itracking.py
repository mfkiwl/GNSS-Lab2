"""Stage 19: tracking of BeiDou B3I – the B1I channel (b1itracking) with the B3I
code (10230 chips at 10.23 Mcps) and carrier: the same NH code on D1 (MEO/IGSO)
and the same 2-ms D2 bits on the GEOs."""

from __future__ import annotations

import numpy as np

from . import b3i
from .b1itracking import B1IGeoTracker, B1ITracker


class B3ITracker(B1ITracker):
    SYSTEM = "b3i"
    CODE_LENGTH = b3i.CODE_LEN
    CHIP_RATE = b3i.F_CHIP
    CARRIER = b3i.F_CARRIER

    def _code(self, prn: int) -> np.ndarray:
        return b3i.code(prn)


class B3IGeoTracker(B1IGeoTracker):
    SYSTEM = "b3i"
    CODE_LENGTH = b3i.CODE_LEN
    CHIP_RATE = b3i.F_CHIP
    CARRIER = b3i.F_CARRIER

    def _code(self, prn: int) -> np.ndarray:
        return b3i.code(prn)


def tracker_class(prn: int):
    return B3IGeoTracker if b3i.is_geo(prn) else B3ITracker
