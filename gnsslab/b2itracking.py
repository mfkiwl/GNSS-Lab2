"""Stage 22: tracking of BeiDou B2I – the B1I channel (b1itracking) on another carrier."""

from __future__ import annotations

from . import b2i
from .b1itracking import B1IGeoTracker, B1ITracker


class B2ITracker(B1ITracker):
    SYSTEM = "b2i"
    CARRIER = b2i.F_CARRIER


class B2IGeoTracker(B1IGeoTracker):
    SYSTEM = "b2i"
    CARRIER = b2i.F_CARRIER


def tracker_class(prn: int):
    return B2IGeoTracker if b2i.is_geo(prn) else B2ITracker
