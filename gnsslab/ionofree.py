"""Stage 16: ionosphere-free combination of two bands.

The ionosphere delays a signal by I·(f_L1/f)²: on L2 by 1.65 times as much as on
L1, on L5 by 1.79 times. A satellite received on two bands – with two HackRFs,
for example GPS L1 on one and L2C or L5 on the other – therefore gives its
ionospheric delay away, and the combination

    P_IF = (γ·P1 − P2) / (γ − 1),     γ = (f1 / f2)²

is free of it (to first order, > 99.9 %). No model is needed, neither Klobuchar
nor a correction service. The price is noise: the code noise of both signals adds
up with the factors γ/(γ−1) and 1/(γ−1) – 2.98× that of one signal for L1/L2,
2.59× for L1/L5 – and so does multipath.

In the receiver the measurements are satellite times t_SV (P = c·(t_rx − t_SV)),
so the combination is formed on them, after each band's own satellite clock
correction (L1 C/A: −T_GD; L2C: −T_GD + ISC_L2C; L5: −T_GD + ISC_L5I5): what is
left of the group delays is ionosphere-free by the definition of T_GD. The new
measurement gets the id IF_ID + PRN, the orbit of the L1 message and no
ionosphere in its model (position.sat_model), and replaces the two single-band
measurements of that satellite. Its receiver clock differs from that of the
single-band rows by a combination of the hardware delays of both bands – one more
unknown when both kinds are used together (system "gps_if" in position.ISB_SYSTEMS).

Only GPS for now (L1 C/A with L2C or L5). Galileo E1 with E5a/E5b and BeiDou B1C
with B2a would work the same way, but need their own bias handling.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from . import navigation as nav
from . import position as po
from .constants import F_L1

#: noise of the combination against one signal, by second band
def _factors(f2: float) -> Tuple[float, float, float]:
    g = (F_L1 / f2) ** 2
    a, b = g / (g - 1.0), 1.0 / (g - 1.0)
    return g, a, b


def noise_factor(f2: float) -> float:
    """How much noisier the combination is than one signal (equal noise on both)."""
    _, a, b = _factors(f2)
    return (a * a + b * b) ** 0.5


def partner(i: int) -> Optional[int]:
    """The L1 id of a GPS L2C or L5 id (None for all others)."""
    if po.is_l2c(i):
        return i - po.L2C_ID
    if po.is_l5(i):
        return i - po.L5_ID
    return None


def if_eph(base: dict) -> dict:
    """Ephemeris of an ionosphere-free row: the L1 message (orbit, clock drift)."""
    return dict(base, system="gps_if", base=base)


def pairs(ids) -> List[Tuple[int, int]]:
    """(L1 id, second-band id) of the GPS satellites present on both bands."""
    have = set(ids)
    out = []
    for i in sorted(have):
        p = partner(i)
        if p is not None and p in have and 1 <= p <= 32:
            out.append((p, i))
    return sorted(out)


def combine_time(t1: float, eph1: dict, t2: float, eph2: dict, f2: float) -> float:
    """Ionosphere-free satellite time from the two band times [s]."""
    g, a, b = _factors(f2)
    c1 = t1 - nav.clock_correction(eph1, t1)
    c2 = t2 - nav.clock_correction(eph2, t2)
    return a * c1 - b * c2


def combine(meas: Dict[int, tuple], ephs: Dict[int, dict]) -> Tuple[Dict[int, tuple],
                                                                    Dict[int, dict], list]:
    """Replace each GPS satellite seen on L1 and on L2C/L5 by one ionosphere-free row.

    meas: {id: (t_SV, …)} – the first element is the satellite time; for the other
    elements of a pair the weaker (smoothed only if both are, lower C/N0) is kept.
    Returns (new meas, new ephs, [(L1 id, second id, IF id)])."""
    out = dict(meas)
    eph_out = dict(ephs)
    done = []
    for p1, p2 in pairs(meas):
        if p1 not in ephs or p2 not in ephs:
            continue
        f2 = po.carrier_hz(p2)
        m1, m2 = meas[p1], meas[p2]
        t = combine_time(m1[0], ephs[p1], m2[0], ephs[p2], f2)
        rest = tuple(_weaker(x, y) for x, y in zip(m1[1:], m2[1:]))
        i = po.IF_ID + p1
        out.pop(p1)
        out.pop(p2)
        out[i] = (t,) + rest
        eph_out[i] = dict(if_eph(ephs[p1]), if_noise=noise_factor(f2))
        done.append((p1, p2, i))
    return out, eph_out, done


def _weaker(x, y):
    if isinstance(x, bool) or isinstance(y, bool):
        return bool(x) and bool(y)
    if x is None or y is None:
        return x if y is None else y
    return min(x, y)
