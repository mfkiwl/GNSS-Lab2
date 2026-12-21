"""Stage 16: two HackRFs at the same time, one position.

Each HackRF receives its own band (for example A on L1 with the old antenna,
B on L5, E5b or L2 with the multi-band antenna). Without a common clock every
device has its own crystal: its sample clock runs at its own rate, and the two
streams start at slightly different moments. Both see the same GPS time,
however, so the second stream can be tied to the first one by the signals
alone – no cable and no trigger are needed.

The tie. A sample of B is mapped to the time of A by

    t_B = t_A + Δ(t_A),     Δ(t) = Δ0 + δ · t,

with Δ0 the start offset of the two streams and δ = ε_B − ε_A the difference
of the two crystal errors. At an epoch, the pseudoranges of both devices go
into one least-squares solution with one more unknown, the clock of B against
the clock of A (position.solve, column "device"). If Δ is right, that clock is
zero; otherwise it is −c·(Δ − Δ_true), so Δ improves by b_B / c. Over many
epochs a straight line through the values gives Δ0 and δ. The hardware delay
of the second band (filters, cable) ends up in Δ0 – the satellites of B then
fit those of A, which is all the position needs.

Synchronised HackRFs (sync=True). With CLKOUT of one device on CLKIN of the
other both run on the same crystal: δ = 0 and only the constant Δ0 is left.
With the hardware trigger (hackrf_transfer -H) the streams also start on the
same sample, Δ0 is then the hardware delay alone. Note: a HackRF with a
PortaPack and a built-in TCXO may already use CLKIN; check before connecting.

Once tied, the channels of B are expressed in the sample frame of A
(to_frame): their code periods get the samples of A, their carrier frequency
and phase the clock of A (+ δ · f). What remains between the two devices is
their own synthesizer error – the estimator keeps one per device
(Estimator.lo_of). After that every stage (Kalman filter, carrier smoothing,
guard) treats the satellites of B like those of A.

A joint position needs at least 5 satellites (one unknown more than with one
HackRF) and at least one of them on each device.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import List, Optional, Sequence, Tuple

import numpy as np

from . import position as po
from .constants import C

#: unknowns of one tie epoch: position, clock of A, clock of B
MIN_SATS = 5
#: spread of the epoch values about the tie [m] up to which it is trusted
SPREAD_OK_M = 30.0


@dataclass
class Tie:
    """Time of the second HackRF against the first: t_B = t_A + Δ0 + δ·t_A."""
    delta0_s: float = 0.0           # start offset [s]
    rate: float = 0.0               # δ = ε_B − ε_A [dimensionless]
    sync: bool = False              # common clock: δ is 0 by construction
    epochs: int = 0                 # epochs the fit is based on
    spread_m: Optional[float] = None    # spread of the epoch values about the fit [m]
    points: List[Tuple[float, float]] = field(default_factory=list, repr=False)

    def delta(self, t_a: float) -> float:
        return self.delta0_s + self.rate * t_a

    @property
    def rate_ppm(self) -> float:
        return self.rate * 1e6

    def text(self) -> str:
        s = (f"second HackRF tied to the first: start offset {self.delta0_s * 1e3:+.3f} ms, "
             + ("common clock (synchronised)" if self.sync else
                f"crystal difference {self.rate_ppm:+.3f} ppm"))
        if self.epochs:
            s += f", {self.epochs} epochs"
        if self.spread_m is not None:
            s += f", spread {self.spread_m:.1f} m"
        if self.sync and not self.fits:
            s += (" – the offset does not stay constant: the two HackRFs are probably not "
                  "synchronised (check the clock cable, or leave out --sync)")
        return s

    @property
    def fits(self) -> bool:
        """The epoch values agree with the fitted line (within SPREAD_OK_M)."""
        return self.spread_m is None or self.spread_m <= SPREAD_OK_M


def _meas(chans: Sequence[po.Channel], s: float) -> List[Tuple[int, float]]:
    return [(k.prn, t) for k in chans if (t := k.t_sv(s)) is not None]


def tie_epoch(chans_a: Sequence[po.Channel], chans_b: Sequence[po.Channel],
              s_a: float, fs_a: float, fs_b: float, delta: float,
              corr: Optional[po.Corrections] = None, mask_deg: float = 5.0,
              iterations: int = 3) -> Optional[Tuple[float, float]]:
    """Δ at the A sample s_a, starting from the guess delta [s].

    Returns (Δ [s], RMS of the residuals [m]) or None (too few satellites, or
    the solution failed)."""
    corr = corr or po.Corrections()
    ephs = {k.prn: k.eph for k in list(chans_a) + list(chans_b)}
    t_a = s_a / fs_a
    for _ in range(iterations):
        ma = _meas(chans_a, s_a)
        mb = _meas(chans_b, (t_a + delta) * fs_b)
        meas = ma + mb
        if not ma or not mb:
            return None
        est = [e for e, u in zip(po.ISB_SYSTEMS, po._estimate_isb(meas, corr)) if u]
        if len(meas) < MIN_SATS + len(est):
            return None
        t_rx = max(t for _, t in meas) + 0.070
        try:
            x, b, bias, h, res, az_el, _ = po._least_squares(
                meas, ephs, t_rx, corr, est=est, device=[p for p, _ in mb])
        except np.linalg.LinAlgError:
            return None
        if not 6.0e6 < np.linalg.norm(x) < 7.0e6:
            return None
        delta += bias["device"] / C
    r = np.array(list(res.values()))
    return delta, float(np.sqrt(np.mean(r ** 2))) if len(r) else 0.0


def fit(points: Sequence[Tuple[float, float]], sync: bool = False,
        max_dev_m: float = 30.0) -> Optional[Tie]:
    """Straight line (sync: constant) through (t_A, Δ) values, robust against
    single bad epochs: points further than max_dev_m from a first fit are dropped."""
    if not points:
        return None
    p = np.array(points, float)
    keep = np.ones(len(p), bool)
    for _ in range(3):
        t, d = p[keep, 0], p[keep, 1]
        if sync or len(t) < 3 or np.ptp(t) < 2.0:
            a, d0 = 0.0, float(np.median(d))
        else:
            a, d0 = np.polyfit(t, d, 1)
        dev = np.abs(p[:, 1] - (d0 + a * p[:, 0])) * C
        new = dev <= max(max_dev_m, 3.0 * float(np.median(dev[keep])))
        if new.sum() < 2 or (new == keep).all():
            keep = new if new.sum() >= 2 else keep
            break
        keep = new
    t, d = p[keep, 0], p[keep, 1]
    if sync or len(t) < 3 or np.ptp(t) < 2.0:
        a, d0 = 0.0, float(np.median(d))
    else:
        a, d0 = np.polyfit(t, d, 1)
    spread = float(np.std((d - (d0 + a * t)) * C)) if len(t) > 1 else None
    return Tie(float(d0), float(a), sync, int(keep.sum()), spread,
               [tuple(x) for x in p[keep]])


def estimate(chans_a: Sequence[po.Channel], chans_b: Sequence[po.Channel],
             fs_a: float, fs_b: float, sync: bool = False, delta0: float = 0.0,
             interval: float = 1.0, corr: Optional[po.Corrections] = None,
             mask_deg: float = 5.0) -> Optional[Tie]:
    """Tie of two recordings over their common period (every `interval` s).

    delta0: start guess of the offset [s]; recordings started together: 0."""
    if not chans_a or not chans_b:
        return None
    begin = max(min(k.sample[np.argmax(k.valid)] for k in chans_a) / fs_a,
                min(k.sample[np.argmax(k.valid)] for k in chans_b) / fs_b - delta0)
    end = min(max(k.sample[-2] for k in chans_a) / fs_a,
              max(k.sample[-2] for k in chans_b) / fs_b - delta0)
    points = []
    d = delta0
    t = begin
    while t <= end:
        z = tie_epoch(chans_a, chans_b, t * fs_a, fs_a, fs_b, d, corr, mask_deg)
        if z is not None:
            points.append((t, z[0]))
            if len(points) >= 3:      # follow the drift between the epochs
                tie = fit(points, sync)
                d = tie.delta(t + interval)
            else:
                d = z[0]
        t += interval
    return fit(points, sync)


def to_frame(chan: po.Channel, tie: Tie, fs_a: float, fs_b: float,
             device: int = 1) -> po.Channel:
    """A channel of the second HackRF in the sample frame and clock of the first."""
    t_b = chan.sample / fs_b
    # invert t_B = t_A + Δ0 + δ t_A
    t_a = (t_b - tie.delta0_s) / (1.0 + tie.rate)
    f_sig = chan.carrier_hz
    f_carrier = chan.f_carrier
    phase = chan.carrier_phase
    if tie.rate:
        # B measures every frequency with its own crystal: ε_B f instead of ε_A f
        if f_carrier is not None:
            f_carrier = f_carrier + tie.rate * f_sig
        if phase is not None:
            phase = phase + tie.rate * f_sig * t_a
    return replace(chan, sample=t_a * fs_a, f_carrier=f_carrier, carrier_phase=phase,
                   device=device)


def joint_channels(chans_a: Sequence[po.Channel], chans_b: Sequence[po.Channel],
                   tie: Tie, fs_a: float, fs_b: float) -> List[po.Channel]:
    """All channels in the frame of A; a satellite id received by both devices
    (same band on both) is kept from A only."""
    have = {k.prn for k in chans_a}
    return list(chans_a) + [to_frame(k, tie, fs_a, fs_b) for k in chans_b
                            if k.prn not in have]


class LiveTie:
    """The tie while both HackRFs run (live): one epoch value per position
    epoch, a line through the last `window_s` seconds.

    A data gap of one stream shifts its sample count by the gap length, and with
    it Δ. When the newest values all leave the line by more than SPREAD_OK_M,
    the tie starts afresh from them (and reports it)."""

    def __init__(self, sync: bool = False, guess_s: float = 0.0, window_s: float = 300.0,
                 min_points: int = 5, jump_points: int = 3):
        self.sync, self.guess, self.window_s = sync, guess_s, window_s
        self.min_points, self.jump_points = min_points, jump_points
        self.points: List[Tuple[float, float]] = []
        self.tie: Optional[Tie] = None
        self.restarts = 0
        self.last_note: Optional[str] = None

    @property
    def ready(self) -> bool:
        return self.tie is not None and self.tie.epochs >= self.min_points and self.tie.fits

    def _guess(self, t_a: float) -> float:
        if self.tie is not None:
            return self.tie.delta(t_a)
        return self.points[-1][1] if self.points else self.guess

    def update(self, chans_a, chans_b, s_a: float, fs_a: float, fs_b: float,
               corr=None, mask_deg: float = 5.0) -> Optional[str]:
        """One epoch; returns a message when the tie is found, jumps or is lost."""
        t_a = s_a / fs_a
        z = tie_epoch(chans_a, chans_b, s_a, fs_a, fs_b, self._guess(t_a), corr, mask_deg)
        if z is None:
            return None
        was = self.ready
        self.points.append((t_a, z[0]))
        self.points = [p for p in self.points if p[0] >= t_a - self.window_s]
        note = None
        if self.tie is not None and self.tie.epochs >= self.min_points and self.tie.fits:
            far = [abs(d - self.tie.delta(t)) * C > SPREAD_OK_M
                   for t, d in self.points[-self.jump_points:]]
            if len(far) == self.jump_points and all(far):
                jump = (self.points[-1][1] - self.tie.delta(t_a)) * 1e3
                self.points = self.points[-self.jump_points:]
                self.restarts += 1
                note = (f"second HackRF: time tie jumped by {jump:+.3f} ms (data gap of one "
                        f"stream?) – tied afresh")
        self.tie = fit(self.points, self.sync)
        if note is None and self.ready and not was:
            note = self.tie.text()
        if note is None and was and not self.ready and self.tie is not None:
            note = "second HackRF: " + self.tie.text().split(": ", 1)[1] + " – not used"
        self.last_note = note or self.last_note
        return note
