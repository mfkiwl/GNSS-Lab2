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
POINT_NOISE_M = 10.0            # an epoch value of the tie, weak geometry included
#: window of the tie [s]. A crystal that is still warming up changes its rate:
#: the second HackRF of 21 December 2026 went from −0.162 to −0.223 ppm within
#: 90 min, and a line over 300 s then lagged by up to about 30 m. Over 60 s the
#: curvature costs 1–2 m.
WINDOW_S = 60.0


@dataclass
class Tie:
    """Time of the second HackRF against the first: t_B = t_A + Δ0 + δ·t_A."""
    delta0_s: float = 0.0           # start offset [s]
    rate: float = 0.0               # δ = ε_B − ε_A [dimensionless]
    sync: bool = False              # common clock: δ is 0 by construction
    epochs: int = 0                 # epochs the fit is based on
    spread_m: Optional[float] = None    # spread of the epoch values about the fit [m]
    points: List[Tuple[float, float]] = field(default_factory=list, repr=False)
    # recordings: Δ smoothed locally (knot times [s], values [s]); None = the line
    knots: Optional[Tuple[np.ndarray, np.ndarray]] = field(default=None, repr=False)

    def delta(self, t_a):
        """Δ at the A time t_a [s] (scalar or array)."""
        if self.knots is None:
            return self.delta0_s + self.rate * np.asarray(t_a) if np.ndim(t_a) \
                else self.delta0_s + self.rate * t_a
        kt, kd = self.knots
        t = np.asarray(t_a, float)
        d = np.interp(t, kt, kd)
        # beyond the ends: on with the mean rate
        d = np.where(t < kt[0], kd[0] + self.rate * (t - kt[0]), d)
        d = np.where(t > kt[-1], kd[-1] + self.rate * (t - kt[-1]), d)
        return float(d) if np.ndim(t_a) == 0 else d

    def rate_at(self, t_a):
        """dΔ/dt at t_a (the local crystal difference)."""
        if self.knots is None or len(self.knots[0]) < 2:
            return self.rate + 0.0 * np.asarray(t_a)
        kt, kd = self.knots
        return np.interp(np.asarray(t_a, float), kt, np.gradient(kd, kt))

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
        if not ma or not mb:
            return None
        meas = [(p, po.same_week(t, ma[0][1])) for p, t in ma + mb]
        est = [e for e, u in zip(po.ISB_SYSTEMS, po._estimate_isb(meas, corr)) if u]
        est = po._with_device(meas, est, [p for p, _ in mb])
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
        max_dev_m: float = 30.0, rate: Optional[float] = None,
        rate_sigma_mps: float = 0.0) -> Optional[Tie]:
    """Straight line (sync: constant) through (t_A, Δ) values, robust against
    single bad epochs: points further than max_dev_m from a first fit are dropped.
    rate: slope already known (few points say little about it), to rate_sigma_mps · 1/c: the
    longer the points reach, the more they correct it."""
    def line(t: np.ndarray, d: np.ndarray) -> Tuple[float, float]:
        if rate is not None and not sync:
            a = rate
            if rate_sigma_mps > 0 and len(t) >= 3:
                s = t - t.mean()
                sxx = float(s @ s)
                a += float(s @ (d - rate * t)) / (sxx + (POINT_NOISE_M / rate_sigma_mps) ** 2)
            return a, float(np.median(d - a * t))
        if sync or len(t) < 3 or np.ptp(t) < 2.0:
            return 0.0, float(np.median(d))
        a, d0 = np.polyfit(t, d, 1)
        return float(a), float(d0)

    if not points:
        return None
    p = np.array(points, float)
    keep = np.ones(len(p), bool)
    for _ in range(3):
        t, d = p[keep, 0], p[keep, 1]
        a, d0 = line(t, d)
        dev = np.abs(p[:, 1] - (d0 + a * p[:, 0])) * C
        new = dev <= max(max_dev_m, 3.0 * float(np.median(dev[keep])))
        if new.sum() < 2 or (new == keep).all():
            keep = new if new.sum() >= 2 else keep
            break
        keep = new
    t, d = p[keep, 0], p[keep, 1]
    a, d0 = line(t, d)
    spread = float(np.std((d - (d0 + a * t)) * C)) if len(t) > 1 else None
    return Tie(float(d0), float(a), sync, int(keep.sum()), spread,
               [tuple(x) for x in p[keep]])


def smooth(tie: Tie, window_s: float = WINDOW_S) -> Tie:
    """Recordings: Δ from a line through the epoch values within ±window_s/2
    around every epoch (follows a crystal whose rate changes). The overall line
    stays as delta0_s and rate (report, extrapolation)."""
    if tie.sync or len(tie.points) < 3:
        return tie
    p = np.array(tie.points, float)
    t, d = p[:, 0], p[:, 1]
    out = np.empty(len(t))
    for i, ti in enumerate(t):
        m = np.abs(t - ti) <= window_s / 2
        if m.sum() >= 3 and np.ptp(t[m]) >= 2.0:
            a, b = np.polyfit(t[m] - ti, d[m], 1)
            out[i] = b
        else:
            out[i] = tie.delta0_s + tie.rate * ti
    spread = float(np.std((d - out) * C))
    return replace(tie, knots=(t, out), spread_m=spread)


def estimate(chans_a: Sequence[po.Channel], chans_b: Sequence[po.Channel],
             fs_a: float, fs_b: float, sync: bool = False, delta0: float = 0.0,
             interval: float = 1.0, corr: Optional[po.Corrections] = None,
             mask_deg: float = 5.0, window_s: float = WINDOW_S) -> Optional[Tie]:
    """Tie of two recordings over their common period (every `interval` s).

    delta0: start guess of the offset [s]; recordings started together: 0.
    window_s: Δ is smoothed over this window (see smooth); 0 = one line."""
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
                recent = [q for q in points if q[0] >= t - (window_s or 1e9)]
                tie = fit(recent if len(recent) >= 3 else points, sync)
                d = tie.delta(t + interval)
            else:
                d = z[0]
        t += interval
    tie = fit(points, sync)
    return smooth(tie, window_s) if tie is not None and window_s else tie


def to_frame(chan: po.Channel, tie: Tie, fs_a: float, fs_b: float,
             device: int = 1) -> po.Channel:
    """A channel of the second HackRF in the sample frame and clock of the first."""
    t_b = chan.sample / fs_b
    # invert t_B = t_A + Δ(t_A): Δ changes by less than 1 µs per second, two
    # fixed-point steps are exact to far below a nanosecond
    t_a = (t_b - tie.delta0_s) / (1.0 + tie.rate)
    if tie.knots is not None:
        for _ in range(2):
            t_a = t_b - tie.delta(t_a)
    f_sig = chan.carrier_hz
    f_carrier = chan.f_carrier
    phase = chan.carrier_phase
    if tie.knots is not None:
        # B measures every frequency with its own crystal: ε_B f instead of ε_A f,
        # with the rate of the moment (the phase follows Δ itself)
        if f_carrier is not None:
            f_carrier = f_carrier + tie.rate_at(t_a) * f_sig
    elif tie.rate and f_carrier is not None:
        f_carrier = f_carrier + tie.rate * f_sig
    if phase is not None:
        # all of Δ, not only δ·t: live the line is fitted anew every second. Its slope
        # and Δ0 change against each other, Δ itself hardly – δ·t alone moved the
        # carrier (not the code) by metres, more the longer the run (22 Dec 2026)
        phase = phase + f_sig * tie.delta(t_a)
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

    A data gap shifts Δ: by its length if one stream lost samples, by the crystal
    difference over it if both did (6.5 s · 0.24 ppm: 460 m). Values off the line
    by more than SPREAD_OK_M are therefore kept apart (`suspects`) – fitted together
    with the old ones they would bend the line, which then fits neither (replay
    22 Dec 2026: not tied again for up to 60 s). When `jump_points` of them in a row
    agree with each other, the tie starts afresh from them (and reports it).

    The slope (crystal difference) follows from a few noisy values only badly and
    then runs away within seconds. Until the values span RATE_SPAN_S it is taken
    from the Dopplers of satellites that both receive (rate given to update()), or
    from a stretch at least that long before a gap. The Dopplers contain what the two
    synthesizers are off (0.010 ppm = 3 m/s, live 27 Dec 2026: beyond 30 m and tied afresh
    29 times in ten minutes): the values correct this from the start, a long stretch
    tells it exactly.

    suspend(): a receiver noticed samples missing. The tie is not used until an
    epoch confirms it or it has started afresh."""

    RATE_SPAN_S = 20.0
    DOPPLER_RATE_SIGMA_MPS = 3.0

    def __init__(self, sync: bool = False, guess_s: float = 0.0, window_s: float = WINDOW_S,
                 min_points: int = 5, jump_points: int = 3):
        self.sync, self.guess, self.window_s = sync, guess_s, window_s
        self.min_points, self.jump_points = min_points, jump_points
        self.points: List[Tuple[float, float]] = []
        self.suspects: List[Tuple[float, float]] = []        # values in a row off the line
        self.suspended = False
        self.tie: Optional[Tie] = None
        self.restarts = 0
        self._rate: Optional[float] = None                   # slope of a long stretch
        self._rate_off: Optional[float] = None               # … minus that of the Dopplers
        self.last_note: Optional[str] = None

    @property
    def ready(self) -> bool:
        return self.tie is not None and self.tie.epochs >= self.min_points and self.tie.fits

    @property
    def usable(self) -> bool:
        """Good enough for a joint position now; a single value off the line (weak
        geometry) does not count, two in a row do."""
        return self.ready and not self.suspended and len(self.suspects) < 2

    def suspend(self) -> None:
        self.suspended = True
        self.suspects = []

    def expected(self, t_a: float) -> float:
        """Δ at t_a [s] as known so far (tie, last value or start guess)."""
        if self.suspects:
            return self.suspects[-1][1]
        if self.tie is not None:
            return self.tie.delta(t_a)
        return self.points[-1][1] if self.points else self.guess

    def update(self, chans_a, chans_b, s_a: float, fs_a: float, fs_b: float,
               corr=None, mask_deg: float = 5.0, rate: Optional[float] = None) -> Optional[str]:
        """One epoch; returns a message when the tie is found, jumps or is lost.
        rate: crystal difference from the Dopplers, if known."""
        t_a = s_a / fs_a
        z = tie_epoch(chans_a, chans_b, s_a, fs_a, fs_b, self.expected(t_a), corr, mask_deg)
        if z is None:
            return None
        was, note = self.ready, None
        known = self.tie is not None and self.tie.epochs >= self.min_points and self.tie.fits
        if known and abs(z[0] - self.tie.delta(t_a)) * C > SPREAD_OK_M:
            self.suspects.append((t_a, z[0]))
            new = self.suspects[-self.jump_points:]
            level = [d - self.tie.rate * t for t, d in new]          # the crystals go on
            if len(new) < self.jump_points or (max(level) - min(level)) * C > SPREAD_OK_M:
                return None
            jump = (z[0] - self.tie.delta(t_a)) * 1e3
            self.points = new
            self.restarts += 1
            note = (f"second HackRF: time tie jumped by {jump:+.3f} ms (data gap?) – "
                    f"tied afresh")
        else:
            self.points.append((t_a, z[0]))
        self.suspects = []
        self.suspended = False
        self.points = [p for p in self.points if p[0] >= t_a - self.window_s]
        span = self.points[-1][0] - self.points[0][0]
        long = span >= self.RATE_SPAN_S
        known_rate, sigma = self._rate, 0.0
        if rate is not None:
            known_rate = rate + (self._rate_off or 0.0)
            sigma = self.DOPPLER_RATE_SIGMA_MPS if self._rate_off is None else 0.0
        self.tie = fit(self.points, self.sync, rate=None if long else known_rate,
                       rate_sigma_mps=sigma)
        if self.ready and long:
            self._rate = self.tie.rate
            if rate is not None:
                self._rate_off = self.tie.rate - rate
        if note is None and self.ready and not was:
            note = self.tie.text()
        if note is None and was and not self.ready and self.tie is not None:
            note = "second HackRF: " + self.tie.text().split(": ", 1)[1] + " – not used"
        self.last_note = note or self.last_note
        return note
