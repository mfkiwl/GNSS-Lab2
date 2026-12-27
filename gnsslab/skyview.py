"""The view of the own antenna, learned from its live runs.

An azimuth sector describes a window only roughly: roofs, trees and reflections are missing.
The runs know better. For every five minutes of a run the almanac says which satellites were
up, the result says which of them were used. Counted in cells of 10° × 10° this gives the share
received in each direction. The sky forecast then takes only directions where at least half
came through; a direction no satellite has stood in yet counts as free.

Kept are only these counts and the times of the runs, no position. The view belongs to one
antenna in one place: after moving it, forget it and learn again.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from . import almanac as alm_mod
from . import forecast as fc

CELL = 10                       # [°]
SPAN_S = 300.0                  # one count per satellite and five minutes
KERNEL_DEG = 8.0                # neighbouring cells count too, less with the angle
FREE = 0.5                      # received share from which a direction counts as free
MIN_EL = 5.0
WEEK_S = 604800.0
MIN_EPOCHS = 60
#: Signals every satellite of the constellation sends. GPS on L5 and L2C is left out: a
#: satellite may be missing there because it does not send them.
KNOWN = {"gps": "gps", "galileo": "galileo", "e5a": "galileo", "e5b": "galileo",
         "beidou": "beidou", "b2a": "beidou", "b2b": "beidou"}


def default_path() -> str:
    from .appdir import data_dir
    return os.path.join(data_dir(), "sky_view.json")


def _utc(text: str) -> dt.datetime:
    return dt.datetime.strptime(text, "%Y-%m-%d %H:%M:%S UTC").replace(tzinfo=dt.timezone.utc)


def _orbit_id(sid: int) -> Optional[Tuple[str, int]]:
    """(constellation, id of the almanac) of a used signal; None if it teaches nothing."""
    from . import position as po
    kind = KNOWN.get(po.system_of(sid))
    if kind is None:
        return None
    return kind, po.sat_id(kind, int(po.sat_label(sid).split()[0].lstrip("GEC")))


def _absolute(result: dict):
    """Function: seconds of the week of a position → GPS seconds since the epoch. The date of
    the summary may lie anywhere in the run."""
    about = fc.gps_time(_utc(result["summary"]["utc"]))
    return lambda tow: about + (tow - about + WEEK_S / 2) % WEEK_S - WEEK_S / 2


def observations(result: dict, almanacs: Dict[int, dict], unhealthy: Set[int] = frozenset()
                 ) -> List[Tuple[float, float, bool]]:
    """(azimuth, elevation, received) of every satellite that was up, per five minutes."""
    from . import position as po
    epochs = result.get("epochs") or []
    if len(epochs) < MIN_EPOCHS:
        raise ValueError(f"fewer than {MIN_EPOCHS} positions")
    absolute = _absolute(result)
    spans: Dict[int, Set[int]] = {}
    kinds = set()
    first = absolute(epochs[0]["t_gps"])
    for e in epochs:
        used = [o for o in map(_orbit_id, map(int, e["satellites"])) if o]
        kinds |= {k for k, _ in used}
        spans.setdefault(int((absolute(e["t_gps"]) - first) // SPAN_S), set()).update(
            i for _, i in used)
    if not kinds:
        raise ValueError("no GPS L1, Galileo or BeiDou signals in it")
    ecef = np.median([e["ecef"] for e in epochs], axis=0)
    out, fresh = [], False
    last = absolute(epochs[-1]["t_gps"])
    for n, seen in spans.items():
        t = min(first + (n + 0.5) * SPAN_S, last)
        for sid, a in almanacs.items():
            if a.get("system") not in kinds or a.get("health") or sid in unhealthy \
                    or a.get("week") is None or abs(t - alm_mod.t_ref(a)) > fc.MAX_AGE_S:
                continue
            if a["system"] == "beidou" and int(a["prn"]) < 19:
                continue                              # BeiDou-2 sends neither B1C nor B2a
            fresh = True
            az, el = po.azimuth_elevation(ecef, alm_mod.position(a, t))
            if el >= MIN_EL:
                out.append((float(az) % 360.0, float(el), sid in seen))
    if not fresh:
        raise ValueError("no almanacs from that time (14 days)")
    return out


def _unit(az, el):
    az, el = np.radians(az), np.radians(el)
    return np.stack([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)], axis=-1)


class SkyView:
    def __init__(self, path: Optional[str] = None):
        self.path = path
        self.cells: Dict[Tuple[int, int], List[int]] = {}      # (azimuth, elevation): received, up
        self.runs: List[str] = []
        self.auto = False                                      # learn after every live run
        self._table = None
        if path and os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as fh:
                    d = json.load(fh)
                self.cells = {tuple(map(int, k.split(","))): [int(v[0]), int(v[1])]
                              for k, v in d["cells"].items()}
                self.runs = [str(r) for r in d["runs"]]
                self.auto = bool(d.get("auto"))
            except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError):
                self.cells, self.runs = {}, []

    @property
    def origin(self) -> str:
        return f"{len(self.runs)} run{'' if len(self.runs) == 1 else 's'}"

    def __bool__(self) -> bool:
        return bool(self.cells)

    def learn(self, result: dict, almanacs: Dict[int, dict],
              unhealthy: Set[int] = frozenset()) -> int:
        """Add a run; the number of counts, 0 if it is already in (ValueError: unusable)."""
        try:
            start = _absolute(result)(result["epochs"][0]["t_gps"])
            run = (fc.GPS_EPOCH + dt.timedelta(seconds=round(start))).strftime("%Y-%m-%d %H:%M:%S GPS")
            if run in self.runs:
                return 0
            obs = observations(result, almanacs, unhealthy)
        except (KeyError, TypeError, IndexError, AttributeError):
            raise ValueError("not a result of a live run or of tab 5") from None
        for az, el, seen in obs:
            c = self.cells.setdefault((int(az // CELL) * CELL % 360,
                                       min(int(el // CELL) * CELL, 90 - CELL)), [0, 0])
            c[0] += seen
            c[1] += 1
        self.runs.append(run)
        self._table = None
        return len(obs)

    def share(self, az, el) -> np.ndarray:
        """Received share in these directions, 0.5 where nothing is known."""
        if self._table is None:
            k = np.array(list(self.cells), float).reshape(-1, 2) + CELL / 2
            v = np.array(list(self.cells.values()), float).reshape(-1, 2)
            self._table = _unit(k[:, 0], k[:, 1]), v
        u, v = self._table
        d = np.degrees(np.arccos(np.clip(_unit(np.asarray(az, float), np.asarray(el, float))
                                         @ u.T, -1, 1)))
        w = np.exp(-0.5 * (d / KERNEL_DEG) ** 2)
        return (w @ v[:, 0] + 0.5) / (w @ v[:, 1] + 1.0)

    def free(self, az: float, el: float) -> bool:
        return bool(self.share(az, el) >= FREE)

    def save(self) -> None:
        if not self.path:
            return
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"cells": {f"{a},{e}": v for (a, e), v in sorted(self.cells.items())},
                       "runs": self.runs, "auto": self.auto}, fh, indent=1)
        os.replace(tmp, self.path)

    def forget(self) -> None:
        self.cells, self.runs, self._table = {}, [], None
        if self.auto:
            self.save()                                        # the next run starts a new view
        elif self.path and os.path.exists(self.path):
            os.remove(self.path)


def learn_files(view: SkyView, paths: Sequence[str], cache) -> List[str]:
    """Learn from result files (`--json`, tab 5) and save; one line of text per file."""
    unhealthy = {k for k, e in cache.ephemerides.items() if e.get("health")}
    out = []
    for p in paths:
        try:
            with open(p, encoding="utf-8") as fh:
                n = view.learn(json.load(fh), cache.almanacs, unhealthy)
            out.append(f"{p}: " + (f"{n} counts" if n else "already learned"))
        except (OSError, ValueError) as e:
            out.append(f"{p}: not used – {e}")
    view.save()
    return out


def after_run(rx, path: Optional[str] = None) -> str:
    """Learn from a live receiver that has just stopped, if switched on; a line of text or ""."""
    from . import navigation as nav
    view = SkyView(path or default_path())
    sols, week = list(rx.solutions), rx._fix_week()
    if not view.auto or not sols or week is None:
        return ""
    # leap seconds as in _utc/gps_time: only the week of the date matters
    result = {"summary": {"utc": nav.gps_time_text(week, sols[-1].t_gps - 18).replace("GPS", "UTC")},
              "epochs": [{"t_gps": s.t_gps, "ecef": s.ecef, "satellites": s.sats} for s in sols]}
    try:
        n = view.learn(result, rx.almanac.items,
                       {k for k, e in rx.cache.ephemerides.items() if e.get("health")})
        view.save()
    except (ValueError, OSError) as e:
        return f"view of the antenna: nothing learned from this run – {e}"
    return f"view of the antenna: learned from this run ({n} counts, {view.origin})" if n else ""
