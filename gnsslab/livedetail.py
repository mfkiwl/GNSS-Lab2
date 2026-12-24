"""Details of the live receiver for tabs 2–5 of the user interface.

LiveReceiver.state() holds what tab 6 and the command line show. The step tabs
need more: the last search result per satellite, time series of every channel,
the decoded messages and the course of the solution. That is collected only on
request (LiveReceiver.detail) and only for the view on the screen, in the
receiver's thread, so that it costs little while the tracking runs.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from . import position as po
from .tracking import MODE_PLL, Track

VIEWS = ("search", "tracking", "navigation", "position")
STEP_S = 0.2                 # spacing of the time series
PROMPT_S = 3.0               # prompt values of the selected channel
MESSAGES_S = 60.0            # decoded messages shown
POSITIONS = 600              # solutions shown (10 min)
# stage 16: a satellite of the second HackRF is listed as sid + DEVICE_B – with the
# same system on both devices one satellite appears twice
DEVICE_B = 1_000_000


def collect(rx, views, sid: Optional[int] = None) -> dict:
    """{view: data} for the wanted views; sid: satellite selected in the table."""
    make = {"search": search, "tracking": tracking, "navigation": navigation,
            "position": position}
    return {v: make[v](rx, sid) if v in ("tracking", "navigation") else make[v](rx)
            for v in views}


def of_one(rx, name: str, sid: Optional[int] = None) -> dict:
    """The view "search", "tracking" or "navigation" of one receiver alone."""
    if name == "search":
        return _search(rx)
    return {"tracking": _tracking, "navigation": _navigation}[name](rx, sid)


def empty(name: str, systems) -> dict:
    """The same without any data yet (second HackRF: still on its way)."""
    if name == "search":
        return {"rows": [], "log": [], "systems": list(systems), "running": None,
                "running_s": None, "next_s": 0.0, "threshold": 0.0, "tracked": 0}
    return {"channels": [], "sid": None, "track": None, "now": 0.0}


def _both(rx, sid: Optional[int], view) -> dict:
    """view(receiver, sid) of this receiver and of the second HackRF (stage 16) in
    one: the channels of the second one follow, marked (B). The chosen satellite is
    looked up on its own device, the first one of the first device otherwise."""
    of_b = sid is not None and sid >= DEVICE_B
    a = view(rx, None if of_b else sid)
    if rx.partner is None:
        return a
    b = rx.partner.detail_view(view.__name__[1:], sid - DEVICE_B if of_b else None)
    for c in b["channels"]:
        c["sid"] += DEVICE_B
        c["name"] += " (B)"
    if b["sid"] is not None:
        b["sid"] += DEVICE_B
    use = b if b["sid"] is not None and (b["sid"] == sid or a["sid"] is None) else a
    return dict(use, channels=a["channels"] + b["channels"])


# ---- tab 2: satellite search ------------------------------------------------
def remember_search(rx, res: dict, info: dict) -> None:
    """Keep the result of a finished search: newest entry per satellite and a log."""
    t = rx.ring.end / rx.fs
    system = res.get("system", "gps")
    for c in res.get("channels", []):
        rx.search_seen[po.sat_id(system, c["prn"])] = dict(c, system=system, t=t)
    rx.search_log.append({
        "t": info.get("t", t), "system": system, "prns": res.get("prns", 0),
        "skipped": len(info.get("skipped", [])), "stages": list(res.get("stages", [])),
        "compute_time": res.get("compute_time", 0.0),
        "found": [po.sat_label(po.sat_id(system, f["prn"])) for f in res["found"]]})


def remember_skipped(rx, system: str, prns) -> None:
    """Satellites left out because they are below the horizon."""
    t = rx.ring.end / rx.fs
    for p in prns:
        rx.search_seen[po.sat_id(system, p)] = {
            "prn": p, "system": system, "t": t, "skipped": True, "ok": False,
            "detected": False, "significance": None, "doppler": None, "cn0": None}


def search(rx) -> dict:
    """Both HackRFs in one (stage 16); "devices": what each one is doing."""
    a = _search(rx)
    if rx.partner is None:
        return dict(a, devices=[a])
    b = rx.partner.detail_view("search")
    for r in b["rows"]:
        r.update(sid=r["sid"] + DEVICE_B, name=r["name"] + " (B)", device=1)
    log = [dict(x, device=1) for x in b["log"]]
    return dict(a, rows=a["rows"] + b["rows"], devices=[a, b],
                log=sorted(a["log"] + log, key=lambda x: x["t"]),
                systems=a["systems"] + [s for s in b["systems"] if s not in a["systems"]],
                tracked=a["tracked"] + b["tracked"])


def _search(rx) -> dict:
    now = rx.ring.end / rx.fs
    rows = []
    for sid, c in rx.search_seen.items():
        lc = rx.channels.get(sid)
        if lc is not None:
            state = "tracked"
        elif rx._released.get(sid, -1.0) > now:
            state = "unhealthy – released"
        elif c.get("skipped"):
            state = "below the horizon"
        elif sid in rx.lost:
            state = "lost"
        elif c["ok"]:
            state = "found, not tracked"
        else:
            state = "implausible" if c["detected"] else "not found"
        rows.append(dict(c, sid=sid, name=po.sat_label(sid), state=state, age_s=now - c["t"]))
    info = rx._search_info or {}
    return {"rows": rows, "log": list(rx.search_log), "systems": list(rx.par.systems),
            "running": info.get("system") if rx._search is not None else None,
            "running_s": now - info["t"] if rx._search is not None and info else None,
            "next_s": max(0.0, (rx.next_search - rx.ring.end) / rx.fs),
            "threshold": rx.search_threshold, "tracked": len(rx.channels)}


# ---- tab 3: tracking --------------------------------------------------------
def _mean(x: np.ndarray, step: int) -> np.ndarray:
    """Mean of each block of `step` values without NaN (NaN if there is none)."""
    x = x.reshape(-1, step)
    ok = np.isfinite(x)
    n = ok.sum(axis=1)
    total = np.where(ok, x, 0.0).sum(axis=1, dtype=np.float64)
    return np.where(n > 0, total / np.maximum(n, 1), np.nan)


def tracking(rx, sid: Optional[int] = None) -> dict:
    return _both(rx, sid, _tracking)


def _tracking(rx, sid: Optional[int] = None) -> dict:
    out = []
    for key, lc in sorted(rx.channels.items()):
        v = lc.tracker
        n = v.k - v.k0
        d = v.data
        step = max(1, int(round(STEP_S * lc.periods_per_s)))
        # blocks at fixed code periods: the points do not wander from one
        # refresh to the next
        a = (-v.k0) % step
        m = max(0, n - a) // step * step
        part = slice(a, a + m)
        lock = d["lock"][max(0, n - 10 * lc.periods_per_s):n]
        lock = lock[np.isfinite(lock)]
        f = _mean(d["f_carrier"][part], step)
        t = d["sample"][part][::step] / rx.fs + STEP_S / 2
        rate = None
        use = np.isfinite(f[-50:])
        if use.sum() >= 25:                                  # 5 s and more
            rate = float(np.polyfit(t[-50:][use], f[-50:][use], 1)[0])
        out.append({
            "sid": key, "name": po.sat_label(key), "system": lc.system, "t": t,
            "cn0": _mean(d["cn0"][part], step), "doppler": f,
            "lock": _mean(d["lock"][part], step),
            "since_s": (rx.ring.end - lc.begin) / rx.fs,
            "bit_boundary": v.bit_boundary is not None,
            "pll": bool(n and d["mode"][n - 1] == MODE_PLL),
            "locked": float((lock > v.par.lock_threshold).mean()) if lock.size else None,
            "rate": rate})
    lc = rx.channels.get(sid)
    if lc is None and rx.channels:
        sid, lc = sorted(rx.channels.items())[0]
    return {"channels": out, "sid": sid if lc else None,
            "track": _tail(lc) if lc else None}


def _tail(lc) -> Track:
    """The last PROMPT_S seconds of a channel as a Track of its own (copied)."""
    tr = lc.tracker.track(copy=False)
    n = len(tr)
    a = max(0, n - int(PROMPT_S * lc.periods_per_s))
    if tr.bit_boundary is not None:                      # keep the bit raster
        a += (tr.bit_boundary - a) % lc.tracker.SYNC_PERIOD
        tr.bit_boundary = 0
    a = min(a, n)
    tr.data = {k: x[a:n].copy() for k, x in tr.data.items()}
    tr.k0 += a
    return tr


# ---- tab 4: navigation message ----------------------------------------------
def _messages(lc) -> list:
    """(sample, seconds, kind, label, ok, fields) of the stored messages; ok None:
    still being received (GPS subframes are read word by word)."""
    if lc.galileo or lc.system == "e5b":
        return [(p.sample, 2.0, p.word_type, f"W{p.word_type}", p.crc_ok, p.fields)
                for p in lc.pages.values()]
    if lc.beidou:
        return [(f.sample, 18.0, 1, f"SOH {f.soh} s", f.sf2_ok and f.sf3_ok,
                 {**(f.sf2 or {}), **(f.sf3 or {})}) for f in lc.frames.values()]
    if lc.d1msg:
        from .b1i import is_geo
        length = 0.6 if is_geo(lc.tracker.prn) else 6.0        # D2 / D1
        return [(s.sample, length, s.fra_id, f"SF {s.fra_id}", True, s.fields)
                for s in lc.d1.values()]
    if lc.glonass:
        return [(s.sample, 2.0, s.m, f"S{s.m}", s.ok, s.fields) for s in lc.glo_msgs]
    if lc.system in ("l5", "l2c"):
        from . import cnav
        return [(m.sample, m.duration, m.mt, f"type {m.mt}", True, cnav.read_fields(m.bits, m.mt))
                for m in lc.l5msgs.values()]
    if lc.system == "e5a":
        return [(m.sample, 10.0, m.page_type, f"page {m.page_type}", m.crc_ok, m.fields)
                for m in lc.l5msgs.values()]
    if lc.system in ("b2a", "b2b"):
        return [(m.sample, 3.0 if lc.system == "b2a" else 1.0, m.fields["mt"], f"type {m.fields['mt']}", True, m.fields)
                for m in lc.l5msgs.values()]
    return [(s.sample, 6.0, s.id, f"SF {s.id}",
             s.ok if s.complete or not all(s.parity) else None, s.fields)
            for s in lc.subframes.values()]


def _plain(fields: Optional[dict]) -> Dict[str, object]:
    return {k: v for k, v in (fields or {}).items()
            if isinstance(v, (int, float, str, np.integer, np.floating))}


def navigation(rx, sid: Optional[int] = None) -> dict:
    return _both(rx, sid, _navigation)


def _navigation(rx, sid: Optional[int] = None) -> dict:
    now = rx.ring.end / rx.fs
    if sid not in rx.channels:
        sid = min(rx.channels, default=None)
    out = []
    for key, lc in sorted(rx.channels.items()):
        msgs = sorted(_messages(lc), key=lambda m: m[0])
        done = [m for m in msgs if m[4] is not None]
        mark = None
        if lc.time_mark is not None:
            # satellite time now: mark plus the code periods since then
            k, tow = lc.time_mark
            mark = tow + (lc.tracker.k - k) / lc.periods_per_s
        x = {"sid": key, "name": po.sat_label(key), "system": lc.system,
             "messages": [{"t": m[0] / rx.fs, "length": m[1], "kind": int(m[2]),
                           "label": m[3], "ok": m[4] if m[4] is None else bool(m[4])}
                          for m in msgs if m[0] / rx.fs > now - MESSAGES_S],
             "stored": len(done), "ok": sum(1 for m in done if m[4]),
             "last_s": now - done[-1][0] / rx.fs - done[-1][1] if done else None,
             "time_s": mark, "week": lc.week, "source": lc.eph_source if lc.eph else "",
             "toe": (lc.eph or {}).get("toe"), "health": (lc.eph or {}).get("health")}
        if key == sid:
            latest = {}                                  # newest message of each kind
            for m in msgs:
                if m[4]:
                    latest[m[3] if not lc.beidou else "Frame"] = _plain(m[5])
            x["ephemeris"], x["latest"] = _plain(lc.eph), latest
        out.append(x)
    return {"channels": out, "sid": sid, "now": now}


# ---- tab 5: position --------------------------------------------------------
def position(rx) -> dict:
    last = list(rx.solutions)[-POSITIONS:]
    sids = sorted({p for s in last for p in s.residuals})
    return {"t": np.array([s.sample / rx.fs for s in last]),
            "pdop": np.array([s.dop.get("pdop", np.nan) for s in last], dtype=float),
            "satellites": np.array([len(s.sats) for s in last], dtype=float),
            "residuals": {p: np.array([s.residuals.get(p, np.nan) for s in last])
                          for p in sids}}
