"""Stored receiver clock drift: start value of the frequency offset for searches.

A satellite search estimates the receiver frequency offset as the median of the
Dopplers it finds. With 4–6 satellites this is often kHz off, because the
satellite Dopplers do not cancel out. The clock drift of a position fix gives
the offset to a few Hz (offset = −drift × f_L1), and the crystal of a HackRF
changes only by hundredths of a ppm within hours. Every position fix (GUI,
`gnsslab pos`, `gnsslab live`) therefore stores its drift here, and the next
search starts from it – checked against its detections (see
acquisition.check_plausibility, offset_prior).

Stage 16: every HackRF has its own crystal. With a serial number the value is
kept per device ("devices": {serial: {...}}); the top-level value stays the one
of runs without a serial number (one HackRF, the first one found), and is the
fallback for a device not seen before.

The file lies next to the ephemeris cache; the environment variable
GNSSLAB_DRIFT_FILE replaces the path (tests).
"""

from __future__ import annotations

import json
import os
import time
from typing import Optional

from .constants import F_L1

ENV = "GNSSLAB_DRIFT_FILE"
MIN_CHANGE_PPM = 0.005          # smaller changes of the same origin are not written


def default_path() -> str:
    if os.environ.get(ENV):
        return os.environ[ENV]
    from .appdir import data_dir
    return os.path.join(data_dir(), "drift.json")


def recording_serial(path: Optional[str]) -> Optional[str]:
    """Serial number of the HackRF that made a recording (NAME.rec.json of 'gnsslab
    record', since 21 December 2026), None if unknown."""
    if not path:
        return None
    try:
        with open(os.path.expanduser(path) + ".rec.json", encoding="utf-8") as fh:
            s = json.load(fh).get("serial")
        return str(s) if s else None
    except (OSError, ValueError, AttributeError):
        return None


def foreign_source(path: Optional[str]) -> Optional[str]:
    """Origin of a converted recording of another receiver: the "source" in its
    NAME.json (tools/convert_fgi_l1.py, convert_fgi_l5.py, convert_sjtu_b1.py),
    None for own and synthetic recordings."""
    if not path:
        return None
    try:
        with open(os.path.expanduser(path) + ".json", encoding="utf-8") as fh:
            s = json.load(fh).get("source")
        return str(s) if s else None
    except (OSError, ValueError, AttributeError):
        return None


def for_recording(path: Optional[str], fmt: str = "int8") -> tuple:
    """Start value of the frequency offset for searching a recording, and a note.

    The stored drift belongs to the own HackRF. It is used for a recording made with
    it: NAME.rec.json naming the HackRF (its own drift), else an int8 recording (the
    HackRF's format – also captures of live runs and recordings of the user
    interface; synthetic int8 recordings stand in for them in the tests). Other
    formats – recordings of other receivers, e.g. FGI-SpoofRepo, where the drift of
    the own crystal does not apply (13 December 2026) – get none: the offset is
    searched."""
    other = foreign_source(path)
    if other:
        return {}, (f"stored clock drift not used: a recording of another receiver "
                    f"({other[:60]}) – the frequency offset is searched")
    serial = recording_serial(path)
    if serial:
        return start_offset(serial=serial), ""
    if fmt not in ("int8", "cs8"):
        return {}, (f"stored clock drift not used: a {fmt} recording is not from the own "
                    f"HackRF (int8) – the frequency offset is searched")
    return start_offset(), ""


def is_synthetic(path: Optional[str]) -> bool:
    """Synthetic recordings (gnsslab synth) carry a FILE.json with their settings;
    their drift is simulated and says nothing about the receiver."""
    return bool(path) and os.path.isfile(os.path.expanduser(path) + ".json")


def _read(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _valid(d) -> bool:
    try:
        float(d["drift_ppm"])
        return True
    except (ValueError, KeyError, TypeError):
        return False


def load(path: Optional[str] = None, serial: Optional[str] = None) -> Optional[dict]:
    """{"drift_ppm", "time", "origin"} or None; with serial that of this HackRF
    (stage 16), else – or if it has none yet – the top-level value."""
    d = _read(path or default_path())
    if serial:
        dev = (d.get("devices") or {}).get(serial)
        if _valid(dev):
            return {**dev, "serial": serial}
    if _valid(d):
        return {k: v for k, v in d.items() if k != "devices"}
    return None


def store(ppm, origin: str, path: Optional[str] = None, serial: Optional[str] = None) -> bool:
    """Remember the clock drift [ppm] of a position fix. Returns True if written.
    serial (stage 16): the HackRF it belongs to; only its own entry changes."""
    if ppm is None:
        return False
    try:
        ppm = float(ppm)
    except (TypeError, ValueError):
        return False
    if ppm != ppm or abs(ppm) > 100:                   # NaN or nonsense
        return False
    path = path or default_path()
    full = _read(path)
    old = (full.get("devices") or {}).get(serial) if serial else full
    if _valid(old) and old.get("origin") == origin \
            and abs(float(old["drift_ppm"]) - ppm) < MIN_CHANGE_PPM:
        return False
    entry = {"drift_ppm": ppm, "time": time.strftime("%Y-%m-%d %H:%M", time.localtime()),
             "origin": origin}
    if serial:
        d = dict(full)
        d["devices"] = {**(full.get("devices") or {}), serial: entry}
    else:
        d = {**entry, **({"devices": full["devices"]} if full.get("devices") else {})}
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(d, fh, indent=1)
        os.replace(tmp, path)
    except OSError:
        return False
    return True


def start_offset(path: Optional[str] = None, serial: Optional[str] = None) -> dict:
    """Start value of the frequency offset as keyword arguments for
    acquire/staged_search: offset_hz = −drift × f_L1, offset_prior = True."""
    d = load(path, serial)
    if not d:
        return {}
    ppm = float(d["drift_ppm"])
    text = f"the clock drift {ppm:+.3f} ppm of the position fix of {d.get('time', '?')}"
    if d.get("origin"):
        text += f" ({d['origin']})"
    if d.get("serial"):
        text += f", HackRF …{d['serial'][-8:]}"
    return {"offset_hz": -ppm * 1e-6 * F_L1, "offset_source": text, "offset_prior": True}
