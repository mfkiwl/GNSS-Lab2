"""Sky forecast (forecast.py, `gnsslab sky`, tab 8)."""

import datetime as dt
import json
import math

import numpy as np
import pytest

from gnsslab import almanac, cli, forecast as fc, gnav, position as po

PLACE = po.lla_to_ecef(50.0, 10.0, 0.0)
START = dt.datetime(2026, 12, 26, 12, 0, tzinfo=dt.timezone.utc)


def constellation(start=START):
    """24 GPS satellites in six planes and 24 GLONASS satellites."""
    week, tow = divmod(fc.gps_time(start), 604800)
    out = {}
    for i in range(24):
        a = {"system": "gps", "prn": i + 1, "week": int(week), "toa": tow, "sqrt_a": 5153.7,
             "e": 0.005, "i0": math.radians(55), "omega0": math.radians(60 * (i % 6)),
             "omega_dot": 0.0, "omega": 0.0, "m0": math.radians(90 * (i // 6) + 15 * (i % 6)),
             "health": 0}
        out[po.sat_id("gps", i + 1)] = a
    for slot in range(1, 25):
        a = gnav.example_almanac(slot, start.date())
        a["week"], a["toa"] = gnav.glonass_to_gps(start.date(), a["t_lam"], 18)
        out[po.sat_id("glonass", slot)] = a
    return out


def test_time_and_names():
    assert fc.gps_time(fc.GPS_EPOCH, 0) == 0
    assert fc.constellations(["l5", "g2", "e5a"]) == ("gps", "galileo", "glonass")
    assert fc.constellations(["b1i", "b3i"]) == ("beidou",)
    with pytest.raises(ValueError):
        fc.constellations(["gps", "nonsense"])
    assert fc.name(0, {"system": "glonass", "channel": -7}) == "R-07"
    assert fc.name(0, {"system": "beidou", "prn": 30}) == "C30"


def test_sector():
    assert fc.in_sector(200, (170, 355)) and not fc.in_sector(100, (170, 355))
    assert fc.in_sector(350, (300, 60)) and fc.in_sector(10, (300, 60))
    assert not fc.in_sector(180, (300, 60))
    assert fc.in_sector(123, None) and fc.in_sector(123, (0, 360))


def test_forecast_agrees_with_the_receiver():
    """Same elevations as the search prediction, same PDOP as the position fix."""
    alm = constellation()
    ms = fc.forecast(alm, PLACE, START, 6, 60, ["gps"], 10)
    assert len(ms) == 7 and ms[-1].time - ms[0].time == dt.timedelta(hours=6)
    for m in ms:
        t = fc.gps_time(m.time)
        el = almanac.AlmanacStore(alm).elevations(t, PLACE, range(1, 25))
        assert {k: round(v[1], 6) for k, v in m.seen.items()} == \
            {f"G{p:02d}": round(e, 6) for p, e in el.items() if e >= 10}
        u = np.array([almanac.position(alm[int(k[1:])], t) - PLACE for k in m.seen])
        h = np.column_stack([-u / np.linalg.norm(u, axis=1)[:, None], np.ones(len(u))])
        assert m.pdop == pytest.approx(po._dop(h, PLACE)["pdop"], rel=1e-6)


def test_forecast_limits():
    alm = constellation()
    whole = fc.forecast(alm, PLACE, START, 1, 60, ["gps", "g2"], 5)[0]
    west = fc.forecast(alm, PLACE, START, 1, 60, ["gps", "g2"], 5, (180, 360))[0]
    assert {k[0] for k in whole.seen} == {"G", "R"}
    assert west.hidden and {**west.seen, **west.hidden} == whole.seen and west.pdop >= whole.pdop
    k = next(k for k in whole.seen if k[0] == "G")
    alm[int(k[1:])]["health"] = 1                           # out of service
    assert k not in fc.forecast(alm, PLACE, START, 1, 60, ["gps"], 5)[0].seen
    late = START + dt.timedelta(days=20)                    # almanacs too old
    assert fc.usable(alm, late, ["gps"]) == 0 and fc.usable(alm, START, ["gps"]) == 24
    assert not fc.forecast(alm, PLACE, late, 1, 60, ["gps"])[0].seen
    with pytest.raises(ValueError):
        fc.forecast(alm, PLACE, START, 1, 0)


def test_wrong_almanac_and_shared_channel(tmp_path):
    """A wrong GLONASS almanac in the store is dropped; two satellites on one channel count once."""
    from gnsslab.live import EphemerisCache
    alm = constellation()
    a = dict(alm[po.sat_id("glonass", 15)], dT=1934.8, di=-0.238, e=0.0205)    # 26 Dec 2026
    assert not gnav.almanac_plausible(a)
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"almanacs": {**{str(k): v for k, v in alm.items()},
                                          str(po.sat_id("glonass", 15)): a}}, default=float))
    assert set(EphemerisCache(str(p)).almanacs) == set(alm) - {po.sat_id("glonass", 15)}
    m = fc.forecast(alm, PLACE, START, 1, 60, ["glonass"], 0)[0]
    glo = [k for k in alm if alm[k]["system"] == "glonass"]
    t = fc.gps_time(START)
    up = [k for k in glo if po.azimuth_elevation(PLACE, almanac.position(alm[k], t))[1] > 0]
    alm[up[0]]["channel"] = alm[up[1]]["channel"]
    n = fc.forecast(alm, PLACE, START, 1, 60, ["glonass"], 0)[0]
    assert len(m.seen) == len(up) and len(n.seen) == len(up) - 1 and n.pdop > m.pdop


def test_span_text():
    def w(a, b):
        return tuple(fc.Moment(START + dt.timedelta(hours=h)) for h in (a, b, a))
    assert fc.span_text(w(0, 0)).count(":") == 1 and "–" not in fc.span_text(w(0, 0))
    assert fc.span_text(w(0, 1)).count(" ") == 1 and fc.span_text(w(0, 24)).count(" ") == 2


def test_pdop_counts_the_clocks():
    four = [("gps", 0, 80), ("gps", 0, 20), ("gps", 120, 20), ("gps", 240, 20)]
    assert fc.pdop(four) < 3
    assert fc.pdop(four[:3]) == float("inf")
    # one satellite of another constellation brings a clock of its own: no gain, no loss
    assert fc.pdop(four + [("glonass", 60, 45)]) == pytest.approx(fc.pdop(four))
    assert fc.pdop(four[:3] + [("glonass", 60, 45)]) == float("inf")


def test_windows():
    ms = [fc.Moment(START + dt.timedelta(minutes=i), pdop=p)
          for i, p in enumerate([9, 3, 2, 4, float("inf"), 5])]
    assert [(a.pdop, b.pdop, c.pdop) for a, b, c in fc.windows(ms, 6)] == [(3, 4, 2), (5, 5, 5)]
    assert fc.windows(ms, 1) == []


def test_command(tmp_path, capsys):
    now = dt.datetime.now(dt.timezone.utc).replace(second=0, microsecond=0)
    cache, out = tmp_path / "c.json", tmp_path / "o.json"
    cache.write_text(json.dumps({"almanacs": {str(k): v for k, v in constellation(now).items()}},
                                default=float))
    arg = ["sky", "--cache", str(cache), "--hours", "2", "--locator", "JO50aa"]
    assert not cli.main(arg + ["--system", "gps+g2", "--azimuth", "300-60", "--json", str(out)])
    text = capsys.readouterr().out
    assert "48 almanacs" in text and "PDOP up to 6" in text
    z = json.loads(out.read_text())
    assert len(z) == 5 and z[0]["outside_sector"]
    with pytest.raises(SystemExit, match="No almanacs"):
        cli.main(arg + ["--system", "galileo"])
    for bad in (["--system", "nonsense"], ["--azimuth", "west"], ["--step", "0"]):
        with pytest.raises(SystemExit):
            cli.main(arg + bad)


def test_tab(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6 import QtCore, QtWidgets
    from gnsslab import live
    from gnsslab.gui import MainWindow
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    now = dt.datetime.now(dt.timezone.utc)
    cache = tmp_path / "c.json"
    monkeypatch.setattr(live, "default_cache_path", lambda: str(cache))
    w = MainWindow(QtCore.QSettings(str(tmp_path / "t.ini"), QtCore.QSettings.IniFormat))
    t = w.sky_tab
    t.calculate()
    assert "No almanacs" in t.label.text() and not t.moments
    cache.write_text(json.dumps({"almanacs": {str(k): v for k, v in constellation(now).items()}},
                                default=float))
    t.systems.setCurrentIndex(1)                            # GPS
    t.hours.setValue(3)
    t.az0.setValue(180)
    t.calculate()
    assert len(t.moments) == 19 and "24 almanacs" in t.label.text()
    t.slider.setValue(5)
    assert f"{len(t.moments[5].seen)} satellites" in t.when.text()
    assert t.cursors[0].value() == t.moments[5].time.timestamp()
    w.pos_tab.reference.setText("")
    t.calculate()
    assert "locator" in t.label.text() and not t.moments
    w.close()
    app.processEvents()


def run_result(alm, start, minutes=60, sector=(170, 310), base=0, week_end=False):
    """Result of a live run whose antenna sees only the azimuths of sector."""
    epochs = []
    for i in range(minutes * 6):
        t = fc.gps_time(start) + 10.0 * i
        ids = [k + base for k, a in alm.items() if a["system"] == "gps"
               for az, el in [po.azimuth_elevation(PLACE, almanac.position(a, t))]
               if el >= 5 and fc.in_sector(az % 360, sector)]
        epochs.append({"t_gps": t % 604800 + (604800 if week_end and i else 0),
                       "ecef": [float(x) for x in PLACE], "satellites": ids})
    utc = start + dt.timedelta(minutes=minutes)              # end of the run, as live
    return {"summary": {"utc": utc.strftime("%Y-%m-%d %H:%M:%S UTC")}, "epochs": epochs}


def test_learned_view(tmp_path):
    """Runs behind a window to the south-west teach the forecast that window."""
    from gnsslab import skyview
    alm, path = constellation(), str(tmp_path / "v.json")
    view = skyview.SkyView(path)
    assert not view and view.free(20, 50)                    # nothing known: free
    for h in range(0, 24, 2):
        assert view.learn(run_result(alm, START + dt.timedelta(hours=h)), alm) > 50
    assert view.learn(run_result(alm, START), alm) == 0      # not twice
    view.save()
    view = skyview.SkyView(path)
    assert len(view.runs) == 12
    text = open(path, encoding="utf-8").read()
    assert "ecef" not in text and "lat" not in text          # no position is kept
    a = fc.forecast(alm, PLACE, START, 12, 20, ["gps"], 10, view=view)
    b = fc.forecast(alm, PLACE, START, 12, 20, ["gps"], 10, (170, 310))
    same = sum(len(set(x.seen) & set(y.seen)) for x, y in zip(a, b))
    assert same > 0.9 * sum(len(y.seen) for y in b)
    assert same > 0.85 * sum(len(x.seen) for x in a)
    view.forget()
    assert not view and not (tmp_path / "v.json").exists()


def test_view_only_from_signals_every_satellite_sends():
    from gnsslab import skyview
    alm = constellation()
    with pytest.raises(ValueError, match="no GPS L1"):
        skyview.observations(run_result(alm, START, base=po.L5_ID), alm)
    with pytest.raises(ValueError, match="no almanacs"):
        skyview.observations(run_result(alm, START), constellation(START - dt.timedelta(days=40)))
    with pytest.raises(ValueError, match="fewer"):
        skyview.observations(run_result(alm, START, minutes=5), alm)
    for broken in ({}, {"epochs": [1]}, [], {"epochs": [{}] * 99, "summary": {}}):
        with pytest.raises(ValueError):
            skyview.SkyView().learn(broken, alm)
    # unhealthy satellites say nothing about the direction
    n = len(skyview.observations(run_result(alm, START), alm))
    assert len(skyview.observations(run_result(alm, START), alm, set(range(1, 13)))) < n


def test_view_over_the_change_of_the_week():
    """The time of a run runs on past 604800 s; the date in the summary is that of its end."""
    from gnsslab import skyview
    start = dt.datetime(2026, 12, 26, 23, 30, tzinfo=dt.timezone.utc)
    alm = constellation(start)
    z = run_result(alm, start)
    want = skyview.observations(z, alm)
    for e in z["epochs"]:
        e["t_gps"] += 604800 if e["t_gps"] < 302400 else 0
    assert skyview.observations(z, alm) == want


def test_cli_and_tab_learn(tmp_path, monkeypatch, capsys):
    pytest.importorskip("PySide6")
    from PySide6 import QtCore, QtWidgets
    from gnsslab import live, skyview
    from gnsslab.gui import MainWindow
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    alm = constellation(now)
    cache, run, bad = (tmp_path / n for n in ("c.json", "r.json", "bad.json"))
    cache.write_text(json.dumps({"almanacs": {str(k): v for k, v in alm.items()}}, default=float))
    run.write_text(json.dumps(run_result(alm, now - dt.timedelta(hours=2)), default=float))
    bad.write_text("no json")
    arg = ["sky", "--cache", str(cache), "--system", "gps", "--hours", "2",
           "--view-file", str(tmp_path / "v.json")]
    with pytest.raises(SystemExit, match="No view learned"):
        cli.main(arg + ["--view"])
    cli.main(arg + ["--learn", str(run), str(bad)])
    out = capsys.readouterr().out
    assert "not used" in out and "view learned from 1 run " in out

    monkeypatch.setattr(live, "default_cache_path", lambda: str(cache))
    monkeypatch.setattr(skyview, "default_path", lambda: str(tmp_path / "gui.json"))
    w = MainWindow(QtCore.QSettings(str(tmp_path / "t.ini"), QtCore.QSettings.IniFormat))
    t = w.sky_tab
    assert not t.learned.isEnabled() and not t.forget_action.isEnabled()
    t.systems.setCurrentIndex(1)
    t.calculate()
    free = sum(len(m.seen) for m in t.moments)
    t.learn([str(run), str(bad)])
    assert "Learned from 1 of 2 files" in t.label.text() and t.learned.isChecked()
    assert 0 < sum(len(m.seen) for m in t.moments) < free
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                        lambda *a: QtWidgets.QMessageBox.Yes)
    t._forget()
    assert not t.learned.isEnabled() and sum(len(m.seen) for m in t.moments) == free
    w.close()
    app.processEvents()


def test_only_satellites_that_send_the_signal():
    """GPS L2C from IIR-M, L5 from IIF; BeiDou-2 and the GEOs send neither B1C nor B2a."""
    alm = constellation()
    blocks = {p: ("IIR", "IIR-M", "IIF", "III")[p % 4] for p in range(1, 21)}     # 21–24 unknown

    def seen(systems, **kw):
        return {k for m in fc.forecast(alm, PLACE, START, 24, 30, systems, 5, **kw) for k in m.seen}
    every = {f"G{p:02d}" for p in range(1, 25)}
    assert seen(["gps"], blocks=blocks) == seen(["gps", "l5"], blocks=blocks) == every
    assert seen(["l5"]) == every                              # blocks not known: upper limit
    assert seen(["l2c"], blocks=blocks) == {f"G{p:02d}" for p in range(1, 25)
                                            if blocks.get(p) != "IIR"}
    assert seen(["l5"], blocks=blocks) == {f"G{p:02d}" for p in range(1, 25)
                                           if blocks.get(p) not in ("IIR", "IIR-M")}
    assert fc.usable(alm, START, ["l5"], blocks) == 14
    for prn, b1c in ((6, False), (19, True), (46, True), (60, False)):
        a = {"system": "beidou", "prn": prn}
        assert fc.sends(a, ["beidou"]) == fc.sends(a, ["b2a"]) == b1c and fc.sends(a, ["b1i"])


def test_notes_on_l5_and_l2c():
    bad, good = {po.L5_ID + 3: {"health": 1}}, {po.L5_ID + 3: {"health": 0}}
    assert fc.signal_notes(["gps", "e5a"], {}, bad) == []
    assert "satstatus" in fc.signal_notes(["l2c"], {}, bad)[0]
    assert fc.signal_notes(["l2c"], {3: "IIF"}, bad) == []
    assert "not usable" in fc.signal_notes(["l5"], {3: "IIF"}, bad)[0]
    assert fc.signal_notes(["l5"], {3: "IIF"}, {**bad, po.L5_ID + 4: {"health": 0}}) == []
    assert fc.signal_notes(["l5"], {3: "IIF"}, good) == []


def test_learn_after_a_live_run(tmp_path):
    from types import SimpleNamespace
    from gnsslab import skyview
    alm, path = constellation(), str(tmp_path / "v.json")
    z = run_result(alm, START)
    week = int(fc.gps_time(START) // 604800)
    rx = SimpleNamespace(
        solutions=[SimpleNamespace(t_gps=e["t_gps"], ecef=e["ecef"], sats=e["satellites"])
                   for e in z["epochs"]],
        _fix_week=lambda: week, almanac=SimpleNamespace(items=alm),
        cache=SimpleNamespace(ephemerides={}))
    assert skyview.after_run(rx, path) == "" and not skyview.SkyView(path)     # off as delivered
    v = skyview.SkyView(path)
    v.auto = True
    v.save()
    assert "learned from this run" in skyview.after_run(rx, path)
    v = skyview.SkyView(path)
    assert v.auto and len(v.runs) == 1
    assert v.learn(z, alm) == 0                               # its saved result is the same run
    assert skyview.after_run(rx, path) == ""
    v.forget()
    assert skyview.SkyView(path).auto and not skyview.SkyView(path)
    rx.solutions = rx.solutions[:10]
    assert "nothing learned" in skyview.after_run(rx, path)


def test_tab_6_teaches_tab_8(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    from types import SimpleNamespace
    from PySide6 import QtCore, QtWidgets
    from gnsslab import skyview
    from gnsslab.gui import MainWindow
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = MainWindow(QtCore.QSettings(str(tmp_path / "t.ini"), QtCore.QSettings.IniFormat))
    t, asked = w.sky_tab, []
    assert not t.auto_action.isChecked()
    t.auto_action.trigger()
    assert skyview.SkyView(skyview.default_path()).auto and t.view.auto

    def learned(rx):
        asked.append(rx)
        v = skyview.SkyView(skyview.default_path())
        v.cells, v.runs = {(200, 30): [5, 5]}, ["a run"]
        v.save()
        return "view of the antenna: learned"
    monkeypatch.setattr(skyview, "after_run", learned)
    for from_hackrf in (False, True):                       # a replay teaches nothing
        w.live_tab.worker, w.live_tab._from_hackrf = SimpleNamespace(rx="rx"), from_hackrf
        w.live_tab._finished()
        assert asked == ["rx"] * from_hackrf and t.learned.isEnabled() == from_hackrf
    t.auto_action.trigger()
    v = skyview.SkyView(skyview.default_path())
    assert not v.auto and len(v.runs) == 1
    w.close()
    app.processEvents()
