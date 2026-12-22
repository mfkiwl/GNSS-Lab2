"""Live views of tabs 2–5: what the running receiver of tab 6 does in each step.

Each step tab gets a switch "Recording | Live" on its first live run. The live
page shows search, tracking, navigation message or position of the running
receiver; the recording page stays as it was. The receiver collects the details
(livedetail.py) only for the tab on the screen, and only that one is drawn.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from . import gui as g
from . import livedetail
from . import navigation as nav
from . import position as po

LEFT = QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter
RIGHT = QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter
MARK = QtCore.Qt.UserRole + 1             # table cells: the row colour they carry
KIND_COLORS = ("#9aa4ad", "#4c9be8", "#59c07a", "#e8b04c", "#b07ad8", "#e87a9a")


def _num(v, fmt: str, none: str = "–") -> str:
    return none if v is None or not np.isfinite(v) else format(v, fmt)


def _color_of(sid: int, sids) -> str:
    """Colour of a satellite: the same in all live views while the set stays."""
    return g.COLORS[list(sids).index(sid) % len(g.COLORS)]


class LivePanel(QtWidgets.QWidget):
    """Base: header line with the state of the receiver, then the view."""
    view = ""

    def __init__(self, main):
        super().__init__()
        self.main = main
        self.sid: Optional[int] = None               # satellite chosen in the table
        self.lay = QtWidgets.QVBoxLayout(self)
        self.lay.setContentsMargins(0, 0, 0, 0)
        self.head = QtWidgets.QLabel("No live run yet.")
        self.head.setWordWrap(True)
        self.lay.addWidget(self.head)
        self.build()

    def build(self) -> None:
        raise NotImplementedError

    def draw(self, d: dict, z: dict) -> None:
        raise NotImplementedError

    def clear(self) -> None:
        """A new run begins: nothing of the last one stays."""
        self.sid = None

    def header(self, html: str) -> None:
        self.head.setText(html)

    def fill(self, table, rows, sids, left=()) -> None:
        """Table rows ((texts), mark) in place: scroll position and selection stay."""
        table.blockSignals(True)
        head = table.horizontalHeader()
        head.setSectionResizeMode(QtWidgets.QHeaderView.Interactive)
        table.setRowCount(len(rows))
        for i, (values, mark) in enumerate(rows):
            for j, w in enumerate(values):
                it = table.item(i, j)
                if it is not None and it.text() == str(w) \
                        and it.data(MARK) == (mark or ""):
                    continue
                it = g._cell(w, LEFT if j in left else RIGHT)
                it.setData(MARK, mark or "")
                if mark:
                    g._mark(it, mark)
                table.setItem(i, j, it)
            table.item(i, 0).setData(QtCore.Qt.UserRole, sids[i])
        if self.sid in sids:
            table.selectRow(list(sids).index(self.sid))
        else:
            table.clearSelection()
        head.setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)   # once for all cells
        table.blockSignals(False)

    def chosen(self, table) -> None:
        if table.selectedItems():
            self.sid = table.item(table.currentRow(), 0).data(QtCore.Qt.UserRole)
            self.main.live_panels.request()


class SearchPanel(LivePanel):
    view = "search"
    COLUMNS = ["Sat", "State", "Significance", "C/N0 [dB-Hz]", "Doppler [Hz]", "Searched"]
    LOG = ["Time [s]", "System", "Integration", "PRNs", "Below horizon", "Duration [s]", "Found"]
    BARS = {"tracked": "#2ca02c", "found, not tracked": "#98df8a", "implausible": "#ff7f0e"}

    def build(self):
        self.summary = QtWidgets.QLabel("")
        self.summary.setWordWrap(True)
        self.lay.addWidget(self.summary)
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.p_bars = g._plot("Last search of each satellite (green = tracked, light green = "
                              "found, orange = implausible, grey = not found)", "satellite",
                              "σ above noise")
        split.addWidget(self.p_bars)
        low = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.table = g._table(self.COLUMNS)
        self.log = g._table(self.LOG)
        low.addWidget(self.table)
        low.addWidget(self.log)
        low.setSizes([600, 700])
        split.addWidget(low)
        split.setSizes([300, 380])
        self.lay.addWidget(split, 1)

    def draw(self, d, z):
        rows = d["rows"]
        names = g.SYSTEM_NAMES
        count = {s: sum(1 for r in rows if r["state"] == s)
                 for s in ("tracked", "below the horizon", "not found")}
        now = " · ".join(
            ("second HackRF: " if i else "")
            + (f"searching {names[x['running']]} for {x['running_s']:.0f} s"
               if x["running"] else f"next search in {x['next_s']:.0f} s")
            for i, x in enumerate(d["devices"])) if not z.get("finished") else "run finished"
        self.summary.setText(
            f"<b>{d['tracked']} satellites tracked</b> · {now} · {len(d['log'])} searches · "
            f"{count['not found']} not found, {count['below the horizon']} left out below "
            "the horizon")
        systems = [s for s in d["systems"] if s in g.PRN_RANGE]
        self.p_bars.clear()
        if systems:
            bars = [r for r in rows if r["significance"] is not None and r["system"] in systems]
            if bars:
                # the same system on both HackRFs: the bar of the second one narrower, in front
                both = set(d["devices"][0]["systems"])
                self.p_bars.addItem(pg.BarGraphItem(
                    x=[g._bar_x(r["system"], r["prn"], systems) for r in bars],
                    height=[r["significance"] for r in bars],
                    width=[0.35 if r.get("device") and r["system"] in both else 0.7
                           for r in bars], pens=[None] * len(bars),
                    brushes=[pg.mkBrush(self.BARS.get(r["state"], "#9a9a9a")) for r in bars]))
            for level in {x["threshold"] for x in d["devices"]}:
                self.p_bars.addItem(pg.InfiniteLine(
                    pos=level, angle=0, pen=pg.mkPen("r", style=QtCore.Qt.DashLine)))
            ticks, dividers = g._bar_ticks(systems)
            self.p_bars.getAxis("bottom").setTicks([ticks])
            self.p_bars.setLabel("bottom", g._bar_label(systems))
            for x in dividers:
                self.p_bars.addItem(pg.InfiniteLine(pos=x, angle=90,
                                                    pen=pg.mkPen("#888888", width=1)))
        order = {"tracked": 0, "found, not tracked": 1}
        rows = sorted(rows, key=lambda r: (order.get(r["state"], 2), -(r["significance"] or 0.0)))
        mark = {"tracked": "ok", "found, not tracked": "partial", "implausible": "error"}
        self.fill(self.table, [((r["name"], r["state"], _num(r["significance"], ".1f"),
                                 _num(r["cn0"], ".1f"), _num(r["doppler"], "+.0f"),
                                 f"{r['age_s']:.0f} s ago"), mark.get(r["state"]))
                               for r in rows], [r["sid"] for r in rows], left=(1, 5))
        log = d["log"][::-1]
        self.fill(self.log, [((f"{x['t']:.0f}", names.get(x["system"], x["system"])
                               + (" (B)" if x.get("device") else ""),
                               "/".join(map(str, x["stages"])) + " ms", x["prns"], x["skipped"],
                               f"{x['compute_time']:.1f}", ", ".join(x["found"]) or "none"), None)
                             for x in log], list(range(len(log))), left=(1, 6))


class TrackPanel(LivePanel):
    view = "tracking"
    COLUMNS = ["Sat", "Status", "Tracked [s]", "C/N0 [dB-Hz]", "Locked, 10 s [%]",
               "Doppler [Hz]", "Rate [Hz/s]"]

    def build(self):
        self.table = g._table(self.COLUMNS)
        self.table.itemSelectionChanged.connect(lambda: self.chosen(self.table))
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        split.setChildrenCollapsible(False)
        split.addWidget(self.table)
        self.subtabs = QtWidgets.QTabWidget()
        over = QtWidgets.QWidget()
        lay = QtWidgets.QGridLayout(over)
        self.p_cn0 = g._plot("Signal strength, last 36 s (colours as in the table, chosen "
                             "satellite bold)", "run time [s]", "C/N0 [dB-Hz]")
        self.p_dopp = g._plot("Doppler relative to the mean", "run time [s]", "Hz")
        self.p_lock = g._plot("PLL lock indicator (1 = locked)", "run time [s]", "cos 2Δφ")
        lay.addWidget(self.p_cn0, 0, 0, 1, 2)
        lay.addWidget(self.p_dopp, 1, 0)
        lay.addWidget(self.p_lock, 1, 1)
        self.subtabs.addTab(over, "Overview")
        chan = QtWidgets.QWidget()
        lay = QtWidgets.QGridLayout(chan)
        self.p_iq = g._plot("Prompt I/Q", "I", "Q")
        self.p_iq.setAspectLocked(True)
        self.p_iqtime = g._plot("Prompt I and Q, last 3 s (coherent sums)", "run time [s]")
        self.p_epl = g._plot("|Early|, |Prompt|, |Late| (50 ms average)", "run time [s]")
        self.p_disc = g._plot("Discriminators: DLL [chips], PLL [cycles]", "run time [s]")
        for i, p in enumerate((self.p_iq, self.p_iqtime, self.p_epl, self.p_disc)):
            lay.addWidget(p, i // 2, i % 2)
            if i:
                g._legend(p)
        for p in (self.p_epl, self.p_disc):
            p.setXLink(self.p_iqtime)
        self.subtabs.addTab(chan, "Channel (choose in the table)")
        self.subtabs.setMinimumHeight(220)
        self.subtabs.currentChanged.connect(lambda _: self.main.live_panels.redraw())
        split.addWidget(self.subtabs)
        split.setSizes([220, 460])
        self.lay.addWidget(split, 1)

    def draw(self, d, z):
        chans = d["channels"]
        sids = [c["sid"] for c in chans]
        if self.sid not in sids:
            self.sid = d["sid"]
        rows = []
        for c in chans:
            good = c["pll"] and (c["locked"] or 0) > 0.8
            status = "locked" if good else "weak" if c["pll"] else \
                "settling" if not c["bit_boundary"] else "FLL"
            f = c["doppler"][np.isfinite(c["doppler"])]
            cn0 = c["cn0"][np.isfinite(c["cn0"])]
            rows.append(((c["name"], status, f"{c['since_s']:.0f}",
                          f"{cn0[-1]:.1f}" if cn0.size else "–",
                          "–" if c["locked"] is None else f"{100 * c['locked']:.0f}",
                          f"{f[-1]:+.0f}" if f.size else "–", _num(c["rate"], "+.2f")),
                         "ok" if good else "partial" if not c["bit_boundary"] else "error"))
        self.fill(self.table, rows, sids, left=(1, 6))
        for i, sid in enumerate(sids):                    # the name in the colour of its curves
            it = self.table.item(i, 0)
            font = it.font()
            if not font.bold():
                font.setBold(True)
                it.setFont(font)
            it.setForeground(QtGui.QColor(_color_of(sid, sids)))
        if self.subtabs.currentIndex() == 1:
            tr = d["track"]
            if tr is not None and len(tr) > 20:
                g._draw_channel(tr, int(self.main.track_tab.coh.currentText()), self.p_iq,
                                self.p_iqtime, self.p_epl, self.p_disc)
            return
        for p in (self.p_cn0, self.p_dopp, self.p_lock):
            p.clear()
        for c in chans:
            if not len(c["t"]):
                continue
            pen = pg.mkPen(_color_of(c["sid"], sids), width=2.5 if c["sid"] == self.sid else 1.2)
            self.p_cn0.plot(c["t"], c["cn0"], pen=pen, connect="finite")
            f = c["doppler"]
            mid = np.median(f[np.isfinite(f)]) if np.isfinite(f).any() else 0.0
            self.p_dopp.plot(c["t"], f - mid, pen=pen, connect="finite")
            self.p_lock.plot(c["t"], c["lock"], pen=pen, connect="finite")
        self.p_dopp.setYRange(-30, 30)
        self.p_lock.setYRange(-0.2, 1.05)


class NavPanel(LivePanel):
    view = "navigation"
    COLUMNS = ["Sat", "State", "Messages ok", "Last message", "Week", "Satellite time",
               "Ephemeris", "Reference time t_oe [s]"]

    def build(self):
        self.table = g._table(self.COLUMNS)
        self.table.itemSelectionChanged.connect(lambda: self.chosen(self.table))
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        split.setChildrenCollapsible(False)
        split.addWidget(self.table)
        self.p_msgs = g._plot("Decoded messages of the last minute – colour = type, "
                              "red = parity/CRC error, grey = still arriving", "run time [s]")
        self.p_msgs.setMinimumHeight(140)
        split.addWidget(self.p_msgs)
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderLabels(["Field", "Value", "Unit"])
        self.tree.header().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        split.addWidget(self.tree)
        split.setSizes([200, 300, 160])
        self.lay.addWidget(split, 1)
        self._shown = None
        self._units = {n: t[4] for tab in list(nav.FIELDS_SF.values())
                       + [nav.FIELDS_IONO_UTC, nav.FIELDS_PAGE] for n, t in tab.items()}

    def clear(self):
        super().clear()
        self._shown = None
        self.tree.clear()

    def draw(self, d, z):
        chans = d["channels"]
        sids = [c["sid"] for c in chans]
        if self.sid not in sids:
            self.sid = d["sid"]
        states = {k["prn"] + (livedetail.DEVICE_B if k.get("device") else 0): k["state"]
                  for k in z["channels"]}
        rows = []
        for c in chans:
            when = "–" if c["time_s"] is None else \
                nav.gps_time_text(None, c["time_s"] % nav.WEEK_S).split(" (")[0]
            rows.append(((c["name"], states.get(c["sid"], ""),
                          f"{c['ok']}/{c['stored']}" if c["stored"] else "–",
                          "–" if c["last_s"] is None else f"{max(0.0, c['last_s']):.0f} s ago",
                          _num(c["week"], "d"), when, c["source"] or "–", _num(c["toe"], ".0f")),
                         "ok" if c["source"] and c["time_s"] is not None and not c["health"]
                         else "partial" if c["stored"] or c["source"] else "error"))
        self.fill(self.table, rows, sids, left=(1, 5, 6, 7))
        self._bars(chans, d["now"])
        chosen = next((c for c in chans if c["sid"] == d["sid"]), None)
        if chosen is not None and d["sid"] == self.sid:
            self._fields(chosen)

    def _bars(self, chans, now):
        p = self.p_msgs
        p.clear()
        for i, c in enumerate(chans):
            ms = c["messages"]
            if not ms:
                continue
            brushes = []
            for m in ms:
                color = QtGui.QColor("#cccccc" if m["ok"] is None else "#e64646"
                                     if not m["ok"] else KIND_COLORS[m["kind"] % len(KIND_COLORS)])
                color.setAlpha(130 if m["ok"] is False else 90)
                brushes.append(pg.mkBrush(color))
            p.addItem(pg.BarGraphItem(x0=[m["t"] for m in ms],
                                      width=[0.97 * m["length"] for m in ms],
                                      y0=[i - 0.42] * len(ms), height=[0.84] * len(ms),
                                      brushes=brushes, pens=[None] * len(ms)))
            if ms[0]["length"] < 1.0:
                continue                                  # D2: 0.6 s, no room for a label
            for m in ms:
                if m["t"] < now - livedetail.MESSAGES_S + 1:
                    continue
                txt = pg.TextItem(m["label"], color="#333", anchor=(0, 0.5))
                font = txt.textItem.font()
                font.setPointSizeF(8)
                txt.setFont(font)
                txt.setPos(m["t"], i)
                p.addItem(txt)
        p.getAxis("left").setTicks([[(i, c["name"]) for i, c in enumerate(chans)]])
        p.setYRange(-0.5, max(1, len(chans)) - 0.5, padding=0.02)
        p.setXRange(max(0.0, now - livedetail.MESSAGES_S), max(now, 10.0), padding=0.01)

    def _fields(self, c):
        """Ephemeris and newest message of each type; rebuilt only when they changed."""
        key = (c["sid"], repr(c["ephemeris"]), repr(c["latest"]))
        if key == self._shown:
            return
        same = self._shown is not None and self._shown[0] == c["sid"]
        opened = {self.tree.topLevelItem(i).text(0) for i in range(self.tree.topLevelItemCount())
                  if self.tree.topLevelItem(i).isExpanded()} if same else {"Ephemeris"}
        bar = self.tree.verticalScrollBar().value() if same else 0
        self._shown = key
        self.tree.clear()

        def block(title, note, fields):
            top = QtWidgets.QTreeWidgetItem([title, note, ""])
            self.tree.addTopLevelItem(top)
            for name, v in fields.items():
                text = str(v) if isinstance(v, (int, str, np.integer)) else f"{v:.12g}"
                it = QtWidgets.QTreeWidgetItem([str(name), text, self._units.get(name, "")])
                it.setTextAlignment(1, RIGHT)
                top.addChild(it)
            top.setExpanded(title in opened)
        if c["ephemeris"]:
            block("Ephemeris", f"{c['name']}, {c['source']}", c["ephemeris"])
        for name, fields in sorted(c["latest"].items()):
            block(name, "newest message", fields)
        if not self.tree.topLevelItemCount():
            self.tree.addTopLevelItem(QtWidgets.QTreeWidgetItem(
                [c["name"], "no message yet", ""]))
        self.tree.verticalScrollBar().setValue(bar)


class PosPanel(LivePanel):
    view = "position"

    def build(self):
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.text = QtWidgets.QLabel("–")
        self.text.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.text.setWordWrap(True)
        self.text.setAlignment(QtCore.Qt.AlignTop | QtCore.Qt.AlignLeft)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.text)
        split.addWidget(scroll)
        self.p_sky = g._plot("Sky view (blue used, grey without ephemeris, red rejected)")
        self.p_sky.setAspectLocked(True)
        self.p_sky.hideAxis("bottom")
        self.p_sky.hideAxis("left")
        self.p_sky.showGrid(False, False)
        self.p_cloud = g._plot("Positions relative to the moving mean", "east [m]", "north [m]")
        self.p_cloud.setAspectLocked(True)
        self.p_radar = g._radar_plot("Deviation from the exact position")
        self.radar_label = QtWidgets.QLabel("")
        self.radar_label.setWordWrap(True)
        self.views = QtWidgets.QTabWidget()
        self.views.addTab(self.p_cloud, "Cloud")
        self.views.addTab(self.p_radar, "Radar")
        upper = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        upper.addWidget(self.p_sky)
        upper.addWidget(self.views)
        self.series = QtWidgets.QTabWidget()
        self.p_enu = g._plot("Position relative to the moving mean, last 10 min",
                             "run time [s]", "m")
        self.p_res = g._plot("Residuals (measured − computed), last 10 min", "run time [s]", "m")
        self.p_dop = g._plot("Satellites used and PDOP, last 10 min", "run time [s]")
        for p, name in ((self.p_enu, "East, north, up"), (self.p_res, "Residuals"),
                        (self.p_dop, "Satellites and PDOP")):
            g._legend(p)
            p.setMinimumHeight(120)
            self.series.addTab(p, name)
        self.series.currentChanged.connect(lambda _: self.main.live_panels.redraw())
        right = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        right.setChildrenCollapsible(False)
        right.addWidget(upper)
        right.addWidget(self.series)
        right.setSizes([380, 260])
        split.addWidget(right)
        split.setSizes([480, 900])
        self.lay.addWidget(split, 1)
        self.lay.addWidget(self.radar_label)

    def draw(self, d, z):
        self.text.setText(g._live_text(z))
        g._draw_live(z, self.main.pos_tab.exact_position(), self.p_sky, self.p_cloud,
                     self.p_radar, self.radar_label)
        for p in (self.p_enu, self.p_res, self.p_dop):
            p.clear()
        zz, t = z["summary"], d["t"]
        if not len(t):
            return
        shown = self.series.currentIndex()
        # no line across a pause: a NaN point between solutions more than 5 s apart
        cut = np.flatnonzero(np.diff(t) > 5.0) + 1

        def curve(p, x, y, color, name):
            p.plot(np.insert(x, cut, np.nan), np.insert(np.asarray(y, float), cut, np.nan),
                   pen=pg.mkPen(color, width=1.5), name=name, connect="finite")
        if shown == 0 and zz and z["points"]:
            pts = np.array(z["points"])
            if len(pts) == len(t):
                enu = (pts[:, :3] - np.array(zz["ecef"])) @ po.enu_matrix(zz["lat"], zz["lon"]).T
                for i, name in enumerate(("east", "north", "up")):
                    curve(self.p_enu, t, enu[:, i], g.COLORS[i], name)
        elif shown == 1:
            for i, (sid, r) in enumerate(d["residuals"].items()):
                curve(self.p_res, t, r, g.COLORS[i % len(g.COLORS)], po.sat_label(sid))
        elif shown == 2:
            curve(self.p_dop, t, d["satellites"], g.COLORS[0], "satellites used")
            curve(self.p_dop, t, np.minimum(d["pdop"], 30.0), g.COLORS[1], "PDOP (up to 30)")


class LivePanels(QtCore.QObject):
    """Puts the live pages into the step tabs and feeds the one on the screen."""

    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.rx = None
        self.state: Optional[dict] = None
        self.details: dict = {}
        self.pages = {}                              # tab → (switch, stack, panel)
        for tab, cls in ((main.acq_tab, SearchPanel), (main.track_tab, TrackPanel),
                         (main.nav_tab, NavPanel), (main.pos_tab, PosPanel)):
            recording = QtWidgets.QWidget()
            lay = tab.layout()
            recording.setLayout(lay)                  # moves the widgets along
            lay.setContentsMargins(0, 0, 0, 0)
            outer = QtWidgets.QVBoxLayout(tab)
            switch = QtWidgets.QTabBar()
            switch.setDrawBase(False)
            switch.setExpanding(False)
            switch.addTab("Recording")
            switch.addTab("Live")
            switch.setTabToolTip(0, "results of this step for the chosen recording")
            switch.setTabToolTip(1, "this step of the live receiver (tab 6)")
            switch.hide()                             # until the first live run
            stack = QtWidgets.QStackedWidget()
            panel = cls(main)
            stack.addWidget(recording)
            stack.addWidget(panel)
            switch.currentChanged.connect(stack.setCurrentIndex)
            switch.currentChanged.connect(lambda _: self.request())
            outer.addWidget(switch)
            outer.addWidget(stack, 1)
            self.pages[tab] = (switch, stack, panel)
        main.tabs.currentChanged.connect(lambda _: self.tab_changed())

    @property
    def panels(self) -> dict:
        return {p.view: p for _, _, p in self.pages.values()}

    def current(self) -> Optional[LivePanel]:
        """The live page on the screen, if any."""
        page = self.pages.get(self.main.tabs.currentWidget())
        return page[2] if page and page[0].currentIndex() == 1 else None

    def begin(self, rx) -> None:
        """A live run starts: every step tab shows its live page."""
        self.rx, self.state, self.details = rx, None, {}
        for switch, _, panel in self.pages.values():
            panel.clear()
            switch.show()
            switch.setCurrentIndex(1)
            panel.header("Live run started – waiting for the first data …")
        self.request()

    def show_recording(self, tab) -> None:
        """New results for a recording: show them, unless a live run is going on."""
        if self.main.live_tab.worker is None:
            self.pages[tab][0].setCurrentIndex(0)

    def request(self) -> None:
        """Tell the receiver which details are needed (from the next state on)."""
        panel = self.current()
        if self.rx is not None:
            self.rx.detail = ((panel.view,), panel.sid) if panel else ((), None)
        self.redraw()

    def tab_changed(self) -> None:
        self.request()
        lt = self.main.live_tab
        if self.main.tabs.currentWidget() is lt and lt.worker is not None and lt.last_state:
            lt.draw(lt.last_state)                    # was not drawn while hidden

    def show_state(self, z: dict) -> None:
        self.state = z
        d = z.get("detail") or {}
        if d.get("error"):
            self.main.log("ERROR (live view): " + d["error"])
        else:
            self.details.update(d)
        lt = self.main.live_tab
        light = lt.light.text()
        text = "<b>Live</b> · " + lt.status.text() + (f"<br>{light}" if light else "")
        if z.get("finished"):
            for p in self.panels.values():           # the last state fills every tab
                p.header(text)
                if p.view in self.details:
                    p.draw(self.details[p.view], z)
            return
        panel = self.current()
        if panel is not None:
            panel.header(text)
            self.redraw()

    def redraw(self) -> None:
        panel = self.current()
        if panel is not None and self.state is not None and panel.view in self.details:
            panel.draw(self.details[panel.view], self.state)
