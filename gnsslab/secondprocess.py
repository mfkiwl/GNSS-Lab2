"""Stage 16: the receiver of the second HackRF in a process of its own.

Python runs the threads of a process on one core at a time. With two HackRFs tracked one
after the other in the same thread that core is full as soon as other programs work hard
(live, 24 Dec 2026: 43 s of signal lost on each). Here an ordinary LiveReceiver
tracks and decodes the second HackRF in another process, with its own search and reading
processes. The first receiver holds a RemoteReceiver in its place, with the same methods as
far as it uses them.

Messages from the second process, pickled: ("ready",), ("report", line), ("suspend",)
(samples missing: the time tie has to be confirmed), ("channels", …) for the position,
("state", …) for the display, ("detail", name, view), ("has", …) and ("end", error).
To it: ("go",), ("want", sample), ("detail", name, sid), ("stop",). When the first process
ends in whatever way, its end of the pipe closes, and the second one stops.
"""

from __future__ import annotations

import atexit
import pickle
import queue
import threading
import time
from collections import deque
from dataclasses import replace
from types import SimpleNamespace
from typing import Callable, Dict, List, Optional, Tuple

from . import position as po

KEEP_S = 10.0            # measurements handed over per satellite
STATE_S = 0.5            # signal time between two states for the display
SNAPSHOT_S = 1.0         # channels at least this often, also when nobody asked
START_S = 30.0           # time for the process to start


def _cut(k: po.Channel, fs: float) -> po.Channel:
    """The last KEEP_S of a channel: all that an epoch needs."""
    a = max(0, len(k.sample) - int(KEEP_S / k.period_s))
    if not a:
        return k
    part = {n: None if (x := getattr(k, n)) is None else x[a:]
            for n in ("sample", "valid", "f_carrier", "carrier_phase", "cn0")}
    return replace(k, k_mark=k.k_mark - a, **part)


# ---- in the second process ---------------------------------------------------
class _Link:
    """The second process's end: threads for sending and for the commands."""

    def __init__(self, conn):
        self.conn = conn
        self.stop, self.go = threading.Event(), threading.Event()
        self.commands: deque = deque()
        self._out: "queue.Queue" = queue.Queue()
        self._want: Optional[int] = None
        self._last_channels = self._last_state = -10 ** 12
        self._has = -1
        self._sender = threading.Thread(target=self._send, daemon=True)
        self._sender.start()
        threading.Thread(target=self._receive, daemon=True).start()

    def put(self, *message) -> None:
        # pickled here: the receiver changes its objects while the thread sends
        self._out.put(pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL))

    def close(self) -> None:
        self._out.put(None)
        self._sender.join(3.0)

    def _send(self) -> None:
        try:
            while (raw := self._out.get()) is not None:
                self.conn.send_bytes(raw)
        except OSError:                                   # the first process is gone
            self.stop.set()

    def _receive(self) -> None:
        try:
            while True:
                m = self.conn.recv()
                if m[0] == "stop":
                    break
                if m[0] == "go":
                    self.go.set()
                else:
                    self.commands.append(m)
        except (EOFError, OSError):
            pass
        self.stop.set()
        self.go.set()

    def serve(self, rx) -> None:
        """After every step of the receiver: what the first process waits for."""
        details = {}
        while self.commands:
            m = self.commands.popleft()
            if m[0] == "want":
                self._want = m[1]
            elif m[0] == "detail":
                details[m[1]] = m[2]
        end = rx.ring.end
        if (self._want is not None and end >= self._want) or \
                end - self._last_channels >= SNAPSHOT_S * rx.fs:
            if self._want is not None and end >= self._want:
                self._want = None
            self._last_channels = end
            chans, _ = rx._collect_channels()
            self.put("channels", end, [_cut(k, rx.fs) for k in chans], rx.relative_doppler(),
                     rx.source.reference_time, rx.source.time_reliable)
        if end - self._last_state >= STATE_S * rx.fs:
            self._last_state = end
            self.state(rx)
        for name, sid in details.items():
            self.put("detail", name, rx.detail_view(name, sid))

    def state(self, rx) -> None:
        src = rx.source
        self.put("state", rx.channel_states(None), {k: (lc.eph, lc.tracker.prn) for k, lc in rx.channels.items()},
                 dict(dropped=src.dropped, backlog=src.backlog, info=dict(src.info),
                      load=rx.load(), compute_time=rx.compute_time, end=rx.ring.end,
                      data_gaps=list(rx.data_gaps), ionosphere=rx.ionosphere()))
        if rx.has_corr is not None and len(rx.has_col.messages) != self._has:
            self._has = len(rx.has_col.messages)
            self.put("has", rx.has_corr, self._has, rx.has_col.repeats)


def worker(conn, spec: tuple, time_reliable: bool, par) -> None:
    """Runs in the second process."""
    import signal
    from . import live
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)      # Ctrl+C: the first process ends us
    except (ValueError, OSError):                         # pragma: no cover
        pass
    link, error = _Link(conn), None

    class Receiver(live.LiveReceiver):
        def step(self, max_blocks: int = 8) -> int:
            n = super().step(max_blocks)
            link.serve(self)
            return n
    try:
        source = live._build_source(spec, process=True)
        source.time_reliable = time_reliable
        rx = Receiver(source, par,
                      message=lambda line: link.put("report", line))
        rx.tie = SimpleNamespace(tie=None, suspend=lambda: link.put("suspend"))
        link.put("ready")
        link.go.wait()
        if not link.stop.is_set():
            rx.run(link.stop)
            link.state(rx)
        error = rx.source.error
    except Exception as e:                     # noqa: BLE001 – reported to the first process
        error = f"{type(e).__name__}: {e}"
    link.put("end", error)
    link.close()


# ---- in the first process ----------------------------------------------------
class RemoteReceiver:
    """Stands in for the LiveReceiver of the second HackRF (LiveReceiver.partner)."""

    def __init__(self, source, par, message: Optional[Callable[[str], None]] = None):
        from . import live
        self._spec = live._source_spec(source)
        self.par = replace(par, fs=source.fs, positioning=False)
        self.fs = source.fs
        self.source = _RemoteSource(self, source)
        self.ring = SimpleNamespace(end=0)      # newest sample of the channels handed over
        self.channels: Dict[int, SimpleNamespace] = {}
        self.messages: deque = deque(maxlen=200)
        self._new: List[str] = []
        self._message = message
        self.tie = None                         # set by LiveReceiver.attach
        self._ex = self._stop = None            # the search runs in the other process
        self.has_corr = None
        self.has_col = SimpleNamespace(messages=range(0), repeats=0)
        self.load_value: Optional[float] = None
        self.compute_time = 0.0
        self.data_gaps: List[dict] = []
        self._chans: List[po.Channel] = []
        self._doppler: Dict[int, float] = {}
        self._states: List[dict] = []
        self._details: Dict[str, dict] = {}
        self._ionosphere = dict.fromkeys(("iono_params", "bdgim", "nequick", "b1i_iono"))

    # what the first receiver asks for
    def step(self, max_blocks: int = 8) -> int:
        """Takes in what the second process has sent."""
        n = 0
        while self.source.inbox:
            self._take(self.source.inbox.popleft())
            n += 1
        return n

    def expect(self, sample: float) -> None:
        """The next epoch needs the channels up to this sample of the second HackRF."""
        self.source.send("want", int(sample))

    def _collect_channels(self) -> Tuple[List[po.Channel], List[int]]:
        return self._chans, []

    def relative_doppler(self) -> Dict[int, float]:
        return self._doppler

    def ionosphere(self) -> dict:
        return self._ionosphere

    def load(self) -> Optional[float]:
        return self.load_value

    def channel_states(self, last) -> List[dict]:
        from .live import seen_from
        return [seen_from(z, self.channels[k].eph, last) for k, z in
                zip(sorted(self.channels), self._states)]

    def detail_view(self, name: str, sid: Optional[int] = None) -> dict:
        """The newest view that has arrived; the next one is asked for now."""
        self.source.send("detail", name, sid)
        z = self._details.get(name)
        if z is None:
            from . import livedetail
            return livedetail.empty(name, self.par.systems)
        # the caller marks the entries as those of the second HackRF
        return {k: [dict(x) if isinstance(x, dict) else x for x in v]
                if isinstance(v, list) else v for k, v in z.items()}

    def report(self, text: str) -> None:
        self._line(f"{self.ring.end / self.fs:7.1f} s  {self.par.label}: {text}")

    def _line(self, line: str) -> None:
        self.messages.append(line)
        self._new.append(line)
        if self._message:
            self._message(line)

    def _take(self, m: tuple) -> None:
        if m[0] == "report":
            self._line(m[1])
        elif m[0] == "suspend":
            if self.tie is not None:
                self.tie.suspend()
        elif m[0] == "channels":
            _, self.ring.end, self._chans, self._doppler, ref, reliable = m
            self.source.reference_time, self.source.time_reliable = ref, reliable
        elif m[0] == "state":
            _, self._states, chans, z = m
            self.channels = {k: SimpleNamespace(eph=e, prn=k, tracker=SimpleNamespace(prn=p))
                             for k, (e, p) in chans.items()}
            self.source.dropped, self.source.backlog = z["dropped"], z["backlog"]
            self.source.info = z["info"]
            self.load_value, self.compute_time = z["load"], z["compute_time"]
            self.data_gaps, self._ionosphere = z["data_gaps"], z["ionosphere"]
        elif m[0] == "detail":
            self._details[m[1]] = m[2]
        elif m[0] == "has":
            new, old = m[1], self.has_corr
            if old is not None:                 # counted here, where they are applied
                new.used, new.rejected = old.used, old.rejected
            self.has_corr = new
            self.has_col = SimpleNamespace(messages=range(m[2]), repeats=m[3])
        elif m[0] == "end":
            self._chans, self._doppler = [], {}
            if m[1]:
                self.source.error = m[1]
                self.report(f"second HackRF stopped: {m[1]}")


class _RemoteSource:
    """The source of a RemoteReceiver: starts and ends the second process."""

    def __init__(self, rx: RemoteReceiver, source):
        self._rx = rx
        self.fs, self.fmt, self.name = source.fs, source.fmt, source.name
        self.command = getattr(source, "command", None)
        self.blocking = False
        self.reference_time, self.time_reliable = source.reference_time, source.time_reliable
        self.dropped = self.backlog = 0
        self.info: dict = {}
        self.error: Optional[str] = None
        self.inbox: deque = deque()
        self.proc = self._conn = None
        self._lock = threading.Lock()           # stop() comes from other threads
        self._ready, self._ended = threading.Event(), threading.Event()

    @property
    def finished(self) -> bool:
        return self._ended.is_set() and not self.inbox

    def start(self) -> None:
        """Returns when the second process is ready, so that both streams start together."""
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        self._conn, child = ctx.Pipe()
        # not a daemon: it starts processes of its own (reading, search)
        self.proc = ctx.Process(target=worker, name="gnsslab-second", daemon=False,
                                args=(child, self._rx._spec, self.time_reliable,
                                      self._rx.par))
        self.proc.start()
        child.close()
        # before multiprocessing waits for its children at the end of the program
        atexit.register(self.stop)
        threading.Thread(target=self._receive, daemon=True).start()
        until = time.time() + START_S
        while not self._ready.wait(0.1) and not self._ended.is_set() and time.time() < until:
            pass
        self.send("go")

    def _receive(self) -> None:
        ended = False
        try:
            while True:
                m = pickle.loads(self._conn.recv_bytes())
                if m[0] == "ready":
                    self._ready.set()
                    continue
                self.inbox.append(m)
                ended = ended or m[0] == "end"
        except (EOFError, OSError):
            if not ended:
                self.inbox.append(("end", "its process ended unexpectedly"))
            self._ended.set()

    def send(self, *message) -> None:
        if self._conn is None or self._ended.is_set():
            return
        try:
            with self._lock:
                self._conn.send(message)
        except OSError:                                    # it has ended: _receive reports it
            pass

    def stop(self) -> None:
        self.send("stop")

    def wait(self, timeout: Optional[float] = None) -> None:
        if self.proc is None:
            return
        self.proc.join(timeout)
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(2.0)
        self._ended.wait(1.0)
        atexit.unregister(self.stop)
        self._rx.step()
