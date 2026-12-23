"""Precedence of the receiving threads over other programs."""
import subprocess
import sys

import pytest

from gnsslab import priority

CHILD = """
import os, subprocess, threading, time
from gnsslab import priority
stop, ok = threading.Event(), []
def busy(prefer):
    if prefer:
        ok.append(priority.prefer())
    while not stop.is_set():
        sum(range(1000))
def realtime():
    time.sleep(0.3)
    out = subprocess.run(["ps", "-M", "-p", str(os.getpid())], capture_output=True, text=True)
    return sum("97R" in line.split()[:6]
               for line in out.stdout.splitlines()[1:])
threads = [threading.Thread(target=busy, args=(p,)) for p in (True, False)]
for t in threads:
    t.start()
one = realtime()
priority.prefer_helpers(set())
two = realtime()
stop.set()
assert ok == [True] and (one, two) == (1, 2), (ok, one, two)
"""


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS only")
def test_the_calling_thread_and_later_the_helpers_get_precedence():
    r = subprocess.run([sys.executable, "-c", CHILD], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_nothing_happens_on_other_systems(monkeypatch):
    monkeypatch.setattr(priority.sys, "platform", "linux")
    assert priority.prefer() is False


def test_missing_system_call_is_no_error(monkeypatch):
    monkeypatch.setattr(priority.sys, "platform", "darwin")
    monkeypatch.setattr(priority.ctypes, "CDLL", refuse_library)
    assert priority.prefer() is False


def refuse_library(name):
    raise OSError
