"""Precedence of the receiving threads over other programs."""
import subprocess
import sys

import pytest

from gnsslab import priority

CHILD = """
import ctypes, os, threading
from gnsslab import priority
qos = ctypes.CDLL(None).qos_class_self
got = {}
def run(name, prefer):
    got[name] = (priority.prefer() if prefer else None, qos())
for name, prefer in (("receiver", True), ("other", False)):
    t = threading.Thread(target=run, args=(name, prefer)); t.start(); t.join()
assert got["receiver"] == (True, priority.QOS_USER_INTERACTIVE), got
assert got["other"][1] != priority.QOS_USER_INTERACTIVE, got
assert os.getpriority(priority.PRIO_DARWIN_ROLE, 0) != priority.ROLE_DEFAULT
"""


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS only")
def test_only_the_calling_thread_gets_precedence():
    r = subprocess.run([sys.executable, "-c", CHILD], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_nothing_happens_on_other_systems(monkeypatch):
    monkeypatch.setattr(priority.sys, "platform", "linux")
    assert priority.prefer() is False


def test_refused_role_is_no_error(monkeypatch):
    def refuse(*a):
        raise PermissionError
    monkeypatch.setattr(priority.sys, "platform", "darwin")
    monkeypatch.setattr(priority.os, "getpriority", refuse, raising=False)
    monkeypatch.setattr(priority.ctypes, "CDLL", refuse_library)
    assert priority.prefer() is False


def refuse_library(name):
    raise OSError
