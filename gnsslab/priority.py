"""Precedence for the threads that must keep up with the HackRF (macOS).

Other programs under full load push a thread of normal priority onto the efficiency cores;
tracking then falls behind and signal is lost (live, 23 Dec 2026: three times more than
25 s). The class "user interactive" is not enough: windows, emulators and virtual
machines have it too. The time-constraint class, meant for audio and measuring, comes
before all of these; it needs no special rights. Elsewhere nothing happens.
"""

from __future__ import annotations

import ctypes
import sys
import threading
from typing import Optional

THREAD_TIME_CONSTRAINT_POLICY = 2     # mach/thread_policy.h
# the HackRF delivers a block every 50 ms: in each such period up to 30 ms of computing
PERIOD_S, COMPUTATION_S, CONSTRAINT_S = 0.050, 0.030, 0.050


class _Timebase(ctypes.Structure):
    _fields_ = [("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32)]


class _TimeConstraint(ctypes.Structure):
    _fields_ = [("period", ctypes.c_uint32), ("computation", ctypes.c_uint32),
                ("constraint", ctypes.c_uint32), ("preemptible", ctypes.c_int)]


def prefer(ident: Optional[int] = None) -> bool:
    """Gives the calling thread (or the Python thread `ident`) precedence over other
    programs. True if it was accepted."""
    if sys.platform != "darwin":
        return False
    try:
        lib = ctypes.CDLL(None)
        lib.pthread_self.restype = ctypes.c_void_p
        lib.pthread_mach_thread_np.argtypes = [ctypes.c_void_p]
        lib.pthread_mach_thread_np.restype = ctypes.c_uint32
        base = _Timebase()
        lib.mach_timebase_info(ctypes.byref(base))
        ticks = [int(t * 1e9 * base.denom / base.numer)
                 for t in (PERIOD_S, COMPUTATION_S, CONSTRAINT_S)]
        policy = _TimeConstraint(*ticks, 1)
        thread = ctypes.c_uint32(lib.pthread_mach_thread_np(ident or lib.pthread_self()))
        return lib.thread_policy_set(thread, THREAD_TIME_CONSTRAINT_POLICY,
                                     ctypes.byref(policy), 4) == 0
    except (OSError, AttributeError, ZeroDivisionError):
        return False


def prefer_helpers(done: set) -> None:
    """The same for the helper threads of this process (queues between processes, search,
    messages). They compute next to nothing, but whoever holds Python's interpreter lock
    and gets no core stops the tracking as well. The main thread (window) is left out.
    done: threads already treated; call it again from time to time for new ones."""
    for t in threading.enumerate():
        if t is not threading.main_thread() and t.ident and t.ident not in done:
            prefer(t.ident)
            done.add(t.ident)
