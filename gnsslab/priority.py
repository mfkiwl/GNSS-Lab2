"""Precedence for the threads that must keep up with the HackRF (macOS).

Other programs under full load push a thread of normal priority onto the efficiency cores;
tracking then falls behind and signal is lost (live, 23 Dec 2026: twice more than 25 s).
The scheduler goes by the quality-of-service class of the thread, but for a program
started in a terminal or as a child process it caps the class until the process has
the role of a user interface. Neither needs special rights. Elsewhere nothing happens.
"""

from __future__ import annotations

import ctypes
import os
import sys

QOS_USER_INTERACTIVE = 0x21           # sys/qos.h
# setpriority(): role of a process. Not in Apple's public header; if it is refused, only
# the precedence is missing.
PRIO_DARWIN_ROLE, ROLE_DEFAULT, ROLE_UI = 6, 0, 2


def prefer() -> bool:
    """Gives the calling thread precedence over normal programs. True if it was accepted."""
    if sys.platform != "darwin":
        return False
    try:
        # the window's process already has a role, which macOS manages itself
        if os.getpriority(PRIO_DARWIN_ROLE, 0) == ROLE_DEFAULT:
            os.setpriority(PRIO_DARWIN_ROLE, 0, ROLE_UI)
    except OSError:
        pass
    try:
        return ctypes.CDLL(None).pthread_set_qos_class_self_np(QOS_USER_INTERACTIVE, 0) == 0
    except (OSError, AttributeError):
        return False
