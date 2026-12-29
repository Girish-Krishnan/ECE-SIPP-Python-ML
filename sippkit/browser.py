"""Browser setup for the in-browser notebooks.

Pyodide reports sys.platform as emscripten and leaves out the
_multiprocessing extension. Gymnasium imports that module at startup.
The cart-pole, mountain car, and pendulum demos never start worker
processes, so a stub is enough.
"""

from __future__ import annotations

import sys
import types


def in_browser() -> bool:
    return sys.platform == "emscripten"


def prepare() -> None:
    """Install the browser stubs. Safe to call on a laptop, where it does nothing."""
    if not in_browser():
        return
    if "_multiprocessing" in sys.modules:
        return
    stub = types.ModuleType("_multiprocessing")

    class SemLock:
        def __init__(self, *args, **kwargs):
            self._value = 1

        def acquire(self, *args, **kwargs):
            return True

        def release(self):
            return None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    SemLock.SEM_VALUE_MAX = 2**31 - 1
    stub.SemLock = SemLock
    stub.sem_unlink = lambda *args, **kwargs: None
    sys.modules["_multiprocessing"] = stub
    if "_posixshmem" not in sys.modules:
        shm = types.ModuleType("_posixshmem")
        shm.shm_open = lambda *args, **kwargs: -1
        shm.shm_unlink = lambda *args, **kwargs: None
        sys.modules["_posixshmem"] = shm
