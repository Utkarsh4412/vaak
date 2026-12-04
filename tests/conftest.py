"""Bound each test, including setup and teardown, on every supported platform."""

import faulthandler
import os
import threading

import pytest


def _abort_test(nodeid: str) -> None:
    os.write(2, f"\nTest deadline exceeded: {nodeid}\n".encode())
    faulthandler.dump_traceback()
    os._exit(124)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    timer = threading.Timer(30, _abort_test, args=(item.nodeid,))
    timer.daemon = True
    timer.start()
    try:
        yield
    finally:
        timer.cancel()
