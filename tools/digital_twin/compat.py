"""Small Python 2.7/3 compatibility layer for Ubuntu 16.04's ROS agent."""
import math
import time


def finite(value):
    return not math.isnan(value) and not math.isinf(value)


if hasattr(time, 'monotonic'):
    monotonic = time.monotonic
else:
    # ROS Kinetic normally uses Python 2.7. Linux CLOCK_MONOTONIC avoids
    # extending command leases if NTP adjusts wall-clock time.
    import ctypes
    class Timespec(ctypes.Structure):
        _fields_ = [('seconds', ctypes.c_long), ('nanoseconds', ctypes.c_long)]
    _clock_gettime = ctypes.CDLL('librt.so.1', use_errno=True).clock_gettime
    _clock_gettime.argtypes = [ctypes.c_int, ctypes.POINTER(Timespec)]
    _clock_gettime.restype = ctypes.c_int

    def monotonic():
        value = Timespec()
        if _clock_gettime(1, ctypes.byref(value)) != 0:
            raise OSError(ctypes.get_errno(), 'CLOCK_MONOTONIC failed')
        return value.seconds + value.nanoseconds / 1e9


try:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
except ImportError:
    from BaseHTTPServer import BaseHTTPRequestHandler, HTTPServer
    from SocketServer import ThreadingMixIn
    class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
        daemon_threads = True
