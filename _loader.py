"""_loader.py — ctypes loader for the ping_stations shared library.

Automatically locates the compiled library (DLL/bin/) and configures
argtypes / restype for all exported functions.

Do not import this directly — use the individual ping_station_*.py wrappers.
"""

import ctypes
import os
import sys

_lib = None


def _find_library():
    here     = os.path.dirname(os.path.abspath(__file__))  # DLL/python/
    dll_root = os.path.normpath(os.path.join(here, "."))  # DLL/

    if sys.platform == "win32":
        name = "ping_stations.dll"
    elif sys.platform == "darwin":
        name = "libping_stations.dylib"
    else:
        name = "libping_stations.so"

    candidates = [
        os.path.join(dll_root, "bin",                  name),
        os.path.join(dll_root, "build",                name),
        os.path.join(dll_root, "build", "Release",     name),
        os.path.join(dll_root, "build", "Debug",       name),
    ]

    for path in candidates:
        if os.path.isfile(path):
            return os.path.abspath(path)

    raise FileNotFoundError(
        f"Cannot find '{name}'.\n"
        "Build the shared library first:\n\n"
        f"  cd \"{dll_root}\"\n"
        "  cmake -B build\n"
        "  cmake --build build --config Release\n\n"
        f"Expected location: {candidates[0]}"
    )


def _setup(lib):
    # Known stations — no arguments, return double
    for fn_name in ("ping_station_1", "ping_station_2", "ping_station_3"):
        fn = getattr(lib, fn_name)
        fn.argtypes = []
        fn.restype  = ctypes.c_double

    # Unknown stations — default position (no arguments)
    for fn_name in ("ping_station_1_unknown",
                    "ping_station_2_unknown",
                    "ping_station_3_unknown"):
        fn = getattr(lib, fn_name)
        fn.argtypes = []
        fn.restype  = ctypes.c_double

    # Unknown stations — custom position (two doubles: x, y)
    for fn_name in ("ping_station_1_unknown_pos",
                    "ping_station_2_unknown_pos",
                    "ping_station_3_unknown_pos"):
        fn = getattr(lib, fn_name)
        fn.argtypes = [ctypes.c_double, ctypes.c_double]
        fn.restype  = ctypes.c_double


def get_lib():
    global _lib
    if _lib is None:
        path = _find_library()
        _lib = ctypes.CDLL(path)
        _setup(_lib)
    return _lib
