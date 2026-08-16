import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _loader import get_lib

def ping_station_3_unknown(pos=None):
    """Distance from unknown station 3 to the controllable phone.

    Parameters
    ----------
    pos : array-like of length 2, optional
        [x, y] of the controllable phone.
        If omitted, uses the fixed first-phone position.
    """
    lib = get_lib()
    if pos is None:
        return lib.ping_station_3_unknown()
    return lib.ping_station_3_unknown_pos(float(pos[0]), float(pos[1]))
