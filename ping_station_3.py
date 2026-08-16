import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _loader import get_lib

def ping_station_3():
    """Distance from station 3 (at [-2, 7]) to the hidden phone, with noise."""
    return get_lib().ping_station_3()
