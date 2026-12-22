import numpy as np
from .feeder import load_feeder
EXP = {"given": None, "Z": (2., 2.), "I": (1., 1.), "PQ": (0., 0.)}


def feeder(name, lm=1.0, model="given"):
    # IEEE-8500: regulator taps found at nominal load (OpenDSS's tap control does
    # not settle at higher load), the loads are scaled afterwards
    late = name == "ieee8500" and lm > 1.0
    f = load_feeder(name, 1.0 if late else lm)
    if late:
        for b, la in list(f.load_arr.items()):
            f.load_arr[b] = la[:2] + (la[2] * lm,) + la[3:]
    ab = EXP[model]
    if ab:
        for b, la in list(f.load_arr.items()):
            f.load_arr[b] = la[:4] + (np.full_like(la[4], ab[0]), np.full_like(la[5], ab[1]))
    return f
