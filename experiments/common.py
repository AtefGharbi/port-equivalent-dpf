import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
from dpf.cases import feeder as _feeder
from dpf.partition import random_partition, balanced_partition, Partition
from dpf.protocol import solve, build, reference
from dpf.comm import replay, LINKS
FEEDERS = ["ieee13", "ieee34", "ieee123", "ckt5", "ieee8500"]
KRANGE = {"ieee13": (2, 6), "ieee34": (3, 10), "ieee123": (4, 16), "ckt5": (4, 64), "ieee8500": (4, 64)}
NPART = {"ieee13": 100, "ieee34": 100, "ieee123": 100, "ckt5": 40, "ieee8500": 40}
HIGH = {"ieee13": 1.5, "ieee34": 1.5, "ieee123": 1.5, "ckt5": 1.5, "ieee8500": 1.1}
ETA = 1.0
_c = {}


def feeder(name, lm=1.0, model="given"):
    k = (name, lm, model)
    if k not in _c:
        f = _feeder(*k)
        V0 = f.flat_start()
        Vr, it = reference(f, V0)
        _c[k] = (f, V0, Vr)
    return _c[k]


def partitions(name, n=None):
    f, _, _ = feeder(name)
    lo, hi = KRANGE[name]
    out = []
    for s in range(n or NPART[name]):
        rng = np.random.default_rng([s, 7])
        K = int(round(np.exp(rng.uniform(np.log(lo), np.log(hi)))))
        out.append(random_partition(f, K, rng).cuts)
    return out


def dump(fh, recs):
    for r in recs:
        fh.write(json.dumps(r, default=float) + "\n")
    fh.flush()
