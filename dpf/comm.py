"""Replay of logged protocol waves over a communication model.

Each message is split into link-layer frames of at most ``mtu`` payload
bytes; every frame carries ``hdr`` header bytes, is serialized at ``rate``
bit/s, and is lost independently with probability ``loss``.  A lost frame is
retransmitted after ``rto`` seconds (selective repeat).  The one-way
propagation/queuing latency is ``lat`` seconds.  Area computations take the
CPU times logged during the solve.  There is no global barrier: an area starts
its share of a wave as soon as it is ready and has received what it needs,
so successive waves pipeline along the area tree.
"""
from __future__ import annotations
import math
import numpy as np

APP_HDR = 16          # application header (message type, epoch, round, ids)

LINKS = {
    # illustrative parameterizations, not measurements of specific products
    "fiber":  dict(lat=0.5e-3, rate=100e6, mtu=1472, hdr=42, loss=0.0),
    "cell":   dict(lat=25e-3, rate=5e6, mtu=1400, hdr=48, loss=0.01),
    "rfmesh": dict(lat=40e-3, rate=100e3, mtu=100, hdr=27, loss=0.03),
    "nbplc":  dict(lat=60e-3, rate=20e3, mtu=200, hdr=40, loss=0.05),
}


def msg_delay(nbytes, link, rng):
    B = nbytes + APP_HDR
    nf = max(1, math.ceil(B / link["mtu"]))
    last = B - (nf - 1) * link["mtu"]
    tx_full = (link["mtu"] + link["hdr"]) * 8 / link["rate"]
    tx_last = (last + link["hdr"]) * 8 / link["rate"]
    t = link["lat"] + (nf - 1) * tx_full + tx_last
    rto = link.get("rto", max(0.05, 4 * link["lat"] + 2 * tx_full))
    if link["loss"] > 0:
        # number of failed attempts per frame ~ Geometric
        fails = rng.geometric(1 - link["loss"], size=nf) - 1
        t += float(np.sum(fails)) * rto
    return t


def replay(info, part, link, seed=0, comp_scale=1.0):
    """Completion time of a logged solve over a link (no global barrier)."""
    rng = np.random.default_rng(seed)
    n = part.K
    ready = [0.0] * n
    for w in info["waves"]:
        by, comp = w["bytes"], w["comp"]
        if w["dir"] == "up":
            for t in part.up:
                st = ready[t]
                for c in part.areas[t].children:
                    if (c, t) in by:
                        st = max(st, ready[c] + msg_delay(by[(c, t)], link, rng))
                ready[t] = st + comp_scale * comp.get(t, 0.0)
        else:
            for t in part.down:
                st = ready[t]
                p = part.areas[t].parent
                if p is not None and (p, t) in by:
                    st = max(st, ready[p] + msg_delay(by[(p, t)], link, rng))
                ready[t] = st + comp_scale * comp.get(t, 0.0)
    return max(ready)
