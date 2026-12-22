"""S9: demand stepping at hour 71 of the European LV network (Section VI-I).
The measured demand of that hour is multiplied by 1, 1.02, 1.04, ... and then
by steps of 0.002 near the end, each step starting from the previous solution,
until the centralized Newton method no longer converges.  Records, for every
step, the multiplier, whether Newton converged, and the lowest phase-to-neutral
voltage (p.u. of 230 V)."""
from common import *
from dpf.feeder import eulv_profiles

HOUR = 71


def vpn_min(f, V):
    return float(min(np.min(np.abs(V[b][:-1] - V[b][-1])) / 230.0
                     for b in f.order if f.nodes[b][-1] == 4 and len(f.nodes[b]) > 1))


if __name__ == "__main__":
    f, V0, _ = feeder("eulv")
    kw = f.kw_of_loads(eulv_profiles()[:, HOUR])
    steps, V, last = [], None, None
    V, it = reference(f, V0, scale=1.0, kw=kw)
    steps.append(dict(scale=1.0, converged=it >= 0, iterations=it, vpn_min=vpn_min(f, V)))
    last = 1.0
    for stage, dk in ((0, 0.02), (1, 0.002)):
        sc = last
        while True:
            sc = round(sc + dk, 4)
            Vt, it = reference(f, V, scale=sc, kw=kw)
            rec = dict(scale=sc, converged=it >= 0, iterations=it, vpn_min=vpn_min(f, Vt) if it >= 0 else None)
            steps.append(rec)
            print(rec, flush=True)
            if it < 0:
                break
            V, last = Vt, sc
    out = dict(hour=HOUR, last_converged=last, vpn_min_at_last=vpn_min(f, V),
               first_failed=steps[-1]["scale"], steps=steps)
    json.dump(out, open(sys.argv[1], "w"), indent=1)
    print("last converged", last, "lowest phase-to-neutral voltage", round(out["vpn_min_at_last"], 3))
