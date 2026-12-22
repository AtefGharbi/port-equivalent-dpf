"""Line stubs of the European LV network (Section VI-H of the paper).
Merges the end buses of every line below 0.02 mOhm, as done in the other
feeders, and compares the centralized solution with that of the full model.
Also records the largest current carried by a stub."""
from common import *
import dpf.feeder as F

TH = 2e-5            # ohm, the threshold used in the other feeders


def main(out):
    f, V0, _ = feeder("eulv")
    V, _ = reference(f, V0, tol=1e-3)
    amps = []
    for d in f.order[1:]:
        es = [f.m["elems"][k] for k in f.groups[d]]
        if all(e["kind"] == "line" and 1 / abs(e["Y"][0, 0]) < TH for e in es):
            Yuu, Yud, _, _ = f.Yg[d]
            amps.append(float(np.max(np.abs(Yuu @ V[f.parent[d]][f.uidx[d]] + Yud @ V[d]))))
    F.STUB_EULV = TH
    g = F.load_feeder("eulv")
    F.STUB_EULV = 0.0
    W, _ = reference(g, g.flat_start(), tol=1e-3)
    worst = 0.0
    for b in f.order:
        r = g.m["merged"].get(b, b)
        for k, n in enumerate(f.nodes[b]):
            if r in W and n in g.nodes[r]:
                worst = max(worst, float(abs(W[r][g.nodes[r].index(n)] - V[b][k]) / f.Vbase[b][k]))
    r = dict(threshold_ohm=TH, stubs=len(amps), max_stub_current_A=max(amps), stubs_above_100A=sum(a > 100 for a in amps),
             buses_removed=g.m["n_switches_removed"], voltage_change_pu=worst, diff_opendss_full_model_pu=f.err_pu(V, f.m["ref"]))
    json.dump(r, open(out, "w"), indent=1)
    print(r)


if __name__ == "__main__":
    main(sys.argv[1])
