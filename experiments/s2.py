"""S2: solution time over four link classes, and scaling with the number of areas."""
from common import *
VAR = [("RAW", None), ("RAW-LC", None), ("DN", None), ("JEQ", None), ("JEQ", "f16"), ("ZEQ", None), ("NEQ", None), ("ZEQ", "f16")]
LAT = [1e-3, 10e-3, 50e-3, 200e-3]
RATE = [10e3, 100e3, 1e6, 100e6]


def grid(lat, rate):
    s = rate <= 100e3
    return dict(lat=lat, rate=rate, mtu=100 if s else 1472, hdr=27 if s else 42, loss=0.01)


def best_of(f, P, me, q, V0, n=3):
    """Run n times, keep the element-wise minimum of the measured compute times
    (removes interference from other processes of the machine)."""
    keep = None
    M = build(f, P, V0, me)
    for _ in range(n):
        V, i, _ = solve(f, P, me, V0=V0, M=M, eta=ETA, quant=q, maxit=200)
        if keep is None:
            keep = i; Vk = V
        else:
            for w, z in zip(keep["waves"], i["waves"]):
                for t in w["comp"]:
                    w["comp"][t] = min(w["comp"][t], z["comp"][t])
    return Vk, keep


def run(name, P, tag, variants, full, fh):
    f, V0, Vr = feeder(name)
    for me, q in variants:
        V, i = best_of(f, P, me, q, V0)
        b = dict(tag=tag, feeder=name, K=P.K, depth=P.depth, max_area=P.max_area, method=me + (f"-{q}" if q else ""),
                 rounds=i["rounds"], converged=bool(i["converged"]), err=f.err_pu(V, Vr),
                 comp_total=sum(sum(w["comp"].values()) for w in i["waves"]),
                 comp_path=replay(i, P, dict(lat=0, rate=1e15, mtu=10**9, hdr=0, loss=0)),
                 bytes=sum(sum(w["bytes"].values()) for w in i["waves"]))
        for ln, L in LINKS.items():
            b["T_" + ln] = [replay(i, P, L, seed=s) for s in range(30 if L["loss"] else 1)]
        b["T_fiber_comm"] = replay(i, P, LINKS["fiber"], comp_scale=0)
        if full:
            b["grid"] = [[float(np.median([replay(i, P, grid(la, ra), seed=s) for s in range(5)])) for ra in RATE] for la in LAT]
        dump(fh, [b])


if __name__ == "__main__":
    with open(sys.argv[1], "w") as fh:
        for n in FEEDERS:                              # random partitions
            f, V0, Vr = feeder(n)
            for k, c in enumerate(partitions(n, 20)):
                run(n, Partition(f, c), f"rand{k}", VAR, n in ("ieee123", "ieee8500", "ckt5"), fh)
            print(n, flush=True)
        for n in ("ckt5", "ieee8500"):                 # scaling
            f, V0, Vr = feeder(n)
            for K in (1, 2, 4, 8, 16, 32, 64, 128):
                run(n, balanced_partition(f, K), "scale", [v for v in VAR if v[0] in ("RAW", "DN", "JEQ", "RAW-LC") and not v[1]], False, fh)
        print("done", flush=True)
