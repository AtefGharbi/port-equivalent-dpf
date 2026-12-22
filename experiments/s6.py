"""S6: non-synthetic European LV network (10,289 buses, four-wire, 30 secondary
substations, real smart-meter demand).  Two natural divisions: one area per
secondary substation (MV border, three wires) and one area per LV feeder
(border at the substation LV busbar, four wires including the neutral).

  snap  peak hour of the 20-day record, demand x1, x2, x3
  day   72 hours (days 2-4, peak included), demand x1 and x2, warm start
"""
from common import *
from dpf.feeder import eulv_profiles
from multiprocessing import Pool
SNAP = [("RAW", None), ("RAW-LC", None), ("ZEQ", None), ("NEQ", None), ("DN", None), ("JEQ", None), ("JEQ", "f16")]
DAY = [("RAW", None, None), ("RAW-LC", None, None), ("DN", None, None), ("JEQ", None, None), ("JEQ-L", None, .02)]
H0, NH = 24, 72


def division(f, kind):
    xf = [b for b in f.order if f.kind.get(b) == "xfmr"]
    return Partition(f, xf if kind == "subst" else [c for b in xf for c in f.children[b]])


def times(i, P, seeds=10):
    return {"T_" + l: float(np.median([replay(i, P, LINKS[l], seed=s) for s in range(seeds if LINKS[l]["loss"] else 1)]))
            for l in LINKS}


def snap(a):
    kind, sc = a
    f, V0, _ = feeder("eulv")
    P = division(f, kind)
    Vr, _ = reference(f, V0, scale=sc)
    out = []
    for me, q in SNAP:
        M = build(f, P, V0, "RAW" if me == "RAW" else "JEQ")
        V, i, _ = solve(f, P, me, V0=V0, M=M, eta=ETA, maxit=300, scale=sc, quant=q)
        out.append(dict(study="snap", division=kind, scale=sc, K=P.K, depth=P.depth, max_area=P.max_area,
                        border=sorted(set(int(len(f.uidx[x.head])) for x in P.areas[1:])),
                        method=me + ("-16" if q else ""), rounds=i["rounds"], converged=bool(i["converged"]),
                        err=f.err_pu(V, Vr), err_dss=f.err_pu(V, f.m["ref"]) if sc == 1 else None,
                        msgs=sum(len(w["bytes"]) for w in i["waves"]),
                        bytes=sum(sum(w["bytes"].values()) for w in i["waves"]), **times(i, P)))
    return out


def day(a):
    kind, sc = a
    f, V0, _ = feeder("eulv")
    P = division(f, kind)
    X = eulv_profiles()
    kws = [f.kw_of_loads(X[:, H0 + h]) for h in range(NH)]
    ref, Vw, ok = [], V0, []
    for kw in kws:
        Vt, it = reference(f, Vw, scale=sc, kw=kw)
        ok.append(it >= 0)                    # hours where the centralized Newton method does not converge are skipped
        if it >= 0:
            Vw = Vt
        ref.append(Vt)
    out = [dict(study="day-skipped", division=kind, scale=sc, hours=[H0 + h for h in range(NH) if not ok[h]], converged=True)]
    for me, q, lz in DAY:
        M = build(f, P, V0, "RAW" if me == "RAW" else "JEQ")
        for h, kw in enumerate(kws):
            if not ok[h]:
                continue
            V, i, M = solve(f, P, me, M=M, eta=ETA, maxit=300, scale=sc, kw=kw, lazy=lz)
            out.append(dict(study="day", division=kind, scale=sc, hour=H0 + h, method=me + (f"{lz:g}" if lz else ""),
                            rounds=i["rounds"], converged=bool(i["converged"]), err=f.err_pu(V, ref[h]),
                            bytes=sum(sum(w["bytes"].values()) for w in i["waves"]),
                            load_kw=float(kw.sum() * sc), nsent=i.get("nsent"), nskip=i.get("nskip"),
                            **{"T_" + l: float(np.mean([replay(i, P, LINKS[l], seed=s) for s in range(3)])) for l in ("cell", "nbplc")}))
    return out


def run(j):
    return j[0](j[1])


if __name__ == "__main__":
    feeder("eulv")
    only = sys.argv[2] if len(sys.argv) > 2 else None        # "day2": rerun the x2 series only
    jobs = [(snap, (k, s)) for k in ("subst", "feeders") for s in (1.0, 2.0, 3.0)] if not only else []
    jobs += [(day, (k, s)) for k in ("subst", "feeders") for s in ((2.0,) if only == "day2" else (1.0, 2.0))]
    with open(sys.argv[1], "a" if only else "w") as fh, Pool(2) as p:
        for r in p.imap_unordered(run, jobs):
            dump(fh, r)
            print(r[-1]["study"], r[-1]["division"], r[-1]["scale"], sum(not x["converged"] for x in r), flush=True)
