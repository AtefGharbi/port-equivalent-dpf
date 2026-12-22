"""S1: agreement with the centralized solution and number of rounds."""
from common import *
from multiprocessing import Pool
METHODS = ["RAW", "RAW-LC", "ZEQ", "NEQ", "DN", "JEQ"]


def job(a):
    name, lm, model, pid, cuts = a
    f, V0, Vr = feeder(name, lm, model)
    P = Partition(f, cuts)
    M = build(f, P, V0, "JEQ")
    out = []
    for me in METHODS:
        V, i, _ = solve(f, P, me, V0=V0, M=build(f, P, V0, "RAW") if me == "RAW" else M, eta=ETA, maxit=200)
        nb = [sum(w["bytes"].values()) for w in i["waves"]]
        out.append(dict(feeder=name, lm=lm, model=model, pid=pid, K=P.K, depth=P.depth, max_area=P.max_area,
                        method=me, rounds=i["rounds"], converged=bool(i["converged"]), err=f.err_pu(V, Vr),
                        err_dss=f.err_pu(V, f.m["ref"]) if model == "given" and lm == 1 else None,
                        kcl_VA=f.kcl_residual(V)[1] * 1e3, mis=(i["hist"] or [None])[-1],
                        shared=int(max(np.unique([P.f.parent[c] for c in cuts], return_counts=True)[1])),
                        msgs=sum(len(w["bytes"]) for w in i["waves"]), bytes=sum(nb),
                        up=sum(b for b, w in zip(nb, i["waves"]) if w["dir"] == "up"), nloads=1))
    return out


if __name__ == "__main__":
    jobs = [(n, lm, mo, k, c) for n in FEEDERS for lm in (1.0, HIGH[n]) for mo in ("Z", "I", "PQ", "given")
            for k, c in enumerate(partitions(n)) if not (n == "ieee8500" and mo == "given")]
    jobs += [("ieee8500", 1.2, "PQ", k, c) for k, c in enumerate(partitions("ieee8500"))]   # near voltage collapse
    print(len(jobs), flush=True)
    with open(sys.argv[1], "w") as fh, Pool(2) as p:
        for j, r in enumerate(p.imap(job, jobs, chunksize=4)):
            dump(fh, r)
            if j % 100 == 0:
                print(j, flush=True)
