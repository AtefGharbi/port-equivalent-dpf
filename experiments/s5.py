"""S5: (a) dense vs sparse linear algebra; (b) effect of the tolerance eta."""
from common import *
import time
from dpf.area import NodalArea, _jac
out = dict(linalg=[], eta=[], central=[])
for name, Ks in (("ieee123", (4, 1)), ("ieee8500", (32, 16, 8, 4, 2, 1)), ):
    f, V0, Vr = feeder(name)
    for K in Ks:
        P = balanced_partition(f, K)
        a = max(P.areas, key=lambda z: z.n_nodes)
        m = NodalArea(f, P, a.id, V0)
        for c in a.children:
            p = m.cpos[c]; m.ports[c] = (np.zeros(len(p), complex), V0[P.areas[c].root][f.uidx[P.areas[c].head]], None)
        F = m.residual(); ts = []
        for _ in range(20):
            t = time.perf_counter(); m.factor(); m.step(F); ts.append(time.perf_counter() - t)
        red = []
        for _ in range(10):
            t = time.perf_counter(); m.reduce(); red.append(time.perf_counter() - t)
        td = None
        if 2 * m.n <= 9000:
            N = 2 * m.n
            import scipy.sparse as sp
            ip = np.zeros(N + 1, int)
            # rebuild the dense matrix from the sparse pattern
            A = np.zeros((N, N))
            A[m._rows, m._cols] = m.Jd
            b = np.concatenate([-F.real, -F.imag])
            tt = []
            for _ in range(2):
                t = time.perf_counter(); np.linalg.solve(A, b); tt.append(time.perf_counter() - t)
            td = min(tt)
        r = dict(feeder=name, K=P.K, n=m.n, nnz=m.nnz, lnz=m.lu.lnz(), sparse=float(np.median(ts)), reduce=float(np.median(red)), dense=td)
        out["linalg"].append(r); print(r, flush=True)
for name in FEEDERS:
    f, V0, Vr = feeder(name)
    Vr, _ = reference(f, V0, tol=1e-3)
    P = random_partition(f, {"ieee13": 4, "ieee34": 6, "ieee123": 10}.get(name, 32), np.random.default_rng([11]))
    for eta in (100., 10., 1., .1):
        for me in ("RAW", "RAW-LC", "DN", "JEQ"):
            V, i, _ = solve(f, P, me, V0=V0, M=build(f, P, V0, me), eta=eta, maxit=300)
            out["eta"].append(dict(feeder=name, K=P.K, eta=eta, method=me, rounds=i["rounds"], conv=i["converged"], err=f.err_pu(V, Vr)))
    print(name, [(e["eta"], e["method"], e["rounds"], "%.0e" % e["err"]) for e in out["eta"] if e["feeder"] == name], flush=True)
    P1 = Partition(f, [])
    m = NodalArea(f, P1, 0, V0); ts = []
    for _ in range(7):
        m.reset(V0); t = time.perf_counter(); it = m.solve(ETA); ts.append(time.perf_counter() - t)
    out["central"].append(dict(feeder=name, n=m.n, its=it, t=min(ts), err_dss=f.err_pu(Vr, f.m["ref"]), buses=len(f.order), loads=len(f.m["loads"]), kva=f.total_load_kva(), sw=f.m["n_switches_removed"], depth=max(f.depth.values()),
         vmin=min(float(np.min(np.abs(Vr[b]) / f.Vbase[b])) for b in f.order)))
    print(out["central"][-1])
json.dump(out, open(sys.argv[1], "w"), indent=1, default=float)
