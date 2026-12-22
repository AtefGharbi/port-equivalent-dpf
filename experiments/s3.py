"""S3: daily series (96 x 15 min) with PV, warm start, and JEQ-L."""
from common import *
from multiprocessing import Pool
N = 96
TAP = 0.6
KM = {"ieee34": 6, "ieee123": 10, "ieee8500": 32}
ME = [("RAW", None), ("RAW-LC", None), ("DN", None), ("JEQ", None), ("JEQ-L", .02), ("JEQ-L", .10)]


def shape():
    h = (np.arange(N) + .5) / 4
    s = .45 + .30 * np.exp(-.5 * ((h - 8) / 1.5) ** 2) + .55 * np.exp(-.5 * ((h - 19.5) / 2) ** 2) + .10 * np.exp(-.5 * ((h - 13) / 3) ** 2)
    return s / s.max()


def pv(f, seed, level):
    """PV at a random 60% of the load buses; installed power = level x peak load."""
    rng = np.random.default_rng([seed, 55])
    lb = sorted(b for b in f.load_arr)
    pick = sorted(rng.choice(len(lb), max(3, int(.6 * len(lb))), replace=False))
    P0 = {lb[j]: float(np.sum(f.load_arr[lb[j]][2].real)) for j in pick}
    tot = sum(float(np.sum(la[2].real)) for la in f.load_arr.values())
    k = level * tot / sum(P0.values())
    h = (np.arange(N) + .5) / 4
    prof = np.clip(np.sin(np.pi * (h - 6) / 12), 0, None) * (1 - .25 * rng.random(N))
    used = {}
    for b in P0:
        la = f.load_arr[b]
        w = np.zeros(len(f.nodes[b]))
        for a, c in zip(la[0], la[1]):
            w[a] += 1
            if c >= 0: w[c] += 1
        used[b] = w / w.sum()
    return [{b: -k * P0[b] * p * used[b].astype(complex) for b in P0} for p in prof]


def psub(f, V):
    s = 0
    for c in f.children[f.source]:
        Yuu, Yud, _, _ = f.Yg[c]
        v = V[f.source][f.uidx[c]]
        s += np.sum(v * np.conj(Yuu @ v + Yud @ V[c]))
    return float(s.real) / 1e3


def job(a):
    name, seed, level = a
    f, V0, _ = feeder(name, TAP)          # regulator taps frozen at 60% of peak load
    P = random_partition(f, KM[name], np.random.default_rng([11]))
    sh, inj = 0.8 * shape() / TAP, pv(f, seed, level / TAP)
    sites = sorted(inj[0])
    ref, Vw = [], V0
    for k in range(N):
        Vw, it = reference(f, Vw, sh[k], inj[k], sites)
        ref.append(Vw)
    out = []
    for me, lz in ME:
        M = build(f, P, V0, "RAW" if me == "RAW" else "JEQ", sites)
        for k in range(N):
            V, i, M = solve(f, P, me, M=M, eta=ETA, scale=sh[k], extra=inj[k], lazy=lz, maxit=200)
            out.append(dict(feeder=name, seed=seed, level=level, K=P.K, depth=P.depth, method=me + (f"{lz:g}" if lz else ""), step=k,
                            rounds=i["rounds"], converged=bool(i["converged"]), err=f.err_pu(V, ref[k]),
                            bytes=sum(sum(w["bytes"].values()) for w in i["waves"]), psub=psub(f, ref[k]),
                            vmax=max(float(np.max(np.abs(ref[k][b]) / f.Vbase[b])) for b in f.order),
                            nsent=i.get("nsent"), nskip=i.get("nskip"),
                            **{"T_" + l: float(np.mean([replay(i, P, LINKS[l], seed=s) for s in range(3)])) for l in ("cell", "nbplc")}))
    return out


if __name__ == "__main__":
    jobs = [(n, s, l) for n in KM for l in (0.4, 0.7) for s in (0, 1, 2)]
    with open(sys.argv[1], "w") as fh, Pool(2) as p:
        for r in p.imap_unordered(job, jobs):
            dump(fh, r)
            print(r[0]["feeder"], r[0]["level"], sum(not x["converged"] for x in r), flush=True)
