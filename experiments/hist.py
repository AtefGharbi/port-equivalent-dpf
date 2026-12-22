from common import *
o = {}
for n in ("ieee34", "ckt5", "ieee8500"):
    f, V0, Vr = feeder(n, HIGH[n], "PQ")
    P = random_partition(f, {"ieee34": 6}.get(n, 32), np.random.default_rng([11]))
    o[n] = {me: solve(f, P, me, V0=V0, M=build(f, P, V0, me), eta=1e-3 if me in ("JEQ", "DN") else 1e-2, maxit=40)[1]["hist"][: (5 if me in ("JEQ", "DN") else 40)] for me in ("RAW", "RAW-LC", "ZEQ", "NEQ", "DN", "JEQ")}
    o[n]["K"] = P.K
    print(n, P.K, {k: ["%.1e" % x for x in v[:6]] for k, v in o[n].items() if k != "K"})
json.dump(o, open("../results/hist.json", "w"), default=float)
